# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""DSpark training with selectable DeepSpec and Red Hat objectives.

The shared DFlash backbone supplies anchor sampling, block attention and MASK-token
inputs. A Markov head biases Draft logits using the observed previous token, and a
confidence head learns the detached Draft/Target probability overlap.

DeepSpec uses next-token CE and full L1 distillation with contiguous supervision.
The optional Red Hat recipe uses teacher-argmax CE, total variation and independent
slot supervision with per-row normalization. The trainer normalizes each microbatch
across ranks and averages the resulting gradients over the optimizer step.

The default loss is adapted from DeepSeek's DeepSpec (deepspec/modeling/dspark/loss.py,
MIT). The Red Hat objective reimplements vllm-project/speculators b9c51bc DSpark
metrics, fused CE/TV and row reductions within ASpec's chunked heads.
"""

from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from aspec.config.draft_algorithm import DSparkLossRecipe
from aspec.models.dflash import DFlashModel, _validate_vat_option_values
from aspec.models.ops.acceptance import acceptance_components, acceptance_statistics
from aspec.models.ops.loss import (
    compiled_l1_from_logits,
    speculators_token_losses,
    use_cutedsl_speculators_loss,
    use_sm90_tiled_l1,
    use_vat_tiled_l1,
)
from aspec.models.ops.output_blocks import (
    empty_prediction_terms,
    output_block_counts,
    output_block_indices,
    prepare_block_layout,
    select_blocks,
)
from aspec.models.ops.vat import (
    chunked_indexed_kl_and_match,
    chunked_kl_from_logits,
    chunked_target_nll,
    chunked_teacher_kl_and_match,
    vat_self_coverage,
)


def _cached_projection_chunks(counts, row_budget, block_size, *, copies, limit=None):
    """Fill a projection-row budget without regrouping original head chunks."""
    selected = set()
    for index in sorted(range(len(counts)), key=counts.__getitem__, reverse=True):
        cost = copies * counts[index] * block_size
        if cost > 0 and cost <= row_budget:
            selected.add(index)
            row_budget -= cost
            if limit is not None and len(selected) == limit:
                break
    return selected


class DSparkModel(DFlashModel):
    """DFlash backbone with Markov logits and selectable DSpark distillation losses."""

    prediction_start = 0

    def __init__(
        self,
        draft_model,
        block_size: int = 7,
        num_anchors: int = 512,
        loss_decay_gamma: float = 4.0,
        ce_loss_alpha: float = 0.1,
        l1_loss_alpha: float = 0.9,
        confidence_head_alpha: float = 1.0,
        attention_backend: str = "flex_attention",
        draft_context_parallel_size: int = 1,
        deterministic_anchor_sampling: bool = False,
        anchor_seed: int = 0,
        anchor_sampling_scope: str = "row",
        l1_target_sampling: tuple[float, float, int] = (1.0, 1.0, -1),
        l1_draft_sampling: tuple[float, float, int] = (1.0, 1.0, -1),
        loss_recipe: str = "deepspec",
        loss_objective: str = "decay",
        vat_kd_weight: Optional[float] = None,
        vat_kd_temperature: float = 2.0,
        vat_accept_head_weight: float = 1.0,
        vat_self_cov_weight: float = 0.0,
        vat_self_cov_floor: float = 1.0e-6,
        vat_chunk_size: int = 1024,
        vat_accept_mode: str = "greedy",
    ):
        loss_objective = str(loss_objective).lower()
        if loss_objective not in {"decay", "vat"}:
            raise ValueError(
                f"Unknown DSpark loss objective {loss_objective!r}; expected decay or vat"
            )
        resolved_vat_kd_weight = 0.0 if vat_kd_weight is None else vat_kd_weight
        # Reuse DFlash anchor/mask/noise machinery. The objective drives the
        # per-within-block position weighting shared by all DSpark terms.
        super().__init__(
            draft_model=draft_model,
            block_size=block_size,
            num_anchors=num_anchors,
            loss_objective=loss_objective,
            dpace_alpha=0.5,
            loss_decay_gamma=loss_decay_gamma,
            attention_backend=attention_backend,
            draft_context_parallel_size=draft_context_parallel_size,
            deterministic_anchor_sampling=deterministic_anchor_sampling,
            anchor_seed=anchor_seed,
            anchor_sampling_scope=anchor_sampling_scope,
            vat_kd_weight=resolved_vat_kd_weight,
            vat_kd_temperature=vat_kd_temperature,
            vat_accept_head_weight=vat_accept_head_weight,
            vat_self_cov_weight=vat_self_cov_weight,
            vat_self_cov_floor=vat_self_cov_floor,
            vat_chunk_size=vat_chunk_size,
            vat_accept_mode=vat_accept_mode,
            _create_vat_accept_head=False,
        )
        self.fp8_lm_head = None  # Runtime cache bound after the frozen Target weights are loaded.
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.l1_loss_alpha = float(l1_loss_alpha)
        self.confidence_head_alpha = float(confidence_head_alpha)
        self.l1_sampling = (l1_target_sampling, l1_draft_sampling)
        self.l1_sampling_enabled = self.l1_sampling != ((1.0, 1.0, -1), (1.0, 1.0, -1))
        self.loss_recipe = DSparkLossRecipe(loss_recipe)
        if self.loss_recipe == DSparkLossRecipe.SPECULATORS_REDHAT_V1 and self.l1_sampling_enabled:
            raise ValueError("speculators_redhat_v1 requires unfiltered distributions at temperature one")
        if self.loss_objective == "vat":
            _validate_vat_option_values(
                kd_weight=self.vat_kd_weight,
                kd_temperature=self.vat_kd_temperature,
                accept_head_weight=self.vat_accept_head_weight,
                self_cov_weight=self.vat_self_cov_weight,
                self_cov_floor=self.vat_self_cov_floor,
                chunk_size=self.vat_chunk_size,
                accept_mode=self.vat_accept_mode,
            )
            if self.loss_recipe != DSparkLossRecipe.DEEPSPEC:
                raise ValueError(
                    "DSpark VAT supports the deepspec loss recipe only"
                )
            if getattr(draft_model, "confidence_head", None) is None:
                raise ValueError("DSpark VAT requires a configured confidence head")
            if self.confidence_head_alpha != 0:
                raise ValueError(
                    "DSpark VAT replaces analytic confidence supervision; set "
                    "dspark_confidence_head_alpha=0"
                )
            if self.vat_kd_weight > 0 and self.l1_loss_alpha > 0:
                raise ValueError(
                    "DSpark VAT KD distillation and L1 distillation are mutually "
                    "exclusive; set dspark_l1_loss_alpha=0 or vat.kd_weight=0"
                )
            if self.vat_accept_head_weight <= 0:
                draft_model.confidence_head.requires_grad_(False)
        self.l1_loss_backend = None
        self.l1_kernel_invocations = {}
        self._use_l1_kernel_optimizations = True
        # Internal dense oracle for correctness checks, not a sampling policy.
        self._compact_output_blocks = True
        self._compact_backbone_blocks = True
        self._reuse_head_projections = True
        self._reuse_context_teacher_projection = True
        self._reuse_context_draft_projection = True
        # Execution-only byte bound: four largest-chunk projection tensors.
        # Smaller original chunks may fill spare space without raising it.
        self._head_projection_cache_chunks = 2
        self._fill_head_projection_cache = True
        self._reuse_l1_statistics = True
        self._prepared_output_counts = None

    def _select_backbone_blocks(self, keep_mask, owners, rank):
        if not self._compact_output_blocks:
            return super()._select_backbone_blocks(keep_mask, owners, rank)
        selection, counts = prepare_block_layout(keep_mask, owners, rank, self.num_anchors)
        self._prepared_output_counts = counts
        return selection

    def _is_csa_indexer_warmup(self) -> bool:
        config = getattr(self.draft_model, "config", None)
        return getattr(config, "csa_training_stage", None) == "indexer_warmup"

    def _indexer_warmup_kind(self) -> str | None:
        config = getattr(self.draft_model, "config", None)
        if getattr(config, "csa_training_stage", None) == "indexer_warmup":
            return "csa"
        if getattr(config, "qsa_training_stage", None) == "indexer_warmup":
            return "qsa"
        if getattr(config, "dsa_training_stage", None) == "indexer_warmup":
            return "dsa"
        return None

    @property
    def uses_target_distribution(self) -> bool:
        if self._indexer_warmup_kind() is not None:
            # The warm-up phase optimizes only the detached indexer KL.  Loading
            # verifier hidden states would retain and transfer target activations
            # that cannot affect any trainable parameter.
            return False
        # The confidence head regresses onto an accept rate derived from the
        # verifier distribution, so the L1 weight alone does not cover it.
        return (
            self.loss_objective == "vat"
            or self.loss_recipe == DSparkLossRecipe.SPECULATORS_REDHAT_V1
            or super().uses_target_distribution
            or (self.draft_model.confidence_head is not None and self.confidence_head_alpha > 0)
        )

    def _decay_weights(self, device: torch.device) -> torch.Tensor:
        """Weight one at the first unknown prediction, then decay within the block.

        Plain DSpark starts at slot zero; conditioning makes T1 visible there
        and starts the suffix weights at slot one.
        """
        k = torch.arange(self.block_size, device=device).view(1, 1, -1)
        if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
            return torch.exp(-(k - self.prediction_start).clamp_min(0).float() / self.loss_decay_gamma)
        return torch.ones_like(k, dtype=torch.float32)

    def _speculators_row_weights(self, mask, decay_weights):
        """Normalize each logical row before averaging rows in the global microbatch."""
        valid = mask.sum((1, 2), keepdim=True)
        if self.draft_context_parallel_size > 1:
            dist.all_reduce(valid, group=self.direct_cp_group)
        # CP shards contribute disjoint numerators for the same logical rows.
        row_count = mask.new_tensor(mask.shape[0] / self.draft_context_parallel_size)
        return decay_weights / (valid + 1e-5), decay_weights / (valid + 1e-8), row_count

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: List[torch.Tensor] | torch.Tensor,
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        last_hidden_states: Optional[torch.Tensor] = None,
        ctx_doc_ids: Optional[torch.Tensor] = None,
        base_position_ids: Optional[torch.Tensor] = None,
        packed_context_positions: Optional[torch.Tensor] = None,
        injected_anchors: Optional[torch.Tensor] = None,
        injected_keep_mask: Optional[torch.Tensor] = None,
        anchor_seed: Optional[int] = None,
        packed_document_lengths: Optional[tuple[int, ...]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        draft_prefix=None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict,
        Tuple[torch.Tensor, torch.Tensor],
    ]:
        """DSpark training forward.

        Returns DFlashModel.forward's metrics plus a dict of detached per-component
        ``(numerator, denominator)`` pairs for the loss components and analytical
        acceptance observations, plus the additive loss terms. ``loss`` is the
        combined ce+l1+confidence objective. Per-position cross-entropy/accuracy
        and probability-overlap observations are separate metrics. DSparkTrainer
        unpacks the extra elements; DFlash's aggregation is reused unchanged.
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        self._prepared_output_counts = None
        self._validate_vat_forward_inputs(
            ctx_doc_ids=ctx_doc_ids,
            packed_context_positions=packed_context_positions,
            packed_document_lengths=packed_document_lengths,
        )
        vat_mode = self.loss_objective == "vat"

        router_logits = []
        csa_losses = []
        qsa_losses = []
        dsa_losses = []
        # ---- Shared DFlash backbone (steps 1-6) → draft hidden states ----
        draft_prefix = self._prepare_draft_prefix(
            input_ids, last_hidden_states, attention_mask, draft_prefix,
            ctx_doc_ids, base_position_ids, packed_context_positions, packed_document_lengths,
        )
        draft_hidden, anchor_positions, block_keep_mask, n_blocks = self._draft_backbone(
            input_ids,
            hidden_states_list,
            loss_mask,
            ctx_doc_ids=ctx_doc_ids,
            base_position_ids=base_position_ids,
            packed_context_positions=packed_context_positions,
            injected_anchors=injected_anchors,
            injected_keep_mask=injected_keep_mask,
            anchor_seed=anchor_seed,
            router_logits_out=router_logits,
            csa_losses_out=csa_losses,
            qsa_losses_out=qsa_losses,
            dsa_losses_out=dsa_losses,
            packed_document_lengths=packed_document_lengths,
            attention_mask=attention_mask,
            draft_prefix=draft_prefix,
        )
        # ---- Labels + eval mask (DeepSpec convention) ----
        # Slot j predicts anchor+j+1. Plain DSpark supervises every slot;
        # conditioning excludes visible T1 using prediction_start below.
        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets  # [B, nb, bs]
        valid_label_mask = label_indices < seq_len
        safe_label_indices = label_indices.clamp(max=seq_len - 1)
        if ctx_doc_ids is not None:
            anchor_docs = ctx_doc_ids.gather(1, anchor_positions)
            label_docs = torch.gather(
                ctx_doc_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
            )
            valid_label_mask = valid_label_mask & (label_docs == anchor_docs.unsqueeze(-1))
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            safe_label_indices,
            torch.zeros_like(safe_label_indices),
        )

        warmup_kind = self._indexer_warmup_kind()
        speculators = self.loss_recipe == DSparkLossRecipe.SPECULATORS_REDHAT_V1 and warmup_kind is None
        teacher_indices = (safe_label_indices - 1).clamp_min(0)
        mask_indices = teacher_indices if speculators else safe_label_indices
        target_loss_mask = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, mask_indices
        )
        eval_bool = block_keep_mask.unsqueeze(-1) & valid_label_mask & (target_loss_mask > 0.5)
        if speculators and attention_mask is not None:
            # Padded BSHD rows keep the same label domain as an unpadded row.
            eval_bool &= attention_mask.gather(1, safe_label_indices.flatten(1)).view_as(eval_bool).bool()
        if not speculators:
            eval_bool = eval_bool.to(torch.int32).cumprod(dim=-1).bool()
        eval_mask = eval_bool.float()  # [B, nb, bs]
        eval_mask = eval_mask * (
            torch.arange(self.block_size, device=device) >= self.prediction_start
        )

        decay_weight_mask = eval_mask * self._decay_weights(device)
        local_den = decay_weight_mask.sum()
        if vat_mode:
            vat_weight_mask = torch.zeros_like(eval_mask)
            decay_weight_mask = eval_mask
            local_den = None

        if warmup_kind is not None:
            if warmup_kind == "csa":
                numerator, loss_components = self._csa_training_loss(
                    csa_losses, decay_weight_mask, local_den,
                )
                key = "csa_indexer_loss"
            elif warmup_kind == "qsa":
                numerator, loss_components = self._qsa_training_loss(
                    qsa_losses, decay_weight_mask, local_den,
                )
                key = "qsa_indexer_loss"
            else:
                numerator, loss_components = self._dsa_training_loss(
                    dsa_losses, decay_weight_mask, local_den,
                )
                key = "dsa_indexer_loss"
            if key not in loss_components:
                raise RuntimeError(
                    f"{warmup_kind.upper()} indexer warm-up produced no indexer KL objective"
                )
            loss = numerator / local_den.clamp(min=1e-6)
            zero = draft_hidden.new_zeros((), dtype=torch.float32)
            zero_per_position = draft_hidden.new_zeros(
                self.block_size, dtype=torch.float32
            )
            return (
                loss,
                zero,
                zero_per_position,
                zero_per_position.clone(),
                zero_per_position.clone(),
                loss_components,
                (numerator, local_den.detach()),
            )

        confidence_weights = None
        if speculators:
            decay_weight_mask, confidence_weights, local_den = self._speculators_row_weights(
                eval_mask, decay_weight_mask
            )

        hidden_4d = draft_hidden.view(bsz, n_blocks, self.block_size, -1)
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
        )  # [B, nb, bs]
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)  # [B, nb]
        prev_token_ids = torch.cat([anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1)
        aligned_hidden = None
        if self.uses_target_distribution:
            if last_hidden_states is None:
                raise ValueError(
                    "DSpark teacher-dependent losses require target last_hidden_states; set "
                    "inference.store_last_hidden_states=true in the run config."
                )
            # target distribution for the token at label_indices = target LM head
            # applied to the target hidden one position earlier (anchor+j).
            tgt_idx = teacher_indices  # [B, nb, bs]
            aligned_hidden = self._align_target_hidden_states(
                last_hidden_states,
                tgt_idx,
                global_sequence_length=seq_len,
                packed_context_positions=packed_context_positions,
            )
            aligned_hidden = aligned_hidden.view(bsz, n_blocks, self.block_size, -1)

        # Keep the owner-sharded teacher gather above collective-compatible even
        # when one CP rank has no valid queries. Only local output work shrinks;
        # router/indexer losses below still see the original complete query set.
        self.loss_head_original_blocks_observed = n_blocks

        # Bound vocabulary-sized intermediates by original anchor-sized chunks.
        # Checkpoint only the head/loss for larger packed query sets;
        # attention/backbone execute once and additive normalization is unchanged.
        from torch.utils.checkpoint import checkpoint

        chunk_size = self.num_anchors
        # Never regroup valid blocks across the original head-chunk boundaries:
        # that changes the grouping/order of BF16 parameter-gradient accumulation.
        # One shape synchronization covers every chunk, not one per document.
        counts = self._prepared_output_counts
        if counts is None:
            counts = (output_block_counts(block_keep_mask, chunk_size)
                      if self._compact_output_blocks else
                      [min(chunk_size, n_blocks - start) for start in range(0, n_blocks, chunk_size)])
        self.loss_head_blocks_observed = sum(counts)
        self.loss_head_chunks_observed = sum(count > 0 for count in counts)
        # Retain frozen LM-head projections within the existing byte budget.
        # These are already BF16 intermediates in the normal path;
        # reuse avoids backward recomputation without saving logits for the whole
        # packed row or changing where trainable BF16 gradients are scaled.
        checkpoint_heads = n_blocks > chunk_size and torch.is_grad_enabled()
        largest_chunk = (
            max(range(len(counts)), key=counts.__getitem__)
            if checkpoint_heads and aligned_hidden is not None
            and not lm_head_weight.requires_grad and not aligned_hidden.requires_grad
            and self._reuse_head_projections
            and any(counts) else None
        )
        # Short rows often predict the same frozen Target position repeatedly.
        cache_limit = self._head_projection_cache_chunks
        cache_tokens = (2 * cache_limit * counts[largest_chunk] * self.block_size
                        if largest_chunk is not None else 0)
        # Spend the retained-logit budget on one context projection instead
        # of a Draft/Target chunk pair when that removes more projection work.
        # Gather INSIDE checkpoint: retaining each expanded query tensor outside
        # it would accidentally cache the entire packed row's vocabulary logits.
        # Owner-sharded CP teachers keep the existing collective-compatible path;
        # never gather a full context merely to enable this local optimization.
        chunk_limit = None if self._fill_head_projection_cache else cache_limit
        regular_chunks = _cached_projection_chunks(
            counts, cache_tokens, self.block_size, copies=2, limit=chunk_limit,
        ) if largest_chunk is not None else set()
        # Only the chunked KD/accept-only teacher path needs the chunk bound.
        # The VAT L1 path uses indexed tiled L1 and falls back to an unbounded
        # F.linear projection if these caches are disabled.
        vat_chunked_teacher = vat_mode and self.l1_loss_alpha <= 0
        use_context = (
            largest_chunk is not None and self._reuse_context_teacher_projection
            and self.draft_context_parallel_size == 1
            and last_hidden_states.shape[1] == seq_len
            and seq_len <= cache_tokens
            and (not vat_chunked_teacher or bsz * seq_len <= self.vat_chunk_size)
            and seq_len < 2 * (sum(counts) - counts[largest_chunk]) * self.block_size
        )
        # Choose which projections to retain, never change execution order or
        # merge chunks. Context logits consume the same budget as chunk logits.
        context_chunks = set()
        if use_context and self._reuse_context_draft_projection:
            context_chunks = _cached_projection_chunks(
                counts, cache_tokens - seq_len, self.block_size, copies=1, limit=chunk_limit,
            )
        if use_context and cache_limit > 1:
            # Compare total projected rows, including checkpoint replay. A
            # larger budget alone does not make full-context reuse profitable.
            regular_rows = (4 * sum(counts) - 2 * sum(counts[i] for i in regular_chunks)) * self.block_size
            context_rows = seq_len + (2 * sum(counts) - sum(counts[i] for i in context_chunks)) * self.block_size
            use_context = context_rows < regular_rows
        if not checkpoint_heads:
            # A native BSHD row has one anchor chunk even at B>1. Frozen
            # Target-position reuse can still avoid repeated vocabulary work;
            # Draft logits already execute once and need no additional cache.
            # Count actual B*S rows against a batch-independent retained-logit
            # bound, rather than multiplying the cache allowance by MBS.
            context_budget = 2 * cache_limit * max(counts, default=0) * self.block_size
            use_context = (
                self._reuse_head_projections and self._reuse_context_teacher_projection
                and aligned_hidden is not None and not aligned_hidden.requires_grad
                and not lm_head_weight.requires_grad
                and self.draft_context_parallel_size == 1
                and last_hidden_states.shape[1] == seq_len
                and bsz * seq_len <= context_budget
                and (not vat_chunked_teacher or bsz * seq_len <= self.vat_chunk_size)
                and seq_len < sum(counts) * self.block_size
            )
        cached_chunks = context_chunks if use_context else regular_chunks
        if vat_chunked_teacher:
            cached_chunks = {
                index for index in cached_chunks
                if bsz * counts[index] * self.block_size <= self.vat_chunk_size
            }
        context_teacher = None
        if use_context:
            context_teacher = F.linear(
                last_hidden_states.reshape(-1, last_hidden_states.shape[-1]), lm_head_weight
            ).view(bsz, seq_len, lm_head_weight.shape[0])
        self.loss_head_cached_context_tokens_observed = (
            bsz * seq_len if context_teacher is not None else 0
        )
        self.loss_head_cached_teacher_blocks_observed = 0
        self.loss_head_cached_draft_blocks_observed = 0
        head_terms = []
        for chunk, start in enumerate(range(0, n_blocks, chunk_size)):
            stop = min(start + chunk_size, n_blocks)
            if not counts[chunk]:
                empty_terms = empty_prediction_terms(
                    hidden_4d[:, start:stop],
                    (self.draft_model.markov_head,
                     self.draft_model.confidence_head
                     if (self.confidence_head_alpha > 0
                         or (vat_mode and self.vat_accept_head_weight > 0)) else None),
                )
                if vat_mode:
                    head_terms.append((
                        *empty_terms,
                        eval_mask.new_zeros((2, self.block_size + 1), dtype=torch.float32),
                        hidden_4d.new_zeros((), dtype=torch.float32),
                        hidden_4d.new_zeros((), dtype=torch.float32),
                        hidden_4d.new_zeros((), dtype=torch.float32),
                        eval_mask.new_zeros((eval_mask.shape[0], stop - start,
                                             self.block_size)),
                        hidden_4d.new_zeros((), dtype=torch.float32),
                        hidden_4d.new_zeros((), dtype=torch.float32),
                        hidden_4d.new_zeros((), dtype=torch.float32),
                    ))
                else:
                    head_terms.append((*empty_terms, hidden_4d.new_zeros(
                        (2, self.block_size + 1), dtype=torch.float32,
                    )))
                continue
            values = (hidden_4d[:, start:stop], target_ids[:, start:stop],
                      prev_token_ids[:, start:stop], lm_head_weight,
                      aligned_hidden[:, start:stop] if aligned_hidden is not None else None,
                      eval_mask[:, start:stop],
                      (eval_mask if vat_mode else decay_weight_mask)[:, start:stop])
            selection = output_block_indices(block_keep_mask[:, start:stop], counts[chunk])
            if selection is not None:
                values = tuple(value if value is None or index == 3 else select_blocks(value, selection)
                               for index, value in enumerate(values))
            cached_teacher = None
            cached_draft = None
            cached_positions = None
            if context_teacher is not None:
                cached_teacher = context_teacher
                cached_positions = tgt_idx[:, start:stop]
                if selection is not None:
                    cached_positions = select_blocks(cached_positions, selection)
                self.loss_head_cached_teacher_blocks_observed += counts[chunk]
            if chunk in cached_chunks:
                if context_teacher is None:
                    teacher = values[4]
                    cached_teacher = F.linear(
                        teacher.reshape(-1, teacher.shape[-1]), lm_head_weight
                    ).view(*teacher.shape[:-1], lm_head_weight.shape[0])
                    self.loss_head_cached_teacher_blocks_observed += counts[chunk]
                hidden = values[0]
                cached_draft = self._project_draft(hidden, lm_head_weight)
                self.loss_head_cached_draft_blocks_observed += counts[chunk]
            # One cache per original chunk and forward, never per model/step.
            # Keep only small FP32 L1 statistics across checkpoint replay; full
            # vocabulary logits still follow the projection budget above.
            loss_cache = {} if checkpoint_heads and self._reuse_l1_statistics else None
            conf_weights = confidence_weights[:, start:stop] if confidence_weights is not None else None
            if conf_weights is not None and selection is not None:
                conf_weights = select_blocks(conf_weights, selection)
            values = (*values, cached_teacher, cached_draft, cached_positions, loss_cache, conf_weights)
            terms_fn = self._vat_prediction_terms if vat_mode else self._prediction_terms
            if checkpoint_heads:
                terms = checkpoint(terms_fn, *values,
                                   use_reentrant=False, preserve_rng_state=False)
            elif (speculators and n_blocks <= chunk_size and bsz == 1 and cached_teacher is None
                  and self._reuse_head_projections and self._reuse_context_teacher_projection
                  and self.draft_context_parallel_size == 1 and not lm_head_weight.requires_grad
                  and not last_hidden_states.requires_grad and last_hidden_states.shape[1] == seq_len):
                positions = tgt_idx[:, start:stop]
                if selection is not None:
                    positions = select_blocks(positions, selection)
                terms = self._prediction_terms(*values, teacher_context=(last_hidden_states, positions))
            else:
                terms = terms_fn(*values)
            head_terms.append(terms)
            if vat_mode:
                chunk_weights = terms[9]
                if selection is None:
                    vat_weight_mask[:, start:stop] = chunk_weights.to(vat_weight_mask.dtype)
                else:
                    vat_weight_mask[:, start:stop].scatter_(
                        1,
                        selection.unsqueeze(-1).expand(
                            -1, -1, self.block_size
                        ),
                        chunk_weights.to(vat_weight_mask.dtype),
                    )
        if vat_mode:
            decay_weight_mask = vat_weight_mask
            local_den = decay_weight_mask.sum()
            ce_num, distance_num, conf_num, ce_position_sum, correct_position_sum, acceptance_totals = (
                sum(parts[1:], parts[0])
                for parts in zip(*(term[:6] for term in head_terms), strict=True)
            )
        else:
            ce_num, distance_num, conf_num, ce_position_sum, correct_position_sum, acceptance_totals = (
                sum(parts[1:], parts[0]) for parts in zip(*head_terms, strict=True)
            )

        # The trainer reduces the denominator across ranks for this microbatch.
        if vat_mode:
            kd_total = sum(term[6] for term in head_terms)
            cov_total = sum(term[7] for term in head_terms)
            mean_acc_num = sum(term[10] for term in head_terms)
            mean_acc_den = sum(term[11] for term in head_terms)
            conf_den_total = sum(term[12] for term in head_terms)
            accept_mean = conf_num / conf_den_total.clamp_min(1.0)
            loss_numerator = (
                self.ce_loss_alpha * ce_num
                + self.l1_loss_alpha * distance_num
                + self.vat_kd_weight * kd_total
                + self.vat_self_cov_weight * cov_total
                + self.vat_accept_head_weight * accept_mean * local_den
            )
        else:
            loss_numerator = (
                self.ce_loss_alpha * ce_num
                + self.l1_loss_alpha * distance_num
                + self.confidence_head_alpha * conf_num
            )
        moe_numerator, moe_components = self._moe_training_loss(
            router_logits, decay_weight_mask, local_den,
        )
        csa_numerator, csa_components = self._csa_training_loss(
            csa_losses, decay_weight_mask, local_den,
        )
        qsa_numerator, qsa_components = self._qsa_training_loss(
            qsa_losses, decay_weight_mask, local_den,
        )
        dsa_numerator, dsa_components = self._dsa_training_loss(
            dsa_losses, decay_weight_mask, local_den,
        )
        loss_numerator = (
            loss_numerator + moe_numerator + csa_numerator + qsa_numerator + dsa_numerator
        )
        loss = loss_numerator / local_den.clamp(min=1e-6)

        # Report additive component statistics for aggregation across ranks.
        component_denominator = local_den.detach()
        loss_components = {
            "ce_loss": (ce_num.detach(), component_denominator),
            self.loss_recipe.distribution_metric: (distance_num.detach(), component_denominator),
            "confidence_loss": (conf_num.detach(), component_denominator),
            **moe_components,
            **csa_components,
            **qsa_components,
            **dsa_components,
        }
        if vat_mode:
            accept_component_den = conf_den_total.detach()
            loss_components["confidence_loss"] = (
                conf_num.detach(), accept_component_den,
            )
            loss_components.update({
                "vat/kd_loss": (kd_total.detach(), component_denominator),
                "vat/accept_loss": (conf_num.detach(), accept_component_den),
                "vat/self_cov_loss": (cov_total.detach(), component_denominator),
                "vat/mean_accepted": (
                    mean_acc_num.detach(), mean_acc_den.detach()
                ),
            })
        # VAT without L1 has no distribution-overlap observation to report.
        if aligned_hidden is not None and (not vat_mode or self.l1_loss_alpha > 0):
            observations = acceptance_components(acceptance_totals)
            if self.mtp_conditioning:
                observations = {
                    ("suffix_tau_probabilistic" if key == "tau_probabilistic" else
                     f"suffix_accept_rate@{int(key.split('@')[1]) - self.prediction_start}"): value
                    for key, value in observations.items()
                    if key == "tau_probabilistic" or int(key.split('@')[1]) >= self.prediction_start
                }
            loss_components.update(observations)

        # ---- Metrics over the unknown prediction slots ----
        with torch.no_grad():
            accuracy = correct_position_sum.sum() / eval_mask.sum().clamp(min=1e-6)
            count_per_position = eval_mask.sum(dim=(0, 1))
            count_pp = count_per_position.clamp(min=1.0)
            loss_per_position = ce_position_sum / count_pp
            acc_per_position = correct_position_sum / count_pp

        return (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            loss_components,
            (loss_numerator, local_den.detach()),
        )

    def _project_draft(self, hidden, head_weight):
        """Project Draft states; Target projections retain their own BF16 path."""
        if self.training and self.fp8_lm_head is not None:
            if head_weight is not self.fp8_lm_head.weight:
                raise ValueError("FP8 LM head cache is bound to a different frozen weight")
            return self.fp8_lm_head(hidden)
        return F.linear(hidden.reshape(-1, hidden.shape[-1]), head_weight).view(
            *hidden.shape[:-1], head_weight.shape[0]
        )

    def _prediction_terms(self, hidden, target_ids, prev_ids, head_weight,
                          aligned_target_hidden, eval_mask, weights, cached_target_logits=None,
                          cached_draft_logits=None, cached_target_positions=None, loss_cache=None,
                          confidence_weights=None, *, teacher_context=None):
        """Additive DSpark head terms for a bounded block slice."""
        # Explicit token-major GEMM: a block slice can be non-contiguous even
        # though the complete hidden stream is contiguous. Do not broadcast a
        # vocabulary projection over many tiny [block_size, hidden] matrices.
        logits = (cached_draft_logits if cached_draft_logits is not None
                  else self._project_draft(hidden, head_weight))
        vocab = logits.shape[-1]
        speculators = self.loss_recipe == DSparkLossRecipe.SPECULATORS_REDHAT_V1
        cute_loss = (speculators and self._use_l1_kernel_optimizations
                     and use_cutedsl_speculators_loss(logits, cached_target_logits,
                                                   indexed=cached_target_positions is not None))
        markov = self.draft_model.markov_head
        prev_emb = None
        fused_correct = None
        if markov is not None:
            if (cute_loss and logits.numel() // vocab >= 256 and vocab % 8 == 0
                    and markov.markov_rank % 8 == 0 and markov.markov_w2.weight.is_contiguous()
                    and markov.markov_w2.weight.dtype == logits.dtype):
                from aspec.kernels.cutedsl.speculators_loss import markov_residual_projection

                prev_emb = markov.get_prev_embeddings(prev_ids)
                logits = markov_residual_projection(logits, prev_emb, markov.markov_w2.weight)
                calls = self.l1_kernel_invocations
                calls["cutedsl_markov_projection"] = calls.get("cutedsl_markov_projection", 0) + 1
            else:
                logits = markov.apply_block_logits(logits, token_ids=prev_ids)
        if not speculators:
            ce = F.cross_entropy(logits.reshape(-1, vocab), target_ids.reshape(-1),
                                 reduction="none").view_as(weights)
        distance_num = logits.new_zeros((), dtype=torch.float32)
        accept_rate = None
        if aligned_target_hidden is not None:
            # A long prompt can contain a short supervised region. Many anchors
            # then share teacher positions even when projecting the full context
            # would cost more than projecting all query rows.
            # Small teacher projections do not amortize sorting and its host
            # synchronization on SM100. Keep its regular CuTeDSL head path.
            if (cute_loss and teacher_context is not None
                    and torch.cuda.get_device_capability(logits.device) == (9, 0)):
                context, positions = teacher_context
                unique, inverse = torch.unique(positions.reshape(-1), return_inverse=True)
                # Small reductions cost more in the indexed path on Hopper.
                if inverse.numel() - unique.numel() >= 64:
                    cached_target_logits = F.linear(context[0].index_select(0, unique), head_weight)[None]
                    cached_target_positions = inverse.view_as(positions)
                    self.loss_head_cached_context_tokens_observed = unique.numel()
                    self.loss_head_cached_teacher_blocks_observed = hidden.shape[1]
            indexed_teacher = (
                cached_target_positions is not None and (cute_loss or (
                    not speculators and not self.l1_sampling_enabled and self._use_l1_kernel_optimizations
                    and use_sm90_tiled_l1(logits, cached_target_logits, True)
                ))
            )
            target_indices = None
            if indexed_teacher:
                batch, context, _ = cached_target_logits.shape
                target_indices = cached_target_positions.reshape(-1)
                if batch > 1:
                    offsets = torch.arange(batch, device=logits.device, dtype=torch.int64) * context
                    target_indices = (cached_target_positions.flatten(1) + offsets[:, None]).reshape(-1)
                target_logits = cached_target_logits.view(-1, vocab)
            elif cached_target_positions is not None:
                positions = cached_target_positions.flatten(1).unsqueeze(-1)
                target_logits = cached_target_logits.gather(
                    1, positions.expand(-1, -1, vocab)
                ).view_as(logits)
            else:
                target_logits = cached_target_logits if cached_target_logits is not None else F.linear(
                    aligned_target_hidden.reshape(-1, aligned_target_hidden.shape[-1]), head_weight
                ).view_as(logits)
            if cute_loss and not target_logits.requires_grad and target_logits.dtype == logits.dtype:
                from aspec.kernels.cutedsl.speculators_loss import speculators_cutedsl_loss

                ce, distance, target_ids, fused_correct = speculators_cutedsl_loss(
                    logits, target_logits, target_indices)
                self.l1_loss_backend = "cutedsl_ce_tv"
                kernel = ("indexed_" if indexed_teacher else "") + self.l1_loss_backend
                calls = self.l1_kernel_invocations
                calls[kernel] = calls.get(kernel, 0) + 1
            elif speculators:
                ce, distance, target_ids = speculators_token_losses(logits, target_logits)
                self.l1_loss_backend = "torch_compiled_tv"
            elif not self.l1_sampling_enabled and (
                indexed_teacher or use_sm90_tiled_l1(logits, target_logits)
            ):
                from aspec.models.ops.tiled_l1 import tiled_l1_from_logits

                distance = tiled_l1_from_logits(logits, target_logits, target_indices=target_indices,
                                                _replay_cache=loss_cache)
                self.l1_loss_backend = "tiled_fp32"
                kernel = ("indexed_" if indexed_teacher else "") + self.l1_loss_backend
                self.l1_kernel_invocations[kernel] = self.l1_kernel_invocations.get(kernel, 0) + 1
            else:
                distance = (compiled_l1_from_logits(logits, target_logits, *self.l1_sampling)
                            if self.l1_sampling_enabled else compiled_l1_from_logits(logits, target_logits))
                self.l1_loss_backend = "torch_compiled"
            if self.l1_loss_alpha > 0:
                distance_num = (distance * weights).sum()
            accept_rate = 1.0 - distance if speculators else (1.0 - 0.5 * distance).clamp(0.0, 1.0)
        ce_num = (ce * weights).sum()
        conf_num = logits.new_zeros((), dtype=torch.float32)
        if self.draft_model.confidence_head is not None and self.confidence_head_alpha > 0:
            if self.draft_model.confidence_head_with_markov:
                # Keep the two embedding backward reductions independent. Sharing
                # this lookup changes BF16 scatter/add rounding for repeated IDs.
                prev_emb = markov.get_prev_embeddings(prev_ids).to(hidden.dtype)
                conf_features = torch.cat([hidden, prev_emb], dim=-1)
            else:
                conf_features = hidden
            prediction = self.draft_model.confidence_head(conf_features)
            confidence_target = accept_rate.detach()
            if speculators:
                confidence_target = confidence_target.to(prediction.dtype)
            conf_num = (F.binary_cross_entropy_with_logits(
                prediction.float(), confidence_target.float(), reduction="none"
            ) * (weights if confidence_weights is None else confidence_weights)).sum()
        with torch.no_grad():
            correct = ((logits.argmax(-1) == target_ids) if fused_correct is None else fused_correct) & (eval_mask > 0.5)
            position_loss = (ce * eval_mask).sum((0, 1))
            position_correct = correct.float().sum((0, 1))
            acceptance_totals = (
                F.pad(acceptance_statistics(
                    accept_rate[..., self.prediction_start:], eval_mask[..., self.prediction_start:]
                ), (self.prediction_start, 0))
                if accept_rate is not None else logits.new_zeros(
                    (2, self.block_size + 1), dtype=torch.float32,
                )
            )
        return ce_num, distance_num, conf_num, position_loss, position_correct, acceptance_totals

    def _flatten_cached_teacher_targets(self, cached_target_logits, cached_target_positions):
        batch, context, vocab = cached_target_logits.shape
        positions = cached_target_positions.to(
            device=cached_target_logits.device, dtype=torch.int64
        )
        target_indices = positions.reshape(-1)
        if batch > 1:
            offsets = torch.arange(
                batch, device=target_indices.device, dtype=torch.int64
            ) * context
            target_indices = (
                positions.flatten(1) + offsets[:, None]
            ).reshape(-1)
        return cached_target_logits.view(-1, vocab), target_indices

    def _vat_prediction_terms(
        self, hidden, target_ids, prev_ids, head_weight, aligned_target_hidden,
        eval_mask, weights, cached_target_logits=None, cached_draft_logits=None,
        cached_target_positions=None, loss_cache=None, confidence_weights=None,
    ):
        """VAT-weighted DSpark head terms for one bounded block slice."""
        if aligned_target_hidden is None and cached_target_logits is None:
            raise ValueError(
                "DSpark VAT requires target last_hidden_states or precomputed "
                "teacher logits"
            )
        logits = (cached_draft_logits if cached_draft_logits is not None
                  else self._project_draft(hidden, head_weight))
        if self.draft_model.markov_head is not None:
            logits = self.draft_model.markov_head.apply_block_logits(logits, token_ids=prev_ids)
        vocab = logits.shape[-1]
        logits_flat = logits.reshape(-1, vocab)

        indexed_teacher = (
            not self.l1_sampling_enabled
            and self.l1_loss_alpha > 0
            and self._use_l1_kernel_optimizations
            and cached_target_positions is not None
            and cached_target_logits is not None
            and use_vat_tiled_l1(logits, cached_target_logits, True)
        )
        target_indices = None
        tiled_teacher = None
        l1 = None
        match = None
        target_rows = None
        kl_rows = None
        if indexed_teacher:
            tiled_teacher, target_indices = self._flatten_cached_teacher_targets(
                cached_target_logits, cached_target_positions
            )
            from aspec.models.ops.tiled_l1 import tiled_l1_and_match_from_logits

            l1, match = tiled_l1_and_match_from_logits(
                logits,
                tiled_teacher,
                target_indices=target_indices,
                _replay_cache=loss_cache,
            )
            match = match.view(logits.shape[:-1])
            self.l1_loss_backend = "tiled_fp32"
            self.l1_kernel_invocations["indexed_match_tiled_fp32"] = (
                self.l1_kernel_invocations.get("indexed_match_tiled_fp32", 0) + 1
            )
            target_rows = None
        elif self.l1_loss_alpha > 0:
            if cached_target_positions is not None:
                positions = cached_target_positions.flatten(1).unsqueeze(-1)
                target_rows = cached_target_logits.gather(
                    1, positions.expand(-1, -1, vocab)
                ).view_as(logits).reshape(-1, vocab)
            elif cached_target_logits is not None:
                target_rows = cached_target_logits.reshape(-1, vocab)
            else:
                target_rows = F.linear(
                    aligned_target_hidden.reshape(-1, aligned_target_hidden.shape[-1]),
                    head_weight,
                )
            if not self.l1_sampling_enabled:
                target_view = target_rows.view_as(logits)
                if (
                    self._use_l1_kernel_optimizations
                    and use_vat_tiled_l1(logits, target_view)
                ):
                    from aspec.models.ops.tiled_l1 import tiled_l1_and_match_from_logits

                    l1, match = tiled_l1_and_match_from_logits(
                        logits, target_view, _replay_cache=loss_cache
                    )
                    match = match.view(logits.shape[:-1])
                    self.l1_loss_backend = "tiled_fp32"
                    self.l1_kernel_invocations["match_tiled_fp32"] = (
                        self.l1_kernel_invocations.get("match_tiled_fp32", 0) + 1
                    )
            if match is None:
                teacher_top1 = target_rows.argmax(-1).view(logits.shape[:-1])
                match = logits.detach().argmax(-1) == teacher_top1
        else:
            # KD and accept-only VAT paths must not expand whole query teacher logits.
            visible_active = (
                eval_mask.reshape(-1) > 0.5
            ).nonzero(as_tuple=False).flatten()
            if cached_target_positions is not None and cached_target_logits is not None:
                if self.vat_kd_weight > 0:
                    teacher_table, target_indices = self._flatten_cached_teacher_targets(
                        cached_target_logits, cached_target_positions
                    )
                    kl_rows, match_rows = chunked_indexed_kl_and_match(
                        logits_flat,
                        teacher_table,
                        target_indices,
                        temperature=self.vat_kd_temperature,
                        chunk_rows=self.vat_chunk_size,
                        active=visible_active,
                    )
                    match = match_rows.view(logits.shape[:-1])
                else:
                    teacher_top1_table = cached_target_logits.argmax(-1)
                    positions = cached_target_positions.to(
                        device=teacher_top1_table.device, dtype=torch.int64
                    )
                    teacher_top1 = torch.gather(
                        teacher_top1_table,
                        1,
                        positions.reshape(teacher_top1_table.shape[0], -1),
                    ).view_as(eval_mask)
                    match = logits.detach().argmax(-1) == teacher_top1
            elif cached_target_logits is not None:
                if self.vat_kd_weight > 0:
                    target_rows = cached_target_logits.reshape(-1, vocab)
                    kl_rows = chunked_kl_from_logits(
                        logits_flat,
                        target_rows,
                        temperature=self.vat_kd_temperature,
                        chunk_rows=self.vat_chunk_size,
                        active=visible_active,
                    )
                match = (
                    logits.detach().argmax(-1)
                    == cached_target_logits.argmax(-1).view_as(eval_mask)
                )
            else:
                kl_rows, match_rows = chunked_teacher_kl_and_match(
                    logits_flat,
                    aligned_target_hidden.reshape(-1, aligned_target_hidden.shape[-1]),
                    head_weight,
                    temperature=self.vat_kd_temperature,
                    chunk_rows=self.vat_chunk_size,
                    active=visible_active,
                    compute_kl=self.vat_kd_weight > 0,
                )
                match = match_rows.view(logits.shape[:-1])
        accepted, vis_prefix = self.vat_objective.accepted(match, eval_mask)
        vat_weights = self.vat_objective.weights(accepted, dtype=eval_mask.dtype)
        objective_weights = eval_mask * vat_weights
        flat_weights = objective_weights.reshape(-1)
        total_weight = flat_weights.sum()

        ce = F.cross_entropy(
            logits_flat, target_ids.reshape(-1), reduction="none"
        ).view_as(objective_weights)
        ce_num = (ce * objective_weights).sum()
        l1_num = logits.new_zeros((), dtype=torch.float32)
        accept_rate = None
        if self.l1_loss_alpha > 0:
            if l1 is None:
                target_view = target_rows.view_as(logits)
                if (
                    self._use_l1_kernel_optimizations
                    and not self.l1_sampling_enabled
                    and use_sm90_tiled_l1(logits, target_view)
                ):
                    from aspec.models.ops.tiled_l1 import tiled_l1_from_logits

                    l1 = tiled_l1_from_logits(
                        logits,
                        target_view,
                        _replay_cache=loss_cache,
                    )
                    self.l1_loss_backend = "tiled_fp32"
                    self.l1_kernel_invocations["tiled_fp32"] = (
                        self.l1_kernel_invocations.get("tiled_fp32", 0) + 1
                    )
                else:
                    l1 = (
                        compiled_l1_from_logits(
                            logits, target_view, *self.l1_sampling
                        )
                        if self.l1_sampling_enabled
                        else compiled_l1_from_logits(logits, target_view)
                    )
                    self.l1_loss_backend = "torch_compiled"
            l1_num = (l1 * objective_weights).sum()
            accept_rate = (1.0 - 0.5 * l1).clamp(0.0, 1.0)

        kd_num = logits.new_zeros((), dtype=torch.float32)
        if self.vat_kd_weight > 0:
            if kl_rows is None:
                if target_rows is None:
                    raise RuntimeError(
                        "DSpark VAT KD requires teacher logits or bounded projection"
                    )
                active_rows = (
                    objective_weights.reshape(-1) > 0
                ).nonzero(as_tuple=False).flatten()
                kl_rows = chunked_kl_from_logits(
                    logits_flat,
                    target_rows,
                    temperature=self.vat_kd_temperature,
                    chunk_rows=self.vat_chunk_size,
                    active=active_rows,
                )
            kd_num = (kl_rows * flat_weights).sum()

        conf_num = logits.new_zeros((), dtype=torch.float32)
        conf_den = logits.new_zeros((), dtype=torch.float32)
        if self.draft_model.confidence_head is not None:
            accept_supervision = self.vat_objective.accept_supervision(vis_prefix)
            conf_den = accept_supervision.sum().to(dtype=logits.dtype)
            conf_grad_enabled = self.vat_accept_head_weight > 0
            with torch.set_grad_enabled(
                torch.is_grad_enabled() and conf_grad_enabled
            ):
                if self.draft_model.confidence_head_with_markov:
                    # Keep the two embedding backward reductions independent. Sharing
                    # this lookup changes BF16 scatter/add rounding for repeated IDs.
                    prev_emb = self.draft_model.markov_head.get_prev_embeddings(
                        prev_ids
                    ).to(hidden.dtype)
                    conf_features = torch.cat([hidden, prev_emb], dim=-1)
                else:
                    conf_features = hidden
                prediction = self.draft_model.confidence_head(conf_features).float()
                labels = self.vat_objective.dspark_labels(accepted)
                conf_bce = F.binary_cross_entropy_with_logits(
                    prediction, labels, reduction="none"
                )
                conf_num = (
                    conf_bce * accept_supervision.to(conf_bce.dtype)
                ).sum()

        cov_num = logits.new_zeros((), dtype=torch.float32)
        if self.vat_self_cov_weight > 0:
            positions = torch.arange(self.block_size, device=logits.device)
            relative = (positions - self.prediction_start).clamp_min(0)
            tail = vis_prefix & (relative.unsqueeze(0) >= accepted.unsqueeze(-1))
            tail = tail & (eval_mask > 0.5)
            cov_rows = tail.reshape(-1).nonzero(as_tuple=False).flatten()
            nll_rows = chunked_target_nll(
                logits_flat,
                target_ids.reshape(-1),
                active=cov_rows,
                floor=self.vat_self_cov_floor,
                chunk_rows=self.vat_chunk_size,
            )
            nll = nll_rows.view(logits.shape[:-1])
            coverage = vat_self_coverage(nll, tail)
            cov_num = (coverage * objective_weights).sum()

        with torch.no_grad():
            correct = (logits.argmax(-1) == target_ids) & (eval_mask > 0.5)
            position_loss = (ce * eval_mask).sum((0, 1))
            position_correct = correct.float().sum((0, 1))
            if accept_rate is not None:
                acceptance_totals = F.pad(
                    acceptance_statistics(
                        accept_rate[..., self.prediction_start:],
                        eval_mask[..., self.prediction_start:],
                    ),
                    (self.prediction_start, 0),
                )
            else:
                acceptance_totals = logits.new_zeros(
                    (2, self.block_size + 1), dtype=torch.float32
                )
            valid_blocks = vis_prefix.any(dim=-1)
            mean_accepted_num = (accepted.float() * valid_blocks.float()).sum()
            mean_accepted_den = valid_blocks.sum().float()
        return (
            ce_num, l1_num, conf_num, position_loss, position_correct,
            acceptance_totals, kd_num, cov_num, total_weight,
            objective_weights.detach(), mean_accepted_num.detach(),
            mean_accepted_den.detach(), conf_den.detach(),
        )
