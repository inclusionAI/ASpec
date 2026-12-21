# Copyright 2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verification-Aware Training (VAT) objective primitives.

VAT reconstructs each block's greedy accepted prefix from Draft/Target top-1
matches, uses that prefix to shape per-position decay weights, and aligns a
training-time acceptance head with greedy prefix survival.  The helpers here
are pure (apart from the chunked autograd functions) so the mask/weight
semantics are directly testable on CPU.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from aspec.config.draft_algorithm import (
    VAT_KD_TEMPERATURE_MAX,
    VAT_KD_TEMPERATURE_MIN,
    validate_vat_kd_temperature,
)

_VALID_ACCEPT_MODES = {"greedy"}


def vat_visible_prefix(visible: torch.Tensor, prediction_start: int = 0) -> torch.Tensor:
    """Return the contiguous visible prefix over supervised block positions.

    ``visible`` is a boolean ``[..., block_size]`` mask of valid in-document,
    supervised label positions (and kept blocks).  Positions before
    ``prediction_start`` are excluded before the cumulative product so an
    anchor/known slot cannot truncate the supervised suffix.
    """
    if visible.ndim < 1:
        raise ValueError("VAT visibility mask must have at least one dimension")
    block_size = visible.shape[-1]
    if isinstance(prediction_start, bool) or not isinstance(prediction_start, int):
        raise ValueError("VAT prediction_start must be an integer")
    if not 0 <= prediction_start <= block_size:
        raise ValueError(
            f"VAT prediction_start={prediction_start} is outside [0, {block_size}]"
        )
    mask = visible.bool()
    if prediction_start == block_size:
        return torch.zeros_like(mask)
    active = mask[..., prediction_start:].to(torch.int32).cumprod(dim=-1).bool()
    if prediction_start == 0:
        return active
    head = torch.zeros_like(mask[..., :prediction_start])
    return torch.cat((head, active), dim=-1)


def vat_accepted_lengths(
    match: torch.Tensor,
    visible_prefix: torch.Tensor,
    prediction_start: int = 0,
) -> torch.Tensor:
    """Compute greedy accepted prefix lengths per block.

    ``accepted = sum_j prod_{i<=j}(match_i & visible_i)`` over active block
    slots.  Invisible or mismatching positions terminate survival.
    """
    if match.shape != visible_prefix.shape:
        raise ValueError("VAT match and visibility must share a shape")
    block_size = match.shape[-1]
    if not 0 <= prediction_start <= block_size:
        raise ValueError(
            f"VAT prediction_start={prediction_start} is outside [0, {block_size}]"
        )
    if prediction_start == block_size:
        return torch.zeros(
            match.shape[:-1], dtype=torch.long, device=match.device
        )
    effective = (
        match.bool() & visible_prefix.bool()
    )[..., prediction_start:]
    survival = effective.to(torch.int32).cumprod(dim=-1)
    return survival.sum(dim=-1, dtype=torch.long)


def vat_position_weights(
    accepted: torch.Tensor,
    *,
    block_size: int,
    prediction_start: int = 0,
    gamma: float | None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Position weights ``exp(-max(j - accepted, 0) / gamma)``.

    ``j`` is the slot offset from ``prediction_start`` and ``accepted`` is the
    greedy accepted length.  Non-positive/None ``gamma`` follows the existing
    decay convention and yields uniform weights.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("VAT block_size must be a positive integer")
    if not 0 <= prediction_start <= block_size:
        raise ValueError(
            f"VAT prediction_start={prediction_start} is outside [0, {block_size}]"
        )
    output_dtype = dtype or torch.float32
    positions = torch.arange(block_size, device=accepted.device)
    relative = (positions - prediction_start).clamp_min(0).float()
    accepted_float = accepted.to(device=accepted.device, dtype=torch.float32)
    if gamma is None or gamma <= 0:
        shape = (*accepted.shape, block_size)
        return torch.ones(shape, device=accepted.device, dtype=output_dtype)
    exponent = (relative - accepted_float.unsqueeze(-1)).clamp_min(0)
    decay = torch.exp(-exponent / float(gamma))
    weights = torch.where(exponent == 0, torch.ones_like(decay), decay)
    return weights.to(dtype=output_dtype)


def vat_accept_supervision(
    visible_prefix: torch.Tensor,
    prediction_start: int = 0,
) -> torch.Tensor:
    """Visible prediction positions supervised by the verification head.

    VAT averages the verification-head BCE over all K prediction positions,
    including positions at and after the first rejection whose labels are 0.
    """
    if visible_prefix.ndim < 1:
        raise ValueError("VAT visibility mask must have at least one dimension")
    block_size = visible_prefix.shape[-1]
    if isinstance(prediction_start, bool) or not isinstance(prediction_start, int):
        raise ValueError("VAT prediction_start must be an integer")
    if not 0 <= prediction_start <= block_size:
        raise ValueError(
            f"VAT prediction_start={prediction_start} is outside [0, {block_size}]"
        )
    positions = torch.arange(block_size, device=visible_prefix.device)
    return visible_prefix.bool() & (positions >= prediction_start)


def vat_dflash_accept_labels(
    accepted: torch.Tensor,
    *,
    block_size: int,
    prediction_start: int = 0,
) -> torch.Tensor:
    """VAT prefix-survival labels ``1{j < accepted}`` relative to prediction_start."""
    positions = torch.arange(block_size, device=accepted.device)
    relative = (positions - prediction_start).clamp_min(0)
    return (relative < accepted.unsqueeze(-1)).float()


def vat_self_coverage(
    nll: torch.Tensor,
    tail_mask: torch.Tensor,
) -> torch.Tensor:
    """Floor-clipped NLL prefix sum over unaccepted continuation positions."""
    tail = tail_mask.to(dtype=nll.dtype, device=nll.device)
    return torch.cumsum(nll * tail, dim=-1) * tail


class VATObjective:
    """Configured VAT mask/weight recipe shared by DFlash and DSpark."""

    def __init__(
        self,
        *,
        block_size: int,
        prediction_start: int = 0,
        gamma: float | None,
        accept_mode: str = "greedy",
    ):
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("VAT block_size must be a positive integer")
        if isinstance(prediction_start, bool) or not isinstance(prediction_start, int):
            raise ValueError("VAT prediction_start must be an integer")
        if not 0 <= prediction_start <= block_size:
            raise ValueError(
                f"VAT prediction_start={prediction_start} is outside [0, {block_size}]"
            )
        if gamma is not None and (
            isinstance(gamma, bool)
            or not isinstance(gamma, (int, float))
            or not math.isfinite(float(gamma))
        ):
            raise ValueError("VAT gamma must be finite or None")
        accept_mode = str(accept_mode).lower()
        if accept_mode not in _VALID_ACCEPT_MODES:
            valid = ", ".join(sorted(_VALID_ACCEPT_MODES))
            raise ValueError(
                f"Unsupported VAT accept_mode={accept_mode!r}; expected one of {valid}"
            )
        self.block_size = block_size
        self.prediction_start = prediction_start
        self.gamma = None if gamma is None else float(gamma)
        self.accept_mode = accept_mode

    def visibility(self, visible: torch.Tensor) -> torch.Tensor:
        return vat_visible_prefix(visible, self.prediction_start)

    def accepted(
        self, match: torch.Tensor, visible: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visible_prefix = self.visibility(visible)
        return (
            vat_accepted_lengths(match, visible_prefix, self.prediction_start),
            visible_prefix,
        )

    def weights(
        self, accepted: torch.Tensor, *, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return vat_position_weights(
            accepted,
            block_size=self.block_size,
            prediction_start=self.prediction_start,
            gamma=self.gamma,
            dtype=dtype,
        )

    def accept_supervision(
        self, visible_prefix: torch.Tensor
    ) -> torch.Tensor:
        return vat_accept_supervision(
            visible_prefix, self.prediction_start
        )

    def dflash_labels(self, accepted: torch.Tensor) -> torch.Tensor:
        return vat_dflash_accept_labels(
            accepted,
            block_size=self.block_size,
            prediction_start=self.prediction_start,
        )

    def dspark_labels(self, accepted: torch.Tensor) -> torch.Tensor:
        return vat_dflash_accept_labels(
            accepted,
            block_size=self.block_size,
            prediction_start=self.prediction_start,
        )


def _vat_projection_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden.dtype == torch.float64 or weight.dtype == torch.float64:
        return torch.float64
    device_type = hidden.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return torch.promote_types(hidden.dtype, weight.dtype)


def _use_fused_vat_teacher_kl(draft_logits, hidden, weight, temperature) -> bool:
    from aspec.models.ops.jetspec_kl import (
        _MAX_EXACT_ARGMAX_VOCAB,
        use_fused_jetspec_kl,
    )

    projected_dtype = _vat_projection_dtype(hidden, weight)
    return (
        use_fused_jetspec_kl(draft_logits, weight, projected_dtype, temperature)
        and hidden.is_cuda
        and hidden.device == draft_logits.device
        and draft_logits.shape[1] <= _MAX_EXACT_ARGMAX_VOCAB
    )


class _ChunkedTeacherKLAndMatchFused(torch.autograd.Function):
    """Fused Triton KL+top-1 match over bounded teacher-projection chunks."""

    @staticmethod
    def forward(ctx, draft_logits, hidden, weight, temperature, chunk_rows, active):
        from aspec.models.ops.jetspec_kl import _forward_from_logits, _validate

        device_type = hidden.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(device_type)
        rows = draft_logits.shape[0]
        kl = draft_logits.new_zeros(rows, dtype=torch.float32)
        match = torch.zeros(rows, dtype=torch.bool, device=draft_logits.device)
        norms = draft_logits.new_zeros((rows, 4), dtype=torch.float32)
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            if row_ids.numel() == 0:
                continue
            teacher = F.linear(hidden.index_select(0, row_ids), weight).contiguous()
            draft = draft_logits.index_select(0, row_ids).contiguous()
            _validate(draft, teacher, temperature)
            chunk_kl, chunk_norms, chunk_match = _forward_from_logits(
                draft, teacher, temperature, with_match=True
            )
            kl.index_put_((row_ids,), chunk_kl)
            norms.index_put_((row_ids,), chunk_norms)
            match.index_put_((row_ids,), chunk_match)
        ctx.save_for_backward(draft_logits, hidden, weight, active, norms)
        ctx.temperature = float(temperature)
        ctx.chunk_rows = int(chunk_rows)
        ctx.mark_non_differentiable(match)
        return kl, match

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_kl, grad_match):
        from aspec.models.ops.jetspec_kl import _backward_from_logits

        del grad_match
        draft_logits, hidden, weight, active, norms = ctx.saved_tensors
        gradient = torch.zeros_like(draft_logits)
        device_type = hidden.device.type
        with torch.autocast(
            device_type=device_type,
            dtype=ctx.autocast_dtype,
            enabled=ctx.autocast_enabled,
        ):
            for start in range(0, active.numel(), ctx.chunk_rows):
                row_ids = active[start:start + ctx.chunk_rows]
                if row_ids.numel() == 0:
                    continue
                teacher = F.linear(
                    hidden.index_select(0, row_ids), weight
                ).contiguous()
                draft = draft_logits.index_select(0, row_ids).contiguous()
                chunk_norms = norms.index_select(0, row_ids).contiguous()
                scale = grad_kl.index_select(0, row_ids).contiguous()
                chunk_grad = _backward_from_logits(
                    draft, teacher, chunk_norms, scale, ctx.temperature
                )
                gradient.index_put_((row_ids,), chunk_grad.to(gradient.dtype))
        return gradient, None, None, None, None, None


class _ChunkedTeacherKLAndMatch(torch.autograd.Function):
    """Forward KL(q||p) * T^2 and top-1 matches with bounded vocab chunks."""

    @staticmethod
    def forward(ctx, draft_logits, hidden, weight, temperature, chunk_rows, active):
        rows, vocab = draft_logits.shape
        kl = draft_logits.new_zeros(rows, dtype=torch.float32)
        match = torch.zeros(rows, dtype=torch.bool, device=draft_logits.device)
        device_type = hidden.device.type
        ctx.autocast_enabled = torch.is_autocast_enabled(device_type)
        ctx.autocast_dtype = torch.get_autocast_dtype(device_type)
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            if row_ids.numel() == 0:
                continue
            teacher = F.linear(hidden.index_select(0, row_ids), weight)
            draft = draft_logits.index_select(0, row_ids)
            match.index_put_(
                (row_ids,),
                (draft.argmax(-1) == teacher.argmax(-1)),
            )
            log_p = F.log_softmax(teacher.float() / temperature, dim=-1)
            log_q = F.log_softmax(draft.float() / temperature, dim=-1)
            chunk = (
                F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
                * (temperature * temperature)
            )
            kl.index_put_((row_ids,), chunk)
        ctx.save_for_backward(draft_logits, hidden, weight, active)
        ctx.temperature = float(temperature)
        ctx.chunk_rows = int(chunk_rows)
        ctx.mark_non_differentiable(match)
        return kl, match

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_kl, grad_match):
        draft_logits, hidden, weight, active = ctx.saved_tensors
        gradient = torch.zeros_like(draft_logits)
        temperature = ctx.temperature
        device_type = hidden.device.type
        with torch.autocast(
            device_type=device_type,
            dtype=ctx.autocast_dtype,
            enabled=ctx.autocast_enabled,
        ):
            for start in range(0, active.numel(), ctx.chunk_rows):
                row_ids = active[start:start + ctx.chunk_rows]
                if row_ids.numel() == 0:
                    continue
                teacher = F.linear(hidden.index_select(0, row_ids), weight)
                draft = draft_logits.index_select(0, row_ids)
                p = F.softmax(teacher.float() / temperature, dim=-1)
                q = F.softmax(draft.float() / temperature, dim=-1)
                scale = grad_kl.index_select(0, row_ids).float()
                gradient.index_put_(
                    (row_ids,),
                    ((q - p) * temperature * scale.unsqueeze(-1)).to(gradient.dtype),
                )
        return gradient, None, None, None, None, None


def chunked_teacher_kl_and_match(
    draft_logits: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    temperature: float,
    chunk_rows: int,
    active: torch.Tensor,
    compute_kl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-row ``KL(q||p) * T^2`` and greedy top-1 matches.

    Target logits are projected inside bounded vocabulary chunks.  Backward
    recomputes one chunk at a time instead of retaining whole-row logits.
    """
    if draft_logits.ndim != 2 or hidden.ndim != 2:
        raise ValueError("VAT teacher projection expects 2D Draft logits and hidden states")
    if hidden.requires_grad or weight.requires_grad:
        raise ValueError(
            "VAT teacher projection requires frozen hidden states and head weight"
        )
    if chunk_rows < 1:
        raise ValueError("VAT chunk_size must be a positive integer")
    temperature = validate_vat_kd_temperature(temperature)
    if not compute_kl:
        with torch.no_grad():
            rows = draft_logits.shape[0]
            match = torch.zeros(rows, dtype=torch.bool, device=draft_logits.device)
            for start in range(0, active.numel(), chunk_rows):
                row_ids = active[start:start + chunk_rows]
                if row_ids.numel() == 0:
                    continue
                teacher = F.linear(hidden.index_select(0, row_ids), weight)
                draft = draft_logits.index_select(0, row_ids)
                match.index_put_(
                    (row_ids,),
                    (draft.argmax(-1) == teacher.argmax(-1)),
                )
        return draft_logits.new_zeros(rows, dtype=torch.float32), match
    if active.numel() > 0 and _use_fused_vat_teacher_kl(
        draft_logits, hidden, weight, temperature
    ):
        return _ChunkedTeacherKLAndMatchFused.apply(
            draft_logits, hidden, weight, float(temperature), int(chunk_rows), active
        )
    return _ChunkedTeacherKLAndMatch.apply(
        draft_logits, hidden, weight, float(temperature), int(chunk_rows), active
    )


def _use_fused_vat_indexed_kl(draft_logits, teacher_logits, temperature) -> bool:
    from aspec.models.ops.jetspec_kl import (
        _MAX_EXACT_ARGMAX_VOCAB,
        _triton_unavailable,
    )

    return (
        not _triton_unavailable()
        and not torch.compiler.is_compiling()
        and draft_logits.is_cuda
        and teacher_logits.is_cuda
        and draft_logits.device == teacher_logits.device
        and draft_logits.dtype == torch.bfloat16
        and teacher_logits.dtype == torch.bfloat16
        and draft_logits.ndim == 2
        and draft_logits.numel() > 0
        and draft_logits.is_contiguous()
        and draft_logits.shape[1] <= _MAX_EXACT_ARGMAX_VOCAB
        and VAT_KD_TEMPERATURE_MIN <= temperature <= VAT_KD_TEMPERATURE_MAX
    )


class _ChunkedIndexedKLAndMatchFused(torch.autograd.Function):
    """Fused Triton KL+match over indexed teacher logits, one bounded chunk at a time."""

    @staticmethod
    def forward(ctx, draft_logits, teacher_logits, target_indices,
                temperature, chunk_rows, active):
        from aspec.models.ops.jetspec_kl import _forward_from_logits, _validate

        rows = draft_logits.shape[0]
        kl = draft_logits.new_zeros(rows, dtype=torch.float32)
        match = torch.zeros(rows, dtype=torch.bool, device=draft_logits.device)
        norms = draft_logits.new_zeros((rows, 4), dtype=torch.float32)
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            if row_ids.numel() == 0:
                continue
            teacher_rows = target_indices.index_select(0, row_ids)
            teacher = teacher_logits.index_select(0, teacher_rows).contiguous()
            draft = draft_logits.index_select(0, row_ids).contiguous()
            _validate(draft, teacher, temperature)
            chunk_kl, chunk_norms, chunk_match = _forward_from_logits(
                draft, teacher, temperature, with_match=True
            )
            kl.index_put_((row_ids,), chunk_kl)
            norms.index_put_((row_ids,), chunk_norms)
            match.index_put_((row_ids,), chunk_match)
        ctx.save_for_backward(
            draft_logits, teacher_logits, target_indices, active, norms
        )
        ctx.temperature = float(temperature)
        ctx.chunk_rows = int(chunk_rows)
        ctx.mark_non_differentiable(match)
        return kl, match

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_kl, grad_match):
        from aspec.models.ops.jetspec_kl import _backward_from_logits

        del grad_match
        draft_logits, teacher_logits, target_indices, active, norms = ctx.saved_tensors
        gradient = torch.zeros_like(draft_logits)
        for start in range(0, active.numel(), ctx.chunk_rows):
            row_ids = active[start:start + ctx.chunk_rows]
            if row_ids.numel() == 0:
                continue
            teacher_rows = target_indices.index_select(0, row_ids)
            teacher = teacher_logits.index_select(0, teacher_rows).contiguous()
            draft = draft_logits.index_select(0, row_ids).contiguous()
            chunk_norms = norms.index_select(0, row_ids).contiguous()
            scale = grad_kl.index_select(0, row_ids).contiguous()
            chunk_grad = _backward_from_logits(
                draft, teacher, chunk_norms, scale, ctx.temperature
            )
            gradient.index_put_((row_ids,), chunk_grad.to(gradient.dtype))
        return gradient, None, None, None, None, None


class _ChunkedIndexedKLAndMatch(torch.autograd.Function):
    """Forward KL(q||p) * T^2 and top-1 match from indexed teacher logits."""

    @staticmethod
    def forward(ctx, draft_logits, teacher_logits, target_indices,
                temperature, chunk_rows, active):
        rows = draft_logits.shape[0]
        kl = draft_logits.new_zeros(rows, dtype=torch.float32)
        match = torch.zeros(rows, dtype=torch.bool, device=draft_logits.device)
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            if row_ids.numel() == 0:
                continue
            teacher_rows = target_indices.index_select(0, row_ids)
            teacher = teacher_logits.index_select(0, teacher_rows)
            draft = draft_logits.index_select(0, row_ids)
            match.index_put_(
                (row_ids,), draft.argmax(-1) == teacher.argmax(-1)
            )
            log_p = F.log_softmax(teacher.float() / temperature, dim=-1)
            log_q = F.log_softmax(draft.float() / temperature, dim=-1)
            chunk = (
                F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
                * (temperature * temperature)
            )
            kl.index_put_((row_ids,), chunk)
        ctx.save_for_backward(draft_logits, teacher_logits, target_indices, active)
        ctx.temperature = float(temperature)
        ctx.chunk_rows = int(chunk_rows)
        ctx.mark_non_differentiable(match)
        return kl, match

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_kl, grad_match):
        del grad_match
        draft_logits, teacher_logits, target_indices, active = ctx.saved_tensors
        gradient = torch.zeros_like(draft_logits)
        temperature = ctx.temperature
        for start in range(0, active.numel(), ctx.chunk_rows):
            row_ids = active[start:start + ctx.chunk_rows]
            if row_ids.numel() == 0:
                continue
            teacher_rows = target_indices.index_select(0, row_ids)
            teacher = teacher_logits.index_select(0, teacher_rows)
            draft = draft_logits.index_select(0, row_ids)
            p = F.softmax(teacher.float() / temperature, dim=-1)
            q = F.softmax(draft.float() / temperature, dim=-1)
            scale = grad_kl.index_select(0, row_ids).float()
            gradient.index_put_(
                (row_ids,),
                ((q - p) * temperature * scale.unsqueeze(-1)).to(gradient.dtype),
            )
        return gradient, None, None, None, None, None


def chunked_indexed_kl_and_match(
    draft_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target_indices: torch.Tensor,
    *,
    temperature: float,
    chunk_rows: int,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return KL and greedy top-1 match from indexed teacher logits.

    The teacher table is gathered one bounded row chunk at a time, so callers
    do not need to expand query-aligned teacher logits.
    """
    if draft_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError("VAT indexed KL expects 2D Draft and teacher logits")
    if draft_logits.shape[1] != teacher_logits.shape[1]:
        raise ValueError("VAT indexed KL Draft and teacher vocabularies must match")
    if draft_logits.device != teacher_logits.device:
        raise ValueError("VAT indexed KL Draft and teacher logits must share a device")
    if teacher_logits.shape[0] == 0:
        raise ValueError("VAT indexed KL requires a nonempty teacher table")
    if teacher_logits.requires_grad:
        raise ValueError("VAT KL requires frozen teacher logits")
    if (
        target_indices.ndim != 1
        or target_indices.dtype != torch.int64
        or target_indices.device != draft_logits.device
        or not target_indices.is_contiguous()
        or target_indices.numel() != draft_logits.shape[0]
    ):
        raise ValueError(
            "VAT indexed KL requires one contiguous int64 index per Draft row"
        )
    if chunk_rows < 1:
        raise ValueError("VAT chunk_size must be a positive integer")
    temperature = validate_vat_kd_temperature(temperature)
    if active.numel() > 0 and _use_fused_vat_indexed_kl(
        draft_logits, teacher_logits, temperature
    ):
        return _ChunkedIndexedKLAndMatchFused.apply(
            draft_logits, teacher_logits, target_indices,
            float(temperature), int(chunk_rows), active,
        )
    return _ChunkedIndexedKLAndMatch.apply(
        draft_logits, teacher_logits, target_indices,
        float(temperature), int(chunk_rows), active,
    )


class _ChunkedKLFromLogits(torch.autograd.Function):
    """Forward KL(q||p) * T^2 from precomputed Draft/Target logits."""

    @staticmethod
    def forward(ctx, draft_logits, target_logits, temperature, chunk_rows, active):
        rows = draft_logits.shape[0]
        kl = draft_logits.new_zeros(rows, dtype=torch.float32)
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            if row_ids.numel() == 0:
                continue
            draft = draft_logits.index_select(0, row_ids)
            target = target_logits.index_select(0, row_ids)
            log_p = F.log_softmax(target.float() / temperature, dim=-1)
            log_q = F.log_softmax(draft.float() / temperature, dim=-1)
            chunk = (
                F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
                * (temperature * temperature)
            )
            kl.index_put_((row_ids,), chunk)
        ctx.save_for_backward(draft_logits, target_logits, active)
        ctx.temperature = float(temperature)
        ctx.chunk_rows = int(chunk_rows)
        return kl

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_kl):
        draft_logits, target_logits, active = ctx.saved_tensors
        gradient = torch.zeros_like(draft_logits)
        temperature = ctx.temperature
        for start in range(0, active.numel(), ctx.chunk_rows):
            row_ids = active[start:start + ctx.chunk_rows]
            if row_ids.numel() == 0:
                continue
            draft = draft_logits.index_select(0, row_ids)
            target = target_logits.index_select(0, row_ids)
            p = F.softmax(target.float() / temperature, dim=-1)
            q = F.softmax(draft.float() / temperature, dim=-1)
            scale = grad_kl.index_select(0, row_ids).float()
            gradient.index_put_(
                (row_ids,),
                ((q - p) * temperature * scale.unsqueeze(-1)).to(gradient.dtype),
            )
        return gradient, None, None, None, None


def chunked_kl_from_logits(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    temperature: float,
    chunk_rows: int,
    active: torch.Tensor,
) -> torch.Tensor:
    if draft_logits.shape != target_logits.shape:
        raise ValueError("VAT KL Draft and Target logits must share a shape")
    if target_logits.requires_grad:
        raise ValueError("VAT KL requires frozen teacher logits")
    if chunk_rows < 1:
        raise ValueError("VAT chunk_size must be a positive integer")
    temperature = validate_vat_kd_temperature(temperature)
    return _ChunkedKLFromLogits.apply(
        draft_logits, target_logits, float(temperature), int(chunk_rows), active
    )


class _ChunkedTargetNLL(torch.autograd.Function):
    """Floor-clipped negative log-likelihood of the true continuation token."""

    @staticmethod
    def forward(ctx, logits, targets, active, floor, chunk_rows):
        rows = logits.shape[0]
        nll = logits.new_zeros(rows, dtype=torch.float32)
        log_floor = math.log(floor)
        for start in range(0, active.numel(), chunk_rows):
            row_ids = active[start:start + chunk_rows]
            if row_ids.numel() == 0:
                continue
            chunk_logits = logits.index_select(0, row_ids).float()
            chunk_targets = targets.index_select(0, row_ids).long()
            log_probs = F.log_softmax(chunk_logits, dim=-1)
            token_log_prob = log_probs.gather(
                1, chunk_targets.unsqueeze(-1)
            ).squeeze(-1)
            nll.index_put_((row_ids,), -torch.clamp(token_log_prob, min=log_floor))
        ctx.save_for_backward(logits, targets, active)
        ctx.log_floor = log_floor
        ctx.chunk_rows = int(chunk_rows)
        return nll

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_nll):
        logits, targets, active = ctx.saved_tensors
        gradient = torch.zeros_like(logits)
        for start in range(0, active.numel(), ctx.chunk_rows):
            row_ids = active[start:start + ctx.chunk_rows]
            if row_ids.numel() == 0:
                continue
            chunk_logits = logits.index_select(0, row_ids).float()
            chunk_targets = targets.index_select(0, row_ids).long()
            log_probs = F.log_softmax(chunk_logits, dim=-1)
            token_log_prob = log_probs.gather(
                1, chunk_targets.unsqueeze(-1)
            ).squeeze(-1)
            # The floor clamp is locally constant below the floor.
            active_floor = (token_log_prob > ctx.log_floor).float()
            probs = log_probs.exp()
            scale = grad_nll.index_select(0, row_ids).float() * active_floor
            rows = torch.arange(probs.shape[0], device=probs.device)
            probs[rows, chunk_targets] -= 1.0
            probs.mul_(scale.unsqueeze(-1))
            gradient.index_put_(
                (row_ids,),
                probs.to(gradient.dtype),
            )
        return gradient, None, None, None, None


def chunked_target_nll(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    active: torch.Tensor,
    floor: float,
    chunk_rows: int,
) -> torch.Tensor:
    if chunk_rows < 1:
        raise ValueError("VAT chunk_size must be a positive integer")
    if not 0.0 < floor <= 1.0:
        raise ValueError("VAT self_cov_floor must be in (0, 1]")
    return _ChunkedTargetNLL.apply(
        logits, targets, active, float(floor), int(chunk_rows)
    )
