# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for Verification-Aware Training (VAT)."""

import math

import pytest
import torch

from aspec.models.dflash import DFlashModel
from aspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from aspec.models.draft.dspark import AcceptRatePredictor, VanillaMarkov
from aspec.models.dspark import DSparkModel
from aspec.models.ops.vat import (
    VATObjective,
    chunked_indexed_kl_and_match,
    chunked_kl_from_logits,
    chunked_target_nll,
    chunked_teacher_kl_and_match,
    vat_accept_supervision,
    vat_accepted_lengths,
    vat_dflash_accept_labels,
    vat_position_weights,
    vat_visible_prefix,
)


def _naive_accepted(matches, visible, prediction_start):
    accepted = []
    for block_m, block_v in zip(matches, visible):
        length = 0
        for index, (m, v) in enumerate(zip(block_m, block_v)):
            if index < prediction_start:
                continue
            if not (bool(m) and bool(v)):
                break
            length += 1
        accepted.append(length)
    return accepted


def test_vat_accepted_prefix_and_weights_match_naive_formula():
    match = torch.tensor([[
        [True, True, False, True],
        [False, True, True, True],
        [True, True, True, True],
    ]])
    visible = torch.tensor([[
        [True, True, True, True],
        [True, True, False, True],
        [False, False, False, False],
    ]])
    for prediction_start in (0, 1):
        vis = vat_visible_prefix(visible, prediction_start)
        accepted = vat_accepted_lengths(match, vis, prediction_start)
        expected = _naive_accepted(match[0].tolist(), visible[0].tolist(), prediction_start)
        assert accepted[0].tolist() == expected
        weights = vat_position_weights(
            accepted, block_size=4, prediction_start=prediction_start, gamma=2.0
        )
        exponent = (
            (torch.arange(4) - prediction_start).clamp_min(0).float().unsqueeze(0)
            - accepted.float().unsqueeze(-1)
        ).clamp_min(0)
        expected_weights = torch.exp(-exponent / 2.0)
        # Broadcasted reference: exp(-max(j - accepted, 0) / gamma)
        torch.testing.assert_close(weights, expected_weights)
        assert not weights.requires_grad


def test_vat_position_weights_tiny_positive_gamma_keeps_zero_exponent_finite():
    accepted = torch.tensor([[0, 2, 1]])
    weights = vat_position_weights(accepted, block_size=3, gamma=1e-50)
    exponent = (
        torch.arange(3).float().unsqueeze(0) - accepted.float().unsqueeze(-1)
    ).clamp_min(0)
    assert torch.isfinite(weights).all()
    assert torch.equal(weights == 1.0, exponent == 0)


def test_vat_prediction_start_offset_and_empty_blocks():
    match = torch.ones(1, 2, 5, dtype=torch.bool)
    visible = torch.ones(1, 2, 5, dtype=torch.bool)
    visible[0, 1] = False
    accepted = vat_accepted_lengths(
        match, vat_visible_prefix(visible, 1), prediction_start=1
    )
    assert accepted[0, 0].item() == 4
    assert accepted[0, 1].item() == 0
    weights = vat_position_weights(
        accepted, block_size=5, prediction_start=1, gamma=7.0
    )
    assert torch.allclose(weights[0, 0], torch.ones(5))
    assert weights[0, 1, 0].item() == pytest.approx(1.0)
    assert weights[0, 1, 1].item() == pytest.approx(1.0)
    assert weights[0, 1, 2].item() == pytest.approx(torch.exp(torch.tensor(-1 / 7.0)))


def test_vat_accept_supervision_covers_visible_positions_after_rejection():
    visible = torch.ones(1, 2, 4, dtype=torch.bool)
    visible[0, 1, 2] = False
    vis_prefix = vat_visible_prefix(visible, prediction_start=0)
    supervision = vat_accept_supervision(vis_prefix, prediction_start=0)
    assert supervision[0, 0].tolist() == [True, True, True, True]
    assert supervision[0, 1].tolist() == [True, True, False, False]

    accepted = torch.tensor([[2, 0]])
    labels = vat_dflash_accept_labels(accepted, block_size=4, prediction_start=0)
    assert labels[0, 0].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert labels[0, 1].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_vat_accept_outputs_preserve_single_block_rank():
    match = torch.ones(3, dtype=torch.bool)
    visible = torch.ones(3, dtype=torch.bool)
    accepted = vat_accepted_lengths(match, vat_visible_prefix(visible, 0), 0)
    assert accepted.shape == torch.Size([])
    supervision = vat_accept_supervision(visible, 0)
    labels = vat_dflash_accept_labels(accepted, block_size=3, prediction_start=0)
    assert supervision.shape == torch.Size([3])
    assert labels.shape == torch.Size([3])
    assert supervision.tolist() == [True, True, True]
    assert labels.tolist() == [1.0, 1.0, 1.0]


def test_vat_objective_rejects_non_greedy_mode():
    with pytest.raises(ValueError, match="accept_mode"):
        VATObjective(block_size=4, gamma=2.0, accept_mode="rejection")


def _tiny_dflash(hidden=32, vocab=64, block_size=4, **kwargs):
    config = DFlashConfig(
        hidden_size=hidden,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_theta=10000.0,
        num_target_layers=2,
        target_hidden_size=hidden,
        target_num_hidden_layers=4,
        mask_token_id=vocab - 1,
    )
    draft = DFlashDraftModel(config).float()
    draft.freeze_embedding()
    return DFlashModel(
        draft, block_size=block_size, num_anchors=4, attention_backend="sdpa",
        loss_objective="vat", **kwargs
    )


def test_dflash_vat_requires_target_hidden_and_trains_with_gradients():
    torch.manual_seed(3)
    model = _tiny_dflash(loss_decay_gamma=2.0)
    input_ids = torch.randint(0, 64, (1, 32))
    hidden_states = [torch.randn(1, 32, 32) for _ in range(2)]
    loss_mask = torch.ones(1, 32)
    lm_head = torch.randn(64, 32)
    with pytest.raises(ValueError, match="last_hidden_states"):
        model(
            input_ids=input_ids,
            hidden_states_list=hidden_states,
            loss_mask=loss_mask,
            lm_head_weight=lm_head,
        )
    last_hidden = torch.randn(1, 32, 32)
    loss, accuracy, *_rest, components, terms = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
        last_hidden_states=last_hidden,
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(accuracy)
    for key in (
        "vat/kd_loss", "vat/accept_loss", "vat/self_cov_loss", "vat/mean_accepted"
    ):
        assert key in components
    for numerator, denominator in components.values():
        assert torch.isfinite(numerator) and torch.isfinite(denominator)
    loss.backward()
    assert model.vat_accept_head.weight.grad is not None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.draft_model.parameters()
    )
    assert terms[1] >= 0


def test_dflash_vat_visibility_prefix_masks_loss_after_supervision_gap(monkeypatch):
    torch.manual_seed(31)
    model = _tiny_dflash(loss_decay_gamma=2.0)
    captured = {}
    original = model._extra_training_loss

    def capture(**kwargs):
        captured["weights"] = kwargs["objective_weights"].detach().clone()
        return original(**kwargs)

    monkeypatch.setattr(model, "_extra_training_loss", capture)
    input_ids = torch.randint(0, 64, (1, 32))
    loss_mask = torch.ones(1, 32)
    loss_mask[0, 12] = 0
    model(
        input_ids=input_ids,
        hidden_states_list=[torch.randn(1, 32, 32) for _ in range(2)],
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(64, 32),
        last_hidden_states=torch.randn(1, 32, 32),
        injected_anchors=torch.tensor([[2, 10, 18, 26]]),
        injected_keep_mask=torch.ones(1, 4, dtype=torch.bool),
    )
    weights = captured["weights"]
    assert weights[0, 1, 1].item() > 0
    assert weights[0, 1, 2].item() == 0
    assert weights[0, 1, 3].item() == 0


def test_dflash_vat_l1_rejects_simultaneous_positive_kd():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _tiny_dflash(l1_loss_alpha=0.5, vat_kd_weight=1.0)


def test_dflash_vat_l1_reuses_teacher_logits(monkeypatch):
    import aspec.models.dflash as dflash_module

    def fail_if_reprojected(*args, **kwargs):
        raise AssertionError("DFlash VAT L1 must reuse its teacher logits")

    monkeypatch.setattr(
        dflash_module, "chunked_teacher_kl_and_match", fail_if_reprojected
    )
    torch.manual_seed(37)
    model = _tiny_dflash(l1_loss_alpha=0.5, vat_kd_weight=0.0)
    loss, accuracy, *_rest, components, terms = model(
        input_ids=torch.randint(0, 64, (1, 32)),
        hidden_states_list=[torch.randn(1, 32, 32) for _ in range(2)],
        loss_mask=torch.ones(1, 32),
        lm_head_weight=torch.randn(64, 32),
        last_hidden_states=torch.randn(1, 32, 32),
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(accuracy)
    assert "vat/kd_loss" in components
    assert terms[1] >= 0
    loss.backward()
    assert torch.isfinite(model.vat_accept_head.weight.grad).all()


@pytest.mark.parametrize("trainable_input", ["hidden", "weight"])
def test_dflash_vat_l1_rejects_trainable_teacher_inputs_without_kd(trainable_input):
    torch.manual_seed(39)
    model = _tiny_dflash(l1_loss_alpha=0.5, vat_kd_weight=0.0)
    last_hidden = torch.randn(1, 32, 32)
    lm_head = torch.randn(64, 32)
    if trainable_input == "hidden":
        last_hidden.requires_grad_(True)
    else:
        lm_head.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        model(
            input_ids=torch.randint(0, 64, (1, 32)),
            hidden_states_list=[torch.randn(1, 32, 32) for _ in range(2)],
            loss_mask=torch.ones(1, 32),
            lm_head_weight=lm_head,
            last_hidden_states=last_hidden,
        )


def test_dflash_vat_accept_loss_is_mean_bce_over_all_visible_positions():
    class ZeroHead(torch.nn.Module):
        def forward(self, hidden):
            return hidden.new_zeros(hidden.shape[:-1])

    torch.manual_seed(41)
    model = _tiny_dflash(
        loss_decay_gamma=2.0,
        ce_loss_alpha=0.0,
        l1_loss_alpha=0.0,
        vat_kd_weight=0.0,
        vat_accept_head_weight=1.0,
    )
    model.vat_accept_head = ZeroHead()
    anchors = torch.tensor([[2, 10, 18, 26]])
    keep = torch.ones(1, 4, dtype=torch.bool)
    loss, accuracy, *_rest, components, terms = model(
        input_ids=torch.randint(0, 64, (1, 32)),
        hidden_states_list=[torch.randn(1, 32, 32) for _ in range(2)],
        loss_mask=torch.ones(1, 32),
        lm_head_weight=torch.randn(64, 32),
        last_hidden_states=torch.randn(1, 32, 32),
        injected_anchors=anchors,
        injected_keep_mask=keep,
    )
    expected_count = 4 * (model.block_size - model.prediction_start)
    expected_bce = math.log(2.0)
    accept_num, accept_den = components["vat/accept_loss"]
    assert accept_den.item() == expected_count
    torch.testing.assert_close(accept_num, accept_den * expected_bce, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss, terms[0] / terms[1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss, torch.tensor(expected_bce), rtol=1e-5, atol=1e-6)


def test_dflash_vat_rejects_missing_target_hidden_configuration_and_invalid_knobs():
    draft = _tiny_dflash().draft_model
    with pytest.raises(ValueError, match="accept_mode"):
        DFlashModel(
            draft, block_size=4, num_anchors=2, attention_backend="sdpa",
            loss_objective="vat", vat_accept_mode="rejection",
        )
    with pytest.raises(ValueError, match="chunk_size"):
        DFlashModel(
            draft, block_size=4, num_anchors=2, attention_backend="sdpa",
            loss_objective="vat", vat_chunk_size=0,
        )
    with pytest.raises(NotImplementedError, match="context_parallel"):
        DFlashModel(
            draft, block_size=4, num_anchors=2,
            draft_context_parallel_size=2, loss_objective="vat",
        )


def test_chunked_teacher_kl_matches_reference_and_backpropagates():
    torch.manual_seed(5)
    rows, vocab, hidden = 7, 19, 6
    draft_logits = torch.randn(rows, vocab, requires_grad=True)
    hidden_states = torch.randn(rows, hidden)
    weight = torch.randn(vocab, hidden)
    active = torch.tensor([0, 2, 3, 6])
    temperature = 2.0
    kl, match = chunked_teacher_kl_and_match(
        draft_logits,
        hidden_states,
        weight,
        temperature=temperature,
        chunk_rows=2,
        active=active,
        compute_kl=True,
    )
    teacher = hidden_states @ weight.t()
    log_p = torch.log_softmax(teacher / temperature, dim=-1)
    log_q = torch.log_softmax(draft_logits / temperature, dim=-1)
    expected_kl = (
        torch.nn.functional.kl_div(
            log_q, log_p, reduction="none", log_target=True
        ).sum(-1)
        * temperature ** 2
    )
    expected_match = draft_logits.argmax(-1) == teacher.argmax(-1)
    inactive = torch.ones(rows, dtype=torch.bool)
    inactive[active] = False
    assert torch.all(kl[inactive] == 0)
    assert not torch.any(match[inactive])
    torch.testing.assert_close(kl[active], expected_kl[active])
    assert torch.equal(match[active], expected_match[active])
    kl[active].sum().backward()
    assert draft_logits.grad is not None
    assert torch.isfinite(draft_logits.grad).all()


def test_vat_kd_temperature_range_is_validated_across_entry_points():
    draft = torch.zeros(1, 4)
    hidden = torch.zeros(1, 2)
    weight = torch.zeros(4, 2)
    active = torch.tensor([0])
    for temperature in (1e-50, 1e5, 1e20, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="kd_temperature"):
            chunked_teacher_kl_and_match(
                draft, hidden, weight,
                temperature=temperature, chunk_rows=1, active=active,
            )
        with pytest.raises(ValueError, match="kd_temperature"):
            chunked_kl_from_logits(
                draft, draft,
                temperature=temperature, chunk_rows=1, active=active,
            )
    for temperature in (1e-50, 1e5):
        with pytest.raises(ValueError, match="kd_temperature"):
            DFlashModel(
                _tiny_dflash().draft_model, block_size=4, num_anchors=2,
                attention_backend="sdpa", loss_objective="vat",
                vat_kd_temperature=temperature,
            )


def test_vat_kd_temperature_limit_preserves_distillation_signal():
    draft = torch.tensor([[1.0, 0.0]], requires_grad=True)
    teacher = torch.tensor([[0.0, 1.0]])
    active = torch.tensor([0])
    kl = chunked_kl_from_logits(
        draft, teacher, temperature=1e4, chunk_rows=1, active=active
    )
    kl.sum().backward()
    torch.testing.assert_close(
        kl.detach(), torch.full((1,), 0.5), atol=1e-3, rtol=1e-2
    )
    torch.testing.assert_close(
        draft.grad, torch.tensor([[0.5, -0.5]]), atol=5e-3, rtol=1e-2
    )


def test_chunked_teacher_kl_fallback_matches_forward_autocast():
    hidden = torch.tensor([[1.0]])
    weight = torch.tensor([[1.0], [1.001]])
    draft = torch.zeros(1, 2, requires_grad=True)
    active = torch.tensor([0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        kl, match = chunked_teacher_kl_and_match(
            draft, hidden, weight,
            temperature=2.0, chunk_rows=1, active=active,
        )
    assert kl.shape == (1,)
    assert match.shape == (1,)
    kl.sum().backward()
    assert draft.grad is not None
    assert torch.isfinite(draft.grad).all()
    assert draft.grad.abs().max() < 1e-6


def test_vat_kl_rejects_trainable_teacher_inputs():
    draft = torch.randn(2, 4)
    active = torch.tensor([0, 1])
    hidden = torch.randn(2, 3, requires_grad=True)
    weight = torch.randn(4, 3)
    with pytest.raises(ValueError, match="frozen"):
        chunked_teacher_kl_and_match(
            draft, hidden, weight,
            temperature=1.0, chunk_rows=1, active=active,
        )
    hidden = hidden.detach()
    weight = weight.clone().requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        chunked_teacher_kl_and_match(
            draft, hidden, weight,
            temperature=1.0, chunk_rows=1, active=active,
        )
    target = torch.randn(2, 4, requires_grad=True)
    with pytest.raises(ValueError, match="frozen"):
        chunked_kl_from_logits(
            draft, target,
            temperature=1.0, chunk_rows=1, active=active,
        )
    table = torch.randn(3, 4, requires_grad=True)
    indices = torch.tensor([0, 2])
    with pytest.raises(ValueError, match="frozen"):
        chunked_indexed_kl_and_match(
            draft, table, indices,
            temperature=1.0, chunk_rows=1, active=active,
        )


def test_chunked_indexed_kl_and_match_matches_reference():
    torch.manual_seed(17)
    rows, vocab = 5, 11
    draft_base = torch.randn(rows, vocab)
    teacher_table = torch.randn(7, vocab)
    indices = torch.tensor([0, 2, 6, 1, 4])
    active = torch.tensor([0, 2, 4])
    temperature = 1.7
    draft = draft_base.clone().requires_grad_(True)
    kl, match = chunked_indexed_kl_and_match(
        draft,
        teacher_table,
        indices,
        temperature=temperature,
        chunk_rows=2,
        active=active,
    )
    reference_input = draft_base.clone().requires_grad_(True)
    teacher = teacher_table[indices]
    log_p = torch.log_softmax(teacher / temperature, dim=-1)
    log_q = torch.log_softmax(reference_input / temperature, dim=-1)
    reference = (
        torch.nn.functional.kl_div(
            log_q, log_p, reduction="none", log_target=True
        ).sum(-1)
        * temperature ** 2
    )
    expected_match = draft_base.argmax(-1) == teacher.argmax(-1)
    inactive = torch.ones(rows, dtype=torch.bool)
    inactive[active] = False
    assert torch.all(kl[inactive] == 0)
    assert not torch.any(match[inactive])
    torch.testing.assert_close(kl[active], reference[active])
    assert torch.equal(match[active], expected_match[active])
    weights = torch.tensor([0.5, 0.0, 1.5, 0.0, 2.0])
    (kl * weights).sum().backward()
    (reference[active] * weights[active]).sum().backward()
    torch.testing.assert_close(draft.grad, reference_input.grad, atol=1e-6, rtol=1e-5)


def test_chunked_target_nll_backward_matches_reference():
    torch.manual_seed(19)
    logits_base = torch.randn(3, 7)
    targets = torch.tensor([1, 3, 2])
    active = torch.tensor([0, 2])
    floor = 0.05
    logits = logits_base.clone().requires_grad_(True)
    nll = chunked_target_nll(
        logits, targets, active=active, floor=floor, chunk_rows=1
    )
    reference_input = logits_base.clone().requires_grad_(True)
    log_probs = torch.nn.functional.log_softmax(reference_input, dim=-1)
    token = log_probs.gather(1, targets.unsqueeze(-1)).squeeze(-1)
    reference = -torch.clamp(token, min=torch.log(torch.tensor(floor)))
    nll.sum().backward()
    reference[active].sum().backward()
    torch.testing.assert_close(nll[active], reference[active])
    assert torch.count_nonzero(logits.grad[1]) == 0
    torch.testing.assert_close(
        logits.grad[active], reference_input.grad[active], atol=1e-6, rtol=1e-5
    )


def test_vat_tiled_l1_capability_predicate(monkeypatch):
    from types import SimpleNamespace

    from aspec.models.ops.loss import use_sm90_tiled_l1, use_vat_tiled_l1

    def values(shape=(7, 151936), *, requires_grad=False, contiguous=True):
        return SimpleNamespace(
            is_cuda=True,
            dtype=torch.bfloat16,
            device=torch.device("cuda:0"),
            requires_grad=requires_grad,
            shape=shape,
            numel=lambda: shape[0] * shape[1],
            is_contiguous=lambda: contiguous,
        )

    for capability, expected in [
        ((9, 0), True),
        ((12, 0), True),
        ((10, 0), False),
        ((8, 0), False),
    ]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _, c=capability: c)
        draft = values()
        assert use_vat_tiled_l1(draft, values()) is expected
        assert use_sm90_tiled_l1(draft, values()) is (capability == (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    assert not use_vat_tiled_l1(values(), values(requires_grad=True))
    assert not use_vat_tiled_l1(values((7, 2**24 + 1)), values((7, 2**24 + 1)))


def test_vat_rejects_ctx_doc_ids_packing_in_both_wrappers():
    torch.manual_seed(3)
    model = _tiny_dflash(loss_decay_gamma=2.0)
    with pytest.raises(ValueError, match="sequence packing"):
        model(
            input_ids=torch.randint(0, 64, (1, 32)),
            hidden_states_list=[torch.randn(1, 32, 32) for _ in range(2)],
            loss_mask=torch.ones(1, 32),
            lm_head_weight=torch.randn(64, 32),
            ctx_doc_ids=torch.zeros(1, 32, dtype=torch.long),
        )
    dmodel = _tiny_dspark()
    with pytest.raises(ValueError, match="sequence packing"):
        dmodel(
            input_ids=torch.randint(0, 23, (1, 29)),
            hidden_states_list=[],
            loss_mask=torch.ones(1, 29),
            lm_head_weight=torch.randn(23, 8) * 0.1,
            last_hidden_states=torch.randn(1, 29, 8),
            ctx_doc_ids=torch.zeros(1, 29, dtype=torch.long),
        )


class _TinyDraft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Parameter(torch.randn(1, 24, 8) * 0.1)
        self.markov_head = VanillaMarkov(vocab_size=23, markov_rank=3)
        self.confidence_head = AcceptRatePredictor(11)
        self.confidence_head_with_markov = True


def _tiny_dspark(**kwargs):
    draft = _TinyDraft()
    kwargs.setdefault("block_size", 4)
    kwargs.setdefault("num_anchors", 6)
    kwargs.setdefault("l1_loss_alpha", 0.0)
    kwargs.setdefault("confidence_head_alpha", 0.0)
    kwargs.setdefault("loss_objective", "vat")
    model = DSparkModel(draft, **kwargs)

    def backbone(input_ids, hidden_states_list, loss_mask, **kw):
        anchors, keep = model._sample_anchor_positions(
            input_ids.shape[1],
            loss_mask,
            input_ids.device,
            ctx_doc_ids=kw.get("ctx_doc_ids"),
            injected_anchors=kw.get("injected_anchors"),
            injected_keep_mask=kw.get("injected_keep_mask"),
        )
        return draft.hidden, anchors, keep, anchors.shape[1]

    model._draft_backbone = backbone
    return model


def test_dspark_vat_rejects_invalid_combinations():
    with pytest.raises(ValueError, match="confidence_head_alpha"):
        _tiny_dspark(confidence_head_alpha=1.0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _tiny_dspark(l1_loss_alpha=0.5, vat_kd_weight=1.0)
    draft = _TinyDraft()
    draft.confidence_head = None
    with pytest.raises(ValueError, match="confidence head"):
        DSparkModel(
            draft, block_size=4, num_anchors=2, l1_loss_alpha=0.0,
            confidence_head_alpha=0.0, loss_objective="vat",
        )
    with pytest.raises(ValueError, match="Unknown DSpark loss objective"):
        _tiny_dspark(loss_objective="dpace")


@pytest.mark.parametrize("l1_alpha,expect_observations", [(0.0, False), (0.1, True)])
def test_dspark_vat_forward_metrics_and_gradients(l1_alpha, expect_observations):
    torch.manual_seed(11)
    model = _tiny_dspark(l1_loss_alpha=l1_alpha)
    generator = torch.Generator().manual_seed(91)
    batch = {
        "input_ids": torch.randint(0, 23, (1, 29), generator=generator),
        "hidden_states_list": [],
        "loss_mask": torch.ones(1, 29),
        "lm_head_weight": torch.randn(23, 8, generator=generator) * 0.1,
        "last_hidden_states": torch.randn(1, 29, 8, generator=generator),
    }
    batch["loss_mask"][:, [0, 9, 20]] = 0
    anchors = torch.tensor([[2, 7, 13, 18, 22, 999]])
    keep = torch.tensor([[True, True, True, True, True, False]])
    loss, accuracy, loss_pp, acc_pp, counts, components, terms = model(
        **batch, injected_anchors=anchors, injected_keep_mask=keep
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(accuracy)
    for key in (
        "ce_loss", "l1_loss", "confidence_loss",
        "vat/kd_loss", "vat/accept_loss", "vat/self_cov_loss", "vat/mean_accepted",
    ):
        assert key in components
    if expect_observations:
        assert "tau_probabilistic" in components
        assert any(key.startswith("accept_rate@") for key in components)
    else:
        assert "tau_probabilistic" not in components
        assert not any(key.startswith("accept_rate@") for key in components)
    assert terms[1] >= 0
    loss.backward()
    assert model.draft_model.confidence_head.proj.weight.grad is not None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.draft_model.parameters()
    )


def test_dspark_vat_accept_loss_is_mean_bce_over_all_visible_positions():
    class ZeroHead(torch.nn.Module):
        def forward(self, hidden):
            return hidden.new_zeros(hidden.shape[:-1])

    torch.manual_seed(43)
    model = _tiny_dspark(
        ce_loss_alpha=0.0,
        l1_loss_alpha=0.0,
        vat_kd_weight=0.0,
        vat_accept_head_weight=1.0,
    )
    model.draft_model.confidence_head = ZeroHead()
    generator = torch.Generator().manual_seed(91)
    batch = {
        "input_ids": torch.randint(0, 23, (1, 29), generator=generator),
        "hidden_states_list": [],
        "loss_mask": torch.ones(1, 29),
        "lm_head_weight": torch.randn(23, 8, generator=generator) * 0.1,
        "last_hidden_states": torch.randn(1, 29, 8, generator=generator),
    }
    anchors = torch.tensor([[2, 7, 13, 18, 22, 999]])
    keep = torch.tensor([[True, True, True, True, True, False]])
    loss, *_rest, components, terms = model(
        **batch, injected_anchors=anchors, injected_keep_mask=keep
    )
    expected_count = 5 * model.block_size
    expected_bce = math.log(2.0)
    accept_num, accept_den = components["vat/accept_loss"]
    assert accept_den.item() == expected_count
    torch.testing.assert_close(accept_num, accept_den * expected_bce, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss, terms[0] / terms[1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss, torch.tensor(expected_bce), rtol=1e-5, atol=1e-6)


def test_dspark_vat_zero_accept_weight_does_not_update_confidence_head():
    torch.manual_seed(11)
    model = _tiny_dspark(vat_accept_head_weight=0.0)
    head_parameters = list(model.draft_model.confidence_head.parameters())
    assert head_parameters
    assert all(not parameter.requires_grad for parameter in head_parameters)
    generator = torch.Generator().manual_seed(91)
    batch = {
        "input_ids": torch.randint(0, 23, (1, 29), generator=generator),
        "hidden_states_list": [],
        "loss_mask": torch.ones(1, 29),
        "lm_head_weight": torch.randn(23, 8, generator=generator) * 0.1,
        "last_hidden_states": torch.randn(1, 29, 8, generator=generator),
    }
    anchors = torch.tensor([[2, 7, 13, 18, 22, 999]])
    keep = torch.tensor([[True, True, True, True, True, False]])
    loss, *_rest, components, _terms = model(
        **batch, injected_anchors=anchors, injected_keep_mask=keep
    )
    assert torch.isfinite(loss)
    assert "vat/accept_loss" in components
    before = [parameter.detach().clone() for parameter in head_parameters]
    loss.backward()
    assert all(parameter.grad is None for parameter in head_parameters)
    optimizer = torch.optim.AdamW(
        list(model.parameters()), lr=1e-2, weight_decay=0.1
    )
    optimizer.step()
    for parameter, expected in zip(head_parameters, before, strict=True):
        torch.testing.assert_close(parameter, expected)


def test_dspark_vat_teacher_cache_respects_vat_chunk_size():
    seq_len = 12
    anchors = torch.tensor([[1, 3, 5, 7]])
    keep = torch.ones(1, 4, dtype=torch.bool)
    for vat_chunk_size, expected_context, expected_blocks in [
        (32, seq_len, 4),
        (11, 0, 4),
        (7, 0, 0),
    ]:
        torch.manual_seed(11)
        model = _tiny_dspark(
            num_anchors=2, l1_loss_alpha=0.0, vat_kd_weight=1.0,
            vat_chunk_size=vat_chunk_size,
        )
        model.draft_model.hidden = torch.nn.Parameter(
            torch.randn(1, anchors.shape[1] * model.block_size, 8) * 0.1
        )
        model._draft_backbone = lambda *args, _model=model, **kwargs: (
            _model.draft_model.hidden, anchors, keep, anchors.shape[1]
        )
        generator = torch.Generator().manual_seed(91)
        batch = {
            "input_ids": torch.randint(0, 23, (1, seq_len), generator=generator),
            "hidden_states_list": [],
            "loss_mask": torch.ones(1, seq_len),
            "lm_head_weight": torch.randn(23, 8, generator=generator) * 0.1,
            "last_hidden_states": torch.randn(1, seq_len, 8, generator=generator),
        }
        loss, *_rest = model(
            **batch, injected_anchors=anchors, injected_keep_mask=keep
        )
        assert torch.isfinite(loss)
        assert model.loss_head_cached_context_tokens_observed == expected_context
        assert model.loss_head_cached_teacher_blocks_observed == expected_blocks
        assert model.loss_head_cached_draft_blocks_observed == expected_blocks


def test_dspark_vat_l1_teacher_cache_ignores_kd_chunk_cap():
    seq_len = 12
    anchors = torch.tensor([[1, 3, 5, 7]])
    keep = torch.ones(1, 4, dtype=torch.bool)
    torch.manual_seed(11)
    model = _tiny_dspark(
        num_anchors=2, l1_loss_alpha=0.1, vat_kd_weight=0.0,
        vat_chunk_size=7,
    )
    model.draft_model.hidden = torch.nn.Parameter(
        torch.randn(1, anchors.shape[1] * model.block_size, 8) * 0.1
    )
    model._draft_backbone = lambda *args, _model=model, **kwargs: (
        _model.draft_model.hidden, anchors, keep, anchors.shape[1]
    )
    generator = torch.Generator().manual_seed(91)
    batch = {
        "input_ids": torch.randint(0, 23, (1, seq_len), generator=generator),
        "hidden_states_list": [],
        "loss_mask": torch.ones(1, seq_len),
        "lm_head_weight": torch.randn(23, 8, generator=generator) * 0.1,
        "last_hidden_states": torch.randn(1, seq_len, 8, generator=generator),
    }
    loss, *_rest = model(
        **batch, injected_anchors=anchors, injected_keep_mask=keep
    )
    assert torch.isfinite(loss)
    assert model.loss_head_cached_context_tokens_observed == seq_len
    assert model.loss_head_cached_teacher_blocks_observed == 4
    assert model.loss_head_cached_draft_blocks_observed == 4


@pytest.mark.parametrize("vat_kd_weight,expect_kl", [(1.0, True), (0.0, False)])
def test_dspark_vat_kd_and_accept_only_use_chunked_teacher_projection(
    monkeypatch, vat_kd_weight, expect_kl
):
    import aspec.models.dspark as dspark_module

    calls = []
    original = dspark_module.chunked_teacher_kl_and_match

    def tracked(*args, **kwargs):
        calls.append(kwargs.get("compute_kl"))
        return original(*args, **kwargs)

    def fail_if_full_logits(*args, **kwargs):
        raise AssertionError("DSpark VAT KD must not materialize full teacher logits")

    monkeypatch.setattr(
        dspark_module, "chunked_teacher_kl_and_match", tracked
    )
    monkeypatch.setattr(dspark_module, "chunked_kl_from_logits", fail_if_full_logits)
    monkeypatch.setattr(
        dspark_module, "chunked_indexed_kl_and_match", fail_if_full_logits
    )
    torch.manual_seed(11)
    model = _tiny_dspark(l1_loss_alpha=0.0, vat_kd_weight=vat_kd_weight)
    generator = torch.Generator().manual_seed(91)
    batch = {
        "input_ids": torch.randint(0, 23, (1, 29), generator=generator),
        "hidden_states_list": [],
        "loss_mask": torch.ones(1, 29),
        "lm_head_weight": torch.randn(23, 8, generator=generator) * 0.1,
        "last_hidden_states": torch.randn(1, 29, 8, generator=generator),
    }
    batch["loss_mask"][:, [0, 9, 20]] = 0
    anchors = torch.tensor([[2, 7, 13, 18, 22, 999]])
    keep = torch.tensor([[True, True, True, True, True, False]])
    loss, *_rest, components, terms = model(
        **batch, injected_anchors=anchors, injected_keep_mask=keep
    )
    assert torch.isfinite(loss)
    assert calls == [expect_kl]
    assert "vat/kd_loss" in components
    assert terms[1] >= 0
    loss.backward()


def _cached_dspark_head_inputs(vocab=23, hidden=8, blocks=2, block_size=4, context=10):
    torch.manual_seed(23)
    return {
        "hidden": torch.randn(1, blocks, block_size, hidden),
        "target_ids": torch.randint(0, vocab, (1, blocks, block_size)),
        "prev_ids": torch.randint(0, vocab, (1, blocks, block_size)),
        "head_weight": torch.randn(vocab, hidden) * 0.1,
        "eval_mask": torch.ones(1, blocks, block_size),
        "weights": torch.ones(1, blocks, block_size),
        "cached_target_logits": torch.randn(1, context, vocab),
        "cached_target_positions": torch.randint(
            0, context, (1, blocks, block_size)
        ),
    }


def test_dspark_vat_cached_context_table_uses_indexed_and_top1_paths(monkeypatch):
    import aspec.models.dspark as dspark_module

    inputs = _cached_dspark_head_inputs()
    calls = []
    original = dspark_module.chunked_indexed_kl_and_match

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    def fail_full_logits(*args, **kwargs):
        raise AssertionError("cached context table must not be expanded to query rows")

    monkeypatch.setattr(dspark_module, "chunked_indexed_kl_and_match", tracked)
    monkeypatch.setattr(dspark_module, "chunked_kl_from_logits", fail_full_logits)
    model = _tiny_dspark(l1_loss_alpha=0.0, vat_kd_weight=1.0)
    terms = model._vat_prediction_terms(
        inputs["hidden"], inputs["target_ids"], inputs["prev_ids"],
        inputs["head_weight"], None, inputs["eval_mask"], inputs["weights"],
        cached_target_logits=inputs["cached_target_logits"],
        cached_target_positions=inputs["cached_target_positions"],
    )
    assert calls
    assert torch.isfinite(terms[0]) and torch.isfinite(terms[6])
    assert terms[8] >= 0

    accept_only = _tiny_dspark(l1_loss_alpha=0.0, vat_kd_weight=0.0)
    monkeypatch.setattr(dspark_module, "chunked_indexed_kl_and_match", fail_full_logits)
    monkeypatch.setattr(dspark_module, "chunked_teacher_kl_and_match", fail_full_logits)
    terms = accept_only._vat_prediction_terms(
        inputs["hidden"], inputs["target_ids"], inputs["prev_ids"],
        inputs["head_weight"], None, inputs["eval_mask"], inputs["weights"],
        cached_target_logits=inputs["cached_target_logits"],
        cached_target_positions=inputs["cached_target_positions"],
    )
    assert torch.isfinite(terms[0]) and terms[6] == 0
    assert terms[8] >= 0


def test_dspark_flatten_cached_teacher_targets_offsets():
    model = _tiny_dspark()
    table = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    positions = torch.tensor([[[0, 2], [3, 4]], [[1, 0], [2, 4]]])
    flat, indices = model._flatten_cached_teacher_targets(table, positions)
    assert flat.shape == (10, 3)
    assert indices.tolist() == [0, 2, 3, 4, 6, 5, 7, 9]
    torch.testing.assert_close(flat[indices], table[torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), torch.tensor([0, 2, 3, 4, 1, 0, 2, 4])])


def _fake_qwen_target(tmp_path):
    import json

    target = tmp_path / "Qwen3-5-test"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "max_position_embeddings": 262144,
                },
            }
        ),
        encoding="utf-8",
    )
    return target


def test_vat_plan_metadata_and_fail_closed_matrix(tmp_path):
    from pathlib import Path

    from aspec.config.train_config import load_config
    from aspec.planning import PlanCompileError, compile_execution_plan

    root = Path(__file__).parents[2]
    dspark_config = root / "configs/examples/sglang_qwen3_8b_dspark.yaml"
    dflash_config = root / "configs/recipes/qwen3_8b_dflash.yaml"
    target = _fake_qwen_target(tmp_path)
    common = [f"model.target_model_path={target}"]

    dspark_vat = [
        "training.dspark_loss_objective=vat",
        "training.dspark_confidence_head_alpha=0",
        "training.dspark_l1_loss_alpha=0",
    ]
    config = load_config(config_path=str(dspark_config), cli_args=common + dspark_vat)
    plan = compile_execution_plan(config, config_path=str(dspark_config))
    assert plan.workload.objective["loss_objective"] == "vat"
    assert plan.workload.objective["vat"]["kd_weight"] == 0.0
    assert plan.workload.objective["vat"]["accept_mode"] == "greedy"
    cfg = load_config(config_path=str(dspark_config), cli_args=common + dspark_vat)
    cfg.training.dspark_loss_decay_gamma = float("nan")
    with pytest.raises((PlanCompileError, ValueError), match="gamma"):
        compile_execution_plan(cfg, config_path=str(dspark_config))
    cfg = load_config(config_path=str(dspark_config), cli_args=common + dspark_vat)
    cfg.training.vat.kd_temperature = 1e-50
    with pytest.raises((PlanCompileError, ValueError), match="kd_temperature"):
        compile_execution_plan(cfg, config_path=str(dspark_config))

    for overrides, match in [
        (["training.dspark_loss_objective=vat"], "confidence_head_alpha"),
        (
            dspark_vat + ["training.dspark_l1_loss_alpha=0.5", "training.vat.kd_weight=1.0"],
            "mutually exclusive",
        ),
        (dspark_vat + ["training.dflash_packing=true"], "packing"),
        (dspark_vat + ["inference.store_last_hidden_states=false"], "store_last_hidden_states"),
        (dspark_vat + ["training.vat.accept_mode=rejection"], "accept_mode"),
        (dspark_vat + ["training.dspark_loss_objective=dpace"], "dspark_loss_objective"),
        (dspark_vat + ["training.vat.kd_temperature=1e-50"], "kd_temperature"),
        (dspark_vat + ["training.vat.kd_temperature=1e5"], "kd_temperature"),
        (dspark_vat + ["training.dspark_loss_decay_gamma=.nan"], "gamma"),
    ]:
        if match == "accept_mode" or match == "dspark_loss_objective":
            with pytest.raises(ValueError, match=match):
                load_config(config_path=str(dspark_config), cli_args=common + overrides)
        else:
            with pytest.raises((PlanCompileError, ValueError), match=match):
                cfg = load_config(
                    config_path=str(dspark_config), cli_args=common + overrides
                )
                compile_execution_plan(cfg, config_path=str(dspark_config))

    dflash_vat = [
        "training.dflash_loss_objective=vat",
        "inference.store_last_hidden_states=true",
    ]
    if dflash_config.is_file():
        cfg = load_config(config_path=str(dflash_config), cli_args=common + dflash_vat)
        dplan = compile_execution_plan(cfg, config_path=str(dflash_config))
        assert dplan.workload.objective["loss_objective"] == "vat"
        assert dplan.workload.objective["vat"]["kd_weight"] == 1.0
        assert "last_hidden_states" in dplan.workload.features["tensors"]
        with pytest.raises((PlanCompileError, ValueError), match="packing"):
            cfg = load_config(
                config_path=str(dflash_config),
                cli_args=common + dflash_vat + ["training.dflash_packing=true"],
            )
            compile_execution_plan(cfg, config_path=str(dflash_config))
        with pytest.raises((PlanCompileError, ValueError), match="prediction slot"):
            cfg = load_config(
                config_path=str(dflash_config),
                cli_args=common + dflash_vat + ["training.dflash_block_size=1"],
            )
            compile_execution_plan(cfg, config_path=str(dflash_config))
        with pytest.raises((PlanCompileError, ValueError), match="mutually exclusive"):
            cfg = load_config(
                config_path=str(dflash_config),
                cli_args=common + dflash_vat + ["training.dflash_l1_loss_alpha=0.5"],
            )
            compile_execution_plan(cfg, config_path=str(dflash_config))
        cfg = load_config(
            config_path=str(dflash_config),
            cli_args=common + dflash_vat + [
                "training.dflash_l1_loss_alpha=0.5",
                "training.vat.kd_weight=0",
            ],
        )
        compile_execution_plan(cfg, config_path=str(dflash_config))
        cfg = load_config(config_path=str(dflash_config), cli_args=common + dflash_vat)
        cfg.training.dflash_loss_decay_gamma = float("nan")
        with pytest.raises((PlanCompileError, ValueError), match="gamma"):
            compile_execution_plan(cfg, config_path=str(dflash_config))


def test_vat_checkpoint_resume_identity_tracks_objective_and_vat_fields(tmp_path):
    from pathlib import Path

    from aspec.config.train_config import load_config
    from aspec.planning import compile_execution_plan
    from aspec.training.checkpoint import (
        _logical_training_topology,
        _validate_exact_resume_topology,
    )

    root = Path(__file__).parents[2]
    config_path = root / "configs/recipes/qwen3_8b_dflash.yaml"
    target = _fake_qwen_target(tmp_path)
    overrides = [
        f"model.target_model_path={target}",
        "training.dflash_loss_objective=vat",
        "inference.store_last_hidden_states=true",
    ]
    config = load_config(config_path=str(config_path), cli_args=overrides)
    plan = compile_execution_plan(config, config_path=str(config_path))
    args = plan.to_runtime_args()
    world_size = args.world_size
    topology = _logical_training_topology(args, world_size)
    assert topology["training_objective"]["loss_objective"] == "vat"
    assert topology["training_objective"]["vat"]["gamma"] == 7.0
    assert topology["training_objective"]["vat"]["kd_weight"] == 1.0
    assert topology["training_objective"]["vat"]["chunk_size"] == args.vat_chunk_size
    metadata = {"world_size": world_size, "training_topology": topology}
    _validate_exact_resume_topology(args, metadata)

    changed = {
        **topology,
        "training_objective": {
            **topology["training_objective"],
            "vat": {**topology["training_objective"]["vat"], "kd_weight": 0.5},
        },
    }
    with pytest.raises(RuntimeError, match="VAT kd_weight"):
        _validate_exact_resume_topology(
            args, {"world_size": world_size, "training_topology": changed}
        )
    changed_chunk = {
        **topology,
        "training_objective": {
            **topology["training_objective"],
            "vat": {
                **topology["training_objective"]["vat"],
                "chunk_size": args.vat_chunk_size + 1,
            },
        },
    }
    with pytest.raises(RuntimeError, match="VAT chunk_size"):
        _validate_exact_resume_topology(
            args, {"world_size": world_size, "training_topology": changed_chunk}
        )
    args.dflash_loss_objective = "decay"
    with pytest.raises(RuntimeError, match="loss_objective"):
        _validate_exact_resume_topology(args, metadata)


def test_checkpoint_preserves_objective_spelling_and_resumes_case_insensitively(
    tmp_path,
):
    from pathlib import Path

    from aspec.config.train_config import load_config
    from aspec.planning import compile_execution_plan
    from aspec.training.checkpoint import (
        _logical_training_topology,
        _validate_exact_resume_topology,
    )

    root = Path(__file__).parents[2]
    config_path = root / "configs/recipes/qwen3_8b_dflash.yaml"
    target = _fake_qwen_target(tmp_path)
    overrides = [
        f"model.target_model_path={target}",
        "training.dflash_loss_objective=DPACE",
    ]
    config = load_config(config_path=str(config_path), cli_args=overrides)
    args = compile_execution_plan(config, config_path=str(config_path)).to_runtime_args()
    topology = _logical_training_topology(args, args.world_size)
    assert topology["training_objective"]["loss_objective"] == "DPACE"
    metadata = {"world_size": args.world_size, "training_topology": topology}
    _validate_exact_resume_topology(args, metadata)

    args.dflash_loss_objective = "dpace"
    _validate_exact_resume_topology(args, metadata)

    saved_lowercase = {
        **topology,
        "training_objective": {
            **topology["training_objective"],
            "loss_objective": "dpace",
        },
    }
    args.dflash_loss_objective = "DPACE"
    _validate_exact_resume_topology(
        args, {"world_size": args.world_size, "training_topology": saved_lowercase}
    )

    args.dflash_loss_objective = "decay"
    with pytest.raises(RuntimeError, match="loss_objective"):
        _validate_exact_resume_topology(args, metadata)


def test_dspark_decay_checkpoint_topology_omits_legacy_unknown_objective(tmp_path):
    from pathlib import Path

    from aspec.config.train_config import load_config
    from aspec.planning import compile_execution_plan
    from aspec.training.checkpoint import (
        _logical_training_topology,
        _validate_exact_resume_topology,
    )

    root = Path(__file__).parents[2]
    config_path = root / "configs/examples/sglang_qwen3_8b_dspark.yaml"
    target = _fake_qwen_target(tmp_path)
    config = load_config(
        config_path=str(config_path),
        cli_args=[f"model.target_model_path={target}"],
    )
    args = compile_execution_plan(config, config_path=str(config_path)).to_runtime_args()
    topology = _logical_training_topology(args, args.world_size)
    assert "loss_objective" not in topology["training_objective"]
    _validate_exact_resume_topology(
        args, {"world_size": args.world_size, "training_topology": topology}
    )
    vat_config = load_config(
        config_path=str(config_path),
        cli_args=[
            f"model.target_model_path={target}",
            "training.dspark_loss_objective=vat",
            "training.dspark_confidence_head_alpha=0",
            "training.dspark_l1_loss_alpha=0",
        ],
    )
    vat_args = compile_execution_plan(
        vat_config, config_path=str(config_path)
    ).to_runtime_args()
    vat_topology = _logical_training_topology(vat_args, vat_args.world_size)
    assert vat_topology["training_objective"]["loss_objective"] == "vat"
    assert "vat" in vat_topology["training_objective"]
    _validate_exact_resume_topology(
        vat_args, {"world_size": vat_args.world_size, "training_topology": vat_topology}
    )


def test_vat_legacy_mixed_case_objective_exact_resumes(tmp_path):
    from pathlib import Path

    from aspec.config.train_config import load_config
    from aspec.planning import compile_execution_plan
    from aspec.training.checkpoint import (
        _logical_training_topology,
        _validate_exact_resume_topology,
    )

    root = Path(__file__).parents[2]
    config_path = root / "configs/recipes/qwen3_8b_dflash.yaml"
    target = _fake_qwen_target(tmp_path)
    config = load_config(
        config_path=str(config_path),
        cli_args=[
            f"model.target_model_path={target}",
            "training.dflash_loss_objective=dpace",
        ],
    )
    args = compile_execution_plan(config, config_path=str(config_path)).to_runtime_args()
    topology = _logical_training_topology(args, args.world_size)
    legacy = {
        **topology,
        "training_objective": {
            **topology["training_objective"],
            "loss_objective": "DPACE",
        },
    }
    _validate_exact_resume_topology(
        args, {"world_size": args.world_size, "training_topology": legacy}
    )


def test_continual_load_tolerates_only_new_vat_accept_head(tmp_path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemWriter

    from aspec.training.checkpoint import ModelState, _ContinualVatHeadLoadPlanner

    class Source(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    dcp.save(
        {"model_state": ModelState(Source())},
        storage_writer=FileSystemWriter(model_dir, per_thread_copy_ahead=0),
    )

    class Destination(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4))
            self.vat_accept_head = torch.nn.Linear(2, 1)

    destination = Destination()
    head_weight = destination.vat_accept_head.weight.detach().clone()
    head_bias = destination.vat_accept_head.bias.detach().clone()
    dcp.load(
        {"model_state": ModelState(destination)},
        checkpoint_id=str(model_dir),
        planner=_ContinualVatHeadLoadPlanner(),
    )
    torch.testing.assert_close(destination.weight, torch.arange(4, dtype=torch.float32))
    torch.testing.assert_close(destination.vat_accept_head.weight, head_weight)
    torch.testing.assert_close(destination.vat_accept_head.bias, head_bias)

    class Missing(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4))
            self.unexpected = torch.nn.Parameter(torch.ones(1))

    from torch.distributed.checkpoint.api import CheckpointException

    with pytest.raises(CheckpointException) as excinfo:
        dcp.load(
            {"model_state": ModelState(Missing())},
            checkpoint_id=str(model_dir),
            planner=_ContinualVatHeadLoadPlanner(),
        )
    assert "Missing key" in str(excinfo.value)
    assert "unexpected" in str(excinfo.value)


def test_vat_export_excludes_accept_head_and_rejects_unexpected_tensors(
    tmp_path, monkeypatch
):
    import json

    from aspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel
    from tools import convert_to_hf

    raw_config = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3_dspark",
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 32,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "num_target_layers": 1,
        "target_hidden_size": 16,
        "target_num_hidden_layers": 4,
        "target_layer_ids": [1],
        "mask_token_id": 31,
        "markov_rank": 4,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "tie_word_embeddings": False,
    }
    source = AutoEagle3DraftModel.from_config(
        AutoDraftModelConfig.from_dict(raw_config), torch_dtype=torch.float32
    )
    checkpoint = tmp_path / "iter_0000002"
    model_dir = checkpoint / "model"
    model_dir.mkdir(parents=True)
    (model_dir / ".metadata").write_bytes(b"stub")
    (checkpoint / "meta.json").write_text(
        json.dumps(
            {
                "training_topology": {
                    "draft_algorithm": "dspark",
                    "training_objective": {
                        "block_size": 7,
                        "loss_objective": "vat",
                    },
                }
            }
        )
    )
    config_path = tmp_path / "draft.json"
    config_path.write_text(json.dumps(raw_config), encoding="utf-8")
    wrapped = {
        f"model_state.model.draft_model.{key}": value.detach().clone()
        for key, value in source.state_dict().items()
    }
    wrapped["model_state.model.vat_accept_head.weight"] = torch.randn(1, 16)
    wrapped["model_state.model.vat_accept_head.bias"] = torch.randn(1)
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", lambda _: wrapped)
    output = tmp_path / "published"
    manifest = convert_to_hf.convert_checkpoint(
        input_dir=checkpoint,
        output_dir=output,
        config_path=config_path,
    )
    assert manifest["train_only_tensors"]["excluded"] == [
        "model_state.model.vat_accept_head.bias",
        "model_state.model.vat_accept_head.weight",
    ]
    from safetensors.torch import load_file

    exported = load_file(output / "model.safetensors")
    assert not any("vat_accept_head" in key for key in exported)

    wrapped["model_state.model.secret.weight"] = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="undeclared non-serving"):
        convert_to_hf.convert_checkpoint(
            input_dir=checkpoint,
            output_dir=tmp_path / "published2",
            config_path=config_path,
        )


def test_doctor_checks_vat_last_hidden_feature_config(tmp_path, monkeypatch):
    from aspec.commands.doctor import check_vat_feature_config

    def result():
        return {"checks": [], "errors": []}

    disabled = tmp_path / "disabled.yaml"
    disabled.write_text(
        "training:\n"
        "  dspark_loss_objective: vat\n"
        "inference:\n"
        "  store_last_hidden_states: false\n"
    )
    out = result()
    check_vat_feature_config(out, disabled)
    assert not out["checks"][0]["ok"]
    assert any("store_last_hidden_states" in error for error in out["errors"])

    quoted_disabled = tmp_path / "quoted_disabled.yaml"
    quoted_disabled.write_text(
        "training:\n"
        "  dspark_loss_objective: vat\n"
        "inference:\n"
        "  store_last_hidden_states: \"false\"\n"
    )
    out = result()
    check_vat_feature_config(out, quoted_disabled)
    assert not out["checks"][0]["ok"]
    assert any("store_last_hidden_states" in error for error in out["errors"])

    monkeypatch.setenv("ASPEC_DOCTOR_STORE_LAST_HIDDEN", "false")
    interpolated_disabled = tmp_path / "interpolated_disabled.yaml"
    interpolated_disabled.write_text(
        "training:\n"
        "  dspark_loss_objective: vat\n"
        "inference:\n"
        "  store_last_hidden_states: ${oc.env:ASPEC_DOCTOR_STORE_LAST_HIDDEN}\n"
    )
    out = result()
    check_vat_feature_config(out, interpolated_disabled)
    assert not out["checks"][0]["ok"]
    assert any("store_last_hidden_states" in error for error in out["errors"])

    interpolated_enabled = tmp_path / "interpolated_enabled.yaml"
    interpolated_enabled.write_text(
        "training:\n"
        "  dspark_loss_objective: vat\n"
        "inference:\n"
        "  target_prefill_memory_optimized: true\n"
        "  store_last_hidden_states: ${inference.target_prefill_memory_optimized}\n"
    )
    out = result()
    check_vat_feature_config(out, interpolated_enabled)
    assert out["checks"][0]["ok"]
    assert not out["errors"]

    prenorm = tmp_path / "prenorm.yaml"
    prenorm.write_text(
        "training:\n"
        "  dflash_loss_objective: vat\n"
        "inference:\n"
        "  store_last_hidden_states: true\n"
        "  last_hidden_states_prenorm: true\n"
    )
    out = result()
    check_vat_feature_config(out, prenorm)
    assert out["checks"][0]["ok"]
    assert not out["errors"]
    assert "verifier_norm" in out["checks"][0]["installed"]

    enabled = tmp_path / "enabled.yaml"
    enabled.write_text(
        "training:\n"
        "  dflash_loss_objective: vat\n"
        "inference:\n"
        "  store_last_hidden_states: true\n"
    )
    out = result()
    check_vat_feature_config(out, enabled)
    assert out["checks"][0]["ok"]
    assert not out["errors"]

    omitted = tmp_path / "omitted.yaml"
    omitted.write_text("training:\n  dspark_loss_objective: vat\n")
    out = result()
    check_vat_feature_config(out, omitted)
    assert out["checks"][0]["ok"]
    assert not out["errors"]

    decay = tmp_path / "decay.yaml"
    decay.write_text("training:\n  dspark_loss_objective: decay\n")
    out = result()
    check_vat_feature_config(out, decay)
    assert not out["checks"] and not out["errors"]


def test_doctor_megatron_applies_vat_config_check(tmp_path, monkeypatch):
    import aspec.commands.doctor as doctor

    disabled = tmp_path / "disabled.yaml"
    disabled.write_text(
        "training:\n"
        "  dspark_loss_objective: vat\n"
        "inference:\n"
        "  store_last_hidden_states: false\n"
    )
    monkeypatch.setattr(
        doctor,
        "_inspect_megatron_environment",
        lambda **_kwargs: {"checks": [], "errors": [], "ok": True},
    )
    out = doctor.inspect_environment(backend="megatron", config_path=disabled)
    assert not out["ok"]
    assert any(
        check["package"] == "target_last_hidden_state" and not check["ok"]
        for check in out["checks"]
    )
    assert any("store_last_hidden_states" in error for error in out["errors"])


def test_vat_plan_uses_schema_default_for_last_hidden():
    from omegaconf import OmegaConf

    from aspec.planning import _validate_vat_plan_config

    config = OmegaConf.create({
        "training": {
            "dflash_loss_objective": "vat",
            "dspark_loss_objective": "decay",
            "dflash_block_size": 4,
            "dflash_loss_decay_gamma": 2.0,
            "draft_context_parallel_size": 1,
            "dflash_packing": False,
            "vat": {
                "kd_weight": 1.0,
                "kd_temperature": 2.0,
                "accept_head_weight": 1.0,
                "self_cov_weight": 0.0,
                "self_cov_floor": 1e-6,
                "chunk_size": 8,
                "accept_mode": "greedy",
            },
        },
        "inference": {},
    })
    _validate_vat_plan_config(
        config, "dflash", {"architectures": ["DFlashDraftModel"]}, {}
    )


def test_vat_rejects_mtp_conditioning_and_indexer_warmup():
    from omegaconf import OmegaConf

    from aspec.planning import PlanCompileError, _validate_vat_plan_config

    config = OmegaConf.create(
        {
            "training": {
                "dflash_loss_objective": "vat",
                "dspark_loss_objective": "decay",
                "dflash_block_size": 4,
                "dflash_loss_decay_gamma": 2.0,
                "draft_context_parallel_size": 1,
                "dflash_packing": False,
                "vat": {
                    "kd_weight": 1.0,
                    "kd_temperature": 2.0,
                    "accept_head_weight": 1.0,
                    "self_cov_weight": 0.0,
                    "self_cov_floor": 1e-6,
                    "chunk_size": 8,
                    "accept_mode": "greedy",
                },
            },
            "inference": {"store_last_hidden_states": True},
        }
    )
    _validate_vat_plan_config(config, "dflash", {"architectures": ["DFlashDraftModel"]}, {})
    with pytest.raises(PlanCompileError, match="MTP conditioning"):
        _validate_vat_plan_config(
            config,
            "dflash",
            {"architectures": ["DFlashDraftModel"], "mtp_conditioning": {"mode": "hidden"}},
            {},
        )
    with pytest.raises(PlanCompileError, match="indexer warmup"):
        _validate_vat_plan_config(
            config,
            "dflash",
            {"architectures": ["DFlashDraftModel"]},
            {"dsa": {"training_stage": "indexer_warmup"}},
        )


def test_chunked_teacher_kl_and_match_empty_active_has_zero_grad():
    torch.manual_seed(13)
    rows, vocab, hidden = 3, 7, 4
    draft = torch.randn(rows, vocab, requires_grad=True)
    hidden_states = torch.randn(rows, hidden)
    weight = torch.randn(vocab, hidden)
    active = torch.empty(0, dtype=torch.long)
    kl, match = chunked_teacher_kl_and_match(
        draft, hidden_states, weight, temperature=1.5,
        chunk_rows=2, active=active, compute_kl=True,
    )
    assert torch.count_nonzero(kl) == 0
    assert not match.any()
    kl.sum().backward()
    assert draft.grad is not None
    assert torch.count_nonzero(draft.grad) == 0
