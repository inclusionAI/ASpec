# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity and edge cases for VAT fused KL+top-1 match kernels."""

import os

import pytest
import torch
import torch.nn.functional as F

if os.environ.get("ASPEC_RUN_GPU_INTEGRATION") != "1":
    pytest.skip("set ASPEC_RUN_GPU_INTEGRATION=1 for GPU integration", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)
pytest.importorskip("triton")

from aspec.models.ops.jetspec_kl import (  # noqa: E402
    tiled_forward_kl_and_match_from_logits,
)
from aspec.models.ops.vat import chunked_teacher_kl_and_match  # noqa: E402


def _reference_kl_and_match(draft, target, temperature):
    log_q = F.log_softmax(draft.float() / temperature, dim=-1)
    log_p = F.log_softmax(target.float() / temperature, dim=-1)
    kl = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
    kl = kl * (temperature * temperature)
    match = draft.detach().argmax(-1) == target.detach().argmax(-1)
    return kl, match


@pytest.mark.parametrize("vocab,rows", [(3, 1), (127, 7), (4097, 5), (16385, 3)])
@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_tiled_kl_and_match_matches_reference(vocab, rows, temperature):
    generator = torch.Generator(device="cuda").manual_seed(vocab + rows)
    draft_base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                             generator=generator)
    target = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                         generator=generator)
    expected_kl, expected_match = _reference_kl_and_match(
        draft_base, target, temperature
    )
    draft = draft_base.clone().requires_grad_(True)
    actual_kl, actual_match = tiled_forward_kl_and_match_from_logits(
        draft, target, temperature
    )
    torch.testing.assert_close(actual_kl, expected_kl, rtol=2e-3, atol=2e-3)
    assert torch.equal(actual_match, expected_match)
    weights = torch.linspace(0.5, 1.5, rows, device="cuda")
    (actual_kl * weights).sum().backward()
    reference_draft = draft_base.clone().requires_grad_(True)
    ref_kl, _ = _reference_kl_and_match(reference_draft, target, temperature)
    (ref_kl * weights).sum().backward()
    error = ((draft.grad.float() - reference_draft.grad.float()).norm()
             / reference_draft.grad.float().norm().clamp_min(1e-6))
    assert error.item() < 1e-2
    assert ((draft.grad.float() - reference_draft.grad.float()).abs().max()
            <= 2e-2 * reference_draft.grad.float().abs().max().clamp_min(1e-8))


def test_tiled_kl_and_match_ties_and_nan_semantics():
    vocab, rows = 8193, 3
    generator = torch.Generator(device="cuda").manual_seed(17)
    draft = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                        generator=generator)
    target = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                         generator=generator)
    # Equal maxima in two different tiles: argmax must choose the first index.
    draft[0, 9] = draft[0, 4100] = 50.0
    target[0, 9] = 50.0
    # Teacher maximum in a later tile matches a separate draft maximum.
    draft[1, 12] = 0.0
    target[1, 4102] = 0.0
    draft[1, 4102] = 0.0
    # NaN must propagate like PyTorch argmax (first NaN wins).
    draft[2, 4098] = float("nan")
    target[2, 4098] = 0.0
    expected_kl, expected_match = _reference_kl_and_match(draft, target, 1.0)
    actual_kl, actual_match = tiled_forward_kl_and_match_from_logits(
        draft, target, 1.0
    )
    torch.testing.assert_close(actual_kl, expected_kl, rtol=2e-3, atol=2e-3,
                               equal_nan=True)
    assert torch.equal(actual_match, expected_match)


def test_chunked_teacher_kl_and_match_matches_reference_and_skips_inactive():
    torch.manual_seed(11)
    rows, hidden, vocab = 9, 16, 4097
    generator = torch.Generator(device="cuda").manual_seed(23)
    draft_base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                             generator=generator) * 0.5
    hidden_states = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16,
                                generator=generator)
    weight = torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16,
                         generator=generator) * 0.2
    active = torch.tensor([0, 2, 3, 6, 8], device="cuda")
    temperature = 1.5
    weights = torch.linspace(0.5, 1.5, rows, device="cuda")
    weights_flat = torch.zeros(rows, device="cuda")
    weights_flat[active] = weights[active]

    draft = draft_base.clone().requires_grad_(True)
    actual_kl, actual_match = chunked_teacher_kl_and_match(
        draft, hidden_states, weight,
        temperature=temperature, chunk_rows=2, active=active, compute_kl=True,
    )
    inactive = torch.ones(rows, dtype=torch.bool, device="cuda")
    inactive[active] = False
    assert torch.all(actual_kl[inactive] == 0)
    assert not torch.any(actual_match[inactive])

    expected_kl, expected_match = _reference_kl_and_match(
        draft_base, hidden_states @ weight.t(), temperature
    )
    torch.testing.assert_close(actual_kl[active], expected_kl[active],
                               rtol=2e-3, atol=2e-3)
    assert torch.equal(actual_match[active], expected_match[active])
    (actual_kl * weights_flat).sum().backward()

    reference_draft = draft_base.clone().requires_grad_(True)
    ref_kl, _ = _reference_kl_and_match(
        reference_draft, hidden_states @ weight.t(), temperature
    )
    (ref_kl * weights_flat).sum().backward()
    assert torch.equal(draft.grad[inactive],
                       torch.zeros_like(draft.grad[inactive]))
    error = ((draft.grad.float() - reference_draft.grad.float()).norm()
             / reference_draft.grad.float().norm().clamp_min(1e-6))
    assert error.item() < 1e-2


def test_chunked_indexed_kl_and_match_matches_reference_gpu(monkeypatch):
    import aspec.models.ops.vat as vat_ops

    fused_calls = []
    fused_cls = vat_ops._ChunkedIndexedKLAndMatchFused
    original_forward = fused_cls.forward

    def tracked_forward(ctx, *args, **kwargs):
        fused_calls.append(1)
        return original_forward(ctx, *args, **kwargs)

    monkeypatch.setattr(fused_cls, "forward", staticmethod(tracked_forward))
    torch.manual_seed(67)
    rows, vocab, context = 6, 4097, 11
    generator = torch.Generator(device="cuda").manual_seed(71)
    draft_base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                             generator=generator) * 0.5
    teacher_table = torch.randn(context, vocab, device="cuda",
                                dtype=torch.bfloat16, generator=generator) * 0.5
    indices = torch.tensor([0, 3, 10, 4, 7, 1], device="cuda", dtype=torch.int64)
    active = torch.tensor([0, 2, 4, 5], device="cuda")
    temperature = 1.5
    weights_flat = torch.zeros(rows, device="cuda")
    weights_flat[active] = torch.linspace(0.5, 1.5, active.numel(), device="cuda")
    draft = draft_base.clone().requires_grad_(True)
    kl, match = vat_ops.chunked_indexed_kl_and_match(
        draft, teacher_table, indices,
        temperature=temperature, chunk_rows=2, active=active,
    )
    assert fused_calls, "CUDA BF16 indexed VAT KL should use the fused path"
    teacher = teacher_table[indices]
    reference_input = draft_base.clone().requires_grad_(True)
    log_p = F.log_softmax(teacher.float() / temperature, dim=-1)
    log_q = F.log_softmax(reference_input.float() / temperature, dim=-1)
    reference = (
        F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
        * temperature ** 2
    )
    expected_match = draft_base.argmax(-1) == teacher.argmax(-1)
    inactive = torch.ones(rows, dtype=torch.bool, device="cuda")
    inactive[active] = False
    assert torch.all(kl[inactive] == 0)
    assert not torch.any(match[inactive])
    torch.testing.assert_close(kl[active], reference[active], rtol=2e-3, atol=2e-3)
    assert torch.equal(match[active], expected_match[active])
    (kl * weights_flat).sum().backward()
    (reference * weights_flat).sum().backward()
    error = (
        (draft.grad.float() - reference_input.grad.float()).norm()
        / reference_input.grad.float().norm().clamp_min(1e-6)
    )
    assert error.item() < 1e-2


def test_chunked_teacher_kl_and_match_empty_active_rows():
    hidden = torch.randn(3, 16, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(127, 16, device="cuda", dtype=torch.bfloat16)
    draft = torch.randn(3, 127, device="cuda", dtype=torch.bfloat16,
                        requires_grad=True)
    active = torch.empty(0, device="cuda", dtype=torch.long)
    kl, match = chunked_teacher_kl_and_match(
        draft, hidden, weight,
        temperature=1.0, chunk_rows=4, active=active, compute_kl=True,
    )
    assert torch.equal(kl, torch.zeros_like(kl))
    assert not torch.any(match)
    kl.sum().backward()
    assert torch.equal(draft.grad, torch.zeros_like(draft.grad))


def test_chunked_teacher_kl_fused_restores_forward_autocast(monkeypatch):
    import aspec.models.ops.vat as vat_ops

    fused_calls = []
    fused_cls = vat_ops._ChunkedTeacherKLAndMatchFused
    original_forward = fused_cls.forward

    def tracked_forward(ctx, *args, **kwargs):
        fused_calls.append(1)
        return original_forward(ctx, *args, **kwargs)

    monkeypatch.setattr(fused_cls, "forward", staticmethod(tracked_forward))
    torch.manual_seed(79)
    rows, hidden, vocab = 6, 16, 4097
    generator = torch.Generator(device="cuda").manual_seed(83)
    draft_base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                             generator=generator) * 0.5
    hidden_states = torch.randn(rows, hidden, device="cuda",
                                dtype=torch.float32, generator=generator)
    weight = torch.randn(vocab, hidden, device="cuda",
                         dtype=torch.float32, generator=generator) * 0.2
    active = torch.tensor([0, 2, 3, 5], device="cuda")
    weights_flat = torch.zeros(rows, device="cuda")
    weights_flat[active] = torch.linspace(0.5, 1.5, active.numel(), device="cuda")
    draft = draft_base.clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        kl, match = chunked_teacher_kl_and_match(
            draft, hidden_states, weight,
            temperature=1.7, chunk_rows=2, active=active, compute_kl=True,
        )
    assert fused_calls, "autocast VAT KL should use the fused path"
    (kl * weights_flat).sum().backward()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        teacher = F.linear(hidden_states, weight)
    reference_input = draft_base.clone().requires_grad_(True)
    log_p = F.log_softmax(teacher.float() / 1.7, dim=-1)
    log_q = F.log_softmax(reference_input.float() / 1.7, dim=-1)
    reference = (
        F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
        * 1.7 ** 2
    )
    expected_match = draft_base.argmax(-1) == teacher.argmax(-1)
    inactive = torch.ones(rows, dtype=torch.bool, device="cuda")
    inactive[active] = False
    assert torch.all(kl[inactive] == 0)
    assert not torch.any(match[inactive])
    torch.testing.assert_close(kl[active], reference[active], rtol=2e-3, atol=2e-3)
    assert torch.equal(match[active], expected_match[active])
    (reference * weights_flat).sum().backward()
    assert torch.equal(
        draft.grad[inactive], torch.zeros_like(draft.grad[inactive])
    )
    error = (
        (draft.grad.float() - reference_input.grad.float()).norm()
        / reference_input.grad.float().norm().clamp_min(1e-6)
    )
    assert error.item() < 1e-2


def test_chunked_teacher_kl_fused_binds_noncurrent_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    torch.manual_seed(41)
    rows, hidden, vocab = 5, 16, 4097
    device = torch.device("cuda:1")
    generator = torch.Generator(device=device).manual_seed(47)
    draft_base = torch.randn(rows, vocab, device=device, dtype=torch.bfloat16,
                             generator=generator) * 0.5
    hidden_states = torch.randn(rows, hidden, device=device,
                                dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(vocab, hidden, device=device, dtype=torch.bfloat16,
                         generator=generator) * 0.2
    active = torch.tensor([0, 1, 3], device=device)
    weights = torch.zeros(rows, device=device)
    weights[active] = torch.tensor([1.0, 0.5, 2.0], device=device)
    draft_reference = draft_base.clone().requires_grad_(True)
    with torch.cuda.device(1):
        reference_kl, reference_match = chunked_teacher_kl_and_match(
            draft_reference, hidden_states, weight,
            temperature=1.5, chunk_rows=2, active=active, compute_kl=True,
        )
        (reference_kl * weights).sum().backward()
    draft = draft_base.clone().requires_grad_(True)
    with torch.cuda.device(0):
        kl, match = chunked_teacher_kl_and_match(
            draft, hidden_states, weight,
            temperature=1.5, chunk_rows=2, active=active, compute_kl=True,
        )
        (kl * weights).sum().backward()
    assert kl.device == device
    assert match.device == device
    torch.testing.assert_close(kl, reference_kl, atol=1e-6, rtol=1e-6)
    assert torch.equal(match, reference_match)
    assert draft.grad is not None and torch.isfinite(draft.grad).all()
    torch.testing.assert_close(draft.grad, draft_reference.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("indexed", [False, True])
def test_tiled_l1_and_match_matches_reference_and_replay_cache(indexed, monkeypatch):
    import aspec.models.ops.tiled_l1 as tiled_l1_module
    from aspec.models.ops.tiled_l1 import tiled_l1_and_match_from_logits

    launches = []
    original_kernels = {
        name: getattr(tiled_l1_module, name)
        for name in ("_stats_match", "_merge_stats_match", "_partials", "_merge_partials")
    }

    class _TrackedKernel:
        def __init__(self, name, kernel):
            self.name = name
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(self.name)
                return self.kernel[grid](*args, **kwargs)
            return launch

    for name, kernel in original_kernels.items():
        monkeypatch.setattr(tiled_l1_module, name, _TrackedKernel(name, kernel))

    torch.manual_seed(31)
    rows, vocab, context = 5, 8193, 17
    generator = torch.Generator(device="cuda").manual_seed(41)
    draft_base = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                             generator=generator) * 0.5
    teacher_rows = torch.randn(context, vocab, device="cuda", dtype=torch.bfloat16,
                               generator=generator) * 0.5
    if indexed:
        indices = torch.tensor([0, 3, 7, 11, 16], device="cuda", dtype=torch.int64)
        teacher = teacher_rows
    else:
        indices = None
        teacher = teacher_rows[:rows].contiguous()

    draft = draft_base.clone().requires_grad_(True)
    cache = {}
    loss, match = tiled_l1_and_match_from_logits(
        draft, teacher, target_indices=indices, _replay_cache=cache
    )
    assert "match_statistics" in cache
    assert launches == [
        "_stats_match", "_merge_stats_match", "_partials", "_merge_partials"
    ]
    expected_target = teacher[indices] if indexed else teacher
    reference_input = draft_base.clone().requires_grad_(True)
    reference = (
        reference_input.double().softmax(-1)
        - expected_target.double().softmax(-1)
    ).abs().sum(-1)
    expected_match = draft_base.argmax(-1) == expected_target.argmax(-1)
    torch.testing.assert_close(loss.double(), reference, atol=2e-6, rtol=2e-6)
    assert torch.equal(match, expected_match)
    weights = torch.linspace(0.5, 1.5, rows, device="cuda")
    (loss * weights).sum().backward()
    (reference * weights).sum().backward()
    relative = ((draft.grad.float() - reference_input.grad.float()).norm()
                / reference_input.grad.float().norm())
    assert relative.item() < 1e-2

    # Replaying the same head chunk must reuse cached statistics and match.
    launches_before_replay = list(launches)
    draft_replay = draft_base.clone().requires_grad_(True)
    replay_loss, replay_match = tiled_l1_and_match_from_logits(
        draft_replay, teacher, target_indices=indices, _replay_cache=cache
    )
    assert launches == launches_before_replay
    assert torch.equal(replay_loss, loss.detach())
    assert torch.equal(replay_match, match)
    (replay_loss * weights).sum().backward()
    torch.testing.assert_close(draft_replay.grad, draft.grad, atol=1e-3, rtol=2e-2)


def test_tiled_l1_and_match_ties_and_nan_semantics():
    from aspec.models.ops.tiled_l1 import tiled_l1_and_match_from_logits

    rows, vocab = 3, 8193
    generator = torch.Generator(device="cuda").manual_seed(53)
    draft = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                        generator=generator)
    teacher = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16,
                          generator=generator)
    draft[0, 7] = draft[0, 4100] = 50.0
    teacher[0, 7] = 50.0
    draft[1, 12] = draft[1, 4103] = 50.0
    teacher[1, 4103] = 50.0
    draft[2, 4105] = float("nan")
    teacher[2, 4105] = float("nan")
    loss, match = tiled_l1_and_match_from_logits(draft, teacher)
    assert torch.isfinite(loss[:2]).all()
    assert torch.isnan(loss[2])
    assert torch.equal(match, draft.argmax(-1) == teacher.argmax(-1))


def test_tiled_l1_and_match_binds_noncurrent_device():
    from aspec.models.ops.tiled_l1 import tiled_l1_and_match_from_logits

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    torch.manual_seed(37)
    rows, vocab = 4, 8193
    device = torch.device("cuda:1")
    generator = torch.Generator(device=device).manual_seed(43)
    draft_base = torch.randn(rows, vocab, device=device, dtype=torch.bfloat16,
                             generator=generator) * 0.5
    teacher = torch.randn(rows, vocab, device=device, dtype=torch.bfloat16,
                          generator=generator) * 0.5
    draft = draft_base.clone().requires_grad_(True)
    with torch.cuda.device(0):
        loss, match = tiled_l1_and_match_from_logits(draft, teacher)
        weights = torch.linspace(0.5, 1.5, rows, device=device)
        (loss * weights).sum().backward()
    assert loss.device == device
    assert match.device == device
    assert draft.grad is not None and torch.isfinite(draft.grad).all()
    reference_input = draft_base.cpu().double().requires_grad_(True)
    reference = (
        reference_input.softmax(-1)
        - teacher.cpu().double().softmax(-1)
    ).abs().sum(-1)
    expected_match = draft_base.cpu().argmax(-1) == teacher.cpu().argmax(-1)
    torch.testing.assert_close(
        loss.detach().cpu().double(), reference.detach(), atol=2e-6, rtol=2e-6
    )
    assert torch.equal(match.cpu(), expected_match)
    (reference * weights.detach().cpu()).sum().backward()
    relative = (
        (draft.grad.detach().cpu().float() - reference_input.grad.float()).norm()
        / reference_input.grad.float().norm()
    )
    assert relative.item() < 1e-2


def test_dspark_vat_kd_model_gpu_uses_chunked_teacher_projection(monkeypatch):
    import aspec.models.dspark as dspark_module
    from aspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
    from aspec.models.dspark import DSparkModel

    calls = []
    original = dspark_module.chunked_teacher_kl_and_match

    def tracked(*args, **kwargs):
        calls.append(kwargs.get("compute_kl"))
        return original(*args, **kwargs)

    def fail_if_full_logits(*args, **kwargs):
        raise AssertionError("DSpark VAT KD must not materialize full teacher logits")

    monkeypatch.setattr(dspark_module, "chunked_teacher_kl_and_match", tracked)
    monkeypatch.setattr(dspark_module, "chunked_kl_from_logits", fail_if_full_logits)
    monkeypatch.setattr(
        dspark_module, "chunked_indexed_kl_and_match", fail_if_full_logits
    )
    torch.manual_seed(79)
    config = DSparkConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        vocab_size=8193, mask_token_id=8192, markov_rank=16,
        num_target_layers=1, target_hidden_size=64, target_num_hidden_layers=4,
        target_layer_ids=[1], enable_confidence_head=True,
        confidence_head_with_markov=True, max_position_embeddings=128,
    )
    draft = DSparkDraftModel(config).cuda().bfloat16()
    draft.embed_tokens.requires_grad_(False)
    model = DSparkModel(
        draft, block_size=4, num_anchors=2,
        ce_loss_alpha=0.1, l1_loss_alpha=0.0, confidence_head_alpha=0.0,
        loss_objective="vat", attention_backend="sdpa",
        vat_kd_weight=1.0, vat_kd_temperature=2.0, vat_chunk_size=64,
    ).cuda().bfloat16()
    generator = torch.Generator(device="cuda").manual_seed(101)
    input_ids = torch.randint(0, 8193, (1, 24), device="cuda", generator=generator)
    hidden_states = [
        torch.randn(1, 24, 64, device="cuda", dtype=torch.bfloat16,
                    generator=generator)
    ]
    lm_head = torch.randn(8193, 64, device="cuda", dtype=torch.bfloat16,
                          generator=generator) * 0.05
    last_hidden = torch.randn(1, 24, 64, device="cuda", dtype=torch.bfloat16,
                              generator=generator)
    anchors_t = torch.tensor([[2, 10]], device="cuda")
    keep_t = torch.tensor([[True, True]], device="cuda")
    loss, accuracy, *_rest, components, terms = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=torch.ones(1, 24, device="cuda"),
        lm_head_weight=lm_head,
        last_hidden_states=last_hidden,
        injected_anchors=anchors_t,
        injected_keep_mask=keep_t,
    )
    assert torch.isfinite(loss)
    assert calls and all(calls)
    assert "vat/kd_loss" in components
    loss.backward()
    assert torch.isfinite(draft.markov_head.markov_w1.weight.grad).all()
    assert torch.isfinite(draft.confidence_head.proj.weight.grad).all()
    assert terms[1] >= 0


@pytest.mark.parametrize(
    "seq_len,num_anchors,anchors,keep,expected_kernel",
    [
        (24, 2, [2, 10], [True, True], "match_tiled_fp32"),
        (12, 4, [1, 3, 5, 7], [True, True, True, True],
         "indexed_match_tiled_fp32"),
    ],
)
def test_dspark_vat_model_gpu_uses_fused_l1_match(
    seq_len, num_anchors, anchors, keep, expected_kernel
):
    from aspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
    from aspec.models.dspark import DSparkModel

    torch.manual_seed(77)
    config = DSparkConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        vocab_size=8193, mask_token_id=8192, markov_rank=16,
        num_target_layers=1, target_hidden_size=64, target_num_hidden_layers=4,
        target_layer_ids=[1], enable_confidence_head=True,
        confidence_head_with_markov=True, max_position_embeddings=128,
    )
    draft = DSparkDraftModel(config).cuda().bfloat16()
    draft.embed_tokens.requires_grad_(False)
    model = DSparkModel(
        draft, block_size=4, num_anchors=num_anchors,
        ce_loss_alpha=0.1, l1_loss_alpha=0.9, confidence_head_alpha=0.0,
        loss_objective="vat", attention_backend="sdpa", vat_chunk_size=64,
    ).cuda().bfloat16()
    generator = torch.Generator(device="cuda").manual_seed(91)
    input_ids = torch.randint(0, 8193, (1, seq_len), device="cuda",
                              generator=generator)
    hidden_states = [
        torch.randn(1, seq_len, 64, device="cuda", dtype=torch.bfloat16,
                    generator=generator)
    ]
    lm_head = torch.randn(8193, 64, device="cuda", dtype=torch.bfloat16,
                          generator=generator) * 0.05
    last_hidden = torch.randn(1, seq_len, 64, device="cuda",
                              dtype=torch.bfloat16, generator=generator)
    anchors_t = torch.tensor([anchors], device="cuda")
    keep_t = torch.tensor([keep], device="cuda", dtype=torch.bool)
    loss, accuracy, *_rest, components, terms = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=torch.ones(1, seq_len, device="cuda"),
        lm_head_weight=lm_head,
        last_hidden_states=last_hidden,
        injected_anchors=anchors_t,
        injected_keep_mask=keep_t,
    )
    assert torch.isfinite(loss)
    if torch.cuda.get_device_capability() in {(9, 0), (12, 0)}:
        assert expected_kernel in model.l1_kernel_invocations
    else:
        assert not any(
            "match_tiled" in key for key in model.l1_kernel_invocations
        )
    for key in ("ce_loss", "l1_loss", "vat/accept_loss", "vat/mean_accepted"):
        assert key in components
    loss.backward()
    assert torch.isfinite(draft.markov_head.markov_w1.weight.grad).all()
    assert torch.isfinite(draft.confidence_head.proj.weight.grad).all()
    assert terms[1] >= 0


def test_dflash_vat_model_gpu_uses_fused_kl_match(monkeypatch):
    import aspec.models.ops.vat as vat_ops
    from aspec.models.dflash import DFlashModel
    from aspec.models.draft.dflash import DFlashConfig, DFlashDraftModel

    fused_calls = []
    fused_cls = vat_ops._ChunkedTeacherKLAndMatchFused
    original_forward = fused_cls.forward

    def tracked_forward(ctx, *args, **kwargs):
        fused_calls.append(1)
        return original_forward(ctx, *args, **kwargs)

    monkeypatch.setattr(fused_cls, "forward", staticmethod(tracked_forward))
    torch.manual_seed(79)
    config = DFlashConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=8193,
        rms_norm_eps=1e-6, max_position_embeddings=128, rope_theta=10000.0,
        num_target_layers=1, target_hidden_size=64,
        target_num_hidden_layers=4, mask_token_id=8192,
    )
    draft = DFlashDraftModel(config).cuda().bfloat16()
    draft.embed_tokens.requires_grad_(False)
    model = DFlashModel(
        draft, block_size=4, num_anchors=4, attention_backend="sdpa",
        loss_objective="vat", loss_decay_gamma=2.0, l1_loss_alpha=0.0,
        vat_kd_weight=1.0, vat_kd_temperature=2.0, vat_chunk_size=64,
    ).cuda().bfloat16()
    generator = torch.Generator(device="cuda").manual_seed(97)
    input_ids = torch.randint(0, 8193, (1, 32), device="cuda",
                              generator=generator)
    hidden_states = [
        torch.randn(1, 32, 64, device="cuda", dtype=torch.bfloat16,
                    generator=generator)
    ]
    lm_head = torch.randn(8193, 64, device="cuda", dtype=torch.bfloat16,
                          generator=generator) * 0.05
    last_hidden = torch.randn(1, 32, 64, device="cuda", dtype=torch.bfloat16,
                              generator=generator)
    loss, accuracy, *_rest, components, terms = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=torch.ones(1, 32, device="cuda"),
        lm_head_weight=lm_head,
        last_hidden_states=last_hidden,
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(accuracy)
    assert fused_calls, "DFlash VAT model must dispatch to the fused KL+match path"
    for key in (
        "vat/kd_loss", "vat/accept_loss", "vat/self_cov_loss",
        "vat/mean_accepted",
    ):
        assert key in components
    loss.backward()
    assert torch.isfinite(model.vat_accept_head.weight.grad).all()
    assert terms[1] >= 0


def test_vat_multi_step_training_stays_finite_on_gpu():
    from aspec.models.dflash import DFlashModel
    from aspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
    from aspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
    from aspec.models.dspark import DSparkModel

    generator = torch.Generator(device="cuda").manual_seed(131)
    input_ids = torch.randint(0, 257, (1, 16), device="cuda", generator=generator)
    hidden = [torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16, generator=generator)]
    lm_head = torch.randn(257, 32, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.05
    last_hidden = torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16, generator=generator)
    batch = {
        "input_ids": input_ids,
        "hidden_states_list": hidden,
        "loss_mask": torch.ones(1, 16, device="cuda"),
        "lm_head_weight": lm_head,
        "last_hidden_states": last_hidden,
    }
    dflash_config = DFlashConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=257,
        rms_norm_eps=1e-6, max_position_embeddings=64, rope_theta=10000.0,
        num_target_layers=1, target_hidden_size=32,
        target_num_hidden_layers=4, mask_token_id=256,
    )
    dflash_draft = DFlashDraftModel(dflash_config).cuda().bfloat16()
    dflash_draft.embed_tokens.requires_grad_(False)
    dflash = DFlashModel(
        dflash_draft, block_size=4, num_anchors=2, attention_backend="sdpa",
        loss_objective="vat", loss_decay_gamma=2.0, l1_loss_alpha=0.0,
        vat_kd_weight=1.0, vat_kd_temperature=2.0, vat_chunk_size=32,
    ).cuda().bfloat16()
    dspark_config = DSparkConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        vocab_size=257, mask_token_id=256, markov_rank=8,
        num_target_layers=1, target_hidden_size=32, target_num_hidden_layers=4,
        target_layer_ids=[1], enable_confidence_head=True,
        confidence_head_with_markov=True, max_position_embeddings=64,
    )
    dspark_draft = DSparkDraftModel(dspark_config).cuda().bfloat16()
    dspark_draft.embed_tokens.requires_grad_(False)
    dspark = DSparkModel(
        dspark_draft, block_size=4, num_anchors=2, ce_loss_alpha=0.1,
        l1_loss_alpha=0.9, confidence_head_alpha=0.0, loss_objective="vat",
        attention_backend="sdpa", vat_chunk_size=32,
    ).cuda().bfloat16()
    for model in (dflash, dspark):
        expected_heads = (
            [p for name, p in model.named_parameters() if "confidence_head" in name]
            if isinstance(model, DSparkModel)
            else [p for name, p in model.named_parameters() if "vat_accept_head" in name]
        )
        assert expected_heads
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1e-4)
        for step in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch)[0]
            assert torch.isfinite(loss), f"{type(model).__name__} loss non-finite at step {step}"
            loss.backward()
            grads = [p.grad for p in parameters if p.grad is not None]
            assert grads, f"{type(model).__name__} produced no gradients at step {step}"
            assert all(torch.isfinite(grad).all() for grad in grads), (
                f"{type(model).__name__} non-finite gradient at step {step}"
            )
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in expected_heads
            ), f"{type(model).__name__} VAT head missing a finite gradient at step {step}"
            optimizer.step()
            assert all(torch.isfinite(p).all() for p in parameters), (
                f"{type(model).__name__} non-finite parameter after step {step}"
            )
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in expected_heads
        )


def test_dflash_vat_accept_head_checkpoint_roundtrip_gpu(tmp_path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemWriter

    from aspec.models.dflash import DFlashModel
    from aspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
    from aspec.training.checkpoint import ModelState

    def build():
        config = DFlashConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, vocab_size=257,
            rms_norm_eps=1e-6, max_position_embeddings=64, rope_theta=10000.0,
            num_target_layers=1, target_hidden_size=32,
            target_num_hidden_layers=4, mask_token_id=256,
        )
        draft = DFlashDraftModel(config).cuda().bfloat16()
        draft.freeze_embedding()
        return DFlashModel(
            draft, block_size=4, num_anchors=2, attention_backend="sdpa",
            loss_objective="vat", loss_decay_gamma=2.0, l1_loss_alpha=0.0,
            vat_kd_weight=1.0, vat_kd_temperature=2.0, vat_chunk_size=32,
        ).cuda().bfloat16()

    torch.manual_seed(149)
    source = build()
    checkpoint_dir = tmp_path / "dflash_vat"
    dcp.save(
        {"model_state": ModelState(source)},
        storage_writer=FileSystemWriter(checkpoint_dir, per_thread_copy_ahead=0),
    )
    restored = build()
    dcp.load(
        {"model_state": ModelState(restored)},
        checkpoint_id=str(checkpoint_dir),
    )
    assert restored.vat_accept_head is not None
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], expected, rtol=0, atol=0)
