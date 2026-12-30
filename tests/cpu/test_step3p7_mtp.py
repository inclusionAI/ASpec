# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from aspec.models.draft.step3p7_mtp import Step3p7MTP, Step3p7MTPConfig


def step_config():
    return {
        "model_type": "step3p7",
        "text_config": {
            "model_type": "step3p5", "num_hidden_layers": 2, "num_nextn_predict_layers": 3,
            "hidden_size": 8, "intermediate_size": 16, "vocab_size": 32,
            "head_dim": 4, "num_attention_heads": 2, "num_attention_groups": 1,
            "attention_other_setting": {"num_attention_heads": 4, "num_attention_groups": 2},
            "moe_layers_enum": "1", "swiglu_limits_shared": [0, 7, 0, 0, 0],
            "layer_types": ["full_attention"] * 2 + ["sliding_attention"] * 3,
            "sliding_window": 3, "use_head_wise_attn_gate": True,
            "rope_theta": [5000000] * 2 + [10000] * 3,
            "partial_rotary_factors": [0.5, 0.5, 1.0, 1.0, 1.0],
            "rope_scaling": {"rope_type": "llama3"}, "yarn_only_types": ["full_attention"],
        },
    }


@pytest.fixture
def checkpoint(tmp_path):
    generator = torch.Generator().manual_seed(37)
    shapes = {
        "enorm": (8,), "hnorm": (8,), "eh_proj": (8, 16),
        "input_layernorm": (8,), "post_attention_layernorm": (8,),
        "self_attn.q_norm": (4,), "self_attn.k_norm": (4,),
        "self_attn.q_proj": (16, 8), "self_attn.k_proj": (8, 8),
        "self_attn.v_proj": (8, 8), "self_attn.o_proj": (8, 16), "self_attn.g_proj": (4, 8),
        "mlp.gate_proj": (16, 8), "mlp.up_proj": (16, 8), "mlp.down_proj": (8, 16),
        "transformer.shared_head.norm": (8,), "transformer.shared_head.output": (32, 8),
    }
    weights = {
        f"model.layers.{index}.{name}.weight": torch.randn(shape, generator=generator) * 0.2
        for index in range(2, 5) for name, shape in shapes.items()
    }
    weights["model.embed_tokens.weight"] = torch.randn(32, 8, generator=generator)
    save_file(weights, tmp_path / "predictors.safetensors")
    index = dict.fromkeys(weights, "predictors.safetensors")
    index["model.layers.1.moe.gate.weight"] = "unavailable.safetensors"
    index["lm_head.weight"] = "unavailable.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (tmp_path / "config.json").write_text(json.dumps(step_config()))
    return weights


@pytest.mark.parametrize("length", [2, 3, 4, 6, 7])
def test_native_step_chain(tmp_path, checkpoint, length):
    draft = Step3p7MTP.from_pretrained(tmp_path)
    ids = torch.arange(2 * (length + 4)).view(2, -1)
    positions = torch.arange(length)[None] + torch.tensor([[0], [1000]])
    target = torch.randn(2, length, 8, generator=torch.Generator().manual_seed(60), requires_grad=True)
    states = draft(ids[:, :-1], target, positions)
    assert len(states) == 3
    previous = target.detach()
    losses, reference_losses = [], []
    for depth, state in enumerate(states):
        prefix = f"model.layers.{depth + 2}."
        layer = draft.layers[depth]
        tokens = ids[:, depth + 1:depth + 1 + length]
        embedding = F.embedding(tokens, checkpoint["model.embed_tokens.weight"])
        fused = F.linear(torch.cat((layer.enorm(embedding), layer.hnorm(previous)), -1),
                         checkpoint[prefix + "eh_proj.weight"])
        x = layer.input_layernorm(fused)
        attention = layer.self_attn
        # Explicit per-head attention over each token's causal window.
        angles = positions[:, :, None, None] * torch.tensor([1.0, 0.01])

        def rotate(y):
            left, right = y.chunk(2, dim=-1)
            return torch.cat((left * angles.cos() - right * angles.sin(),
                              right * angles.cos() + left * angles.sin()), dim=-1)

        q = rotate(attention.q_norm(attention.q_proj(x).view(2, length, 4, 4)))
        k = rotate(attention.k_norm(attention.k_proj(x).view(2, length, 2, 4)))
        v = attention.v_proj(x).view(2, length, 2, 4)
        k, v = (a.repeat_interleave(2, dim=2) for a in (k, v))
        rows = []
        for i in range(length):
            window = slice(max(0, i - 2), i + 1)
            scores = (q[:, i:i + 1] * k[:, window]).sum(-1) / 2
            rows.append((scores.softmax(dim=1).unsqueeze(-1) * v[:, window]).sum(1))
        gated = torch.stack(rows, dim=1) * attention.g_proj(x).sigmoid().unsqueeze(-1)
        residual = fused + attention.o_proj(gated.flatten(2))
        previous = residual + layer.mlp(layer.post_attention_layernorm(residual))
        torch.testing.assert_close(state, previous)
        logits = draft.compute_logits(state, depth=depth)
        expected = F.linear(layer.shared_head.norm(previous),
                            checkpoint[prefix + "transformer.shared_head.output.weight"])
        torch.testing.assert_close(logits, expected)
        labels = ids[:, depth + 2:depth + 2 + length]
        losses.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten()))
        reference_losses.append(F.cross_entropy(expected.flatten(0, 1), labels.flatten()))

    # The last prediction must still depend on both earlier decoders.
    gradients = torch.autograd.grad(losses[-1], [layer.eh_proj.weight for layer in draft.layers],
                                    retain_graph=True)
    assert all(gradient.abs().sum() > 0 for gradient in gradients)
    sum(losses).backward()
    assert target.grad is None
    assert not draft.embed_tokens.weight.requires_grad
    # Adjacent blocks must accumulate gradients for their overlapping keys and values.
    attention_params = [p for layer in draft.layers for p in layer.self_attn.parameters()]
    expected_grads = torch.autograd.grad(sum(reference_losses), attention_params)
    for param, grad in zip(attention_params, expected_grads, strict=True):
        torch.testing.assert_close(param.grad, grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in draft.layers.parameters())


@pytest.mark.parametrize("field,value", [
    ("num_nextn_predict_layers", 1), ("moe_layers_enum", "1,3"), ("use_head_wise_attn_gate", False),
    ("partial_rotary_factors", [0.5] * 5), ("layer_types", ["full_attention"] * 5),
    ("swiglu_limits_shared", [0, 7, 0, 1, 0]), ("sliding_window", 0),
    ("rms_norm_eps", float("nan")), ("rope_theta", [0] * 5),
])
def test_step_rejects_unsupported_predictor_semantics(field, value):
    config = step_config()
    config["text_config"][field] = value
    with pytest.raises(ValueError, match="Step"):
        Step3p7MTPConfig.from_config(config)


@pytest.mark.parametrize("extra", [False, True])
def test_step_requires_exact_predictor_keys(tmp_path, checkpoint, extra):
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    if extra:
        index["weight_map"]["model.layers.5.eh_proj.weight"] = "predictors.safetensors"
    else:
        del index["weight_map"]["model.layers.3.transformer.shared_head.output.weight"]
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Invalid Step MTP weights"):
        Step3p7MTP.from_pretrained(tmp_path)


def test_step_rejects_invalid_depth_and_misaligned_inputs():
    model = Step3p7MTP(Step3p7MTPConfig.from_config(step_config()))
    hidden = torch.zeros(1, 2, 8)
    with pytest.raises(ValueError, match="three future tokens"):
        model(torch.zeros(1, 4, dtype=torch.long), hidden, torch.arange(2)[None])
    for depth in (-1, 3, True):
        with pytest.raises(ValueError, match="depth"):
            model.compute_logits(hidden, depth=depth)
