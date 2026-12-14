# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare the Step MTP chain with the published Step decoder on fixed Target features.

The upstream model ships the decoder but omits the MTP wrapper. Feed the native
projections and pre-head states as specified by SGLang v0.5.21 step3p5_mtp.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.func import functional_call
from torch.nn import functional as F
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from aspec.models.draft.step3p7_mtp import Step3p7MTP

# Pin the executable reference files distributed with stepfun-ai/Step-3.7-Flash.
REFERENCE = {
    "configuration_step3p7.py": "4689fe2daf39501d5ce17f1d947cf9c5c78ab0950f80807f64ecd2de1ce8bb81",
    "modeling_step3p7.py": "e95bc19e9ea318ddf83d6588481b12c102b779cc935b8a426a45b85bc25fef3d",
    "vision_encoder.py": "88adf0a61c84254c68d3a32544856eff7c3283fa2f3cd6914e94857dba36b5f2",
}


def reference_classes(directory):
    for name, digest in REFERENCE.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Step reference revision: {name}")
    return tuple(
        get_class_from_dynamic_module(f"modeling_step3p7.{name}", str(directory), local_files_only=True)
        for name in ("Step3p7TextConfig", "Step3p7DecoderLayer", "Step3p7RMSNorm")
    )


def reference(path, classes, ids, hidden, positions):
    config_cls, decoder_cls, norm_cls = classes
    config = config_cls(**json.loads((path / "config.json").read_text())["text_config"])
    config._attn_implementation = "sdpa"
    norm = norm_cls(config.hidden_size, eps=config.rms_norm_eps).to(hidden.device)
    params = {}
    results = []
    with safe_open(path / "model-00024.safetensors", framework="pt") as shard:
        embedding = shard.get_tensor("model.embed_tokens.weight").to(hidden)
        for depth in range(3):
            index = config.num_hidden_layers + depth
            prefix = f"model.layers.{index}."
            weights = {
                key.removeprefix(prefix): shard.get_tensor(key).to(hidden).requires_grad_()
                for key in shard.keys() if key.startswith(prefix)
            }
            for name, tensor in weights.items():
                params[f"layers.{depth}." + name.removeprefix("transformer.")] = tensor

            def normalize(x, name):
                return functional_call(norm, {"weight": weights[name + ".weight"]}, x)

            tokens = ids[:, 1 + depth:1 + depth + positions.size(1)]
            inputs = torch.cat((normalize(F.embedding(tokens, embedding), "enorm"),
                                normalize(hidden, "hnorm")), dim=-1)
            fused = F.linear(inputs, weights["eh_proj.weight"])
            # Build RoPE frequencies on the execution device. CPU and GPU pow
            # can differ by an FP32 rounding step before the first rotation.
            with torch.device(hidden.device):
                decoder = decoder_cls(config, index)
            state = {key: weights[key] for key in decoder.state_dict()}
            hidden = functional_call(decoder, state, (fused,), {"position_ids": positions})
            output = normalize(hidden, "transformer.shared_head.norm")
            logits = F.linear(output, weights["transformer.shared_head.output.weight"])
            results.append((hidden, logits))
    return results, params


def check(path, classes, dtype):
    torch.manual_seed(60)
    model = Step3p7MTP.from_pretrained(path).to(device="cuda", dtype=dtype)
    length = 16
    ids = torch.randint(model.config.vocab_size, (1, length + 4), device="cuda")
    positions = torch.arange(length, device="cuda")[None]
    features = torch.randn(1, length, model.config.hidden_size, device="cuda", dtype=dtype)
    expected, reference_params = reference(path, classes, ids, features, positions)
    states = model(ids[:, :-1], features, positions)
    losses, reference_losses = [], []
    for depth, (state, (target_state, target_logits)) in enumerate(zip(states, expected, strict=True)):
        logits = model.compute_logits(state, depth=depth)
        torch.testing.assert_close(state, target_state)
        torch.testing.assert_close(logits, target_logits)
        labels = ids[0, depth + 2:depth + 2 + length]
        losses.append(F.cross_entropy(logits[0].float(), labels))
        reference_losses.append(F.cross_entropy(target_logits[0].float(), labels))
        print(dtype, depth, "max absolute state/logit error",
              (state - target_state).abs().max().item(), (logits - target_logits).abs().max().item())

    sum(losses).backward()
    sum(reference_losses).backward()
    actual = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert actual.keys() == reference_params.keys()
    assert model.embed_tokens.weight.grad is None
    errors = []
    for name, param in actual.items():
        expected_grad = reference_params[name].grad
        if param.grad is None or expected_grad is None:
            raise AssertionError(f"Missing gradient for {name}")
        torch.testing.assert_close(param.grad, expected_grad, msg=lambda m: f"{name}: {m}")
        errors.append((param.grad - expected_grad).abs().max())
    print(dtype, "matched gradients", len(actual), "max absolute error", torch.stack(errors).max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    args = parser.parse_args()
    classes = reference_classes(args.reference_dir.resolve())
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in (torch.float32, torch.bfloat16):
        check(args.checkpoint, classes, dtype)


if __name__ == "__main__":
    main()
