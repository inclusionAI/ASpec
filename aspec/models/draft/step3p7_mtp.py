# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Step-3.7-Flash's three native Dense MTP predictors on unpadded text prefixes.

Reimplements the chain and weight bindings from SGLang v0.5.21 step3p5_mtp.py
using differentiable PyTorch operations and Transformers Gemma normalization.
The pinned Transformers release lacks the Step decoder, and SGLang's decoder
requires inference-only attention and KV cache state.
"""

import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from aspec.models.checkpoint import list_tensor_keys_from_pretrained, load_tensor_from_pretrained
from aspec.models.draft.dflash import DFlashMLP


@dataclass(frozen=True)
class Step3p7MTPConfig:
    first_layer: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int
    rope_theta: float
    rms_norm_eps: float

    @classmethod
    def from_config(cls, config):
        text = config.get("text_config", {})
        if config.get("model_type") != "step3p7" or text.get("model_type") != "step3p5":
            raise ValueError("Expected a Step-3.7-Flash checkpoint with a Step3p5 text config")
        first = text["num_hidden_layers"]
        if type(first) is not int or first < 1:
            raise ValueError("Step MTP requires a positive integer num_hidden_layers")
        depth = text.get("num_nextn_predict_layers")
        if type(depth) is not int or depth != 3:
            raise ValueError("Step-3.7-Flash requires three native MTP layers")
        moe = {int(i) for i in text["moe_layers_enum"].split(",") if i}
        limits = text["swiglu_limits_shared"][first:]
        if any(i >= first for i in moe) or len(limits) != 3 or any(limits):
            raise ValueError("Step MTP requires Dense layers with unclipped SwiGLU")
        attention = text["attention_other_setting"]
        if (text["layer_types"][first:] != ["sliding_attention"] * 3
                or attention.get("head_dim", text["head_dim"]) != text["head_dim"]
                or text["use_head_wise_attn_gate"] is not True or text.get("sink")
                or text.get("attention_dropout", 0) or text.get("use_mfa")):
            raise ValueError("Step MTP requires head-gated sliding attention without sinks or dropout")
        theta = text["rope_theta"][first:]
        if (len(theta) != 3 or len(set(theta)) != 1
                or text["partial_rotary_factors"][first:] != [1.0] * 3
                or text.get("use_rope_layers")
                or (text.get("rope_scaling") and text.get("yarn_only_types") != ["full_attention"])):
            raise ValueError("Step MTP requires uniform, unscaled full-head RoPE")
        return cls(
            first_layer=first,
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            vocab_size=text["vocab_size"],
            num_heads=attention["num_attention_heads"],
            num_kv_heads=attention["num_attention_groups"],
            head_dim=text["head_dim"],
            sliding_window=text["sliding_window"],
            rope_theta=theta[0],
            rms_norm_eps=text.get("rms_norm_eps", 1e-5),
        )

    def __post_init__(self):
        for name in ("hidden_size", "intermediate_size", "vocab_size",
                     "num_heads", "num_kv_heads", "head_dim", "sliding_window"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Step MTP requires a positive integer {name}")
        if self.num_heads % self.num_kv_heads or self.head_dim % 2:
            raise ValueError("Invalid Step MTP GQA or rotary dimensions")
        if not all(math.isfinite(v) and v > 0 for v in (self.rope_theta, self.rms_norm_eps)):
            raise ValueError("Step MTP requires positive finite rope_theta and rms_norm_eps")


def _sliding_attention(q, k, v, window):
    """Bound the SDPA mask to one query block and its visible keys."""
    if q.size(2) <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    # After the first block each query sees the preceding window-1 keys
    # and itself. The same band applies to every block, including a short tail.
    row = torch.arange(window, device=q.device)[:, None]
    col = torch.arange(2 * window - 1, device=q.device)[None, :]
    band = (row <= col) & (col < row + window)
    blocks = []
    for start in range(0, q.size(2), window):
        end = min(start + window, q.size(2))
        left = max(0, start - window + 1)
        mask = None if start == 0 else band[:end - start, :end - left]
        blocks.append(F.scaled_dot_product_attention(
            q[:, :, start:end], k[:, :, left:end], v[:, :, left:end],
            attn_mask=mask, is_causal=mask is None, enable_gqa=True,
        ))
    return torch.cat(blocks, dim=2)


class _StepAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.window = config.sliding_window
        width = config.hidden_size
        q_size = config.num_heads * self.head_dim
        kv_size = config.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(width, q_size, bias=False)
        self.k_proj = nn.Linear(width, kv_size, bias=False)
        self.v_proj = nn.Linear(width, kv_size, bias=False)
        self.g_proj = nn.Linear(width, config.num_heads, bias=False)
        self.o_proj = nn.Linear(q_size, width, bias=False)
        self.q_norm = GemmaRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x, rotary):
        shape = (*x.shape[:2], -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rotary)
        attention = _sliding_attention(q, k, v, self.window)
        gated = attention.transpose(1, 2) * self.g_proj(x).sigmoid().unsqueeze(-1)
        return self.o_proj(gated.flatten(2))


class _StepPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.enorm = GemmaRMSNorm(width, config.rms_norm_eps)
        self.hnorm = GemmaRMSNorm(width, config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * width, width, bias=False)
        self.input_layernorm = GemmaRMSNorm(width, config.rms_norm_eps)
        self.self_attn = _StepAttention(config)
        self.post_attention_layernorm = GemmaRMSNorm(width, config.rms_norm_eps)
        self.mlp = DFlashMLP(config)
        # Each depth has its own checkpoint head, distinct from the Target's.
        self.shared_head = nn.Sequential(OrderedDict(
            norm=GemmaRMSNorm(width, config.rms_norm_eps),
            output=nn.Linear(width, config.vocab_size, bias=False),
        ))

    def forward(self, hidden, embedding, rotary):
        fused = self.eh_proj(torch.cat((self.enorm(embedding), self.hnorm(hidden)), dim=-1))
        state = fused + self.self_attn(self.input_layernorm(fused), rotary)
        return state + self.mlp(self.post_attention_layernorm(state))


class Step3p7MTP(nn.Module):
    """Teacher-forced Step MTP chain. Project only the states needed for scoring."""

    def __init__(self, config: Step3p7MTPConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_tokens.requires_grad_(False)
        self.layers = nn.ModuleList(_StepPredictor(config) for _ in range(3))

    @classmethod
    def from_pretrained(cls, path: str | Path):
        """Read the embedding and appended predictors from a local Step checkpoint."""
        path = Path(path)
        config = Step3p7MTPConfig.from_config(json.loads((path / "config.json").read_text()))
        with torch.device("meta"):
            model = cls(config)
        keys = {"embed_tokens.weight": "model.embed_tokens.weight"}
        for depth, layer in enumerate(model.layers):
            prefix = f"model.layers.{config.first_layer + depth}."
            for name in layer.state_dict():
                native = name.replace("shared_head.", "transformer.shared_head.")
                keys[f"layers.{depth}.{name}"] = prefix + native
        available = list_tensor_keys_from_pretrained(str(path))
        predictors = {
            key for key in available if key.startswith("model.layers.")
            and int(key.split(".")[2]) >= config.first_layer
        }
        missing = set(keys.values()) - available
        unexpected = predictors - set(keys.values())
        if missing or unexpected:
            raise ValueError(f"Invalid Step MTP weights: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        state = {name: load_tensor_from_pretrained(str(path), key) for name, key in keys.items()}
        model.load_state_dict(state, strict=True, assign=True)
        return model

    def forward(self, input_ids, hidden_states, position_ids):
        """Return the three pre-head states for a common prefix of length T.

        Supply [batch, T, hidden] Target states, [batch, T] positions and
        [batch, T + 3] tokens starting at the same position as the Target states.
        At position t, depth d consumes token t+d+1 to predict token t+d+2.
        """
        batch, length, width = hidden_states.shape
        if (not length or width != self.config.hidden_size or position_ids.shape != (batch, length)
                or input_ids.shape != (batch, length + len(self.layers))):
            raise ValueError("Step MTP expects aligned Target states, positions and three future tokens")

        # Compute the phase once in FP32 even after a BF16 model cast.
        dim = self.config.head_dim
        frequency = torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float32)
        inv_freq = 1.0 / (self.config.rope_theta ** (frequency / dim))
        phase = (position_ids.float().unsqueeze(-1) * inv_freq).repeat(1, 1, 2)
        rotary = (phase.cos().to(hidden_states.dtype), phase.sin().to(hidden_states.dtype))

        state = hidden_states.detach()
        outputs = []
        for offset, layer in enumerate(self.layers, start=1):
            embedding = self.embed_tokens(input_ids[:, offset:offset + length])
            state = layer(state, embedding, rotary)
            outputs.append(state)
        return tuple(outputs)

    def compute_logits(self, hidden_states, *, depth: int):
        """Apply the selected depth's final norm and output projection."""
        if type(depth) is not int or not 0 <= depth < len(self.layers):
            raise ValueError("Step MTP depth must be 0, 1 or 2")
        return self.layers[depth].shared_head(hidden_states)
