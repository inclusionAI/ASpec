# Copyright 2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json

import torch
from safetensors.torch import save_file

from aspec.models.draft.mtp import NativeMTPConfig, NativeMTPDraftModel
from tests.cpu.test_dmtp import native_config


def test_independent_predictors_load_one_native_layer_and_keep_fp32_rope(tmp_path):
    native = native_config()
    source = NativeMTPDraftModel(NativeMTPConfig(native_config=native))
    save_file(source.state_dict_for_serving(), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(native))

    draft = NativeMTPDraftModel(NativeMTPConfig(native_config=native, num_hidden_layers=3))
    draft.initialize_native_weights(str(tmp_path))
    draft.to(torch.bfloat16)

    for block in draft.predictors:
        torch.testing.assert_close(block.fc.weight, source.fc.weight.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(block.rotary_emb.inv_freq, source.rotary_emb.inv_freq, rtol=0, atol=0)
