# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Routing and cache layout checks without device initialization."""
import json

import pytest

from pypto_serving.cli.main import build_parser, build_serving_engine_config
from pypto_serving.model.model_family import detect_model_family


@pytest.mark.parametrize(("model_type", "architecture", "family"), [
    ("qwen3", "Qwen3ForCausalLM", "qwen"),
    ("deepseek_v4", "DeepseekV4ForCausalLM", "deepseek_v4"),
    ("deepseek_v41", "DeepseekV41ForCausalLM", "deepseek_v41"),
    ("glm5_next", "Glm5NextForConditionalGeneration", "glm53"),
    ("qwen3_5", "Qwen3_5ForConditionalGeneration", "qwen35_08b"),
])
def test_checkpoint_routing(model_type, architecture, family):
    config = {"model_type": model_type, "architectures": [architecture],
              "text_config": {"hidden_size": 1024, "num_hidden_layers": 24}}
    assert detect_model_family(config) == family


def test_cli_selects_hybrid_layout_and_rejects_unsupported_modes(tmp_path):
    text = {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 24,
            "max_position_embeddings": 262144}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": text}))
    args = ["--model", str(tmp_path), "--block-size", "16", "--max-num-seqs", "3"]
    enabled = build_serving_engine_config(build_parser().parse_args(args))
    assert enabled.executor_cls == "PyptoQwen35SmallExecutor"
    assert enabled.runtime_config.chip_runtime == "host_build_graph"
    kv, recurrent = enabled.runtime_config.kv_cache_groups
    assert (len(kv.layer_indices), len(recurrent.layer_indices)) == (6, 18)
    assert not enabled.enable_prefix_cache
    assert recurrent.num_blocks == 3
    disabled = build_serving_engine_config(build_parser().parse_args([*args, "--no-enable-prefix-caching"]))
    assert disabled.runtime_config.kv_cache_groups[1].num_blocks == 3
    for flags in (["--tp", "2", "--devices", "0,1"], ["--kv-cache-dtype", "float16"],
                  ["--block-size", "17"], ["--num-speculative-tokens", "1"]):
        args = build_parser().parse_args(["--model", str(tmp_path), *flags])
        with pytest.raises(ValueError):
            build_serving_engine_config(args)
