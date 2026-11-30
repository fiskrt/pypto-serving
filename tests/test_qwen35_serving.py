# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-device acceptance for concurrent Qwen3.5-0.8B."""
import asyncio
import os

import pytest

from pypto_serving.cli.main import build_parser, build_serving_engine_config
from pypto_serving.config.types import GenerateConfig
from pypto_serving.model.tokenizer import load_tokenizer
from pypto_serving.serving.engine.async_engine import AsyncLLMEngine


def configuration(path, prefix):
    args = ["--model", path, "--device", os.getenv("DEVICE_ID", "0"), "--max-num-seqs", "3",
            "--max-model-len", "256", "--block-size", "16", "--max-num-batched-tokens", "64"]
    if not prefix:
        args.append("--no-enable-prefix-caching")
    return build_serving_engine_config(build_parser().parse_args(args))


@pytest.fixture(scope="module")
def checkpoint():
    path = os.getenv("QWEN35_MODEL_DIR")
    if not path:
        pytest.skip("set QWEN35_MODEL_DIR to run the single-device serving checks")
    return path


def test_concurrent_sessions(checkpoint):
    asyncio.run(check_sessions(checkpoint))


async def check_sessions(checkpoint):
    tokenizer = load_tokenizer(checkpoint)
    prefix = "The observatory records temperature, rainfall and wind speed every morning. " * 8
    prompts = [prefix + "What is measured?", prefix + "When is rainfall measured?", "Name three birds."]
    budgets = [64, 12, 7]

    async def generate(engine, index):
        options = GenerateConfig(max_new_tokens=budgets[index], temperature=0, stream=False, ignore_eos=True)
        return (await engine.generate_result(prompts[index], options)).token_ids

    cold = AsyncLLMEngine(config=configuration(checkpoint, False), tokenizer=tokenizer)
    await cold.start()
    try:
        controls = [await generate(cold, index) for index in range(3)]
        concurrent = await asyncio.gather(*(generate(cold, i) for i in range(3)))
        assert concurrent == controls
    finally:
        assert await cold.stop()
