# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-device acceptance for concurrent and prefix-sharing Qwen3.5-0.8B."""
import asyncio
import os
from multiprocessing import get_context
from time import perf_counter

import pytest
import torch

from pypto_serving.cli.main import build_parser, build_serving_engine_config
from pypto_serving.config.types import GenerateConfig, ModelRecord
from pypto_serving.model.model_loader import ModelLoader
from pypto_serving.model.qwen35 import Qwen35Executor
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


def test_prefix_fork_preserves_device_tensors(checkpoint):
    # Simpler's chip context must leave the process before a serving worker takes the same card.
    process = get_context("spawn").Process(target=check_fork, args=(checkpoint,))
    process.start()
    process.join(300)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("Timed out validating the device state fork")
    assert process.exitcode == 0


def check_fork(checkpoint):
    config = configuration(checkpoint, True)
    runtime = config.resolve_runtime_config()
    loaded = ModelLoader().load(config.model_id, checkpoint, runtime)
    executor = Qwen35Executor(platform=config.platform, device_ids=config.worker_device_ids())
    record = ModelRecord(loaded.config, runtime, loaded.tokenizer, loaded.layer_specs, loaded.runtime_model)
    executor.register_model(config.model_id, record)
    try:
        model = executor.model
        tokens = (torch.arange(35) * 31 + 65).tolist()
        page = model.page_size
        # The isolated row consumes the same sequence with a fixed recurrent owner.
        model.table[0, :3] = torch.tensor([0, 3, 6])
        reference = model.extend_slot(tokens, 0, 0)
        tables = {"attention": [1, 4, 7], "recurrent": [1, 2, 3]}
        for pos in range(0, len(tokens), page):
            owner = executor._bind(tables, pos)
            result = model.extend_slot(tokens[pos:pos + page], pos, owner)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        _, (history, state, keys, values) = model.snapshot()
        for tensor in (history, state):
            torch.testing.assert_close(tensor[:, owner], tensor[:, 0], rtol=0, atol=0)
        positions = torch.arange(len(tokens))
        for tensor in (keys, values):
            rows = model.table[[0, owner]][:, positions // page] * page + positions % page
            torch.testing.assert_close(tensor[:, :, rows[0]], tensor[:, :, rows[1]], rtol=0, atol=0)
    finally:
        executor.close()


def test_concurrent_sessions_and_prefix_hits(checkpoint):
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
    finally:
        assert await cold.stop()

    hot = AsyncLLMEngine(config=configuration(checkpoint, True), tokenizer=tokenizer)
    await hot.start()
    try:
        start = perf_counter()
        assert await generate(hot, 0) == controls[0]
        cold_time = perf_counter() - start
        def counters():
            return hot.metrics.snapshot()["replicas"][0]["counters"]

        before = counters()
        start = perf_counter()
        assert await generate(hot, 0) == controls[0]
        warm_time = perf_counter() - start
        after = counters()
        reused = after["prefix_cache_hits"] - before["prefix_cache_hits"]
        assert reused >= 16
        assert after["prefill_tokens"] - before["prefill_tokens"] == len(tokenizer.encode(prompts[0])) - reused

        observed_widths = []
        schedule = hot.scheduler.schedule

        def observe_schedule(*args, **kwargs):
            output = schedule(*args, **kwargs)
            observed_widths.append(sum(not row.is_prefill for row in output.scheduled_requests))
            return output

        hot.scheduler.schedule = observe_schedule
        concurrent = await asyncio.gather(*(generate(hot, i) for i in range(3)))
        assert concurrent == controls
        assert max(observed_widths) == 3
        masked = GenerateConfig(max_new_tokens=3, min_tokens=3, stream=False, temperature=0)
        assert (await hot.generate_result(prompts[2], masked)).token_ids == controls[2][:3]
        running = asyncio.create_task(generate(hot, 0))
        stream = hot.add_request("cancel-me", prompts[1], GenerateConfig(max_new_tokens=64, ignore_eos=True))
        try:
            await anext(stream)
            await hot.abort_request("cancel-me")
        finally:
            await stream.aclose()
        second, third = await asyncio.gather(generate(hot, 1), generate(hot, 2))
        assert [await running, second, third] == controls
        assert max(observed_widths) >= 2
        assert await generate(hot, 2) == controls[2]
        print(f"Qwen3.5 serving: {reused} cached tokens, max decode batch {max(observed_widths)}, "
              f"cold/warm 64-token request {cold_time:.3f}/{warm_time:.3f}s")
    finally:
        assert await hot.stop()
