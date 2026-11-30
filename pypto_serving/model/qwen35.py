# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-chip Qwen3.5-0.8B serving with paged hybrid attention state."""

from dataclasses import replace
import os
from pathlib import Path
import sys

import torch

from pypto_serving.config.types import DecodeResult, KVCacheGroupSpec, KVCacheSpec, PrefillResult
from pypto_serving.model.common.executor.executor import ModelExecutor


def configure_runtime(runtime):
    page = runtime.page_size
    batch = runtime.max_batch_size
    context = runtime.max_seq_len
    if page < 16 or page % 16 or min(batch, context, runtime.max_num_batched_tokens) < 1:
        raise ValueError("Expected positive Qwen3.5 capacity and block size divisible by 16")
    if (runtime.weight_dtype != "bfloat16" or runtime.kv_dtype != "bfloat16"
            or runtime.num_speculative_tokens or runtime.kv_offload_bytes):
        raise ValueError("Qwen3.5-0.8B requires BF16 on-device caches and ordinary decoding")
    if not 0 < runtime.npu_memory_utilization <= 1:
        raise ValueError("Expected NPU memory utilization in (0, 1]")
    blocks = (context + page - 1) // page
    attention = tuple(range(3, 24, 4))
    recurrent = tuple(i for i in range(24) if i not in attention)
    groups = (
        KVCacheGroupSpec("attention", attention, KVCacheSpec(page, page * 12288),
                         blocks, num_blocks=batch * blocks, max_requests_per_partition=batch),
        KVCacheGroupSpec("recurrent", recurrent, KVCacheSpec(context, 18 * (4 * 6144 * 2 + 2048 * 128 * 4), context),
                         1, num_blocks=batch, sliding_window=context,
                         max_requests_per_partition=batch),
    )
    return replace(runtime, chip_runtime="host_build_graph", kv_cache_groups=groups,
                   max_prefill_tokens_per_request=min(context, runtime.max_num_batched_tokens))


def _model_class():
    override = os.environ.get("PYPTO_LIB_ROOT")
    roots = [Path(override)] if override else [p / "pypto-lib" for p in Path(__file__).resolve().parents]
    for root in roots:
        source = root.resolve() / "models/qwen3_5_0_8b/model.py"
        if source.is_file():
            if str(root.resolve()) not in sys.path:
                sys.path.insert(0, str(root.resolve()))
            from models.qwen3_5_0_8b import model
            if Path(model.__file__).resolve() != source:
                raise RuntimeError(f"Loaded Qwen3.5 kernels differ from the selected checkout {source}")
            return model.Model
    raise FileNotFoundError("Set PYPTO_LIB_ROOT to the checkout containing models/qwen3_5_0_8b")


class Qwen35Executor(ModelExecutor):
    supports_device_embedding = True
    supports_device_sampling = True

    def __init__(self, *, platform, device_ids, pypto_build_dir=None):
        super().__init__()
        if platform != "a2a3" or len(device_ids) != 1:
            raise ValueError("Qwen3.5-0.8B requires one A2/A3 device per replica")
        self.device = device_ids[0]
        self.model = None

    def register_model(self, model_id, record):
        runtime = record.runtime
        self.sizes = {g.name: g.num_blocks for g in runtime.kv_cache_groups}
        self.bound_pages = {}
        self.model = _model_class()(
            record.runtime_model.extra["model_dir"], runtime.max_seq_len, self.device,
            slots=self.sizes["recurrent"], num_pages=self.sizes["attention"],
            page_size=runtime.page_size,
            memory_utilization=runtime.npu_memory_utilization,
        )
        self.model.table.zero_()
        # Prove the compiled program can dispatch before publishing worker readiness.
        token = self.model.extend_slot([0], 0, 0, greedy=True)
        if not 0 <= token.item() < record.config.vocab_size:
            raise RuntimeError("Qwen3.5 device warmup returned an invalid token")
        self.model.reset()
        return self.sizes["attention"]

    def cache_group_sizes(self, model_id):
        return self.sizes.copy()

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def _bind(self, groups, position):
        model = self.model
        owner = groups["recurrent"][0]
        if position == 0:
            model.clear(*model.caches[:2], owner)
        pages = groups["attention"]
        if self.bound_pages.get(owner) != pages:
            model.table[owner, :len(pages)] = torch.as_tensor(pages, dtype=torch.int32)
            self.bound_pages[owner] = list(pages)
        return owner

    def run_prefill(self, model, batch):
        greedy = batch.allow_device_greedy_sampling
        count = len(batch.request_ids)
        width = model.config.vocab_size if batch.has_terminal_chunk and not greedy else 0
        logits = torch.empty((count, width))
        ids = torch.empty(count, dtype=torch.long) if greedy else None
        for base in range(0, count, 16):
            chunks = []
            selected = []
            for i in range(base, min(base + 16, count)):
                groups = batch.block_ids_by_group[i]
                offset = batch.chunk_offsets[i]
                pos = batch.chunk_starts[i]
                end = batch.seq_lens[i]
                owner = self._bind(groups, pos)
                terminal = end == batch.prompt_lens[i]
                tokens = batch.token_ids[offset:offset + end - pos].tolist()
                chunks.append((tokens, pos, owner, terminal))
                if terminal:
                    selected.append(i)
            result = self.model.prefill_packed(chunks, greedy=greedy)
            if selected:
                if greedy:
                    ids[selected] = result.long()
                else:
                    logits[selected] = result
        return PrefillResult(None, logits, sampled_token_ids=ids)

    def run_decode(self, model, batch):
        positions = batch.seq_lens.reshape(-1).int() - 1
        owners = [self._bind(groups, pos) for groups, pos in
                  zip(batch.block_ids_by_group, positions.tolist(), strict=True)]
        tokens = batch.token_ids.reshape(-1).int()
        greedy = batch.allow_device_greedy_sampling
        values = []
        for start in range(0, len(owners), 16):
            rows = slice(start, start + 16)
            values.append(self.model.run_rows(tokens[rows], positions[rows],
                                              torch.tensor(owners[rows], dtype=torch.int32),
                                              range(len(owners[rows])), greedy=greedy))
        value = torch.cat(values)
        return DecodeResult(None, None if greedy else value, sampled_token_ids=value if greedy else None)
