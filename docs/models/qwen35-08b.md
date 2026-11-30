# Qwen3.5-0.8B

Serve the text decoder from the original BF16 checkpoint on one A2/A3 device per worker. Set `PYPTO_LIB_ROOT` to a PyPTO-Lib checkout at `51444f2777de74d403ee577de588248b32a0e6cc` or a compatible revision containing `models/qwen3_5_0_8b` with the packed prefill and recurrent-state fork interfaces. Use a PyPTO installation with the matching Simpler runtime, PTOAS and the A2/A3 host-build-graph backend.

```bash
pypto-serving --model /path/to/Qwen3.5-0.8B --served-model-name qwen3.5-0.8b \
  --platform a2a3 --device 0 --tp 1 --max-num-seqs 3 \
  --max-model-len 1024 --block-size 32 --host 127.0.0.1 --port 8899
```

The completions and text chat endpoints support concurrent, variable-length requests and streaming. Greedy decoding returns token IDs from the device. Requests requiring host sampling receive full logits. The configuration uses one pipeline stage and ordinary autoregressive decoding.

## Cache and capacity

The scheduler assigns physical pages for six attention layers and separate recurrent-state blocks for eighteen Gated DeltaNet layers. Both prefill and decode address these pools using the scheduler's tables. Packed prefill and decode process groups of up to 16 output rows per vocabulary projection. The configured request limit can span multiple groups.

Prefix sharing is enabled by default. A hit requires the attention pages and the recurrent checkpoint at the same complete block boundary, with at least one prompt token left to execute. At each new block the device copies the previous convolution history and FP32 recurrent matrices to the writable destination. Requests can then take different continuations from the same immutable prefix. Finished and cancelled requests release their pages through the ordinary serving lifecycle. Recycled first blocks are cleared before use.

Use `--max-num-seqs`, `--max-model-len`, and `--block-size` to size the pools. The block size must be a positive multiple of 16. Each attention token needs 12 KiB across all six layers. Each recurrent block needs 18.84 MiB. A bounded ring holds recent checkpoints per active request, with extra physical blocks for retained prefixes and steps in flight. Increasing block size reduces checkpoint frequency and makes the prefix-hit granularity coarser. On startup the worker checks the requested pool bytes against the available HBM and the configured memory utilization. With `--no-enable-prefix-caching`, each request uses a single recurrent block for its lifetime.

`/metrics/json` exposes processed prefill tokens, prefix-hit tokens, active requests and request errors. Run the device acceptance tests with `QWEN35_MODEL_DIR=/path/to/Qwen3.5-0.8B python -m pytest -qs tests/test_qwen35_serving.py` from this checkout.
