# Qwen3.5-0.8B

Serve the text decoder from the original BF16 checkpoint on one A2/A3 device per worker. Set `PYPTO_LIB_ROOT` to a PyPTO-Lib checkout at `51444f2777de74d403ee577de588248b32a0e6cc` or a compatible revision containing `models/qwen3_5_0_8b` with the packed prefill interface. Use a PyPTO installation with the matching Simpler runtime, PTOAS and the A2/A3 host-build-graph backend.

```bash
pypto-serving --model /path/to/Qwen3.5-0.8B --served-model-name qwen3.5-0.8b \
  --platform a2a3 --device 0 --tp 1 --max-num-seqs 3 \
  --max-model-len 1024 --block-size 32 --host 127.0.0.1 --port 8899
```

The completions and text chat endpoints support concurrent, variable-length requests and streaming. Greedy decoding returns token IDs from the device. Requests requiring host sampling receive full logits. The configuration uses one pipeline stage and ordinary autoregressive decoding.

## Cache and capacity

The scheduler assigns physical pages for six attention layers and separate recurrent-state blocks for eighteen Gated DeltaNet layers. Both prefill and decode address these pools using the scheduler's tables. Packed prefill and decode process groups of up to 16 output rows per vocabulary projection. The configured request limit can span multiple groups.

Each active request owns a recurrent block for its lifetime. Prefix caching is disabled for this model. Set `--max-num-seqs` and `--max-model-len` to size the pools. The block size must be a positive multiple of 16.

Run the device acceptance test with `QWEN35_MODEL_DIR=/path/to/Qwen3.5-0.8B python -m pytest -qs tests/test_qwen35_serving.py` from this checkout.
