# Deployment (placeholder — written in Phase 7)

## Laptop (offline)

```bash
python -m src.cli.play --deals 10
```

Inference via llama.cpp server or ONNX Runtime CPU — no network required.

## Phone (quantized)

1. Quantize checkpoint: `scripts/export_gguf.py --model ... --out bridge-agent.q4_k.gguf`
2. Copy `.gguf` to phone.
3. Run with a llama.cpp mobile frontend, ONNX Runtime Mobile, or WebLLM in an
   offline-capable PWA.

## Benchmarks to record

- Latency per decision (laptop CPU vs phone)
- Model size before/after quantization
- Memory footprint
- Battery impact per 100 deals
