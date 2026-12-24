#!/usr/bin/env python3
"""Export a trained checkpoint to GGUF for llama.cpp (phone/laptop offline inference).

Placeholder — implemented in Phase 7. Requires llama.cpp converted and
gguf-python or the llama.cpp `convert-hf-to-gguf.py` script.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model to GGUF")
    parser.add_argument("--model", required=True, help="Path to trained checkpoint")
    parser.add_argument("--out", required=True, help="Output .gguf path")
    parser.add_argument("--quant", default="q4_k", help="Quantization type")
    args = parser.parse_args()
    print(f"Would export {args.model} -> {args.out} ({args.quant})")
    print("Implement in Phase 7 using llama.cpp conversion tools.")


if __name__ == "__main__":
    main()