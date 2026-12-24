# Architecture (draft — updated in Phase 3)

## Recommended hybrid design

Bridge has two very different sub-problems:

1. **Bidding** — a cooperative communication game with a discrete action space
   (38 calls). A small language-model-style policy is a good fit: sequence of
   calls → next call.
2. **Card play** — perfect information within a hand once dummy is down, but
   imperfect information about opponents' hands. A double-dummy solver gives the
   exact best play; a neural policy approximates it under uncertainty.

**Hybrid agent:**
- Neural policy network (1–3B params, QLoRA-tuned) proposes bids and card plays.
- Rule-based layer (knowledge base from books) constrains illegal/odd calls.
- Optional MCTS search at play time using double-dummy scoring as rollout heuristic.

## Model target

| Device | Model | Format | Quantization |
|--------|-------|--------|--------------|
| Laptop | Llama-3.2-1B / Phi-3-mini | GGUF / ONNX | INT8 (CPU) |
| Phone  | Llama-3.2-1B | GGUF Q4_K / ONNX INT4 | INT4 |

## Observation encoding (to be finalized)

```
hand (13 cards) + bidding history + trick history +
vulnerability + dealer + score → token sequence or feature vector
```

## Reward

IMPs scored per board, shaped with contract-made bonus and overtrick/undertrick
penalties. Matchpoint variant for duplicate play.
