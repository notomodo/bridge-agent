# Bridge Agent

A self-learning Bridge playing agent that learns bidding conventions and card-play
technique from books, improves by simulating thousands of boards, and runs fully
offline — on your laptop, and in a quantized form on your phone.

## What this project is

Bridge is a trick-taking card game with **imperfect information**, **partnership
bidding**, and **complex scoring** (IMPs / matchpoints). This project builds an
agent that:

1. **Reads your 3 Bridge books** and extracts bidding conventions (opening bids,
   responses, overcalls, slam invitations) and card-play techniques (finesse,
   hold-up, duck, squeeze, endplay, counting, signals) into a structured
   knowledge base.
2. **Simulates games/boards** offline — bidding + play + scoring — to generate
   experience.
3. **Trains a small neural policy** (1–3B parameter language-model-style agent)
   on Google Colab (free tier) using supervised fine-tuning + reinforcement
   learning (PPO/GRPO/DPO) to maximise points scored and winning chances.
4. **Deploys fully offline**: runs on your laptop (CPU), and as a quantized
   (INT4/INT8) model on your phone (ONNX Runtime / llama.cpp / CoreML / TFLite).

## Why this design

| Goal | Design choice |
|------|---------------|
| Learn from books | Extract conventions into YAML/JSON knowledge base; start with a rule-based agent, then distill into a neural agent |
| Maximise points / win chances | Reward = IMPs scored per board, contract made, overtricks; evaluated against double-dummy solvers |
| Offline laptop | Python bridge engine + small model, no network required |
| Quantized phone | Export to GGUF / ONNX INT4-INT8; inference via llama.cpp / ONNX Runtime Mobile |
| Learn while building | Every phase has a "learn this" section (RL, fine-tuning, quantization, evaluation) |
| No local compute | Training happens on Google Colab free tier (T4 GPU); data generated locally |

## Project status

🚧 **Planning / Phase 0** — repo scaffolding complete. No model trained yet.

## Repository structure

```
bridge-agent/
├── README.md             # this file
├── ROADMAP.md            # detailed phase-by-phase plan
├── LICENSE               # MIT (suggested)
├── .gitignore
├── pyproject.toml        # Python package config
├── requirements.txt      # laptop runtime deps
├── requirements-colab.txt# Colab training deps
├── docs/
│   ├── architecture.md   # agent & engine design
│   ├── conventions.md    # bidding conventions extracted from books
│   ├── training.md       # how to run Colab training
│   └── deployment.md     # laptop + phone deployment
├── src/
│   ├── bridge_engine/    # deal, bidding, play, scoring, PBN import/export
│   ├── knowledge_base/   # parsed conventions from your 3 books (YAML/JSON)
│   ├── agents/           # rule-based agent, neural agent, MCTS search
│   ├── training/         # data generation, SFT, RL scripts
│   ├── inference/        # offline inference (llama.cpp / ONNX wrappers)
│   └── cli/              # command-line interface to play/watch games
├── notebooks/            # Google Colab notebooks (SFT, RL, export)
├── simulations/          # generated deals & self-play output (gitignored)
├── models/               # checkpoints & quantized exports (gitignored, Git LFS)
├── tests/                # pytest suite
└── scripts/              # helper scripts (book OCR, data sync, etc.)
```

## Quick start

### 1. Laptop environment (offline)

```bash
cd bridge-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run a sample deal (rule-based agent)

```bash
python -m src.cli.play --deals 5 --verbose
```

### 3. Train — Google Colab (recommended) or local (tiny demo)

Open `notebooks/01_sft_training.ipynb` in Google Colab, connect a T4 runtime,
and run the cells end-to-end. See `docs/training.md`.

Your laptop has no GPU and limited RAM, so full model training is best done on
Colab. A tiny local training script (`scripts/train_tiny_local.py`) is provided
for learning the pipeline on CPU.

### 4. Quantize for phone

```bash
python scripts/export_gguf.py --model models/checkpoint --out models/bridge-agent.q4_k.gguf
```
See `docs/deployment.md`.

## Learning goals (for you)

By the end of this project you will have hands-on experience with:

- Game-engine design: imperfect-information card games, auctions, scoring
- PBN (Portable Bridge Notation) — the standard deal format
- Knowledge extraction from unstructured text (books → structured rules)
- Self-play simulation and curriculum learning
- Reinforcement learning: PPO / GRPO / DPO, reward shaping, value functions
- LLM fine-tuning: LoRA / QLoRA (4-bit), PEFT, supervised fine-tuning
- Model evaluation: double-dummy solving, IMP/matchpoint scoring, tournaments
- Quantization: GGUF, ONNX INT8/INT4, CoreML, TFLite
- Offline deployment: laptop CPU inference, mobile on-device inference

## Contributing

Issues and pull requests are welcome. See `CONTRIBUTING.md` (to be added).

## License

MIT License. See `LICENSE`.

---

**Note on books:** This project learns *from* your books (conventions and
techniques); it does not redistribute book content. Keep any extracted text
private and do not commit scanned book pages to the repo.