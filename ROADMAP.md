# Bridge Agent — Project Roadmap

**Target:** A fully offline Bridge agent (laptop + quantized phone) that learns
bidding conventions and card-play technique from 3 books and improves via
self-play simulation, trained on Google Colab.

**Estimated effort:** ~24 weeks part-time (~5–10 hrs/week). Adjust phases to
your pace; phases are sequential but you can overlap reading/writing with setup.

**Prerequisites:** Basic Python, a Google account for Colab, GitHub account
(already configured: `notomodo`), your 3 Bridge books (physical or PDF).

---

## How to read this roadmap

Each phase has: **Goal**, **Deliverables**, **Learn this** (skills you pick up),
**Definition of done**, and **Next phase input**. Commit after each phase and
open a GitHub release at major milestones.

---

## Phase 0 — Foundations & Repo Setup (Weeks 1–2)

**Goal:** Create the GitHub project repo, laptop dev environment, and Colab
access. Survey the existing Bridge tooling landscape.

### Deliverables
- [ ] GitHub repo `bridge-agent` created and pushed (this repo)
- [ ] `README.md`, `LICENSE`, `.gitignore`, `pyproject.toml`
- [ ] Python venv/conda environment on laptop with `pytest`, `ruff`, `black`
- [ ] Google Colab account verified; can connect a T4 GPU runtime and mount
  Google Drive
- [ ] Inventory of existing open tools: PBN parsers, double-dummy solvers
  (e.g., `dds` library), Bridge libraries (e.g., `pybridge`, `bridgebase`)
- [ ] List the 3 books + which bidding system each teaches (Standard American,
  2/1 GF, Precision, Acol, etc.) and card-play topics covered

### Learn this
- Git/GitHub workflow (branches, issues, projects, releases)
- Python packaging and virtual environments
- Google Colab free-tier limits (T4, ~12–16 GB VRAM, disconnect timeouts)
- PBN (Portable Bridge Notation) — the standard format for Bridge deals

### Definition of done
`python -m pytest tests/` passes on laptop; a Colab notebook cell `!nvidia-smi`
shows a GPU.

### Input to Phase 1
Known scope of conventions and card-play techniques to encode.

---

## Phase 1 — Bridge Rules Engine & Simulator (Weeks 3–5)

**Goal:** A correct, offline Python engine that can generate deals, run auctions,
play out tricks, and score boards — the "world" the agent learns in.

### Deliverables
- [ ] `src/bridge_engine/`: deck, deal, hand, contract, vulnerability, dealer
- [ ] Auction engine: bids, Pass, Double, Redouble, auction termination rules
- [ ] Play engine: follow-suit, trick winner, declarer/dummy, trick collection
- [ ] Scoring: rubber bridge, duplicate, IMPs, matchpoints
- [ ] PBN import/export (read/write `.pbn` files)
- [ ] Seeded random deal generator + fixed deal library (for reproducible tests)
- [ ] CLI: `python -m src.cli.play --deals N` plays N deals between simple agents
- [ ] `tests/test_bridge_engine.py`: unit tests for scoring, trick play, auction legality

### Learn this
- Imperfect-information game engine design
- Auction state machines and legality rules
- Trick-taking mechanics (following suit, trump, ruffing)
- Bridge scoring mathematics (IMP conversion, matchpointing)

### Definition of done
Engine can play 1,000 random deals end-to-end without crashing; scoring matches
a reference implementation; PBN round-trip works.

### Input to Phase 2
A simulator that can produce (state, action, outcome) tuples.

---

## Phase 2 — Knowledge Base from Your 3 Books (Weeks 6–8)

**Goal:** Turn book content into machine-readable bidding conventions and
card-play techniques — the agent's "curriculum."

### Deliverables
- [ ] Digitize books: if physical, scan/OCR; if PDF, extract text (keep private,
  do not commit to repo)
- [ ] `src/knowledge_base/`: YAML/JSON files per convention:
    - name, source book + page, bidding system, applicability conditions,
      sequence of calls, example auction, expected contract
- [ ] Card-play techniques: finesse, hold-up, duck, finesse vs. drop, squeeze,
  endplay, counting, attitude/count signals — each with conditions + actions
- [ ] LLM-assisted extraction helper (`scripts/extract_conventions.py`) using a
  small local model or templates — run fully offline on your laptop
- [ ] Rule-based agent (`src/agents/rule_based.py`) that bids/plays according to
  the knowledge base

### Learn this
- Information extraction from unstructured text
- Structured knowledge representation (YAML/JSON schemas)
- Bidding systems: opening bids, responses, overcalls, competitive bids,
  slam invitations, conventions (Stayman, Blackwood, transfers, etc.)
- Card-play technique taxonomy

### Definition of done
Rule-based agent can complete a full auction + play using only conventions from
the KB; every convention has source book/page cited.

### Input to Phase 3
A curriculum of conventions and a rule-based baseline agent.

---

## Phase 3 — Agent Architecture & Baselines (Weeks 9–10)

**Goal:** Choose the agent architecture and establish performance baselines.

### Deliverables
- [ ] `docs/architecture.md`: decided architecture (recommended: **hybrid** —
  neural policy/value head + search + double-dummy solver for play)
- [ ] Observation encoding: hand, bidding history, trick history, vulnerability,
  dealer, score → tensor/text representation
- [ ] Action spaces: bidding (35 level-strain bids + Pass/Dbl/Rdbl), card play
  (1–13 legal cards)
- [ ] Reward design: IMPs scored per board, contract made/missed, overtricks,
  undertricks, matchpoint conversion
- [ ] Baselines:
    - Random agent
    - Rule-based agent (from Phase 2 KB)
    - Double-dummy solver upper bound for card play (via `dds` or similar)
- [ ] `docs/architecture.md` documents model size target (1–3B params) for
  laptop + phone feasibility

### Learn this
- MDP formulation for Bridge (states, actions, rewards, partial observability)
- Partnership bidding as a cooperative communication problem
- Double-dummy solving (exact play with perfect information — an upper bound,
  not something the agent has at the table)
- Reward shaping and credit assignment in partnership games

### Definition of done
Baseline agents run in the simulator; you have a number (e.g., "rule-based agent
averages +X IMPs/board vs random") to beat.

### Input to Phase 4
Fixed architecture, observation/action encoding, reward function, baselines.

---

## Phase 4 — Data Generation via Simulation (Weeks 11–14)

**Goal:** Generate the training dataset offline on your laptop by simulating
thousands of boards.

### Deliverables
- [ ] `src/training/data_gen.py`: self-play loop — agents bid and play deals,
  record (state, action, outcome) tuples
- [ ] Curriculum: start with simple natural bidding; add conventions from the KB
  progressively as the agent improves
- [ ] Deal generation: random deals + targeted deals (specific distributions to
  practice squeezes, finesses, slam auctions)
- [ ] Dataset format: JSONL/Parquet, one record per decision with context and
  outcome (IMPs, contract, tricks)
- [ ] Store locally under `simulations/`; sync to Google Drive/Git LFS for Colab
- [ ] Target scale: 50k–200k boards for SFT, more for RL

### Learn this
- Self-play and data generation pipelines
- Curriculum learning (easy → hard conventions)
- Dataset versioning and storage (Git LFS vs Drive vs local)

### Definition of done
At least 50k board-decisions saved; dataset has a train/validation split;
loading it in Python takes < 60 seconds.

### Input to Phase 5
Training dataset ready to upload to Colab.

---

## Phase 5 — Training on Google Colab (Weeks 15–18)

**Goal:** Fine-tune a small model and polish it with reinforcement learning,
entirely on Colab free tier.

### Deliverables
- [ ] `notebooks/01_sft_training.ipynb`: Supervised fine-tuning
- [ ] `notebooks/02_rl_training.ipynb`: RL fine-tuning (PPO / GRPO / DPO)
- [ ] Model choice: small instruct model (Llama-3.2-1B/3B, Phi-3-mini,
  Qwen2.5-1.5B/3B) — small enough to quantize for phone
- [ ] Fine-tuning method: QLoRA (4-bit) + PEFT/LoRA to fit T4 VRAM
- [ ] Training data: bidding sequences + card-play decisions from Phase 4
- [ ] RL stage: play against rule-based baselines and self-play versions;
  reward = IMPs/board
- [ ] Checkpointing to Google Drive + export to `models/` for Git LFS
- [ ] All training scripts work offline after the first Colab run (pip install
  once, then runtime reuse)

### Learn this
- Supervised fine-tuning (SFT) on sequences of decisions
- Parameter-efficient fine-tuning: LoRA, QLoRA (4-bit quantization during
  training)
- RLHF-style methods: PPO, GRPO, DPO — when to use each
- Checkpointing, early stopping, overfitting detection
- Colab workflow: mounting Drive, saving checkpoints, reconnecting after timeouts

### Definition of done
A Colab-trained checkpoint that beats the Phase 3 rule-based baseline on a held-out
set of boards (measured in IMPs/board).

### Input to Phase 6
Trained checkpoint(s) for evaluation.

---

## Phase 6 — Evaluation & Iteration (Weeks 19–20)

**Goal:** Rigorously measure how well the agent plays and where it fails.

### Deliverables
- [ ] Evaluation harness: agent vs random, vs rule-based, vs itself
- [ ] Metrics: average IMPs/board, contract accuracy, play accuracy vs
  double-dummy solver, bidding-box agreement with conventions from books
- [ ] Tournaments: round-robin across agent checkpoints and baselines
- [ ] Human-in-the-loop: play a few boards against the agent locally (CLI or
  simple web UI) to spot obvious flaws
- [ ] Ablation study: with/without conventions, with/without search, with/without
  double-dummy hints
- [ ] Failure log: bids/plays the agent gets wrong, mapped back to KB gaps

### Learn this
- Off-policy evaluation and tournament design
- Double-dummy solving as a play-quality oracle
- Matchpoint vs IMP optimization (different objectives!)
- Error analysis and ablation methodology

### Definition of done
A written evaluation report (`docs/evaluation.md`) with numbers and a prioritized
list of improvements.

### Input to Phase 7
Final model checkpoint and known weaknesses.

---

## Phase 7 — Offline Laptop + Quantized Phone Deployment (Weeks 21–22)

**Goal:** Run inference fully offline on your laptop, and ship a quantized
version to your phone.

### Deliverables
- [ ] Laptop inference: `src/inference/` wrappers — run model on CPU without
  network (llama.cpp server, ONNX Runtime, or MLX on Mac)
- [ ] Quantization: export to GGUF (llama.cpp), ONNX INT8/INT4, and/or
  CoreML (iOS) / TFLite (Android)
- [ ] `scripts/export_gguf.py`, `scripts/export_onnx.py`
- [ ] Phone integration: on-device inference via ONNX Runtime Mobile / CoreML /
  TFLite; bridge engine ported or called via local bridge; simplest first step:
  PWA/WebLLM in a mobile browser (offline-capable)
- [ ] Benchmarks: latency per decision, memory footprint, battery impact,
  model size before/after quantization
- [ ] `docs/deployment.md`: step-by-step laptop + phone setup

### Learn this
- Model quantization (INT8, INT4, Q4_K, Q8_K) and quality trade-offs
- GGUF / llama.cpp, ONNX Runtime, CoreML, TFLite conversion pipelines
- Mobile inference constraints (memory, thermal, CPU)
- Offline-first application architecture

### Definition of done
Agent makes a bidding or play decision in < 2 seconds on laptop CPU and < 5
seconds on phone (quantized), fully offline.

### Input to Phase 8
Quantized model artifacts and deployment docs.

---

## Phase 8 — Polish, Documentation, Release (Weeks 23–24)

**Goal:** Make the project reproducible, open-source, and maintainable.

### Deliverables
- [ ] `docs/training.md`: how to reproduce Colab training from scratch
- [ ] `docs/conventions.md`: full list of conventions extracted from the 3 books
- [ ] `docs/architecture.md`: final design decisions and why
- [ ] `CONTRIBUTING.md` and issue templates
- [ ] GitHub release `v0.1.0` with quantized model artifact (Git LFS)
- [ ] Demo: short video or notebook showing a full deal played by the agent
- [ ] Post-project backlog: BBO/GIB comparison, more conventions, online
  tournament play, GUI, reinforcement from human feedback

### Learn this
- Technical writing and documentation for open-source projects
- Release management and semantic versioning
- Maintaining an ML project (data, model, code versioning)

### Definition of done
Public GitHub repo with releases, docs, and a quantized model anyone can download
and run offline.

---

## Timeline summary

| Weeks | Phase | Key outcome |
|-------|-------|-------------|
| 1–2 | Phase 0 | Repo + laptop env + Colab access |
| 3–5 | Phase 1 | Bridge rules engine & simulator |
| 6–8 | Phase 2 | Convention KB from books + rule-based agent |
| 9–10 | Phase 3 | Architecture + baselines |
| 11–14 | Phase 4 | Self-play dataset (50k+ boards) |
| 15–18 | Phase 5 | Colab-trained model (SFT + RL) |
| 19–20 | Phase 6 | Evaluation report vs baselines |
| 21–22 | Phase 7 | Offline laptop + quantized phone build |
| 23–24 | Phase 8 | Docs + public release |

---

## Risks & mitigations

| Risk | Mitigation |
|------|------------|
| Colab free tier disconnects mid-training | Checkpoint every epoch to Google Drive; design scripts to resume |
| Pure LLM can't count cards exactly | Hybrid design: neural agent for bidding, double-dummy solver hints for play |
| Bridge scoring complexity | Start with IMP scoring; add matchpoints later |
| Book content not machine-readable | OCR + templates + manual review; keep extracted text private |
| Phone model too slow | Aggressive quantization (INT4); smallest viable model (1–1.5B) |
| Partnership bid ambiguity | Encode system strictly from KB early; let RL refine only later |

---

## Suggested first actions (do now)

1. Create the GitHub repo (see commands below) and push this scaffold.
2. List your 3 books: title, author, bidding system, card-play chapters. Add
   them to `docs/conventions.md` as a "source list."
3. Run `pip install -r requirements.txt` and `python -m pytest tests/` on your
   laptop.
4. Open `notebooks/01_sft_training.ipynb` in Colab and verify `nvidia-smi` works.

## GitHub setup commands

Run these from inside `bridge-agent/`:

```bash
git init
git add .
git commit -m "chore: initial scaffold — roadmap, README, package layout"

gh repo create notomodo/bridge-agent --public --source=. --remote origin --push
gh repo sync notomodo/bridge-agent
```

Then create GitHub issues for each phase (Phase 0 … Phase 8) and link them to a
project board. Recommended: enable GitHub Issues + Projects (basic) to track
progress.