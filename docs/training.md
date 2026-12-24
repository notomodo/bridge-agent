# Training — Colab (recommended) + Local learning path

Your laptop (i5-4300U, 7.7 GB RAM, no GPU) can run the **pipeline** and a **tiny model** for learning, but full training on a 1–3B Bridge model is impractical locally (CPU-only, limited RAM). Use Colab for the real training; use the local path below to learn how everything works.

---

## Option A — Google Colab (recommended for the real model)

Train a 1–3B parameter model (Llama-3.2-1B / Phi-3-mini / Qwen2.5-1.5B) with QLoRA (4-bit) on a free T4 GPU.

### Setup (first cell)

```python
!pip install -q -r requirements-colab.txt
from google.colab import drive
drive.mount("/content/drive")
```

### Notebooks

- `notebooks/01_sft_training.ipynb` — supervised fine-tuning on self-play data
- `notebooks/02_rl_training.ipynb` — RL fine-tuning (PPO / GRPO / DPO)

### Workflow

1. Upload `simulations/train.jsonl` and `simulations/val.jsonl` to Google Drive.
2. Open the notebook in Colab, connect a T4 runtime, run `!nvidia-smi` to confirm GPU.
3. Run all cells; checkpoints save to `/content/drive/MyDrive/bridge-agent/models/`.
4. Download the best checkpoint, quantize (Phase 7), test locally.

### Free-tier tips

- Checkpoint every epoch (Colab can disconnect after ~90 min idle).
- Use QLoRA/4-bit so a 1–3B model fits in ~12–16 GB VRAM.
- Reuse the same runtime to avoid re-installing packages.

---

## Option B — Local (CPU-only, for learning the pipeline)

Good for: understanding data generation, model architecture, training loops, evaluation, and quantization. Not recommended for a strong Bridge player.

### What you can run locally

- A tiny custom transformer / MLP (e.g., 30–60M parameters) on CPU
- The full self-play data-generation pipeline
- Evaluation harness vs. rule-based baseline
- Quantization export scripts (dry-run / structure)

### Local training script

```bash
# Install CPU-only torch (smaller download, no CUDA)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Generate a small self-play dataset
python -m src.training.data_gen --num-deals 500 --out simulations/train.jsonl

# Run a tiny local training demo
python scripts/train_tiny_local.py --data simulations/train.jsonl --epochs 3
```

### Hardware reality check

| Resource | Your laptop | Needed for 1–3B QLoRA | Verdict |
|----------|-------------|-----------------------|---------|
| CPU | i5-4300U, 4 threads | 8+ threads recommended | Slow but works |
| RAM | 7.7 GB (2.8 GB free) | 16 GB+ recommended | Tight; close other apps |
| GPU | Intel HD (no CUDA) | NVIDIA CUDA / Apple Silicon | Not available |
| Disk | 239 GB free | ~50 GB | Plenty |

**Recommendation:** Do Phase 0–4 (engine, KB, data generation) locally. For Phase 5 (training), fix Colab access or use a free GPU notebook service (Kaggle Kernels, Lightning AI, etc.). Come back to local only for tiny demo models.

---

## If you can't connect to Colab

Common fixes:
1. Use a different browser / incognito window.
2. Check `colab.research.google.com` isn't blocked by your network.
3. Try a mobile hotspot (some ISPs block Colab).
4. Use a free alternative GPU notebook: Kaggle (30hrs/week GPU), Lightning AI Studio, or Gradient.

If none work, fall back to Option B with a tiny model and accept that training will take hours per epoch on CPU.