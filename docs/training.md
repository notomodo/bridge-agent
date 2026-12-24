# Training on Google Colab (placeholder — written in Phase 5)

## Setup (first cell)

```python
!pip install -r requirements-colab.txt
from google.colab import drive
drive.mount("/content/drive")
```

## Notebooks

- `notebooks/01_sft_training.ipynb` — supervised fine-tuning on self-play data
- `notebooks/02_rl_training.ipynb` — RL fine-tuning (PPO / GRPO / DPO)

## Workflow

1. Upload `simulations/*.jsonl` to Google Drive.
2. Open notebook in Colab, connect T4 runtime.
3. Run all cells; checkpoints save to `/content/drive/MyDrive/bridge-agent/models/`.
4. Download best checkpoint, quantize (Phase 7), test locally.

## Free-tier tips

- Checkpoint every epoch (Colab can disconnect after ~90 min idle).
- Use QLoRA/4-bit to fit a 1–3B model in ~12–16 GB VRAM.
- Reuse the same runtime to avoid re-installing packages.
