"""Tiny local training demo — CPU-only, no Colab required.

Trains a small MLP on the 72-dim card-tracking feature vector from
`src/features.py`. Each training pair is (feature_vector, actual_IMPs) derived
from self-play or recorded games.

Usage:
    # Generate self-play data
    python -m src.training.data_gen --num-deals 500 --out simulations/train.jsonl

    # Train
    python scripts/train_tiny_local.py --data simulations/train.jsonl --epochs 5

    # Or merge recorded browser games into training
    python scripts/train_tiny_local.py --data simulations/train.jsonl --extra-data simulations/played_games.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Optional

# Ensure project root is on sys.path so `src.*` imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from src.features import FEATURE_DIM, extract_features
from src.recorder import load_games, games_to_training_pairs


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class BridgeDataset(Dataset):
    """Dataset of (feature_vector, target_imps) pairs.

    Handles two JSONL formats:
      1. Game records from GameRecorder (have "decisions" with "features")
      2. Legacy DecisionRecord from data_gen (have "context_json" + "reward_imps")
    """

    def __init__(self, pairs: list[tuple[list[float], float]]) -> None:
        self.pairs = pairs
        self.feature_dim = len(pairs[0][0]) if pairs else FEATURE_DIM

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        x, y = self.pairs[idx]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )


def load_training_pairs(paths: list[str]) -> list[tuple[list[float], float]]:
    """Load training pairs from one or more JSONL files.

    Auto-detects format: game records (with "decisions") vs legacy records
    (with "context_json").
    """
    pairs: list[tuple[list[float], float]] = []
    for path in paths:
        if not os.path.exists(path):
            print(f"  [skip] {path} not found")
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Format 1: game record from GameRecorder
                if "decisions" in rec:
                    imps = float(rec.get("imps", 0.0))
                    for d in rec.get("decisions", []):
                        feats = d.get("features", [])
                        if feats:
                            pairs.append((feats, imps))
                # Format 2: legacy DecisionRecord from data_gen
                elif "context_json" in rec:
                    ctx = json.loads(rec.get("context_json", "{}"))
                    imps = float(rec.get("reward_imps", 0.0))
                    feats = extract_features(
                        hcp=float(ctx.get("hcp", 0)),
                        shape=ctx.get("shape", "0-0-0-0"),
                        contract_level=int(ctx.get("contract_level", 0)),
                        denomination=str(ctx.get("denomination", "C")),
                        vulnerable=bool(ctx.get("vulnerable", False)),
                        doubled=bool(ctx.get("doubled", False)),
                        phase=str(rec.get("phase", "auction")),
                        tricks_taken=int(rec.get("tricks_taken", 0)),
                        contract_made=bool(rec.get("contract_made", False)),
                    )
                    pairs.append((feats, imps))
    return pairs


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class TinyBridgeNet(nn.Module):
    """Small MLP: 72-dim feature vector -> scalar value (expected IMPs)."""

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cpu")
    print(f"Device: {device} | threads: {torch.get_num_threads()}")

    all_paths = [args.data]
    if args.extra_data:
        all_paths.extend(args.extra_data)

    pairs = load_training_pairs(all_paths)
    print(f"Loaded {len(pairs)} training pairs from {len(all_paths)} file(s)")
    if len(pairs) == 0:
        raise SystemExit("No training pairs found — run data generation first.")

    dataset = BridgeDataset(pairs)
    feature_dim = dataset.feature_dim
    print(f"Feature dimension: {feature_dim}")

    n_val = max(1, int(len(dataset) * 0.2))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = TinyBridgeNet(feature_dim, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                val_loss += loss_fn(preds, yb).item() * xb.size(0)
        val_loss /= len(val_ds)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "feature_dim": feature_dim,
                    "hidden": args.hidden,
                },
                args.out,
            )
            print(f"  -> saved best checkpoint to {args.out} (val_loss={val_loss:.4f})")

    print(f"\nDone. Best val loss: {best_val:.4f}")
    print(f"Checkpoint: {args.out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tiny local Bridge training demo")
    p.add_argument("--data", required=True, help="Path to primary train.jsonl")
    p.add_argument(
        "--extra-data",
        nargs="*",
        default=[],
        help="Additional JSONL files (e.g., recorded browser games)",
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/tiny_demo.pt")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())