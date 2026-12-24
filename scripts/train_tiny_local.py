#!/usr/bin/env python3
"""Tiny local training demo — CPU-only, no Colab required.

Purpose: learn the end-to-end training pipeline (data -> model -> train loop ->
eval -> checkpoint) on your laptop. This trains a small feed-forward network
on the self-play data from `src/training/data_gen.py`. It is intentionally
small so it runs in reasonable time on a CPU with limited RAM.

It is NOT a strong Bridge player — it's a learning scaffold. Replace it with a
QLoRA fine-tune on Colab for the real model (see docs/training.md).

Usage:
    python scripts/train_tiny_local.py \
        --data simulations/train.jsonl \
        --epochs 3 --batch-size 32 --out models/tiny_demo.pt
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from bridge_engine.cards import Card, Suit, Rank  # noqa: F401  (ensures engine imports)


# ---------------------------------------------------------------------------
# Tiny dataset: turn each DecisionRecord into a fixed-length feature vector
# ---------------------------------------------------------------------------


class BridgeDecisionDataset(Dataset):
    """Very simple featureization: hand HCP, shape, contract level, vuln, etc."""

    def __init__(self, records: list[dict]) -> None:
        self.records = records
        # Determine feature dimension from a sample record
        self.feature_dim = len(self._featurize(records[0])) if records else 0

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        x = self._featurize(r)
        y = float(r.get("reward_imps", 0.0))
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    def _featurize(self, r: dict) -> list[float]:
        # Context JSON may hold hand info; fall back to zeros if absent.
        ctx = {}
        try:
            ctx = json.loads(r.get("context_json", "{}"))
        except Exception:
            ctx = {}

        hcp = float(ctx.get("hcp", 0))
        shape = ctx.get("shape", "0-0-0-0")
        try:
            longest = max(int(p) for p in shape.split("-")) if shape else 0
        except Exception:
            longest = 0
        level = float(ctx.get("contract_level", 0))
        vuln = 1.0 if ctx.get("vulnerable", False) else 0.0
        doubled = 1.0 if ctx.get("doubled", False) else 0.0
        phase = 1.0 if r.get("phase") == "play" else 0.0

        # One-hot-ish contract denomination
        denom = ctx.get("denomination", "C")
        denom_onehot = [0.0, 0.0, 0.0, 0.0, 0.0]
        for i, d in enumerate(["C", "D", "H", "S", "NT"]):
            if denom == d:
                denom_onehot[i] = 1.0

        return [
            hcp / 40.0,           # normalized HCP
            longest / 13.0,       # longest suit length
            level / 7.0,          # contract level
            vuln,
            doubled,
            phase,
            float(r.get("tricks_taken", 0)) / 13.0,
            1.0 if r.get("contract_made", False) else 0.0,
        ] + denom_onehot


def load_records(path: str) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Tiny model
# ---------------------------------------------------------------------------


class TinyBridgeNet(nn.Module):
    """Small MLP: feature vector -> scalar value estimate (expected IMPs)."""

    def __init__(self, feature_dim: int, hidden: int = 64) -> None:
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

    records = load_records(args.data)
    print(f"Loaded {len(records)} records from {args.data}")
    if len(records) == 0:
        raise SystemExit("No records found — run data generation first.")

    dataset = BridgeDecisionDataset(records)
    n_val = max(1, int(len(dataset) * 0.2))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    model = TinyBridgeNet(dataset.feature_dim, hidden=args.hidden).to(device)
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

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "feature_dim": dataset.feature_dim,
                    "hidden": args.hidden,
                },
                args.out,
            )
            print(f"  -> saved best checkpoint to {args.out} (val_loss={val_loss:.4f})")

    print(f"\nDone. Best val loss: {best_val:.4f}")
    print(f"Checkpoint: {args.out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tiny local Bridge training demo")
    p.add_argument("--data", required=True, help="Path to train.jsonl")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/tiny_demo.pt")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())