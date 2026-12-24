"""Tiny demo model loader and value predictor (card-tracking version).

Loads a checkpoint trained on the 72-dim feature vector from `src/features.py`
and exposes `predict_value(context)` -> float (expected IMPs for the declaring
side).

This is a value network, not a full policy: it estimates how good a state is, it
does not choose specific bids or cards.
"""

from __future__ import annotations

import json
import os
from typing import Optional

import torch
import torch.nn as nn

from ..features import FEATURE_DIM, extract_features, card_index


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


def load_tiny_model(path: str = "models/tiny_demo.pt"):
    """Load a saved tiny demo checkpoint. Returns (model, feature_dim)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    feature_dim = checkpoint.get("feature_dim", FEATURE_DIM)
    hidden = checkpoint.get("hidden", 128)
    model = TinyBridgeNet(feature_dim, hidden=hidden)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, feature_dim


def predict_value(model: TinyBridgeNet, context: dict) -> float:
    """Predict expected IMPs for the declaring side given a context dict.

    Context keys (all optional):
        hcp, shape, contract_level, denomination, vulnerable, doubled,
        phase, tricks_taken, contract_made,
        played_card_indices (list[int]), tricks_ns, tricks_ew,
        current_trick (list of (player, card_str)), current_leader
    """
    played = set(context.get("played_card_indices", []))
    current_trick_raw = context.get("current_trick", [])
    # current_trick is list of (player, card_str); convert to (player, Card)
    current_trick = []
    for item in current_trick_raw:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            player, card_str = item
            try:
                from ..bridge_engine.cards import Card, Suit, Rank

                # Cards are rank-first: "10C", "SA" — suit is last char
                suit_char = card_str[-1]
                rank_str = card_str[:-1]
                suit_map = {"S": Suit.SPADES, "H": Suit.HEARTS, "D": Suit.DIAMONDS, "C": Suit.CLUBS}
                rank_map = {
                    "2": Rank.TWO, "3": Rank.THREE, "4": Rank.FOUR, "5": Rank.FIVE,
                    "6": Rank.SIX, "7": Rank.SEVEN, "8": Rank.EIGHT, "9": Rank.NINE,
                    "10": Rank.TEN, "T": Rank.TEN, "J": Rank.JACK, "Q": Rank.QUEEN,
                    "K": Rank.KING, "A": Rank.ACE,
                }
                card = Card(suit_map[suit_char], rank_map[rank_str])
                current_trick.append((player, card))
            except Exception:
                pass

    features = extract_features(
        hcp=float(context.get("hcp", 0)),
        shape=context.get("shape", "0-0-0-0"),
        contract_level=int(context.get("contract_level", 0)),
        denomination=str(context.get("denomination", "C")),
        vulnerable=bool(context.get("vulnerable", False)),
        doubled=bool(context.get("doubled", False)),
        phase=str(context.get("phase", "auction")),
        tricks_taken=int(context.get("tricks_taken", 0)),
        contract_made=bool(context.get("contract_made", False)),
        played_cards=played,
        tricks_ns=int(context.get("tricks_ns", 0)),
        tricks_ew=int(context.get("tricks_ew", 0)),
        current_trick=current_trick,
        current_leader=context.get("current_leader"),
    )

    with torch.no_grad():
        x = torch.tensor([features], dtype=torch.float32)
        return float(model(x)[0])


__all__ = ["TinyBridgeNet", "load_tiny_model", "predict_value"]