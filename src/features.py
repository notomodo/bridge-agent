"""Feature extraction for the Bridge value/policy network.

The feature vector includes card-play tracking so the model can "see" what has
been played, who played it, and what remains in each hand.

Feature layout (total 72):
  [0]     HCP (normalized 0-1)
  [1]     Longest suit length (normalized 0-1)
  [2]     Contract level (normalized 0-1)
  [3]     Vulnerable (0/1)
  [4]     Doubled (0/1)
  [5]     Phase: play=1, auction=0
  [6]     Tricks taken by declaring side (normalized 0-1)
  [7]     Contract made (0/1)
  [8:13]  Denomination one-hot (C, D, H, S, NT)
  [13:65] Card played flags (52): 1.0 if played, 0.0 if still in hands
  [65]    Tricks won by NS (normalized 0-1)
  [66]    Tricks won by EW (normalized 0-1)
  [67:71] Current trick leader one-hot (N, E, S, W)
  [71]    Current trick size (0-4, normalized)
"""

from __future__ import annotations

from typing import Optional

from .bridge_engine.cards import Card, Suit, Rank

FEATURE_DIM = 72


def card_index(card: Card) -> int:
    """Map a card to a 0-51 index: suit(0-3) * 13 + rank(0-12)."""
    suit_idx = card.suit.value - 1  # CLUBS=1 -> 0 ... SPADES=4 -> 3
    rank_idx = card.rank.value - 2  # TWO=2 -> 0 ... ACE=14 -> 12
    return suit_idx * 13 + rank_idx


def card_from_index(idx: int) -> Card:
    """Inverse of card_index."""
    suit_idx = idx // 13
    rank_idx = idx % 13
    suit = [Suit.CLUBS, Suit.DIAMONDS, Suit.HEARTS, Suit.SPADES][suit_idx]
    rank = Rank(rank_idx + 2)
    return Card(suit, rank)


def extract_features(
    *,
    hcp: float = 0.0,
    shape: str = "0-0-0-0",
    contract_level: int = 0,
    denomination: str = "C",
    vulnerable: bool = False,
    doubled: bool = False,
    phase: str = "auction",
    tricks_taken: int = 0,
    contract_made: bool = False,
    played_cards: Optional[set] = None,  # set of 0-51 card indices
    tricks_ns: int = 0,
    tricks_ew: int = 0,
    current_trick: Optional[list] = None,  # list of (player, Card)
    current_leader: Optional[str] = None,
) -> list[float]:
    """Extract a 72-dim feature vector for the value network."""
    if played_cards is None:
        played_cards = set()
    if current_trick is None:
        current_trick = []

    features: list[float] = []

    # [0-7] Base features (8)
    features.append(hcp / 40.0)
    try:
        longest = max(int(p) for p in str(shape).split("-")) if shape else 0
    except Exception:
        longest = 0
    features.append(longest / 13.0)
    features.append(contract_level / 7.0)
    features.append(1.0 if vulnerable else 0.0)
    features.append(1.0 if doubled else 0.0)
    features.append(1.0 if phase == "play" else 0.0)
    features.append(tricks_taken / 13.0)
    features.append(1.0 if contract_made else 0.0)

    # [8-12] Denomination one-hot (5)
    denom_map = {"C": 0, "D": 1, "H": 2, "S": 3, "NT": 4}
    denom_idx = denom_map.get(str(denomination), 0)
    for i in range(5):
        features.append(1.0 if i == denom_idx else 0.0)

    # [13-64] Card played flags (52)
    for i in range(52):
        features.append(1.0 if i in played_cards else 0.0)

    # [65-66] Trick counts (2)
    features.append(tricks_ns / 13.0)
    features.append(tricks_ew / 13.0)

    # [67-70] Current trick leader one-hot (4)
    players = ["N", "E", "S", "W"]
    leader_idx = players.index(current_leader) if current_leader in players else 0
    for i in range(4):
        features.append(1.0 if i == leader_idx else 0.0)

    # [71] Current trick size (1)
    features.append(len(current_trick) / 4.0)

    return features


__all__ = ["FEATURE_DIM", "card_index", "card_from_index", "extract_features"]