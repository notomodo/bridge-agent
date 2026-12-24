"""Player hand representation with shape and strength summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .cards import Card, Suit, hcp, suit_length, sorted_hand


@dataclass
class Hand:
    cards: list[Card]
    player: str  # "N", "E", "S", or "W"

    def __post_init__(self) -> None:
        self.cards = sorted_hand(self.cards)

    @property
    def hcp(self) -> int:
        return hcp(self.cards)

    @property
    def shape(self) -> str:
        """Bridge shape string, e.g. '4-4-3-2'."""
        counts = [suit_length(self.cards, s) for s in Suit.all_suits()]
        return "-".join(str(c) for c in sorted(counts, reverse=True))

    @property
    def suit_lengths(self) -> dict[Suit, int]:
        return {s: suit_length(self.cards, s) for s in Suit.all_suits()}

    def has_fit(self, suit: Suit, with_length: int = 4) -> bool:
        return suit_length(self.cards, suit) >= with_length

    def longest_suit(self) -> Suit:
        return max(Suit.all_suits(), key=lambda s: suit_length(self.cards, s))

    def __str__(self) -> str:
        from .cards import hand_to_pbn

        return f"{self.player}: {hand_to_pbn(self.cards)} (HCP={self.hcp}, shape={self.shape})"

    def __len__(self) -> int:
        return len(self.cards)


__all__ = ["Hand"]