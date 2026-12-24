"""Core card primitives: suits, ranks, cards, hands."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterator, Optional


class Suit(IntEnum):
    CLUBS = 1
    DIAMONDS = 2
    HEARTS = 3
    SPADES = 4
    NOTRUMP = 5  # used for contracts, not physical cards

    def __str__(self) -> str:
        names = {1: "C", 2: "D", 3: "H", 4: "S", 5: "NT"}
        return names[self.value]

    @property
    def color(self) -> str:
        return "black" if self in (Suit.CLUBS, Suit.SPADES) else "red"

    @classmethod
    def all_suits(cls) -> list["Suit"]:
        return [Suit.CLUBS, Suit.DIAMONDS, Suit.HEARTS, Suit.SPADES]


class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

    def __str__(self) -> str:
        names = {11: "J", 12: "Q", 13: "K", 14: "A"}
        return names.get(self.value, str(self.value))


@dataclass(frozen=True)
class Card:
    suit: Suit
    rank: Rank

    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"

    def __lt__(self, other: "Card") -> bool:
        if not isinstance(other, Card):
            return NotImplemented
        if self.suit != other.suit:
            return NotImplemented
        return self.rank < other.rank

    @property
    def hcp(self) -> int:
        """High card points."""
        return {Rank.ACE: 4, Rank.KING: 3, Rank.QUEEN: 2, Rank.JACK: 1}.get(
            self.rank, 0
        )


def deck() -> list[Card]:
    """Return a full 52-card deck."""
    return [Card(s, r) for s in Suit.all_suits() for r in Rank]


def deal_hands() -> dict[str, list[Card]]:
    """Deal a shuffled bridge hand to N, E, S, W."""
    import random

    cards = deck()
    random.shuffle(cards)
    return {
        "N": cards[0:13],
        "E": cards[13:26],
        "S": cards[26:39],
        "W": cards[39:52],
    }


def hcp(hand: list[Card]) -> int:
    return sum(c.hcp for c in hand)


def suit_length(hand: list[Card], suit: Suit) -> int:
    return sum(1 for c in hand if c.suit == suit)


def sorted_hand(hand: list[Card]) -> list[Card]:
    return sorted(hand, key=lambda c: (c.suit.value, c.rank.value))


def hand_to_pbn(hand: list[Card]) -> str:
    """Convert a hand to PBN hand notation (e.g. AKQ.T876...)."""
    from collections import defaultdict

    by_suit: dict[Suit, list[Rank]] = defaultdict(list)
    for c in hand:
        by_suit[c.suit].append(c.rank)

    parts: list[str] = []
    for suit in Suit.all_suits():
        ranks = sorted(by_suit.get(suit, []), reverse=True)
        parts.append("".join("T" if r == Rank.TEN else str(r) for r in ranks) or "-")
    return ".".join(parts)


def pbn_to_hand(pbn: str) -> list[Card]:
    """Parse PBN hand notation back into a list of Cards."""
    rank_order = {
        "2": Rank.TWO,
        "3": Rank.THREE,
        "4": Rank.FOUR,
        "5": Rank.FIVE,
        "6": Rank.SIX,
        "7": Rank.SEVEN,
        "8": Rank.EIGHT,
        "9": Rank.NINE,
        "T": Rank.TEN,
        "J": Rank.JACK,
        "Q": Rank.QUEEN,
        "K": Rank.KING,
        "A": Rank.ACE,
    }
    cards: list[Card] = []
    parts = pbn.split(".")
    for suit, part in zip(Suit.all_suits(), parts):
        if part == "-" or not part:
            continue
        for ch in part:
            cards.append(Card(suit, rank_order[ch]))
    return cards


__all__ = [
    "Suit",
    "Rank",
    "Card",
    "deck",
    "deal_hands",
    "hcp",
    "suit_length",
    "sorted_hand",
    "hand_to_pbn",
    "pbn_to_hand",
]
