"""Abstract base class for Bridge agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..bridge_engine.auction import Auction, Call
from ..bridge_engine.cards import Card
from ..bridge_engine.deal import Deal
from ..bridge_engine.hand import Hand


class Agent(ABC):
    """An agent that makes bidding and card-play decisions."""

    def __init__(self, name: str = "Agent") -> None:
        self.name = name

    @abstractmethod
    def bid(self, auction: Auction, hand: Hand, deal: Deal) -> Call:
        """Choose a call given the auction state and own hand."""
        ...

    @abstractmethod
    def play_card(
        self,
        hand: Hand,
        trick_cards: list[tuple[str, Card]],
        trump,
        deal: Deal,
        legal_cards: list[Card],
    ) -> Card:
        """Choose a card to play given the trick and legal options."""
        ...

    def reset(self) -> None:
        """Called between deals/boards."""


__all__ = ["Agent"]