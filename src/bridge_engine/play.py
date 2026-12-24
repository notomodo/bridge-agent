"""Card play: tricks, following suit, trick winner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .cards import Card, Suit, suit_length
from .contract import Contract, Denomination


@dataclass
class Trick:
    cards: list[tuple[str, Card]] = field(default_factory=list)  # (player, card)
    trump: Optional[Suit] = None
    led_suit: Optional[Suit] = None

    def add(self, player: str, card: Card) -> None:
        if not self.cards:
            self.led_suit = card.suit
        self.cards.append((player, card))

    def winner(self) -> str:
        """Determine trick winner given trump and led suit."""
        if not self.cards:
            raise ValueError("empty trick")
        led = self.cards[0][1].suit
        best_player, best_card = self.cards[0]
        for player, card in self.cards[1:]:
            if self._beats(card, best_card, led, self.trump):
                best_player, best_card = player, card
        return best_player

    @staticmethod
    def _beats(challenger: Card, current_best: Card, led: Suit, trump: Optional[Suit]) -> bool:
        if challenger.suit == trump and current_best.suit != trump:
            return True
        if challenger.suit != trump and current_best.suit == trump:
            return False
        if challenger.suit == current_best.suit:
            return challenger.rank > current_best.rank
        return False  # off-suit non-trump never beats


@dataclass
class Play:
    """Record of play for one deal."""

    tricks: list[Trick] = field(default_factory=list)
    current_trick: Trick = field(default_factory=Trick)
    declarer: Optional[str] = None
    dummy: Optional[str] = None  # partner of declarer

    def add_card(self, player: str, card: Card, trump: Optional[Suit] = None) -> Optional[Trick]:
        """Play a card. Returns completed trick if the trick is now complete."""
        self.current_trick.trump = trump
        self.current_trick.add(player, card)
        if len(self.current_trick.cards) == 4:
            completed = self.current_trick
            winner = completed.winner()
            self.tricks.append(completed)
            self.current_trick = Trick(trump=trump)
            # In bridge, winner leads next; handled by caller
            return completed
        return None

    def tricks_won_by(self, player: str) -> int:
        return sum(1 for t in self.tricks if t.winner() == player)


__all__ = ["Trick", "Play"]