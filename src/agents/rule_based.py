"""Rule-based agent driven by the knowledge base from the books.

This is the Phase 2 baseline: it bids according to encoded conventions and plays
according to encoded card-play techniques. It is intentionally simple and fully
deterministic, so it serves as a fixed baseline for RL to beat.
"""

from __future__ import annotations

from typing import Optional

from ..bridge_engine.auction import Auction, Call, CallType
from ..bridge_engine.cards import Card, Suit, suit_length
from ..bridge_engine.deal import Deal
from ..bridge_engine.hand import Hand
from .base import Agent


class RuleBasedAgent(Agent):
    """Bids with very simple natural conventions; plays highest card in led suit."""

    def __init__(self, name: str = "RuleBased") -> None:
        super().__init__(name)

    def bid(self, auction: Auction, hand: Hand, deal: Deal) -> Call:
        # Very conservative natural system placeholder.
        # Phase 2 will replace this with KB-driven bidding.
        if not auction.calls:
            # Opening bid: 12+ HCP, bid longest suit at 1-level
            if hand.hcp >= 12:
                suit = hand.longest_suit()
                return Call(CallType.BID, 1, suit.value, hand.player)
            return Call(CallType.PASS)
        last = auction.last_bid()
        if last is None:
            return Call(CallType.PASS)
        # Simple support: raise partner's suit with 3+ cards and 6-9 HCP
        if last.level and last.denomination:
            suit = Suit(last.denomination)
            if suit_length(hand.cards, suit) >= 3 and 6 <= hand.hcp <= 9:
                return Call(CallType.BID, last.level + 1, suit.value, hand.player)
        return Call(CallType.PASS)

    def play_card(
        self,
        hand: Hand,
        trick_cards: list[tuple[str, Card]],
        trump,
        deal: Deal,
        legal_cards: list[Card],
    ) -> Card:
        # Play lowest card in led suit if possible, else lowest card overall.
        if not trick_cards:
            return legal_cards[0]
        led_suit = trick_cards[0][1].suit
        follow = [c for c in legal_cards if c.suit == led_suit]
        if follow:
            return min(follow)
        return min(legal_cards)


__all__ = ["RuleBasedAgent"]