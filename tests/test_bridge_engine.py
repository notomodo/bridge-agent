"""Unit tests for the Bridge engine."""

import pytest

from bridge_engine.cards import Card, Suit, Rank, deck, deal_hands, hcp, hand_to_pbn, pbn_to_hand
from bridge_engine.contract import Contract, Denomination
from bridge_engine.auction import Auction, Call, CallType
from bridge_engine.scoring import score_board


def test_deck_size():
    assert len(deck()) == 52


def test_deal_hands():
    hands = deal_hands()
    assert set(hands.keys()) == {"N", "E", "S", "W"}
    assert all(len(h) == 13 for h in hands.values())


def test_hcp():
    hand = [Card(Suit.SPADES, Rank.ACE), Card(Suit.HEARTS, Rank.KING)]
    assert hcp(hand) == 7


def test_auction_opening_bid():
    auction = Auction(dealer="N")
    call = Call(CallType.BID, 1, 1, "N")  # 1C
    assert auction.is_legal(call)
    auction.apply(call)
    assert auction.current_player == "E"


def test_auction_must_increase():
    auction = Auction(dealer="N")
    auction.apply(Call(CallType.BID, 1, 1, "N"))  # 1C
    assert not auction.is_legal(Call(CallType.BID, 1, 1, "E"))  # same bid not higher
    assert auction.is_legal(Call(CallType.BID, 1, 2, "E"))  # 1D higher


def test_score_made_contract():
    contract = Contract(1, Denomination.NOTRUMP, "N")
    # 1NT made exactly: 40 trick points + 50 partscore bonus (non-vul)
    score = score_board(contract, 7, vulnerable_declaring=False, doubled=False, redoubled=False)
    assert score == 40 + 50


def test_pbn_roundtrip():
    pbn = "AKQJ.T8765.432.98"
    hand = pbn_to_hand(pbn)
    assert hand_to_pbn(hand) == pbn