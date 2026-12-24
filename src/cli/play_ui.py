"""Clean interactive text UI for playing Bridge.

Human plays South. North/East/West are rule-based agents.
Optionally loads the tiny demo value model to show an expected-IMPs readout.

Usage:
    python -m src.cli.play_ui
"""

from __future__ import annotations

import sys
from typing import Optional

from ..bridge_engine.auction import Auction, Call, CallType
from ..bridge_engine.cards import Card, Suit, Rank, hand_to_pbn
from ..bridge_engine.contract import Contract, Denomination
from ..bridge_engine.deal import Deal
from ..bridge_engine.hand import Hand
from ..bridge_engine.play import Play, Trick
from ..bridge_engine.scoring import score_board
from ..agents.rule_based import RuleBasedAgent

try:
    from ..inference.tiny_model import load_tiny_model, predict_value

    _HAS_MODEL = True
except Exception:  # pragma: no cover - model optional
    _HAS_MODEL = False

# Bid strings the user can type
BID_CHOICES = {
    "pass": CallType.PASS,
    "p": CallType.PASS,
    "x": CallType.DOUBLE,
    "dbl": CallType.DOUBLE,
    "xx": CallType.REDOUBLE,
    "redbl": CallType.REDOUBLE,
}

DENOM_BY_STR = {"C": 1, "D": 2, "H": 3, "S": 4, "NT": 5}
STR_BY_DENOM = {1: "C", 2: "D", 3: "H", 4: "S", 5: "NT"}


def _clear() -> None:
    # Simple cross-platform clear (best effort)
    print("\n" * 2)


def _fmt_card(card: Card) -> str:
    return f"{card.rank}{card.suit}"


def _fmt_hand(cards) -> str:
    """Group cards by suit for display."""
    by_suit = {s: [] for s in Suit.all_suits()}
    for c in cards:
        by_suit[c.suit].append(c)
    parts = []
    for s in Suit.all_suits():
        ranks = sorted(by_suit[s], key=lambda c: c.rank.value, reverse=True)
        rs = "".join(
            {Rank.JACK: "J", Rank.QUEEN: "Q", Rank.KING: "K", Rank.ACE: "A"}.get(
                r.rank, str(r.rank)
            )
            for r in ranks
        )
        parts.append(f"{s}:{rs or '-'}")
    return "  ".join(parts)


def _parse_bid(text: str, auction: Auction, player: str) -> Optional[Call]:
    t = text.strip().upper()
    if t in ("PASS", "P"):
        return Call(CallType.PASS)
    if t in ("X", "DBL"):
        return Call(CallType.DOUBLE)
    if t in ("XX", "REDBL"):
        return Call(CallType.REDOUBLE)
    # Bid like 1C, 1D, 1H, 1S, 1NT, 2C, ... 7NT
    import re

    m = re.fullmatch(r"([1-7])(C|D|H|S|NT)", t)
    if not m:
        return None
    level = int(m.group(1))
    denom = DENOM_BY_STR[m.group(2)]
    return Call(CallType.BID, level, denom, player)


def _parse_card(text: str, hand: Hand, legal_cards) -> Optional[Card]:
    t = text.strip().upper()
    # Accept SA, HA, DA, CA, ST, SQ, etc.
    import re

    m = re.fullmatch(r"([SHDC])(2|3|4|5|6|7|8|9|T|J|Q|K|A|10)", t)
    if not m:
        return None
    suit_char = m.group(1)
    rank_char = m.group(2)
    suit_map = {"S": Suit.SPADES, "H": Suit.HEARTS, "D": Suit.DIAMONDS, "C": Suit.CLUBS}
    rank_map = {
        "2": Rank.TWO, "3": Rank.THREE, "4": Rank.FOUR, "5": Rank.FIVE,
        "6": Rank.SIX, "7": Rank.SEVEN, "8": Rank.EIGHT, "9": Rank.NINE,
        "T": Rank.TEN, "10": Rank.TEN, "J": Rank.JACK, "Q": Rank.QUEEN,
        "K": Rank.KING, "A": Rank.ACE,
    }
    suit = suit_map[suit_char]
    rank = rank_map[rank_char]
    card = Card(suit, rank)
    if card not in legal_cards:
        return None
    return card


def _legal_cards(hand: Hand, trick_cards, trump: Optional[Suit]) -> list[Card]:
    if not trick_cards:
        return list(hand.cards)
    led_suit = trick_cards[0][1].suit
    follow = [c for c in hand.cards if c.suit == led_suit]
    if follow:
        return follow
    return list(hand.cards)


def _auction_context(deal: Deal, player: str) -> dict:
    vuln = deal.vulnerable
    decl_vuln = False
    if deal.contract:
        side = "NS" if deal.contract.declarer in ("N", "S") else "EW"
        decl_vuln = vuln.get(side, False)
    return {
        "dealer": deal.dealer,
        "vulnerable_NS": vuln["NS"],
        "vulnerable_EW": vuln["EW"],
        "vulnerable": decl_vuln,
        "phase": "auction",
        "hands_pbn": {p: hand_to_pbn(deal.hands[p]) for p in ("N", "E", "S", "W")},
    }


def run_session(use_model: bool = True) -> None:
    model = None
    feature_dim = None
    if use_model and _HAS_MODEL:
        try:
            model, feature_dim = load_tiny_model()
            print("Loaded tiny demo value model: models/tiny_demo.pt")
        except FileNotFoundError:
            print("No checkpoint found at models/tiny_demo.pt (play without model).")
            model = None
    elif use_model and not _HAS_MODEL:
        print("Inference module unavailable (play without model).")

    agents = {p: RuleBasedAgent(p) for p in ("N", "E", "S", "W")}
    human = "S"

    while True:
        deal = Deal(dealer="N", vulnerable={"NS": False, "EW": False})
        auction = deal.auction

        print("\n" + "=" * 50)
        print(" NEW DEAL  |  Dealer: N  |  Vulnerable: None")
        print("=" * 50)
        print(f"Your hand (South):  {_fmt_hand(deal.hands['S'])}")
        print(f"HCP: {Hand(deal.hands['S'], 'S').hcp}   Shape: {Hand(deal.hands['S'], 'S').shape}")
        print()

        # ---------------- Auction ----------------
        while not auction.is_closed():
            player = auction.current_player
            hand = Hand(deal.hands[player], player)

            if player == human:
                print(f"-- Auction --  Your turn to bid")
                print(f"Current calls: {[str(c) for c in auction.calls]}")
                while True:
                    txt = input("Your bid (e.g. 1C, 1NT, Pass, X): ").strip()
                    call = _parse_bid(txt, auction, player)
                    if call is None:
                        print("  Invalid bid. Try 1C/1D/1H/1S/1NT/Pass/X/XX")
                        continue
                    if not auction.is_legal(call):
                        print("  Illegal bid (must be higher / follow doubling rules).")
                        continue
                    auction.apply(call)
                    break
            else:
                call = agents[player].bid(auction, hand, deal)
                auction.apply(call)
                print(f"{player}: {call}")

            # Optional model readout after each bid
            if model is not None and auction.calls:
                ctx = _auction_context(deal, player)
                last = auction.calls[-1]
                if last.is_bid() and last.level and last.denomination:
                    ctx["contract_level"] = last.level
                    ctx["denomination"] = STR_BY_DENOM[last.denomination]
                    ctx["doubled"] = contract_doubled = False
                    try:
                        val = predict_value(model, ctx)
                        print(f"  [model value: {val:+.1f} IMPs]")
                    except Exception:
                        pass

        contract, declarer = auction.result()
        print(f"\nResult: {contract if contract else 'Passed out'}  Declarer: {declarer or '-'}")
        print()

        # ---------------- Play ----------------
        if contract is None:
            print("No contract. Moving to next deal.\n")
            _again = input("Play another deal? (y/n): ").strip().lower()
            if _again != "y":
                break
            continue

        # Determine dummy (partner of declarer)
        partner = {"N": "S", "S": "N", "E": "W", "W": "E"}[declarer]
        trump = contract.denomination if contract.denomination != Denomination.NOTRUMP else None
        play = Play(declarer=declarer, dummy=partner)
        current_leader = declarer  # declarer leads first trick (simplified)
        tricks_ns = 0
        tricks_ew = 0

        print(f"Trump: {trump if trump else 'NT'}  |  Declarer: {declarer}  |  Dummy: {partner}")
        if declarer == human:
            print(f"Dummy (North) hand: {_fmt_hand(deal.hands[partner])}")
        print()

        tricks_to_make = 6 + contract.level

        while len(play.tricks) < tricks_to_make and len(play.tricks) < 13:
            # Play 4 cards for the trick
            trick_players = [
                current_leader,
                {"N": "E", "E": "S", "S": "W", "W": "N"}[current_leader],
                {"N": "S", "E": "N", "S": "E", "W": "W"}[current_leader],
                {"N": "W", "E": "W", "S": "W", "W": "E"}[current_leader],
            ]
            # Actually simpler: play in seat order starting from leader
            order = ["N", "E", "S", "W"]
            start = order.index(current_leader)
            seat_order = order[start:] + order[:start]

            trick_cards = []
            for p in seat_order:
                hand = Hand(deal.hands[p], p)
                legal = _legal_cards(hand, trick_cards, trump)

                if p == human:
                    print(f"-- Trick {len(play.tricks)+1} --  Your turn to play")
                    print(f"  Trick so far: {[f'{pp}:{_fmt_card(c)}' for pp, c in trick_cards]}")
                    print(f"  Your hand: {_fmt_hand(deal.hands['S'])}")
                    print(f"  Legal cards: {[ _fmt_card(c) for c in legal ]}")
                    while True:
                        txt = input("Your card (e.g. SA, HK, DQ): ").strip()
                        card = _parse_card(txt, hand, legal)
                        if card is None:
                            print("  Invalid or illegal card. Try again.")
                            continue
                        break
                else:
                    # Rule-based agent: lowest legal
                    card = min(legal)
                    print(f"{p}: {_fmt_card(card)}")

                play.add_card(p, card, trump)
                trick_cards.append((p, card))
                # Remove played card from hand (deal.hands is the source of truth)
                deal.hands[p] = [c for c in deal.hands[p] if c != card]

            winner = play.tricks[-1].winner()
            print(f"  Trick won by: {winner}")
            if winner in ("N", "S"):
                tricks_ns += 1
            else:
                tricks_ew += 1
            current_leader = winner
            print()

        # Score
        tricks_taken = tricks_ns if declarer in ("N", "S") else tricks_ew
        vuln_declaring = deal.declarer_vulnerable
        score = score_board(contract, tricks_taken, vuln_declaring, contract.doubled, contract.redoubled)
        made = tricks_taken >= 6 + contract.level

        print("-" * 50)
        print(f"FINAL:  Contract {contract} by {declarer}")
        print(f"  Tricks taken by declaring side: {tricks_taken} (need {6 + contract.level})")
        print(f"  Contract {'MADE' if made else 'DOWN'}")
        print(f"  Score for declaring side: {score}")
        if model is not None:
            ctx = _auction_context(deal, declarer)
            ctx.update(
                {
                    "phase": "play",
                    "contract_level": contract.level,
                    "denomination": STR_BY_DENOM[contract.denomination],
                    "doubled": contract.doubled,
                    "vulnerable": vuln_declaring,
                    "tricks_taken": tricks_taken,
                    "contract_made": made,
                }
            )
            # Estimate hcp/shape from declarer's hand
            dh = Hand(deal.hands[declarer], declarer)
            ctx["hcp"] = dh.hcp
            ctx["shape"] = dh.shape
            try:
                val = predict_value(model, ctx)
                print(f"  [model predicted value: {val:+.1f} IMPs | actual: {score}]")
            except Exception:
                pass
        print("-" * 50)

        again = input("\nPlay another deal? (y/n): ").strip().lower()
        if again != "y":
            print("Thanks for playing!")
            break


def main() -> None:
    use_model = "--no-model" not in sys.argv
    run_session(use_model=use_model)


if __name__ == "__main__":
    main()