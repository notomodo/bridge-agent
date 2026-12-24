"""Flask web app — play Bridge in your browser, fully offline.

Human plays South. North/East/West are rule-based agents.
Game state lives server-side; the browser just renders and sends actions.

Every game is recorded with full card-tracking features and saved as
training data (simulations/played_games.jsonl) for retraining.

Run:
    cd bridge-agent
    . .venv/bin/activate
    python -m src.cli.web_app

Then open http://localhost:5000 in your browser.
"""

from __future__ import annotations

import json
import os
from threading import Lock
from typing import Optional

from flask import Flask, render_template, request, jsonify, session as flask_session

from ..bridge_engine.auction import Auction, Call, CallType
from ..bridge_engine.cards import Card, Suit, Rank, hand_to_pbn
from ..bridge_engine.contract import Contract, Denomination
from ..bridge_engine.deal import Deal
from ..bridge_engine.hand import Hand
from ..bridge_engine.play import Trick
from ..bridge_engine.scoring import score_board, imps_from_score_diff
from ..agents.rule_based import RuleBasedAgent
from ..features import extract_features, card_index
from ..recorder import GameRecorder

app = Flask(__name__, template_folder="../../templates", static_folder="../../static")
app.secret_key = os.environ.get("BRIDGE_APP_SECRET", "dev-secret-change-me")

_games: dict = {}
_games_lock = Lock()

STR_BY_DENOM = {1: "C", 2: "D", 3: "H", 4: "S", 5: "NT"}
GAMES_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "simulations", "played_games.jsonl")


def _new_game_state(deal_id: int = 0) -> dict:
    deal = Deal(dealer="N", vulnerable={"NS": False, "EW": False})
    agents = {p: RuleBasedAgent(p) for p in ("N", "E", "S", "W")}

    hands_pbn = {p: hand_to_pbn(deal.hands[p]) for p in ("N", "E", "S", "W")}
    recorder = GameRecorder(
        deal_id=deal_id,
        dealer="N",
        vulnerable={"NS": False, "EW": False},
        hands=hands_pbn,
    )

    return {
        "deal": deal,
        "agents": agents,
        "deal_id": deal_id,
        "phase": "auction",
        "contract": None,
        "declarer": None,
        "dummy": None,
        "trump": None,  # Suit enum or None for NT
        "trick_cards": [],  # list of (player, Card) for current trick
        "trick_history": [],  # list of completed tricks: [{"cards": [(p, str)], "winner": p}]
        "current_leader": "N",
        "tricks_ns": 0,
        "tricks_ew": 0,
        "played_cards": set(),  # set of 0-51 card indices
        "recorder": recorder,
        "log": [],
        "game_over": False,
        "result_msg": "",
        "saved": False,
    }


def _get_game() -> dict:
    sid = flask_session.get("sid")
    if not sid or sid not in _games:
        sid = os.urandom(16).hex()
        flask_session["sid"] = sid
        with _games_lock:
            state = _new_game_state()
            _games[sid] = state
        # Start the auction for the new game so agents bid immediately
        try:
            _agents_play_until_human(state)
        except Exception as e:
            print(f"[web_app] Error starting auction: {e}", flush=True)
    return _games[sid]


def _card_str(card: Card) -> str:
    rank_map = {Rank.JACK: "J", Rank.QUEEN: "Q", Rank.KING: "K", Rank.ACE: "A"}
    return f"{rank_map.get(card.rank, str(card.rank))}{card.suit}"


def _parse_card_str(s: str) -> Card:
    s = s.strip().upper()
    suit_map = {"S": Suit.SPADES, "H": Suit.HEARTS, "D": Suit.DIAMONDS, "C": Suit.CLUBS}
    rank_map = {
        "2": Rank.TWO, "3": Rank.THREE, "4": Rank.FOUR, "5": Rank.FIVE,
        "6": Rank.SIX, "7": Rank.SEVEN, "8": Rank.EIGHT, "9": Rank.NINE,
        "10": Rank.TEN, "T": Rank.TEN, "J": Rank.JACK, "Q": Rank.QUEEN,
        "K": Rank.KING, "A": Rank.ACE,
    }
    # Cards are formatted rank-first: "10C", "SA", "DH", "CK", etc.
    # Suit is always the last character.
    suit_char = s[-1]
    rank_str = s[:-1]
    suit = suit_map[suit_char]
    rank = rank_map[rank_str]
    return Card(suit, rank)


def _hand_to_client(hand_cards: list[Card]) -> list[str]:
    return sorted([_card_str(c) for c in hand_cards])


def _legal_cards(hand_cards: list[Card], trick_cards: list, trump: Optional[Suit]) -> list[Card]:
    if not trick_cards:
        return list(hand_cards)
    led_suit = trick_cards[0][1].suit
    follow = [c for c in hand_cards if c.suit == led_suit]
    if follow:
        return follow
    return list(hand_cards)


def _legal_card_strs(hand_cards: list[Card], trick_cards: list, trump: Optional[Suit]) -> list[str]:
    return _hand_to_client(_legal_cards(hand_cards, trick_cards, trump))


def _log(state: dict, msg: str) -> None:
    state["log"].append(msg)
    if len(state["log"]) > 300:
        state["log"] = state["log"][-300:]


def _extract_current_features(state: dict, player: str) -> list[float]:
    """Extract the 72-dim feature vector for the current state."""
    deal: Deal = state["deal"]
    hand = Hand(deal.hands[player], player)

    contract = state["contract"]
    contract_level = contract.level if contract else 0
    denomination = str(contract.denomination) if contract else "C"
    vuln_declaring = deal.declarer_vulnerable

    return extract_features(
        hcp=hand.hcp,
        shape=hand.shape,
        contract_level=contract_level,
        denomination=denomination,
        vulnerable=vuln_declaring,
        doubled=contract.doubled if contract else False,
        phase=state["phase"],
        tricks_taken=state["tricks_ns"] if state["declarer"] in ("N", "S") else state["tricks_ew"],
        contract_made=False,  # updated at game end
        played_cards=state["played_cards"],
        tricks_ns=state["tricks_ns"],
        tricks_ew=state["tricks_ew"],
        current_trick=state["trick_cards"],
        current_leader=state["current_leader"],
    )


def _agents_play_until_human(state: dict) -> None:
    """Let agents auto-play until it's South's turn or the phase ends."""
    deal: Deal = state["deal"]
    agents = state["agents"]
    max_iterations = 300
    it = 0
    while it < max_iterations:
        it += 1
        if state["phase"] == "auction":
            if deal.auction.is_closed():
                break
            player = deal.auction.current_player
            if player == "S":
                return
            hand = Hand(deal.hands[player], player)
            call = agents[player].bid(deal.auction, hand, deal)
            deal.auction.apply(call)
            _log(state, f"{player}: {call}")
            # Record auction decision
            features = _extract_current_features(state, player)
            state["recorder"].record_decision(
                "auction", player, features, str(call), ["Pass"]
            )
        elif state["phase"] == "play":
            if len(state["trick_cards"]) >= 4:
                _complete_trick(state)
                continue
            # Find next player to play
            next_player = _next_playing_seat(state)
            if next_player is None:
                _complete_trick(state)
                continue
            if next_player == "S":
                return
            hand_cards = deal.hands[next_player]
            trump = state["trump"]
            legal = _legal_cards(hand_cards, state["trick_cards"], trump)
            card = min(legal, key=lambda c: card_index(c))  # rule-based: lowest legal card
            card_str = _card_str(card)

            # Record play decision
            features = _extract_current_features(state, next_player)
            legal_strs = _legal_card_strs(hand_cards, state["trick_cards"], trump)
            state["recorder"].record_decision(
                "play", next_player, features, card_str, legal_strs
            )

            # Play the card
            state["trick_cards"].append((next_player, card))
            state["played_cards"].add(card_index(card))
            deal.hands[next_player] = [c for c in deal.hands[next_player] if c != card]
            _log(state, f"{next_player}: {card_str}")
        else:
            break


def _next_playing_seat(state: dict) -> Optional[str]:
    order = ["N", "E", "S", "W"]
    start = order.index(state["current_leader"])
    seat_order = order[start:] + order[:start]
    played_seats = {p for p, _ in state["trick_cards"]}
    for p in seat_order:
        if p not in played_seats:
            return p
    return None


def _complete_trick(state: dict) -> None:
    deal: Deal = state["deal"]
    trump = state["trump"]  # Suit enum or None

    trick = Trick(trump=trump)
    for player, card in state["trick_cards"]:
        trick.add(player, card)
    winner = trick.winner()

    # Save to history
    trick_history_entry = {
        "cards": [(p, _card_str(c)) for p, c in state["trick_cards"]],
        "winner": winner,
    }
    state["trick_history"].append(trick_history_entry)

    state["trick_cards"] = []
    if winner in ("N", "S"):
        state["tricks_ns"] += 1
    else:
        state["tricks_ew"] += 1
    state["current_leader"] = winner
    _log(state, f"Trick {len(state['trick_history'])} won by {winner}")

    # Check if play is done
    total_tricks = state["tricks_ns"] + state["tricks_ew"]
    contract = state["contract"]
    needed = 6 + contract.level if contract else 13
    declarer = state["declarer"]
    declaring_side_tricks = (
        state["tricks_ns"] if declarer in ("N", "S") else state["tricks_ew"]
    )

    if total_tricks >= 13 or declaring_side_tricks >= needed:
        _end_game(state)


def _end_game(state: dict) -> None:
    deal: Deal = state["deal"]
    contract = state["contract"]
    declarer = state["declarer"]
    needed = 6 + contract.level if contract else 13
    tricks_taken = (
        state["tricks_ns"] if declarer in ("N", "S") else state["tricks_ew"]
    )
    made = tricks_taken >= needed
    vuln_declaring = deal.declarer_vulnerable
    score = score_board(contract, tricks_taken, vuln_declaring, contract.doubled, contract.redoubled)
    imps = float(imps_from_score_diff(score))

    state["phase"] = "result"
    state["game_over"] = True
    state["result_msg"] = (
        f"Contract {contract} by {declarer}: "
        f"{tricks_taken} tricks (need {needed}) — {'MADE' if made else 'DOWN'}. "
        f"Score: {score} | IMPs: {imps:+.1f}"
    )
    _log(state, state["result_msg"])

    # Update recorder and save
    state["recorder"].set_result(
        contract=str(contract),
        declarer=declarer,
        tricks_taken=tricks_taken,
        made=made,
        score=score,
        imps=imps,
    )
    if not state["saved"]:
        state["recorder"].save(GAMES_PATH)
        state["saved"] = True
        _log(state, f"Game saved to {GAMES_PATH} for training")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    _get_game()
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    state = _get_game()
    deal: Deal = state["deal"]

    human_hand = _hand_to_client(deal.hands["S"])
    dummy_hand = (
        _hand_to_client(deal.hands[state["dummy"]])
        if state["dummy"] and state["phase"] == "play"
        else []
    )

    # Current trick as list of {player, card}
    trick_display = [{"player": p, "card": _card_str(c)} for p, c in state["trick_cards"]]

    # Legal bids for human
    legal_bids = []
    if state["phase"] == "auction":
        auction = deal.auction
        for candidate in ["Pass", "X", "XX"]:
            call = _parse_bid(candidate, auction, "S")
            if call and auction.is_legal(call):
                legal_bids.append(candidate)
        for level in range(1, 8):
            for denom in [1, 2, 3, 4, 5]:
                call = Call(CallType.BID, level, denom, "S")
                if auction.is_legal(call):
                    legal_bids.append(f"{level}{STR_BY_DENOM[denom]}")

    # Legal cards for human
    legal_cards = []
    if state["phase"] == "play":
        next_player = _next_playing_seat(state)
        if next_player == "S":
            trump = state["trump"]
            legal_cards = _legal_card_strs(deal.hands["S"], state["trick_cards"], trump)

    contract_str = str(state["contract"]) if state["contract"] else None

    # Remaining cards count per player
    remaining = {p: len(deal.hands[p]) for p in ("N", "E", "S", "W")}

    # Auction calls for display
    auction_calls = [
        {"player": c.player, "text": str(c)}
        for c in deal.auction.calls
    ]

    return jsonify(
        {
            "phase": state["phase"],
            "human_hand": human_hand,
            "dummy_hand": dummy_hand,
            "declarer": state["declarer"],
            "dummy": state["dummy"],
            "trump": str(state["trump"]) if state["trump"] else "NT",
            "contract": contract_str,
            "trick_cards": trick_display,
            "auction_calls": auction_calls,
            "current_leader": state["current_leader"],
            "tricks_ns": state["tricks_ns"],
            "tricks_ew": state["tricks_ew"],
            "legal_bids": legal_bids,
            "legal_cards": legal_cards,
            "remaining": remaining,
            "log": state["log"][-40:],
            "game_over": state["game_over"],
            "result_msg": state["result_msg"],
            "human_turn": (
                (state["phase"] == "auction" and deal.auction.current_player == "S")
                or (state["phase"] == "play" and _next_playing_seat(state) == "S")
            ),
        }
    )


def _card_from_index(idx: int) -> Card:
    suit_idx = idx // 13
    rank_idx = idx % 13
    suit = [Suit.CLUBS, Suit.DIAMONDS, Suit.HEARTS, Suit.SPADES][suit_idx]
    rank = Rank(rank_idx + 2)
    return Card(suit, rank)


def _parse_bid(text: str, auction: Auction, player: str) -> Optional[Call]:
    t = text.strip().upper()
    if t in ("PASS", "P"):
        return Call(CallType.PASS)
    if t in ("X", "DBL"):
        return Call(CallType.DOUBLE)
    if t in ("XX", "REDBL"):
        return Call(CallType.REDOUBLE)
    import re

    m = re.fullmatch(r"([1-7])(C|D|H|S|NT)", t)
    if not m:
        return None
    level = int(m.group(1))
    denom_map = {"C": 1, "D": 2, "H": 3, "S": 4, "NT": 5}
    return Call(CallType.BID, level, denom_map[m.group(2)], player)


@app.route("/api/new_deal", methods=["POST"])
def api_new_deal():
    with _games_lock:
        sid = flask_session.get("sid")
        if sid and sid in _games:
            old_id = _games[sid].get("deal_id", 0)
            del _games[sid]
        else:
            old_id = 0
    state = _new_game_state(deal_id=old_id + 1)
    with _games_lock:
        _games[flask_session.get("sid")] = state
    _agents_play_until_human(state)
    return jsonify({"status": "new_deal", "phase": state["phase"]})


@app.route("/api/bid", methods=["POST"])
def api_bid():
    state = _get_game()
    data = request.get_json(force=True)
    bid_text = data.get("bid", "").strip().upper()
    deal: Deal = state["deal"]
    auction = deal.auction

    call = _parse_bid(bid_text, auction, "S")
    if call is None:
        return jsonify({"error": "Invalid bid"}), 400
    if not auction.is_legal(call):
        return jsonify({"error": "Illegal bid"}), 400

    # Record human's bid
    features = _extract_current_features(state, "S")
    state["recorder"].record_decision("auction", "S", features, str(call), ["Pass"])

    auction.apply(call)
    _log(state, f"S: {call}")

    _agents_play_until_human(state)

    # Check if auction closed
    if auction.is_closed() and state["phase"] == "auction":
        contract, declarer = auction.result()
        if contract is None:
            # Passed out
            state["game_over"] = True
            state["result_msg"] = "All passed — no contract."
            _log(state, "All passed — no contract.")
            return jsonify({"status": "ok", "phase": state["phase"], "game_over": True})
        state["contract"] = contract
        state["declarer"] = declarer
        if declarer not in ("N", "E", "S", "W"):
            state["game_over"] = True
            state["result_msg"] = "All passed — no contract."
            _log(state, "All passed — no contract.")
            return jsonify({"status": "ok", "phase": state["phase"], "game_over": True})
        state["dummy"] = {"N": "S", "S": "N", "E": "W", "W": "E"}[declarer]
        state["trump"] = (
            contract.denomination if contract.denomination != Denomination.NOTRUMP else None
        )
        state["phase"] = "play"
        state["current_leader"] = declarer
        _log(state, f"Contract {contract} by {declarer}. Dummy: {state['dummy']}")
        _agents_play_until_human(state)

    return jsonify({"status": "ok", "phase": state["phase"]})


@app.route("/api/play_card", methods=["POST"])
def api_play_card():
    state = _get_game()
    data = request.get_json(force=True)
    card_str = data.get("card", "").strip().upper()
    deal: Deal = state["deal"]

    next_player = _next_playing_seat(state)
    if next_player != "S":
        return jsonify({"error": "Not your turn"}), 400

    card = _parse_card_str(card_str)
    trump = state["trump"]
    legal_cards = _legal_cards(deal.hands["S"], state["trick_cards"], trump)
    if card not in legal_cards:
        legal_strs = _legal_card_strs(deal.hands["S"], state["trick_cards"], trump)
        return jsonify({"error": f"Illegal card. Legal: {legal_strs}"}), 400

    # Record human's play
    features = _extract_current_features(state, "S")
    legal_strs = _legal_card_strs(deal.hands["S"], state["trick_cards"], trump)
    state["recorder"].record_decision("play", "S", features, card_str, legal_strs)

    state["trick_cards"].append(("S", card))
    state["played_cards"].add(card_index(card))
    deal.hands["S"] = [c for c in deal.hands["S"] if c != card]
    _log(state, f"S: {card_str}")

    if len(state["trick_cards"]) >= 4:
        _complete_trick(state)
    _agents_play_until_human(state)
    return jsonify({"status": "ok", "phase": state["phase"]})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with _games_lock:
        sid = flask_session.get("sid")
        if sid and sid in _games:
            del _games[sid]
    _get_game()
    return jsonify({"status": "reset"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)