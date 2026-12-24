#!/usr/bin/env python3
"""End-to-end test: plays full games via the API, validates recording and training."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
import http.cookiejar

BASE = "http://127.0.0.1:5000"
cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))


def get(path: str) -> dict:
    with opener.open(f"{BASE}{path}", timeout=10) as r:
        return json.loads(r.read())


def post(path: str, data: dict | None = None) -> dict:
    body = json.dumps(data or {}).encode()
    req = urllib.request.Request(
        f"{BASE}{path}", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with opener.open(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:
            return {"error": f"HTTP {e.code}"}


def play_one_game(game_num: int, first_bid: str = "1NT") -> dict:
    """Play a full game: auction + play. Returns summary dict."""
    post("/api/new_deal")
    time.sleep(0.3)

    bids_made = 0
    cards_played = 0
    errors = []

    for step in range(200):
        s = get("/api/state")
        phase = s["phase"]
        turn = s["human_turn"]
        over = s["game_over"]

        if over:
            return {
                "game": game_num,
                "result": s.get("result_msg", "?"),
                "bids": bids_made,
                "cards": cards_played,
                "errors": errors,
                "ok": True,
            }

        if phase == "auction" and turn:
            legal_bids = s.get("legal_bids", [])
            # Prefer the requested opening bid on first bid if legal, else Pass
            if bids_made == 0 and first_bid in legal_bids:
                bid = first_bid
            else:
                bid = "Pass"
            r = post("/api/bid", {"bid": bid})
            if "error" in r or "500" in str(r):
                errors.append(f"bid error: {r}")
                break
            bids_made += 1
        elif phase == "play" and turn:
            legal = s.get("legal_cards", [])
            if not legal:
                errors.append("no legal cards on human turn")
                break
            card = legal[0]
            r = post("/api/play_card", {"card": card})
            if "error" in r or "500" in str(r):
                errors.append(f"play error ({card}): {r}")
                break
            cards_played += 1
        else:
            time.sleep(0.15)

    return {"game": game_num, "result": "TIMEOUT", "bids": bids_made,
            "cards": cards_played, "errors": errors, "ok": False}


def main():
    print("=" * 60)
    print("E2E TEST: playing 5 full games")
    print("=" * 60)

    results = []
    for i in range(1, 6):
        # Alternate first bid to vary contracts
        first_bid = ["1NT", "1H", "1S", "1D", "2NT"][i - 1]
        r = play_one_game(i, first_bid)
        results.append(r)
        status = "OK " if r["ok"] else "FAIL"
        print(f"Game {i}: [{status}] {r['result']}")
        print(f"         bids={r['bids']} cards={r['cards']} errors={r['errors']}")

    # Validate recording
    print("\n" + "=" * 60)
    print("VALIDATION")
    print("=" * 60)

    try:
        with open("simulations/played_games.jsonl") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        print(f"[PASS] played_games.jsonl: {len(lines)} games recorded")
        total_decisions = sum(len(g.get("decisions", [])) for g in lines)
        print(f"[PASS] total decisions: {total_decisions}")
        # Check feature dim
        for g in lines:
            for d in g.get("decisions", []):
                feat = d.get("features", [])
                if len(feat) != 72:
                    print(f"[FAIL] feature dim {len(feat)} != 72")
                    sys.exit(1)
                break
            break
        print("[PASS] feature dim = 72")
    except FileNotFoundError:
        print("[FAIL] played_games.jsonl not found")
        sys.exit(1)

    # Validate training loads
    sys.path.insert(0, ".")
    from src.recorder import load_games, games_to_training_pairs
    games = load_games("simulations/played_games.jsonl")
    pairs = games_to_training_pairs(games)
    print(f"[PASS] training loader: {len(games)} games -> {len(pairs)} pairs")

    # Summary
    ok_count = sum(1 for r in results if r["ok"])
    print(f"\n{'=' * 60}")
    print(f"RESULT: {ok_count}/5 games completed successfully")
    if ok_count == 5 and not any(r["errors"] for r in results):
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
