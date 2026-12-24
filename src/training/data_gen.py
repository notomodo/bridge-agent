"""Self-play data generation: simulate boards and record (state, action, outcome).

Phase 4 implements the full self-play loop with neural agents and curriculum.
This module provides a usable placeholder that generates random deals between
rule-based agents and records minimal outcomes, plus a CLI entry point:

    python -m src.training.data_gen --num-deals 500 --out simulations/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from typing import Optional

from ..bridge_engine.auction import Call, CallType
from ..bridge_engine.cards import Card, Suit, hcp, hand_to_pbn
from ..bridge_engine.deal import Deal
from ..bridge_engine.hand import Hand
from ..bridge_engine.scoring import imps_from_score_diff, score_board


@dataclass
class DecisionRecord:
    """One decision point: context, action taken, and final outcome."""

    board_id: int
    phase: str  # "auction" or "play"
    player: str
    context_json: str        # JSON-serialized observation
    action_json: str         # JSON-serialized action
    reward_imps: float       # outcome in IMPs for this side
    contract_made: bool
    tricks_taken: int


def simulate_board(board_id: int, dealer: str, vulnerable: dict[str, bool]) -> list[DecisionRecord]:
    """Play one deal between rule-based agents and record the result."""
    from ..agents.rule_based import RuleBasedAgent

    deal = Deal(dealer=dealer, vulnerable=vulnerable)
    agents = {p: RuleBasedAgent(p) for p in ("N", "E", "S", "W")}

    # --- Auction ---
    auction = deal.auction
    max_calls = 40  # safety cap against non-terminating auctions
    calls_made = 0
    while not auction.is_closed() and calls_made < max_calls:
        player = auction.current_player
        hand = Hand(deal.hands[player], player)
        call = agents[player].bid(auction, hand, deal)
        auction.apply(call)
        calls_made += 1

    contract, declarer = auction.result()

    context = {
        "dealer": dealer,
        "vulnerable_NS": vulnerable["NS"],
        "vulnerable_EW": vulnerable["EW"],
        "hands_pbn": {p: hand_to_pbn(deal.hands[p]) for p in ("N", "E", "S", "W")},
    }

    records: list[DecisionRecord] = []
    if contract is None:
        # Passed out: record a single "auction" decision with zero reward
        records.append(
            DecisionRecord(
                board_id=board_id,
                phase="auction",
                player=dealer,
                context_json=json.dumps(context),
                action_json="passed_out",
                reward_imps=0.0,
                contract_made=False,
                tricks_taken=0,
            )
        )
    else:
        tricks_taken = 6 + contract.level  # placeholder: rule-based assumes made
        score = score_board(
            contract, tricks_taken, deal.declarer_vulnerable, contract.doubled, contract.redoubled
        )
        reward = float(imps_from_score_diff(score))
        context.update(
            {
                "contract_level": contract.level,
                "denomination": str(contract.denomination),
                "declarer": declarer,
                "doubled": contract.doubled,
                "vulnerable": deal.declarer_vulnerable,
            }
        )
        decl_hand = Hand(deal.hands[declarer], declarer)
        context["hcp"] = decl_hand.hcp
        context["shape"] = decl_hand.shape

        records.append(
            DecisionRecord(
                board_id=board_id,
                phase="auction",
                player=declarer,
                context_json=json.dumps(context),
                action_json=str(contract),
                reward_imps=reward,
                contract_made=True,
                tricks_taken=tricks_taken,
            )
        )

    return records


def generate_self_play_data(
    num_deals: int,
    seed: int = 42,
    out_path: Optional[str] = None,
) -> list[DecisionRecord]:
    """Simulate num_deals deals between rule-based agents."""
    random.seed(seed)
    records: list[DecisionRecord] = []

    dealers = ["N", "E", "S", "W"]
    vuln_patterns = [
        {"NS": False, "EW": False},
        {"NS": True, "EW": False},
        {"NS": False, "EW": True},
        {"NS": True, "EW": True},
    ]

    for i in range(num_deals):
        dealer = dealers[i % 4]
        vuln = vuln_patterns[i % 4]
        records.extend(simulate_board(i, dealer, vuln))
        if (i + 1) % 50 == 0:
            print(f"  ... simulated {i + 1}/{num_deals} deals", flush=True)

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(asdict(r)) + "\n")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate self-play Bridge data")
    parser.add_argument("--num-deals", type=int, default=500, help="number of deals")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--out",
        default="simulations/train.jsonl",
        help="output JSONL path",
    )
    args = parser.parse_args()

    records = generate_self_play_data(args.num_deals, args.seed, args.out)
    print(f"Generated {len(records)} records from {args.num_deals} deals -> {args.out}")


if __name__ == "__main__":
    main()