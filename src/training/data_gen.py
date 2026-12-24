"""Self-play data generation: simulate boards and record (state, action, outcome)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Optional

from ..bridge_engine.auction import Call
from ..bridge_engine.cards import Card
from ..bridge_engine.deal import Deal
from ..bridge_engine.hand import Hand
from ..bridge_engine.scoring import score_board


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


def generate_self_play_data(num_deals: int, seed: int = 42, out_path: Optional[str] = None) -> list[DecisionRecord]:
    """Placeholder: simulate num_deals deals between rule-based agents.

    Phase 4 implements the full self-play loop with neural agents and curriculum.
    """
    import random

    random.seed(seed)
    records: list[DecisionRecord] = []

    for i in range(num_deals):
        deal = Deal(dealer="N", vulnerable={"NS": i % 2 == 0, "EW": i % 2 == 1})
        # Minimal record: contract result → IMPs
        contract, declarer = deal.auction.result()
        if contract is not None:
            tricks_taken = 6 + contract.level  # placeholder: assume made
            score = score_board(contract, tricks_taken, deal.declarer_vulnerable, False, False)
            from ..bridge_engine.scoring import imps_from_score_diff
            records.append(
                DecisionRecord(
                    board_id=i,
                    phase="auction",
                    player=declarer,
                    context_json="{}",
                    action_json=str(contract),
                    reward_imps=float(imps_from_score_diff(score)),
                    contract_made=True,
                    tricks_taken=tricks_taken,
                )
            )

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(asdict(r)) + "\n")

    return records


__all__ = ["DecisionRecord", "generate_self_play_data"]