"""Game recording: save played deals as training data for retraining.

After each deal completes, the GameRecorder writes a JSONL record containing
every decision (bid or card play) with the full feature vector at that moment,
plus the final game outcome. These records can be loaded by the training script
to fine-tune the model on real games.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class DecisionRecord:
    """One decision point during a game."""

    phase: str  # "auction" or "play"
    player: str
    features: list[float]  # 72-dim feature vector at time of decision
    action: str  # the bid ("1C", "Pass", "X") or card ("SA", "HK")
    legal_actions: list[str]  # what was legal at that time


@dataclass
class GameRecord:
    """Complete record of one deal."""

    deal_id: int
    dealer: str
    vulnerable: dict
    hands: dict  # player -> PBN string
    decisions: list[DecisionRecord] = field(default_factory=list)
    contract: Optional[str] = None
    declarer: Optional[str] = None
    tricks_taken: int = 0
    made: bool = False
    score: int = 0
    imps: float = 0.0

    def to_dict(self) -> dict:
        return {
            "deal_id": self.deal_id,
            "dealer": self.dealer,
            "vulnerable": self.vulnerable,
            "hands": self.hands,
            "decisions": [asdict(d) for d in self.decisions],
            "contract": self.contract,
            "declarer": self.declarer,
            "tricks_taken": self.tricks_taken,
            "made": self.made,
            "score": self.score,
            "imps": self.imps,
        }


class GameRecorder:
    """Records decisions during a game and saves as JSONL training data."""

    def __init__(self, deal_id: int, dealer: str, vulnerable: dict, hands: dict):
        self.deal_id = deal_id
        self.dealer = dealer
        self.vulnerable = vulnerable
        self.hands = hands  # player -> PBN
        self.decisions: list[DecisionRecord] = []
        self.contract: Optional[str] = None
        self.declarer: Optional[str] = None
        self.tricks_taken: int = 0
        self.made: bool = False
        self.score: int = 0
        self.imps: float = 0.0

    def record_decision(
        self,
        phase: str,
        player: str,
        features: list[float],
        action: str,
        legal_actions: list[str],
    ) -> None:
        self.decisions.append(
            DecisionRecord(
                phase=phase,
                player=player,
                features=features,
                action=action,
                legal_actions=legal_actions,
            )
        )

    def set_result(
        self,
        contract: str,
        declarer: str,
        tricks_taken: int,
        made: bool,
        score: int,
        imps: float,
    ) -> None:
        self.contract = contract
        self.declarer = declarer
        self.tricks_taken = tricks_taken
        self.made = made
        self.score = score
        self.imps = imps

    def to_record(self) -> GameRecord:
        return GameRecord(
            deal_id=self.deal_id,
            dealer=self.dealer,
            vulnerable=self.vulnerable,
            hands=self.hands,
            decisions=self.decisions,
            contract=self.contract,
            declarer=self.declarer,
            tricks_taken=self.tricks_taken,
            made=self.made,
            score=self.score,
            imps=self.imps,
        )

    def save(self, path: str) -> None:
        """Append this game's record as one JSONL line."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.to_record().to_dict()) + "\n")


def load_games(path: str) -> list[dict]:
    """Load all game records from a JSONL file."""
    games: list[dict] = []
    if not os.path.exists(path):
        return games
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                games.append(json.loads(line))
    return games


def games_to_training_pairs(games: list[dict]) -> list[tuple[list[float], float]]:
    """Convert game records into (feature_vector, imps) training pairs.

    Every decision in a game shares the same outcome (the final IMPs for the
    declaring side), so we pair each decision's feature vector with that outcome.
    """
    pairs: list[tuple[list[float], float]] = []
    for game in games:
        imps = float(game.get("imps", 0.0))
        for decision in game.get("decisions", []):
            features = decision.get("features", [])
            if features:
                pairs.append((features, imps))
    return pairs


__all__ = [
    "DecisionRecord",
    "GameRecord",
    "GameRecorder",
    "load_games",
    "games_to_training_pairs",
]