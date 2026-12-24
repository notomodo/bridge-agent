"""A bridge deal: hands, dealer, vulnerability, contract, play result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .auction import Auction
from .cards import deal_hands
from .contract import Contract
from .hand import Hand
from .play import Play
from .scoring import score_board


@dataclass
class Deal:
    dealer: str = "N"
    vulnerable: dict[str, bool] = field(default_factory=lambda: {"NS": False, "EW": False})
    hands: dict[str, list] = field(default_factory=dict)  # player -> list of Card
    auction: Optional[Auction] = None
    contract: Optional[Contract] = None
    play: Optional[Play] = None
    tricks_taken: int = 0
    score: int = 0
    imps: int = 0

    def __post_init__(self) -> None:
        if not self.hands:
            self.hands = deal_hands()
        self.auction = Auction(dealer=self.dealer)

    @property
    def declarer_vulnerable(self) -> bool:
        if self.contract is None:
            return False
        side = "NS" if self.contract.declarer in ("N", "S") else "EW"
        return self.vulnerable.get(side, False)

    def result_imps(self, opponent_score: int = 0) -> int:
        from .scoring import imps_from_score_diff
        return imps_from_score_diff(self.score - opponent_score)


__all__ = ["Deal"]