"""Bridge contract: denomination, level, declarer, doubled status."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Denomination(IntEnum):
    CLUBS = 1
    DIAMONDS = 2
    HEARTS = 3
    SPADES = 4
    NOTRUMP = 5

    def __str__(self) -> str:
        return {1: "C", 2: "D", 3: "H", 4: "S", 5: "NT"}[self.value]


@dataclass
class Contract:
    level: int            # 1..7
    denomination: Denomination
    declarer: str         # "N", "E", "S", "W"
    doubled: bool = False
    redoubled: bool = False

    def __str__(self) -> str:
        mult = ""
        if self.redoubled:
            mult = "XX"
        elif self.doubled:
            mult = "X"
        return f"{self.level}{self.denomination}{mult} by {self.declarer}"

    @property
    def tricks_required(self) -> int:
        return 6 + self.level

    def is_partscore(self) -> bool:
        return self.level <= 2

    def is_game(self) -> bool:
        # Game thresholds: 3NT, 4H/4S, 5C/5D
        if self.denomination == Denomination.NOTRUMP:
            return self.level >= 3
        if self.denomination in (Denomination.HEARTS, Denomination.SPADES):
            return self.level >= 4
        return self.level >= 5

    def is_slam(self) -> bool:
        return self.level >= 6


__all__ = ["Denomination", "Contract"]