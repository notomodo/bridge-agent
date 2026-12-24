"""Bridge auction: calls, legality, termination."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


class CallType(IntEnum):
    PASS = 0
    DOUBLE = 1
    REDOUBLE = 2
    BID = 3


@dataclass(frozen=True)
class Call:
    call_type: CallType
    level: Optional[int] = None       # for bids
    denomination: Optional[int] = None  # for bids (1=C .. 5=NT)
    player: Optional[str] = None

    def __str__(self) -> str:
        if self.call_type == CallType.PASS:
            return "Pass"
        if self.call_type == CallType.DOUBLE:
            return "X"
        if self.call_type == CallType.REDOUBLE:
            return "XX"
        names = {1: "C", 2: "D", 3: "H", 4: "S", 5: "NT"}
        return f"{self.level}{names[self.denomination]}"

    def is_bid(self) -> bool:
        return self.call_type == CallType.BID

    def __lt__(self, other: "Call") -> bool:
        # Bid ordering: higher level wins; same level: C < D < H < S < NT
        if not self.is_bid() or not other.is_bid():
            return NotImplemented
        if self.level != other.level:
            return self.level < other.level
        return self.denomination < other.denomination


@dataclass
class Auction:
    players: tuple[str, ...] = ("N", "E", "S", "W")
    dealer: str = "N"
    calls: list[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._start_idx = self.players.index(self.dealer)

    @property
    def current_player(self) -> str:
        return self.players[(self._start_idx + len(self.calls)) % 4]

    def last_bid(self) -> Optional[Call]:
        for c in reversed(self.calls):
            if c.is_bid():
                return c
        return None

    def last_non_pass(self) -> Optional[Call]:
        for c in reversed(self.calls):
            if c.call_type != CallType.PASS:
                return c
        return None

    def is_legal(self, call: Call) -> bool:
        """Basic legality: bids must increase; double only after opponent bid;
        redouble only after double; passes always legal."""
        if call.call_type == CallType.PASS:
            return True
        if call.call_type == CallType.BID:
            prev = self.last_bid()
            if prev is None:
                return True
            return call > prev
        if call.call_type == CallType.DOUBLE:
            prev = self.last_bid()
            if prev is None:
                return False
            # Must be an opponent's bid (not partner's)
            return prev.player is not None and prev.player != call.player
        if call.call_type == CallType.REDOUBLE:
            prev = self.last_non_pass()
            return prev is not None and prev.call_type == CallType.DOUBLE
        return False

    def is_closed(self) -> bool:
        """Auction ends after 3 passes following a bid, or 4 passes total."""
        if len(self.calls) >= 4 and all(c.call_type == CallType.PASS for c in self.calls):
            return True
        if self.last_bid() is None:
            return False
        # Count passes since last non-pass call
        passes = 0
        for c in reversed(self.calls):
            if c.call_type == CallType.PASS:
                passes += 1
            else:
                break
        return passes >= 3

    def apply(self, call: Call) -> None:
        if not self.is_legal(call):
            raise ValueError(f"Illegal call {call} in auction state {self.calls}")
        call = Call(call.call_type, call.level, call.denomination, self.current_player)
        self.calls.append(call)

    def result(self) -> tuple[Optional[Contract], str]:
        """Return (contract, declarer) or (None, 'passed out')."""
        if not self.calls or all(c.call_type == CallType.PASS for c in self.calls):
            return None, "passed out"
        bid = self.last_bid()
        assert bid is not None and bid.level and bid.denomination
        # Declarer = first player of the winning partnership to bid this denomination
        # Find the partnership of the last (highest) bidder
        last_player = bid.player
        partnership = "NS" if last_player in ("N", "S") else "EW"
        declarer = last_player
        # Search backwards for the first bid of this denomination by the same partnership
        for c in reversed(self.calls):
            if c.is_bid() and c.denomination == bid.denomination:
                if (c.player in ("N", "S") and partnership == "NS") or \
                   (c.player in ("E", "W") and partnership == "EW"):
                    declarer = c.player
                    break
        from .contract import Contract, Denomination

        return (
            Contract(bid.level, Denomination(bid.denomination), declarer),
            declarer,
        )


__all__ = ["Call", "CallType", "Auction"]