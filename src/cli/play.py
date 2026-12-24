"""Simple CLI to play N deals between rule-based agents."""

from __future__ import annotations

import argparse

from ..bridge_engine.auction import Auction
from ..bridge_engine.deal import Deal
from ..agents.rule_based import RuleBasedAgent


def play_deal(deal: Deal, agents: dict, verbose: bool = True) -> dict:
    # Auction phase
    auction = deal.auction
    while not auction.is_closed():
        player = auction.current_player
        hand = __import__("..bridge_engine.hand", fromlist=["Hand"]).Hand(
            deal.hands[player], player
        )
        call = agents[player].bid(auction, hand, deal)
        auction.apply(call)
        if verbose:
            print(f"{player}: {call}")

    contract, declarer = auction.result()
    if verbose:
        print(f"Contract: {contract} by {declarer}")

    # Play phase placeholder — engine supports it; full trick loop to be wired in Phase 1
    return {"contract": str(contract) if contract else None, "declarer": declarer}


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Bridge deals")
    parser.add_argument("--deals", type=int, default=5, help="number of deals")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    agents = {p: RuleBasedAgent(p) for p in ("N", "E", "S", "W")}
    for i in range(args.deals):
        print(f"\n=== Deal {i+1} ===")
        deal = Deal(dealer="N")
        play_deal(deal, agents, verbose=args.verbose)


if __name__ == "__main__":
    main()