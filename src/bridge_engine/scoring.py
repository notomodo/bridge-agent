"""Bridge scoring: rubber, duplicate, IMPs, matchpoints."""

from __future__ import annotations

from .contract import Contract, Denomination


def tricks_needed(contract: Contract) -> int:
    return 6 + contract.level


def partscore_bonus() -> int:
    return 50


def trick_score(contract: Contract, overtricks: int, doubled: bool, redoubled: bool, vulnerable: bool) -> int:
    """Points for tricks made (excl. bonuses)."""
    if contract.denomination == Denomination.NOTRUMP:
        base = 40 + 30 * (contract.level - 1)
    elif contract.denomination in (Denomination.HEARTS, Denomination.SPADES):
        base = 30 * contract.level
    else:  # minors
        base = 20 * contract.level

    mult = 1
    if redoubled:
        mult = 4
    elif doubled:
        mult = 2

    return base * mult + overtricks * overtrick_value(contract, doubled, redoubled, vulnerable) * mult


def overtrick_value(contract: Contract, doubled: bool, redoubled: bool, vulnerable: bool) -> int:
    if redoubled:
        return 200 if vulnerable else 100
    if doubled:
        return 100 if vulnerable else 50
    if contract.denomination == Denomination.NOTRUMP:
        return 30
    if contract.denomination in (Denomination.HEARTS, Denomination.SPADES):
        return 30
    return 20


def undertrick_penalty(undertricks: int, doubled: bool, redoubled: bool, vulnerable: bool) -> int:
    """Penalty points (positive number, subtracted from declaring side)."""
    if not doubled and not redoubled:
        return 50 * undertricks if vulnerable else (100 if undertricks == 1 else 100 + 200 * (undertricks - 1))
    if redoubled:
        return 400 * undertricks if vulnerable else (200 if undertricks == 1 else 200 + 300 * (undertricks - 1))
    # doubled
    if vulnerable:
        return 300 if undertricks == 1 else 500 if undertricks == 2 else 800 + 300 * (undertricks - 3)
    else:
        return 100 if undertricks == 1 else 300 if undertricks == 2 else 500 if undertricks == 3 else 800 + 300 * (undertricks - 4)


def game_bonus(vulnerable: bool) -> int:
    return 500 if vulnerable else 300


def slam_bonus(contract: Contract, vulnerable: bool) -> int:
    if contract.level == 6:
        return 750 if vulnerable else 500
    if contract.level == 7:
        return 1500 if vulnerable else 1000
    return 0


def double_bonus(doubled: bool, redoubled: bool) -> int:
    if redoubled:
        return 100
    if doubled:
        return 50
    return 0


def score_board(contract: Contract | None, tricks_taken: int, vulnerable_declaring: bool, doubled: bool, redoubled: bool) -> int:
    """Total score for the declaring side. Positive = good for declarer."""
    if contract is None:
        return 0  # passed out

    needed = tricks_needed(contract)
    if tricks_taken >= needed:
        overtricks = tricks_taken - needed
        total = trick_score(contract, overtricks, doubled, redoubled, vulnerable_declaring)
        total += double_bonus(doubled, redoubled)
        if contract.is_game():
            total += game_bonus(vulnerable_declaring)
        else:
            total += partscore_bonus()
        total += slam_bonus(contract, vulnerable_declaring)
        return total
    else:
        undertricks = needed - tricks_taken
        return -undertrick_penalty(undertricks, doubled, redoubled, vulnerable_declaring)


def imps_from_score_diff(score_diff: int) -> int:
    """Convert a score difference to IMPs (WBF scale)."""
    scale = [
        (0, 10, 0),
        (20, 40, 1),
        (50, 80, 2),
        (90, 120, 3),
        (130, 160, 4),
        (170, 210, 5),
        (220, 260, 6),
        (270, 320, 7),
        (330, 380, 8),
        (390, 460, 9),
        (470, 540, 10),
        (550, 650, 11),
        (660, 770, 12),
        (780, 900, 13),
        (910, 1100, 14),
        (1110, 1350, 15),
        (1360, 1650, 16),
        (1660, 1950, 17),
        (1960, 2300, 18),
        (2310, 2700, 19),
        (2710, 3150, 20),
        (3160, 3650, 21),
        (3660, 4250, 22),
        (4260, 4950, 23),
        (4960, 5750, 24),
        (5760, 6650, 25),
        (6660, 7650, 26),
        (7660, 8750, 27),
        (8760, 9950, 28),
        (9960, 11250, 29),
        (11260, 12650, 30),
        (12660, 14250, 31),
        (14260, 15950, 32),
        (15960, 17850, 33),
        (17860, 19950, 34),
        (19960, 22350, 35),
        (22360, 24950, 36),
        (24960, 27750, 37),
        (27760, 30950, 38),
        (30960, 34650, 39),
        (34660, 38750, 40),
        (38760, 43350, 41),
        (43360, 48450, 42),
        (48460, 54150, 43),
        (54160, 60450, 44),
        (60460, 67550, 45),
        (67560, 75650, 46),
        (75660, 84750, 47),
        (84760, 94850, 48),
        (94860, 106150, 49),
        (106160, 118750, 50),
        (118760, 132950, 51),
        (132960, 148850, 52),
        (148860, 166550, 53),
        (166560, 186450, 54),
        (186460, 208650, 55),
        (208660, 233650, 56),
        (233660, 261550, 57),
        (261560, 292850, 58),
        (292860, 327750, 59),
        (327760, 366550, 60),
        (366560, 409750, 61),
        (409760, 458150, 62),
        (458160, 512350, 63),
        (512360, 572750, 64),
        (572760, 640750, 65),
        (640760, 716650, 66),
        (716660, 801550, 67),
        (801560, 896350, 68),
        (896360, 1003050, 69),
        (1003060, 1121950, 70),
        (1121960, 1254850, 71),
        (1254860, 1403750, 72),
        (1403760, 1570350, 73),
        (1570360, 1756650, 74),
        (1756660, 1964850, 75),
        (1964860, 2197650, 76),
        (2197660, 2457650, 77),
        (2457660, 2748250, 78),
        (2748260, 3073050, 79),
        (3073060, 3436650, 80),
        (3436660, 3843050, 81),
        (3843060, 4297650, 82),
        (4297660, 4805850, 83),
        (4805860, 5374050, 84),
        (5374060, 6009350, 85),
        (6009360, 6719250, 86),
        (6719260, 7513350, 87),
        (7513360, 8401350, 88),
        (8401360, 9394350, 89),
        (9394360, 10504450, 90),
        (10504460, 11744550, 91),
        (11744560, 13129550, 92),
        (13129560, 14677550, 93),
        (14677560, 16408450, 94),
        (16408460, 18342850, 95),
        (18342860, 20503950, 96),
        (20503960, 22918750, 97),
        (22918760, 25617750, 98),
        (25617760, 28634250, 99),
        (28634260, 32007450, 100),
    ]
    abs_score = abs(score_diff)
    for lo, hi, imp in scale:
        if lo <= abs_score <= hi:
            return imp
    return 100  # beyond table


__all__ = [
    "tricks_needed",
    "trick_score",
    "partscore_bonus",
    "overtrick_value",
    "undertrick_penalty",
    "game_bonus",
    "slam_bonus",
    "double_bonus",
    "score_board",
    "imps_from_score_diff",
]
