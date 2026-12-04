"""Shared cap rules for the NFL head coach environment."""

from __future__ import annotations

from typing import Any, Dict


# Extension / veteran acquisition market price (cap hit $M) by talent tier.
EXT_MARKET = {"elite": 28.0, "star": 14.0}
EXT_BASE_FRACTION = 0.55

# Acquisition push levels -> worst tier they can land.
PUSH_TIER = {"elite_push": "elite", "star_push": "star"}

# Trades roll on at most this many requested target positions each offseason.
TRADE_MAX_TARGETS = 2


def extension_market_hit(star: Dict[str, Any]) -> float:
    """Market cap hit ($M) to re-sign this star, by tier."""
    return round(EXT_MARKET.get(str(star.get("talent_tier")), EXT_MARKET["star"]), 1)


def acq_reserve(push: Any, n_targets: int = 1) -> float:
    """Worst-case cap ($M) reserved for an acquisition push."""
    tier = PUSH_TIER.get(str(push))
    if not tier:
        return 0.0
    return EXT_MARKET[tier] * max(0, int(n_targets))
