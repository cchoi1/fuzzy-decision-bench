"""Random-draw helpers for nfl_head_coach offseason samplers."""

from __future__ import annotations

import hashlib
import random
from typing import Optional, Sequence


def clamp01(value: float) -> float:
    """Clamp a scalar to [0, 1]."""
    return max(0.0, min(1.0, value))


def roll_tier(r: float, p_elite: float, p_star: float) -> Optional[str]:
    """Roll an elite/star/none outcome from two tier probabilities."""
    p_elite = clamp01(p_elite)
    p_star = clamp01(p_star)
    if r < p_elite:
        return "elite"
    if r < p_elite + p_star:
        return "star"
    return None


def roll_weighted(r: float, labels: Sequence[str], probs: Sequence[float], default: str) -> str:
    """Sample a categorical label from normalized cumulative probabilities."""
    cum = 0.0
    for label, prob in zip(labels, probs):
        cum += max(0.0, prob)
        if r < cum:
            return label
    return default


def make_rng_stream(seed: object, season_index: int, stream_name: str, persona: str = "") -> random.Random:
    """Create a deterministic RNG substream keyed by seed, season, and purpose."""
    material = f"nfl_head_coach|{seed!r}|{persona}|{season_index}|{stream_name}".encode("utf-8")
    digest = hashlib.blake2b(material, digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "big"))
