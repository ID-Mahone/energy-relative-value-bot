"""Pure, side-effect-free trading rules shared by backtest and live engine.

Both ``src/research/compare_subsystems.simulate_trades`` and
``src/execution/hourly_job`` call these functions, so entry direction, exit
precedence and candidate priority cannot drift apart between research and
production.

Exit precedence per bar (first match wins):
    1. REVERSAL    BUY_PAIR: Z >= -z_exit      SELL_PAIR: Z <= z_exit
    2. HARD_STOP   BUY_PAIR: Z <= -z_stop      SELL_PAIR: Z >= z_stop
    3. DECAY_STOP  holding >= T_decay  and  |Z(t)| >= γ · |Z_entry|
    4. TIME_STOP   holding >= max_holding_hours
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Direction(StrEnum):
    """Pair trade direction on the price ratio A/B."""

    BUY_PAIR = "BUY_PAIR"    # long A / short B, entered at Z <= -z_entry
    SELL_PAIR = "SELL_PAIR"  # short A / long B, entered at Z >= +z_entry


class ExitReason(StrEnum):
    """Why a position was closed."""

    REVERSAL = "REVERSAL"
    HARD_STOP = "HARD_STOP"
    DECAY_STOP = "DECAY_STOP"
    TIME_STOP = "TIME_STOP"
    END_OF_DATA = "END_OF_DATA"


@dataclass(frozen=True, slots=True)
class ExitRuleParams:
    """Parameters of the exit rule set.

    Attributes:
        z_exit: Reversion target |Z| on the entry side.
        hard_stop_z: Adverse |Z| that forces an immediate exit.
        max_holding_hours: Wall-clock time stop.
        decay_hours: T_decay in wall-clock hours; ``None`` disables the decay stop.
        decay_gamma: Retention factor γ; ``None`` disables the decay stop.
    """

    z_exit: float
    hard_stop_z: float
    max_holding_hours: float
    decay_hours: float | None = None
    decay_gamma: float | None = None

    def __post_init__(self) -> None:
        if (self.decay_hours is None) != (self.decay_gamma is None):
            raise ValueError("decay_hours and decay_gamma must be set together (or both None).")
        if self.decay_gamma is not None and self.decay_gamma <= 0:
            raise ValueError(f"decay_gamma must be > 0, got {self.decay_gamma}.")
        if self.decay_hours is not None and self.decay_hours <= 0:
            raise ValueError(f"decay_hours must be > 0, got {self.decay_hours}.")

    @property
    def decay_enabled(self) -> bool:
        """True if the dynamic decay stop is active."""
        return self.decay_hours is not None and self.decay_gamma is not None


def entry_direction(z: float, z_entry: float, *, max_entry_abs_z: float | None = None) -> Direction | None:
    """Map a z-score to an entry direction.

    Args:
        z: Current ratio z-score.
        z_entry: Absolute entry threshold.
        max_entry_abs_z: If set, no entry is allowed at |Z| >= this value
            (live ``HARD_STOP_RISK`` guard: an entry beyond the hard stop would
            be stopped out on the next bar).

    Returns:
        ``Direction`` or ``None`` if no entry is signalled.
    """
    if z != z:  # NaN
        return None
    if max_entry_abs_z is not None and abs(z) >= max_entry_abs_z:
        return None
    if z <= -z_entry:
        return Direction.BUY_PAIR
    if z >= z_entry:
        return Direction.SELL_PAIR
    return None


def decay_threshold(entry_z: float, gamma: float) -> float:
    """Z_threshold = γ · |Z_entry| used by the decay stop."""
    return gamma * abs(entry_z)


def evaluate_exit(
    direction: Direction | str,
    z: float,
    entry_z: float,
    holding_hours: float,
    params: ExitRuleParams,
) -> ExitReason | None:
    """Evaluate the exit rule set for an open position (see module docstring).

    Returns:
        The first matching :class:`ExitReason`, or ``None`` to keep holding.
    """
    if direction == Direction.BUY_PAIR:
        if z >= -params.z_exit:
            return ExitReason.REVERSAL
        if z <= -params.hard_stop_z:
            return ExitReason.HARD_STOP
    elif direction == Direction.SELL_PAIR:
        if z <= params.z_exit:
            return ExitReason.REVERSAL
        if z >= params.hard_stop_z:
            return ExitReason.HARD_STOP
    else:
        raise ValueError(f"Unknown direction: {direction!r}")

    if (
        params.decay_hours is not None
        and params.decay_gamma is not None
        and holding_hours >= params.decay_hours
        and abs(z) >= decay_threshold(entry_z, params.decay_gamma)
    ):
        return ExitReason.DECAY_STOP

    if holding_hours >= params.max_holding_hours:
        return ExitReason.TIME_STOP
    return None


def rank_entry_candidates(candidates: Iterable[tuple[str, float]]) -> list[tuple[str, float]]:
    """Sort ``(pair_id, z)`` candidates by |Z| descending (stable for ties).

    Scarce portfolio slots are allocated strictly in this order.
    """
    return sorted(candidates, key=lambda item: abs(item[1]), reverse=True)
