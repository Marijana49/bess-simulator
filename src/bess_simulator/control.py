from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .models import GridConnection


class Mode(Enum):
    PEAK_SHAVING = "peak_shaving"
    SETPOINT = "setpoint"
    SMOOTHING = "smoothing"
    CHARGING = "charging"
    IDLE = "idle"


@dataclass(frozen=True)
class ControlSettings:
    smoothing_step_kw: float = 150.0    # max allowed change of grid power per step
    charge_threshold: float = 0.80      # charge only while load < this x import limit
    charge_soc_target: float = 0.80     # stop charging above this mean SoC

    def __post_init__(self) -> None:
        if self.smoothing_step_kw <= 0:
            raise ValueError("smoothing_step_kw must be > 0")
        if not 0 < self.charge_threshold <= 1:
            raise ValueError("charge_threshold must be in (0, 1]")
        if not 0 < self.charge_soc_target <= 1:
            raise ValueError("charge_soc_target must be in (0, 1]")


@dataclass(frozen=True)
class Decision:
    p_ref_kw: float          # total BESS reference after applying system limits
    p_requested_kw: float    # what the rule asked for, before limits
    mode: Mode

    @property
    def limited(self) -> bool:
        """True when BESS limits (power / SoC / ramp) reduced the request."""
        return abs(self.p_ref_kw - self.p_requested_kw) > 1e-9


class RuleBasedController:
    """Stateless: everything it needs is passed in, so it is easy to test."""

    def __init__(self, grid: GridConnection, settings: ControlSettings | None = None):
        self.grid = grid
        self.settings = settings or ControlSettings()

    def decide(
        self,
        load_kw: float,
        prev_grid_kw: float | None,
        mean_soc: float,
        bess_limits_kw: tuple[float, float],
    ) -> Decision:
        """Total BESS reference for this step.

        prev_grid_kw    grid power realised in the previous step (None at step 0)
        mean_soc        mean SoC of the available units
        bess_limits_kw  aggregate feasible (p_min, p_max) of the BESS
        """
        s, g = self.settings, self.grid
        mode, request = Mode.IDLE, 0.0

        if load_kw > g.max_import_kw:                                   # 1
            mode, request = Mode.PEAK_SHAVING, load_kw - g.max_import_kw
        elif g.setpoint_kw is not None:                                 # 2
            mode, request = Mode.SETPOINT, load_kw - g.setpoint_kw
        elif prev_grid_kw is not None and abs(load_kw - prev_grid_kw) > s.smoothing_step_kw:  # 3
            lo, hi = prev_grid_kw - s.smoothing_step_kw, prev_grid_kw + s.smoothing_step_kw
            target_grid = min(max(load_kw, lo), hi)
            mode, request = Mode.SMOOTHING, load_kw - target_grid
        elif load_kw < s.charge_threshold * g.max_import_kw and mean_soc < s.charge_soc_target:  # 4
            mode = Mode.CHARGING
            request = -(s.charge_threshold * g.max_import_kw - load_kw)

        p_min, p_max = bess_limits_kw
        p_ref = min(max(request, p_min), p_max)
        return Decision(p_ref_kw=p_ref, p_requested_kw=request, mode=mode)
    