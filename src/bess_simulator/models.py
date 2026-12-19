"""Domain models of the data-center microgrid with a BESS.
Sign convention (everywhere in the project):
    battery power   P_bat > 0  -> discharging (energy goes to the microgrid)
                    P_bat < 0  -> charging    (energy taken from the microgrid)
    grid power      P_grid > 0 -> import from the public grid
    power balance   P_grid = P_load - P_bat
Units: kW, kWh, SoC and SoH as fractions in [0, 1], time in minutes/hours.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class UnitStatus(Enum):
    """Operating state of a battery unit."""

    IDLE = "idle"
    CHARGING = "charging"
    DISCHARGING = "discharging"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class BatteryParams:
    """Static (nameplate) parameters of one battery unit."""

    name: str
    capacity_kwh: float          # nominal energy capacity
    max_charge_kw: float         # max charging power (positive number)
    max_discharge_kw: float      # max discharging power (positive number)
    eff_charge: float = 0.95     # charging efficiency, (0, 1]
    eff_discharge: float = 0.95  # discharging efficiency, (0, 1]
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    soh: float = 1.0             # state of health, scales usable capacity
    ramp_kw_per_min: float = float("inf")  # allowed rate of power change

    def __post_init__(self) -> None:
        if self.capacity_kwh <= 0:
            raise ValueError(f"{self.name}: capacity_kwh must be > 0")
        if self.max_charge_kw < 0 or self.max_discharge_kw < 0:
            raise ValueError(f"{self.name}: max powers must be >= 0")
        for label, eff in (("eff_charge", self.eff_charge),
                           ("eff_discharge", self.eff_discharge)):
            if not 0 < eff <= 1:
                raise ValueError(f"{self.name}: {label} must be in (0, 1]")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError(f"{self.name}: need 0 <= soc_min < soc_max <= 1")
        if not self.soc_min <= self.soc_init <= self.soc_max:
            raise ValueError(f"{self.name}: soc_init outside [soc_min, soc_max]")
        if not 0 < self.soh <= 1:
            raise ValueError(f"{self.name}: soh must be in (0, 1]")
        if self.ramp_kw_per_min <= 0:
            raise ValueError(f"{self.name}: ramp_kw_per_min must be > 0")

    @property
    def usable_capacity_kwh(self) -> float:
        """Capacity corrected for ageing (nominal capacity x SoH)."""
        return self.capacity_kwh * self.soh


@dataclass
class BatteryUnit:
    """A battery unit: static parameters plus mutable runtime state."""

    params: BatteryParams
    soc: float = field(init=False)
    power_kw: float = field(default=0.0, init=False)  # last realised power
    status: UnitStatus = field(default=UnitStatus.IDLE, init=False)
    derate_charge_kw: float | None = field(default=None, init=False)
    derate_discharge_kw: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.soc = self.params.soc_init

    @property
    def name(self) -> str:
        return self.params.name

    @property
    def available(self) -> bool:
        return self.status is not UnitStatus.UNAVAILABLE

    @property
    def stored_energy_kwh(self) -> float:
        return self.soc * self.params.usable_capacity_kwh

    def set_unavailable(self, unavailable: bool = True) -> None:
        if unavailable:
            self.status = UnitStatus.UNAVAILABLE
            self.power_kw = 0.0
        else:
            self.status = UnitStatus.IDLE

    def limit_power(self, charge_kw: float | None = None,
                    discharge_kw: float | None = None) -> None:
        """Temporarily cap the max powers (None removes the cap)."""
        self.derate_charge_kw = charge_kw
        self.derate_discharge_kw = discharge_kw

    def max_discharge_now_kw(self, dt_h: float) -> float:
        """Max discharge power limited by rating and by energy above SoC_min."""
        if not self.available:
            return 0.0
        p = self.params
        rating = p.max_discharge_kw
        if self.derate_discharge_kw is not None:
            rating = min(rating, self.derate_discharge_kw)
        energy = max(self.soc - p.soc_min, 0.0) * p.usable_capacity_kwh
        return min(rating, energy * p.eff_discharge / dt_h)

    def max_charge_now_kw(self, dt_h: float) -> float:
        """Max charge power (positive) limited by rating and by room to SoC_max."""
        if not self.available:
            return 0.0
        p = self.params
        rating = p.max_charge_kw
        if self.derate_charge_kw is not None:
            rating = min(rating, self.derate_charge_kw)
        room = max(p.soc_max - self.soc, 0.0) * p.usable_capacity_kwh
        return min(rating, room / (p.eff_charge * dt_h))

    def power_limits_kw(self, dt_h: float) -> tuple[float, float]:
        """Feasible (p_min, p_max) for the next step, p_min <= 0 <= p_max.

        Combines power rating, SoC window and ramp-rate limit relative to the
        power realised in the previous step. An unavailable unit is (0, 0).
        """
        if not self.available:
            return 0.0, 0.0
        phys_lo = -self.max_charge_now_kw(dt_h)
        phys_hi = self.max_discharge_now_kw(dt_h)
        max_delta = self.params.ramp_kw_per_min * dt_h * 60.0
        lo = min(max(self.power_kw - max_delta, phys_lo), phys_hi)
        hi = min(max(self.power_kw + max_delta, phys_lo), phys_hi)
        return lo, hi


@dataclass(frozen=True)
class GridConnection:
    """Point of common coupling with the public grid."""

    max_import_kw: float                 # peak-shaving limit
    setpoint_kw: float | None = None     # desired exchange power (None = off)

    def __post_init__(self) -> None:
        if self.max_import_kw <= 0:
            raise ValueError("max_import_kw must be > 0")
        if self.setpoint_kw is not None and self.setpoint_kw > self.max_import_kw:
            raise ValueError("setpoint_kw must not exceed max_import_kw")


@dataclass
class Microgrid:
    """Complete system: battery units + grid connection + time step."""

    units: list[BatteryUnit]
    grid: GridConnection
    step_minutes: float = 5.0

    def __post_init__(self) -> None:
        if len(self.units) < 3:
            raise ValueError("BESS needs at least three battery units")
        names = [u.name for u in self.units]
        if len(set(names)) != len(names):
            raise ValueError("battery unit names must be unique")
        if self.step_minutes <= 0:
            raise ValueError("step_minutes must be > 0")

    @property
    def dt_h(self) -> float:
        return self.step_minutes / 60.0

    @property
    def total_capacity_kwh(self) -> float:
        return sum(u.params.usable_capacity_kwh for u in self.units)

    def power_limits_kw(self) -> tuple[float, float]:
        """Aggregate feasible (p_min, p_max) of the whole BESS for the next step."""
        lims = [u.power_limits_kw(self.dt_h) for u in self.units]
        return sum(l[0] for l in lims), sum(l[1] for l in lims)

    @property
    def mean_soc(self) -> float:
        """Capacity-weighted mean SoC of the available units."""
        units = [u for u in self.units if u.available]
        cap = sum(u.params.usable_capacity_kwh for u in units)
        if cap == 0:
            return 0.0
        return sum(u.stored_energy_kwh for u in units) / cap
    