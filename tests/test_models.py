import pytest

from bess_simulator.models import (
    BatteryParams, BatteryUnit, GridConnection, Microgrid, UnitStatus,
)

DT_H = 5 / 60


def make_unit(name="B1", **kw):
    base = dict(name=name, capacity_kwh=1000, max_charge_kw=500,
                max_discharge_kw=500)
    base.update(kw)
    return BatteryUnit(BatteryParams(**base))


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        BatteryParams("x", 100, 50, 50, soc_min=0.9, soc_max=0.1)
    with pytest.raises(ValueError):
        BatteryParams("x", 100, 50, 50, soc_init=0.95)
    with pytest.raises(ValueError):
        BatteryParams("x", 100, 50, 50, eff_charge=1.2)


def test_soh_scales_usable_capacity():
    u = make_unit(soh=0.8)
    assert u.params.usable_capacity_kwh == 800
    assert u.stored_energy_kwh == pytest.approx(400)


def test_limits_at_rating():
    assert make_unit().power_limits_kw(DT_H) == (-500, 500)


def test_discharge_limited_by_soc_min():
    u = make_unit(soc_init=0.10)  # at soc_min
    assert u.power_limits_kw(DT_H)[1] == 0.0
    u.soc = 0.1 + 10 / 1000       # 10 kWh above soc_min
    assert u.max_discharge_now_kw(DT_H) == pytest.approx(10 * 0.95 / DT_H)


def test_charge_limited_by_soc_max():
    u = make_unit(soc_init=0.90)  # at soc_max
    assert u.power_limits_kw(DT_H)[0] == 0.0


def test_ramp_limit():
    u = make_unit(ramp_kw_per_min=10)  # 50 kW per 5-min step
    assert u.power_limits_kw(DT_H) == pytest.approx((-50, 50))
    u.power_kw = 300
    assert u.power_limits_kw(DT_H) == pytest.approx((250, 350))


def test_soc_limit_overrides_ramp():
    u = make_unit(soc_init=0.10, ramp_kw_per_min=10)
    u.power_kw = 300  # still discharging, but no energy left
    assert u.power_limits_kw(DT_H) == (0.0, 0.0)


def test_unavailable_and_derate():
    u = make_unit()
    u.limit_power(discharge_kw=100)
    assert u.power_limits_kw(DT_H) == (-500, 100)
    u.set_unavailable()
    assert u.power_limits_kw(DT_H) == (0.0, 0.0)
    assert u.status is UnitStatus.UNAVAILABLE
    u.set_unavailable(False)
    assert u.available


def test_microgrid_validation():
    grid = GridConnection(max_import_kw=1000)
    units = [make_unit(f"B{i}") for i in range(3)]
    mg = Microgrid(units, grid)
    assert mg.dt_h == pytest.approx(DT_H)
    assert mg.total_capacity_kwh == 3000
    with pytest.raises(ValueError):
        Microgrid(units[:2], grid)
    with pytest.raises(ValueError):
        Microgrid([units[0], units[0], units[1]], grid)
    with pytest.raises(ValueError):
        GridConnection(1000, setpoint_kw=1500)
        