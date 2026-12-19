import pytest

from bess_simulator.control import ControlSettings, Mode, RuleBasedController
from bess_simulator.models import (
    BatteryParams, BatteryUnit, GridConnection, Microgrid,
)

WIDE = (-5000.0, 5000.0)


def ctrl(setpoint=None, **kw):
    return RuleBasedController(GridConnection(1000, setpoint), ControlSettings(**kw))


def test_peak_shaving_discharges_excess():
    d = ctrl().decide(1200, 900, 0.5, WIDE)
    assert d.mode is Mode.PEAK_SHAVING
    assert d.p_ref_kw == pytest.approx(200)      # grid = 1200 - 200 = limit
    assert not d.limited


def test_peak_shaving_beats_other_rules():
    d = ctrl(setpoint=500).decide(1200, 500, 0.5, WIDE)
    assert d.mode is Mode.PEAK_SHAVING


def test_setpoint_tracking_both_directions():
    c = ctrl(setpoint=700)
    assert c.decide(800, 700, 0.5, WIDE).p_ref_kw == pytest.approx(100)
    assert c.decide(600, 700, 0.5, WIDE).p_ref_kw == pytest.approx(-100)


def test_smoothing_limits_grid_step_up_and_down():
    c = ctrl(smoothing_step_kw=100)
    up = c.decide(950, 700, 0.5, WIDE)           # jump +250, allowed +100
    assert up.mode is Mode.SMOOTHING
    assert up.p_ref_kw == pytest.approx(150)     # grid = 800
    down = c.decide(500, 800, 0.5, WIDE)         # drop -300, allowed -100
    assert down.p_ref_kw == pytest.approx(-200)  # grid = 700, battery charges


def test_no_smoothing_at_first_step():
    d = ctrl(charge_soc_target=0.1).decide(950, None, 0.5, WIDE)
    assert d.mode is Mode.IDLE


def test_charging_only_when_low_load_and_not_full():
    c = ctrl()
    d = c.decide(600, 600, 0.5, WIDE)            # threshold 800
    assert d.mode is Mode.CHARGING
    assert d.p_ref_kw == pytest.approx(-200)     # grid rises to 800
    assert c.decide(600, 600, 0.9, WIDE).mode is Mode.IDLE   # full enough
    assert c.decide(900, 900, 0.5, WIDE).mode is Mode.IDLE   # load not low


def test_request_clipped_to_bess_limits():
    d = ctrl().decide(1500, 1000, 0.5, (-100, 120))
    assert d.p_requested_kw == pytest.approx(500)
    assert d.p_ref_kw == pytest.approx(120)
    assert d.limited


def test_invalid_settings():
    with pytest.raises(ValueError):
        ControlSettings(charge_threshold=1.5)


def test_microgrid_aggregate_limits_and_mean_soc():
    units = [BatteryUnit(BatteryParams(f"B{i}", 1000, 300, 400)) for i in range(3)]
    mg = Microgrid(units, GridConnection(1000))
    assert mg.power_limits_kw() == (-900, 1200)
    assert mg.mean_soc == pytest.approx(0.5)
    units[0].set_unavailable()
    assert mg.power_limits_kw() == (-600, 800)