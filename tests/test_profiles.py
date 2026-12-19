import pandas as pd
import pytest

from bess_simulator.profiles import (
    add_burst, generate_load_profile, generate_tariff_profile, load_profile_from_csv,
)


def test_load_profile_shape_and_reproducibility():
    a = generate_load_profile(seed=1)
    b = generate_load_profile(seed=1)
    assert len(a) == 288
    assert a.index[1] - a.index[0] == pd.Timedelta(minutes=5)
    assert a.equals(b)
    assert (a >= 0).all()


def test_bursts_create_sudden_jumps():
    calm = generate_load_profile(n_bursts=0, seed=1)
    bursty = generate_load_profile(n_bursts=6, seed=1)
    assert bursty.diff().abs().max() > calm.diff().abs().max() + 100


def test_add_burst_is_a_copy():
    load = generate_load_profile(n_bursts=0, seed=1)
    out = add_burst(load, 100, 3, 500)
    assert out.iloc[100] == pytest.approx(load.iloc[100] + 500)
    assert out.iloc[103] == load.iloc[103]
    assert out is not load


def test_tariff_levels():
    t = generate_tariff_profile()
    assert len(t) == 288
    assert t.iloc[0] == 0.06            # 00:00
    assert t.iloc[12 * 12] == 0.10      # 12:00
    assert t.iloc[18 * 12] == 0.18      # 18:00


def test_csv_import(tmp_path):
    p = tmp_path / "load.csv"
    p.write_text("load_kw\n" + "\n".join(["900"] * 288))
    s = load_profile_from_csv(p)
    assert len(s) == 288 and s.iloc[0] == 900
    bad = tmp_path / "bad.csv"
    bad.write_text("power\n1\n2\n")
    with pytest.raises(ValueError):
        load_profile_from_csv(bad)
        