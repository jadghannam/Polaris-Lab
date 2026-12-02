"""Tests du module 2 (macro). Lancer : python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du dépôt

from macro import macro_engine as me


@pytest.fixture(scope="module")
def demo():
    return me.generate_demo_macro_series(seed=1, end="2025-12-31")


# --- Parsers (formats réels des API) -------------------------------------------

def test_parse_ecb_csv():
    txt = ("KEY,FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE,OBS_STATUS\n"
           "ICP.M.U2.N.000000.4.ANR,M,U2,2024-01,2.8,A\n"
           "ICP.M.U2.N.000000.4.ANR,M,U2,2024-02,2.6,A\n")
    s = me.parse_ecb_csv(txt)
    assert list(s.values) == [2.8, 2.6]
    assert s.index[0] == pd.Timestamp("2024-01-01")


def test_parse_fred_csv_both_headers():
    for head in ("observation_date", "DATE"):
        s = me.parse_fred_csv(f"{head},X\n2024-01-01,1.5\n2024-02-01,.\n2024-03-01,1.7\n")
        assert len(s) == 2 and s.iloc[-1] == 1.7


def test_parse_eurostat_json():
    payload = {
        "size": [1, 1, 1, 1, 3],
        "dimension": {"time": {"category": {"index": {"2024-01": 0, "2024-02": 1, "2024-03": 2}}}},
        "value": {"0": -9.4, "2": -10.1},
    }
    s = me.parse_eurostat_json(payload)
    assert len(s) == 2 and s.loc["2024-03-01"] == -10.1


def test_daily_to_month_end_takes_last_value():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-15"]))
    m = me._to_month_end(s)
    assert m.loc["2024-01-31"] == 2.0 and m.loc["2024-02-29"] == 3.0


# --- Récupération : substitution et exclusion ---------------------------------

def _fake_fetcher(fail_providers=(), fail_keys=()):
    idx = pd.date_range("2000-01-31", "2024-12-31", freq="ME")
    rng = np.random.default_rng(0)

    def fetch(src):
        if src.provider in fail_providers or any(k in src.code for k in fail_keys):
            raise ConnectionError("simulated outage")
        return pd.Series(rng.normal(2, 1, len(idx)), index=idx)
    return fetch


def test_fallback_source_used_when_primary_fails():
    # Inflation : Eurostat (ECOICOP 2) puis BCE puis FRED depuis janvier 2026.
    df, rep = me.fetch_macro_data(fetcher=_fake_fetcher(fail_providers=("EUROSTAT", "ECB")))
    r = {x.indicator: x for x in rep}
    assert r["inflation"].source_used == "FRED" and r["inflation"].is_fallback
    assert r["inflation"].errors  # la panne est documentée
    assert set(df.indicator) == {"activity", "inflation", "rate_10y", "rate_2y", "slope"}


def test_indicator_excluded_when_all_sources_fail():
    df, rep = me.fetch_macro_data(fetcher=_fake_fetcher(fail_keys=("prc_hicp", "ICP", "CP0000")))
    r = {x.indicator: x for x in rep}
    assert not r["inflation"].available
    assert "inflation" not in set(df.indicator)
    sig = me.get_macro_signals("2024-12-31", series=df).set_index("signal")
    assert np.isnan(sig.loc["inflation", "signal_value"])
    assert sig.loc["inflation", "status"].startswith("exclu")


def test_all_sources_down_raises():
    with pytest.raises(me.MacroDataError):
        me.fetch_macro_data(fetcher=_fake_fetcher(fail_providers=("ECB", "FRED", "EUROSTAT")))


def test_contract_columns(demo):
    out = me.get_macro_series("2020-01-01", "2020-12-31", series=demo)
    assert list(out.columns) == ["indicator", "observation_date", "release_date", "value", "source", "unit"]
    assert (out.release_date >= out.observation_date).all()


# --- Point-in-time : aucun look-ahead -----------------------------------------

def test_no_lookahead(demo):
    as_of = pd.Timestamp("2018-06-30")
    base = me.compute_sector_scores(as_of, series=demo)
    future = demo.copy()
    future.loc[future.release_date > as_of, "value"] = 1e6   # on corrompt le futur
    after = me.compute_sector_scores(as_of, series=future)
    pd.testing.assert_frame_equal(base, after)


def test_release_lag_respected(demo):
    # Au 10 juin, l'inflation de mai (publiée ~18 juin) n'est pas encore connue.
    sig = me.get_macro_signals("2024-06-10", series=demo).set_index("signal")
    assert sig.loc["inflation", "observation_date"] == pd.Timestamp("2024-04-30")
    assert sig.loc["growth", "observation_date"] == pd.Timestamp("2024-05-31")


def test_stale_indicator_excluded(demo):
    cut = demo[~((demo.indicator == "activity") & (demo.observation_date > "2023-06-30"))]
    sig = me.get_macro_signals("2024-06-30", series=cut).set_index("signal")
    assert np.isnan(sig.loc["growth", "signal_value"])


# --- Scores --------------------------------------------------------------------

def test_scores_bounds_and_contributions(demo):
    for d in ["2010-03-31", "2015-12-31", "2022-09-30"]:
        sc = me.compute_sector_scores(d, series=demo)
        assert set(sc.sector) == set(me.SECTORS)
        assert sc.macro_score.between(-2, 2).all() and sc.tilt.between(-1, 1).all()
        contrib = sc[[f"contrib_{k}" for k in me.SIGNAL_KEYS]].sum(axis=1, min_count=1)
        np.testing.assert_allclose(contrib.values, sc.macro_score.values)


def test_score_formula_by_hand():
    x = pd.Series({"growth": 1.0, "inflation": -2.0, "rates": 0.5, "slope": 0.0})
    sc = me.score_sectors_from_signals(x).set_index("sector")
    # Financials : β = (0.5, 0, 1, 1) -> (0.5*1 + 1*0.5 + 1*0) / 2.5 = 0.4
    assert sc.loc["Financials", "macro_score"] == pytest.approx(0.4)
    # Energy : β = (0.5, 1, 0, 0) -> (0.5 - 2) / 1.5 = -1
    assert sc.loc["Energy", "macro_score"] == pytest.approx(-1.0)
    assert sc.loc["Energy", "tilt"] == pytest.approx(-0.5)


def test_missing_signal_renormalizes():
    x = pd.Series({"growth": 1.0, "inflation": np.nan, "rates": np.nan, "slope": np.nan})
    sc = me.score_sectors_from_signals(x).set_index("sector")
    assert sc.loc["Energy", "macro_score"] == pytest.approx(1.0)       # 0.5*1/0.5
    assert sc.loc["Utilities", "macro_score"] == pytest.approx(-1.0)
    assert sc.loc["Communication Services", "macro_score"] == 0.0      # aucune sensibilité active


def test_zero_signals_gives_neutral_scores():
    sc = me.score_sectors_from_signals(pd.Series({k: 0.0 for k in me.SIGNAL_KEYS}))
    assert (sc.macro_score == 0).all()


def test_matrix_well_formed():
    m = me.SENSITIVITY_MATRIX
    assert list(m.index) == me.SECTORS and list(m.columns) == me.SIGNAL_KEYS
    assert m.isin([-1, -0.5, 0, 0.5, 1]).all().all()
    assert set(me.SENSITIVITY_JUSTIFICATIONS) == set(me.SECTORS)


def test_history_quarterly(demo):
    h = me.compute_sector_scores_history(series=demo, start="2010-01-01", end="2011-12-31")
    assert h.date.nunique() == 8 and len(h) == 8 * 11


def test_get_sector_tilts(demo):
    t = me.get_sector_tilts("2020-12-31", series=demo)
    assert list(t.index) == me.SECTORS and t.between(-1, 1).all()


# --- Divers --------------------------------------------------------------------

def test_sector_name_normalization():
    assert me.normalize_sector_name("Financial Services") == "Financials"
    assert me.normalize_sector_name("Technology") == "Information Technology"
    assert me.normalize_sector_name("Santé") == "Health Care"
    assert me.normalize_sector_name("utilities") == "Utilities"
    assert me.normalize_sector_name("Unknown") is None


def test_regime_and_alerts(demo):
    r = me.get_macro_regime("2020-06-30", series=demo)
    assert r["regime"] in {v[0] for v in me.REGIMES.values()}
    a = me.get_macro_alerts("2020-06-30", series=demo)
    assert len(a) == 4 and a.attrs["n_alerts"] <= 4


def test_robustness(demo):
    sig = me.get_macro_signals("2020-06-30", series=demo).set_index("signal")["signal_value"]
    rob = me.matrix_robustness(sig, n_draws=50)
    assert -1 <= rob.attrs["mean_spearman"] <= 1 and len(rob) == 11


def test_empirical_sensitivities_shape(demo):
    idx = pd.date_range("2005-01-31", "2024-12-31", freq="ME")
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.04, (len(idx), 12)), axis=0)),
                          index=idx, columns=me.SECTORS + ["Benchmark"])
    corr = me.empirical_sensitivities(demo, prices)
    assert corr.shape == (11, 4) and corr.abs().max().max() <= 1


def test_explanations_complete():
    e = me.get_macro_explanations()
    for k in ["indicators", "normalization", "score_formula", "missing_rule", "limits",
              "sensitivity_matrix", "point_in_time", "backtest_dates"]:
        assert k in e
