# -*- coding: utf-8 -*-
"""Tests de risque rétrospectif sur des clôtures synthétiques en euros."""

import numpy as np
import pandas as pd
import pytest

from polaris_lab import m1_data
from polaris_lab.m3_portfolio import (
    GarpPortfolio,
    compare_risk,
    compute_risk,
    get_risk_prices,
    risk_contributions,
)


def positions(tickers, poids):
    n = len(tickers)
    return pd.DataFrame({
        "id": [f"ISIN-{t}" for t in tickers], "ticker": tickers, "name": tickers,
        "sector": ["Industrials" if i % 2 == 0 else "Utilities" for i in range(n)],
        "country": ["France" if i % 2 == 0 else "Germany" for i in range(n)],
        "weight_garp": poids,
    })


def clotures(rendements, tickers):
    rendements = np.asarray(rendements).reshape(-1, len(tickers))
    prix = 100 * np.vstack([np.ones(len(tickers)), (1 + rendements).cumprod(axis=0)])
    return pd.DataFrame(prix, index=pd.bdate_range("2025-01-02", periods=len(prix)), columns=tickers)


def test_un_titre_volatilite_var_es_et_drawdown():
    r = np.array([-0.04, 0.02, -0.01, 0.03, -0.02])
    prix = clotures(r, ["A"])
    risque = compute_risk(positions(["A"], [1]), prix, window=len(r))
    mesures = risque["metrics"]
    sigma = r.std(ddof=1) * np.sqrt(252)
    assert mesures["volatility"] == pytest.approx(sigma)
    assert risque["stock_volatility"].loc["A"] == pytest.approx(sigma)
    assert mesures["var_95"] == pytest.approx(-np.quantile(r, 0.05))
    assert mesures["expected_shortfall_95"] == pytest.approx(0.04)
    assert mesures["max_drawdown"] == pytest.approx(0.04)
    assert "rétrospective" in risque["analysis_type"]
    assert risque["period"] == {"start": "2025-01-03", "end": "2025-01-09", "n_obs": 5}


def test_titres_non_correles_de_meme_volatilite():
    i = np.arange(8)
    x, y, z = [((i // a) % 2) * 2 - 1 for a in (1, 2, 4)]
    r = np.column_stack([x, y, z, x * y]) * 0.01
    tickers = list("ABCD")
    risque = compute_risk(positions(tickers, [0.25] * 4), clotures(r, tickers), window=8)
    sigma = r[:, 0].std(ddof=1) * np.sqrt(252)
    assert risque["metrics"]["volatility"] == pytest.approx(sigma / np.sqrt(4))
    assert risque["metrics"]["diversification_ratio"] == pytest.approx(np.sqrt(4))
    assert risque["metrics"]["mean_correlation"] == pytest.approx(0, abs=1e-12)


def test_covariance_et_rendements_constants_puis_contributions_euler():
    tickers = list("ABC")
    poids = np.array([0.1, 0.2, 0.7])
    r = np.random.default_rng(38).normal(0, 0.02, (40, 3))
    cible = positions(tickers, poids)
    risque = compute_risk(cible, clotures(r, tickers), window=40)
    covariance = risque["covariance"]
    sigma = np.sqrt(poids @ covariance.to_numpy() @ poids)
    assert sigma == pytest.approx(risque["returns"].std(ddof=1) * np.sqrt(252))
    assert sigma == pytest.approx((r @ poids).std(ddof=1) * np.sqrt(252))
    np.testing.assert_allclose(risque["returns"], r @ poids, atol=1e-12)

    contributions = risk_contributions(cible, covariance.loc[tickers[::-1], tickers[::-1]])
    titres = contributions["by_stock"].set_index("ticker").loc[tickers]
    np.testing.assert_allclose(titres["marginal_contribution"], covariance.to_numpy() @ poids / sigma)
    assert titres["risk_contribution"].sum() == pytest.approx(sigma)
    assert titres["risk_share"].sum() == pytest.approx(1)
    for dimension in ("by_sector", "by_country"):
        assert contributions[dimension]["risk_share"].sum() == pytest.approx(1)


def test_portefeuille_identique_au_benchmark():
    prix = clotures([0.01, -0.02, 0.03, -0.01], ["A"])
    risque = compute_risk(positions(["A"], [1]), prix, prix["A"], window=4)
    mesures = risque["metrics"]
    assert mesures["tracking_error"] == pytest.approx(0, abs=1e-12)
    assert mesures["beta"] == pytest.approx(1)
    assert mesures["correlation_benchmark"] == pytest.approx(1)
    assert mesures["benchmark_volatility"] == pytest.approx(mesures["volatility"])


def test_as_of_coupe_les_prix_et_le_benchmark_avant_le_calcul():
    tickers = list("AB")
    r = np.random.default_rng(19).normal(0, 0.02, (10, 2))
    prix = clotures(r, tickers)
    as_of = prix.index[6]
    cible = positions(tickers, [0.7, 0.3])
    premier = compute_risk(cible, prix, prix["A"], as_of=as_of, window=4)

    modifies = prix.copy()
    modifies.loc[modifies.index > as_of, "A"] *= 25
    modifies.loc[modifies.index > as_of, "B"] = np.nan
    suivant = compute_risk(cible, modifies, modifies["A"], as_of=as_of, window=4)
    pd.testing.assert_series_equal(premier["returns"], suivant["returns"])
    pd.testing.assert_frame_equal(premier["covariance"], suivant["covariance"])
    assert premier["period"]["end"] == as_of.date().isoformat()
    assert premier["period"] == suivant["period"]


def test_exclusion_historique_insuffisant_et_renormalisation_du_capital_couvert():
    r = np.random.default_rng(51).normal(0, 0.01, (10, 2))
    prix = clotures(r, list("AB"))
    prix.loc[prix.index[:8], "B"] = np.nan
    risque = compute_risk(positions(list("AB"), [0.65, 0.35]), prix, window=10)
    assert risque["excluded"]["ticker"].tolist() == ["B"]
    assert risque["excluded"]["history_coverage"].item() == pytest.approx(0.2)
    assert risque["coverage"] == pytest.approx(0.65)
    assert risque["weights"]["weight"].item() == 1
    assert risque["period"]["n_obs"] == 10
    assert any("Historique inférieur à 80 % pour B" in msg for msg in risque["warnings"])


def test_rendements_communs_sans_comblement_des_trous_restants():
    r = np.random.default_rng(42).normal(0, 0.01, (12, 2))
    prix = clotures(r, list("AB"))
    trou = prix.index[5:7]
    prix.loc[trou[0], "A"] = np.nan
    risque = compute_risk(positions(list("AB"), [0.5, 0.5]), prix, prix["B"], window=12)
    assert risque["coverage"] == pytest.approx(1)
    assert risque["period"]["n_obs"] == risque["benchmark"]["period"]["n_obs"] == 10
    assert not risque["returns"].index.isin(trou).any()
    assert risque["returns"].index.equals(risque["benchmark"]["returns"].index)
    assert any("2 séance(s) retirée(s)" in msg for msg in risque["warnings"])


@pytest.mark.parametrize("devise_facteur", ["GBp", "GBP"])
def test_prix_gbp_pence_change_calendrier_et_protection_du_cache(monkeypatch, tmp_path, devise_facteur):
    date_cours = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-10", "2025-01-13"])
    prix = pd.DataFrame({"A.L": [10000, 11000, 11500, 99999], "HORS.PA": 42}, index=date_cours)
    prix.to_pickle(tmp_path / "cours.pkl")
    if devise_facteur == "GBP":
        pd.DataFrame({"ticker": ["A.L"], "devise_cours": ["GBp"]}).to_pickle(tmp_path / "meta.pkl")
    calendrier = pd.bdate_range(date_cours[0], date_cours[-1])
    benchmark = pd.Series(100, index=calendrier)
    fx = pd.DataFrame({"GBP": [0.8, 0.88, 0.8, 0.02]}, index=date_cours)
    appels = []

    def charger_cours(symboles):
        appels.append(symboles)
        return prix[symboles]

    def charger_fx(devises):
        assert devises == {"GBP"}
        return fx

    monkeypatch.setattr(m1_data, "CACHE", tmp_path)
    monkeypatch.setattr(m1_data, "get_prices", charger_cours)
    monkeypatch.setattr(m1_data, "get_fx", charger_fx)
    monkeypatch.setattr(m1_data, "get_benchmark_prices", lambda: benchmark)
    facteurs = pd.DataFrame({"ticker": ["A.L"], "devise_cours": [devise_facteur]})
    charge = get_risk_prices(["A.L"], facteurs, "2025-01-10")
    euros = charge["prices"]["A.L"]
    assert appels == [["A.L", "HORS.PA"]]
    assert euros.index.equals(calendrier[:-1])
    assert euros.loc["2025-01-02"] == pytest.approx(125)
    assert euros.loc["2025-01-03"] == pytest.approx(125)
    assert euros.pct_change(fill_method=None).loc["2025-01-03"] == pytest.approx(0)
    assert euros.loc["2025-01-06"] == pytest.approx(125)
    assert pd.isna(euros.loc["2025-01-07"])
    assert euros.loc["2025-01-10"] == pytest.approx(143.75)
    assert not charge["warnings"]


def test_comparaison_deterministe_et_contribution_du_risque_des_deux_allocations(monkeypatch):
    tickers = list("AB")
    r = np.random.default_rng(88).normal(0, 0.01, (10, 2))
    prix = clotures(r, tickers)
    cible = positions(tickers, [0.5, 0.5]).assign(weight_garp_macro=[0.3, 0.7])
    params = {"as_of": prix.index[-1].date().isoformat()}
    port = GarpPortfolio(cible, params, [], pd.DataFrame())
    indice = pd.DataFrame({"secteur": ["A", "B", "C"], "pays": ["France"] * 3,
                           "poids_indice": [0.4, 0.3, 0.3]})

    def hors_ligne(*args, **kwargs):
        pytest.fail("Les cours injectés doivent éviter la collecte.")

    monkeypatch.setattr(m1_data, "get_prices", hors_ligne)
    a = compare_risk(port, indice, window=10, prices=prix, benchmark_prices=prix["A"])
    inverse = GarpPortfolio(cible.iloc[::-1], params, [], pd.DataFrame())
    b = compare_risk(inverse, indice, window=10, prices=prix[["B", "A"]], benchmark_prices=prix["A"])
    pd.testing.assert_frame_equal(a["summary"], b["summary"])
    assert a["summary"].set_index("indicator").loc["effective_n", "garp"] == pytest.approx(2)
    assert a["summary"].set_index("indicator").loc["effective_n", "benchmark"] == pytest.approx(1 / 0.34)
    benchmark = a["summary"].set_index("indicator")["benchmark"]
    assert pd.isna(benchmark["diversification_ratio"])
    assert pd.isna(benchmark["mean_correlation"])
    assert benchmark["beta"] == pytest.approx(1)
    assert a["summary"].set_index("indicator").loc["n_obs"].tolist() == [10, 10, 10]
    for nom in ("garp", "garp_macro"):
        pd.testing.assert_frame_equal(a["top_contributors"][nom], b["top_contributors"][nom])
        assert a["sector_contributions"][nom]["risk_share"].sum() == pytest.approx(1)


def test_aucune_position_couverte_donne_une_periode_vide_et_un_avertissement():
    prix = clotures([0.01, -0.02, 0.03], ["B"])
    risque = compute_risk(positions(["A"], [1]), prix, window=3)
    assert risque["period"] == {"start": None, "end": None, "n_obs": 0}
    assert risque["coverage"] == 0
    assert np.isnan(risque["metrics"]["volatility"])
    assert risque["contributions"]["by_stock"].empty
    assert risque["warnings"]
