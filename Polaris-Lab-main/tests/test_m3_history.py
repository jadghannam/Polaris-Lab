# -*- coding: utf-8 -*-
"""Tests des poids historiques du membre 3, sans réseau."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polaris_lab import m1_data, m1_garp, m3_portfolio as m3
from polaris_module2.macro import macro_engine as me


T1, T2 = "2024-06-30", "2024-09-30"


def facteurs_a_date(jour):
    n = 30
    return pd.DataFrame({
        "date": jour, "id": [f"ISIN{i:02d}" for i in range(n)],
        "ticker": [f"T{i}.PA" for i in range(n)], "nom": [f"Titre {i}" for i in range(n)],
        "pays": ["France"] * 28 + ["Germany"] * 2,
        "secteur": np.repeat(["Industrials", "Technology", "Utilities"], 10),
        "poids_indice": 1 / n, "devise": "EUR",
        "score": np.linspace(1, 0.1, n), "rang": range(1, n + 1),
        "rang_qualite": np.linspace(1, 0.1, n), "exclu": False, "motifs": "",
        "point_in_time": False, "avertissement": m1_garp.AVERTISSEMENT_HISTORIQUE,
    })


@pytest.fixture(scope="module")
def macro():
    return me.generate_demo_macro_series(seed=1, end="2025-12-31")


def test_historique_poids_filtres_par_date_et_lambda_zero(macro):
    facteurs = pd.concat([facteurs_a_date(T1), facteurs_a_date(T2)])
    poids, journal = m3.build_portfolio_history(
        [pd.Timestamp(T2), T1, T2], n=10, lam=0,
        sectors=["Technology", "Utilities"], countries=["France"],
        factor_history=facteurs, macro_series=macro,
    )
    assert journal.date.tolist() == [T1, T2]
    assert journal.n_effectif.tolist() == [10, 10]
    assert journal.active_share.eq(0).all()
    assert not journal.point_in_time.any()
    assert journal.avertissement.eq(m1_garp.AVERTISSEMENT_HISTORIQUE).all()
    np.testing.assert_array_equal(poids.weight_garp, poids.weight_garp_macro)
    for col in ["weight_garp", "weight_garp_macro"]:
        assert poids[col].ge(0).all()
        np.testing.assert_allclose(poids.groupby("date")[col].sum(), [1, 1])
    assert set(poids.sector) == {"Technology", "Utilities"}
    assert set(poids.country) == {"France"}


def test_journal_conserve_une_date_absente_et_une_date_sans_score(macro):
    facteurs = pd.concat([facteurs_a_date(T1), facteurs_a_date(T2).assign(score=np.nan)])
    dates = ["2023-03-31", T1, T2]
    poids, journal = m3.build_portfolio_history(dates, factor_history=facteurs, macro_series=macro)
    assert poids.date.unique().tolist() == [T1]
    assert journal.n_effectif.tolist() == [0, 20, 0]
    for i in (0, 2):
        assert any("Portefeuille historique vide" in msg for msg in journal.warnings.iloc[i])
        assert journal.n_warnings.iloc[i] == len(journal.warnings.iloc[i])


def test_historique_et_construction_directe_identiques(macro):
    facteurs = facteurs_a_date(T1).assign(point_in_time=True, avertissement="")
    entrees = dict(n=20, lam=0.5, max_sector_weight=0.6, macro_series=macro, macro_mode="demo")
    poids, journal = m3.build_portfolio_history([T1], factor_history=facteurs, **entrees)
    direct = m3.build_portfolio(T1, factor_table=facteurs, universe=facteurs, **entrees)
    attendu = direct.weights.assign(date=T1)[poids.columns]
    pd.testing.assert_frame_equal(poids, attendu, check_exact=True)
    assert journal.active_share.item() == m3.compare_allocations(direct)["active_share"]
    assert journal.point_in_time.item()
    n_signaux = me.get_macro_signals(T1, series=macro).status.eq("ok").sum()
    assert journal.n_macro_signals.item() == n_signaux


def test_chargements_uniques_des_facteurs_et_de_la_macro(monkeypatch, macro):
    appels = []

    def facteurs(dates, convention):
        appels.append(("facteurs", list(dates), convention))
        return pd.concat([facteurs_a_date(jour) for jour in dates])

    def serie(mode):
        appels.append(("macro", mode))
        return macro, []

    monkeypatch.setattr(m1_data, "get_universe", lambda: facteurs_a_date(T1))
    monkeypatch.setattr(m1_garp, "get_historical_factors", facteurs)
    monkeypatch.setattr(me, "load_macro_data", serie)
    m3.build_portfolio_history([T1, T2], convention="global", macro_mode="demo")
    assert appels == [("facteurs", [T1, T2], "global"), ("macro", "demo")]
    appels.clear()
    m3.build_sector_allocation_history([T1, T2], macro_mode="demo")
    assert appels == [("macro", "demo")]


def test_historique_yahoo_avec_doublon_charge_les_sources_une_fois(monkeypatch, macro):
    univers = facteurs_a_date(T1)
    univers.loc[1, "ticker"] = univers.loc[0, "ticker"]
    appels = []

    def sources(u):
        assert u is univers
        appels.append("sources")
        return (pd.DataFrame(),) * 4

    def facteurs(u, comptes, meta, cours, fx, jour, convention):
        assert u is univers
        appels.append((jour, convention))
        return u.assign(date=jour)

    monkeypatch.setattr(m1_data, "get_universe", lambda: univers)
    monkeypatch.setattr(m3, "_charger_sources_facteurs", sources)
    monkeypatch.setattr(m1_garp, "calculer_facteurs", facteurs)
    poids, journal = m3.build_portfolio_history([T1, T2], macro_series=macro)
    assert appels == ["sources", (T1, "mixte"), (T2, "mixte")]
    assert poids.groupby("date").size().tolist() == [20, 20]
    assert not poids.duplicated(["date", "ticker"]).any()
    assert not journal.point_in_time.any()
    assert journal.avertissement.eq(m1_garp.AVERTISSEMENT_HISTORIQUE).all()


def test_pas_de_lecture_des_scores_d_une_date_future_ni_de_publication_macro_future(macro):
    t1, t2 = facteurs_a_date(T1), facteurs_a_date(T2)
    facteurs = pd.concat([t1, t2])
    modifies = pd.concat([t1, t2.assign(score=t2.score.iloc[::-1].to_numpy())])
    # Inclut les observations datées de juin dont la publication suit T1.
    masque_futur = macro["release_date"] > pd.Timestamp(T1)
    assert (masque_futur & macro["observation_date"].le(T1)).any()
    macro_modifiee = macro.assign(value=macro.value.mask(masque_futur, 10_000.0))
    entrees = {"dates": [T1, T2], "max_sector_weight": 0.6}
    p, _ = m3.build_portfolio_history(**entrees, factor_history=facteurs, macro_series=macro)
    q, _ = m3.build_portfolio_history(**entrees, factor_history=modifies, macro_series=macro_modifiee)
    pd.testing.assert_frame_equal(p[p.date.eq(T1)], q[q.date.eq(T1)], check_exact=True)
    assert p.loc[p.date.eq(T2), "id"].tolist() != q.loc[q.date.eq(T2), "id"].tolist()

    a = m3.build_sector_allocation(T1, macro_series=macro)
    b = m3.build_sector_allocation(T1, macro_series=macro_modifiee)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert not a.weight_macro.equals(a.weight_base)


def test_relais_du_moteur_m1_coupe_cours_et_comptes_non_publies(monkeypatch, macro):
    univers = facteurs_a_date(T1).assign(eligible=True, motif_exclusion="")
    meta = univers[["ticker"]].assign(devise_cours="EUR", devise_comptes="EUR")
    comptes = univers[["ticker"]].assign(
        fin_exercice="2023-12-31", ca=500.0, cout_ventes=320.0, marge_brute=180.0,
        resultat_net=40.0, ebit=50.0, actif_total=400.0, fonds_propres=100.0,
        dette_totale=30.0, tresorerie=10.0, actions=10.0,
    )
    # Cet exercice a déjà clôturé à T1 mais la date de disponibilité M1 suit T1.
    futur = comptes.assign(fin_exercice="2024-03-31", marge_brute=300.0)
    cours = pd.DataFrame(
        [np.arange(20.0, 50.0), np.arange(20.0, 50.0)],
        index=pd.to_datetime(["2024-06-28", T2]), columns=univers["ticker"],
    )
    fx = pd.DataFrame({"EUR": 1.0}, index=cours.index)
    monkeypatch.setattr(m1_data, "get_universe", lambda: univers)
    monkeypatch.setattr(m1_garp, "_donnees", lambda **kw: (univers, pd.concat([comptes, futur]), meta, cours, fx))
    poids, _ = m3.build_portfolio_history([T1], macro_series=macro)

    cours.loc[T2] *= 20
    futur["marge_brute"] *= 8
    suivants, _ = m3.build_portfolio_history([T1], macro_series=macro)
    assert len(poids) == 20
    pd.testing.assert_frame_equal(poids, suivants, check_exact=True)


def test_plan_b_poids_etf_et_lambda_zero_par_date(macro):
    annuel = m3.build_sector_allocation_history([T2, T1], lam=0, macro_series=macro)
    assert annuel.date.unique().tolist() == [T1, T2]
    np.testing.assert_array_equal(annuel.weight_base, annuel.weight_macro)
    for _, table in annuel.groupby("date"):
        assert table.set_index("sector").etf_ticker.to_dict() == me.SECTOR_ETFS
        assert table.etf_ticker.is_unique
        assert table.weight_macro.sum() == pytest.approx(1)
    allocations = m3.build_sector_allocation_history([T1, T2], lam=0.5, macro_series=macro)
    assert allocations.weight_macro.ge(0).all()
    np.testing.assert_allclose(allocations.groupby("date").weight_macro.sum(), [1, 1])


@pytest.mark.parametrize("plafond", [0.10, 0.05])
def test_plan_b_plafond_et_relachement_minimal(monkeypatch, plafond):
    tilts = pd.Series(-0.5, index=list(me.SECTOR_ETFS))
    tilts.iloc[0] = 1.0
    monkeypatch.setattr(me, "get_sector_tilts", lambda *args, **kwargs: tilts)
    table = m3.build_sector_allocation(T1, lam=1, max_sector_weight=plafond, macro_series=pd.DataFrame())
    applique = max(plafond, 1 / len(tilts))
    assert table.attrs["max_sector_weight"] == pytest.approx(applique)
    assert table.weight_macro.max() <= applique + 1e-9
    assert table.weight_macro.sum() == pytest.approx(1)
    assert table.attrs["warnings"]


def test_panne_macro_collecte_une_fois_et_poids_neutres(monkeypatch):
    appels = []

    def panne(mode):
        appels.append(mode)
        raise me.MacroDataError("panne simulée")

    monkeypatch.setattr(me, "load_macro_data", panne)
    facteurs = pd.concat([facteurs_a_date(T1), facteurs_a_date(T2)])
    p, journal = m3.build_portfolio_history([T1, T2], factor_history=facteurs)
    assert appels == ["live"]
    np.testing.assert_array_equal(p.weight_garp, p.weight_garp_macro)
    assert journal.n_macro_signals.tolist() == [0, 0]
    assert all(any("Données macro indisponibles" in msg for msg in alertes) for alertes in journal.warnings)
    appels.clear()
    allocation = m3.build_sector_allocation_history([T1, T2])
    assert appels == ["live"]
    np.testing.assert_array_equal(allocation.weight_base, allocation.weight_macro)
    assert all(allocation.attrs["warnings_by_date"].values())
    appels.clear()
    unique = m3.build_sector_allocation(T1)
    assert appels == ["live"]
    np.testing.assert_array_equal(unique.weight_base, unique.weight_macro)
    assert any("poids de base" in msg for msg in unique.attrs["warnings"])


def test_import_dans_un_processus_sans_streamlit():
    resultat = subprocess.run(
        [sys.executable, "-c", "import sys; import polaris_lab.m3_portfolio; assert 'streamlit' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
    )
    assert resultat.returncode == 0, resultat.stderr
