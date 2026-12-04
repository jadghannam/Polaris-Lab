# -*- coding: utf-8 -*-
"""Tests de fumée de la page Streamlit du membre 3, sans réseau."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from polaris_lab import m3_page
from polaris_lab import m3_portfolio as m3
from polaris_module2.macro import macro_engine as me


AS_OF = "2025-12-31"


def page_injectee(table):
    import streamlit as st

    from polaris_lab.m3_page import render_portfolio_page

    st.session_state["macro_demo"] = True
    render_portfolio_page(table, "mixte")


@pytest.fixture
def facteurs():
    n = 26
    return pd.DataFrame({
        "date": AS_OF, "id": [f"ID{i:02d}" for i in range(n)],
        "ticker": [f"T{i}.PA" for i in range(n)], "nom": [f"Titre {i}" for i in range(n)],
        "secteur": ["Industrials"] * 10 + ["Technology"] * 8 + ["Health Care"] * 8,
        "pays": ["Belgium"] * 5 + ["France"] * 10 + ["Germany"] * 11,
        "score": np.linspace(1.0, 0.1, n), "rang": np.arange(1, n + 1),
        "rang_qualite": np.linspace(1.0, 0.1, n), "poids_indice": 1 / n,
        "exclu": False, "motifs": "", "devise_cours": "EUR",
    })


@pytest.fixture(autouse=True)
def vider_caches():
    for cache in (m3_page._charger_macro, m3_page._charger_prix, m3_page._construire):
        cache.clear()
    yield
    for cache in (m3_page._charger_macro, m3_page._charger_prix, m3_page._construire):
        cache.clear()


def prix_synthetiques(tickers, cotations, as_of):
    dates = pd.bdate_range(end=as_of, periods=300)
    variations = np.random.default_rng(42).normal(0, 0.01, (len(dates), len(tickers) + 1))
    series = 100 * (1 + variations).cumprod(axis=0)
    return {
        "prices": pd.DataFrame(series[:, :-1], index=dates, columns=tickers),
        "benchmark_prices": pd.Series(series[:, -1], index=dates), "warnings": [],
    }


def interdire_les_collectes_reelles(monkeypatch):
    def bloquer(*args, **kwargs):
        pytest.fail("Les données réelles ne doivent pas être chargées par AppTest.")

    monkeypatch.setattr(m3.m1_data, "get_universe", bloquer)
    monkeypatch.setattr(m3.m1_data, "get_prices", bloquer)
    monkeypatch.setattr(m3.m1_data, "get_benchmark_prices", bloquer)


def test_page_macro_active_inactive_et_filtre_de_cinq_titres(monkeypatch, facteurs):
    interdire_les_collectes_reelles(monkeypatch)
    collecte_risque, collecte_macro = [], []
    macro_loader = me.load_macro_data

    def charger_macro(mode):
        assert mode == "demo"
        collecte_macro.append(mode)
        return macro_loader(mode=mode)

    def charger_prix(tickers, cotations, as_of):
        collecte_risque.append((set(tickers), as_of))
        return prix_synthetiques(tickers, cotations, as_of)

    monkeypatch.setattr(me, "load_macro_data", charger_macro)
    monkeypatch.setattr(m3, "get_risk_prices", charger_prix)
    app = AppTest.from_function(page_injectee, args=(facteurs,), default_timeout=30).run()

    assert not app.exception
    assert not app.error
    onglets_principaux = ["Portefeuilles", "Comparaison & expositions", "Risque", "Méthodologie"]
    assert [t.label for t in app.tabs if t.label in onglets_principaux] == onglets_principaux
    assert app.toggle(key="m3_macro").value
    assert app.slider(key="m3_lambda").value == 0.5
    assert {m.label: m.value for m in app.metric}["N effectif"] == "20"
    assert app.dataframe[0].value.columns[:5].tolist() == [
        "name", "ticker", "weight_garp", "weight_garp_macro", "weight_diff_pp",
    ]
    assert any("GARP + Macro" in df.value.columns for df in app.dataframe)
    # Risque : la vue "Par titre" est derriere un selecteur, seule la vue
    # "Par secteur" est affichee au depart pour chaque allocation.
    assert len(app.get("plotly_chart")) >= 6

    app.slider(key="m3_n").set_value(18).run()
    assert not app.error and not app.exception
    assert {m.label: m.value for m in app.metric}["N effectif"] == "18"
    app.toggle(key="m3_macro").set_value(False).run()
    assert not app.error and not app.exception
    assert not any(w.key == "m3_lambda" for w in app.slider)
    assert {m.label for m in app.metric} == {"N effectif"}
    assert all("weight_garp_macro" not in df.value.columns and "GARP + Macro" not in df.value.columns
               for df in app.dataframe)

    app.multiselect(key="m3_pays").set_value(["Belgium"]).run()
    assert not app.error and not app.exception
    assert {m.label: m.value for m in app.metric}["N effectif"] == "5"
    assert app.dataframe[0].value["country"].tolist() == ["Belgium"] * 5
    assert any("Plafond par titre relevé" in item.value for item in app.warning)
    assert any("Plafond sectoriel relâché" in item.value for item in app.warning)
    assert collecte_macro == ["demo"]
    assert collecte_risque == [(set(facteurs["ticker"]), AS_OF)]


def test_page_degradee_si_macro_et_cours_indisponibles(monkeypatch, facteurs):
    interdire_les_collectes_reelles(monkeypatch)

    def panne_macro(mode):
        raise me.MacroDataError("Panne de test")

    def panne_prix(*args):
        raise RuntimeError("Panne de test")

    monkeypatch.setattr(me, "load_macro_data", panne_macro)
    monkeypatch.setattr(m3, "get_risk_prices", panne_prix)
    app = AppTest.from_function(page_injectee, args=(facteurs,), default_timeout=30).run()
    assert not app.error and not app.exception
    assert {m.label for m in app.metric} == {"N effectif"}
    assert "weight_garp" in app.dataframe[0].value.columns
    messages = [elt.value for elt in app.warning]
    assert any("Données macro indisponibles" in msg for msg in messages)
    assert any("Cours indisponibles pour l’analyse de risque" in msg for msg in messages)


def test_page_sans_table_garp():
    app = AppTest.from_function(page_injectee, args=(None,)).run()
    assert not app.exception
    assert "Table GARP indisponible" in app.error[0].value
    assert not app.slider
