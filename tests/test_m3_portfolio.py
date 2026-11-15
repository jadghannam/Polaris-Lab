# -*- coding: utf-8 -*-
"""Tests de construction GARP et GARP + Macro, sans réseau."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from polaris_lab import m1_data, m1_garp
from polaris_lab.m3_portfolio import (
    apply_weight_caps,
    attach_sector_tilts,
    build_garp_portfolio,
    build_portfolio,
    get_eligible_universe,
    select_top_n,
    validate_weights,
)
from polaris_module2.macro import macro_engine as me


AS_OF = "2026-11-15"
SECTEURS = ["Industrials", "Technology", "Health Care", "Utilities"]
PAYS = ["France", "Germany", "United Kingdom"]


def donnees(repartition=(12, 12, 12, 12)):
    n = sum(repartition)
    ids = [f"FR000000{i:04d}" for i in range(n)]
    univers = pd.DataFrame({
        "id": ids,
        "ticker": [f"T{i}.PA" for i in range(n)],
        "nom": [f"Société {i}" for i in range(n)],
        "pays": [PAYS[i % len(PAYS)] for i in range(n)],
        "secteur": [secteur for secteur, k in zip(SECTEURS, repartition) for _ in range(k)],
        "eligible": True,
        "motif_exclusion": "",
    })
    facteurs = univers.drop(columns=["eligible", "motif_exclusion"]).assign(
        date=AS_OF, score=np.linspace(1, 0.1, n), rang=np.arange(1, n + 1),
        rang_qualite=np.linspace(1, 0.1, n), exclu=False, motifs="",
    )
    return facteurs, univers


def construire(repartition=(12, 12, 12, 12), **kwargs):
    facteurs, univers = donnees(repartition)
    return build_garp_portfolio(AS_OF, factor_table=facteurs, universe=univers, **kwargs)


def test_portefeuille_equipondere_et_plafond_sectoriel():
    p = construire()
    assert p.params["as_of"] == AS_OF
    assert p.params["n_requested"] == p.params["n_effective"] == 20
    assert p.weights.weight_garp.sum() == pytest.approx(1, abs=1e-9)
    assert (p.weights.weight_garp >= 0).all()
    assert p.weights.weight_garp.tolist() == pytest.approx([0.05] * 20)
    assert p.weights.groupby("sector", sort=False).size().tolist() == [6, 6, 6, 2]
    assert p.weights["rank"].tolist() == [*range(1, 7), *range(13, 19), *range(25, 31), 37, 38]
    assert not p.warnings


def test_filtres_et_scores_de_reference_inchanges():
    facteurs, univers = donnees()
    secteurs = ["Industrials", "Technology"]
    pays = ["France", "Germany"]
    p = build_garp_portfolio(AS_OF, secteurs, pays, factor_table=facteurs, universe=univers)
    assert set(p.weights.sector) == set(secteurs)
    assert set(p.weights.country) == set(pays)
    ref = facteurs.set_index("id").loc[p.weights["id"]]
    assert p.weights.garp_score.tolist() == ref.score.tolist()
    assert p.weights["rank"].tolist() == ref.rang.tolist()
    assert p.excluded.empty


def test_n_superieur_a_univers_et_plafond_calcule_sur_n_effectif():
    p = construire((4, 4, 3, 3))
    assert p.params["n_effective"] == 14
    assert p.params["max_sector_weight"] == 0.3
    assert len(p.weights) == 14
    assert p.weights.weight_garp.tolist() == pytest.approx([1 / 14] * 14)
    assert any("N réduit" in msg for msg in p.warnings)

    p = construire((5, 3, 3, 3))
    assert p.params["max_sector_weight"] == pytest.approx(5 / 14)


def test_univers_vide_et_filtre_inexistant():
    vide = build_garp_portfolio(AS_OF, factor_table=pd.DataFrame(), universe=pd.DataFrame())
    filtre = construire(sectors=["Secteur inconnu"], countries=["Pays inconnu"])
    for p in (vide, filtre):
        assert p.weights.empty
        assert p.params["n_effective"] == 0
        assert list(p.weights.columns) == [
            "id", "ticker", "name", "country", "sector", "garp_score", "rank", "weight_garp",
        ]
        assert any("Univers éligible vide" in msg for msg in p.warnings)
    assert any("Secteur inconnu" in msg for msg in filtre.warnings)
    assert any("Pays inconnu" in msg for msg in filtre.warnings)


def test_moins_de_dix_titres_releve_le_plafond_par_titre():
    p = construire((2, 2, 2, 1))
    assert p.params["n_effective"] == 7
    assert p.params["max_stock_weight_requested"] == 0.10
    assert p.params["max_stock_weight"] == pytest.approx(1 / 7)
    assert p.weights.weight_garp.tolist() == pytest.approx([1 / 7] * 7)
    assert any("Plafond par titre relevé" in msg for msg in p.warnings)


def test_exclusions_et_jointure_par_isin():
    facteurs, univers = donnees((4, 4, 4, 4))
    facteurs.loc[[0, 1], "score"] = [np.nan, np.inf]
    facteurs.loc[2, ["exclu", "motifs"]] = [True, "Marge brute absente"]
    univers.loc[3, ["eligible", "motif_exclusion"]] = [False, "Ticker Yahoo introuvable"]
    facteurs = facteurs.drop(index=4, columns=["pays", "secteur"])
    univers.loc[5, "pays"] = ""
    p = build_garp_portfolio(AS_OF, factor_table=facteurs, universe=univers)
    raisons = p.excluded.set_index("id")["reason"]
    assert set(raisons.index) == set(univers.loc[:5, "id"])
    for i, motif in enumerate([
        "Score GARP", "Score GARP", "Marge brute absente", "Ticker Yahoo introuvable",
        "absent de la table GARP", "Pays manquant",
    ]):
        assert motif in raisons[univers.loc[i, "id"]]
    assert p.params["n_effective"] == 10
    assert p.weights.iloc[0]["sector"] == univers.loc[6, "secteur"]
    assert any("6 titre(s) exclu(s)" in msg for msg in p.warnings)


def test_jointure_preserve_metadonnees_facteurs_et_identifiants():
    facteurs, univers = donnees((4, 4, 4, 4))
    facteurs.loc[0, "pays"] = "United Kingdom"
    univers.loc[0, "ticker"] = univers.loc[1, "ticker"]
    eligible, _, _ = get_eligible_universe(facteurs, univers, countries=["United Kingdom"])
    assert facteurs.loc[0, "id"] in eligible["id"].values
    assert eligible.iloc[0]["ticker"] == facteurs.loc[0, "ticker"]
    assert eligible.iloc[0]["pays"] == "United Kingdom"


def test_facteur_sans_isin_ni_secteur_reste_signale_sous_filtre():
    facteurs, univers = donnees()
    facteurs.loc[0, ["id", "secteur"]] = None
    eligible, excluded, warnings = get_eligible_universe(facteurs, univers, sectors=["Industrials"])
    assert len(eligible) == 11
    assert len(excluded) == 2
    assert "Titre absent de la table GARP" in excluded.iloc[0]["reason"]
    assert "ISIN manquant dans la table GARP" in excluded.iloc[1]["reason"]
    assert warnings


def test_contrainte_sectorielle_contradictoire_minimum_faisable():
    p = construire((30, 5))
    assert p.params["max_sector_weight_requested"] == 0.30
    assert p.params["max_sector_weight"] == 0.75
    assert p.weights.groupby("sector", sort=False).size().tolist() == [15, 5]
    assert any("Plafond sectoriel relâché" in msg for msg in p.warnings)


def test_determinisme_score_puis_qualite_puis_isin():
    facteurs, univers = donnees()
    facteurs.loc[:2, "score"] = 1
    facteurs.loc[:2, "rang"] = 1
    facteurs.loc[:2, "rang_qualite"] = [0.8, 0.9, 0.9]
    eligible, _, _ = get_eligible_universe(facteurs, univers)
    a, _, _, _ = select_top_n(eligible, 20, 0.3)
    b, _, _, _ = select_top_n(eligible.sample(frac=1, random_state=42), 20, 0.3)
    pd.testing.assert_frame_equal(a, b)
    assert a["id"].iloc[:3].tolist() == facteurs.loc[[1, 2, 0], "id"].tolist()
    assert a["rang"].iloc[:3].tolist() == [1, 1, 1]


def test_top_n_elimine_les_tickers_en_double_et_prend_le_candidat_suivant():
    facteurs, univers = donnees()
    facteurs.loc[:1, ["ticker", "score", "rang"]] = ["KESKOB.HE", 1.0, 1]
    facteurs.loc[:1, "rang_qualite"] = [0.8, 0.9]
    univers.loc[:1, "ticker"] = "KESKOB.HE"

    p = build_garp_portfolio(AS_OF, factor_table=facteurs, universe=univers)

    assert p.params["n_effective"] == 20
    assert p.weights["ticker"].is_unique
    assert p.weights.loc[p.weights.ticker.eq("KESKOB.HE"), "id"].item() == facteurs.loc[1, "id"]
    assert p.weights.loc[p.weights.sector.eq("Industrials"), "id"].tolist() == facteurs.loc[1:6, "id"].tolist()
    assert any("doublon" in msg and "KESKOB.HE" in msg for msg in p.warnings)


def test_apply_weight_caps_redistribue_proportionnellement_apres_saturations():
    weights = pd.Series([0.65, 0.20, 0.08, 0.05, 0.02], index=list("abcde"))
    sectors = pd.Series({"e": "C", "d": "C", "c": "B", "b": "A", "a": "A"})
    ajustes, plafond_titre, plafond_secteur, warnings = apply_weight_caps(weights, sectors, 0.38, 0.50)
    assert list(ajustes.index) == list(weights.index)
    assert ajustes.tolist() == pytest.approx([0.38, 0.12, 0.50 * 8 / 15, 0.50 * 5 / 15, 0.50 * 2 / 15])
    assert ajustes.sum() == pytest.approx(1, abs=1e-9)
    assert (plafond_titre, plafond_secteur) == (0.38, 0.50)
    assert not warnings
    assert weights.loc["a"] == 0.65


def test_apply_weight_caps_conserve_les_proportions_si_plafonds_larges():
    weights = pd.Series([14.0, 2.0, 4.0])
    sectors = pd.Series(["A", "A", "B"])
    ajustes, _, _, _ = apply_weight_caps(weights, sectors, 1, 1)
    assert ajustes.tolist() == pytest.approx([0.7, 0.1, 0.2])


def test_apply_weight_caps_repartit_le_solde_si_les_poids_positifs_saturent():
    weights = pd.Series([1.0, 0.0, 0.0])
    sectors = pd.Series(["A", "B", "C"])
    ajustes, _, _, warnings = apply_weight_caps(weights, sectors, 0.40, 0.50)
    assert ajustes.tolist() == pytest.approx([0.4, 0.3, 0.3])
    assert any("poids initial nul" in msg for msg in warnings)


def test_apply_weight_caps_rejette_des_plafonds_infaisables():
    with pytest.raises(ValueError, match="Plafonds incompatibles"):
        apply_weight_caps(pd.Series([0.5, 0.5]), pd.Series(["A", "A"]), 0.5, 0.75)


@pytest.mark.parametrize("poids", [[0.0, 0.0], [1.0, -0.1], [1.0, np.nan]])
def test_apply_weight_caps_rejette_des_poids_invalides(poids):
    with pytest.raises(ValueError, match="Les poids doivent"):
        apply_weight_caps(pd.Series(poids), pd.Series(["A", "B"]), 0.9, 0.9)


def test_validation_detecte_erreurs_de_poids_et_de_filtre():
    p = construire()
    with pytest.raises(ValueError, match="hors des secteurs ou pays"):
        validate_weights(p, {"sectors": ["Industrials"]})
    with pytest.raises(ValueError, match="somme"):
        validate_weights(replace(p, weights=p.weights.assign(weight_garp=0.04)), {})
    with pytest.raises(ValueError, match="non négatifs"):
        validate_weights(replace(p, weights=p.weights.assign(weight_garp=-0.05)), {})
    with pytest.raises(ValueError, match="ISIN unique"):
        validate_weights(replace(p, weights=p.weights.assign(id=p.weights.iloc[0]["id"])), {})
    for param, match in (("max_stock_weight", "titre"), ("max_sector_weight", "sectoriel")):
        with pytest.raises(ValueError, match=f"plafond.*{match}"):
            validate_weights(replace(p, params={**p.params, param: 0.01}), {})


def test_reutilise_le_filtre_m1_et_charge_seulement_les_entrees_absentes(monkeypatch):
    facteurs, univers = donnees()
    appels = []
    filtrer = m1_garp.filtrer

    def facteurs_a_date(as_of):
        appels.append(("facteurs", as_of))
        return facteurs

    def univers_courant():
        appels.append(("univers",))
        return univers

    def filtre(table, secteurs=None, pays=None):
        appels.append(("filtre", secteurs, pays))
        return filtrer(table, secteurs, pays)

    monkeypatch.setattr(m1_garp, "get_factor_table", facteurs_a_date)
    monkeypatch.setattr(m1_data, "get_universe", univers_courant)
    monkeypatch.setattr(m1_garp, "filtrer", filtre)

    build_garp_portfolio(AS_OF, sectors=[], countries=["France"], universe=univers)
    assert appels == [
        ("univers",), ("facteurs", AS_OF), ("filtre", [], ["France"]), ("filtre", [], ["France"]),
    ]
    appels.clear()
    build_garp_portfolio(AS_OF, factor_table=facteurs)
    assert appels == [("univers",), ("filtre", None, None), ("filtre", None, None)]
    appels.clear()
    build_garp_portfolio(AS_OF, factor_table=facteurs, universe=univers)
    assert appels == [("filtre", None, None), ("filtre", None, None)]


def test_chargement_reel_dedoublonne_les_series_yahoo_et_conserve_les_isin(monkeypatch):
    facteurs, reference = donnees()
    reference["devise"] = "EUR"
    reference.loc[1, "ticker"] = reference.loc[0, "ticker"]
    facteurs.loc[1, "ticker"] = reference.loc[0, "ticker"]
    comptes = pd.DataFrame()
    meta = pd.DataFrame({"devise_cours": ["GBp"], "devise_comptes": ["USD"]})
    cours = pd.DataFrame(columns=reference["ticker"].unique())
    fx = pd.DataFrame()

    def fondamentaux(symboles):
        assert symboles == cours.columns.tolist()
        return comptes, meta

    def prix(symboles):
        assert symboles == cours.columns.tolist()
        return cours

    def change(devises):
        assert devises == {"EUR", "GBP", "USD"}
        return fx

    def facteurs_complets(u, c, m, p, taux, as_of):
        assert u is reference and c is comptes and m is meta and p is cours and taux is fx
        assert as_of == AS_OF
        return facteurs

    monkeypatch.setattr(m1_data, "get_universe", lambda: reference)
    monkeypatch.setattr(m1_data, "get_fundamentals", fondamentaux)
    monkeypatch.setattr(m1_data, "get_prices", prix)
    monkeypatch.setattr(m1_data, "get_fx", change)
    monkeypatch.setattr(m1_garp, "calculer_facteurs", facteurs_complets)

    p = build_garp_portfolio(AS_OF, universe=reference.iloc[:10])
    assert len(p.weights) == p.params["n_effective"] == 9
    assert p.weights["id"].tolist() == reference.loc[[0, *range(2, 10)], "id"].tolist()
    assert p.weights["ticker"].is_unique
    assert any("Ticker Yahoo partagé" in msg for msg in p.warnings)
    assert any("N réduit à 9" in msg for msg in p.warnings)


def test_date_incompatible_et_n_hors_bornes():
    facteurs, univers = donnees()
    with pytest.raises(ValueError, match="correspondre à as_of"):
        build_garp_portfolio("2026-11-14", factor_table=facteurs, universe=univers)
    for n in (9, 31, 20.5):
        with pytest.raises(ValueError, match="entre 10 et 30"):
            construire(n=n)


def test_historique_conserve_avertissement_du_membre_1():
    facteurs, univers = donnees()
    facteurs["avertissement"] = m1_garp.AVERTISSEMENT_HISTORIQUE
    p = build_garp_portfolio(AS_OF, factor_table=facteurs, universe=univers)
    assert p.warnings == [m1_garp.AVERTISSEMENT_HISTORIQUE]


def tilts_synthetiques():
    return pd.Series({"Industrials": 0.6, "Information Technology": -0.6,
                      "Health Care": -0.1, "Utilities": 0.1})


def construire_macro(repartition=(5, 5, 5, 5), **kwargs):
    facteurs, univers = donnees(repartition)
    kwargs.setdefault("sector_tilts", tilts_synthetiques())
    return build_portfolio(AS_OF, factor_table=facteurs, universe=univers, **kwargs)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_macro_formule_long_only_et_somme(lam):
    p = construire_macro(lam=lam, max_sector_weight=0.6)
    w = p.weights
    bruts = w.weight_garp * (1 + lam * w.sector_tilt)
    assert w.weight_garp_macro.tolist() == pytest.approx((bruts / bruts.sum()).tolist())
    assert w.weight_garp_macro.sum() == pytest.approx(1, abs=1e-9)
    assert (w.weight_garp_macro >= 0).all()
    assert w.weight_diff.tolist() == pytest.approx((w.weight_garp_macro - w.weight_garp).tolist())
    assert p.params["lam"] == lam
    assert p.params["macro_mode"] == "live"
    assert not p.warnings


def test_lambda_zero_reproduit_garp_exactement_avec_plafonds_relaches():
    p = construire_macro((3, 4), lam=0)
    np.testing.assert_array_equal(p.weights.weight_garp_macro, p.weights.weight_garp)
    np.testing.assert_array_equal(p.weights.weight_diff, 0)
    assert p.params["max_stock_weight"] == pytest.approx(1 / 7)
    assert p.params["max_sector_weight"] == pytest.approx(4 / 7)


def test_macro_conserve_positions_scores_filtres_et_exclusions():
    facteurs, univers = donnees()
    facteurs.loc[0, "score"] = np.nan
    filtres = {"sectors": ["Industrials", "Technology", "Utilities"], "countries": ["France", "Germany"]}
    entrees = {"factor_table": facteurs, "universe": univers, **filtres}
    garp = build_garp_portfolio(AS_OF, **entrees)
    macro = build_portfolio(AS_OF, sector_tilts=tilts_synthetiques(), **entrees)
    pd.testing.assert_frame_equal(macro.weights[["id", "garp_score", "weight_garp"]],
                                  garp.weights[["id", "garp_score", "weight_garp"]])
    pd.testing.assert_frame_equal(macro.excluded, garp.excluded)
    assert macro.warnings[:len(garp.warnings)] == garp.warnings
    assert set(macro.weights.country) <= set(filtres["countries"])
    assert set(macro.weights.sector) <= set(filtres["sectors"])
    assert macro.params["lam"] == 0.5
    assert macro.weights.columns.tolist() == [
        "id", "ticker", "name", "country", "sector", "sector_gics", "garp_score", "sector_tilt",
        "weight_garp", "weight_garp_macro", "weight_diff",
    ]


def test_tilt_direction_et_monotonie_hors_plafonds():
    parts = [
        construire_macro(lam=lam, max_sector_weight=0.6).weights.groupby("sector").weight_garp_macro.sum()
        for lam in (0, 0.5, 1)
    ]
    assert parts[0]["Industrials"] < parts[1]["Industrials"] < parts[2]["Industrials"]
    assert parts[0]["Technology"] > parts[1]["Technology"] > parts[2]["Technology"]


@pytest.mark.parametrize(("titre", "secteur"), [(0.10, 0.30), (0.06, 0.60)])
def test_macro_respecte_les_plafonds_et_signale_attenuation(titre, secteur):
    p = construire_macro(lam=1, max_stock_weight=titre, max_sector_weight=secteur)
    w = p.weights
    assert w.weight_garp_macro.max() <= titre + 1e-9
    assert w.groupby("sector").weight_garp_macro.sum().max() <= secteur + 1e-9
    assert w.weight_garp_macro.sum() == pytest.approx(1, abs=1e-9)
    assert any("atténué" in msg for msg in p.warnings)


def test_jointure_macro_mappage_gics_et_tilts_neutres_avertis():
    garp = pd.DataFrame({"sector": ["Technology", "Industrials", "Secteur inconnu", "Utilities"]})
    tilts = pd.Series({"Information Technology": 0.8, "Utilities": np.nan})
    table, warnings = attach_sector_tilts(garp, AS_OF, sector_tilts=tilts)
    assert table["sector"].tolist() == garp["sector"].tolist()
    assert table["sector_gics"].iloc[0] == "Information Technology"
    assert pd.isna(table["sector_gics"].iloc[2])
    assert table["sector_tilt"].tolist() == [0.8, 0.0, 0.0, 0.0]
    assert any("Secteur inconnu" in msg for msg in warnings)
    assert any("Industrials" in msg and "Utilities" in msg for msg in warnings)
    assert list(garp.columns) == ["sector"]


def test_telecommunications_recoit_le_tilt_communication_services_sans_avertissement():
    garp = pd.DataFrame({"sector": ["Telecommunications"]})
    tilts = pd.Series({"Communication Services": 0.35})
    table, warnings = attach_sector_tilts(garp, AS_OF, sector_tilts=tilts)
    assert table.loc[0, "sector"] == "Telecommunications"
    assert table.loc[0, "sector_gics"] == "Communication Services"
    assert table.loc[0, "sector_tilt"] == 0.35
    assert not warnings


def test_macro_data_error_donne_exactement_garp(monkeypatch):
    def indisponible(as_of, series=None, mode="live"):
        assert as_of == AS_OF and series is None and mode == "live"
        raise me.MacroDataError("panne de source")

    monkeypatch.setattr(me, "get_sector_tilts", indisponible)
    p = construire_macro(lam=1, sector_tilts=None)
    np.testing.assert_array_equal(p.weights.weight_garp_macro, p.weights.weight_garp)
    np.testing.assert_array_equal(p.weights.sector_tilt, 0)
    assert any("Données macro indisponibles" in msg for msg in p.warnings)


def test_macro_poids_bruts_tous_nuls_donne_exactement_garp():
    p = construire_macro(lam=1, sector_tilts=tilts_synthetiques().mul(0).sub(1))
    np.testing.assert_array_equal(p.weights.weight_garp_macro, p.weights.weight_garp)
    assert any("bruts sont tous nuls" in msg for msg in p.warnings)


def test_macro_serie_demo_injectee_au_moteur_m2_a_la_meme_date(monkeypatch):
    as_of = "2025-12-31"
    facteurs, univers = donnees()
    donnees_macro = me.generate_demo_macro_series(seed=1, end=as_of)
    get_tilts = me.get_sector_tilts
    reference = get_tilts(as_of, series=donnees_macro, mode="demo")
    appels = []

    def calcul(as_of, series=None, mode="live"):
        appels.append((as_of, mode))
        assert series is donnees_macro
        return get_tilts(as_of, series=series, mode=mode)

    monkeypatch.setattr(me, "get_sector_tilts", calcul)
    entrees = {"factor_table": facteurs.assign(date=as_of), "universe": univers,
               "macro_series": donnees_macro, "macro_mode": "demo"}
    p = build_portfolio(pd.Timestamp(as_of), **entrees)
    assert appels == [(as_of, "demo")]
    assert p.params["as_of"] == as_of and p.params["macro_mode"] == "demo"
    assert p.weights.sector_tilt.tolist() == p.weights.sector_gics.map(reference).tolist()
    pd.testing.assert_frame_equal(p.weights, build_portfolio(as_of, sector_tilts=reference, **entrees).weights)
    assert appels == [(as_of, "demo")]


def test_macro_deterministe_quels_que_soient_les_ordres_d_entree():
    facteurs, univers = donnees()
    tilts = tilts_synthetiques()
    a = build_portfolio(AS_OF, lam=1, factor_table=facteurs, universe=univers, sector_tilts=tilts)
    b = build_portfolio(AS_OF, lam=1, factor_table=facteurs.sample(frac=1, random_state=3),
                        universe=univers.sample(frac=1, random_state=2), sector_tilts=tilts.iloc[::-1])
    pd.testing.assert_frame_equal(a.weights, b.weights)
    assert a.params == b.params
    assert a.warnings == b.warnings


def test_macro_portefeuille_vide(monkeypatch):
    def calcul(*args, **kwargs):
        pytest.fail("Un portefeuille vide n'a pas besoin de collecte macro.")

    monkeypatch.setattr(me, "get_sector_tilts", calcul)
    p = build_portfolio(AS_OF, factor_table=pd.DataFrame(), universe=pd.DataFrame())
    assert p.weights.empty and "weight_garp_macro" in p.weights
    assert any("Univers éligible vide" in msg for msg in p.warnings)


@pytest.mark.parametrize("lam", [-0.1, 1.1, np.nan])
def test_macro_lambda_hors_bornes(lam):
    with pytest.raises(ValueError, match="lam doit"):
        construire_macro(lam=lam)
