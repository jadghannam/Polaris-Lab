# -*- coding: utf-8 -*-
"""Tests du membre 1, sans reseau : donnees fictives construites ici.

    python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from polaris_lab import m1_data, m1_garp as g

AS_OF = "2026-11-12"


def jeu(n_extra: int = 0):
    """Six titres fictifs, deux secteurs, une banque, un cas en pence."""
    u = pd.DataFrame({
        "id": [f"FR000000000{i}" for i in range(6)],
        "ticker": ["A.PA", "B.PA", "C.L", "D.DE", "E.PA", "F.PA"],
        "nom": list("ABCDEF"), "pays": ["France", "France", "United Kingdom", "Germany", "France", "France"],
        "secteur": ["Industrials", "Industrials", "Industrials", "Technology", "Technology", "Financials"],
        "devise": ["EUR", "EUR", "GBP", "EUR", "EUR", "EUR"], "poids_indice": [.2, .2, .2, .2, .1, .1],
        "eligible": True, "motif_exclusion": ""})
    comptes = pd.DataFrame({
        "ticker": u["ticker"], "fin_exercice": "2025-12-31",
        "ca": [100, 200, 150, 300, 120, 500.], "cout_ventes": [60, 100, 90, 60, 30, np.nan],
        "marge_brute": [40, 100, 60, 240, 90, np.nan], "resultat_net": [5, 20, 8, 60, 10, 50.],
        "ebit": [8, 30, 12, 80, 15, np.nan], "actif_total": [200, 400, 300, 600, 300, 5000.],
        "fonds_propres": [100, 100, 150, 300, -10, 400.], "dette_totale": [50, 100, 60, 0, 20, 0.],
        "tresorerie": [10, 20, 10, 50, 5, 0.], "actions": [10, 10, 10, 10, 10, 10.]})
    meta = pd.DataFrame({"ticker": u["ticker"], "devise_comptes": ["EUR", "EUR", "GBP", "EUR", "EUR", "EUR"],
                         "devise_cours": ["EUR", "EUR", "GBp", "EUR", "EUR", "EUR"], "collecte_le": AS_OF})
    jours = pd.date_range("2026-11-01", AS_OF)
    # C.L cote 1 500 pence = 15 GBP
    cours = pd.DataFrame({"A.PA": 20., "B.PA": 40., "C.L": 1500., "D.DE": 100., "E.PA": 10., "F.PA": 50.},
                         index=jours)
    fx = pd.DataFrame({"GBP": 0.85, "EUR": 1.0}, index=jours)
    return u, comptes, meta, cours, fx


def table(conv="mixte"):
    return g.calculer_facteurs(*jeu(), AS_OF, conv)


def test_facteurs_calcules_a_la_main():
    t = table().set_index("ticker")
    assert t.loc["A.PA", "gpa"] == pytest.approx(40 / 200)
    assert t.loc["A.PA", "bm"] == pytest.approx(100 / (20 * 10))


def test_pence_et_change():
    # 1 500 pence = 15 GBP = 15 / 0.85 EUR ; comptes en GBP convertis aussi
    t = table().set_index("ticker")
    cap = 15 / 0.85 * 10
    assert t.loc["C.L", "capitalisation_eur"] == pytest.approx(cap)
    assert t.loc["C.L", "bm"] == pytest.approx((150 / 0.85) / cap)


def test_exclusions_avec_motif_sans_plantage():
    t = table().set_index("ticker")
    assert t.loc["E.PA", "exclu"] and "fonds propres" in t.loc["E.PA", "motifs"]
    assert t.loc["F.PA", "exclu"] and "financier" in t.loc["F.PA", "motifs"]
    assert pd.isna(t.loc["E.PA", "score"]) and pd.isna(t.loc["F.PA", "score"])
    assert t["score"].notna().sum() == 4


def test_score_est_la_moyenne_des_deux_rangs():
    t = table()
    ok = t[t["score"].notna()]
    assert np.allclose(ok["score"], 0.5 * ok["rang_qualite"] + 0.5 * ok["rang_valorisation"])
    assert ok["rang"].min() == 1


def test_convention_mixte_ajuste_le_gpa_du_secteur():
    t = table().set_index("ticker")
    med_ind = np.median([40 / 200, 100 / 400, 60 / 300])
    assert t.loc["A.PA", "gpa_ajuste"] == pytest.approx(40 / 200 - med_ind)


def test_les_trois_conventions_tournent():
    for c in g.CONVENTIONS:
        assert table(c)["score"].notna().sum() == 4
    with pytest.raises(ValueError):
        table("inconnue")


def test_filtres_ne_modifient_pas_les_scores():
    t = table()
    f = g.filtrer(t, secteurs=["Industrials"], pays=["France"])
    ref = t.set_index("ticker").loc[f["ticker"], "score"]
    assert list(f["score"]) == list(ref)
    assert set(f["secteur"]) == {"Industrials"} and set(f["pays"]) == {"France"}


def test_point_in_time_comptes_non_publies_ignores():
    u, comptes, meta, cours, fx = jeu()
    # A la date du 01/03/2026, l'exercice 2025 (clos le 31/12) n'est pas encore
    # publie (cloture + 120 jours) : aucun titre ne doit etre classe.
    cours2 = pd.DataFrame(20., index=pd.date_range("2026-02-01", "2026-03-01"), columns=cours.columns)
    t = g.calculer_facteurs(u, comptes, meta, cours2, fx.reindex(cours2.index).ffill().bfill(), "2026-03-01")
    assert t["score"].notna().sum() == 0
    assert t["motifs"].str.contains("aucun exercice publie").all()


def test_bm_implausible_exclu():
    u, comptes, meta, cours, fx = jeu()
    meta.loc[meta["ticker"] == "C.L", "devise_cours"] = "GBP"   # erreur d'unite : x100
    cours["C.L"] = 15.0 / 100                                   # cours lu cent fois trop bas
    t = g.calculer_facteurs(u, comptes, meta, cours, fx, AS_OF).set_index("ticker")
    assert t.loc["C.L", "exclu"] and "implausible" in t.loc["C.L", "motifs"]


def test_expliquer_score():
    lignes = g.expliquer_score(table(), "A.PA")
    assert any("GP/A" in l for l in lignes) and any("Score" in l for l in lignes)


def test_fiche_entreprise_et_pairs():
    p = g.get_company_profile("A.PA", table())
    assert p["identite"]["ticker"] == "A.PA"
    assert set(p["pairs"]["ticker"]) == {"B.PA", "C.L"}
    assert "comptes" in p["provenance"]


def test_lecture_constituants_dws():
    texte = ("ShareClass ISIN;Constituent ISIN;Constituent Name;Constituent Country;"
             "Constituent Currency ISO Code;Constituent Weighting;Constituent Rating;"
             "Constituent Main Exchange Name;Constituent Industry Classification Name\n"
             "LU0328475792;NL0010273215;ASML HOLDING;Netherlands;EUR;0.0386;Baa2;Euronext Amsterdam;Technology\n"
             "LU0328475792;CH1499059983;ROCHE PS PAR AG;Switzerland;CHF;0.0223;;;unknown\n"
             "LU0328475792;_CURRENCYZAR;SOUTH AFRICAN RAND;South Africa;ZAR;0.0000000421;;;unknown\n")
    u = m1_data.lire_constituants(texte)
    assert list(u["id"]) == ["NL0010273215", "CH1499059983"]
    assert pd.isna(u.loc[u["id"] == "CH1499059983", "secteur"]).all()


def test_choix_du_ticker_par_place():
    quotes = [{"symbol": "ASML", "exchange": "NMS", "quoteType": "EQUITY"},
              {"symbol": "ASML.AS", "exchange": "AMS", "quoteType": "EQUITY"}]
    assert m1_data._choisir_ticker(quotes, "Euronext Amsterdam") == "ASML.AS"


def test_comparer_conventions_avec_tickers_vides():
    """Des titres sans ticker Yahoo (vides, donc en double) ne doivent pas
    faire echouer la comparaison : l'alignement se fait sur l'ISIN."""
    t = table()
    t.loc[t.index[-2:], "ticker"] = None
    comp = g.comparer_conventions(t, n=3)
    assert list(comp["convention"]) == list(g.CONVENTIONS)
    retenue = comp.set_index("convention").loc[g.CONVENTION]
    assert retenue["spearman_vs_retenue"] == pytest.approx(1.0)


def test_second_passage_borne_et_titres_reportes(monkeypatch, tmp_path):
    """Quand le second passage depasse son delai, les titres restants ne sont
    pas notes comme essayes : ils sont repris au chargement suivant."""
    import types
    import time as vrai_time

    appels = []

    def comptes(t):
        appels.append(t)
        if t == "A.PA":
            return [{"ticker": t, "fin_exercice": "2025-12-31", "ca": 1.0}], {"ticker": t}
        raise RuntimeError("429 Too Many Requests")

    monkeypatch.setattr(m1_data, "CACHE", tmp_path)
    monkeypatch.setattr(m1_data, "comptes_d_un_titre", comptes)
    monkeypatch.setattr(m1_data, "time", types.SimpleNamespace(sleep=lambda s: None,
                                                                 monotonic=vrai_time.monotonic))
    monkeypatch.setattr(m1_data, "DUREE_MAX_SECOND_PASSAGE", -1)   # delai deja depasse

    _, meta = m1_data.get_fundamentals(["A.PA", "B.PA"])
    assert set(meta["ticker"]) == {"A.PA"}              # B.PA reporte, pas enregistre
    assert appels.count("B.PA") == 3                    # premier passage seulement

    appels.clear()
    m1_data.get_fundamentals(["A.PA", "B.PA"])
    assert appels and set(appels) == {"B.PA"}           # B.PA repris, A.PA lu dans le cache
