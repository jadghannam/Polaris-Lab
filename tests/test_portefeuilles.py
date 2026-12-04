# -*- coding: utf-8 -*-
"""Portefeuilles enregistres : creation, liste, remplacement, ecart, suppression."""

import pandas as pd
import pytest

from polaris_lab import portefeuilles as pf

PARAMS = {"secteurs": ["Utilities", "Energy"], "pays": [], "n": 15, "macro": True, "lam": 0.5,
          "plafond_titre": 10, "plafond_secteur": 30, "horizon": 252, "societe": "EN.PA"}


def compo(tickers):
    return pd.DataFrame({"id": [f"ID{t}" for t in tickers], "ticker": tickers, "name": tickers,
                         "sector": "Energy", "country": "France",
                         "weight_garp": 1 / len(tickers), "weight_garp_macro": 1 / len(tickers),
                         "garp_score": 0.9})


def test_enregistrer_puis_charger(tmp_path):
    enr = pf.enregistrer("  Défensif Europe  ", PARAMS, compo(["A", "B"]), "2026-12-02",
                         {"n_effectif": 2}, dossier=tmp_path)
    assert enr["nom"] == "Défensif Europe"
    assert (tmp_path / "defensif_europe.json").exists()
    relu = pf.charger("Défensif Europe", tmp_path)
    # La societe suivie ne fait pas partie du portefeuille ; les listes sont triees.
    assert "societe" not in relu["parametres"]
    assert relu["parametres"]["secteurs"] == ["Energy", "Utilities"]
    assert pf.composition(relu)["ticker"].tolist() == ["A", "B"]
    assert list(pf.composition(relu).columns) == pf.COLONNES


def test_remplacer_garde_la_date_de_creation(tmp_path):
    premier = pf.enregistrer("P", PARAMS, compo(["A"]), "2026-12-01", dossier=tmp_path)
    second = pf.enregistrer("P", {**PARAMS, "n": 20}, compo(["A", "C"]), "2026-12-02", dossier=tmp_path)
    assert second["cree_le"] == premier["cree_le"]
    assert [x["nom"] for x in pf.lister(tmp_path)] == ["P"]
    assert pf.charger("P", tmp_path)["parametres"]["n"] == 20


def test_parametres_comparables():
    autre_ordre = {**PARAMS, "secteurs": ["Energy", "Utilities"], "lam": 0.5000001, "societe": None}
    assert pf.parametres(PARAMS) == pf.parametres(autre_ordre)
    assert pf.parametres(PARAMS) != pf.parametres({**PARAMS, "n": 16})


def test_ecart_entrees_sorties(tmp_path):
    enr = pf.enregistrer("P", PARAMS, compo(["A", "B", "C"]), "2026-12-01", dossier=tmp_path)
    assert pf.ecart(enr, compo(["B", "C", "D"])) == {"entrees": ["D"], "sorties": ["A"]}


def test_supprimer_et_nom_vide(tmp_path):
    pf.enregistrer("P", PARAMS, compo(["A"]), "2026-12-01", dossier=tmp_path)
    assert pf.supprimer("P", tmp_path)
    assert not pf.supprimer("P", tmp_path)
    assert pf.lister(tmp_path) == []
    with pytest.raises(ValueError):
        pf.enregistrer("   ", PARAMS, compo(["A"]), "2026-12-01", dossier=tmp_path)


def test_renommer(tmp_path):
    pf.enregistrer("Ancien", PARAMS, compo(["A"]), "2026-12-01", dossier=tmp_path)
    pf.enregistrer("Autre", PARAMS, compo(["B"]), "2026-12-01", dossier=tmp_path)
    with pytest.raises(ValueError):
        pf.renommer("Ancien", "autre", tmp_path)          # meme fichier qu'« Autre »
    pf.renommer("Ancien", "ANCIEN", tmp_path)              # simple changement de casse
    assert pf.charger("ancien", tmp_path)["nom"] == "ANCIEN"
    pf.renommer("ANCIEN", "Nouveau nom", tmp_path)
    assert sorted(x["nom"] for x in pf.lister(tmp_path)) == ["Autre", "Nouveau nom"]


def test_repartition_sectorielle(tmp_path):
    c = compo(["A", "B"]).assign(sector=["Energy", "Utilities"], weight_garp_macro=[0.7, 0.3])
    enr = pf.enregistrer("P", PARAMS, c, "2026-12-01", dossier=tmp_path)
    assert pf.repartition_sectorielle(enr).round(2).to_dict() == {"Energy": 0.7, "Utilities": 0.3}


def test_fichier_illisible_ignore(tmp_path):
    (tmp_path / "casse.json").write_text("{pas du json", encoding="utf-8")
    pf.enregistrer("P", PARAMS, compo(["A"]), "2026-12-01", dossier=tmp_path)
    assert [x["nom"] for x in pf.lister(tmp_path)] == ["P"]
