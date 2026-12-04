# -*- coding: utf-8 -*-
"""Page Mes portefeuilles : guide quand la liste est vide, une carte par portefeuille sinon."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from polaris_lab import portefeuilles as pf


def page(dossier):
    from pathlib import Path

    from polaris_lab import pages_portefeuilles
    from polaris_lab import portefeuilles as pf

    pf.DOSSIER = Path(dossier)
    pages_portefeuilles.page_mes_portefeuilles()


def test_guide_quand_aucun_portefeuille(tmp_path):
    app = AppTest.from_function(page, args=(str(tmp_path),)).run()
    assert not app.exception
    assert any(b.label == "Créer mon premier portefeuille" for b in app.button)


def test_une_carte_par_portefeuille(tmp_path):
    params = {"secteurs": [], "pays": [], "n": 15, "macro": True, "lam": 0.5,
              "plafond_titre": 10, "plafond_secteur": 30, "horizon": 252}
    compo = pd.DataFrame({"id": ["I1", "I2"], "ticker": ["A", "B"], "name": ["A", "B"],
                          "sector": ["Energy", "Utilities"], "country": ["France", "Italy"],
                          "weight_garp": [0.5, 0.5], "weight_garp_macro": [0.6, 0.4]})
    for nom in ("Défensif", "Croissance"):
        pf.enregistrer(nom, params, compo, "2026-12-04", dossier=tmp_path)
    app = AppTest.from_function(page, args=(str(tmp_path),)).run()
    assert not app.exception
    assert [b.label for b in app.button].count("Ouvrir") == 2
    assert not any(b.label == "Créer mon premier portefeuille" for b in app.button)
