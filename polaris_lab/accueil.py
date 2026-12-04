# -*- coding: utf-8 -*-
"""
Page d'accueil (cockpit) : trois chiffres pour situer, puis les quatre
sections avec toutes leurs fonctions, chacune a un clic.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from . import m1_garp
from . import ui_commun as ui

# Section -> (icone, phrase, [(cle de page, libelle)])
SECTIONS = [
    ("Sélection", ":material/filter_list:",
     "Classer les 600 valeurs du STOXX Europe 600 sur la qualité et la valorisation.",
     [("classement", "Classement GARP"), ("carte", "Carte qualité / valorisation"),
      ("donnees", "Qualité des données"), ("methode", "Méthode de classement")]),
    ("Analyse société", ":material/apartment:",
     "Étudier un titre : ratios, pairs du secteur et cours.",
     [("fiche", "Fiche société"), ("pairs", "Comparaison aux pairs"), ("cours", "Cours contre l'indice")]),
    ("Macro", ":material/public:",
     "Lire la conjoncture de la zone euro et ses préférences sectorielles.",
     [("diagnostic", "Diagnostic"), ("indicateurs", "Indicateurs"), ("scores", "Scores sectoriels"),
      ("historique", "Historique des scores"), ("robustesse", "Robustesse"), ("methodo_macro", "Méthodologie")]),
    ("Portefeuille", ":material/donut_small:",
     "Construire les portefeuilles GARP et GARP + Macro, les enregistrer, mesurer leur risque, les tester.",
     [("mes_portefeuilles", "Mes portefeuilles"), ("construction", "Construction"),
      ("expositions", "Expositions"), ("tilts", "Tilts macro"), ("risque", "Risque"),
      ("backtest", "Backtest"), ("methodo_portefeuille", "Méthodologie")]),
]


def _regime() -> str:
    """Regime macro du jour, sans bloquer l'accueil si les sources tardent."""
    try:
        from polaris_module2.macro import macro_dashboard as md
        from polaris_module2.macro import macro_engine as me
        df, _ = md._load("live")
        return me.get_macro_regime(pd.Timestamp.today().normalize(), series=df)["regime"]
    except Exception:                                   # noqa: BLE001
        return "indisponible"


def page_accueil():
    st.title("Polaris Lab")
    st.caption("Sélection factorielle d'actions européennes, lecture macroéconomique, construction "
               "de portefeuille et backtest. Projet Python · M2 222 Asset Management · Dauphine-PSL.")

    t = ui.table()
    c = st.columns(3)
    if t is not None:
        cv = m1_garp.couverture(t)
        meilleur = t[t["score"].notna()].iloc[0]
        c[0].metric("Univers classé", f"{cv['classes']} / {cv['titres']}",
                    help="Titres du STOXX Europe 600 classés ; les autres gardent leur motif d'exclusion.")
        c[1].metric("Meilleur score GARP", meilleur["nom"].title())
    # Le regime macro se remplit en dernier : les sections s'affichent sans
    # attendre le telechargement des series (une minute la premiere fois).
    case_regime = c[2].empty()
    case_regime.metric("Régime macro", "…")

    st.write("")
    lignes = [SECTIONS[:2], SECTIONS[2:]]
    for ligne in lignes:
        colonnes = st.columns(2)
        for col, (titre, icone, phrase, fonctions) in zip(colonnes, ligne):
            with col.container(border=True):
                st.markdown(f"#### {icone} {titre}")
                st.caption(phrase)
                a, b = st.columns(2)
                for i, (cle, libelle) in enumerate(fonctions):
                    with (a if i % 2 == 0 else b):
                        ui.lien(cle, libelle)
    st.caption("Les réglages (filtres, nombre de titres, intensité macro) s'ouvrent avec le bouton "
               "Paramètres en haut de chaque page et valent pour toutes les pages.")
    case_regime.metric("Régime macro", _regime())
