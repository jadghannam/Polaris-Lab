# -*- coding: utf-8 -*-
"""
POLARIS - Equity Research & Portfolio Construction Lab
M2 222 Asset Management, Universite Paris-Dauphine - PSL

    python -m pip install -r requirements.txt
    streamlit run app.py

Une page d'accueil, puis quatre sections dont chaque fonction est une page,
accessible en un clic depuis la barre laterale (repliable). Les calculs vivent
dans les modules et ne dependent pas de Streamlit ; ce fichier ne fait
qu'assembler la navigation.

  Selection          membre 1   polaris_lab/m1_data.py, m1_garp.py, pages_m1.py
  Analyse societe    membre 1   idem
  Macro              membre 2   polaris_module2/macro/
  Portefeuille       membre 3   polaris_lab/m3_portfolio.py, m3_page.py
                     membre 4   m4_backtest.py, polaris_lab/m4_page.py (Backtest)

Reglages communs (filtres, nombre de titres, intensite macro, plafonds) :
bouton Parametres en haut de chaque page, voir polaris_lab/ui_commun.py.
Theme : .streamlit/config.toml et polaris_lab/theme.py.
"""

from __future__ import annotations

import streamlit as st

from polaris_lab import theme

st.set_page_config(page_title="Polaris Lab", page_icon=str(theme.ASSETS / "logo_icone.svg"),
                   layout="wide", initial_sidebar_state="expanded")
theme.appliquer()

from polaris_lab import accueil, m1_data, m3_page, pages_m1, pages_portefeuilles  # noqa: E402
from polaris_lab import ui_commun as ui  # noqa: E402
from polaris_lab.m4_page import page_backtesting  # noqa: E402
from polaris_module2.macro import macro_dashboard as macro  # noqa: E402


# ------------------------------------------------- pages Portefeuille --------
def _portefeuille(titre: str, sous_titre: str, afficher):
    def page():
        t = ui.table()
        ui.bandeau(titre, sous_titre, t, portefeuille=True)
        afficher(t, ui.options_portefeuille())
    page.__name__ = "page_" + titre.lower().replace(" ", "_")
    return page


def page_vue_ensemble():
    t = ui.table()
    ui.bandeau("Vue d'ensemble",
               "Composition du portefeuille : sélection GARP équipondérée, puis ajustée par les "
               "préférences sectorielles macro.", t, portefeuille=True)
    etat = st.container()          # bandeau d'etat en haut, rempli une fois le portefeuille calcule
    c = m3_page.page_construction(t, ui.options_portefeuille())
    with etat:
        pages_portefeuilles.bandeau_etat(c)
    ui.lien("backtest", "Tester cette stratégie sur le passé", ":material/query_stats:")


def page_backtest():
    t = ui.table()
    ui.bandeau("Backtest", "Simulation trimestrielle de la stratégie avec les paramètres en cours, "
                           "comparée au STOXX Europe 600.", t, portefeuille=True)
    page_backtesting(ui.options_portefeuille(), avec_titre=False)


def page_methodo_portefeuille():
    ui.bandeau("Méthodologie du portefeuille", "Sélection, pondération, plafonds, dates et risque.",
               reglages=False)
    m3_page.page_methodologie_portefeuille()


# --------------------------------------------------------- navigation --------
def _section_portefeuille() -> str:
    enr = ui.portefeuille_actif()
    return f"Portefeuille · {enr['nom']}" if enr else "Portefeuille · non enregistré"


def P(fonction, titre, icone, cle, **kw):
    page = st.Page(fonction, title=titre, icon=icone, **kw)
    ui.PAGES[cle] = page
    return page


pages = {
    "": [P(accueil.page_accueil, "Accueil", ":material/home:", "accueil", default=True)],
    "Sélection": [
        P(pages_m1.page_classement, "Classement GARP", ":material/format_list_numbered:", "classement"),
        P(pages_m1.page_carte, "Carte qualité / valorisation", ":material/scatter_plot:", "carte"),
        P(pages_m1.page_donnees, "Qualité des données", ":material/fact_check:", "donnees"),
        P(pages_m1.page_methode, "Méthode de classement", ":material/functions:", "methode"),
    ],
    "Analyse société": [
        P(pages_m1.page_fiche, "Fiche société", ":material/apartment:", "fiche"),
        P(pages_m1.page_pairs, "Comparaison aux pairs", ":material/groups:", "pairs"),
        P(pages_m1.page_cours, "Cours contre l'indice", ":material/show_chart:", "cours"),
    ],
    "Macro": [
        P(macro.page_diagnostic, "Diagnostic", ":material/monitor_heart:", "diagnostic"),
        P(macro.page_indicateurs, "Indicateurs", ":material/timeline:", "indicateurs"),
        P(macro.page_scores, "Scores sectoriels", ":material/leaderboard:", "scores"),
        P(macro.page_historique, "Historique des scores", ":material/history:", "historique"),
        P(macro.page_robustesse, "Robustesse", ":material/troubleshoot:", "robustesse"),
        P(macro.page_methodologie, "Méthodologie macro", ":material/menu_book:", "methodo_macro"),
    ],
    "Portefeuilles": [
        P(pages_portefeuilles.page_mes_portefeuilles, "Mes portefeuilles", ":material/grid_view:",
          "mes_portefeuilles"),
    ],
    # Le titre de la section nomme le portefeuille sur lequel portent ses pages.
    _section_portefeuille(): [
        P(page_vue_ensemble, "Vue d'ensemble", ":material/donut_small:", "vue"),
        P(_portefeuille("Expositions", "Poids par secteur et par pays, écarts à l'indice, concentration.",
                        m3_page.page_expositions), "Expositions", ":material/pie_chart:", "expositions"),
        P(_portefeuille("Tilts macro", "Comment les signaux macro déplacent le poids de chaque secteur.",
                        m3_page.page_tilts_macro), "Tilts macro", ":material/tune:", "tilts"),
        P(_portefeuille("Risque", "Volatilité, contributions au risque et indicateurs de perte.",
                        m3_page.page_risque), "Risque", ":material/warning:", "risque"),
        P(page_backtest, "Backtest", ":material/query_stats:", "backtest"),
        P(page_methodo_portefeuille, "Méthodologie", ":material/menu_book:", "methodo_portefeuille"),
    ],
}

navigation = st.navigation(pages, position="sidebar", expanded=True)
ui.afficher_notifications()

with st.sidebar:
    if st.button("Rafraîchir les données", icon=":material/refresh:", use_container_width=True,
                 help=f"Univers STOXX Europe 600, benchmark {m1_data.BENCHMARK['ticker']}. "
                      "Le panneau se replie avec la flèche en haut."):
        ui.rafraichir()

navigation.run()
