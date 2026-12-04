# -*- coding: utf-8 -*-
"""
Identite visuelle commune a toutes les pages : la palette claire de la
plateforme de suivi Polaris (contenu blanc, cadre vert fonce, accents sauge).
Les couleurs de base et des graphiques sont dans .streamlit/config.toml ; ce
module garde les constantes pour les graphiques qui fixent leurs couleurs
eux-memes, et le style des cartes.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

# Palette (identique a Polaris-Suivi)
FOND = "#f6f7f4"
SURFACE = "#ffffff"
SURFACE_2 = "#f1f4ef"
LIGNE = "#e2e7df"
TEXTE = "#15201a"
TEXTE_2 = "#3f4d44"
TEXTE_3 = "#6b776f"
ACCENT = "#2f5d45"        # vert
ACCENT_FOND = "#e4eee3"
MENTHE = "#5d7f62"
SAUGE = "#9db59f"
VERT = "#1f3a2e"          # cadre de navigation
POSITIF = "#1e7b45"       # hausses uniquement
NEGATIF = "#b3261e"       # baisses uniquement
ALERTE = "#9a6400"

SEQUENCE = ["#2f5d45", "#9db59f", "#c2a878", "#6b8fa3", "#1f3a2e",
            "#5d7f62", "#d6c9a5", "#a3b8c8", "#8a7a5c", "#c9d8cb"]
DIVERGENTE = [[0.0, NEGATIF], [0.5, SURFACE_2], [1.0, POSITIF]]

ASSETS = Path(__file__).resolve().parent / "assets"

_CSS = f"""
<style>
/* Pages compactes : tout l'essentiel tient sur un ecran */
.block-container {{ padding-top: 1.4rem; padding-bottom: .6rem; max-width: 1400px; }}
/* L'en-tete Streamlit est transparent et laisse passer les clics vers le
   haut de page (bouton Parametres) ; seuls ses propres boutons restent actifs */
[data-testid="stHeader"], [data-testid="stHeader"] * {{ background: transparent; pointer-events: none; }}
[data-testid="stHeader"] button, [data-testid="stHeader"] a {{ pointer-events: auto; }}
/* Indicateur "Running / Stop" : il chevaucherait le bouton Parametres, et
   chaque calcul long affiche deja son propre message de chargement */
[data-testid="stStatusWidget"] {{ display: none; }}
/* Barre laterale : les 18 fonctions tiennent sans defiler */
[data-testid="stSidebarNavLink"] {{ padding-top: 0; padding-bottom: 0; min-height: 1.45rem; height: 1.5rem; margin: 0; }}
[data-testid="stSidebarNavItems"] li {{ margin: 0 !important; }}
[data-testid="stSidebarNavItems"] {{ padding-bottom: 0; }}
[data-testid="stSidebarNavLink"] span {{ font-size: .86rem; }}
[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {{ margin-top: .45rem; margin-bottom: .1rem; }}
[data-testid="stSidebarUserContent"] {{ padding-top: .4rem; }}
h1 {{ font-size: 1.7rem !important; letter-spacing: -.01em; padding-bottom: .1rem !important; }}
h2 {{ font-size: 1.25rem !important; }}
h3 {{ font-size: 1.05rem !important; }}
/* Cartes de chiffres cles, comme les tuiles de la plateforme de suivi */
[data-testid="stMetric"] {{
  background: {SURFACE}; border: 1px solid {LIGNE}; border-radius: 12px;
  padding: 12px 16px 10px;
}}
[data-testid="stMetricLabel"] p {{
  text-transform: uppercase; letter-spacing: .08em; font-size: .7rem;
  color: {TEXTE_3}; font-weight: 600;
}}
[data-testid="stMetricValue"] {{ font-size: 1.55rem; }}
/* Cadres (st.container(border=True)) sur fond blanc */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: {SURFACE}; }}
[data-testid="stExpander"] details {{ background: {SURFACE}; }}
[data-testid="stCaptionContainer"] p {{ color: {TEXTE_3}; }}
/* Onglets internes : soulignement vert */
[data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid {LIGNE}; }}
/* Navigation laterale : titres de section discrets */
[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {{
  text-transform: uppercase; letter-spacing: .1em; font-size: .68rem; opacity: .75;
}}
/* Bandeau de contexte en haut de chaque page */
.polaris-contexte {{
  display: flex; flex-wrap: wrap; gap: 6px; margin: -.2rem 0 .6rem;
}}
.polaris-contexte span {{
  background: {ACCENT_FOND}; color: {ACCENT}; border-radius: 999px;
  padding: 2px 10px; font-size: .78rem; font-weight: 600;
}}
/* Liens vers les pages : retour a la ligne plutot que libelle coupe */
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] a div,
[data-testid="stPageLink"] a p {{ white-space: normal; overflow: visible; line-height: 1.25; }}
.polaris-contexte span.polaris-pf {{ background: {ACCENT}; color: #ffffff; }}
/* Cartes de l'accueil */
.polaris-carte-titre {{ font-weight: 650; font-size: 1.05rem; color: {TEXTE}; }}
.polaris-carte-texte {{ color: {TEXTE_3}; font-size: .86rem; margin-bottom: .3rem; }}
</style>
"""


def appliquer() -> None:
    """A appeler une fois par execution, juste apres st.set_page_config."""
    st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "logo_icone.svg"), size="large")
    st.html(_CSS)
