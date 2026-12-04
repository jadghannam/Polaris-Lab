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
[data-testid="stSidebarNavLink"] {{ padding-top: 0; padding-bottom: 0; min-height: 1.4rem; height: 1.42rem; margin: 0; }}
[data-testid="stSidebarNavItems"] li {{ margin: 0 !important; }}
[data-testid="stSidebarNavItems"] {{ padding-bottom: 0; }}
[data-testid="stSidebarNavLink"] span {{ font-size: .86rem; }}
[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {{ margin-top: .35rem; margin-bottom: .05rem; }}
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
.polaris-contexte span.polaris-mod {{ background: #f6ead2; color: {ALERTE}; }}
/* Cartes de portefeuille (page Mes portefeuilles) */
[class*="st-key-pfc_"] {{
  background: {SURFACE}; border: 1px solid {LIGNE}; border-radius: 14px;
  padding: 16px 18px 14px; gap: .45rem;
}}
[class*="st-key-pfc_"]:hover {{ border-color: {SAUGE}; }}
.st-key-pfc_nouveau {{
  background: transparent; border: 1.5px dashed {SAUGE}; justify-content: center;
  min-height: 242px;
}}
.pf-badge {{
  display: inline-block; font-size: .68rem; font-weight: 700; letter-spacing: .08em;
  text-transform: uppercase; border-radius: 999px; padding: 2px 9px;
}}
.pf-badge.ouvert {{ background: {ACCENT_FOND}; color: {ACCENT}; }}
.pf-badge.modifie {{ background: #f6ead2; color: {ALERTE}; }}
.pf-badge.vide {{ visibility: hidden; }}
.pf-nom {{ font-size: 1.12rem; font-weight: 650; color: {TEXTE}; margin: .35rem 0 .1rem; }}
.pf-resume {{ font-size: .8rem; color: {TEXTE_3}; line-height: 1.45; }}
.pf-barre {{ display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: .6rem 0 .3rem;
  background: {SURFACE_2}; }}
.pf-legende {{ font-size: .74rem; color: {TEXTE_2}; display: flex; flex-wrap: wrap; gap: 4px 10px; }}
.pf-legende i {{ display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; }}
/* Guide de premiere utilisation et bandeau d'etat */
.pf-etape {{ background: {SURFACE}; border: 1px solid {LIGNE}; border-radius: 14px; padding: 18px; height: 100%; }}
.pf-etape b {{ display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px;
  border-radius: 50%; background: {ACCENT}; color: #fff; margin-bottom: .5rem; }}
.pf-etape h4 {{ margin: 0 0 .25rem; font-size: 1rem; }}
.pf-etape p {{ margin: 0; font-size: .85rem; color: {TEXTE_3}; }}
.st-key-pf_bandeau {{ background: {ACCENT_FOND}; border-radius: 12px; padding: 10px 14px; }}
.st-key-pf_bandeau_mod {{ background: #f8efdc; border-radius: 12px; padding: 10px 14px; }}
/* Cartes de l'accueil */
.polaris-carte-titre {{ font-weight: 650; font-size: 1.05rem; color: {TEXTE}; }}
.polaris-carte-texte {{ color: {TEXTE_3}; font-size: .86rem; margin-bottom: .3rem; }}
</style>
"""


def appliquer() -> None:
    """A appeler une fois par execution, juste apres st.set_page_config."""
    st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "logo_icone.svg"), size="large")
    st.html(_CSS)
