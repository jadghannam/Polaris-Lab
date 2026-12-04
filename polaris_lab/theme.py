# -*- coding: utf-8 -*-
"""
Identite visuelle commune a toutes les pages (palette de la plateforme de
suivi Polaris). Les couleurs de base et des graphiques sont dans
.streamlit/config.toml ; ce module garde les constantes pour les graphiques
qui fixent leurs couleurs eux-memes, et le style des cartes.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

# Palette
ANTHRACITE = "#1f201f"
SURFACE = "#2a2b2a"
SURFACE_2 = "#333433"
LIGNE = "#3a3c3a"
TEXTE = "#f3f5f2"
TEXTE_2 = "#B1BCAA"       # sauge
TEXTE_3 = "#8B9387"
ACCENT = "#B8CCD6"        # bleu-gris
MENTHE = "#C8E2CF"
SAUGE = "#B1BCAA"
VERT = "#5D6E58"
SABLE = "#D8C393"         # alertes uniquement
ROSE = "#DBA39C"          # baisses uniquement

SEQUENCE = [ACCENT, MENTHE, SAUGE, VERT, "#8FA7B3", SABLE, ROSE, "#9DB89A", "#7E8C9A", "#E6D9B8"]
# Echelle divergente : negatif rose, neutre anthracite, positif menthe.
DIVERGENTE = [[0.0, ROSE], [0.5, LIGNE], [1.0, MENTHE]]

ASSETS = Path(__file__).resolve().parent / "assets"

_CSS = f"""
<style>
/* Cartes de chiffres cles, comme les tuiles de la plateforme de suivi */
[data-testid="stMetric"] {{
  background: {SURFACE}; border: 1px solid {LIGNE}; border-radius: 12px;
  padding: 14px 18px 12px;
}}
[data-testid="stMetricLabel"] p {{
  text-transform: uppercase; letter-spacing: .08em; font-size: .72rem;
  color: {TEXTE_3}; font-weight: 600;
}}
/* Titres de page plus sobres */
h1 {{ letter-spacing: -.01em; }}
h2, h3 {{ letter-spacing: -.005em; }}
/* Onglets : soulignement a la couleur d'accent */
[data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid {LIGNE}; }}
[data-baseweb="tab"] p {{ font-size: .92rem; }}
/* Boites depliables et graphiques posees sur une surface */
[data-testid="stExpander"] details {{ background: {SURFACE}; border-color: {LIGNE}; }}
[data-testid="stPlotlyChart"] {{ border-radius: 12px; }}
/* Legende sous les titres */
[data-testid="stCaptionContainer"] p {{ color: {TEXTE_2}; }}
</style>
"""


def appliquer() -> None:
    """A appeler une fois par execution, juste apres st.set_page_config."""
    st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "logo_icone.svg"), size="large")
    st.html(_CSS)
