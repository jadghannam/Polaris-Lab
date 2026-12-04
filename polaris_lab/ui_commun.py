# -*- coding: utf-8 -*-
"""
Socle commun de l'interface : donnees chargees une fois, parametres partages
par toutes les pages, bandeau de contexte et liens entre pages.

Un seul jeu de parametres (filtres, nombre de titres, intensite macro,
plafonds, societe suivie) vaut pour toutes les pages : on regle une fois,
on navigue ensuite sans rien ressaisir.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from . import m1_data, m1_garp, m3_portfolio

# Pages enregistrees par app.py (cle -> st.Page), pour les liens et raccourcis.
PAGES: dict = {}

DEFAUTS = {
    "secteurs": [], "pays": [], "n": 20, "macro": True, "lam": 0.5,
    "plafond_titre": 10, "plafond_secteur": 30, "horizon": 252, "societe": None,
}
HORIZONS = {252: "1 an", 504: "2 ans", 756: "3 ans"}


# ------------------------------------------------------------- donnees -------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _table_facteurs(jeton: int) -> pd.DataFrame | None:
    """Table GARP du jour (convention mixte, la seule retenue)."""
    univers = m1_data.get_universe()
    if univers.empty:
        return None
    if univers["ticker"].dropna().is_unique:
        return m1_garp.get_factor_table(rafraichir=jeton > 0)
    # Ticker Yahoo partage par deux ISIN : chargement du membre 3, sans doublon.
    sources = m3_portfolio._charger_sources_facteurs(univers)
    return m1_garp.calculer_facteurs(univers, *sources, pd.Timestamp.today().normalize())


def table() -> pd.DataFrame | None:
    """Table GARP, avec un message clair si les sources ne repondent pas."""
    try:
        with st.spinner("Chargement des données (première fois : quelques minutes, ensuite instantané)…"):
            return _table_facteurs(st.session_state.get("jeton", 0))
    except Exception as e:                              # noqa: BLE001
        st.error("Les sources de données ne répondent pas (DWS ou Yahoo Finance). "
                 "Réessaie dans quelques minutes.", icon=":material/cloud_off:")
        st.caption(f"Détail technique : {e}")
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cours_titres(tickers: tuple[str, ...]) -> pd.DataFrame:
    return m1_data.get_prices(list(tickers))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cours_benchmark() -> pd.Series:
    return m1_data.get_benchmark_prices()


def rafraichir() -> None:
    st.session_state["jeton"] = st.session_state.get("jeton", 0) + 1
    st.cache_data.clear()


# ---------------------------------------------------------- parametres -------
def params() -> dict:
    """Parametres partages. Garde hors des cles de widgets, que Streamlit
    efface quand on change de page."""
    if "params" not in st.session_state:
        st.session_state["params"] = dict(DEFAUTS)
    return st.session_state["params"]


def _widget(fonction, cle: str, *args, **kwargs):
    k = f"w_{cle}"
    if k not in st.session_state:
        st.session_state[k] = params()[cle]
    valeur = fonction(*args, key=k, **kwargs)
    params()[cle] = valeur
    return valeur


def choisir_societe(ticker: str | None) -> None:
    params()["societe"] = ticker
    st.session_state["w_societe"] = ticker


def editeur_parametres(t: pd.DataFrame | None) -> None:
    """Le panneau unique de reglages (ouvert depuis le bandeau de chaque page)."""
    st.markdown("**Univers**")
    secteurs = sorted(t["secteur"].dropna().unique()) if t is not None else []
    pays = sorted(t["pays"].dropna().unique()) if t is not None else []
    _widget(st.multiselect, "secteurs", "Secteurs", secteurs, placeholder="Tous les secteurs")
    _widget(st.multiselect, "pays", "Pays", pays, placeholder="Tous les pays")
    st.markdown("**Portefeuille**")
    _widget(st.slider, "n", "Nombre de titres", 10, 30)
    a, b = st.columns([1, 2])
    with a:
        _widget(st.toggle, "macro", "Filtre macro")
    with b:
        _widget(st.slider, "lam", "Intensité macro λ", 0.0, 1.0, step=0.1, disabled=not params()["macro"])
    c, d, e = st.columns(3)
    with c:
        _widget(st.slider, "plafond_titre", "Plafond titre (%)", 5, 20)
    with d:
        _widget(st.slider, "plafond_secteur", "Plafond secteur (%)", 20, 40)
    with e:
        _widget(st.selectbox, "horizon", "Horizon de risque", tuple(HORIZONS), format_func=HORIZONS.get)
    st.caption("Ces réglages valent pour toutes les pages : sélection, portefeuille et backtest.")


def resume_parametres() -> list[str]:
    p = params()
    s = p["secteurs"]
    c = p["pays"]
    return [
        "GARP mixte",
        f"{len(s)} secteur{'s' if len(s) > 1 else ''}" if s else "Tous secteurs",
        f"{len(c)} pays" if c else "Tous pays",
        f"{p['n']} titres",
        f"Macro λ {p['lam']:.1f}" if p["macro"] else "Sans macro",
    ]


def bandeau(titre: str, sous_titre: str | None = None, t: pd.DataFrame | None = None,
            reglages: bool = True) -> None:
    """Titre de page, reglages en cours et acces au panneau de parametres."""
    gauche, droite = st.columns([5, 1], vertical_alignment="bottom")
    with gauche:
        st.title(titre)
    if reglages:
        with droite:
            with st.popover("Paramètres", icon=":material/tune:", use_container_width=True):
                editeur_parametres(t)
        st.html('<div class="polaris-contexte">'
                + "".join(f"<span>{x}</span>" for x in resume_parametres()) + "</div>")
    if sous_titre:
        st.caption(sous_titre)


def lien(cle: str, libelle: str | None = None, icone: str | None = None, **kwargs) -> None:
    page = PAGES.get(cle)
    if page is not None:
        st.page_link(page, label=libelle or page.title, icon=icone or page.icon, **kwargs)


def aller(cle: str) -> None:
    if cle in PAGES:
        st.switch_page(PAGES[cle])


def options_portefeuille() -> dict:
    """Configuration attendue par le membre 3 et le membre 4."""
    p = params()
    return {
        "n": int(p["n"]), "lam": float(p["lam"]) if p["macro"] else 0.0,
        "macro_active": bool(p["macro"]), "sectors": tuple(p["secteurs"]),
        "countries": tuple(p["pays"]), "max_stock_weight": p["plafond_titre"] / 100,
        "max_sector_weight": p["plafond_secteur"] / 100, "convention": m1_garp.CONVENTION,
        "macro_mode": "demo" if st.session_state.get("macro_demo", False) else "live",
        "horizon": int(p["horizon"]),
    }


def date_du_jour() -> str:
    return dt.date.today().isoformat()
