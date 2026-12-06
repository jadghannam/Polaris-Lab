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
from . import portefeuilles as pf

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


# Jetons pour lesquels les comptes sont deja sur disque, dans ce processus.
_COMPTES_PRETS: set[int] = set()


def _precharger_comptes(jeton: int) -> None:
    """Telecharge les comptes manquants AVANT le calcul mis en cache, avec une
    barre de progression (premier lancement d'un serveur neuf : 3 a 5 minutes).

    Une fonction mise en cache ne peut pas ecrire dans un element cree hors
    d'elle (Streamlit le refuse quand il rejoue le cache) : la progression
    vit donc ici. Les comptes sont ensuite lus sur disque par _table_facteurs."""
    # Apres « Rafraichir les donnees » (jeton > 0), le calcul retelecharge tout
    # lui-meme : un prechargement ferait la collecte en double.
    if jeton > 0 or jeton in _COMPTES_PRETS:
        return
    barre = st.empty()

    def progression(fait: int, total: int) -> None:
        texte = (f"Premier chargement des données : comptes de {fait} / {total} sociétés. "
                 "Cela prend quelques minutes, une seule fois." if fait < total else
                 "Comptes téléchargés. Dernière étape : nouvel essai, plus lent, pour les titres "
                 "que Yahoo Finance n'a pas encore renvoyés, puis cours de bourse.")
        barre.progress(fait / max(total, 1), text=texte)

    try:
        univers = m1_data.get_universe()
        tickers = list(dict.fromkeys(univers.loc[univers["ticker"].notna(), "ticker"]))
        if tickers:
            m1_data.get_fundamentals(tickers, progression=progression)
        _COMPTES_PRETS.add(jeton)
    finally:
        barre.empty()


def table() -> pd.DataFrame | None:
    """Table GARP, avec un message clair si les sources ne repondent pas."""
    jeton = st.session_state.get("jeton", 0)
    try:
        _precharger_comptes(jeton)
        with st.spinner("Chargement des données…"):
            return _table_facteurs(jeton)
    except Exception as e:                              # noqa: BLE001
        st.error("Les sources de données ne répondent pas (DWS ou Yahoo Finance). "
                 "Réessayez dans quelques minutes.", icon=":material/cloud_off:")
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


def _copier(cle: str) -> None:
    params()[cle] = st.session_state[f"w_{cle}"]


def _widget(fonction, cle: str, *args, **kwargs):
    """Widget relie a params()[cle].

    Streamlit traite deux widgets de meme cle places sur deux pages comme deux
    widgets differents : en changeant de page, le second repartirait de sa
    valeur par defaut. On reecrit donc la valeur enregistree dans la cle a
    chaque execution, et un rappel recopie le choix de l'utilisateur."""
    k = f"w_{cle}"
    st.session_state[k] = params()[cle]
    return fonction(*args, key=k, on_change=_copier, args=(cle,), **kwargs)


def choisir_societe(ticker: str | None) -> None:
    params()["societe"] = ticker


def choix_univers(t: pd.DataFrame | None) -> tuple[list[str], list[str]]:
    """Secteurs et pays proposes dans les filtres : seulement ceux qui ont au
    moins un titre classe. Les financieres et l'immobilier, exclus du score
    GARP (leur bilan ne se lit pas comme celui d'une entreprise industrielle),
    n'y figurent donc pas."""
    if t is None:
        return [], []
    classes = t[t["score"].notna()]
    return sorted(classes["secteur"].dropna().unique()), sorted(classes["pays"].dropna().unique())


def editeur_parametres(t: pd.DataFrame | None) -> None:
    """Le panneau unique de reglages (ouvert depuis le bandeau de chaque page)."""
    st.markdown("**Univers**")
    secteurs, pays = choix_univers(t)
    p = params()
    if t is not None:
        # Un ancien choix qui n'est plus propose (ex. Financials) ferait echouer la liste.
        p["secteurs"] = [x for x in p["secteurs"] if x in secteurs]
        p["pays"] = [x for x in p["pays"] if x in pays]
    _widget(st.multiselect, "secteurs", "Secteurs", secteurs, placeholder="Tous les secteurs",
            help="Les financières et l'immobilier ne sont pas classés par le score GARP : "
                 "ils ne sont pas proposés.")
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


# ------------------------------------------------ portefeuilles enregistres --
def portefeuille_actif() -> dict | None:
    """Portefeuille enregistre ouvert en ce moment (None si aucun)."""
    nom = st.session_state.get("portefeuille_actif")
    enr = pf.charger(nom) if nom else None
    if nom and enr is None:                             # supprime entre-temps
        st.session_state["portefeuille_actif"] = None
    return enr


def est_modifie(enr: dict) -> bool:
    return pf.parametres(params()) != enr["parametres"]


def ouvrir_portefeuille(nom: str) -> None:
    """Applique les parametres d'un portefeuille enregistre a toutes les pages."""
    enr = pf.charger(nom)
    if enr is not None:
        params().update({k: (list(v) if isinstance(v, list) else v) for k, v in enr["parametres"].items()})
        st.session_state["portefeuille_actif"] = nom


def nouveau_portefeuille(**valeurs) -> None:
    """Repart des parametres par defaut (completes par `valeurs`), sans
    portefeuille ouvert."""
    p = params()
    for k in pf.CLES:
        p[k] = list(DEFAUTS[k]) if isinstance(DEFAUTS[k], list) else DEFAUTS[k]
    p.update(valeurs)
    st.session_state["portefeuille_actif"] = None


def notifier(message: str, icone: str = ":material/check_circle:") -> None:
    """Message affiche au prochain affichage, meme apres un changement de page."""
    st.session_state.setdefault("notifications", []).append((message, icone))


def afficher_notifications() -> None:
    for message, icone in st.session_state.pop("notifications", []):
        st.toast(message, icon=icone)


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
            reglages: bool = True, portefeuille: bool = False) -> None:
    """Titre de page, reglages en cours et acces au panneau de parametres.

    portefeuille=True (pages de la section Portefeuille) : un menu a cote de
    Parametres nomme le portefeuille ouvert et permet d'en changer."""
    if portefeuille:
        gauche, milieu, droite = st.columns([4, 1.5, 1], vertical_alignment="bottom")
    else:
        gauche, droite = st.columns([5, 1], vertical_alignment="bottom")
    with gauche:
        st.title(titre)
    if portefeuille:
        from . import pages_portefeuilles               # import tardif : evite la boucle
        with milieu:
            pages_portefeuilles.selecteur(t)
    if reglages:
        with droite:
            with st.popover("Paramètres", icon=":material/tune:", use_container_width=True):
                editeur_parametres(t)
        puces = [f'<span>{x}</span>' for x in resume_parametres()]
        enr = portefeuille_actif() if portefeuille else None
        if enr is not None and est_modifie(enr):
            puces.insert(0, '<span class="polaris-mod">Modifications non enregistrées</span>')
        st.html('<div class="polaris-contexte">' + "".join(puces) + "</div>")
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
