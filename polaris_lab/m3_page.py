# -*- coding: utf-8 -*-
"""Page Streamlit du membre 3. Les calculs vivent dans m3_portfolio."""

from __future__ import annotations

import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from polaris_module2.macro import macro_engine as me

from . import m3_portfolio as m3


LOGGER = logging.getLogger(__name__)
from .theme import SEQUENCE as PALETTE  # palette Polaris commune
HORIZONS = {252: "1 an · 252 séances", 504: "2 ans · 504 séances", 756: "3 ans · 756 séances"}
LIBELLES = {
    "ticker": "Ticker", "name": "Titre", "country": "Pays", "sector": "Secteur",
    "garp_score": "Score GARP", "sector_tilt": "Tilt", "weight_garp": "GARP",
    "weight_garp_macro": "GARP + Macro", "benchmark": "Benchmark",
    "weight_diff_pp": "Macro − GARP (pts)", "garp_vs_benchmark_pp": "GARP − indice (pts)",
    "macro_vs_benchmark_pp": "Macro − indice (pts)", "weight": "Poids",
    "risk_share": "Part du risque", "risk_share_minus_weight": "Part du risque − poids",
    "risk_contribution": "Contribution à la volatilité",
    "label": "Signal", "observation_date": "Observation", "signal_value": "Valeur utilisée",
    "status": "Statut", "contrib_growth": "Activité", "contrib_inflation": "Inflation",
    "contrib_rates": "Taux à 10 ans", "contrib_slope": "Pente",
}
POURCENTAGES = {
    "weight_garp", "weight_garp_macro", "benchmark", "weight", "risk_share", "risk_share_minus_weight",
    "risk_contribution", "top_5_weight", "max_stock_weight", "top_sector_weight", "top_country_weight",
    "volatility", "tracking_error", "var_95", "expected_shortfall_95", "max_drawdown", "coverage",
}
LARGEURS = {"name": 155, "ticker": 90, "weight_garp": 90, "weight_garp_macro": 115, "weight_diff_pp": 130}
INDICATEURS = {
    "hhi": "HHI des titres", "effective_n": "Nombre effectif de titres",
    "top_5_weight": "Poids des cinq premières lignes", "max_stock_weight": "Poids maximal d’un titre",
    "top_sector_weight": "Poids du premier secteur", "top_country_weight": "Poids du premier pays",
    "n_sectors": "Nombre de secteurs", "n_countries": "Nombre de pays",
    "sector_hhi": "HHI sectoriel", "country_hhi": "HHI géographique",
    "volatility": "Volatilité annualisée", "tracking_error": "Tracking error annualisée",
    "beta": "Bêta", "correlation_benchmark": "Corrélation au benchmark",
    "var_95": "VaR 95 % quotidienne", "expected_shortfall_95": "Expected Shortfall 95 % quotidien",
    "max_drawdown": "Drawdown maximal", "diversification_ratio": "Ratio de diversification",
    "mean_correlation": "Corrélation moyenne entre titres", "start": "Début de la période",
    "end": "Fin de la période", "n_obs": "Observations", "coverage": "Part du portefeuille couverte",
}


@st.cache_data(ttl=6 * 3600, show_spinner="Chargement des séries macro…")
def _charger_macro(mode):
    try:
        return me.load_macro_data(mode=mode)[0]
    except me.MacroDataError:
        return None
    except Exception:
        LOGGER.exception("Chargement des séries macro")
        return None


@st.cache_data(ttl=6 * 3600, show_spinner="Chargement des cours pour le risque…")
def _charger_prix(cotations, as_of):
    # Le cache couvre la table source et ne dépend ni de N ni des filtres.
    tickers = cotations["ticker"].dropna().unique().tolist()
    try:
        return m3.get_risk_prices(tickers, cotations, as_of)
    except Exception:
        LOGGER.exception("Chargement des cours du portefeuille")
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _construire(factor_table, as_of, sectors, countries, n, lam, titre, secteur, macro_series, mode):
    return m3.build_portfolio(
        as_of, sectors=sectors, countries=countries, n=n, lam=lam,
        max_stock_weight=titre, max_sector_weight=secteur,
        factor_table=factor_table, universe=factor_table, macro_series=macro_series, macro_mode=mode,
        sector_tilts=pd.Series(0.0, index=me.SECTORS) if macro_series is None else None,
    )


def _parametres(factor_table):
    with st.container(border=True):
        gauche, droite = st.columns(2)
        secteurs = gauche.multiselect(
            "Secteurs", sorted(factor_table["secteur"].dropna().unique()),
            placeholder="Tous les secteurs", key="m3_secteurs",
        )
        pays = droite.multiselect(
            "Pays", sorted(factor_table["pays"].dropna().unique()),
            placeholder="Tous les pays", key="m3_pays",
        )
        n = gauche.slider("Nombre de titres", 10, 30, 20, key="m3_n")
        actif = droite.toggle("Filtre macro", value=True, key="m3_macro")
        lam = droite.slider("Intensité macro λ", 0.0, 1.0, 0.5, 0.1, key="m3_lambda") if actif else 0.0
        with st.expander("Paramètres avancés"):
            c1, c2, c3 = st.columns(3)
            titre = c1.slider("Plafond par titre (%)", 5, 20, 10, key="m3_plafond_titre")
            secteur = c2.slider("Plafond sectoriel (%)", 20, 40, 30, key="m3_plafond_secteur")
            horizon = c3.selectbox(
                "Horizon de risque", tuple(HORIZONS), format_func=HORIZONS.get, key="m3_horizon",
            )
    return secteurs, pays, n, actif, lam, titre / 100, secteur / 100, horizon


def _table(table, colonnes, cle, hauteur="auto"):
    configuration = {}
    for col in colonnes:
        if col in POURCENTAGES:
            configuration[col] = st.column_config.NumberColumn(
                LIBELLES[col], format="percent", width=LARGEURS.get(col),
            )
        elif col.endswith("_pp"):
            configuration[col] = st.column_config.NumberColumn(
                LIBELLES[col], format="%+.2f", width=LARGEURS.get(col),
            )
        elif col in {"sector_tilt", "garp_score", "signal_value"}:
            configuration[col] = st.column_config.NumberColumn(LIBELLES[col], format="%.3f")
        else:
            configuration[col] = st.column_config.Column(LIBELLES[col], width=LARGEURS.get(col))
    vue = table[colonnes].copy()
    vue.attrs.clear()
    st.dataframe(vue, hide_index=True, width="stretch", column_config=configuration, key=f"m3_{cle}",
                 height=hauteur)


def _valeur_indicateur(indicateur, valeur):
    if pd.isna(valeur):
        return "—"
    if indicateur in POURCENTAGES:
        return f"{valeur:.2%}"
    if indicateur in {"n_obs", "n_sectors", "n_countries"}:
        return str(int(valeur))
    if isinstance(valeur, str):
        return valeur
    return f"{valeur:.4f}"


def _table_indicateurs(table, allocations, cle, hauteur="auto"):
    colonnes = {"garp": "GARP", "garp_macro": "GARP + Macro", **LIBELLES}
    vue = pd.DataFrame({"Indicateur": table["indicator"].map(INDICATEURS)})
    for allocation in allocations:
        vue[colonnes[allocation]] = [
            _valeur_indicateur(indicateur, valeur)
            for indicateur, valeur in zip(table["indicator"], table[allocation])
        ]
    st.dataframe(vue, hide_index=True, width="stretch", key=f"m3_{cle}", height=hauteur)


def _barres(table, dimension, mesures, cle, *, empilees=False, hauteur=390):
    figure = px.bar(
        table.rename(columns=LIBELLES), x=LIBELLES[dimension], y=[LIBELLES[m] for m in mesures],
        barmode="relative" if empilees else "group", color_discrete_sequence=PALETTE,
        labels={"variable": "", "value": "Contribution au score" if empilees else "Poids"},
    )
    figure.update_layout(
        height=hauteur, margin=dict(t=16, b=20, l=10, r=10),
        legend=dict(orientation="h", y=1.03, x=0, yanchor="bottom"),
    )
    if not empilees:
        figure.update_yaxes(tickformat=".0%")
        figure.update_traces(hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>")
    st.plotly_chart(figure, width="stretch", key=f"m3_{cle}", config={"displayModeBar": False})


def _avertissements(messages, titre):
    if messages:
        with st.expander(titre):
            for message in dict.fromkeys(messages):
                st.warning(message)


def _portefeuilles(portefeuille, comparaison, diagnostic, actif):
    poids = ["weight_garp", "weight_garp_macro"] if actif else ["weight_garp"]
    tuiles = st.columns(4 if actif else 1)
    tuiles[0].metric("N effectif", portefeuille.params["n_effective"])
    colonnes = ["name", "ticker", *poids]
    if actif:
        tuiles[1].metric("Active share", f"{comparaison['active_share']:.2%}")
        tuiles[2].metric("Signaux macro utilisés", f"{diagnostic['n_signals_used']}/{diagnostic['n_signals_total']}")
        tuiles[3].metric("λ", f"{portefeuille.params['lam']:.1f}")
        colonnes.append("weight_diff_pp")
    colonnes.extend(["country", "sector", "garp_score"])
    if actif:
        colonnes.append("sector_tilt")
    table = portefeuille.weights.merge(comparaison["by_stock"][["id", "weight_diff_pp"]], on="id")
    if not table.empty:
        # Tableau et poids sectoriels cote a cote : la page tient sur un ecran.
        gauche, droite = st.columns([3, 2])
        with gauche:
            _table(table, colonnes, "poids")
        with droite:
            secteurs = comparaison["by_sector"]
            _barres(secteurs.loc[secteurs["sector"].isin(table["sector"])], "sector", poids, "poids_sectoriels")
        export = ["id", *colonnes]
        st.download_button(
            "Télécharger les poids (CSV)", table[export].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"polaris_portefeuille_{portefeuille.params['as_of']}.csv", mime="text/csv", key="m3_export",
        )
    else:
        st.info("Aucun titre éligible avec ces paramètres.")
    _avertissements(comparaison["warnings"], "Avertissements du portefeuille")


def _expositions(comparaison, diagnostic, actif):
    """Page complete (lanceur autonome) : expositions puis tilts macro."""
    _expositions_poids(comparaison, actif)
    if actif:
        _tilts_macro(diagnostic)


def _expositions_poids(comparaison, actif):
    poids = ["weight_garp", "weight_garp_macro"] if actif else ["weight_garp"]
    ecarts = (["weight_diff_pp", "garp_vs_benchmark_pp", "macro_vs_benchmark_pp"]
              if actif else ["garp_vs_benchmark_pp"])
    secteurs, pays = st.tabs(["Secteurs", "Pays"])
    for onglet, dimension in ((secteurs, "sector"), (pays, "country")):
        with onglet:
            gauche, droite = st.columns([1, 1])
            table = comparaison[f"by_{dimension}"]
            with gauche:
                _barres(table, dimension, [*poids, "benchmark"], f"exposition_{dimension}", hauteur=330)
            with droite:
                _table(table, [dimension, *poids, "benchmark", *ecarts], f"table_exposition_{dimension}",
                       hauteur=330)
    st.caption(
        "L’écart au benchmark vient surtout de l’exclusion des financières et de l’immobilier, absentes du "
        "score GARP, et du biais sectoriel du book-to-market. Un plafond sectoriel plus bas, dans "
        "Paramètres, réduit cet écart."
    )
    ecarts_titres = actif and not (comparaison["overweights"].empty and comparaison["underweights"].empty)
    colonnes = st.columns(3 if ecarts_titres else [2, 1] if actif else 1)
    if actif and not ecarts_titres:
        # Aucun titre ne change de poids : on l'explique plutot que d'afficher deux tableaux vides.
        with colonnes[0]:
            st.markdown("**Surpondérations et sous-pondérations**")
            st.info("Aucun titre ne change de poids entre GARP et GARP + Macro avec ces paramètres. "
                    "C'est le cas lorsqu'un seul secteur est retenu (le tilt sectoriel n'a rien à déplacer) "
                    "ou lorsque le plafond par titre bloque déjà tous les poids.", icon=":material/info:")
    elif actif:
        for conteneur, titre, cle in (
            (colonnes[0], "Principales surpondérations", "overweights"),
            (colonnes[1], "Principales sous-pondérations", "underweights"),
        ):
            with conteneur:
                st.markdown(f"**{titre}**")
                _table(comparaison[cle], ["ticker", "sector", *poids, "weight_diff_pp"], cle, hauteur=215)
    with colonnes[-1]:
        st.markdown("**Concentration**")
        _table_indicateurs(comparaison["concentration"], poids, "concentration", hauteur=215)


def _tilts_macro(diagnostic):
    """Signaux macro utilises et contribution de chacun au tilt de chaque secteur."""
    gauche, droite = st.columns([2, 3])
    with gauche:
        st.markdown("**Signaux macro utilisés**")
        _table(diagnostic["signals"], ["label", "observation_date", "signal_value", "status"], "couverture_macro")
        for phrase in diagnostic["explanations"]["explanation"]:
            st.markdown(f"- {phrase}")
    with droite:
        if not diagnostic["contributions"].empty:
            _barres(diagnostic["contributions"], "sector",
                    ["contrib_growth", "contrib_inflation", "contrib_rates", "contrib_slope"],
                    "contributions_macro", empilees=True)
    _avertissements(diagnostic["warnings"], "Avertissements macro")


def _risque(portefeuille, factor_table, horizon, actif):
    st.caption(
        "Analyse rétrospective du risque des positions actuelles à poids constants. Les clôtures des actions "
        "sont non ajustées des dividendes. L’univers des positions actuelles entraîne un biais du survivant."
    )
    if portefeuille.weights.empty:
        st.info("Sélectionnez un univers avec des titres éligibles pour afficher le risque.")
        return
    cotations = factor_table.reindex(columns=["ticker", "devise_cours"]).drop_duplicates()
    cotations = cotations.sort_values(["ticker", "devise_cours"], ignore_index=True)
    donnees = _charger_prix(cotations, portefeuille.params["as_of"])
    if donnees is None or donnees["prices"].dropna(how="all").empty:
        st.warning("Cours indisponibles pour l’analyse de risque.")
        return
    try:
        risque = m3.compare_risk(
            portefeuille, factor_table, window=horizon,
            prices=donnees["prices"], benchmark_prices=donnees["benchmark_prices"],
        )
    except Exception:
        LOGGER.exception("Calcul du risque du portefeuille")
        st.warning("Analyse de risque indisponible pour ces cours.")
        return
    allocations = ["garp", "garp_macro"] if actif else ["garp"]
    # Synthese a gauche, detail par portefeuille a droite : un seul ecran.
    gauche, droite = st.columns([2, 3])
    with gauche:
        st.markdown("**Synthèse du risque**")
        _table_indicateurs(risque["summary"], [*allocations, "benchmark"], "synthese_risque")
    with droite:
        onglets = st.tabs(["GARP", "GARP + Macro"]) if actif else [st.container()]
        for allocation, onglet in zip(allocations, onglets):
            with onglet:
                contributions = risque["risks"][allocation]["contributions"]
                if contributions["by_stock"]["risk_share"].notna().any():
                    vue = st.segmented_control("Poids et part du risque", ["Par secteur", "Par titre"],
                                               default="Par secteur", key=f"m3_vue_risque_{allocation}")
                    if vue == "Par titre":
                        _barres(contributions["by_stock"], "ticker", ["weight", "risk_share"],
                                f"risque_titres_{allocation}", hauteur=270)
                    else:
                        _barres(contributions["by_sector"], "sector", ["weight", "risk_share"],
                                f"risque_secteurs_{allocation}", hauteur=270)
                    st.markdown("**Cinq principaux contributeurs**")
                    _table(risque["top_contributors"][allocation],
                           ["ticker", "sector", "weight", "risk_share", "risk_contribution"],
                           f"top_risque_{allocation}", hauteur=195)
                else:
                    st.info("Historique commun insuffisant pour afficher les contributions au risque.")
    messages = [msg for msg in risque["warnings"] if msg not in portefeuille.warnings]
    _avertissements(donnees["warnings"] + messages, "Avertissements sur les cours et la couverture")


def _methodologie():
    st.subheader("Sélection et pondération")
    st.markdown(
        "Les titres sont triés par score GARP et centile de qualité décroissants, puis par ISIN croissant. "
        "Pour un ticker Yahoo partagé, seul l’ISIN le mieux classé reste candidat. Les scores restent ceux "
        "de l’univers de référence. Si N dépasse le nombre de candidats, N effectif est réduit. "
        "Le portefeuille GARP est équipondéré."
    )
    st.latex(r"w_i^{mathrm{GARP+Macro}} propto w_i^{mathrm{GARP}},(1+lambda,mathrm{tilt}_{s(i)})")
    st.markdown(
        "λ varie de 0 à 1. Avec λ = 0, les poids GARP sont repris. Dans un secteur, le multiplicateur est "
        "commun à tous les titres. Les poids sont normalisés à 100 %, puis les plafonds sont contrôlés. "
        "Si nécessaire, le plafond sectoriel est relevé au minimum permettant de remplir le portefeuille "
        "et le plafond par titre à 1/N effectif. Les secteurs ICB gouvernent les filtres et les plafonds. "
        "Les tilts macro sont définis par secteur GICS, avec l’approximation "
        "Telecommunications → Communication Services."
    )
    st.subheader("Dates, cours et risque")
    st.markdown(
        "La date de décision est au format YYYY-MM-DD. Les clôtures sont converties en euros et retenues "
        "au plus tard à cette date, sur le calendrier du benchmark, avec un report de trois jours calendaires "
        "au maximum. Le risque utilise des rendements simples quotidiens annualisés sur 252 séances. "
        "Les titres qui couvrent moins de 80 % de la fenêtre effective sont écartés et le capital "
        "couvert est renormalisé. Les mesures utilisent les séances communes aux titres retenus."
    )


# ---------------------------------------------------------------------------
# Pages de l'application commune : un onglet = une page. Les parametres
# (filtres, N, lambda, plafonds, horizon) viennent du panneau commun de
# l'application, passe ici sous forme de dictionnaire `options`.
# ---------------------------------------------------------------------------

def _contexte(factor_table, options):
    """Portefeuille construit avec les parametres communs, ou None si impossible."""
    if factor_table is None or factor_table.empty:
        st.error("Table GARP indisponible : les données de la sélection ne sont pas chargées.")
        return None
    dates = pd.to_datetime(factor_table["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if dates.isna().any() or dates.nunique() != 1:
        st.error("La table GARP doit correspondre à une seule date de décision.")
        return None
    as_of = dates.iloc[0]
    actif, lam, mode = options["macro_active"], options["lam"], options["macro_mode"]
    series = _charger_macro(mode) if actif else None
    if actif and series is None:
        st.warning("Données macro indisponibles. Le portefeuille GARP est affiché.")
        actif, lam = False, 0.0
    try:
        portefeuille = _construire(
            factor_table, as_of, options["sectors"], options["countries"], options["n"], lam,
            options["max_stock_weight"], options["max_sector_weight"], series, mode)
        comparaison = m3.compare_allocations(portefeuille)
        diagnostic = None
        if actif:
            diagnostic = m3.explain_macro_tilts(as_of, macro_series=series, macro_mode=mode,
                                                sector_allocations=comparaison["by_sector"])
            if diagnostic["signals"].empty:
                st.warning("Données macro indisponibles. Le portefeuille GARP est affiché.")
                actif = False
    except Exception:
        LOGGER.exception("Construction ou comparaison du portefeuille")
        st.error("Le portefeuille n’a pas pu être construit avec ces paramètres.")
        return None
    return {"portefeuille": portefeuille, "comparaison": comparaison, "diagnostic": diagnostic,
            "actif": actif, "as_of": as_of}


def page_construction(factor_table, options):
    """Affiche le portefeuille et le renvoie (pour l'enregistrer), ou None."""
    c = _contexte(factor_table, options)
    if c:
        _portefeuilles(c["portefeuille"], c["comparaison"], c["diagnostic"], c["actif"])
    return c


def page_expositions(factor_table, options):
    c = _contexte(factor_table, options)
    if c:
        _expositions_poids(c["comparaison"], c["actif"])


def page_tilts_macro(factor_table, options):
    c = _contexte(factor_table, options)
    if not c:
        return
    if not c["actif"]:
        st.info("Le filtre macro est désactivé : activez-le dans Paramètres pour voir les tilts sectoriels.",
                icon=":material/info:")
        return
    _tilts_macro(c["diagnostic"])


def page_risque(factor_table, options):
    c = _contexte(factor_table, options)
    if c:
        _risque(c["portefeuille"], factor_table, options["horizon"], c["actif"])


def page_methodologie_portefeuille():
    _methodologie()


def render_portfolio_page(factor_table: pd.DataFrame | None, convention: str) -> None:
    """Affiche le membre 3 à partir de la table GARP fournie par l'appelant."""
    st.title("Portfolio Builder & Risk Analytics")
    if factor_table is None or factor_table.empty:
        st.error("Table GARP indisponible. Chargez les données du Stock Screener pour construire un portefeuille.")
        return
    if not {"date", "secteur", "pays", "ticker", "id"}.issubset(factor_table.columns):
        st.error("Table GARP incomplète. Rechargez les données du Stock Screener.")
        return
    dates = pd.to_datetime(factor_table["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if dates.isna().any() or dates.nunique() != 1:
        st.error("La table GARP doit correspondre à une seule date de décision.")
        return
    as_of = dates.iloc[0]
    st.caption(f"Date de décision {as_of} · Convention GARP {convention}")
    secteurs, pays, n, actif, lam, titre, secteur, horizon = _parametres(factor_table)
    mode = "demo" if st.session_state.get("macro_demo", False) else "live"
    series = _charger_macro(mode) if actif else None
    if actif and series is None:
        st.warning("Données macro indisponibles. Le portefeuille GARP est affiché.")
        actif = False
        lam = 0.0
    elif actif and mode == "demo":
        st.warning("Mode démo macro. Les signaux affichés utilisent des données synthétiques.")

    try:
        portefeuille = _construire(factor_table, as_of, tuple(secteurs), tuple(pays), n, lam, titre, secteur, series, mode)
        comparaison = m3.compare_allocations(portefeuille)
        diagnostic = None
        if actif:
            diagnostic = m3.explain_macro_tilts(as_of, macro_series=series, macro_mode=mode,
                                                sector_allocations=comparaison["by_sector"])
            if diagnostic["signals"].empty:
                st.warning("Données macro indisponibles. Le portefeuille GARP est affiché.")
                actif = False
    except Exception:
        LOGGER.exception("Construction ou comparaison du portefeuille")
        st.error("Le portefeuille n’a pas pu être construit à partir de la table GARP fournie.")
        return

    panneaux = [
        ("Portefeuilles", _portefeuilles, (portefeuille, comparaison, diagnostic, actif)),
        ("Comparaison & expositions", _expositions, (comparaison, diagnostic, actif)),
        ("Risque", _risque, (portefeuille, factor_table, horizon, actif)),
        ("Méthodologie", _methodologie, ()),
    ]
    for onglet, (titre_onglet, afficher, arguments) in zip(st.tabs([p[0] for p in panneaux]), panneaux):
        with onglet:
            try:
                afficher(*arguments)
                if titre_onglet == "Portefeuilles":
                    # Prolongement du tableau de composition du membre 3 :
                    # un backtest de la même stratégie, aux mêmes paramètres.
                    st.divider()
                    from .m4_page import page_backtesting
                    page_backtesting({
                        "n": n,
                        "lam": lam,
                        "macro_active": bool(actif),
                        "sectors": tuple(secteurs),
                        "countries": tuple(pays),
                        "max_stock_weight": titre,
                        "max_sector_weight": secteur,
                        "convention": convention,
                        "macro_mode": mode,
                    })
            except Exception:
                LOGGER.exception("Affichage de l’onglet %s", titre_onglet)
                st.error(f"L’onglet « {titre_onglet} » est indisponible pour ces données.")
