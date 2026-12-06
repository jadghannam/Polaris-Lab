"""
POLARIS — Module 2 : page Streamlit « Macroeconomic Dashboard ».

La page n'effectue aucun calcul métier : elle affiche les objets produits par
`macro_engine` (règle commune du cahier des charges, section 07).

Intégration dans app.py :
    from macro.macro_dashboard import render_macro_dashboard
    render_macro_dashboard()
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Deux points d'entree : l'application commune (streamlit run app.py, depuis la
# racine) et le lanceur autonome du module (streamlit run macro_app.py, depuis
# polaris_module2/). Le chemin du paquet differe entre les deux.
try:
    from polaris_module2.macro import macro_engine as me
except ModuleNotFoundError:
    from macro import macro_engine as me

# Palette Polaris claire (identique a la plateforme de suivi et a .streamlit/config.toml).
ACCENT, MENTHE, SAUGE, VERT = "#2f5d45", "#5d7f62", "#9db59f", "#1f3a2e"
SABLE, ROSE, GRIS, LIGNE = "#c2a878", "#b3261e", "#6b776f", "#f1f4ef"
SIGNAL_COLORS = {"growth": ACCENT, "inflation": SABLE, "rates": "#6b8fa3", "slope": SAUGE}
POS, NEG = "#1e7b45", "#b3261e"
ECHELLE_DIVERGENTE = [[0.0, NEG], [0.5, LIGNE], [1.0, POS]]


# ---------------------------------------------------------------------------
# Chargement des données (cache Streamlit)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=6 * 3600, show_spinner="Récupération des séries BCE / Eurostat / FRED…")
def _load(mode: str):
    df, report = me.fetch_macro_data(mode=mode)
    return df, [r.__dict__ for r in report]


@st.cache_data(ttl=6 * 3600, show_spinner="Calcul des scores historiques point-in-time…")
def _history(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return me.compute_sector_scores_history(series=df, start=start, end=end, freq="QE")


@st.cache_data(ttl=24 * 3600, show_spinner="Téléchargement des ETF sectoriels STOXX 600…")
def _etf_prices(start: str) -> pd.DataFrame:
    return me.get_sector_etf_prices(start=start)


def _get_data():
    mode = "demo" if st.session_state.get("macro_demo", False) else "live"
    if mode == "live":
        try:
            df, report = _load("live")
            return df, report, "live"
        except me.MacroDataError as exc:
            st.error(str(exc), icon=":material/error:")
            st.info("Vous pouvez poursuivre avec un jeu de données **synthétique** (mode démo). "
                    "Les valeurs affichées n'auront alors aucune signification économique.")
            st.button("Passer en mode démo", on_click=lambda: st.session_state.update(macro_demo=True))
            st.stop()
    df, report = _load("demo")
    return df, report, "demo"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render_macro_dashboard() -> None:
    st.title("Macroeconomic Dashboard")
    st.caption("Module 2 — indicateurs macro de la zone euro, diagnostic de régime et scores "
               "sectoriels utilisés par la construction de portefeuille et le backtest.")

    df, report, mode = _get_data()
    if mode == "demo":
        st.warning("**Mode démo** — données synthétiques générées par Python, à usage de test uniquement.",
                   icon=":material/science:")

    last_obs = df.observation_date.max()
    min_date = pd.Timestamp("2008-01-01")
    today = pd.Timestamp.today().normalize()

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.6, 1])
        as_of = pd.Timestamp(c1.date_input(
            "Date d'analyse (as of)", value=today.date(), min_value=min_date.date(),
            max_value=today.date(), help="Seules les données publiées à cette date sont utilisées.",
        ))
        period = c2.slider(
            "Période affichée", min_value=1999, max_value=today.year,
            value=(2005, today.year), help="Filtre l'affichage des séries historiques.",
        )
        c3.metric("Dernière observation", last_obs.strftime("%Y-%m"))
        c3.caption(f"Mode : **{'données officielles' if mode == 'live' else 'démo'}**")

    signals = me.get_macro_signals(as_of, series=df)
    scores = me.compute_sector_scores(as_of, series=df)
    regime = me.get_macro_regime(as_of, series=df)

    tabs = st.tabs([":material/dashboard: Synthèse", ":material/show_chart: Indicateurs",
                    ":material/factory: Scores sectoriels", ":material/history: Historique (backtest)",
                    ":material/troubleshoot: Robustesse", ":material/menu_book: Méthodologie & données"])

    with tabs[0]:
        _render_summary(df, signals, scores, regime, as_of)
    with tabs[1]:
        _render_indicators(df, as_of, period)
    with tabs[2]:
        _render_sector_scores(scores, signals)
    with tabs[3]:
        _render_history(df, as_of)
    with tabs[4]:
        _render_robustness(df, signals, mode)
    with tabs[5]:
        _render_methodology(report)


# ---------------------------------------------------------------------------
# Pages de l'application commune : un onglet = une page, accessible en un clic
# depuis la navigation. La date d'analyse est partagee entre les pages.
# ---------------------------------------------------------------------------

def _contexte(titre: str, sous_titre: str, periode: bool = False):
    today = pd.Timestamp.today().normalize()
    gauche, droite = st.columns([4, 1.3], vertical_alignment="bottom")
    with gauche:
        st.title(titre)
    # Valeur gardee hors de la cle du widget puis reecrite a chaque execution :
    # Streamlit reinitialise un widget de meme cle quand on change de page.
    st.session_state["w_macro_as_of"] = st.session_state.get("macro_as_of", today.date())
    with droite:
        as_of = pd.Timestamp(st.date_input(
            "Date d'analyse", key="w_macro_as_of", min_value=pd.Timestamp("2008-01-01").date(),
            max_value=today.date(), help="Seules les données publiées à cette date sont utilisées.",
            on_change=lambda: st.session_state.update(macro_as_of=st.session_state["w_macro_as_of"])))
    df, report, mode = _get_data()
    st.caption(f"{sous_titre} · Dernière observation {df.observation_date.max():%m/%Y} · "
               f"{'données officielles' if mode == 'live' else 'mode démo'}")
    if mode == "demo":
        st.warning("**Mode démo** — données synthétiques générées par Python, à usage de test uniquement.",
                   icon=":material/science:")
    per = None
    if periode:
        st.session_state["w_macro_periode"] = st.session_state.get("macro_periode", (2005, today.year))
        per = st.slider("Période affichée", min_value=1999, max_value=today.year, key="w_macro_periode",
                        on_change=lambda: st.session_state.update(
                            macro_periode=st.session_state["w_macro_periode"]))
    return df, report, mode, as_of, per


def _page_scores_link():
    """Page Scores sectoriels de l'application commune, si elle est chargee."""
    try:
        from polaris_lab.ui_commun import PAGES
        return PAGES.get("scores")
    except ImportError:
        return None


def page_diagnostic():
    df, _, _, as_of, _ = _contexte("Diagnostic macro", "Régime économique, feux de vigilance et signaux")
    _render_summary(df, me.get_macro_signals(as_of, series=df), me.compute_sector_scores(as_of, series=df),
                    me.get_macro_regime(as_of, series=df), as_of, compact=True)
    lien = _page_scores_link()
    if lien is not None:
        st.page_link(lien, label="Voir les préférences sectorielles du modèle", icon=":material/leaderboard:")


def page_indicateurs():
    df, _, _, as_of, per = _contexte("Indicateurs", "Activité, inflation, taux 10 ans et pente de la courbe",
                                     periode=True)
    _render_indicators(df, as_of, per)


def page_scores():
    df, _, _, as_of, _ = _contexte("Scores sectoriels", "Préférences sectorielles appliquées au portefeuille GARP + Macro")
    _render_sector_scores(me.compute_sector_scores(as_of, series=df), me.get_macro_signals(as_of, series=df))


def page_historique():
    df, _, _, as_of, _ = _contexte("Historique des scores", "Scores sectoriels point-in-time, trimestre par trimestre")
    _render_history(df, as_of)


def page_robustesse():
    df, _, mode, as_of, _ = _contexte("Robustesse", "Sensibilité des scores aux hypothèses du modèle")
    _render_robustness(df, me.get_macro_signals(as_of, series=df), mode)


def page_methodologie():
    _, report, _, _, _ = _contexte("Méthodologie macro", "Sources, règles de calcul et limites")
    _render_methodology(report)


# ---------------------------------------------------------------------------
# Onglets
# ---------------------------------------------------------------------------

def _render_summary(df, signals, scores, regime, as_of, compact=False):
    """compact=True (application commune) : sans le titre date ni le graphique
    des preferences sectorielles, qui ont leur propre page."""
    if not compact:
        st.subheader(f"Diagnostic au {as_of:%d/%m/%Y}")

    with st.container(border=True):
        a, b = st.columns([1, 2])
        a.markdown(f"#### Régime : **{regime['regime']}**")
        gm, im = regime["growth_momentum"], regime["inflation_momentum"]
        if not np.isnan(gm):
            a.caption(f"Confiance industrielle : {gm:+.1f} pts sur 6 mois · "
                      f"Inflation : {im:+.2f} pp sur 6 mois")
        b.markdown(regime["description"])
        b.markdown(_narrative(signals, scores))

    alerts = me.get_macro_alerts(as_of, series=df)
    with st.container(border=True):
        n = alerts.attrs["n_alerts"]
        head = (":red[:material/error:] Environnement dégradé" if alerts.attrs["degraded"]
                else (":orange[:material/warning:] Vigilance" if n == 1
                      else ":green[:material/check_circle:] Pas de signal d'alerte"))
        st.markdown(f"**Feux de vigilance — {head}** ({n} alerte(s) ; seuil d'action : "
                    f"{me.ALERT_MIN_COUNT} signaux sur {me.ALERT_CONSECUTIVE} publications consécutives)")
        acols = st.columns(len(alerts))
        for c, (_, a) in zip(acols, alerts.iterrows()):
            icon = (":gray[:material/radio_button_unchecked:]" if pd.isna(a["alert"])
                    else (":red[:material/fiber_manual_record:]" if a["alert"]
                          else ":green[:material/fiber_manual_record:]"))
            c.markdown(f"{icon} **{a['label']}**")
            c.caption(a["rule"])

    cols = st.columns(4)
    for col, (_, row) in zip(cols, signals.iterrows()):
        with col.container(border=True):
            st.markdown(f"**{row['label']}**")
            if row["status"] == "ok":
                unit = me.indicator_unit(row["indicator"])
                unit = "pp" if row["signal"] == "rates" else unit
                # Unite courte dans la tuile (« solde d'opinion (pts) » -> « pts ») :
                # le libelle complet serait coupe ; il reste dans l'infobulle.
                court = unit.split("(")[-1].rstrip(")") if "(" in unit else unit
                st.metric(
                    "Valeur" if row["signal"] != "rates" else "Variation 6 mois",
                    f"{row['raw_value']:.2f} {court}",
                    delta=f"z = {row['zscore']:+.2f}", delta_color="off",
                    help=f"Unité : {unit}" if court != unit else None,
                )
                st.progress(float((row["signal_value"] + me.SIGNAL_CLIP) / (2 * me.SIGNAL_CLIP)),
                            text=f"Signal borné : {row['signal_value']:+.2f}")
                st.caption(f"Obs. {row['observation_date']:%Y-%m} — "
                           f"{me.SIGNALS[row['signal']]['positive_means'] if row['signal_value'] > 0 else 'Signal négatif : situation inverse.'}")
            else:
                st.warning(row["status"])

    if not compact:
        st.markdown("##### Préférences sectorielles")
        st.plotly_chart(_score_bar(scores), width="stretch")


def _narrative(signals, scores) -> str:
    ok = signals[signals.status == "ok"]
    if ok.empty:
        return "Aucun signal disponible."
    strongest = ok.iloc[ok.signal_value.abs().argmax()]
    top = scores.head(3)["sector_fr"].tolist()
    bottom = scores.tail(3)["sector_fr"].tolist()
    direction = "au-dessus" if strongest.signal_value > 0 else "en dessous"
    return (f"Le signal le plus marqué est **{strongest.label.lower()}** ({strongest.signal_value:+.2f} σ, "
            f"{direction} de sa norme). Le modèle favorise **{', '.join(top)}** et pénalise "
            f"**{', '.join(bottom)}**.")


def _score_bar(scores: pd.DataFrame) -> go.Figure:
    s = scores.sort_values("macro_score")
    fig = go.Figure()
    for k in me.SIGNAL_KEYS:
        fig.add_bar(y=s["sector_fr"], x=s[f"contrib_{k}"], orientation="h",
                    name=me.SIGNALS[k]["label"], marker_color=SIGNAL_COLORS[k],
                    hovertemplate="%{y}<br>" + me.SIGNALS[k]["label"] + " : %{x:+.2f}<extra></extra>")
    fig.add_scatter(y=s["sector_fr"], x=s["macro_score"], mode="markers", name="Score total",
                    marker=dict(color="#15201a", size=10, symbol="diamond"),
                    hovertemplate="%{y}<br>Score : %{x:+.2f}<extra></extra>")
    fig.update_layout(barmode="relative", height=430, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Score macro (contributions des signaux)",
                      legend=dict(orientation="h", y=-0.15), xaxis=dict(range=[-2, 2]))
    fig.add_vline(x=0, line_color=GRIS, line_width=1)
    return fig


def _render_indicators(df, as_of, period):
    st.subheader("Séries historiques")
    start, end = pd.Timestamp(f"{period[0]}-01-01"), pd.Timestamp(f"{period[1]}-12-31")
    view = df[(df.observation_date >= start) & (df.observation_date <= end)]
    wide = me.to_wide(view)

    regimes = me.regime_history(df)
    show_regime = st.toggle("Afficher les régimes en fond (données révisées, descriptif)", value=False)

    # Les quatre series en grille a gauche, les signaux normalises a droite :
    # la page tient sur un ecran.
    grille, cote = st.columns([3, 2])
    c1, c2 = grille.columns(2)
    for col, key in zip([c1, c2, c1, c2], ["activity", "inflation", "rate_10y", "slope"]):
        if key not in wide:
            col.warning(f"{me.indicator_label(key)} : indisponible")
            continue
        s = wide[key].dropna()
        fig = go.Figure()
        fig.add_scatter(x=s.index, y=s.values, mode="lines", name=me.indicator_label(key),
                        line=dict(color=ACCENT))
        if key == "rate_10y" and "rate_2y" in wide:
            s2 = wide["rate_2y"].dropna()
            fig.add_scatter(x=s2.index, y=s2.values, mode="lines", name="Taux 2 ans",
                            line=dict(color=SAUGE, dash="dot"))
        if key == "inflation":
            fig.add_hline(y=2, line_dash="dash", line_color=SABLE, annotation_text="Cible BCE 2 %")
        if key in ("activity", "slope"):
            fig.add_hline(y=0, line_color=GRIS, line_width=1)
        fig.add_vline(x=as_of, line_dash="dot", line_color=GRIS)
        if show_regime and not regimes.empty:
            _shade_regimes(fig, regimes[(regimes.index >= start) & (regimes.index <= end)])
        fig.update_layout(title=f"{me.indicator_label(key)} ({me.indicator_unit(key)})", height=235,
                          margin=dict(l=10, r=10, t=40, b=10), showlegend=key == "rate_10y",
                          legend=dict(orientation="h", y=-0.2))
        col.plotly_chart(fig, width="stretch")

    with cote:
        st.markdown("##### Signaux normalisés (z-scores 10 ans, point-in-time)")
        hist = me.compute_signal_history(me.available_at(df, as_of))["signal"]
        hist = hist[(hist.index >= start) & (hist.index <= end)]
        fig = go.Figure()
        for k in me.SIGNAL_KEYS:
            if k in hist:
                fig.add_scatter(x=hist.index, y=hist[k], name=me.SIGNALS[k]["label"],
                                line=dict(color=SIGNAL_COLORS[k]))
        fig.add_hrect(y0=-1, y1=1, fillcolor=GRIS, opacity=0.10, line_width=0)
        fig.update_layout(height=430, yaxis=dict(range=[-2.2, 2.2], title="σ"),
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, width="stretch")
        with st.expander("Tableau des niveaux et variations récentes"):
            st.dataframe(_change_table(df, as_of), width="stretch")


def _shade_regimes(fig, reg):
    colors = {"Reprise": MENTHE, "Expansion / surchauffe": SABLE,
              "Stagflation": ROSE, "Ralentissement / désinflation": ACCENT}
    if reg.empty:
        return
    block = (reg.regime != reg.regime.shift()).cumsum()
    for _, g in reg.groupby(block):
        fig.add_vrect(x0=g.index[0] - pd.offsets.MonthBegin(1), x1=g.index[-1],
                      fillcolor=colors[g.regime.iloc[0]], opacity=0.10, line_width=0)


def _change_table(df, as_of):
    wide = me.to_wide(me.available_at(df, as_of))
    rows = []
    for key in me.ALL_INDICATORS:
        if key not in wide:
            continue
        s = wide[key].dropna()
        if s.empty:
            continue
        rows.append({
            "Indicateur": me.indicator_label(key),
            "Unité": me.indicator_unit(key),
            "Dernière obs.": s.index[-1].strftime("%Y-%m"),
            "Niveau": round(s.iloc[-1], 2),
            "Δ 3 mois": round(s.iloc[-1] - s.iloc[-4], 2) if len(s) > 3 else None,
            "Δ 12 mois": round(s.iloc[-1] - s.iloc[-13], 2) if len(s) > 12 else None,
            "Moyenne 10 ans": round(s.iloc[-120:].mean(), 2),
            "Tendance": "↗" if len(s) > 3 and s.iloc[-1] > s.iloc[-4] else "↘",
        })
    return pd.DataFrame(rows)


def _render_sector_scores(scores, signals):
    st.subheader("Scores macro sectoriels")
    st.caption("score = Σ β·signal / Σ|β| ∈ [−2 ; 2] ; tilt = score / 2 ∈ [−1 ; 1], appliqué aux poids du portefeuille.")
    excluded = signals[signals.status != "ok"]
    for _, r in excluded.iterrows():
        st.warning(f"Signal **{r['label']}** {r['status']} : retiré du calcul (dénominateur renormalisé).")

    table = scores[["rank", "sector_fr", "sector", "macro_score", "tilt"]
                   + [f"contrib_{k}" for k in me.SIGNAL_KEYS]].rename(columns={
        "rank": "Rang", "sector_fr": "Secteur", "sector": "GICS", "macro_score": "Score",
        "tilt": "Tilt", **{f"contrib_{k}": me.SIGNALS[k]["label"] for k in me.SIGNAL_KEYS}})
    num = table.select_dtypes("number").columns.drop("Rang")
    # Tableau des scores et matrice cote a cote : la page tient sur un ecran.
    gauche, droite = st.columns([1.15, 1])
    with gauche:
        # Mise en forme par Streamlit (pas de pandas Styler : il exige jinja2).
        st.dataframe(
            table, width="stretch", hide_index=True, height=385,
            column_config={c: st.column_config.NumberColumn(format="%+.2f") for c in num},
        )
    with droite:
        st.markdown("##### Matrice de sensibilités (β) — hypothèses théoriques")
        mat = me.SENSITIVITY_MATRIX.rename(index=me.SECTOR_LABELS_FR,
                                           columns={k: me.SIGNALS[k]["label"] for k in me.SIGNAL_KEYS})
        fig = px.imshow(mat, text_auto="+.1f", color_continuous_scale=ECHELLE_DIVERGENTE, zmin=-1, zmax=1,
                        aspect="auto")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    with st.expander("Justification économique de chaque ligne de la matrice"):
        for s in me.SECTORS:
            st.markdown(f"**{me.SECTOR_LABELS_FR[s]}** — {me.SENSITIVITY_JUSTIFICATIONS[s]}")
    with st.expander("Justification de chaque signal"):
        for k, txt in me.SIGNAL_JUSTIFICATIONS.items():
            st.markdown(f"**{me.SIGNALS[k]['label']}** — {txt}")

    st.download_button("Exporter les scores (CSV)", icon=":material/download:",
                       data=scores.to_csv(index=False).encode("utf-8"),
                       file_name=f"polaris_macro_scores_{scores.date.iloc[0]:%Y%m%d}.csv")


def _render_history(df, as_of):
    st.subheader("Scores sectoriels historiques (point-in-time, fins de trimestre)")
    st.caption("Score de chaque secteur à chaque fin de trimestre, calculé avec les seules données "
               "publiées à cette date. Ce sont ces scores que le backtest utilise.")
    hist = _history(df, "2008-01-01", as_of.strftime("%Y-%m-%d"))
    if hist.empty:
        st.info("Historique insuffisant.")
        return
    piv = hist.pivot(index="sector", columns="date", values="macro_score").rename(index=me.SECTOR_LABELS_FR)
    piv.columns = [d.strftime("%Y-T") + str((d.month - 1) // 3 + 1) for d in piv.columns]
    fig = px.imshow(piv, color_continuous_scale=ECHELLE_DIVERGENTE, zmin=-1.5, zmax=1.5, aspect="auto",
                    labels=dict(x="", y="", color="Score"))
    fig.update_xaxes(nticks=20, tickangle=-45)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    gauche, droite = st.columns([1.3, 1])
    with gauche:
        st.plotly_chart(fig, width="stretch")
    with droite:
        sel = st.multiselect("Secteurs à tracer", me.SECTORS,
                             default=["Financials", "Utilities", "Information Technology"],
                             format_func=lambda s: me.SECTOR_LABELS_FR[s])
        if sel:
            sub = hist[hist.sector.isin(sel)].assign(Secteur=lambda d: d.sector.map(me.SECTOR_LABELS_FR))
            fig = px.line(sub, x="date", y="macro_score", color="Secteur", markers=True)
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Score",
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")

    st.download_button("Exporter l'historique (CSV)", icon=":material/download:",
                       data=hist.to_csv(index=False).encode("utf-8"),
                       file_name="polaris_macro_scores_history.csv")


def _render_robustness(df, signals, mode):
    gauche, droite = st.columns(2)
    with gauche:
        _robustesse_matrice(signals)
    with droite:
        _validation_empirique(df, mode)


def _robustesse_matrice(signals):
    st.subheader("Test de sensibilité de la matrice")
    noise = st.slider("Amplitude de perturbation de chaque coefficient β", 0.1, 1.0, 0.5, 0.1)
    rob = me.matrix_robustness(signals.set_index("signal")["signal_value"], noise=noise, n_draws=500)
    st.metric("Corrélation de rang moyenne avec le classement de base",
              f"{rob.attrs['mean_spearman']:.2f}",
              help="500 tirages : chaque β perturbé uniformément dans ±amplitude puis borné à [−1, 1].")
    st.dataframe(rob.rename(index=me.SECTOR_LABELS_FR).rename(columns={
        "base_rank": "Rang de base", "mean_rank": "Rang moyen", "rank_std": "Écart-type du rang",
        "same_sign_pct": "% tirages même signe"}).round(1), width="stretch")



def _validation_empirique(df, mode):
    st.subheader("Validation empirique (ETF sectoriels iShares STOXX Europe 600)")
    st.caption("Corrélation entre le signal connu à fin de mois t et la performance relative du "
               "secteur vs STOXX 600 sur les 3 mois suivants. Mise en regard du signe théorique.")
    if mode == "demo":
        st.info("Indisponible en mode démo (les signaux synthétiques ne peuvent pas être confrontés aux marchés).")
        return
    if st.button("Lancer la validation empirique (télécharge les ETF via yfinance)"):
        try:
            prices = _etf_prices("2005-01-01")
            corr = me.empirical_sensitivities(df, prices)
            if corr.empty:
                st.warning("Prix ETF indisponibles.")
                return
            st.metric("Accord de signe avec la matrice théorique",
                      f"{corr.attrs['sign_agreement_pct']:.0f} %",
                      help=f"{corr.attrs['n_obs']} observations mensuelles ; coefficients nuls ignorés.")
            fig = px.imshow(corr.rename(index=me.SECTOR_LABELS_FR,
                                        columns={k: me.SIGNALS[k]["label"] for k in me.SIGNAL_KEYS}),
                            text_auto="+.2f", color_continuous_scale=ECHELLE_DIVERGENTE, zmin=-0.4, zmax=0.4,
                            aspect="auto")
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption("Les corrélations sont faibles par nature (|ρ| < 0,3) ; on regarde surtout leur signe. "
                       "Les ETF sont des proxys ICB, pas exactement GICS.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Échec du téléchargement des ETF : {exc}")


def _render_methodology(report):
    exp = me.get_macro_explanations()
    st.subheader("Disponibilité et provenance des données")
    rep = pd.DataFrame(report)
    rep["Indicateur"] = rep.indicator.map(me.indicator_label)
    rep["Statut"] = np.where(rep.source_used.isna(), "exclu",
                             np.where(rep.is_fallback, "substitut", "source principale"))
    rep["Erreurs"] = rep.errors.apply(lambda e: " | ".join(e))
    st.dataframe(rep[["Indicateur", "Statut", "source_used", "code", "first_obs", "last_obs",
                      "n_obs", "Erreurs"]].rename(columns={
        "source_used": "Source", "code": "Code série", "first_obs": "Début", "last_obs": "Fin",
        "n_obs": "Nb obs."}), width="stretch", hide_index=True)

    st.subheader("Catalogue des séries")
    for ind in exp["indicators"]:
        with st.expander(f"{ind['label']} — `{ind['indicator']}`"):
            st.markdown(ind["description"])
            st.dataframe(pd.DataFrame(ind["sources"]), hide_index=True, width="stretch")

    st.subheader("Règles de calcul")
    st.markdown(f"**Normalisation.** {exp['normalization']}")
    st.markdown(f"**Score sectoriel.** {exp['score_formula']}")
    st.markdown(f"**Données manquantes.** {exp['missing_rule']}")
    st.markdown(f"**Point-in-time.** {exp['point_in_time']}")
    st.markdown(f"**Dates utilisables en backtest.** {exp['backtest_dates']}")
    st.subheader("Limites")
    for lim in exp["limits"]:
        st.markdown(f"- {lim}")
