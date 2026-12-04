# -*- coding: utf-8 -*-
"""
POLARIS - Equity Research & Portfolio Construction Lab
M2 222 Asset Management, Universite Paris-Dauphine - PSL

    python -m pip install -r requirements.txt
    streamlit run app.py

Cinq pages, quatre responsables. Les calculs vivent dans polaris_lab/ et ne
dependent pas de Streamlit ; ce fichier ne fait qu'afficher.

  1. Stock Screener         membre 1   polaris_lab/m1_garp.py, m1_data.py
  2. Company Analysis       membre 1
  3. Macro Dashboard        membre 2   polaris_module2/macro/
  4. Portfolio & Risk       membre 3   polaris_lab/m3_portfolio.py, m3_page.py
  5. Backtesting            membre 4   m4_backtest.py, polaris_lab/m4_page.py
                                       (affiche en bas de Portfolio & Risk)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from polaris_lab import m1_data, m1_garp
from polaris_module2.macro.macro_dashboard import render_macro_dashboard
from polaris_lab.m3_page import render_portfolio_page
from polaris_lab import m3_portfolio, theme

st.set_page_config(page_title="Polaris Lab", page_icon=str(theme.ASSETS / "logo_icone.svg"),
                   layout="wide")
theme.appliquer()

PALETTE = theme.SEQUENCE
FMT_PCT = st.column_config.NumberColumn(format="%.1f %%")


# ------------------------------------------------------------- donnees -------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def table_facteurs(convention: str, jeton: int) -> pd.DataFrame:
    """jeton : change quand l'utilisateur force un rafraichissement."""
    return m1_garp.get_factor_table(convention=convention, rafraichir=jeton > 0)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cours_titres(tickers: tuple[str, ...]) -> pd.DataFrame:
    return m1_data.get_prices(list(tickers))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cours_benchmark() -> pd.Series:
    return m1_data.get_benchmark_prices()


def charger(convention: str) -> pd.DataFrame | None:
    jeton = st.session_state.get("jeton", 0)
    try:
        with st.spinner("Collecte des données (la première fois : 3 à 5 minutes pour 600 titres, "
                        "ensuite quelques secondes grâce au cache)…"):
            return table_facteurs(convention, jeton)
    except Exception as e:                              # noqa: BLE001
        st.error("Les sources de données ne répondent pas (DWS ou Yahoo Finance). "
                 "Réessaie dans quelques minutes.")
        st.caption(f"Détail technique : {e}")
        return None


def barre_laterale() -> str:
    st.sidebar.markdown(":material/tune: **Paramètres**")
    conv = st.sidebar.selectbox(
        "Méthode de classement GARP", m1_garp.CONVENTIONS,
        index=m1_garp.CONVENTIONS.index(m1_garp.CONVENTION),
        format_func=lambda c: {"mixte": "Mixte (retenue)", "global": "Global",
                               "sectoriel": "Intra-sectoriel"}[c],
        help="Même stratégie (qualité GP/A + valorisation B/M, 50/50), trois façons de comparer "
             "les titres entre eux. **Mixte**, retenue : la qualité est comparée au sein du "
             "secteur, la valorisation sur tout l'univers. **Global** : tout est comparé sur "
             "l'univers entier, ce qui favorise les secteurs peu capitalistiques. "
             "**Intra-sectoriel** : tout est comparé au sein du secteur, sans pari sectoriel. "
             "Les autres choix servent à tester la robustesse du classement.")
    if st.sidebar.button("Rafraîchir les données", icon=":material/refresh:", use_container_width=True):
        st.session_state["jeton"] = st.session_state.get("jeton", 0) + 1
        st.cache_data.clear()
    st.sidebar.caption(f"Univers : STOXX Europe 600 · benchmark {m1_data.BENCHMARK['ticker']} "
                       f"({m1_data.BENCHMARK['nom']})")
    return conv


# ------------------------------------------------------ 1. Stock Screener ----
def page_screener():
    conv = barre_laterale()
    st.title("Stock Screener")
    st.caption("Qualité = marge brute / actif total (Novy-Marx, 2013) · Valorisation = fonds propres / "
               "capitalisation · Score = 50 % rang qualité + 50 % rang valorisation. "
               "« GARP » désigne ici une stratégie qualité/valorisation : le modèle ne mesure pas la croissance future.")
    t = charger(conv)
    if t is None:
        return

    cv = m1_garp.couverture(t)
    c = st.columns(5)
    c[0].metric("Titres de l'univers", cv["titres"])
    c[1].metric("Classés", cv["classes"])
    c[2].metric("Exclus", cv["exclus"], help="Chaque titre exclu garde son motif : cocher « Afficher les exclus ».")
    c[3].metric("Comptes disponibles", f"{cv['avec_comptes'] / max(cv['titres'], 1):.0%}")
    date_cours = pd.Timestamp(t["date_cours"].dropna().max())
    c[4].metric("Cours au", date_cours.strftime("%d/%m/%y"))

    f1, f2, f3 = st.columns([2, 2, 1])
    secteurs = sorted(t["secteur"].dropna().unique())
    pays = sorted(t["pays"].dropna().unique())
    s_sel = f1.multiselect("Secteurs", secteurs, placeholder="Tous les secteurs")
    p_sel = f2.multiselect("Pays", pays, placeholder="Tous les pays")
    voir_exclus = f3.checkbox("Afficher les exclus", value=False)
    vue = m1_garp.filtrer(t, s_sel, p_sel)
    classes = vue[vue["score"].notna()]
    if len(classes) < 10:
        st.warning(f"Seulement {len(classes)} titres classés avec ces filtres : trop peu pour construire "
                   "un portefeuille de 10 titres ou plus. Élargis la sélection.")
    st.caption("Les filtres sélectionnent des lignes : rangs et scores restent ceux calculés sur l'univers complet.")

    montre = vue if voir_exclus else classes
    colonnes = {"rang": "Rang", "nom": "Société", "ticker": "Ticker", "pays": "Pays", "secteur": "Secteur",
                "gpa": "GP/A", "bm": "B/M", "rang_qualite": "Rang qualité", "rang_valorisation": "Rang valo.",
                "score": "Score", "fin_exercice": "Exercice", "motifs": "Motif d'exclusion"}
    aff = montre[list(colonnes)].rename(columns=colonnes)
    for k in ("Rang qualité", "Rang valo.", "Score"):
        aff[k] = aff[k] * 100
    st.dataframe(aff, hide_index=True, use_container_width=True, height=460, column_config={
        "Rang": st.column_config.NumberColumn(format="%d"),
        "GP/A": st.column_config.NumberColumn(format="%.3f"),
        "B/M": st.column_config.NumberColumn(format="%.3f"),
        "Rang qualité": FMT_PCT, "Rang valo.": FMT_PCT,
        "Score": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=100)})
    st.download_button("Télécharger le tableau (CSV)", montre.to_csv(index=False).encode("utf-8-sig"),
                       "polaris_garp.csv", "text/csv")

    g1, g2 = st.columns([3, 2])
    with g1:
        st.subheader("Qualité contre valorisation")
        fig = px.scatter(classes, x="rang_valorisation", y="rang_qualite", color="secteur",
                         hover_name="nom", hover_data={"ticker": True, "score": ":.3f", "rang": True},
                         color_discrete_sequence=PALETTE,
                         labels={"rang_valorisation": "Rang valorisation (1 = la moins chère)",
                                 "rang_qualite": "Rang qualité (1 = la plus rentable)"})
        fig.add_shape(type="rect", x0=0.5, y0=0.5, x1=1, y1=1, line=dict(width=0),
                      fillcolor="rgba(200,226,207,.08)")
        fig.update_layout(height=430, legend_title_text="", margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        st.subheader("Titres classés par secteur")
        par = classes.groupby("secteur").size().sort_values()
        fig = px.bar(par, orientation="h", color_discrete_sequence=[PALETTE[0]],
                     labels={"value": "titres classés", "secteur": ""})
        fig.update_layout(height=430, showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Alertes de données : pourquoi des titres sont exclus"):
        motifs = t["motifs"].replace("", pd.NA).dropna().str.split(" ; ").explode()
        st.dataframe(motifs.value_counts().rename("titres").to_frame(), use_container_width=True)
        st.caption("Règles fixes : secteur financier (marge brute non comparable), donnée manquante, "
                   "fonds propres ≤ 0, comptes de plus de 18 mois, B/M hors de [0,01 ; 3] "
                   "(symptôme d'une erreur d'unité). Aucun titre ne disparaît sans motif.")

    with st.expander("Comparer les conventions de classement (global, intra-sectoriel, mixte)"):
        st.dataframe(m1_garp.comparer_conventions(t), hide_index=True, use_container_width=True)
        st.caption("Corrélation de Spearman des scores avec la convention retenue, et nombre de titres "
                   "communs dans le top 30. Convention retenue : « mixte » — le GP/A est comparé à "
                   "l'intérieur de son secteur (l'intensité capitalistique varie fortement d'un secteur à "
                   "l'autre), le B/M est comparé globalement pour garder un vrai pari de valorisation.")

    with st.expander("Expliquer le score d'un titre"):
        choix = st.selectbox("Titre", classes["ticker"] + " · " + classes["nom"], key="expl")
        if choix:
            for ligne in m1_garp.expliquer_score(t, choix.split(" · ")[0]):
                st.markdown(f"- {ligne}")


# ---------------------------------------------------- 2. Company Analysis ----
def page_company():
    conv = barre_laterale()
    st.title("Company Analysis")
    t = charger(conv)
    if t is None:
        return
    options = (t["nom"] + " · " + t["ticker"].fillna("—")).tolist()
    choix = st.selectbox("Société", options, index=0)
    ticker = choix.split(" · ")[-1]
    try:
        p = m1_garp.get_company_profile(ticker if ticker != "—" else t.iloc[options.index(choix)]["id"], t)
    except KeyError:
        st.error("Société introuvable.")
        return
    idt, sc, mt = p["identite"], p["score"], p["montants_eur"]
    st.markdown(f"**{idt['nom']}** · {idt['ticker']} · {idt['pays']} · {idt['secteur']} · "
                f"ISIN {idt['id']} · poids dans l'indice {idt['poids_indice']:.2%}")
    if sc["exclu"]:
        st.warning(f"Exclu du classement : {sc['motifs']}")

    k = st.columns(5)
    k[0].metric("Rang GARP", "—" if pd.isna(sc["rang"]) else f"{int(sc['rang'])} / {int(t['score'].notna().sum())}")
    k[1].metric("Score", "—" if pd.isna(sc["score"]) else f"{sc['score'] * 100:.1f}")
    k[2].metric("GP/A", "—" if pd.isna(sc["gpa"]) else f"{sc['gpa']:.3f}",
                None if pd.isna(sc["gpa_ajuste"]) else f"{sc['gpa_ajuste']:+.3f} vs secteur")
    k[3].metric("Book-to-market", "—" if pd.isna(sc["bm"]) else f"{sc['bm']:.3f}")
    k[4].metric("Capitalisation", "—" if pd.isna(mt["capitalisation_eur"]) else f"{mt['capitalisation_eur'] / 1e9:,.1f} Md€")

    a, b = st.columns([3, 2])
    with a:
        st.subheader("Ratios comparés au secteur")
        comp = p["comparaison"].copy()
        fig = go.Figure(go.Bar(x=comp["centile_dans_secteur"] * 100, y=comp["ratio"], orientation="h",
                               marker_color=PALETTE[0],
                               text=[f"{v:.0%}" if pd.notna(v) else "n.d." for v in comp["centile_dans_secteur"]],
                               textposition="outside"))
        fig.add_vline(x=50, line_dash="dot", line_color=theme.TEXTE_3)
        fig.update_layout(height=360, xaxis_title=f"Centile parmi {int(comp['nb_pairs'].max())} pairs du secteur "
                          "(part des pairs dont le ratio est inférieur)", xaxis_range=[0, 110], margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.subheader("Détail")
        tab = comp[["ratio", "titre", "mediane_pairs"]].rename(
            columns={"ratio": "Ratio", "titre": "Société", "mediane_pairs": "Médiane secteur"})
        st.dataframe(tab, hide_index=True, use_container_width=True, column_config={
            "Société": st.column_config.NumberColumn(format="%.3f"),
            "Médiane secteur": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Montants du dernier exercice publié, convertis en euros au taux de la date de calcul.")

    c, d = st.columns(2)
    with c:
        st.subheader("Position parmi les pairs")
        pairs = p["pairs"].dropna(subset=["gpa", "bm"])
        fig = px.scatter(pairs, x="bm", y="gpa", hover_name="nom", color_discrete_sequence=[PALETTE[2]],
                         labels={"bm": "Book-to-market", "gpa": "GP/A"})
        if pd.notna(sc["gpa"]) and pd.notna(sc["bm"]):
            fig.add_trace(go.Scatter(x=[sc["bm"]], y=[sc["gpa"]], mode="markers+text", text=[idt["nom"]],
                                     textposition="top center", marker=dict(size=14, color=PALETTE[1]),
                                     name=idt["nom"]))
        fig.update_layout(height=380, showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with d:
        st.subheader("Cours sur deux ans, base 100")
        if pd.notna(idt["ticker"]):
            try:
                px_t = cours_titres((idt["ticker"],))[idt["ticker"]].dropna()
                bench = cours_benchmark()
                debut = px_t.index.max() - pd.DateOffset(years=2)
                s1 = px_t[px_t.index >= debut]
                s2 = bench[bench.index >= debut]
                df = pd.DataFrame({idt["nom"]: s1 / s1.iloc[0] * 100,
                                   "STOXX Europe 600 (ETF)": s2 / s2.iloc[0] * 100})
                fig = px.line(df, color_discrete_sequence=[PALETTE[1], PALETTE[0]],
                              labels={"value": "base 100", "index": "", "variable": ""})
                fig.update_layout(height=380, margin=dict(t=10), xaxis_title=None,
                                  legend=dict(orientation="h", y=1.08, x=0))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Cours de clôture du titre (non ajusté des dividendes) et ETF capitalisant.")
            except Exception:                           # noqa: BLE001
                st.info("Historique de cours indisponible pour ce titre.")

    st.subheader("Pairs du secteur")
    pr = p["pairs"].rename(columns={"nom": "Société", "pays": "Pays", "rang": "Rang", "score": "Score",
                                    "gpa": "GP/A", "bm": "B/M", "roe": "ROE", "marge_brute_pct": "Marge brute",
                                    "capitalisation_eur": "Capitalisation (M€)"})
    pr["Capitalisation (M€)"] = pr["Capitalisation (M€)"] / 1e6
    pr["Score"] = pr["Score"] * 100
    st.dataframe(pr, hide_index=True, use_container_width=True, column_config={
        "Rang": st.column_config.NumberColumn(format="%d"), "Score": st.column_config.NumberColumn(format="%.1f"),
        "GP/A": st.column_config.NumberColumn(format="%.3f"), "B/M": st.column_config.NumberColumn(format="%.3f"),
        "ROE": st.column_config.NumberColumn(format="percent"),
        "Marge brute": st.column_config.NumberColumn(format="percent"),
        "Capitalisation (M€)": st.column_config.NumberColumn(format="localized")})

    with st.expander("Provenance des données"):
        for k2, v in p["provenance"].items():
            st.markdown(f"- **{k2}** : {v}")
        st.markdown("\n".join(f"- {l}" for l in m1_garp.expliquer_score(t, idt["ticker"])))


# ---------------------------------------------- pages des autres membres -----
def a_integrer(titre: str, membre: str, contrat: list[str]):
    def page():
        barre_laterale()
        st.title(titre)
        st.info(f"Page du {membre}, à intégrer. Le membre 1 fournit déjà `get_universe()` et "
                "`get_factor_table(as_of)` dans `polaris_lab/m1_garp.py`.")
        st.markdown("Contrat de sortie attendu :\n" + "\n".join(f"- `{c}`" for c in contrat))
    page.__name__ = "page_" + titre.lower().replace(" ", "_").replace("&", "")
    return page



# -------------------- Raccordement de la page du membre 3 --------------------
@st.cache_data(ttl=6 * 3600, show_spinner="Calcul de la table GARP…")
def _m3_table_facteurs(convention: str, jeton: int):
    """Comme m3_app.py, évite les colonnes de prix Yahoo dupliquées."""
    univers = m1_data.get_universe()
    if univers.empty:
        return None
    if univers["ticker"].dropna().is_unique:
        return m1_garp.get_factor_table(convention=convention, rafraichir=jeton > 0)
    sources = m3_portfolio._charger_sources_facteurs(univers)
    return m1_garp.calculer_facteurs(
        univers, *sources, pd.Timestamp.today().normalize(), convention=convention
    )


def page_portfolio_integree():
    convention = barre_laterale()
    try:
        table = _m3_table_facteurs(convention, st.session_state.get("jeton", 0))
    except Exception as exc:
        st.error("Impossible de charger les données GARP pour le Portfolio Builder.")
        st.caption(str(exc))
        return
    render_portfolio_page(table, convention)

# Navigation en barre du haut, regroupee par etape du parcours utilisateur :
# chercher les titres, puis construire et evaluer le portefeuille.
pages = {
    "Recherche": [
        st.Page(page_screener, title="Stock Screener", icon=":material/filter_list:", default=True),
        st.Page(page_company, title="Company Analysis", icon=":material/apartment:"),
    ],
    "Allocation": [
        st.Page(render_macro_dashboard, title="Macro Dashboard", icon=":material/public:"),
        st.Page(page_portfolio_integree, title="Portfolio & Backtest", icon=":material/donut_small:"),
    ],
}
st.navigation(pages, position="top").run()
