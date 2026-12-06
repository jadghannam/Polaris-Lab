# -*- coding: utf-8 -*-
"""
Membre 1 - pages Selection et Analyse societe, une fonction par page.
Les calculs sont dans m1_garp / m1_data ; ici on ne fait qu'afficher.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import m1_garp, theme
from . import ui_commun as ui

PALETTE = theme.SEQUENCE
FMT_PCT = st.column_config.NumberColumn(format="%.1f %%")
METHODE = ("Qualité = marge brute / actif (Novy-Marx, 2013), comparée au sein du secteur · "
           "Valorisation = fonds propres / capitalisation · Score = 50 % + 50 % des deux rangs.")


def _vue(t: pd.DataFrame) -> pd.DataFrame:
    """Titres de l'univers apres les filtres communs (sans recalcul des scores)."""
    p = ui.params()
    return m1_garp.filtrer(t, p["secteurs"], p["pays"])


# ------------------------------------------------------------ Selection ------
def page_classement():
    t = ui.table()
    ui.bandeau("Classement GARP", METHODE, t)
    if t is None:
        return
    vue = _vue(t)
    classes = vue[vue["score"].notna()]
    cv = m1_garp.couverture(t)
    c = st.columns(4)
    c[0].metric("Titres classés", f"{cv['classes']} / {cv['titres']}")
    c[1].metric("Après filtres", len(classes))
    c[2].metric("Meilleur score", classes.iloc[0]["nom"].title() if len(classes) else "—")
    c[3].metric("Cours au", pd.Timestamp(t["date_cours"].dropna().max()).strftime("%d/%m/%y"))
    if len(classes) < 10:
        st.warning(f"Seulement {len(classes)} titres classés avec ces filtres : trop peu pour un "
                   "portefeuille de 10 titres. Élargis la sélection dans Paramètres.",
                   icon=":material/warning:")

    colonnes = {"rang": "Rang", "nom": "Société", "ticker": "Ticker", "pays": "Pays",
                "secteur": "Secteur", "gpa": "GP/A", "bm": "B/M", "rang_qualite": "Qualité",
                "rang_valorisation": "Valorisation", "score": "Score"}
    aff = classes[list(colonnes)].rename(columns=colonnes).reset_index(drop=True)
    for k in ("Qualité", "Valorisation", "Score"):
        aff[k] = aff[k] * 100
    choix = st.dataframe(
        aff, hide_index=True, use_container_width=True, height=390,
        on_select="rerun", selection_mode="single-row", key="classement_table",
        column_config={
            "Rang": st.column_config.NumberColumn(format="%d", width="small"),
            "GP/A": st.column_config.NumberColumn(format="%.3f"),
            "B/M": st.column_config.NumberColumn(format="%.3f"),
            "Qualité": FMT_PCT, "Valorisation": FMT_PCT,
            "Score": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=100)})
    lignes = choix.selection.rows if choix else []
    a, b, c2 = st.columns([2, 2, 1])
    if lignes:
        ticker = aff.iloc[lignes[0]]["Ticker"]
        if a.button(f"Ouvrir la fiche de {aff.iloc[lignes[0]]['Société'].title()}",
                    icon=":material/apartment:", on_click=ui.choisir_societe, args=(ticker,),
                    key="vers_fiche", use_container_width=True):
            ui.aller("fiche")
    else:
        a.caption("Sélectionnez une ligne pour ouvrir la fiche de la société.")
    if b.button("Créer un portefeuille avec ces filtres", icon=":material/add_circle:",
                use_container_width=True):
        from .pages_portefeuilles import fenetre_nouveau
        p = ui.params()
        fenetre_nouveau(secteurs=p["secteurs"], pays=p["pays"])
    c2.download_button("CSV", classes.to_csv(index=False).encode("utf-8-sig"), "polaris_garp.csv",
                       "text/csv", icon=":material/download:", use_container_width=True)


def page_carte():
    t = ui.table()
    ui.bandeau("Carte qualité / valorisation",
               "Chaque point est un titre classé. En haut à droite : rentable et bon marché.", t)
    if t is None:
        return
    classes = _vue(t)
    classes = classes[classes["score"].notna()]
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = px.scatter(classes, x="rang_valorisation", y="rang_qualite", color="secteur",
                         hover_name="nom", hover_data={"ticker": True, "score": ":.3f", "rang": True},
                         color_discrete_sequence=PALETTE,
                         labels={"rang_valorisation": "Rang valorisation (1 = la moins chère)",
                                 "rang_qualite": "Rang qualité (1 = la plus rentable)", "secteur": ""})
        fig.add_shape(type="rect", x0=0.5, y0=0.5, x1=1, y1=1, line=dict(width=0),
                      fillcolor=theme.ACCENT_FOND, opacity=.6, layer="below")
        fig.update_layout(height=520, margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        st.subheader("Titres classés par secteur")
        par = classes.groupby("secteur").size().sort_values()
        fig = px.bar(par, orientation="h", color_discrete_sequence=[theme.ACCENT],
                     labels={"value": "titres classés", "secteur": ""})
        fig.update_layout(height=480, showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)


def page_donnees():
    t = ui.table()
    ui.bandeau("Qualité des données",
               "Couverture des sources et motif de chaque exclusion : aucun titre ne disparaît sans raison.",
               t, reglages=False)
    if t is None:
        return
    cv = m1_garp.couverture(t)
    c = st.columns(4)
    c[0].metric("Titres de l'univers", cv["titres"])
    c[1].metric("Comptes disponibles", f"{cv['avec_comptes'] / max(cv['titres'], 1):.0%}")
    c[2].metric("Classés", cv["classes"])
    c[3].metric("Exclus", cv["exclus"])
    a, b = st.columns([2, 3])
    with a:
        st.subheader("Motifs d'exclusion")
        motifs = t["motifs"].replace("", pd.NA).dropna().str.split(" ; ").explode()
        st.dataframe(motifs.value_counts().rename("titres").to_frame(), use_container_width=True, height=330)
        st.caption("Règles fixes : secteur financier (marge brute non comparable), donnée manquante, "
                   "fonds propres ≤ 0, comptes de plus de 18 mois, B/M hors de [0,01 ; 3].")
    with b:
        st.subheader("Titres exclus")
        ex = t[t["exclu"]][["nom", "ticker", "pays", "secteur", "motifs"]].rename(columns={
            "nom": "Société", "ticker": "Ticker", "pays": "Pays", "secteur": "Secteur", "motifs": "Motif"})
        st.dataframe(ex, hide_index=True, use_container_width=True, height=380)


def page_methode():
    t = ui.table()
    ui.bandeau("Méthode de classement",
               "Comment le score d'un titre est calculé, et pourquoi la méthode mixte est retenue.",
               t, reglages=False)
    if t is None:
        return
    a, b = st.columns([3, 2])
    with a:
        with st.container(border=True):
            st.subheader("Calcul détaillé d'un titre")
            classes = t[t["score"].notna()]
            options = (classes["ticker"] + " · " + classes["nom"]).tolist()
            choix = st.selectbox("Titre", options, label_visibility="collapsed")
            if choix:
                for ligne in m1_garp.expliquer_score(t, choix.split(" · ")[0]):
                    st.markdown(f"- {ligne}")
    with b:
        with st.container(border=True):
            st.subheader("Méthode retenue : mixte")
            st.markdown(
                "La **qualité** est comparée au sein du secteur : une banque et un éditeur de logiciels "
                "n'ont pas la même intensité en capital, sans cet ajustement on classerait des secteurs. "
                "La **valorisation** est comparée sur tout l'univers, pour garder un vrai pari de prix.")
            st.markdown("**Robustesse** : le même classement calculé avec les deux autres façons de "
                        "comparer, global et intra-sectoriel.")
            comp = m1_garp.comparer_conventions(t).rename(columns={
                "convention": "Méthode", "spearman_vs_retenue": "Corrélation", "top30_communs": "Top 30 communs"})
            st.dataframe(comp, hide_index=True, use_container_width=True,
                         column_config={"Corrélation": st.column_config.NumberColumn(format="%.2f")})


# ------------------------------------------------------- Analyse societe ----
def _societe(t: pd.DataFrame):
    """Selecteur de societe commun aux trois pages, et profil correspondant."""
    options = t["ticker"].dropna().tolist()
    noms = dict(zip(t["ticker"], t["nom"]))
    p = ui.params()
    if p["societe"] not in options:
        p["societe"] = options[0] if options else None
    ticker = ui._widget(st.selectbox, "societe", "Société", options,
                        format_func=lambda x: f"{noms.get(x, x)} · {x}", label_visibility="collapsed")
    try:
        return m1_garp.get_company_profile(ticker, t)
    except KeyError:
        st.error("Société introuvable.")
        return None


def _entete_societe(t, p):
    idt, sc = p["identite"], p["score"]
    st.markdown(f"**{idt['nom']}** · {idt['pays']} · {idt['secteur']} · ISIN {idt['id']} · "
                f"poids dans l'indice {idt['poids_indice']:.2%}")
    if sc["exclu"]:
        st.warning(f"Exclu du classement : {sc['motifs']}", icon=":material/info:")


def page_fiche():
    t = ui.table()
    ui.bandeau("Fiche société", None, t, reglages=False)
    if t is None:
        return
    p = _societe(t)
    if p is None:
        return
    _entete_societe(t, p)
    sc, mt = p["score"], p["montants_eur"]
    k = st.columns(5)
    k[0].metric("Rang GARP", "—" if pd.isna(sc["rang"]) else f"{int(sc['rang'])} / {int(t['score'].notna().sum())}")
    k[1].metric("Score", "—" if pd.isna(sc["score"]) else f"{sc['score'] * 100:.1f}")
    k[2].metric("GP/A", "—" if pd.isna(sc["gpa"]) else f"{sc['gpa']:.3f}",
                None if pd.isna(sc["gpa_ajuste"]) else f"{sc['gpa_ajuste']:+.3f} vs secteur")
    k[3].metric("Book-to-market", "—" if pd.isna(sc["bm"]) else f"{sc['bm']:.3f}")
    k[4].metric("Capitalisation", "—" if pd.isna(mt["capitalisation_eur"]) else f"{mt['capitalisation_eur'] / 1e9:,.1f} Md€")
    a, b = st.columns([3, 2])
    comp = p["comparaison"].copy()
    with a:
        fig = go.Figure(go.Bar(x=comp["centile_dans_secteur"] * 100, y=comp["ratio"], orientation="h",
                               marker_color=theme.ACCENT,
                               text=[f"{v:.0%}" if pd.notna(v) else "n.d." for v in comp["centile_dans_secteur"]],
                               textposition="outside"))
        fig.add_vline(x=50, line_dash="dot", line_color=theme.TEXTE_3)
        fig.update_layout(height=330, xaxis_title=f"Centile parmi {int(comp['nb_pairs'].max())} pairs du secteur",
                          xaxis_range=[0, 112], margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        tab = comp[["ratio", "titre", "mediane_pairs"]].rename(
            columns={"ratio": "Ratio", "titre": "Société", "mediane_pairs": "Médiane secteur"})
        st.dataframe(tab, hide_index=True, use_container_width=True, height=330, column_config={
            "Société": st.column_config.NumberColumn(format="%.3f"),
            "Médiane secteur": st.column_config.NumberColumn(format="%.3f")})
    ui.lien("pairs", "Comparer aux pairs du secteur", ":material/groups:")


def page_pairs():
    t = ui.table()
    ui.bandeau("Comparaison aux pairs", None, t, reglages=False)
    if t is None:
        return
    p = _societe(t)
    if p is None:
        return
    _entete_societe(t, p)
    idt, sc = p["identite"], p["score"]
    a, b = st.columns([2, 3])
    with a:
        pairs = p["pairs"].dropna(subset=["gpa", "bm"])
        fig = px.scatter(pairs, x="bm", y="gpa", hover_name="nom", color_discrete_sequence=[theme.SAUGE],
                         labels={"bm": "Book-to-market", "gpa": "GP/A"})
        if pd.notna(sc["gpa"]) and pd.notna(sc["bm"]):
            fig.add_trace(go.Scatter(x=[sc["bm"]], y=[sc["gpa"]], mode="markers+text", text=[idt["nom"]],
                                     textposition="top center", marker=dict(size=14, color=theme.ACCENT),
                                     name=idt["nom"]))
        fig.update_layout(height=420, showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        pr = p["pairs"].rename(columns={"nom": "Société", "pays": "Pays", "rang": "Rang", "score": "Score",
                                        "gpa": "GP/A", "bm": "B/M", "roe": "ROE", "marge_brute_pct": "Marge brute",
                                        "capitalisation_eur": "Capi. (M€)"})
        pr["Capi. (M€)"] = pr["Capi. (M€)"] / 1e6
        pr["Score"] = pr["Score"] * 100
        st.dataframe(pr.drop(columns=["ticker"]), hide_index=True, use_container_width=True, height=420,
                     column_config={
                         "Rang": st.column_config.NumberColumn(format="%d"),
                         "Score": st.column_config.NumberColumn(format="%.1f"),
                         "GP/A": st.column_config.NumberColumn(format="%.3f"),
                         "B/M": st.column_config.NumberColumn(format="%.3f"),
                         "ROE": st.column_config.NumberColumn(format="percent"),
                         "Marge brute": st.column_config.NumberColumn(format="percent"),
                         "Capi. (M€)": st.column_config.NumberColumn(format="localized")})


def page_cours():
    t = ui.table()
    ui.bandeau("Cours contre l'indice", None, t, reglages=False)
    if t is None:
        return
    p = _societe(t)
    if p is None:
        return
    _entete_societe(t, p)
    idt = p["identite"]
    a, b = st.columns([3, 1])
    with a:
        try:
            px_t = ui.cours_titres((idt["ticker"],))[idt["ticker"]].dropna()
            bench = ui.cours_benchmark()
            debut = px_t.index.max() - pd.DateOffset(years=2)
            s1, s2 = px_t[px_t.index >= debut], bench[bench.index >= debut]
            df = pd.DataFrame({idt["nom"]: s1 / s1.iloc[0] * 100, "STOXX Europe 600 (ETF)": s2 / s2.iloc[0] * 100})
            fig = px.line(df, color_discrete_sequence=[theme.ACCENT, theme.SAUGE],
                          labels={"value": "base 100", "index": "", "variable": ""})
            fig.update_layout(height=440, margin=dict(t=10, b=10), xaxis_title=None,
                              legend=dict(orientation="h", y=1.06, x=0))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Deux ans, base 100. Cours de clôture du titre (non ajusté des dividendes) et ETF capitalisant.")
        except Exception:                               # noqa: BLE001
            st.info("Historique de cours indisponible pour ce titre.")
    with b:
        with st.container(border=True):
            st.markdown("**Provenance**")
            for k2, v in p["provenance"].items():
                st.caption(f"{k2} : {v}")
