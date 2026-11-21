# -*- coding: utf-8 -*-
"""Page Streamlit Backtesting & Performance Analysis de Polaris (membre 4).

Copier dans : polaris_lab/m4_page.py
Conserver le moteur de calcul existant : m4_backtest.py à la racine.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from m4_backtest import (
    audit_backtest_biases,
    build_comparison_curves,
    calculate_active_metrics,
    calculate_performance_metrics,
    compare_strategies,
    load_benchmark,
    load_portfolio_allocations,
    load_stock_returns_eur,
)

BENCHMARK = "STOXX Europe 600"
DATE_MIN = date(2023, 6, 30)
DATE_MAX_TESTEE = date(2026, 7, 3)
PERCENT_METRICS = {
    "Total Return", "Annual Return", "Annual Volatility",
    "Max Drawdown", "Tracking Error", "Annual Active Return",
}


def _dates_trimestrielles(debut: date, fin: date) -> list[str]:
    """Dates de décision aux fins de trimestre, incluses dans la fenêtre."""
    return pd.date_range(
        start=pd.Timestamp(debut), end=pd.Timestamp(fin), freq="QE-DEC"
    ).strftime("%Y-%m-%d").tolist()


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def _calculer(n: int, lam: float, debut_iso: str, fin_iso: str):
    debut = date.fromisoformat(debut_iso)
    fin = date.fromisoformat(fin_iso)
    decisions = _dates_trimestrielles(debut, fin)
    if not decisions:
        raise ValueError("Aucune décision trimestrielle dans la période sélectionnée.")

    # Comparaison exploratoire : fondamentaux non point-in-time.
    # Mode live : séries macro historiques actuelles (susceptibles de révision),
    # dates de publication estimées ; aucun signal synthétique demandé.
    history, diagnostics = load_portfolio_allocations(
        dates=decisions, n=n, lam=lam, macro_mode="live"
    )
    if history.empty:
        raise ValueError("Aucun portefeuille construit pour cette fenêtre.")

    expected = set(decisions)
    available = set(pd.to_datetime(history["date"]).dt.strftime("%Y-%m-%d"))
    if expected != available:
        raise ValueError(
            "Allocations manquantes aux dates : " + ", ".join(sorted(expected - available))
        )
    if "n_macro_signals" not in diagnostics.columns:
        raise ValueError("Diagnostic des signaux macro absent : provenance non vérifiable.")
    n_signals = pd.to_numeric(diagnostics["n_macro_signals"], errors="coerce")
    if n_signals.isna().any() or (n_signals <= 0).any():
        dates_sans_signaux = diagnostics.loc[n_signals.isna() | (n_signals <= 0), "date"]
        raise ValueError(
            "Aucun signal macro valide pour : "
            + ", ".join(dates_sans_signaux.astype(str).tolist())
        )
    weights_sum = history.groupby("date")[["weight_garp", "weight_garp_macro"]].sum()
    if not np.allclose(weights_sum.to_numpy(), 1.0, atol=1e-6):
        raise ValueError("Les pondérations GARP ou macro ne totalisent pas 100 %.")

    tickers = sorted(history["ticker"].dropna().unique().tolist())
    # Historique antérieur pour calculer les rendements quotidiens à la première décision.
    download_start = (debut - timedelta(days=35)).isoformat()
    # Yahoo : borne de fin exclusive.
    download_end = (fin + timedelta(days=1)).isoformat()
    returns = load_stock_returns_eur(
        tickers=tickers, start_date=download_start, end_date=download_end
    )
    if returns.empty:
        raise ValueError("Pas de cours disponibles sur cette fenêtre.")
    missing = set(tickers) - set(returns.columns)
    if missing:
        raise ValueError("Cours manquants pour : " + ", ".join(sorted(missing)))
    if returns[tickers].isna().any().any():
        raise ValueError("Des rendements quotidiens sont manquants.")

    # Conserver quelques séances avant la première décision : elles servent
    # de référence VL=100 si la fin de trimestre tombe un jour non coté.
    returns = returns.loc[returns.index >= pd.Timestamp(debut - timedelta(days=10))]
    returns = returns.loc[returns.index <= pd.Timestamp(fin)]
    if returns.empty:
        raise ValueError("Aucune séance de négociation après la date de début.")

    garp, macro = compare_strategies(returns, history)
    if not (garp["turnover"] > 0).any():
        raise ValueError(
            "Aucune décision n'a pu être exécutée. Choisir une date de fin plus tardive."
        )
    reference = load_benchmark(download_start)
    curves = build_comparison_curves(garp, macro, reference, returns.index)
    curves = curves.loc[curves.index <= pd.Timestamp(fin)]
    if len(curves) < 3:
        raise ValueError("Pas assez de séances pour calculer les performances.")

    audit = audit_backtest_biases(history, diagnostics, returns)
    metrics = {}
    for strategy in curves.columns:
        values = pd.DataFrame({"portfolio_value": curves[strategy].iloc[1:]})
        metrics[strategy] = calculate_performance_metrics(values)
    table = pd.concat([
        pd.DataFrame(metrics),
        calculate_active_metrics(curves, benchmark_col=BENCHMARK),
    ])
    table.loc["Tracking Error", BENCHMARK] = 0.0
    table.loc["Annual Active Return", BENCHMARK] = 0.0
    # Information Ratio du benchmark : 0/0 = non défini.
    return history, diagnostics, garp, macro, curves, audit, table, decisions


def _formater_table(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy().astype(object)
    for metric in table.index:
        for strategy in table.columns:
            value = table.loc[metric, strategy]
            if pd.isna(value):
                result.loc[metric, strategy] = "—"
            elif metric in PERCENT_METRICS:
                result.loc[metric, strategy] = f"{value:.2%}"
            else:
                result.loc[metric, strategy] = f"{value:.2f}"
    return result


def page_backtesting() -> None:
    st.title("Backtesting & Performance Analysis")
    st.caption(
        "Polaris · GARP / GARP + Macro / STOXX Europe 600 · "
        "Simulation exploratoire en euros, VL base 100"
    )
    st.warning(
        "**Résultats non point-in-time.** L'univers est reconstruit à partir de "
        "l'univers actuel (biais du survivant), les comptes Yahoo peuvent avoir "
        "été retraités (biais d'anticipation). Les signaux macro utilisent "
        "**le mode live (BCE/FRED selon disponibilité)**, mais les séries "
        "peuvent avoir été révisées et les dates de publication sont estimées. "
        "Ceci ne valide pas historiquement la stratégie."
    )

    with st.form("m4_form"):
        st.markdown("**Fenêtre de simulation**")
        d1, d2 = st.columns(2)
        debut = d1.date_input(
            "Date de début (première décision possible)", value=DATE_MIN,
            min_value=DATE_MIN, max_value=DATE_MAX_TESTEE,
            format="DD/MM/YYYY",
        )
        fin = d2.date_input(
            "Date de fin des performances", value=DATE_MAX_TESTEE,
            min_value=DATE_MIN, max_value=DATE_MAX_TESTEE,
            format="DD/MM/YYYY",
        )
        a, b = st.columns(2)
        n = a.number_input(
            "Titres par portefeuille", min_value=10, max_value=30,
            value=20, step=1,
        )
        lam = b.slider("Intensité du tilt macro (λ)", 0.0, 1.0, 0.5, 0.05)
        st.caption(
            "Décisions automatiques en fin de trimestre, exécution à la séance suivante "
            "selon le moteur, frais de 0,10 % par montant échangé. "
            "Fenêtre limitée à celle testée jusqu'au 03/07/2026."
        )
        lancer = st.form_submit_button("Lancer l'analyse", type="primary")

    if not lancer:
        st.info("Choisis les paramètres puis clique sur « Lancer l'analyse ».")
        return

    if debut >= fin:
        st.error("La date de fin doit être postérieure à la date de début.")
        return
    decisions = _dates_trimestrielles(debut, fin)
    if not decisions:
        st.error("Cette période ne contient aucune fin de trimestre utilisable.")
        return
    if (pd.Timestamp(fin) - pd.Timestamp(decisions[0])).days < 2:
        st.error("La fenêtre se termine trop près de la première décision trimestrielle.")
        return

    try:
        with st.spinner("Construction des allocations et calcul des performances…"):
            history, diagnostics, garp, macro, curves, audit, table, decisions = _calculer(
                int(n), float(lam), debut.isoformat(), fin.isoformat()
            )
    except Exception as exc:
        st.error("Impossible de construire le backtest avec les données disponibles.")
        st.caption(f"{type(exc).__name__} : {exc}")
        return

    executions_garp = garp.loc[garp["turnover"] > 0]
    executions_macro = macro.loc[macro["turnover"] > 0]
    st.caption(
        f"Période comparative : {curves.index.min():%d/%m/%Y} – "
        f"{curves.index.max():%d/%m/%Y} · "
        f"{len(decisions)} décisions programmées · "
        f"{len(executions_garp)} rééquilibrages GARP exécutés · "
        f"{history['ticker'].nunique()} actions distinctes."
    )
    st.subheader("Performance cumulée")
    cards = st.columns(3)
    for box, strategy in zip(cards, curves.columns):
        value = curves[strategy].iloc[-1] / 100 - 1
        box.metric(strategy, f"{value:+.2%}")

    st.subheader("Évolution de la valeur liquidative")
    fig = go.Figure()
    for strategy in curves.columns:
        fig.add_trace(go.Scatter(
            x=curves.index, y=curves[strategy], name=strategy,
            mode="lines",
            hovertemplate="%{x|%d/%m/%Y} : %{y:.2f}<extra>%{fullData.name}</extra>",
        ))
    fig.add_hline(y=100, line_dash="dot", line_color="gray")
    fig.update_layout(
        xaxis_title="Date", yaxis_title="VL du portefeuille (base 100)",
        legend=dict(orientation="h", y=-0.2), height=460,
        margin=dict(t=20, b=70),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance et risque")
    st.dataframe(_formater_table(table), use_container_width=True)
    st.caption(
        "Information Ratio du benchmark : non applicable (0/0). "
        "Sharpe avec taux sans risque annuel de 2 %."
    )

    st.subheader("Rééquilibrages et allocations")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Transactions — GARP**")
        st.dataframe(
            executions_garp[["turnover", "portfolio_value"]],
            use_container_width=True,
        )
    with c2:
        st.markdown("**Transactions — GARP + Macro**")
        st.dataframe(
            executions_macro[["turnover", "portfolio_value"]],
            use_container_width=True,
        )
    with st.expander("Détail des titres et des poids par décision"):
        st.dataframe(
            history[["date", "ticker", "sector", "weight_garp", "weight_garp_macro"]],
            use_container_width=True, hide_index=True,
        )

    st.subheader("Couverture des signaux macro")
    macro_coverage = diagnostics[["date", "n_macro_signals", "active_share"]].copy()
    st.dataframe(macro_coverage, hide_index=True, use_container_width=True)
    st.caption(
        "Le nombre de signaux disponibles varie suivant les dates. En mode live, "
        "la source Eurostat peut être indisponible et un repli FRED peut être utilisé. "
        "Données macro actuelles, susceptibles de révisions : non point-in-time strict."
    )

    st.subheader("Audit méthodologique")
    st.dataframe(audit["timeline"], hide_index=True, use_container_width=True)
    if audit["chronological_ok"]:
        st.success(
            "Exécutions postérieures aux dates de décision "
            "(convention simplifiée de clôture)."
        )
    if not audit["point_in_time_ok"]:
        st.error(
            "Historique NON point-in-time : biais du survivant et biais "
            "d'anticipation sur les fondamentaux non éliminés."
        )
    st.caption(
        "Prix ajustés Yahoo, conversions FX en EUR, derniers cours reportés "
        "jusqu'à 3 séances. Horaires de marché, liquidité, impact de marché "
        "et frais du benchmark non modélisés."
    )
    with st.expander("Diagnostics du membre 3 et réserves détaillées"):
        st.dataframe(
            diagnostics.drop(columns=["warnings"], errors="ignore"),
            hide_index=True, use_container_width=True,
        )
        for warning in dict.fromkeys(str(w) for w in audit["warnings"]):
            st.write("• " + warning)
