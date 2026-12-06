# -*- coding: utf-8 -*-
"""Page Streamlit Backtesting & Performance Analysis de Polaris (membre 4).

Copier dans : polaris_lab/m4_page.py
Conserver le moteur de calcul existant : m4_backtest.py à la racine.
"""
from __future__ import annotations

from datetime import date, timedelta, datetime, timezone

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
    """Décisions trimestrielles strictement antérieures à la fin du backtest.

    Une décision prise à la clôture du dernier jour simulé ne peut pas être
    exécutée à la séance suivante dans la période demandée. Elle est donc
    exclue, tout en conservant les cours et performances du jour de fin.
    """
    return pd.date_range(
        start=pd.Timestamp(debut),
        end=pd.Timestamp(fin) - pd.Timedelta(days=1),
        freq="QE-DEC",
    ).strftime("%Y-%m-%d").tolist()


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def _calculer(n: int, lam: float, debut_iso: str, fin_iso: str,
              sectors: tuple[str, ...], countries: tuple[str, ...],
              max_stock_weight: float, max_sector_weight: float,
              convention: str, macro_mode: str):
    debut = date.fromisoformat(debut_iso)
    fin = date.fromisoformat(fin_iso)
    decisions = _dates_trimestrielles(debut, fin)
    if not decisions:
        raise ValueError("Aucune décision trimestrielle dans la période sélectionnée.")

    # Comparaison exploratoire : fondamentaux non point-in-time.
    # Mode live : séries macro historiques actuelles (susceptibles de révision),
    # dates de publication estimées ; aucun signal synthétique demandé.
    history, diagnostics = load_portfolio_allocations(
        dates=decisions, n=n, lam=lam, macro_mode=macro_mode,
        sectors=sectors or None, countries=countries or None,
        max_stock_weight=max_stock_weight, max_sector_weight=max_sector_weight,
        convention=convention,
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
    if lam > 0 and (n_signals.isna().any() or (n_signals <= 0).any()):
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
    # Les absences pour des titres non encore cotés sont autorisées.
    # run_backtest rejette tout rendement manquant sur un titre réellement détenu.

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



def _drawdowns(curves: pd.DataFrame) -> pd.DataFrame:
    """Drawdown relatif à la VL maximale passée, calculé séparément par stratégie."""
    if curves.empty or (curves <= 0).any().any():
        raise ValueError("VL vide ou non positive : drawdown impossible.")
    return curves.div(curves.cummax()).sub(1.0)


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


def _export_metrics(table: pd.DataFrame) -> bytes:
    """Export numérique : rendements en fractions, unités explicites, précision stable."""
    export = table.rename_axis("metric").reset_index().copy()
    export.insert(
        1, "unit",
        export["metric"].map(
            lambda metric: "fraction (1 = 100 %)" if metric in PERCENT_METRICS
            else "ratio (sans unité)"
        ),
    )
    cols = [c for c in export.columns if c not in ("metric", "unit")]
    export[cols] = export[cols].round(8)
    return export.to_csv(index=False, na_rep="", float_format="%.8f").encode("utf-8-sig")


def _export_allocations(history: pd.DataFrame, executions_garp: pd.DataFrame) -> bytes:
    """Poids numériques arrondis et première exécution effective identifiée."""
    export = history.copy()
    execution_index = pd.DatetimeIndex(executions_garp.index).sort_values()
    dates = sorted(pd.to_datetime(export["date"]).dt.normalize().unique())
    execution_by_decision = {}
    for i, decision in enumerate(dates):
        upper = pd.Timestamp(dates[i + 1]) if i + 1 < len(dates) else None
        candidates = execution_index[execution_index > pd.Timestamp(decision)]
        if upper is not None:
            candidates = candidates[candidates < upper]
        execution_by_decision[pd.Timestamp(decision).strftime("%Y-%m-%d")] = (
            candidates[0].strftime("%Y-%m-%d") if len(candidates) else ""
        )
    dates_str = pd.to_datetime(export["date"]).dt.strftime("%Y-%m-%d")
    export.insert(1, "execution_date", dates_str.map(execution_by_decision))
    numeric_cols = export.select_dtypes(include="number").columns
    export[numeric_cols] = export[numeric_cols].round(8)
    return export.to_csv(index=False, float_format="%.8f").encode("utf-8-sig")


def _export_parametres(
    n: int, lam: float, debut_iso: str, fin_iso: str,
    decisions: list[str], curves: pd.DataFrame, config: dict,
) -> bytes:
    """Hypothèses du backtest sans mélanger métadonnées et séries historiques."""
    items = [
        ("date_debut", debut_iso, "date ISO", "Début demandé"),
        ("date_fin", fin_iso, "date ISO", "Fin demandée"),
        ("premiere_observation", curves.index.min().strftime("%Y-%m-%d"), "date ISO", "Première date de VL exportée"),
        ("derniere_observation", curves.index.max().strftime("%Y-%m-%d"), "date ISO", "Dernière date de VL exportée"),
        ("nombre_titres", str(n), "titres", "Nombre cible de titres par portefeuille"),
        ("lambda_macro", f"{lam:.2f}", "fraction de 0 à 1", "Intensité du filtre macroéconomique"),
        ("mode_macro", config["macro_mode"], "texte", "Mode des données macro"),
        ("filtre_macro_actif", str(config["macro_active"]), "booléen", "Activation du filtre macro"),
        ("secteurs_autorises", "; ".join(config["sectors"]) or "Tous", "liste", "Filtres sectoriels du portefeuille"),
        ("pays_autorises", "; ".join(config["countries"]) or "Tous", "liste", "Filtres pays du portefeuille"),
        ("plafond_par_titre", str(config["max_stock_weight"]), "fraction", "Contrainte par action"),
        ("plafond_sectoriel", str(config["max_sector_weight"]), "fraction", "Contrainte par secteur"),
        ("convention_classement", config["convention"], "texte", "Convention de classement GARP"),
        ("benchmark", BENCHMARK, "texte", "Indice de référence"),
        ("frais_transaction", "10", "points de base (pb)", "Coût modélisé par montant échangé"),
        ("taux_sans_risque_annuel", "0.02", "fraction/an", "Taux utilisé dans le ratio de Sharpe"),
        ("seances_par_an", "252", "jours de bourse", "Convention d'annualisation des métriques"),
        ("nombre_decisions", str(len(decisions)), "dates", "Nombre de décisions trimestrielles"),
        ("vl_initiale", "100", "base 100", "Séries de VL pour reconstruire les rendements"),
        ("rendements_metrics", "fraction", "1 = 100 %", "Les valeurs de performances dans metrics ne sont pas multipliées par 100"),
        ("point_in_time", "non", "texte", "Biais du survivant et d'anticipation non totalement corrigés"),
    ]
    return pd.DataFrame(items, columns=["parametre", "valeur", "unite", "description"]).to_csv(index=False).encode("utf-8-sig")


def page_backtesting(config: dict | None = None, avec_titre: bool = True) -> None:
    """Backtest lié aux choix actifs du membre 3 (pas de réglages N/λ distincts).

    avec_titre=False quand la page d'accueil de l'application fournit deja
    le titre et les parametres en cours.
    """
    if config is None:
        st.error("Ouvrez le backtest depuis l'application : il reprend les paramètres du portefeuille.")
        return
    if avec_titre:
        st.subheader("Backtesting & Performance")
        st.caption("Simulation historique des règles choisies dans Portfolio & Risk, "
                   "avec reconstruction des titres à chaque trimestre.")
    n = int(config["n"])
    lam = float(config["lam"]) if config["macro_active"] else 0.0
    # Periode gardee hors des cles de widgets : Streamlit les reinitialise quand
    # on change de page, et la periode choisie doit survivre a la navigation.
    periode = st.session_state.setdefault("m4_periode", (DATE_MIN, date(2026, 6, 30)))
    st.session_state["m4_debut"], st.session_state["m4_fin"] = periode
    with st.form("m4_form_integre"):
        st.markdown("**Période historique**")
        c1, c2 = st.columns(2)
        debut = c1.date_input("Début", min_value=DATE_MIN,
                              max_value=DATE_MAX_TESTEE, format="DD/MM/YYYY", key="m4_debut")
        fin = c2.date_input("Fin", min_value=DATE_MIN,
                            max_value=DATE_MAX_TESTEE, format="DD/MM/YYYY", key="m4_fin")
        lancer = st.form_submit_button(
            "Lancement du backtest", type="primary",
            on_click=lambda: st.session_state.update(
                m4_periode=(st.session_state["m4_debut"], st.session_state["m4_fin"])))

    st.caption(f"Paramètres du portefeuille : N = {n} · λ = {lam:.2f} · "
               f"plafond titre = {config['max_stock_weight']:.0%} · "
               f"plafond secteur = {config['max_sector_weight']:.0%} · "
               f"secteurs : {', '.join(config['sectors']) or 'Tous'} · "
               f"pays : {', '.join(config['countries']) or 'Tous'}")
    signature = (n, lam, debut.isoformat(), fin.isoformat(),
                 tuple(config["sectors"]), tuple(config["countries"]),
                 float(config["max_stock_weight"]), float(config["max_sector_weight"]),
                 str(config["convention"]), str(config["macro_mode"]))
    if lancer:
        st.session_state["m4_last_params"] = signature
    params = st.session_state.get("m4_last_params")
    if params is None:
        st.info("Choisissez la période, puis lancez le backtest. Il reprend les paramètres du "
                "portefeuille en cours.", icon=":material/info:")
        return
    if params != signature:
        st.info("Les paramètres du portefeuille ont changé : relancez le backtest "
                "pour mettre à jour les résultats et les exports.")
        return
    (n_run, lam_run, debut_iso, fin_iso, sectors_run, countries_run,
     stock_cap, sector_cap, convention_run, mode_run) = params
    debut_run, fin_run = date.fromisoformat(debut_iso), date.fromisoformat(fin_iso)
    if debut_run >= fin_run:
        st.error("La date de fin doit être postérieure à la date de début.")
        return
    decisions_attendues = _dates_trimestrielles(debut_run, fin_run)
    if not decisions_attendues:
        st.error("Cette période ne contient aucune fin de trimestre utilisable.")
        return
    if (pd.Timestamp(fin_run) - pd.Timestamp(decisions_attendues[0])).days < 2:
        st.error("La fenêtre se termine trop près de la première décision trimestrielle.")
        return

    try:
        with st.spinner("Calcul des portefeuilles et des performances…"):
            history, diagnostics, garp, macro, curves, audit, table, decisions = _calculer(
                n_run, lam_run, debut_iso, fin_iso,
                sectors_run, countries_run, stock_cap, sector_cap,
                convention_run, mode_run,
            )
    except Exception as exc:
        st.error("Impossible de construire le backtest avec les données disponibles.")
        st.caption(f"{type(exc).__name__} : {exc}")
        return

    executions_garp = garp.loc[garp["turnover"] > 0]
    executions_macro = macro.loc[macro["turnover"] > 0]

    st.divider()
    st.subheader("Performances")
    st.caption(
        f"**Paramètres du dernier calcul :** N = {n_run} titres · "
        f"λ = {lam_run:.2f} · {debut_run:%d/%m/%Y} au {fin_run:%d/%m/%Y}"
    )
    cards = st.columns(3)
    for container, strategy in zip(cards, curves.columns):
        performance = curves[strategy].iloc[-1] / 100 - 1
        container.metric(strategy, f"{performance:+.2%}")
    st.caption(
        f"{curves.index.min():%d/%m/%Y} – {curves.index.max():%d/%m/%Y} · "
        f"{len(decisions)} décisions trimestrielles · {len(executions_garp)} rééquilibrages "
        f"· {history['ticker'].nunique()} actions différentes sélectionnées"
    )

    # Les deux strategies peuvent donner exactement la meme courbe : λ = 0, un
    # seul secteur retenu, ou un plafond par titre qui bloque tous les poids
    # (10 titres a 10 %, 20 titres a 5 %...). On le detecte sur les donnees, et
    # on garde les deux traces pour que la legende reste complete.
    strategies_confondues = bool(np.allclose(
        curves["GARP"], curves["GARP + Macro"], rtol=0.0, atol=1e-9, equal_nan=True))
    chart_strategies = list(curves.columns)
    if strategies_confondues:
        st.caption(
            "Les courbes GARP et GARP + Macro sont confondues : avec ces paramètres, le filtre "
            "macro ne modifie aucune pondération (intensité λ nulle, un seul secteur retenu, ou "
            "plafond par titre qui bloque déjà tous les poids)."
        )

    def _style(strategy: str) -> dict:
        """Nom et trait de chaque courbe ; GARP + Macro en pointilles si confondue."""
        if strategies_confondues and strategy == "GARP + Macro":
            return {"name": "GARP + Macro (identique à GARP)", "line": {"dash": "dash"}}
        return {"name": strategy}

    st.markdown("**Performances cumulées (%)**")
    # Pure transformation d'affichage : les VL base 100 restent inchangées,
    # notamment pour les métriques et l'export CSV.
    performances_pct = curves.div(curves.iloc[0]).sub(1.0).mul(100.0)
    fig = go.Figure()
    for strategy in chart_strategies:
        fig.add_trace(go.Scatter(
            x=performances_pct.index, y=performances_pct[strategy],
            mode="lines", **_style(strategy),
            hovertemplate="%{x|%d/%m/%Y} : %{y:+.2f} %<extra>%{fullData.name}</extra>",
        ))
    fig.add_hline(y=0, line_dash="dot", line_color="#8B9387")
    fig.update_layout(
        xaxis_title="Date", yaxis_title="Performance cumulée (%)",
        legend=dict(orientation="h", y=-0.2), height=420,
        margin=dict(t=15, b=70),
    )
    st.plotly_chart(fig, use_container_width=True)

    risque, portefeuille, methode = st.tabs([
        "Risque & indicateurs", "Portefeuilles", "Méthodologie & exports"
    ])
    with risque:
        st.markdown("**Indicateurs de performance et de risques**")
        st.dataframe(_formater_table(table), use_container_width=True)
        st.caption(
            "Sharpe calculé avec un taux sans risque de 2 % par an. "
            "Information Ratio non défini pour le benchmark (0/0)."
        )
        st.markdown("**Historique des Drawdowns**")
        dd = _drawdowns(curves)
        fig_dd = go.Figure()
        for strategy in chart_strategies:
            fig_dd.add_trace(go.Scatter(
                x=dd.index, y=dd[strategy] * 100, mode="lines", **_style(strategy),
                hovertemplate="%{x|%d/%m/%Y} : %{y:.2f} %<extra>%{fullData.name}</extra>",
            ))
        # Axe plafonné à zéro, avec une marge basse pour les pertes maximales.
        dd_min = float(dd.min().min() * 100)
        marge_bas = max(0.5, abs(dd_min) * 0.04)
        fig_dd.update_layout(
            xaxis_title="Date", yaxis_title="Drawdown (%)",
            yaxis=dict(range=[min(dd_min - marge_bas, -1.0), 0], zeroline=True),
            legend=dict(orientation="h", y=-0.2), height=350,
            margin=dict(t=25, b=65),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

    with portefeuille:
        st.markdown("**Rééquilibrages exécutés**")
        a, b = st.columns(2)
        with a:
            st.caption("GARP")
            st.dataframe(
                executions_garp[["turnover", "portfolio_value"]],
                use_container_width=True,
            )
        with b:
            st.caption("GARP + Macro")
            st.dataframe(
                executions_macro[["turnover", "portfolio_value"]],
                use_container_width=True,
            )
        with st.expander("Voir les titres et pondérations à chaque décision"):
            st.dataframe(
                history[["date", "ticker", "sector", "weight_garp", "weight_garp_macro"]],
                use_container_width=True, hide_index=True,
            )
        with st.expander("Voir la couverture des signaux macro"):
            macro_coverage = diagnostics[["date", "n_macro_signals", "active_share"]].copy()
            st.dataframe(macro_coverage, hide_index=True, use_container_width=True)

    with methode:
        st.markdown("**Comment lire ces résultats ?**")
        st.markdown(
            "**Disclaimer :** backtest exploratoire et non point-in-time : "
            "biais du survivant et biais d’anticipation non éliminés. "
            "Les rendements ne constituent pas une preuve d’alpha réalisable."
        )
        st.markdown(
            "Les décisions sont prises en fin de trimestre et exécutées à la séance "
            "suivante selon le moteur. Coûts de transaction modélisés à 10 pb du "
            "montant échangé. Les prix ajustés Yahoo sont convertis en EUR."
        )
        with st.expander("Biais du survivant et biais d’anticipation"):
            st.markdown(
                "**Biais du survivant : non corrigé.** Les classements GARP sont "
                "reconstruits à partir d'un univers récent du STOXX Europe 600. "
                "Certaines sociétés sorties de l'indice peuvent manquer aux périodes "
                "historiques. Une correction rigoureuse demanderait les constituants "
                "à chaque trimestre, les titres radiés et la reconstruction complète "
                "du classement. Aucune décote arbitraire n'est appliquée."
            )
            st.markdown(
                "**Biais d'anticipation : partiellement contrôlé seulement.** "
                "Les comptes financiers Yahoo peuvent être retraités ; leurs dates "
                "de disponibilité sont approximées. Les indicateurs macro BCE/FRED "
                "peuvent avoir été révisés depuis les dates historiques."
            )
        with st.expander("Overfitting et biais de sélection de période"):
            st.markdown(
                "**Data snooping / overfitting.** La stratégie et ses paramètres sont "
                "évalués sur un échantillon historique unique, sans validation "
                "indépendante hors échantillon. Des choix faits après observation "
                "des résultats peuvent surestimer les performances attendues."
            )
            st.markdown(
                "**Biais de sélection de période.** La période sélectionnée ne "
                "représente pas nécessairement tous les régimes de marché. "
                "Les rendements et ratios de risque ne sont pas généralisables "
                "sans tests sur d'autres périodes et conditions de marché."
            )
        with st.expander("Téléchargements"):
            st.download_button(
                "VL quotidiennes (CSV)",
                data=curves.rename_axis("date").round(8).to_csv(float_format="%.8f").encode("utf-8-sig"),
                file_name="polaris_vl_comparaison.csv", mime="text/csv", key="m4_download_vl",
            )
            st.download_button(
                "Indicateurs (CSV)",
                data=_export_metrics(table),
                file_name="polaris_metrics.csv", mime="text/csv", key="m4_download_metrics",
            )
            st.download_button(
                "Allocations (CSV)",
                data=_export_allocations(history, executions_garp),
                file_name="polaris_allocations.csv", mime="text/csv", key="m4_download_allocations",
            )
            st.download_button(
                "Paramètres du backtest (CSV)",
                data=_export_parametres(n_run, lam_run, debut_iso, fin_iso, decisions, curves, config),
                file_name="polaris_parametres.csv", mime="text/csv", key="m4_download_parametres",
            )

    st.caption("Les performances passées ne préjugent pas des performances futures.")
