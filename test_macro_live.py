
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from polaris_module2.macro import macro_engine as me
from polaris_lab.m3_portfolio import (
    build_sector_allocation_history
)

from m4_backtest import (
    validate_weights,
    load_stock_returns_eur,
    run_backtest,
    load_benchmark,
    calculate_performance_metrics,
    calculate_active_metrics
)


if __name__ == "__main__":

    # ==========================================
    # 1. DATES HISTORIQUES
    # ==========================================

    decision_dates = [
        "2024-03-28",
        "2024-06-28"
    ]

    # ==========================================
    # 2. DONNÉES MACRO RÉELLES
    # ==========================================

    print("\nCHARGEMENT MACRO LIVE")

    macro_series, report = me.load_macro_data(
        mode="live"
    )

    for item in report:
        print(
            item.indicator,
            "| Source :", item.source_used,
            "| Fallback :", item.is_fallback
        )

    # ==========================================
    # 3. ALLOCATIONS DEMO ET LIVE
    # ==========================================

    sector_live = build_sector_allocation_history(
        dates=decision_dates,
        lam=0.5,
        base="equal",
        macro_series=macro_series,
        macro_mode="live"
    )

    sector_demo = build_sector_allocation_history(
        dates=decision_dates,
        lam=0.5,
        base="equal",
        macro_mode="demo"
    )

    def extract_weights(history, column):
        weights = history.pivot(
            index="date",
            columns="etf_ticker",
            values=column
        )
        weights.index = pd.to_datetime(weights.index)
        return weights.sort_index()

    weights_equal = extract_weights(
        sector_live, "weight_base"
    )

    weights_demo = extract_weights(
        sector_demo, "weight_macro"
    )

    weights_live = extract_weights(
        sector_live, "weight_macro"
    )

    print("\nVALIDATION DES ALLOCATIONS")

    for name, weights in {
        "Equal Weight": weights_equal,
        "Macro Demo": weights_demo,
        "Macro Live": weights_live
    }.items():
        print(name, ":", validate_weights(weights))

    # ==========================================
    # 4. COURS DES 11 ETF
    # ==========================================

    tickers = list(weights_equal.columns)

    returns_etf = load_stock_returns_eur(
        tickers=tickers,
        start_date="2024-03-01",
        end_date="2024-10-01"
    )

    print("\nDIMENSIONS RENDEMENTS")
    print(returns_etf.shape)

    # ==========================================
    # 5. BACKTEST DES TROIS ALLOCATIONS
    # ==========================================

    results_equal = run_backtest(
        returns_etf, weights_equal
    )

    results_demo = run_backtest(
        returns_etf, weights_demo
    )

    results_live = run_backtest(
        returns_etf, weights_live
    )

    # ==========================================
    # 6. BENCHMARK ET PÉRIODE COMMUNE
    # ==========================================

    first_trade = results_equal.index[
        results_equal["turnover"] > 0
    ][0]

    trading_dates = results_equal.index

    previous_dates = trading_dates[
        trading_dates < first_trade
    ]

    if len(previous_dates) == 0:
        raise ValueError(
            "Pas de date de référence avant investissement."
        )

    base_date = previous_dates[-1]

    investment_dates = trading_dates[
        trading_dates >= first_trade
    ]

    benchmark = load_benchmark("2024-03-01")

    if isinstance(benchmark, pd.DataFrame):
        benchmark = benchmark.squeeze("columns")

    benchmark.index = pd.to_datetime(benchmark.index)

    benchmark = benchmark.sort_index().reindex(
        investment_dates,
        method="ffill"
    )

    if benchmark.isna().any():
        raise ValueError("Données benchmark manquantes.")

    benchmark_vl = (
        100 * benchmark / benchmark.loc[first_trade]
    )

    curves = pd.DataFrame({
        "Sector Equal Weight": results_equal.loc[
            investment_dates, "portfolio_value"
        ],
        "Sector Macro Demo": results_demo.loc[
            investment_dates, "portfolio_value"
        ],
        "Sector Macro Live": results_live.loc[
            investment_dates, "portfolio_value"
        ],
        "STOXX Europe 600": benchmark_vl
    })

    curves.loc[base_date] = 100.0
    curves = curves.sort_index()

    assert np.allclose(curves.iloc[0].to_numpy(), 100)

    print("\nVL FINALES")
    print(curves.iloc[-1])

    # ==========================================
    # 7. INDICATEURS FINANCIERS
    # ==========================================

    metrics = {}

    for name in curves.columns:

        results = pd.DataFrame({
            "portfolio_value": curves[name].iloc[1:]
        })

        metrics[name] = calculate_performance_metrics(
            results
        )

    comparison = pd.DataFrame(metrics)

    active = calculate_active_metrics(
        curves,
        benchmark_col="STOXX Europe 600"
    )

    comparison = pd.concat([comparison, active])

    comparison.loc[
        "Tracking Error", "STOXX Europe 600"
    ] = 0.0

    comparison.loc[
        "Annual Active Return", "STOXX Europe 600"
    ] = 0.0

    print("\nCOMPARAISON DES QUATRE PORTEFEUILLES")
    print(comparison.round(4).to_string())

    # ==========================================
    # 8. GRAPHIQUE
    # ==========================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for name in curves.columns:
        ax.plot(
            curves.index,
            curves[name],
            label=name
        )

    ax.axhline(
        100,
        linestyle=":",
        color="gray",
        label="Capital initial"
    )

    ax.set_title(
        "Allocation sectorielle : Demo vs Live"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("VL du portefeuille (base 100)")

    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()

    # ==========================================
    # 9. AVERTISSEMENTS
    # ==========================================

    print("\nLIMITES MÉTHODOLOGIQUES")
    print(
        "- Données macro réelles, mais versions "
        "historiques non garanties."
    )
    print(
        "- Dates de publication estimées."
    )
    print(
        "- Signal growth indisponible en juin 2024."
    )
    print(
        "- Résultats exploratoires, non point-in-time."
    )

    plt.show()
