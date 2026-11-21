
import numpy as np
import pandas as pd

from m4_backtest import (
    load_portfolio_allocations,
    load_stock_returns_eur,
    compare_strategies,
    load_benchmark,
    build_comparison_curves,
    calculate_performance_metrics,
    calculate_active_metrics,
)



if __name__ == "__main__":

    # 1. Decisions trimestrielles
    decision_dates = pd.date_range(
        start="2023-06-30",
        end="2026-06-30",
        freq="QE-DEC"
    ).strftime("%Y-%m-%d").tolist()

    print("\nDATES DE DECISION")
    print(decision_dates)
    print("Nombre de decisions :", len(decision_dates))

    # 2. Construction des portefeuilles
    print("\nCONSTRUCTION DES PORTEFEUILLES")

    history, diagnostics = load_portfolio_allocations(
        dates=decision_dates,
        n=20,
        lam=0.5,
        macro_mode="live"
    )

    print("\nNOMBRE DE TITRES PAR DATE")
    print(history.groupby("date")["ticker"].nunique())

    sommes = history.groupby("date")[
        ["weight_garp", "weight_garp_macro"]
    ].sum()

    assert ((sommes - 1).abs() < 1e-6).all().all()

    # 3. Historique des cours
    tickers = sorted(
        history["ticker"].dropna().unique().tolist()
    )

    print("\nNOMBRE DE TICKERS :", len(tickers))

    returns = load_stock_returns_eur(
        tickers=tickers,
        start_date="2023-06-01",
        end_date="2026-07-04"
    )

    print("\nDIMENSIONS DES RENDEMENTS")
    print(returns.shape)

    print("\nPERIODE DES RENDEMENTS")
    print(returns.index.min(), returns.index.max())

    missing = set(tickers) - set(returns.columns)

    if missing:
        raise ValueError(
            f"Titres absents : {sorted(missing)}"
        )

    if returns.isna().any().any():
        raise ValueError("Rendements manquants.")

    # 4. Simulation
    print("\nCALCUL DU BACKTEST")

    results_garp, results_macro = compare_strategies(
        returns,
        history
    )

    print("\nREEQUILIBRAGES GARP")
    print(
        results_garp.loc[
            results_garp["turnover"] > 0,
            ["turnover", "portfolio_value"]
        ]
    )

    # 5. Benchmark
    benchmark = load_benchmark("2023-06-01")

    curves = build_comparison_curves(
        results_garp,
        results_macro,
        benchmark,
        returns.index
    )

    print("\nDEBUT DE LA COMPARAISON")
    print(curves.index.min())

    print("\nFIN DE LA COMPARAISON")
    print(curves.index.max())

    print("\nVALEURS FINALES")
    print(curves.iloc[-1])

    assert np.allclose(
        curves.iloc[0].to_numpy(), 100.0
    )

    # 6. Indicateurs financiers
    metrics = {}

    for strategy in curves.columns:

        strategy_results = pd.DataFrame({
            "portfolio_value": curves[strategy].iloc[1:]
        })

        metrics[strategy] = calculate_performance_metrics(
            strategy_results
        )

    comparison = pd.DataFrame(metrics)

    active_metrics = calculate_active_metrics(
        curves,
        benchmark_col="STOXX Europe 600"
    )

    comparison = pd.concat([
        comparison,
        active_metrics
    ])

    comparison.loc[
        "Tracking Error", "STOXX Europe 600"
    ] = 0.0

    comparison.loc[
        "Annual Active Return", "STOXX Europe 600"
    ] = 0.0

    print("\nCOMPARAISON DES PERFORMANCES")
    print(comparison.round(4).to_string())

    print("\nBACKTEST TERMINE")
    print(
        "Simulation exploratoire : univers et "
        "fondamentaux non point-in-time, "
        "signaux macro synthetiques."
    )
