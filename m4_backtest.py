import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
import hashlib
from pathlib import Path
from polaris_lab.m3_portfolio import build_portfolio_history
from polaris_lab.m3_portfolio import build_sector_allocation_history


def prepare_weights(portfolio_history, strategy="garp"):

    # Choix de la colonne selon la stratégie
    if strategy == "garp":
        weight_col = "weight_garp"

    elif strategy == "garp_macro":
        weight_col = "weight_garp_macro"

    else:
        raise ValueError("Stratégie inconnue")

    # Transformation du tableau
    weights = portfolio_history.pivot(
        index="date",
        columns="ticker",
        values=weight_col
    )

    # Conversion des dates
    weights.index = pd.to_datetime(weights.index)

    # Titres absents du portefeuille : poids nul
    weights = weights.fillna(0)

    return weights.sort_index()


def validate_weights(target_weights):

    # Vérifier que chaque poids est positif
    if (target_weights < 0).any().any():
        raise ValueError("Les poids négatifs sont interdits.")

    # Calculer la somme des poids à chaque date
    weight_sums = target_weights.sum(axis=1)

    # Vérifier que la somme est égale à 100 %
    if not np.allclose(weight_sums, 1.0):
        raise ValueError(
            "Les pondérations doivent totaliser 100 % à chaque date."
        )

    return True


def align_rebalancing_dates(target_weights, returns):

    # Calendrier des séances boursières
    trading_dates = pd.DatetimeIndex(returns.index)

    # Vérifier que les dates sont chronologiques
    if not trading_dates.is_monotonic_increasing:
        raise ValueError(
            "Les dates de cotation doivent être triées."
        )

    if not trading_dates.is_unique:
        raise ValueError(
            "Les dates de cotation contiennent des doublons."
        )

    # Copie des pondérations
    aligned_weights = target_weights.copy()

    new_dates = []

    for date in pd.to_datetime(target_weights.index):

        # Première séance STRICTEMENT après la décision
        valid_dates = trading_dates[trading_dates > date]

        if len(valid_dates) == 0:
            raise ValueError(
                f"Aucune séance disponible après {date.date()}"
            )

        new_dates.append(valid_dates[0])

    # Éviter deux rééquilibrages sur la même séance
    if len(new_dates) != len(set(new_dates)):
        raise ValueError(
            "Plusieurs décisions correspondent à la même séance."
        )

    aligned_weights.index = pd.DatetimeIndex(new_dates)

    return aligned_weights.sort_index()


def load_stock_returns(tickers, start_date, end_date=None):

    # Dictionnaire contenant les historiques de prix
    price_data = {}

    for ticker in tickers:

        print(f"Téléchargement de {ticker}...")

        # Télécharger les prix ajustés
        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if data.empty:
            raise ValueError(
                f"Aucune donnée disponible pour {ticker}"
            )

        # Extraire les prix de clôture ajustés
        close_prices = data["Close"]

        # Certaines versions retournent un DataFrame
        if isinstance(close_prices, pd.DataFrame):
            close_prices = close_prices.iloc[:, 0]

        price_data[ticker] = close_prices

    # Tableau : dates en lignes, actions en colonnes
    prices = pd.DataFrame(price_data).sort_index()

    # Ne conserver que les dates communes
    prices = prices.dropna()

    if len(prices) < 2:
        raise ValueError(
            "Historique insuffisant pour calculer les rendements."
        )

    # Calcul des rendements journaliers
    returns = prices.pct_change().iloc[1:]

    return returns


def download_close_cached(ticker, start_date, end_date=None):
    """Cours ajustés Yahoo, avec cache vérifié et écriture atomique.

    Aucun historique CSV de secours n'est utilisé.
    """
    import os

    cache_dir = Path(".polaris_cache")
    cache_dir.mkdir(exist_ok=True)

    cache_key = f"{ticker}_{start_date}_{end_date}"
    filename = hashlib.sha256(cache_key.encode("utf-8")).hexdigest() + ".pkl"
    cache_file = cache_dir / filename

    if cache_file.exists():
        try:
            cached = pd.read_pickle(cache_file)
            if not isinstance(cached, pd.Series):
                raise ValueError("Le cache ne contient pas une série de prix.")
            cached = pd.to_numeric(cached, errors="coerce").dropna().sort_index()
            if cached.empty or (cached <= 0).any() or not cached.index.is_unique:
                raise ValueError("Prix en cache invalides.")
            print(f"Cache local valide : {ticker}")
            return cached
        except (EOFError, OSError, ValueError, ImportError, AttributeError, KeyError) as exc:
            print(f"Cache illisible pour {ticker} ({type(exc).__name__}) : nouveau téléchargement.")
            # On conserve le cache corrompu pour diagnostic, sans le réutiliser.
            backup = cache_file.with_suffix(".pkl.corrompu")
            if not backup.exists():
                cache_file.replace(backup)
            else:
                cache_file.unlink()

    errors = []
    close = pd.Series(dtype=float)
    for methode in ("download", "history"):
        try:
            print(f"Yahoo Finance [{methode}] : {ticker}")
            if methode == "download":
                data = yf.download(
                    ticker, start=start_date, end=end_date,
                    auto_adjust=True, progress=False, threads=False, timeout=20,
                )
            else:
                data = yf.Ticker(ticker).history(
                    start=start_date, end=end_date,
                    interval="1d", auto_adjust=True, actions=False,
                )
            if data is None or data.empty or "Close" not in data:
                errors.append(f"{methode} : série vide")
                continue
            candidate = data["Close"]
            if isinstance(candidate, pd.DataFrame):
                if candidate.shape[1] != 1:
                    raise ValueError("Plusieurs séries de clôture reçues.")
                candidate = candidate.iloc[:, 0]
            candidate = pd.to_numeric(candidate, errors="coerce").dropna().sort_index()
            candidate.index = pd.DatetimeIndex(pd.to_datetime(candidate.index)).tz_localize(None)
            if candidate.empty or (candidate <= 0).any() or not candidate.index.is_unique:
                errors.append(f"{methode} : prix non valides")
                continue
            close = candidate
            break
        except Exception as exc:
            errors.append(f"{methode} : {type(exc).__name__} : {exc}")

    if close.empty:
        raise ValueError(
            f"Historique Yahoo indisponible pour {ticker}. "
            "Aucun CSV de secours n'est utilisé. "
            + " | ".join(errors)
        )

    temp_file = cache_file.with_suffix(".pkl.tmp")
    try:
        close.to_pickle(temp_file)
        os.replace(temp_file, cache_file)
    finally:
        if temp_file.exists():
            temp_file.unlink()

    return close


def load_stock_returns_eur(tickers, start_date, end_date=None):

    currency_map = {
        "PA": "EUR",
        "AS": "EUR",
        "DE": "EUR",
        "MC": "EUR",
        "MI": "EUR",
        "VI": "EUR",
        "AT": "EUR",
        "L": "GBP",
        "OL": "NOK",
        "CO": "DKK",
        "WA": "PLN",
        "SW": "CHF",
        "ST": "SEK",  # Stockholm, ex. ERIC-B.ST
        "HE": "EUR",  # Helsinki, ex. STERV.HE
        "BR": "EUR",  # Bruxelles
        "LS": "EUR",  # Lisbonne
        "IR": "EUR",  # Dublin
    }

    prices_eur = {}
    fx_cache = {}

    for ticker in tickers:

        suffix = ticker.rsplit(".", 1)[-1].upper()

        if suffix not in currency_map:
            raise ValueError(
                f"Devise inconnue : {ticker}"
            )

        currency = currency_map[suffix]

        # Prix historiques ajustés
        close = download_close_cached(
            ticker, start_date, end_date
        )

        # Conversion éventuelle en euros
        if currency == "EUR":
            converted = close.copy()

        else:
            fx_ticker = f"EUR{currency}=X"

            if fx_ticker not in fx_cache:
                fx_cache[fx_ticker] = download_close_cached(
                    fx_ticker, start_date, end_date
                )

            fx = fx_cache[fx_ticker].reindex(
                close.index,
                method="ffill"
            )

            if fx.isna().any() or (fx <= 0).any():
                raise ValueError(
                    f"Taux de change invalide : {ticker}"
                )

            converted = close / fx

        prices_eur[ticker] = converted

    # Tableau des prix convertis
    prices = pd.DataFrame(prices_eur).sort_index()

    
    # Vérifier les dates où certaines actions ne cotent pas
    missing_before = prices.isna().sum()

    print("\nCOURS MANQUANTS AVANT ALIGNEMENT")
    print(missing_before.to_string())

    # Conserver le calendrier commun des places de cotation
    # et reporter le dernier cours connu (maximum 3 lignes)
    aligned_prices = prices.ffill(limit=3)

    # IMPORTANT : ne jamais supprimer des dates simplement parce qu'une action
    # n'était pas encore cotée ou ne figure dans le portefeuille que plus tard.
    # Le calendrier est l'union des séances; les absences restent NaN et sont
    # contrôlées dans run_backtest UNIQUEMENT lorsque le titre est détenu.
    if len(aligned_prices) < 2:
        raise ValueError("Historique insuffisant après alignement.")

    returns_eur = aligned_prices.pct_change(fill_method=None).iloc[1:]
    if np.isinf(returns_eur.to_numpy(dtype=float)).any():
        raise ValueError("Rendements infinis dans les historiques de cours.")
    return returns_eur


def load_portfolio_allocations(
    dates,
    n=20,
    lam=0.5,
    macro_mode="demo",
    sectors=None,
    countries=None,
    max_stock_weight=0.10,
    max_sector_weight=0.30,
    convention="mixte",
):

    # Générer les portefeuilles historiques
    portfolio_history, diagnostics = build_portfolio_history(
        dates=dates,
        n=n,
        lam=lam,
        macro_mode=macro_mode,
        sectors=sectors,
        countries=countries,
        max_stock_weight=max_stock_weight,
        max_sector_weight=max_sector_weight,
        convention=convention,
    )

    # Vérifier que des titres ont été sélectionnés
    if portfolio_history.empty:
        raise ValueError(
            "Aucune allocation historique disponible."
        )

    # Préparer les pondérations des deux stratégies
    weights_garp = prepare_weights(
        portfolio_history,
        strategy="garp"
    )

    weights_macro = prepare_weights(
        portfolio_history,
        strategy="garp_macro"
    )

    # Vérifier que les allocations totalisent 100 %
    validate_weights(weights_garp)
    validate_weights(weights_macro)

    return portfolio_history, diagnostics


def compare_strategies(returns, portfolio_history):

    # Pondérations de la stratégie GARP
    weights_garp = prepare_weights(
        portfolio_history,
        strategy="garp"
    )

    # Pondérations de la stratégie GARP + Macro
    weights_macro = prepare_weights(
        portfolio_history,
        strategy="garp_macro"
    )

    # Backtest GARP
    results_garp = run_backtest(
        returns,
        weights_garp
    )

    # Backtest GARP + Macro
    results_macro = run_backtest(
        returns,
        weights_macro
    )

    return results_garp, results_macro


def run_backtest(returns, target_weights, transaction_cost=0.001):

    # Vérification des allocations
    validate_weights(target_weights)

    target_weights = align_rebalancing_dates(
        target_weights,
        returns
    )

    # Vérifier la présence des titres nécessaires
    missing_tickers = (
        set(target_weights.columns) - set(returns.columns)
    )

    if missing_tickers:
        raise ValueError(
            f"Titres sans historique : {missing_tickers}"
        )

    # Capital initial et pondérations initiales
    portfolio_value = 100.0
    weights = pd.Series(0.0, index=returns.columns)

    portfolio_values = []
    turnover_history = []

    for date, daily_returns in returns.iterrows():

        # Une action absente de l'historique ne pose pas problème tant qu'elle
        # N'EST PAS détenue. En revanche, pas de rendement fictif sur un titre
        # effectivement présent dans le portefeuille.
        active = weights.abs() > 1e-12
        invalid_held = active & ~np.isfinite(daily_returns)
        if invalid_held.any():
            affected = ", ".join(invalid_held.index[invalid_held].tolist())
            raise ValueError(
                f"Cours manquant pour titre détenu le {date.date()} : {affected}. "
                "Historique insuffisant : ne pas extrapoler la performance."
            )
        safe_returns = daily_returns.fillna(0.0)
        if not np.isfinite(safe_returns.to_numpy(dtype=float)).all():
            raise ValueError(f"Rendements invalides le {date}")

        # ======================================
        # 1. RENDEMENT DES POSITIONS EXISTANTES
        # ======================================

        portfolio_return = (
            weights * safe_returns
        ).sum()

        portfolio_value *= (1 + portfolio_return)

        # ======================================
        # 2. ÉVOLUTION NATURELLE DES POIDS
        # ======================================

        weights = weights * (1 + safe_returns)

        total = weights.sum()

        if total > 0:
            weights = weights / total

        # ======================================
        # 3. RÉÉQUILIBRAGE À LA CLÔTURE
        # ======================================

        turnover = 0.0

        if date in target_weights.index:

            new_weights = target_weights.loc[date]

            new_weights = new_weights.reindex(
                returns.columns,
                fill_value=0
            )

            # Un titre sélectionné doit déjà disposer d'au moins un rendement
            # observé : sinon, il pourrait être encore non coté à cette date.
            entering = new_weights > 1e-12
            prior_data = returns.loc[:date, entering.index[entering]].notna().any()
            unavailable = prior_data.index[~prior_data]
            if len(unavailable):
                raise ValueError(
                    f"Titres sélectionnés sans historique avant le {date.date()} : "
                    + ", ".join(unavailable)
                )

            turnover = abs(
                new_weights - weights
            ).sum()

            # Frais de transaction
            fees = turnover * transaction_cost

            portfolio_value *= (1 - fees)

            # Nouveaux poids pour la séance suivante
            weights = new_weights.copy()

        # ======================================
        # 4. ENREGISTREMENT
        # ======================================

        portfolio_values.append(portfolio_value)
        turnover_history.append(turnover)

    results = pd.DataFrame({
        "portfolio_value": portfolio_values,
        "turnover": turnover_history
    }, index=returns.index)

    return results


def calculate_performance_metrics(results, risk_free_rate=0.02):

    values = results["portfolio_value"]

    # 1. Reconstitution des rendements journaliers
    daily_returns = values.pct_change()

    # Premier rendement : valeur initiale = 100
    daily_returns.iloc[0] = values.iloc[0] / 100 - 1

    # 2. Rendement total
    total_return = values.iloc[-1] / 100 - 1

    # 3. Rendement annualisé
    n_days = len(daily_returns)

    annual_return = (1 + total_return)**(252 / n_days) - 1

    # 4. Volatilité annualisée
    annual_volatility = daily_returns.std() * np.sqrt(252)

    # 5. Sharpe ratio annualisé
    daily_rf = (1 + risk_free_rate)**(1 / 252) - 1

    if annual_volatility > 0:
        sharpe = (
            (daily_returns.mean() - daily_rf)
            * 252 / annual_volatility
        )
    else:
        sharpe = np.nan

    # 6. Maximum Drawdown
    equity_curve = pd.concat([
        pd.Series([100.0]),
        values.reset_index(drop=True)
    ], ignore_index=True)

    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1

    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "Annual Return": annual_return,
        "Annual Volatility": annual_volatility,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown
    }


def load_benchmark(start_date="2023-06-01"):
    """Benchmark XSX6.DE : uniquement des cours ajustés Yahoo Finance.

    Le cache local contient exclusivement des prix préalablement téléchargés
    sur Yahoo ; aucun CSV ni historique simulé n'est accepté.
    """
    prices = download_close_cached("XSX6.DE", start_date)
    prices = pd.to_numeric(prices, errors="coerce").dropna().sort_index()
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index)).tz_localize(None)
    prices = prices.loc[prices.index >= pd.Timestamp(start_date)]
    if prices.empty or (prices <= 0).any() or not prices.index.is_unique:
        raise ValueError("Historique Yahoo du benchmark XSX6.DE invalide.")
    return 100.0 * prices / prices.iloc[0]


def build_comparison_curves(
    results_garp,
    results_macro,
    benchmark,
    trading_dates
):

    # Première séance de transaction
    trade_dates = results_garp.index[
        results_garp["turnover"] > 0
    ]

    if len(trade_dates) == 0:
        raise ValueError("Aucun investissement détecté.")

    first_trade = trade_dates[0]

    # Observation de référence avant l'investissement
    previous_dates = trading_dates[
        trading_dates < first_trade
    ]

    if len(previous_dates) == 0:
        raise ValueError(
            "Aucune séance avant l'investissement."
        )

    base_date = previous_dates[-1]

    # Dates communes
    common_dates = (
        results_garp.index
        .intersection(results_macro.index)
    )

    common_dates = common_dates[
        common_dates >= first_trade
    ]

    # Benchmark
    if isinstance(benchmark, pd.DataFrame):
        if benchmark.shape[1] != 1:
            raise ValueError(
                "Benchmark non unidimensionnel."
            )
        benchmark = benchmark.iloc[:, 0]

    benchmark = benchmark.copy()
    benchmark.index = pd.to_datetime(benchmark.index)
    benchmark = benchmark.sort_index()

    # Alignement des cours du benchmark
    benchmark = benchmark.reindex(
        common_dates,
        method="ffill"
    )

    if (
        benchmark.isna().any()
        or (benchmark <= 0).any()
    ):
        raise ValueError(
            "Données benchmark invalides."
        )

    # Base 100 à la clôture du premier investissement
    benchmark_vl = (
        100 * benchmark / benchmark.loc[first_trade]
    )

    # Regrouper les trois stratégies
    curves = pd.DataFrame({
        "GARP": results_garp.loc[
            common_dates, "portfolio_value"
        ],
        "GARP + Macro": results_macro.loc[
            common_dates, "portfolio_value"
        ],
        "STOXX Europe 600": benchmark_vl
    })

    # Référence commune avant investissement
    curves.loc[base_date] = [100.0, 100.0, 100.0]

    return curves.sort_index()


def calculate_active_metrics(curves, benchmark_col="STOXX Europe 600"):

    # Rendements journaliers des trois séries
    daily_returns = curves.pct_change().iloc[1:]

    # Rendements du benchmark
    benchmark_returns = daily_returns[benchmark_col]

    active_metrics = {}

    for strategy in curves.columns:

        if strategy == benchmark_col:
            continue

        # Rendement actif journalier
        active_returns = (
            daily_returns[strategy] - benchmark_returns
        )

        # Tracking Error annualisé
        tracking_error = (
            active_returns.std() * np.sqrt(252)
        )

        # Rendement actif moyen annualisé
        annual_active_return = (
            active_returns.mean() * 252
        )

        # Information Ratio
        if np.isfinite(tracking_error) and tracking_error > 0:
            information_ratio = (
                annual_active_return / tracking_error
            )
        else:
            information_ratio = np.nan

        active_metrics[strategy] = {
            "Tracking Error": tracking_error,
            "Information Ratio": information_ratio,
            "Annual Active Return": annual_active_return
        }

    return pd.DataFrame(active_metrics)


def audit_backtest_biases(
    portfolio_history,
    diagnostics,
    returns
):

    # ==========================================
    # 1. DATES DE DÉCISION
    # ==========================================

    decision_dates = pd.DatetimeIndex(
        pd.to_datetime(
            portfolio_history["date"].unique()
        )
    ).sort_values()

    # Pondérations GARP
    weights = prepare_weights(
        portfolio_history,
        strategy="garp"
    )

    # Dates d'exécution calculées par notre moteur
    aligned = align_rebalancing_dates(
        weights,
        returns
    )

    execution_dates = aligned.index

    # Vérifier que chaque exécution est postérieure
    chronological_ok = all(
        execution > decision
        for decision, execution in zip(
            decision_dates,
            execution_dates
        )
    )

    # ==========================================
    # 2. QUALITÉ POINT-IN-TIME
    # ==========================================

    point_in_time_ok = bool(
        diagnostics["point_in_time"].fillna(False).all()
    )

    # ==========================================
    # 3. RECENSER LES AVERTISSEMENTS
    # ==========================================

    all_warnings = []

    for warnings in diagnostics["warnings"]:

        if isinstance(warnings, (list, tuple)):
            all_warnings.extend(warnings)

        elif isinstance(warnings, str) and warnings:
            all_warnings.append(warnings)

    # ==========================================
    # 4. TABLEAU CHRONOLOGIQUE
    # ==========================================

    timeline = pd.DataFrame({
        "Date décision": decision_dates,
        "Date exécution": execution_dates
    })

    timeline["Chronologie valide"] = (
        timeline["Date exécution"]
        > timeline["Date décision"]
    )

    # ==========================================
    # 5. SYNTHÈSE
    # ==========================================

    audit = {
        "chronological_ok": chronological_ok,
        "point_in_time_ok": point_in_time_ok,
        "warnings": all_warnings,
        "timeline": timeline
    }

    return audit


def plot_performance(results):

    # Récupération des valeurs du portefeuille
    values = results["portfolio_value"]

    # Création du graphique
    fig, ax = plt.subplots(figsize=(10, 5))

    # Courbe de performance
    ax.plot(values.index, values, label="VL")

    # Ligne représentant le capital initial
    ax.axhline(100, linestyle="--", label="Capital initial")

    # Titres et légende
    ax.set_title("Évolution de la valeur liquidative du portefeuille")
    ax.set_xlabel("Date")
    ax.set_ylabel("VL du portefeuille (base 100)")
    ax.legend()
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d/%m/%Y")
    )

    fig.autofmt_xdate()

    return fig

















if __name__ == "__main__":

    # ==========================================
    # 1. TEST RAPIDE DU MOTEUR
    # ==========================================

    dates_test = pd.to_datetime([
        "2024-01-02",
        "2024-01-03",
        "2024-01-04"
    ])

    returns_test = pd.DataFrame({
        "ASML.AS": [0.02, -0.01, 0.01],
        "SAP.DE": [-0.01, 0.03, 0.02]
    }, index=dates_test)

    weights_test = pd.DataFrame({
        "ASML.AS": [0.60, 0.50],
        "SAP.DE": [0.40, 0.50]
    }, index=dates_test[:2])

    results_test = run_backtest(
        returns_test, weights_test
    )

    print("\nTEST DU MOTEUR")
    print("Validation :", validate_weights(weights_test))
    print(results_test)

    # ==========================================
    # 2. ALLOCATIONS MACRO-SECTORIELLES
    # ==========================================

    decision_dates = [
        "2024-03-28",
        "2024-06-28"
    ]

    sector_history = build_sector_allocation_history(
        dates=decision_dates,
        lam=0.5,
        base="equal",
        macro_mode="demo"
    )

    sector_base = sector_history.pivot(
        index="date",
        columns="etf_ticker",
        values="weight_base"
    )

    sector_macro = sector_history.pivot(
        index="date",
        columns="etf_ticker",
        values="weight_macro"
    )

    sector_base.index = pd.to_datetime(sector_base.index)
    sector_macro.index = pd.to_datetime(sector_macro.index)

    print("\nVALIDATION DES PONDÉRATIONS")
    print("Base :", validate_weights(sector_base))
    print("Macro :", validate_weights(sector_macro))

    # ==========================================
    # 3. HISTORIQUES DES ETF
    # ==========================================

    tickers_etf = sorted(
        sector_history["etf_ticker"].unique()
    )

    print("\nNOMBRE D'ETF :", len(tickers_etf))

    returns_etf = load_stock_returns_eur(
        tickers=tickers_etf,
        start_date="2024-03-01",
        end_date="2024-10-01"
    )

    print("\nDIMENSIONS DES RENDEMENTS ETF")
    print(returns_etf.shape)

    print("\nPÉRIODE DISPONIBLE")
    print(returns_etf.index.min())
    print(returns_etf.index.max())

    print("\nVALEURS MANQUANTES")
    print(returns_etf.isna().sum())

    missing_etfs = set(tickers_etf) - set(
        returns_etf.columns
    )

    if missing_etfs:
        raise ValueError(
            f"ETF manquants : {missing_etfs}"
        )

    # ==========================================
    # 4. BACKTEST DES DEUX ALLOCATIONS
    # ==========================================

    results_base = run_backtest(
        returns_etf,
        sector_base
    )

    results_macro = run_backtest(
        returns_etf,
        sector_macro
    )

    print("\nRÉÉQUILIBRAGES BASE")
    print(
        results_base.loc[
            results_base["turnover"] > 0,
            ["turnover", "portfolio_value"]
        ]
    )

    print("\nRÉÉQUILIBRAGES MACRO")
    print(
        results_macro.loc[
            results_macro["turnover"] > 0,
            ["turnover", "portfolio_value"]
        ]
    )

    # ==========================================
    # 5. COMPARAISON AVEC LE BENCHMARK
    # ==========================================

    benchmark = load_benchmark("2024-03-01")

    curves = build_comparison_curves(
        results_garp=results_base,
        results_macro=results_macro,
        benchmark=benchmark,
        trading_dates=returns_etf.index
    )

    curves = curves.rename(columns={
        "GARP": "Sector Equal Weight",
        "GARP + Macro": "Sector Macro"
    })

    print("\nVALEURS INITIALES")
    print(curves.iloc[0])

    print("\nVALEURS FINALES")
    print(curves.iloc[-1])

    assert np.allclose(
        curves.iloc[0].to_numpy(), 100.0
    )

    # ==========================================
    # 6. INDICATEURS DE PERFORMANCE
    # ==========================================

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

    final_comparison = pd.concat([
        comparison,
        active_metrics
    ])

    final_comparison.loc[
        "Tracking Error", "STOXX Europe 600"
    ] = 0.0

    final_comparison.loc[
        "Annual Active Return", "STOXX Europe 600"
    ] = 0.0

    print("\nCOMPARAISON SECTORIELLE")
    print(final_comparison.round(4))

    # ==========================================
    # 7. AVERTISSEMENTS
    # ==========================================

    print("\nLIMITES MÉTHODOLOGIQUES")
    print(
        "Macro : signaux synthétiques en mode demo."
    )
    print(
        "Historique des ETF : dates de création et "
        "disponibilité historique à vérifier."
    )
    print(
        "Résultats exploratoires, non validés "
        "comme stratégie point-in-time."
    )

    # ==========================================
    # 8. GRAPHIQUE COMPARATIF
    # ==========================================

    fig, ax = plt.subplots(figsize=(11, 6))

    for strategy in curves.columns:
        ax.plot(
            curves.index,
            curves[strategy],
            label=strategy
        )

    ax.axhline(
        100,
        linestyle=":",
        color="gray",
        label="Capital initial"
    )

    ax.set_title(
        "Évolution de la VL - Allocation sectorielle"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("VL du portefeuille (base 100)")

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d/%m/%Y")
    )

    ax.legend()
    ax.grid(alpha=0.3)

    fig.autofmt_xdate()
    plt.show()
