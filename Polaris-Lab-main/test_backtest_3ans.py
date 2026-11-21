
import pandas as pd

from m4_backtest import load_portfolio_allocations


if __name__ == "__main__":

    # 1. Calendrier trimestriel
    decision_dates = pd.date_range(
        start="2023-06-30",
        end="2025-12-31",
        freq="QE-DEC"
    ).strftime("%Y-%m-%d").tolist()

    print("\nDATES DE DÉCISION")
    print(decision_dates)
    print("Nombre de décisions :", len(decision_dates))

    # 2. Construction des allocations
    print("\nCONSTRUCTION DES PORTEFEUILLES")

    history, diagnostics = load_portfolio_allocations(
        dates=decision_dates,
        n=20,
        lam=0.5,
        macro_mode="demo"
    )

    # 3. Nombre de titres par trimestre
    print("\nNOMBRE DE TITRES PAR DATE")
    print(
        history.groupby("date")["ticker"].nunique()
    )

    # 4. Somme des pondérations
    print("\nSOMMES DES POIDS")

    sommes = history.groupby("date")[
        ["weight_garp", "weight_garp_macro"]
    ].sum()

    print(sommes.round(6))

    # 5. Vérification des dates
    dates_obtenues = set(
        pd.to_datetime(history["date"])
        .dt.strftime("%Y-%m-%d")
    )

    dates_manquantes = (
        set(decision_dates) - dates_obtenues
    )

    print("\nDATES SANS PORTEFEUILLE")
    print(sorted(dates_manquantes))

    # 6. Vérification finale
    poids_valides = (
        (sommes - 1).abs() < 1e-6
    ).all().all()

    print("\nPONDÉRATIONS VALIDES :", poids_valides)

    print(
        "\nNOMBRE TOTAL DE TICKERS DISTINCTS :",
        history["ticker"].nunique()
    )

    print("\nDIAGNOSTICS")
    print(diagnostics)

    if not dates_manquantes and poids_valides:
        print("\nTEST DES 11 ALLOCATIONS RÉUSSI")
    else:
        print("\nTEST INCOMPLET")

    print(
        "\nAttention : simulation exploratoire, "
        "données non point-in-time."
    )
