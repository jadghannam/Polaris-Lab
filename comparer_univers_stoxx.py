"""Polaris — rapprochement prudent des positions Xtrackers au 30/06/2023
avec l'univers DWS actuel/collecte par Polaris.

Lancer depuis la RACINE du projet : python comparer_univers_stoxx.py
Placer stoxx600_xtrackers_holdings_2023-06-30.csv à côté de ce script.
Les titres non rapprochés ne sont PAS automatiquement des sorties d'indice.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from polaris_lab.m1_data import get_universe

ROOT = Path(__file__).resolve().parent
SOURCE_2023 = ROOT / "stoxx600_xtrackers_holdings_2023-06-30.csv"
OUT = ROOT / "audit_survivance"


def normalize(text: object) -> str:
    if pd.isna(text):
        return ""
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(c for c in s if not unicodedata.combining(c)).upper()
    s = s.replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    # Écarter uniquement les suffixes juridiques et mentions de catégorie usuels.
    s = re.sub(r"\b(PLC|AG|SA|SE|NV|N V|SPA|S P A|OYJ|AB|ASA|A S|LTD|LIMITED|INC|CORP|CORPORATION|GROUP|HOLDING|HOLDINGS|144A|REIT|CLASS|SHARES|ORDINARY|REGISTERED)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_country(text: object) -> str:
    s = normalize(text)
    return {"UK": "UNITED KINGDOM", "GB": "UNITED KINGDOM", "GREAT BRITAIN": "UNITED KINGDOM", "DE": "GERMANY", "FR": "FRANCE", "NL": "NETHERLANDS", "CH": "SWITZERLAND", "AT": "AUSTRIA", "ES": "SPAIN", "IT": "ITALY", "BE": "BELGIUM", "NO": "NORWAY", "SE": "SWEDEN", "FI": "FINLAND", "DK": "DENMARK", "IE": "IRELAND", "PL": "POLAND", "PT": "PORTUGAL", "LU": "LUXEMBOURG"}.get(s, s)


def compare(initial: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    needed_2023 = {"name", "country", "quantity", "market_value_eur", "weight_pct"}
    needed_now = {"nom", "pays"}
    if not needed_2023.issubset(initial) or not needed_now.issubset(recent):
        raise ValueError("Colonnes absentes dans les données initiales ou actuelles.")

    initial = initial.groupby(["name", "country"], as_index=False, dropna=False).agg(
        quantity_2023=("quantity", "sum"),
        market_value_eur_2023=("market_value_eur", "sum"),
        weight_pct_2023=("weight_pct", "sum"),
    )
    initial["key"] = initial["name"].map(normalize)
    initial["pays_norm"] = initial["country"].map(norm_country)
    recent = recent.copy()
    recent["key"] = recent["nom"].map(normalize)
    recent["pays_norm"] = recent["pays"].map(norm_country)
    # Les correspondances exactes ne sont fiables que si la clé est unique de chaque côté.
    freq_initial = initial.groupby(["key", "pays_norm"]).size()
    freq_recent = recent.groupby(["key", "pays_norm"]).size()
    lookup = { (r.key, r.pays_norm): r for r in recent.itertuples(index=False)
               if freq_recent.loc[(r.key, r.pays_norm)] == 1 }
    records = []
    for r in initial.itertuples(index=False):
        k = (r.key, r.pays_norm)
        match = lookup.get(k) if freq_initial.loc[k] == 1 else None
        if match is not None:
            status = "correspondance_exacte_nom_pays"
            suggestion = match.nom
            suggestion_id = getattr(match, "id", "")
            suggestion_ticker = getattr(match, "ticker", "")
            score = 1.0
        else:
            # Ne jamais marquer automatiquement une société comme sortie de l'indice.
            candidates = recent.loc[recent["pays_norm"] == r.pays_norm]
            if candidates.empty:
                candidates = recent
            values = [(SequenceMatcher(None, r.key, k2).ratio(), row.nom,
                       row.get("id", ""), row.get("ticker", ""))
                      for _, row in candidates.iterrows() for k2 in [row["key"]]]
            values.sort(reverse=True, key=lambda x: x[0])
            score, suggestion, suggestion_id, suggestion_ticker = values[0] if values else (0, "", "", "")
            status = "a_verifier_manuelle" if score >= 0.72 else "non_rapproche"
        records.append({
            "nom_2023": r.name,
            "pays_2023": r.country,
            "valeur_eur_2023": r.market_value_eur_2023,
            "poids_etf_pct_2023": r.weight_pct_2023,
            "statut_rapprochement": status,
            "suggestion_nom_recent": suggestion,
            "suggestion_isin_recent": suggestion_id,
            "suggestion_ticker_recent": suggestion_ticker,
            "similarite_nom": round(score, 4),
            "validation_humaine": "",
            "note": "",
        })
    return pd.DataFrame(records).sort_values(["statut_rapprochement", "poids_etf_pct_2023"], ascending=[True, False])


if __name__ == "__main__":
    if not SOURCE_2023.exists():
        raise SystemExit(f"Fichier historique introuvable : {SOURCE_2023.name}. Place-le à côté de ce script.")
    initial = pd.read_csv(SOURCE_2023)
    print(f"Positions extraites au 30/06/2023 : {len(initial)}")
    print("Lecture de l'univers de référence récent de Polaris (cache ou source DWS)...")
    try:
        recent = get_universe(rafraichir=False)
    except Exception as e:
        raise SystemExit(f"Impossible de lire l'univers récent : {type(e).__name__}: {e}. Vérifie la connexion DWS / le cache .cache/univers.pkl.") from e
    if recent.empty:
        raise SystemExit("Univers récent vide : comparaison impossible.")
    print(f"Lignes d'univers récent : {len(recent)}")
    OUT.mkdir(exist_ok=True)
    result = compare(initial, recent)
    result.to_csv(OUT / "rapprochement_2023_vs_recent.csv", index=False, encoding="utf-8-sig")
    recent.to_csv(OUT / "univers_recent_polaris.csv", index=False, encoding="utf-8-sig")
    print("\nStatuts de rapprochement (PAS des statuts de radiation) :")
    print(result["statut_rapprochement"].value_counts().to_string())
    print("\nPoids 2023 non automatiquement rapproché :", round(result.loc[result.statut_rapprochement != "correspondance_exacte_nom_pays", "poids_etf_pct_2023"].sum(), 2), "%")
    print("\nFichiers produits : audit_survivance/rapprochement_2023_vs_recent.csv et audit_survivance/univers_recent_polaris.csv")
    print("Aucune prime de survivance estimée tant que les correspondances et rendements de sortie ne sont pas validés.")
