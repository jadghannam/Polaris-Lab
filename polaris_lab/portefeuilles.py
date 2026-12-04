# -*- coding: utf-8 -*-
"""
Portefeuilles enregistres : un fichier JSON par portefeuille dans le dossier
portefeuilles/ (non versionne : chaque utilisateur garde les siens).

Un enregistrement contient les parametres (pour reconstruire le portefeuille
avec les donnees du jour) et la composition a la date d'enregistrement (pour
savoir ce qui a ete applique et mesurer l'ecart avec la composition du jour).
Ce module ne depend pas de Streamlit.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd

DOSSIER = Path(__file__).resolve().parent.parent / "portefeuilles"

# Parametres qui definissent un portefeuille (la societe suivie n'en fait pas partie).
CLES = ("secteurs", "pays", "n", "macro", "lam", "plafond_titre", "plafond_secteur", "horizon")
COLONNES = ["id", "ticker", "name", "sector", "country", "weight_garp", "weight_garp_macro"]


def _fichier(nom: str, dossier: Path) -> Path:
    base = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode()
    base = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_").lower() or "portefeuille"
    return dossier / f"{base}.json"


def parametres(p: dict) -> dict:
    """Sous-ensemble des parametres qui definit le portefeuille, sous forme comparable."""
    sortie = {k: p[k] for k in CLES}
    sortie["secteurs"], sortie["pays"] = sorted(sortie["secteurs"]), sorted(sortie["pays"])
    sortie["lam"] = round(float(sortie["lam"]), 2)
    return sortie


def lister(dossier: Path = DOSSIER) -> list[dict]:
    """Portefeuilles enregistres, le plus recemment modifie d'abord."""
    if not dossier.exists():
        return []
    sortie = []
    for f in dossier.glob("*.json"):
        try:
            sortie.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue                                    # fichier illisible : ignore
    return sorted(sortie, key=lambda x: x.get("modifie_le", ""), reverse=True)


def charger(nom: str, dossier: Path = DOSSIER) -> dict | None:
    f = _fichier(nom, dossier)
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def existe(nom: str, dossier: Path = DOSSIER) -> bool:
    return _fichier(nom, dossier).exists()


def enregistrer(nom: str, p: dict, composition: pd.DataFrame, date_donnees: str,
                indicateurs: dict | None = None, dossier: Path = DOSSIER) -> dict:
    """Cree ou remplace le portefeuille `nom` ; renvoie l'enregistrement."""
    nom = nom.strip()
    if not nom:
        raise ValueError("Le portefeuille doit avoir un nom.")
    maintenant = datetime.now().isoformat(timespec="seconds")
    ancien = charger(nom, dossier)
    compo = composition.reindex(columns=COLONNES)
    enregistrement = {
        "nom": nom,
        "cree_le": ancien["cree_le"] if ancien else maintenant,
        "modifie_le": maintenant,
        "date_donnees": str(date_donnees),
        "parametres": parametres(p),
        "indicateurs": indicateurs or {},
        "composition": json.loads(compo.to_json(orient="records")),
    }
    dossier.mkdir(parents=True, exist_ok=True)
    _fichier(nom, dossier).write_text(json.dumps(enregistrement, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    return enregistrement


def supprimer(nom: str, dossier: Path = DOSSIER) -> bool:
    f = _fichier(nom, dossier)
    if f.exists():
        f.unlink()
        return True
    return False


def composition(enregistrement: dict) -> pd.DataFrame:
    return pd.DataFrame(enregistrement.get("composition", []), columns=COLONNES)


def ecart(enregistrement: dict, actuelle: pd.DataFrame) -> dict:
    """Titres entres et sortis entre la composition enregistree et celle du jour."""
    avant = set(composition(enregistrement)["ticker"].dropna())
    apres = set(actuelle["ticker"].dropna())
    return {"entrees": sorted(apres - avant), "sorties": sorted(avant - apres)}
