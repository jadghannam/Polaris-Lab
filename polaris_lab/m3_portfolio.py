# -*- coding: utf-8 -*-
"""Membre 3 - construction des portefeuilles GARP et GARP + Macro long-only.

as_of est la date de décision (YYYY-MM-DD). Le score et le rang du membre 1
restent ceux de l'univers de référence. Après filtrage, on trie par score et
centile de qualité décroissants, puis par ISIN croissant. Pour un ticker
Yahoo partagé, seul l'ISIN le mieux classé reste candidat. Les données
indispensables manquantes entraînent une exclusion motivée et un avertissement.

Si N dépasse le nombre de candidats, on réduit N effectif. Chaque ligne vaut
1/N effectif. Le plafond sectoriel limite le nombre de lignes dans chaque
secteur. Si nécessaire, on relève cette limite au minimum permettant de
remplir le portefeuille et le plafond par titre à 1/N effectif. Un univers
vide produit une table de poids vide et un avertissement.

Exemple, pour deux tables du membre 1 à la même date :
    resultat = build_garp_portfolio(
        "2026-11-15", countries=["France"], n=20,
        factor_table=table_garp, universe=univers,
    )
    resultat.weights[["id", "weight_garp"]]  # 20 lignes à 0,05 si N effectif = 20
    resultat.params["n_effective"]          # nombre de titres retenus

GARP + Macro reprend la formule du membre 2 : chaque poids GARP est
multiplié par (1 + lam * tilt du secteur), puis les poids sont normalisés.
lam varie de 0 à 1 (0,5 par défaut). Dans un secteur, le multiplicateur est
commun à tous les titres et l'ajustement initial est au prorata de GARP.
La colonne sector garde le libellé du membre 1 pour les filtres et plafonds.
La colonne sector_gics donne la correspondance du membre 2 pour les tilts.
Par approximation ICB → GICS, Telecommunications est assimilé à
Communication Services avant la normalisation du membre 2.
Un secteur sans correspondance ou sans tilt reçoit 0 avec un avertissement.
Si les sources macro sont indisponibles, tous les tilts sont neutralisés.
Avec lam=0, une macro neutre ou des poids bruts tous nuls, les poids GARP
sont repris exactement. Sinon, les plafonds appliqués au portefeuille GARP
sont réutilisés après normalisation et leur effet est signalé.

Exemple, avec les mêmes tables et des tilts GICS injectés :
    resultat = build_portfolio(
        "2026-11-15", lam=0.5, factor_table=table_garp, universe=univers,
        sector_tilts=pd.Series({"Industrials": 0.4, "Information Technology": -0.2}),
    )
    comparaison = resultat.weights[["id", "weight_garp", "weight_garp_macro", "weight_diff"]]
    # Une ligne Industrials à 5 % donne 6 % avant normalisation et plafonds.

La concentration HHI est la somme des carrés des poids en fractions et
le nombre effectif de titres vaut 1/HHI. L'active share entre GARP et GARP
+ Macro vaut la moitié de la somme des écarts absolus de poids par ISIN.
Les tableaux de comparaison affichent les écarts en points de pourcentage.
Le benchmark STOXX Europe 600 reprend poids_indice sur la composition
complète fournie par le membre 1, avant les filtres et l'éligibilité GARP.
Les financières et l'immobilier sont exclus du score GARP par le membre 1.
Leur sous-pondération face au benchmark est structurelle et vient de GARP.
La composition utilisée est celle de la source fournie, qui est courante
par défaut. Pour une comparaison historique, injecter la composition à date.

Les contributions du membre 2 expliquent son score sectoriel (le tilt
est la moitié de ce score). Les écarts de poids dépendent aussi de la
normalisation et des plafonds. La couverture rapporte les observations
disponibles à la date de décision avec leurs statuts du membre 2.

    comparaison = compare_allocations(resultat)
    diagnostic = explain_macro_tilts(
        resultat.params["as_of"], sector_allocations=comparaison["by_sector"],
        macro_series=series_macro,
    )
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from numbers import Integral, Real

import numpy as np
import pandas as pd

from polaris_module2.macro import macro_engine as me

from . import m1_data, m1_garp


IDENTITE = ["ticker", "nom", "pays", "secteur"]
CLASSEMENT = ["score", "rang", "rang_qualite"]
COLONNES_POIDS = ["id", "ticker", "name", "country", "sector", "garp_score", "rank", "weight_garp"]
COLONNES_POIDS_MACRO = [
    "id", "ticker", "name", "country", "sector", "sector_gics", "garp_score",
    "sector_tilt", "weight_garp", "weight_garp_macro", "weight_diff",
]
SECTEURS_ICB_VERS_GICS = {"Telecommunications": "Communication Services"}
COLONNES_INDICE = ["poids_indice", "secteur", "pays"]
TOLERANCE = 1e-9
TOLERANCE_REPARTITION = 1e-12


@dataclass
class GarpPortfolio:
    weights: pd.DataFrame
    params: dict
    warnings: list[str]
    excluded: pd.DataFrame
    benchmark_source: pd.DataFrame | None = field(default=None, repr=False)


def _manquant(serie: pd.Series) -> pd.Series:
    return serie.isna() | serie.astype("string").str.strip().eq("").fillna(False)


def get_eligible_universe(
    factor_table: pd.DataFrame,
    universe: pd.DataFrame,
    sectors: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Renvoie les candidats, les exclusions motivées et les avertissements."""
    for nom, table in (("factor_table", factor_table), ("universe", universe)):
        if not table.empty and "id" not in table:
            raise ValueError(f"{nom} doit contenir la colonne id (ISIN).")

    u = universe.reindex(columns=["id", *IDENTITE, "eligible", "motif_exclusion"])
    f = factor_table.reindex(columns=["id", *IDENTITE, *CLASSEMENT, "exclu", "motifs"])
    f = f.reset_index(drop=True).assign(_avec_facteurs=True)
    sans_id = f.loc[_manquant(f["id"])]
    f = f.loc[~_manquant(f["id"])]
    ids_univers = u.loc[~_manquant(u["id"]), "id"]
    if ids_univers.duplicated().any() or f["id"].duplicated().any():
        raise ValueError("Les ISIN doivent être uniques dans l'univers et la table GARP.")

    table = u.merge(f, on="id", how="left", suffixes=("_univers", ""))
    for colonne in IDENTITE:
        origine = table.pop(f"{colonne}_univers")
        table[colonne] = table[colonne].where(~_manquant(table[colonne]), origine)
    for colonne in CLASSEMENT:
        table[colonne] = pd.to_numeric(table[colonne], errors="coerce")

    warnings = []
    sectors = None if sectors is None else list(sectors)
    countries = None if countries is None else list(countries)
    for colonne, libelle, filtre in (("secteur", "Secteurs", sectors), ("pays", "Pays", countries)):
        inconnus = sorted(set(filtre or ()).difference(table[colonne].dropna()))
        if inconnus:
            warnings.append(f"{libelle} absents de l'univers : {', '.join(inconnus)}.")

    vue = m1_garp.filtrer(table, secteurs=sectors, pays=countries)
    # Une ligne sans pays ou secteur doit être signalée même si ce champ
    # manquant empêche le filtre de déterminer son appartenance au périmètre.
    localisation_incomplete = _manquant(table["pays"]) | _manquant(table["secteur"])
    candidats = table.loc[table.index.isin(vue.index) | localisation_incomplete].copy()
    raisons = pd.Series("", index=candidats.index, dtype="string")
    for masque, motif in (
        (candidats["eligible"].eq(False), candidats["motif_exclusion"].where(
            ~_manquant(candidats["motif_exclusion"]), "Titre non éligible dans l'univers de référence")),
        (candidats["exclu"].eq(True), candidats["motifs"].where(
            ~_manquant(candidats["motifs"]), "Titre exclu par le moteur GARP")),
        (_manquant(candidats["id"]), "ISIN manquant"),
        (_manquant(candidats["ticker"]), "Ticker manquant"),
        (_manquant(candidats["nom"]), "Nom manquant"),
        (_manquant(candidats["pays"]), "Pays manquant"),
        (_manquant(candidats["secteur"]), "Secteur manquant"),
        (candidats["_avec_facteurs"].isna(), "Titre absent de la table GARP"),
        (candidats["_avec_facteurs"].notna() & ~np.isfinite(candidats["score"]),
         "Score GARP manquant ou non valide"),
        (np.isfinite(candidats["score"])
         & (~np.isfinite(candidats["rang"]) | ~np.isfinite(candidats["rang_qualite"])),
         "Rang GARP ou centile de qualité manquant ou non valide"),
    ):
        masque = masque.fillna(False)
        prefixe = raisons.loc[masque]
        raisons.loc[masque] = prefixe.where(prefixe.eq(""), prefixe + " ; ") + (
            motif.loc[masque].astype("string") if isinstance(motif, pd.Series) else motif
        )

    colonnes = ["id", *IDENTITE, *CLASSEMENT]
    eligible = candidats.loc[raisons.eq(""), colonnes].reset_index(drop=True)
    excluded = candidats.assign(reason=raisons).loc[raisons.ne(""), [*colonnes, "reason"]]
    if not sans_id.empty:
        vue_sans_id = m1_garp.filtrer(sans_id, secteurs=sectors, pays=countries)
        localisation_inconnue = _manquant(sans_id["pays"]) | _manquant(sans_id["secteur"])
        excluded = pd.concat([
            excluded,
            sans_id.loc[sans_id.index.isin(vue_sans_id.index) | localisation_inconnue, colonnes]
            .assign(reason="ISIN manquant dans la table GARP"),
        ])
    excluded = excluded.reset_index(drop=True)
    if not excluded.empty:
        warnings.append(f"{len(excluded)} titre(s) exclu(s) pour éligibilité ou données invalides. Voir excluded.")
    if eligible.empty:
        warnings.append("Univers éligible vide après application des filtres et exclusions.")
    return eligible, excluded, warnings


def _plafond(valeur: float, nom: str) -> float:
    if isinstance(valeur, bool) or not isinstance(valeur, Real) or not 0 <= valeur <= 1:
        raise ValueError(f"{nom} doit être compris entre 0 et 1.")
    return float(valeur)


def _nombre_demande(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, Integral) or not 10 <= n <= 30:
        raise ValueError("n doit être un entier compris entre 10 et 30.")
    return int(n)


def select_top_n(
    eligible: pd.DataFrame, n: int, max_sector_weight: float,
) -> tuple[pd.DataFrame, int, float, list[str]]:
    """Renvoie la sélection, N effectif, le plafond sectoriel appliqué et les avertissements."""
    n = _nombre_demande(n)
    plafond = _plafond(max_sector_weight, "max_sector_weight")
    if eligible.empty:
        return eligible.copy(), 0, plafond, ["Aucun titre éligible à sélectionner."]
    if _manquant(eligible["secteur"]).any():
        raise ValueError("Chaque titre éligible doit avoir un secteur.")

    warnings = []
    ordre = eligible.sort_values(["score", "rang_qualite", "id"], ascending=[False, False, True])
    doublons = ordre["ticker"].duplicated()
    if doublons.any():
        tickers = ", ".join(sorted(ordre.loc[doublons, "ticker"].unique()))
        warnings.append(f"Tickers Yahoo en doublon : {tickers}. Seul l'ISIN le mieux classé est retenu par ticker.")
        ordre = ordre.loc[~doublons]

    n_effectif = min(n, len(ordre))
    if n_effectif < n:
        warnings.append(f"{n} titres demandés, {n_effectif} ticker(s) éligible(s) distinct(s) : N réduit à {n_effectif}.")

    capacites = ordre["secteur"].value_counts()
    # Decimal évite de perdre une place lorsque le produit devrait être entier.
    limite = int(Decimal(str(plafond)) * n_effectif)
    if capacites.clip(upper=limite).sum() < n_effectif:
        limite = next(k for k in range(limite + 1, n_effectif + 1)
                      if capacites.clip(upper=k).sum() >= n_effectif)
        plafond_applique = limite / n_effectif
        warnings.append(
            f"Plafond sectoriel relâché de {plafond:.2%} à {plafond_applique:.2%} "
            f"({limite} titre(s) par secteur pour {n_effectif} positions)."
        )
        plafond = plafond_applique

    position_secteur = ordre.groupby("secteur", sort=False).cumcount()
    selection = ordre.loc[position_secteur < limite].head(n_effectif).reset_index(drop=True)
    return selection, n_effectif, plafond, warnings


def apply_weight_caps(
    weights: pd.Series, sectors: pd.Series, max_stock_weight: float, max_sector_weight: float,
) -> tuple[pd.Series, float, float, list[str]]:
    """Répartit 100 % du poids sous les plafonds, avec alignement des Series par ISIN.

    Renvoie les poids, les plafonds titre et secteur appliqués, et les
    avertissements. Si les poids positifs saturent avant d'atteindre 100 %,
    le solde est partagé entre les poids initialement nuls encore admissibles.
    Un plafond sectoriel infaisable à positions fixées lève une ValueError.
    """
    plafond_titre = _plafond(max_stock_weight, "max_stock_weight")
    plafond_secteur = _plafond(max_sector_weight, "max_sector_weight")
    if not weights.index.is_unique or not sectors.index.is_unique:
        raise ValueError("Les ISIN des poids et des secteurs doivent être uniques.")
    secteurs = sectors.reindex(weights.index)
    if _manquant(secteurs).any():
        raise ValueError("Chaque poids doit être associé à un secteur.")
    if weights.empty:
        return weights.astype(float), plafond_titre, plafond_secteur, []

    base = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(base).all() or (base < 0).any() or not (base > 0).any():
        raise ValueError("Les poids doivent être finis, non négatifs et contenir au moins un poids positif.")

    warnings = []
    minimum_titre = 1 / len(base)
    if plafond_titre < minimum_titre:
        warnings.append(f"Plafond par titre relevé de {plafond_titre:.2%} à {minimum_titre:.2%}.")
        plafond_titre = minimum_titre

    groupes, libelles = pd.factorize(secteurs, sort=False)
    n_groupes = len(libelles)
    capacites = np.minimum(plafond_titre * np.bincount(groupes), plafond_secteur)
    if capacites.sum() < 1 - TOLERANCE_REPARTITION:
        raise ValueError("Plafonds incompatibles : les capacités cumulées des secteurs sont inférieures à 100 %.")

    # À chaque itération, avancer proportionnellement jusqu'à saturer un
    # titre, un secteur, ou à investir tout le solde.
    alloues = np.zeros(len(base))
    solde = 1.0
    while solde > TOLERANCE_REPARTITION:
        marge_titre = plafond_titre - alloues
        marge_secteur = plafond_secteur - np.bincount(groupes, weights=alloues, minlength=n_groupes)
        libres = (marge_titre > TOLERANCE_REPARTITION) & (marge_secteur[groupes] > TOLERANCE_REPARTITION)
        proportions = np.where(libres, base, 0.0)
        if not libres.any():
            if solde <= TOLERANCE:
                break
            raise ValueError("La redistribution des poids n'atteint pas 100 % sous les plafonds.")
        if not proportions.any():
            proportions = libres.astype(float)
            message = "Solde réparti entre les titres de poids initial nul encore sous les plafonds."
            if message not in warnings:
                warnings.append(message)
        proportions /= proportions.max()
        proportions /= proportions.sum()

        actifs = proportions > 0
        par_secteur = np.bincount(groupes, weights=proportions, minlength=n_groupes)
        actifs_secteur = par_secteur > 0
        ajout = min(
            solde, (marge_titre[actifs] / proportions[actifs]).min(),
            (marge_secteur[actifs_secteur] / par_secteur[actifs_secteur]).min(),
        )
        alloues += ajout * proportions
        solde = 1.0 - alloues.sum()

    ajuste = pd.Series(alloues / alloues.sum(), index=weights.index, name=weights.name)
    return ajuste, plafond_titre, plafond_secteur, warnings


def validate_weights(portfolio: GarpPortfolio, filters: dict, *, weight_column: str = "weight_garp") -> None:
    """Vérifie les poids, les plafonds appliqués et les secteurs/pays autorisés."""
    table = portfolio.weights
    if len(table) != portfolio.params["n_effective"]:
        raise ValueError("Le nombre de positions ne correspond pas à N effectif.")
    if table.empty:
        return
    if _manquant(table["id"]).any() or not table["id"].is_unique:
        raise ValueError("Chaque position doit avoir un ISIN unique.")
    poids = pd.to_numeric(table[weight_column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(poids).all() or (poids < 0).any():
        raise ValueError("Les poids doivent être finis et non négatifs.")
    if abs(poids.sum() - 1) > TOLERANCE:
        raise ValueError("La somme des poids doit valoir 1.")
    if (poids > portfolio.params["max_stock_weight"] + TOLERANCE).any():
        raise ValueError("Le plafond appliqué par titre est dépassé.")
    secteurs = table["sector"]
    if _manquant(secteurs).any():
        raise ValueError("Le secteur est nécessaire pour valider chaque poids.")
    poids_secteurs = pd.Series(poids, index=table.index).groupby(secteurs).sum()
    if (poids_secteurs > portfolio.params["max_sector_weight"] + TOLERANCE).any():
        raise ValueError("Le plafond sectoriel appliqué est dépassé.")

    vue = table.rename(columns={"sector": "secteur", "country": "pays"})
    if len(m1_garp.filtrer(vue, secteurs=filters.get("sectors"), pays=filters.get("countries"))) != len(table):
        raise ValueError("Le portefeuille contient des titres hors des secteurs ou pays autorisés.")


def _charger_facteurs(as_of: str, reference: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if reference.empty:
        return pd.DataFrame(), []
    tickers = reference["ticker"].dropna()
    repetes = tickers[tickers.duplicated()].unique()
    if not len(repetes):
        return m1_garp.get_factor_table(as_of=as_of), []

    # Plusieurs ISIN peuvent partager un ticker chez Yahoo. En demandant
    # chaque ticker une fois, le moteur GARP reçoit une seule colonne de
    # cours par symbole et classe toujours les ISIN de l'univers complet.
    symboles = tickers.unique().tolist()
    comptes, meta = m1_data.get_fundamentals(symboles)
    cours = m1_data.get_prices(symboles)
    devises = set(reference["devise"].dropna())
    devises.update(meta.get("devise_comptes", pd.Series(dtype=str)).dropna())
    devises.update(m1_garp.unite_de_cours(d)[0]
                   for d in meta.get("devise_cours", pd.Series(dtype=str)).dropna())
    fx = m1_data.get_fx(devises)
    table = m1_garp.calculer_facteurs(reference, comptes, meta, cours, fx, as_of)
    warning = f"Ticker Yahoo partagé par plusieurs ISIN : {', '.join(sorted(repetes))}. Série de cours partagée."
    return table, [warning]


def build_garp_portfolio(
    as_of: str | date,
    sectors: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    n: int = 20,
    max_stock_weight: float = 0.10,
    max_sector_weight: float = 0.30,
    factor_table: pd.DataFrame | None = None,
    universe: pd.DataFrame | None = None,
) -> GarpPortfolio:
    """Construit le portefeuille à la date de décision, avec données injectables."""
    try:
        if isinstance(as_of, date):
            as_of = date(as_of.year, as_of.month, as_of.day).isoformat()
        if date.fromisoformat(as_of).isoformat() != as_of:
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise ValueError("as_of doit être une date au format YYYY-MM-DD.") from exc
    n = _nombre_demande(n)
    max_stock_weight = _plafond(max_stock_weight, "max_stock_weight")
    max_sector_weight = _plafond(max_sector_weight, "max_sector_weight")
    filters = {
        "sectors": list(sectors) if sectors is not None else None,
        "countries": list(countries) if countries is not None else None,
    }

    alertes_collecte = []
    if factor_table is None:
        reference = m1_data.get_universe()
        factor_table, alertes_collecte = _charger_facteurs(as_of, reference)
        if universe is None:
            universe = reference
    if not factor_table.empty and "date" in factor_table:
        dates = pd.to_datetime(factor_table["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        if not dates.eq(as_of).fillna(False).all():
            raise ValueError("Les dates du tableau GARP doivent correspondre à as_of.")
    if universe is None:
        universe = m1_data.get_universe()

    eligible, excluded, warnings = get_eligible_universe(factor_table, universe, **filters)
    selection, n_effectif, plafond_secteur, alertes_selection = select_top_n(eligible, n, max_sector_weight)
    if n_effectif:
        warnings.extend(alertes_selection)
    if "avertissement" in factor_table:
        warnings.extend(factor_table["avertissement"].dropna().unique())

    secteurs_selection = selection.set_index("id")["secteur"]
    equipondere = pd.Series(index=secteurs_selection.index, dtype=float, name="weight_garp")
    if n_effectif:
        equipondere[:] = 1 / n_effectif
    ajustes, plafond_titre, plafond_secteur, alertes_poids = apply_weight_caps(
        equipondere, secteurs_selection, max_stock_weight, plafond_secteur,
    )
    table = selection.assign(weight_garp=selection["id"].map(ajustes)).rename(columns={
        "nom": "name", "pays": "country", "secteur": "sector", "score": "garp_score", "rang": "rank",
    })
    params = {
        "as_of": as_of, **filters, "n_requested": n, "n_effective": n_effectif,
        "max_stock_weight_requested": max_stock_weight,
        "max_sector_weight_requested": max_sector_weight,
        "max_stock_weight": plafond_titre, "max_sector_weight": plafond_secteur,
    }
    sources = [t for t in (universe, factor_table) if set(COLONNES_INDICE).issubset(t.columns)]
    source_indice = max(sources, key=len)[COLONNES_INDICE].copy() if sources else None
    portfolio = GarpPortfolio(
        table[COLONNES_POIDS], params, alertes_collecte + warnings + alertes_poids, excluded, source_indice,
    )
    validate_weights(portfolio, filters)
    return portfolio


def _normaliser_secteurs(secteurs: pd.Series) -> pd.Series:
    return secteurs.replace(SECTEURS_ICB_VERS_GICS).map(me.normalize_sector_name, na_action="ignore")


def attach_sector_tilts(
    garp_weights: pd.DataFrame,
    as_of: str | date,
    sector_tilts: pd.Series | None = None,
    macro_series: pd.DataFrame | None = None,
    macro_mode: str = "live",
) -> tuple[pd.DataFrame, list[str]]:
    """Ajoute sector_gics et sector_tilt aux poids GARP, avec les avertissements."""
    secteurs_gics = _normaliser_secteurs(garp_weights["sector"])
    table = garp_weights.assign(sector_gics=secteurs_gics)
    if table.empty:
        return table.assign(sector_tilt=0.0), []

    warnings = []
    inconnus = table.loc[secteurs_gics.isna(), "sector"].astype("string").fillna("(manquant)").unique()
    if len(inconnus):
        warnings.append(f"Secteurs sans correspondance GICS, tilt neutre : {', '.join(sorted(inconnus))}.")

    if sector_tilts is None:
        try:
            sector_tilts = me.get_sector_tilts(as_of, series=macro_series, mode=macro_mode)
        except me.MacroDataError:
            warnings.append("Données macro indisponibles. Les poids GARP sont repris.")
            return table.assign(sector_tilt=0.0), warnings

    if not sector_tilts.index.is_unique:
        raise ValueError("sector_tilts doit contenir une seule valeur par secteur GICS.")
    tilts = pd.to_numeric(sector_tilts)
    if not tilts.dropna().between(-1, 1).all():
        raise ValueError("Les tilts sectoriels doivent être compris entre -1 et 1.")
    joints = secteurs_gics.map(tilts).astype(float)
    absents = secteurs_gics.loc[secteurs_gics.notna() & joints.isna()].unique()
    if len(absents):
        warnings.append(f"Tilts macro indisponibles, tilt neutre : {', '.join(sorted(absents))}.")
    return table.assign(sector_tilt=joints.fillna(0.0)), warnings


def build_portfolio(
    as_of: str | date,
    sectors: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    n: int = 20,
    lam: float = 0.5,
    max_stock_weight: float = 0.10,
    max_sector_weight: float = 0.30,
    factor_table: pd.DataFrame | None = None,
    universe: pd.DataFrame | None = None,
    sector_tilts: pd.Series | None = None,
    macro_series: pd.DataFrame | None = None,
    macro_mode: str = "live",
) -> GarpPortfolio:
    """Construit GARP et GARP + Macro sur les mêmes positions à la date de décision."""
    lam = _plafond(lam, "lam")
    garp = build_garp_portfolio(
        as_of, sectors=sectors, countries=countries, n=n,
        max_stock_weight=max_stock_weight, max_sector_weight=max_sector_weight,
        factor_table=factor_table, universe=universe,
    )
    table, alertes_macro = attach_sector_tilts(
        garp.weights, garp.params["as_of"], sector_tilts=sector_tilts,
        macro_series=macro_series, macro_mode=macro_mode,
    )
    params = {**garp.params, "lam": lam, "macro_mode": macro_mode}
    warnings = garp.warnings + alertes_macro
    table["weight_garp_macro"] = table["weight_garp"]

    if lam > 0 and not table.empty:
        par_isin = table.set_index("id")
        multiplicateurs = 1 + lam * par_isin["sector_tilt"]
        bruts = par_isin["weight_garp"] * multiplicateurs
        somme_brute = bruts.sum()
        if somme_brute == 0:
            warnings.append("Les poids macro bruts sont tous nuls. Les poids GARP sont repris.")
        elif multiplicateurs.nunique() > 1:
            normalises = bruts / somme_brute
            ajustes, plafond_titre, plafond_secteur, alertes_poids = apply_weight_caps(
                normalises, par_isin["sector"], params["max_stock_weight"], params["max_sector_weight"],
            )
            params.update(max_stock_weight=plafond_titre, max_sector_weight=plafond_secteur)
            warnings.extend(alertes_poids)
            if not np.allclose(ajustes, normalises, rtol=0, atol=TOLERANCE):
                warnings.append("Les plafonds ont modifié les poids normalisés et atténué certains tilts macro.")
            table["weight_garp_macro"] = table["id"].map(ajustes)

    table["weight_diff"] = table["weight_garp_macro"] - table["weight_garp"]
    portfolio = GarpPortfolio(table[COLONNES_POIDS_MACRO], params, warnings, garp.excluded, garp.benchmark_source)
    validate_weights(portfolio, garp.params, weight_column="weight_garp_macro")
    return portfolio


def _normaliser_poids(table: pd.DataFrame, source: str) -> tuple[pd.DataFrame, list[str]]:
    poids = pd.to_numeric(table["weight"], errors="coerce")
    valides = (np.isfinite(poids) & poids.ge(0)).fillna(False)
    nb_invalides = int((~valides).sum())
    warnings = []
    if nb_invalides:
        warnings.append(f"{source} : {nb_invalides} poids manquant(s) ou invalide(s) exclu(s).")
    poids = poids.loc[valides]
    total = poids.sum()
    if total == 0:
        if not table.empty:
            warnings.append(f"{source} : aucun poids positif.")
        return table.iloc[:0].copy(), warnings
    return table.loc[valides].assign(weight=poids / total), warnings


def _expositions_groupees(table: pd.DataFrame, source: str) -> dict:
    resultat = {"warnings": []}
    for colonne in ("sector", "country"):
        valeurs = table[colonne].astype("string")
        manquantes = _manquant(valeurs)
        poids_inconnus = table.loc[manquantes, "weight"].sum()
        if poids_inconnus > 0:
            resultat["warnings"].append(
                f"{source} : {poids_inconnus:.2%} des poids en catégorie {colonne} « Non renseigné »."
            )
        cles = valeurs.mask(manquantes, "Non renseigné")
        groupes = table.groupby(cles, sort=False)["weight"].sum().rename_axis(colonne).reset_index()
        resultat[f"by_{colonne}"] = groupes.sort_values(
            ["weight", colonne], ascending=[False, True], ignore_index=True,
        )
    return resultat


def compute_exposures(weights: pd.DataFrame, weight_col: str = "weight_garp") -> dict:
    """Renvoie by_stock, by_sector, by_country, concentration et warnings.

    Les poids sont des fractions normalisées. Les poids invalides sont exclus
    avec avertissement. Une catégorie absente garde sa masse dans « Non
    renseigné ». Le portefeuille vide a un HHI et un nombre effectif nuls.
    """
    colonnes_titre = ["id", "ticker", "name", "sector", "country"]
    table = weights.reindex(columns=[*colonnes_titre, weight_col]).rename(columns={weight_col: "weight"})
    table, warnings = _normaliser_poids(table, weight_col)
    if not table["id"].is_unique:
        raise ValueError("Les expositions attendent une seule ligne par ISIN.")
    titres = table.sort_values(["weight", "id"], ascending=[False, True], ignore_index=True)
    resultat = _expositions_groupees(titres, weight_col)
    secteurs = resultat["by_sector"]["weight"]
    pays = resultat["by_country"]["weight"]
    poids_titres = titres["weight"]
    hhi = float(poids_titres.pow(2).sum())
    resultat["by_stock"] = titres
    resultat["concentration"] = {
        "hhi": hhi,
        "effective_n": 1 / hhi if hhi else 0.0,
        "top_5_weight": float(poids_titres.head(5).sum()),
        "max_stock_weight": float(poids_titres.iloc[0]) if len(poids_titres) else 0.0,
        "top_sector_weight": float(secteurs.iloc[0]) if len(secteurs) else 0.0,
        "top_country_weight": float(pays.iloc[0]) if len(pays) else 0.0,
        "n_sectors": int(secteurs.gt(0).sum()),
        "n_countries": int(pays.gt(0).sum()),
        "sector_hhi": float(secteurs.pow(2).sum()),
        "country_hhi": float(pays.pow(2).sum()),
    }
    resultat["warnings"] = warnings + resultat["warnings"]
    return resultat


def benchmark_exposures(factor_table: pd.DataFrame) -> dict:
    """Renvoie by_sector, by_country et warnings pour l'univers complet du membre 1."""
    table = factor_table.reindex(columns=COLONNES_INDICE).rename(columns={
        "poids_indice": "weight", "secteur": "sector", "pays": "country",
    })
    table, warnings = _normaliser_poids(table, "Benchmark")
    if table.empty:
        warnings.append("Poids du benchmark indisponibles.")
    resultat = _expositions_groupees(table, "Benchmark")
    resultat["warnings"] = warnings + resultat["warnings"]
    return resultat


def compare_allocations(portfolio_result: GarpPortfolio, top_k: int = 5) -> dict:
    """Compare les poids et le benchmark par dimension, avec écarts en points de %."""
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 0:
        raise ValueError("top_k doit être un entier positif ou nul.")

    table = portfolio_result.weights[[
        "id", "ticker", "name", "sector", "country", "sector_gics", "sector_tilt",
        "weight_garp", "weight_garp_macro",
    ]].copy()
    cols_poids = ["weight_garp", "weight_garp_macro"]
    ecarts = table["weight_garp_macro"] - table["weight_garp"]
    table["weight_diff_pp"] = 100 * ecarts
    garp, macro = (compute_exposures(table, col) for col in cols_poids)
    source_indice = portfolio_result.benchmark_source
    benchmark = benchmark_exposures(source_indice if source_indice is not None else pd.DataFrame())

    surponderations = table.loc[ecarts > TOLERANCE].sort_values(
        ["weight_diff_pp", "id"], ascending=[False, True],
    )
    sous_ponderations = table.loc[ecarts < -TOLERANCE].sort_values(["weight_diff_pp", "id"])
    concentration = pd.DataFrame({
        "weight_garp": garp["concentration"], "weight_garp_macro": macro["concentration"],
    }).rename_axis("indicator").reset_index()
    warnings = portfolio_result.warnings + garp["warnings"] + macro["warnings"] + benchmark["warnings"]
    resultat = {
        "by_stock": table,
        "overweights": surponderations.head(top_k).reset_index(drop=True),
        "underweights": sous_ponderations.head(top_k).reset_index(drop=True),
        "concentration": concentration,
        "active_share": float(0.5 * ecarts.abs().sum()),
        "warnings": list(dict.fromkeys(warnings)),
    }
    for colonne in ("sector", "country"):
        cle = f"by_{colonne}"
        gauche = garp[cle].rename(columns={"weight": "weight_garp"})
        droite = macro[cle].rename(columns={"weight": "weight_garp_macro"})
        indice = benchmark[cle].rename(columns={"weight": "benchmark"})
        groupes = gauche.merge(droite, on=colonne, how="outer").merge(indice, on=colonne, how="outer")
        cols_a_completer = cols_poids if indice.empty else [*cols_poids, "benchmark"]
        # L'absence d'exposition connue vaut zéro pour un groupe présent dans l'autre allocation.
        groupes[cols_a_completer] = groupes[cols_a_completer].fillna(0.0)
        groupes["weight_diff_pp"] = 100 * (groupes["weight_garp_macro"] - groupes["weight_garp"])
        groupes["garp_vs_benchmark_pp"] = 100 * (groupes["weight_garp"] - groupes["benchmark"])
        groupes["macro_vs_benchmark_pp"] = 100 * (groupes["weight_garp_macro"] - groupes["benchmark"])
        if colonne == "sector":
            tilts = table[["sector", "sector_gics", "sector_tilt"]].astype({"sector": "string"})
            tilts = tilts.drop_duplicates("sector")
            groupes = groupes.merge(tilts, on="sector", how="left")
        resultat[cle] = groupes.sort_values(colonne, ignore_index=True)
    return resultat


def explain_macro_tilts(
    as_of: str | date,
    macro_series: pd.DataFrame | None = None,
    macro_mode: str = "live",
    *,
    sector_allocations: pd.DataFrame | None = None,
    min_abs_diff_pp: float = 0.25,
) -> dict:
    """Renvoie signals, n_signals_used, n_signals_total, contributions, explanations et warnings.

    Fournir by_sector de compare_allocations pour limiter les contributions
    aux secteurs investis et expliquer les écarts d'au moins min_abs_diff_pp.
    Sans allocations, la fonction renvoie les contributions des secteurs GICS.
    """
    if not isinstance(min_abs_diff_pp, Real) or not np.isfinite(min_abs_diff_pp) or min_abs_diff_pp <= 0:
        raise ValueError("min_abs_diff_pp doit être strictement positif.")
    cols_signaux = ["signal", "label", "indicator", "observation_date", "signal_value", "status", "used"]
    signaux = {"contrib_growth": "croissance", "contrib_inflation": "inflation",
               "contrib_rates": "taux", "contrib_slope": "pente"}
    cols_contrib = ["sector", "sector_gics", "sector_tilt", *signaux]
    cols_explications = ["sector", "weight_diff_pp", "signal", "contribution", "explanation"]
    try:
        couverture = me.get_macro_signals(as_of, series=macro_series, mode=macro_mode)
        scores = me.compute_sector_scores(as_of, series=macro_series, mode=macro_mode)
    except me.MacroDataError:
        return {
            "signals": pd.DataFrame(columns=cols_signaux),
            "n_signals_used": 0,
            "n_signals_total": len(signaux),
            "contributions": pd.DataFrame(columns=cols_contrib),
            "explanations": pd.DataFrame(columns=cols_explications),
            "warnings": ["Données macro indisponibles."],
        }

    couverture = couverture.assign(used=couverture["status"].eq("ok"))
    couverture["observation_date"] = pd.to_datetime(couverture["observation_date"]).dt.strftime("%Y-%m-%d")
    reference = scores.rename(columns={"sector": "sector_gics", "tilt": "sector_tilt"})
    reference = reference.astype({"sector_gics": "string"})
    contributions = reference.assign(sector=reference["sector_gics"])
    explications = []
    warnings = []
    if sector_allocations is not None:
        investis = sector_allocations[["weight_garp", "weight_garp_macro"]].gt(0).any(axis=1)
        secteurs = sector_allocations.loc[investis, ["sector", "weight_diff_pp"]]
        secteurs = secteurs.assign(sector_gics=_normaliser_secteurs(secteurs["sector"]).astype("string"))
        contributions = secteurs.merge(reference[cols_contrib[1:]], on="sector_gics", how="left")
        absents = contributions.loc[contributions["sector_tilt"].isna(), "sector"]
        if not absents.empty:
            warnings.append(f"Contributions macro indisponibles pour {', '.join(sorted(absents))}.")
        ecart = contributions["weight_diff_pp"].abs()
        forts = contributions.loc[ecart >= min_abs_diff_pp].sort_values(
            "weight_diff_pp", key=lambda valeur: valeur.abs(), ascending=False, kind="stable",
        )
        for ligne in forts.to_dict("records"):
            secteur = ligne["sector"]
            difference = ligne["weight_diff_pp"]
            contributions_connues = {k: ligne[k] for k in signaux if pd.notna(ligne[k]) and ligne[k] != 0}
            signal = max(contributions_connues, key=lambda k: abs(contributions_connues[k]), default=None)
            contribution = contributions_connues.get(signal)
            ecart_texte = f"{difference:+.2f}".replace(".", ",")
            texte = f"{secteur} évolue de {ecart_texte} pt."
            if signal:
                valeur = f"{contribution:+.2f}".replace(".", ",")
                texte += f" Le signal {signaux[signal]} apporte la plus forte contribution au score macro ({valeur})."
            elif pd.isna(ligne["sector_tilt"]):
                texte += " Contributions sectorielles indisponibles."
            else:
                texte += " Tilt neutre. La normalisation et les plafonds peuvent déplacer le poids."
            explications.append({
                "sector": secteur, "weight_diff_pp": difference, "signal": signaux.get(signal),
                "contribution": contribution, "explanation": texte,
            })

    return {
        "signals": couverture[cols_signaux],
        "n_signals_used": int(couverture["used"].sum()),
        "n_signals_total": len(signaux),
        "contributions": contributions[cols_contrib].reset_index(drop=True),
        "explanations": pd.DataFrame(explications, columns=cols_explications),
        "warnings": warnings,
    }
