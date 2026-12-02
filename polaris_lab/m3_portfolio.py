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

Risque des positions actuelles
------------------------------
Le risque est une analyse rétrospective des positions actuelles. Les poids
de la date de décision sont appliqués aux rendements passés à poids
constants, avec un biais du survivant. Les clôtures des titres sont non
ajustées des dividendes. Le benchmark capitalisant les réinvestit.

La covariance échantillonnale est annualisée par 252 et la volatilité
du portefeuille vaut racine(w.T @ cov @ w). La VaR et l'ES à 95 % en
pertes signées sont quotidiennes. Le drawdown est la plus forte perte
depuis un sommet de la valeur cumulée, initialisée à 1. Le tracking error
est la volatilité annualisée des rendements actifs, le bêta est la
covariance au benchmark divisée par sa variance. La diversification
rapporte la moyenne pondérée des volatilités au risque du portefeuille.
Les contributions d'Euler peuvent être négatives et leur somme vaut la
volatilité. Les parts du risque sont indéfinies à volatilité nulle.

Conventions pour le backtest
----------------------------
Utiliser les clôtures et des rendements simples quotidiens en euros.
Pour chaque clôture locale, diviser le cours par le facteur de sous-unité
de m1_garp.unite_de_cours, puis par les unités de devise pour un euro.
La table GARP contient parfois la devise déjà normalisée. Les métadonnées
du membre 1 permettent alors de retrouver la sous-unité de cotation.
Retenir les observations à date de décision au plus tard pour estimer le
risque. Aligner les clôtures en euros sur les séances du benchmark avec
report en avant pendant au plus trois jours calendaires. L'alignement du
change fourni par le membre 1 applique la même tolérance sur les dates
de sa série, dont certaines valeurs ont déjà été reportées à la source.
Conserver les autres trous. Calculer les rendements entre deux clôtures
successives de ce calendrier, puis retenir les 252, 504 ou 756 dernières
séances de rendement selon l'horizon, dans la limite des dates disponibles.
Pour les mesures de risque, écarter un titre qui couvre moins de 80 % des
séances de cette fenêtre effective. Rapporter la fraction de capital
couverte, renormaliser les poids retenus et utiliser les mêmes dates
complètes pour les titres retenus et le benchmark. Annualiser par 252.
En simulation, le membre 4 utilisera les poids calculés à chaque date et
les appliquera aux rendements ultérieurs. Ici les poids actuels décrivent
une sensibilité rétrospective des positions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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
SEANCES_ANNUELLES = 252
COUVERTURE_MIN_RISQUE = 0.80
REPORT_COURS = pd.Timedelta(days=3)
ANALYSE_RISQUE = "Analyse rétrospective du risque des positions actuelles à poids constants."
COLONNES_POSITIONS = ["id", "ticker", "name", "sector", "country"]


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


def _charger_sources_facteurs(reference: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    # Plusieurs ISIN peuvent partager un ticker chez Yahoo. En demandant
    # chaque ticker une fois, le moteur GARP reçoit une seule colonne de
    # cours par symbole et classe toujours les ISIN de l'univers complet.
    symboles = reference["ticker"].dropna().unique().tolist()
    comptes, meta = m1_data.get_fundamentals(symboles)
    cours = m1_data.get_prices(symboles)
    devises = set(reference["devise"].dropna())
    devises.update(meta.get("devise_comptes", pd.Series(dtype=str)).dropna())
    devises.update(m1_garp.unite_de_cours(d)[0]
                   for d in meta.get("devise_cours", pd.Series(dtype=str)).dropna())
    fx = m1_data.get_fx(devises)
    return comptes, meta, cours, fx


def _charger_facteurs(as_of: str, reference: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if reference.empty:
        return pd.DataFrame(), []
    tickers = reference["ticker"].dropna()
    repetes = tickers[tickers.duplicated()].unique()
    if not len(repetes):
        return m1_garp.get_factor_table(as_of=as_of), []

    comptes, meta, cours, fx = _charger_sources_facteurs(reference)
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
    # astype(float) : sur une selection vide, map() rend une colonne texte sous
    # pandas 3, et la difference des poids GARP+Macro plantait ensuite.
    table = selection.assign(weight_garp=selection["id"].map(ajustes).astype(float)).rename(columns={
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
            warnings.append("Données macro indisponibles. Les poids de base sont repris.")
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


def _ajuster_poids_macro(poids: pd.Series, tilts: pd.Series, lam: float) -> tuple[pd.Series, list[str]]:
    if lam == 0 or poids.empty:
        return poids, []
    multiplicateurs = 1 + lam * tilts
    bruts = poids * multiplicateurs
    somme = bruts.sum()
    if somme == 0:
        return poids, ["Les poids macro bruts sont tous nuls. Les poids de base sont repris."]
    return (bruts / somme if multiplicateurs.nunique() > 1 else poids), []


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
    par_isin = table.set_index("id")
    base = par_isin["weight_garp"]
    normalises, alertes_ajustement = _ajuster_poids_macro(base, par_isin["sector_tilt"], lam)
    warnings = garp.warnings + alertes_macro + alertes_ajustement
    ajustes = normalises
    if not normalises.equals(base):
        ajustes, plafond_titre, plafond_secteur, alertes_poids = apply_weight_caps(
            normalises, par_isin["sector"], params["max_stock_weight"], params["max_sector_weight"],
        )
        params.update(max_stock_weight=plafond_titre, max_sector_weight=plafond_secteur)
        warnings.extend(alertes_poids)
        if not np.allclose(ajustes, normalises, rtol=0, atol=TOLERANCE):
            warnings.append("Les plafonds ont modifié les poids normalisés et atténué certains tilts macro.")

    table["weight_garp"] = table["weight_garp"].astype(float)
    table["weight_garp_macro"] = table["id"].map(ajustes).astype(float)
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
    table = weights.reindex(columns=[*COLONNES_POSITIONS, weight_col]).rename(columns={weight_col: "weight"})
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


def _clotures_valides(prix, as_of):
    """Ramène les cours positifs aux dates de séance et coupe à la date de décision."""
    dates = pd.DatetimeIndex(pd.to_datetime(prix.index)).tz_localize(None).normalize()
    prix = prix.set_axis(dates, axis=0)
    if as_of is not None:
        limite = pd.Timestamp(as_of)
        if pd.isna(limite):
            raise ValueError("as_of doit être une date de décision valide.")
        limite = limite.tz_localize(None).normalize()
        prix = prix.loc[prix.index <= limite]
    if not prix.index.is_unique:
        raise ValueError("Les cours doivent contenir au plus une clôture par date.")
    prix = prix.sort_index()
    numeriques = (prix.apply(pd.to_numeric, errors="coerce") if isinstance(prix, pd.DataFrame)
                  else pd.to_numeric(prix, errors="coerce"))
    return numeriques.where(np.isfinite(numeriques) & numeriques.gt(0))


def get_risk_prices(
    tickers: Sequence[str],
    factor_table: pd.DataFrame,
    as_of: str | date,
    *,
    benchmark_prices: pd.Series | None = None,
) -> dict:
    """Charge les cours EUR alignés et renvoie prices, benchmark_prices et warnings."""
    symboles = sorted(set(tickers))
    benchmark = (m1_data.get_benchmark_prices() if benchmark_prices is None else benchmark_prices)
    benchmark = _clotures_valides(benchmark, as_of).dropna()
    warnings = []
    if benchmark.empty:
        warnings.append("Cours du benchmark indisponibles. Le calendrier des titres est utilisé.")
    if not symboles:
        return {"prices": pd.DataFrame(index=benchmark.index), "benchmark_prices": benchmark,
                "warnings": warnings, "analysis_type": ANALYSE_RISQUE}

    # Sur un cache périmé, get_prices remplace le fichier des cours
    # par la liste téléchargée. Garder toutes les colonnes déjà collectées.
    cache_cours = m1_data.CACHE / "cours.pkl"
    a_charger = symboles
    if cache_cours.is_file():
        existants = pd.read_pickle(cache_cours).columns
        a_charger = sorted(set(symboles).union(existants))
    cours = _clotures_valides(m1_data.get_prices(a_charger).reindex(columns=symboles), as_of)

    devises_table = factor_table.reindex(columns=["ticker", "devise_cours"])
    devises_table = devises_table.loc[~_manquant(devises_table["devise_cours"])]
    devises_table = devises_table.loc[devises_table["ticker"].isin(symboles)]
    usages = {}
    for ticker, devises in devises_table.groupby("ticker")["devise_cours"]:
        conventions = {m1_garp.unite_de_cours(devise) for devise in devises.unique()}
        if len(conventions) == 1:
            usages[ticker] = conventions.pop()

    # m1_garp enregistre GBP (et non GBp) après avoir divisé le cours
    # ponctuel. Le cache de métadonnées conserve l'unité brute de Yahoo.
    cache_meta = m1_data.CACHE / "meta.pkl"
    devises_avec_sous_unite = {devise for devise, _ in m1_garp.SOUS_UNITES.values()}
    a_verifier = [ticker for ticker, (devise, diviseur) in usages.items()
                  if devise in devises_avec_sous_unite and diviseur == 1]
    if a_verifier and cache_meta.is_file():
        meta = pd.read_pickle(cache_meta).reindex(columns=["ticker", "devise_cours"])
        meta = meta.loc[meta["ticker"].isin(a_verifier) & ~_manquant(meta["devise_cours"])]
        for ticker, devises in meta.groupby("ticker")["devise_cours"]:
            conventions = {m1_garp.unite_de_cours(devise) for devise in devises.unique()}
            if len(conventions) == 1:
                devise, diviseur = conventions.pop()
                if devise == usages[ticker][0]:
                    usages[ticker] = (devise, diviseur)

    inconnus = sorted(set(symboles).difference(usages))
    if inconnus:
        warnings.append("Devise de cotation absente ou ambiguë pour " + ", ".join(inconnus) + ".")

    devises_fx = {devise for devise, _ in usages.values()} - {"EUR"}
    fx = _clotures_valides(m1_data.get_fx(devises_fx), as_of) if devises_fx else pd.DataFrame()
    sans_change = sorted(devise for devise in devises_fx if devise not in fx or not fx[devise].notna().any())
    if sans_change:
        warnings.append("Historique de change indisponible pour " + ", ".join(sans_change) + ".")

    calendrier = benchmark.index if not benchmark.empty else cours.index
    euros = pd.DataFrame(index=calendrier, columns=symboles, dtype=float)
    for ticker, (devise, diviseur) in usages.items():
        clotures = cours[ticker].dropna() / diviseur
        if devise in sans_change:
            continue
        if devise != "EUR":
            taux = fx[devise].dropna().reindex(clotures.index, method="ffill", tolerance=REPORT_COURS)
            clotures = (clotures / taux).dropna()
        euros[ticker] = clotures.reindex(calendrier, method="ffill", tolerance=REPORT_COURS)
    return {"prices": euros, "benchmark_prices": benchmark, "warnings": warnings, "analysis_type": ANALYSE_RISQUE}


def risk_contributions(weights: pd.DataFrame, cov: pd.DataFrame) -> dict:
    """Décompose la volatilité, avec cov indexée par ticker et weight ou weight_garp."""
    colonne = "weight" if "weight" in weights else "weight_garp"
    titres = weights.reindex(columns=[*COLONNES_POSITIONS, colonne]).rename(columns={colonne: "weight"})
    titres, warnings = _normaliser_poids(titres, colonne)
    tickers = titres["ticker"]
    if _manquant(tickers).any() or not tickers.is_unique:
        raise ValueError("Les contributions au risque attendent un ticker unique par position.")
    matrice = cov.reindex(index=tickers, columns=tickers).to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(matrice).all():
        raise ValueError("La covariance doit couvrir tous les tickers retenus.")
    w = titres["weight"].to_numpy(dtype=float)
    produit = matrice @ w
    sigma = float(np.sqrt(max(0.0, w @ produit))) if len(w) else np.nan
    marginale = produit / sigma if sigma > 0 else np.full(len(w), np.nan)
    contribution = w * marginale
    part_risque = contribution / sigma if sigma > 0 else marginale
    titres = titres.assign(
        marginal_contribution=marginale, risk_contribution=contribution,
        risk_share=part_risque, risk_share_minus_weight=part_risque - w,
    ).sort_values(["risk_share", "ticker"], ascending=[False, True], ignore_index=True)

    groupes = {}
    colonnes = ["weight", "risk_contribution", "risk_share", "risk_share_minus_weight"]
    for dimension in ("sector", "country"):
        etiquettes = titres[dimension].astype("string")
        cles = etiquettes.mask(_manquant(etiquettes), "Non renseigné")
        groupe = titres.groupby(cles)[colonnes].sum(min_count=1).rename_axis(dimension).reset_index()
        groupes[f"by_{dimension}"] = groupe.sort_values(
            ["risk_share", dimension], ascending=[False, True], ignore_index=True,
        )
    return {"by_stock": titres, **groupes, "volatility": sigma, "warnings": warnings,
            "analysis_type": ANALYSE_RISQUE}


def _periode_rendements(rendements: pd.Series) -> dict:
    return {
        "start": rendements.index[0].date().isoformat() if len(rendements) else None,
        "end": rendements.index[-1].date().isoformat() if len(rendements) else None,
        "n_obs": len(rendements),
    }


def _mesures_rendements(rendements: pd.Series) -> dict:
    if len(rendements) < 2:
        return dict.fromkeys(("volatility", "var_95", "expected_shortfall_95", "max_drawdown"), np.nan)
    seuil = rendements.quantile(0.05)
    valeur = np.r_[1.0, (1 + rendements).cumprod().to_numpy()]
    return {
        "volatility": float(rendements.std(ddof=1) * np.sqrt(SEANCES_ANNUELLES)),
        "var_95": float(-seuil),
        "expected_shortfall_95": float(-rendements.loc[rendements <= seuil].mean()),
        "max_drawdown": float((1 - valeur / np.maximum.accumulate(valeur)).max()),
    }


def compute_risk(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    as_of: str | date | None = None,
    window: int = 252,
    weight_col: str = "weight_garp",
) -> dict:
    """Estime le risque rétrospectif sur des clôtures EUR déjà alignées.

    Les colonnes de prices sont les tickers. Quand un benchmark est fourni,
    ses séances définissent le calendrier. Les trous résiduels restent
    manquants. Sans as_of, la dernière date disponible termine la fenêtre.
    """
    if isinstance(window, bool) or not isinstance(window, Integral) or window < 2:
        raise ValueError("window doit représenter au moins deux séances de rendement.")
    positions = weights.reindex(columns=[*COLONNES_POSITIONS, weight_col]).rename(columns={weight_col: "weight"})
    positions = positions.sort_values("ticker", ignore_index=True)
    positions, warnings = _normaliser_poids(positions, weight_col)
    if _manquant(positions["ticker"]).any() or not positions["ticker"].is_unique:
        raise ValueError("Les risques attendent un ticker unique par position.")
    benchmark = (_clotures_valides(benchmark_prices, as_of).dropna()
                 if benchmark_prices is not None else pd.Series(dtype=float))
    if benchmark_prices is not None and benchmark.empty:
        warnings.append("Cours du benchmark indisponibles sur la période.")
    cours = _clotures_valides(prices, as_of).reindex(columns=positions["ticker"])
    if not benchmark.empty:
        cours = cours.reindex(benchmark.index)
    rendements = cours.pct_change(fill_method=None).iloc[1:].tail(window)
    rendements_bench = benchmark.pct_change(fill_method=None).dropna().tail(window)
    if len(rendements) < window:
        warnings.append(f"Fenêtre de {window} séances réduite à {len(rendements)} séances de rendement disponibles.")

    fractions = rendements.notna().mean()
    historique = positions.assign(history_coverage=positions["ticker"].map(fractions).fillna(0.0))
    suffisants = historique["history_coverage"].ge(COUVERTURE_MIN_RISQUE)
    exclus = historique.loc[~suffisants].reset_index(drop=True)
    retenus = historique.loc[suffisants].copy()
    couverture = float(retenus["weight"].sum())
    if not exclus.empty:
        tickers_exclus = ", ".join(sorted(exclus["ticker"]))
        warnings.append(f"Historique inférieur à 80 % pour {tickers_exclus}. Capital couvert {couverture:.2%}.")
    if couverture > 0:
        retenus["weight"] /= couverture
    else:
        retenus = retenus.iloc[:0]

    echantillon = rendements[retenus["ticker"].tolist()].dropna() if couverture > 0 else rendements.iloc[:0, :0]
    if couverture > 0 and len(echantillon) < len(rendements):
        n_manquantes = len(rendements) - len(echantillon)
        warnings.append(f"{n_manquantes} séance(s) retirée(s) faute de rendements communs.")
    rendements_portefeuille = echantillon.mul(retenus.set_index("ticker")["weight"], axis=1).sum(axis=1)
    rendements_portefeuille.name = "portfolio_return"
    cov = pd.DataFrame(dtype=float)
    volatilites = pd.Series(dtype=float, name="volatility")
    correlation_moyenne = diversification = np.nan
    if len(echantillon) >= 2:
        cov = echantillon.cov() * SEANCES_ANNUELLES
        volatilites = pd.Series(np.sqrt(np.diag(cov)), index=cov.index, name="volatility")
        contributions = risk_contributions(retenus, cov)
        sigma = contributions["volatility"]
        if sigma > 0:
            diversification = float(volatilites.dot(retenus.set_index("ticker")["weight"]) / sigma)
        correlations = echantillon.corr().to_numpy()
        paires = correlations[np.triu_indices(len(correlations), k=1)]
        paires = paires[np.isfinite(paires)]
        if len(paires):
            correlation_moyenne = float(paires.mean())
    else:
        contributions = risk_contributions(retenus.iloc[:0], cov)
        warnings.append("Moins de deux rendements communs disponibles pour estimer le risque.")

    mesures = _mesures_rendements(rendements_portefeuille)
    mesures.update(volatility=contributions["volatility"], diversification_ratio=diversification,
                   mean_correlation=correlation_moyenne)
    mesures.update(benchmark_volatility=np.nan, beta=np.nan, correlation_benchmark=np.nan, tracking_error=np.nan)
    if len(rendements_portefeuille) and not rendements_bench.empty:
        rendements_bench = rendements_bench.reindex(rendements_portefeuille.index)
    mesures_bench = _mesures_rendements(rendements_bench)
    if len(rendements_portefeuille) >= 2 and len(rendements_bench) >= 2:
        benchmark_var = rendements_bench.var(ddof=1)
        mesures["benchmark_volatility"] = mesures_bench["volatility"]
        mesures["tracking_error"] = float(
            (rendements_portefeuille - rendements_bench).std(ddof=1) * np.sqrt(SEANCES_ANNUELLES)
        )
        if benchmark_var > 0:
            mesures["beta"] = float(rendements_portefeuille.cov(rendements_bench) / benchmark_var)
            if mesures["volatility"] > 0:
                mesures["correlation_benchmark"] = float(rendements_portefeuille.corr(rendements_bench))

    return {
        "analysis_type": ANALYSE_RISQUE, "period": _periode_rendements(rendements_portefeuille),
        "coverage": couverture, "history_coverage": historique, "excluded": exclus, "weights": retenus,
        "metrics": mesures, "covariance": cov, "stock_volatility": volatilites,
        "returns": rendements_portefeuille, "contributions": contributions,
        "benchmark": {"metrics": mesures_bench, "period": _periode_rendements(rendements_bench),
                      "returns": rendements_bench},
        "warnings": warnings,
    }


def compare_risk(
    portfolio_result: GarpPortfolio,
    factor_table: pd.DataFrame,
    as_of: str | date | None = None,
    window: int = 252,
    prices: pd.DataFrame | None = None,
    benchmark_prices: pd.Series | None = None,
) -> dict:
    """Compare le risque rétrospectif. Le nombre effectif du benchmark vient de ses constituants.

    Les mesures de risque du benchmark utilisent la série unique de son ETF.
    Son ratio de diversification et la corrélation moyenne entre titres sont
    non applicables et représentés par NaN.
    """
    date_decision = portfolio_result.params["as_of"] if as_of is None else as_of
    table = portfolio_result.weights
    warnings = list(portfolio_result.warnings)
    if prices is None:
        chargement = get_risk_prices(table["ticker"].tolist(), factor_table, date_decision,
                                     benchmark_prices=benchmark_prices)
        prices = chargement["prices"]
        benchmark_prices = chargement["benchmark_prices"]
        warnings.extend(chargement["warnings"])
    if benchmark_prices is None:
        warnings.append("Cours du benchmark non fournis pour la comparaison.")

    risques = {}
    synthese = {}
    principaux = {}
    secteurs = {}
    indicateurs = [
        "volatility", "tracking_error", "beta", "correlation_benchmark", "var_95",
        "expected_shortfall_95", "max_drawdown", "diversification_ratio", "effective_n",
        "mean_correlation", "start", "end", "n_obs", "coverage",
    ]
    for nom, colonne in (("garp", "weight_garp"), ("garp_macro", "weight_garp_macro")):
        risque = compute_risk(table, prices, benchmark_prices, date_decision, window, colonne)
        risques[nom] = risque
        effective_n = compute_exposures(risque["weights"], weight_col="weight")["concentration"]["effective_n"]
        synthese[nom] = dict(risque["metrics"], **risque["period"],
                             coverage=risque["coverage"], effective_n=effective_n)
        principaux[nom] = risque["contributions"]["by_stock"].dropna(subset=["risk_share"]).head(5)
        secteurs[nom] = risque["contributions"]["by_sector"]
        warnings.extend(risque["warnings"])

    benchmark = risques["garp"]["benchmark"]
    has_returns = benchmark["period"]["n_obs"] >= 2
    variance_positive = benchmark["metrics"]["volatility"] > 0
    source_indice = portfolio_result.benchmark_source
    if source_indice is None and set(COLONNES_INDICE).issubset(factor_table.columns):
        source_indice = factor_table
    effectif_indice = np.nan
    if source_indice is not None and not source_indice.empty:
        indice = source_indice.rename(columns={"secteur": "sector", "pays": "country"})
        concentration = compute_exposures(indice.assign(id=range(len(indice))), weight_col="poids_indice")
        if not concentration["by_stock"].empty:
            effectif_indice = concentration["concentration"]["effective_n"]
    synthese["benchmark"] = dict(
        benchmark["metrics"], **benchmark["period"], coverage=1.0 if has_returns else np.nan,
        effective_n=effectif_indice,
        tracking_error=0.0 if has_returns else np.nan,
        beta=1.0 if variance_positive else np.nan, correlation_benchmark=1.0 if variance_positive else np.nan,
        diversification_ratio=np.nan, mean_correlation=np.nan,
    )
    tableau = pd.DataFrame(synthese).reindex(indicateurs).rename_axis("indicator").reset_index()
    return {
        "analysis_type": ANALYSE_RISQUE, "summary": tableau, "top_contributors": principaux,
        "sector_contributions": secteurs, "risks": risques, "warnings": list(dict.fromkeys(warnings)),
    }


COLONNES_HISTORIQUE = [
    "date", "id", "ticker", "sector", "country", "weight_garp", "weight_garp_macro", "sector_tilt",
]
COLONNES_DIAGNOSTIC_HISTORIQUE = [
    "date", "n_effectif", "n_macro_signals", "active_share", "n_warnings", "point_in_time",
    "avertissement", "warnings",
]
COLONNES_ALLOCATION_SECTORIELLE = ["date", "sector", "etf_ticker", "weight_base", "tilt", "weight_macro"]


def _dates_decision(dates: Iterable[str | date]) -> list[str]:
    dates = [pd.Timestamp(d) for d in dates]
    if any(pd.isna(d) for d in dates):
        raise ValueError("Chaque date de décision doit être renseignée.")
    return sorted({d.date().isoformat() for d in dates})


def _series_macro_historique(serie: pd.DataFrame | None, mode: str) -> tuple[pd.DataFrame, list[str]]:
    if serie is not None:
        return serie, []
    try:
        return me.load_macro_data(mode=mode)[0], []
    except me.MacroDataError:
        vide = pd.DataFrame(columns=["indicator", "observation_date", "release_date", "value"])
        return vide, ["Données macro indisponibles. Les poids de base sont repris."]


def _charger_historique_facteurs(dates: list[str], convention: str) -> pd.DataFrame:
    univers = m1_data.get_universe()
    if univers.empty:
        return pd.DataFrame()
    if univers["ticker"].dropna().is_unique:
        return m1_garp.get_historical_factors(dates, convention=convention)

    # Même contournement qu'à date unique pour les colonnes de cours en
    # doublon. Les sources sont chargées une fois, le membre 1 calcule les scores.
    sources = _charger_sources_facteurs(univers)
    tables = [m1_garp.calculer_facteurs(univers, *sources, d, convention) for d in dates]
    return pd.concat(tables, ignore_index=True).assign(
        point_in_time=False, avertissement=m1_garp.AVERTISSEMENT_HISTORIQUE,
    )


def build_portfolio_history(
    dates: Iterable[str | date],
    sectors: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    n: int = 20,
    lam: float = 0.5,
    max_stock_weight: float = 0.10,
    max_sector_weight: float = 0.30,
    convention: str = "mixte",
    factor_history: pd.DataFrame | None = None,
    macro_series: pd.DataFrame | None = None,
    macro_mode: str = "live",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie les poids datés et les diagnostics des dates distinctes, triées.

    La table GARP complète de chaque date sert aussi d'univers injecté.
    Pour la provenance historique, une valeur point_in_time=True doit être
    explicitement fournie pour toutes les lignes de la date. Consultez
    l'avertissement du membre 1 avant d'utiliser les poids.
    """
    dates = _dates_decision(dates)
    if not dates:
        return pd.DataFrame(columns=COLONNES_HISTORIQUE), pd.DataFrame(columns=COLONNES_DIAGNOSTIC_HISTORIQUE)
    n = _nombre_demande(n)
    lam = _plafond(lam, "lam")
    max_stock_weight = _plafond(max_stock_weight, "max_stock_weight")
    max_sector_weight = _plafond(max_sector_weight, "max_sector_weight")
    if factor_history is None:
        factor_history = _charger_historique_facteurs(dates, convention)
    snapshots = {}
    if not factor_history.empty:
        jours = pd.to_datetime(factor_history["date"]).dt.strftime("%Y-%m-%d")
        snapshots = dict(tuple(factor_history.groupby(jours, sort=False)))
    serie, alertes_macro = _series_macro_historique(macro_series, macro_mode)
    filtres = {"sectors": None if sectors is None else tuple(sectors),
               "countries": None if countries is None else tuple(countries)}

    poids_dates, diagnostics = [], []
    for jour in dates:
        facteurs = snapshots.get(jour, pd.DataFrame())
        portefeuille = build_portfolio(
            jour, **filtres, n=n, lam=lam, max_stock_weight=max_stock_weight,
            max_sector_weight=max_sector_weight, factor_table=facteurs, universe=facteurs,
            macro_series=serie, macro_mode=macro_mode,
        )
        weights = portefeuille.weights
        if not weights.empty:
            poids_dates.append(weights.assign(date=jour)[COLONNES_HISTORIQUE])
        flags = facteurs.get("point_in_time", pd.Series(dtype=bool))
        pit = bool(len(flags) and flags.eq(True).fillna(False).all())
        messages_m1 = facteurs.get("avertissement", pd.Series(dtype=str)).dropna()
        avertissement = " ".join(dict.fromkeys(messages_m1))
        signaux = me.get_macro_signals(jour, series=serie, mode=macro_mode)
        n_signaux = int(signaux["status"].eq("ok").sum())
        warnings = portefeuille.warnings + alertes_macro
        if not n_signaux and not alertes_macro:
            warnings.append("Aucun signal macro utilisable à cette date.")
        if weights.empty:
            warnings.append("Portefeuille historique vide à cette date.")
        if not pit and not avertissement:
            avertissement = "Provenance point-in-time des facteurs GARP non confirmée."
            warnings.append(avertissement)
        warnings = list(dict.fromkeys(w for w in warnings if w and w.strip()))
        diagnostics.append({
            "date": jour, "n_effectif": portefeuille.params["n_effective"],
            "n_macro_signals": n_signaux, "active_share": compare_allocations(portefeuille)["active_share"],
            "n_warnings": len(warnings), "point_in_time": pit, "avertissement": avertissement, "warnings": warnings,
        })
    historique = (pd.concat(poids_dates, ignore_index=True) if poids_dates
                  else pd.DataFrame(columns=COLONNES_HISTORIQUE))
    return historique, pd.DataFrame(diagnostics, columns=COLONNES_DIAGNOSTIC_HISTORIQUE)


def build_sector_allocation(
    as_of: str | date,
    lam: float = 0.5,
    base: str = "equal",
    max_sector_weight: float | None = None,
    macro_series: pd.DataFrame | None = None,
    macro_mode: str = "live",
) -> pd.DataFrame:
    """Construit les poids des ETF sectoriels à partir d'une base équipondérée.

    Les avertissements et le plafond appliqué sont disponibles dans attrs.
    """
    jour = _dates_decision([as_of])[0]
    lam = _plafond(lam, "lam")
    if base != "equal":
        raise ValueError("La base sectorielle disponible est 'equal'.")
    plafond = None if max_sector_weight is None else _plafond(max_sector_weight, "max_sector_weight")
    table = pd.Series(me.SECTOR_ETFS, name="etf_ticker").rename_axis("sector").reset_index()
    table["weight_base"] = 1 / len(table)
    table, warnings = attach_sector_tilts(table, jour, macro_series=macro_series, macro_mode=macro_mode)
    poids, alertes = _ajuster_poids_macro(table["weight_base"], table["sector_tilt"], lam)
    warnings.extend(alertes)
    minimum = 1 / len(table)
    if plafond is not None:
        if plafond < minimum:
            warnings.append(f"Plafond sectoriel relâché de {plafond:.2%} à {minimum:.2%}.")
            plafond = minimum
        if poids.max() > plafond + TOLERANCE:
            poids, _, plafond, alertes = apply_weight_caps(poids, table["sector"], 1.0, plafond)
            warnings.extend(alertes)
            warnings.append("Le plafond sectoriel a modifié les poids macro.")
    resultat = table.assign(date=jour, tilt=table["sector_tilt"], weight_macro=poids)[COLONNES_ALLOCATION_SECTORIELLE]
    resultat.attrs.update(warnings=warnings, max_sector_weight=plafond)
    return resultat


def build_sector_allocation_history(
    dates: Iterable[str | date],
    lam: float = 0.5,
    base: str = "equal",
    max_sector_weight: float | None = None,
    macro_series: pd.DataFrame | None = None,
    macro_mode: str = "live",
) -> pd.DataFrame:
    """Renvoie les poids des ETF par date, avec une seule collecte macro."""
    dates = _dates_decision(dates)
    if not dates:
        return pd.DataFrame(columns=COLONNES_ALLOCATION_SECTORIELLE)
    serie, alertes = _series_macro_historique(macro_series, macro_mode)
    tables = [
        build_sector_allocation(jour, lam=lam, base=base, max_sector_weight=max_sector_weight,
                                macro_series=serie, macro_mode=macro_mode)
        for jour in dates
    ]
    resultat = pd.concat(tables, ignore_index=True)
    resultat.attrs["warnings_by_date"] = {
        jour: alertes + table.attrs["warnings"] for jour, table in zip(dates, tables)
    }
    resultat.attrs["max_sector_weight"] = tables[0].attrs["max_sector_weight"]
    resultat.attrs.pop("warnings", None)
    return resultat
