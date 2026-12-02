"""
POLARIS — Module 2 : Macroeconomic Analysis & Sector Scoring
=============================================================

Moteur de calcul macro, totalement indépendant de Streamlit.

Contrat de sortie (cahier des charges, section 04) :

    get_macro_series(start, end)      -> indicator, observation_date, release_date, value, source, unit
    compute_sector_scores(as_of)      -> date, sector, macro_score, tilt, contributions des indicateurs
    get_macro_explanations()          -> règles de calcul et interprétation des signaux

Fonctions complémentaires pour les autres membres :

    get_sector_tilts(as_of)                    -> pd.Series secteur -> tilt dans [-1, 1]   (membre 3)
    compute_sector_scores_history(dates)       -> scores sectoriels point-in-time        (membre 4)
    get_macro_signals(as_of)                   -> signaux normalisés connus à as_of
    get_macro_regime(as_of)                    -> diagnostic de régime (croissance x inflation)

Conventions communes :
    * dates au format YYYY-MM-DD (pd.Timestamp en interne) ;
    * observation_date = dernier jour du mois de référence (séries mensuelles) ;
    * release_date     = date à partir de laquelle la donnée est réputée connue ;
    * un signal à la date T n'utilise QUE les observations dont release_date <= T ;
    * secteurs : nomenclature GICS (11 secteurs, noms anglais) ;
    * valeur manquante = NaN explicite, jamais remplacée silencieusement par 0.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger("polaris.macro")

# ---------------------------------------------------------------------------
# 1. Paramètres globaux
# ---------------------------------------------------------------------------

HISTORY_START = "1999-01-01"   # historique long récupéré pour la normalisation
ZSCORE_WINDOW = 120            # fenêtre glissante de normalisation (mois) = 10 ans
ZSCORE_MIN_PERIODS = 36        # au moins 3 ans d'historique pour produire un signal
SIGNAL_CLIP = 2.0              # bornes des signaux normalisés : [-2, +2]
RATE_CHANGE_MONTHS = 6         # horizon de variation du taux 10 ans
REGIME_MOMENTUM_MONTHS = 6     # horizon de variation pour le diagnostic de régime
MAX_STALENESS_MONTHS = 3       # un indicateur plus vieux que 3 mois à T est exclu
ALERT_CONSECUTIVE = 2          # une alerte exige 2 publications consécutives dégradées
ALERT_MIN_COUNT = 2            # pas d'action sur un seul signal : au moins 2 alertes
HTTP_TIMEOUT = 30
CACHE_TTL_SECONDS = 6 * 3600

SECTORS = [
    "Energy",
    "Materials",
    "Industrials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Health Care",
    "Financials",
    "Information Technology",
    "Communication Services",
    "Utilities",
    "Real Estate",
]

# Libellés français pour l'interface
SECTOR_LABELS_FR = {
    "Energy": "Énergie",
    "Materials": "Matériaux",
    "Industrials": "Industrie",
    "Consumer Discretionary": "Conso. discrétionnaire",
    "Consumer Staples": "Conso. de base",
    "Health Care": "Santé",
    "Financials": "Finance",
    "Information Technology": "Technologie",
    "Communication Services": "Télécoms & médias",
    "Utilities": "Services aux collectivités",
    "Real Estate": "Immobilier",
}

# Correspondance avec la nomenclature Yahoo Finance (utilisée par yfinance,
# probablement par le membre 1) -> GICS
YAHOO_TO_GICS = {
    "Energy": "Energy",
    "Basic Materials": "Materials",
    "Industrials": "Industrials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Healthcare": "Health Care",
    "Financial Services": "Financials",
    "Technology": "Information Technology",
    "Communication Services": "Communication Services",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}


def normalize_sector_name(name: str) -> str | None:
    """Ramène un nom de secteur (GICS, Yahoo ou français) à la nomenclature GICS."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    n = str(name).strip()
    if n in SECTORS:
        return n
    if n in YAHOO_TO_GICS:
        return YAHOO_TO_GICS[n]
    for gics, fr in SECTOR_LABELS_FR.items():
        if n.lower() == fr.lower():
            return gics
    lowered = {s.lower(): s for s in SECTORS}
    return lowered.get(n.lower())


# ---------------------------------------------------------------------------
# 2. Catalogue des indicateurs et des sources
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceSpec:
    """Une source possible pour un indicateur (ordre = priorité)."""
    provider: str            # "ECB", "EUROSTAT", "FRED"
    code: str                # identifiant de la série chez le fournisseur
    url: str                 # URL de téléchargement (sans clé API)
    release_lag_days: int    # délai de publication après la fin du mois de référence
    transform: str = "none"  # "none" | "yoy" (indice -> glissement annuel en %)
    note: str = ""


@dataclass(frozen=True)
class IndicatorSpec:
    key: str
    label: str
    unit: str
    frequency: str
    description: str
    sources: tuple[SourceSpec, ...] = field(default_factory=tuple)


ECB_BASE = "https://data-api.ecb.europa.eu/service/data"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

INDICATORS: dict[str, IndicatorSpec] = {
    "activity": IndicatorSpec(
        key="activity",
        label="Confiance industrielle zone euro (proxy PMI manufacturier)",
        unit="solde d'opinion (pts)",
        frequency="mensuelle",
        description=(
            "Le PMI manufacturier (S&P Global/HCOB) n'est pas diffusé gratuitement par une API "
            "réutilisable. Il est remplacé par l'Industrial Confidence Indicator de la Commission "
            "européenne (enquête DG ECFIN), publié à la fin du mois de référence et très corrélé "
            "au PMI. Substitut : indicateur de confiance manufacturière OCDE (FRED)."
        ),
        sources=(
            # Depuis l'entree de la Bulgarie (01/01/2026), la zone euro publiee
            # est EA21 (historique recalcule depuis 1980) ; EA20 s'arrete en
            # decembre 2025. Le code de l'indicateur est BS-ICI-BAL (solde).
            SourceSpec(
                "EUROSTAT", "ei_bssi_m_r2 / BS-ICI-BAL / EA21 / SA",
                f"{EUROSTAT_BASE}/ei_bssi_m_r2?format=JSON&lang=EN&geo=EA21&indic=BS-ICI-BAL&s_adj=SA",
                release_lag_days=0,
                note="Publié vers l'avant-dernier jour ouvré du mois de référence.",
            ),
            SourceSpec(
                "EUROSTAT", "ei_bssi_m_r2 / BS-ICI-BAL / EA20 / SA",
                f"{EUROSTAT_BASE}/ei_bssi_m_r2?format=JSON&lang=EN&geo=EA20&indic=BS-ICI-BAL&s_adj=SA",
                release_lag_days=0,
                note="Zone euro à 20, arrêtée en décembre 2025 : historique seulement.",
            ),
            SourceSpec(
                "FRED", "BSCICP03EZM665S",
                f"{FRED_BASE}BSCICP03EZM665S",
                release_lag_days=30,
                note="OCDE, confiance des industriels zone euro (normalisée, ~100).",
            ),
        ),
    ),
    "inflation": IndicatorSpec(
        key="inflation",
        label="Inflation IPCH zone euro (glissement annuel)",
        unit="% a/a",
        frequency="mensuelle",
        description=(
            "Indice des prix à la consommation harmonisé, toutes composantes, zone euro "
            "(composition évolutive). Estimation flash vers le 1er jour du mois suivant, "
            "chiffre définitif vers le 17 : on retient conservativement M+18 jours."
        ),
        sources=(
            # Depuis janvier 2026, l'IPCH est publie en classification ECOICOP
            # version 2 (jeu prc_hicp_minr, 1996 a aujourd'hui). Les anciennes
            # series (BCE ICP.M.U2..., Eurostat prc_hicp_manr) s'arretent en
            # decembre 2025 : gardees en repli pour l'historique seulement.
            SourceSpec(
                "EUROSTAT", "prc_hicp_minr / TOTAL / EA / RCH_A",
                f"{EUROSTAT_BASE}/prc_hicp_minr?format=JSON&lang=EN&geo=EA&coicop18=TOTAL&unit=RCH_A",
                release_lag_days=18,
                note="ECOICOP ver. 2, zone euro à composition évolutive, glissement annuel.",
            ),
            SourceSpec(
                "ECB", "ICP.M.U2.N.000000.4.ANR",
                f"{ECB_BASE}/ICP/M.U2.N.000000.4.ANR?format=csvdata",
                release_lag_days=18,
            ),
            SourceSpec(
                "FRED", "CP0000EZ19M086NEST",
                f"{FRED_BASE}CP0000EZ19M086NEST",
                release_lag_days=18,
                transform="yoy",
                note="Indice IPCH (Eurostat via FRED), converti en glissement annuel.",
            ),
        ),
    ),
    "rate_10y": IndicatorSpec(
        key="rate_10y",
        label="Taux souverain 10 ans zone euro (courbe AAA BCE)",
        unit="%",
        frequency="quotidienne -> fin de mois",
        description=(
            "Taux zéro-coupon 10 ans de la courbe des emprunts d'État notés AAA de la zone euro "
            "(BCE). Série quotidienne ; on retient la dernière observation du mois, connue le "
            "lendemain. Substitut : taux long OCDE zone euro (moyenne mensuelle, FRED)."
        ),
        sources=(
            SourceSpec(
                "ECB", "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y",
                f"{ECB_BASE}/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y?format=csvdata",
                release_lag_days=1,
            ),
            SourceSpec(
                "FRED", "IRLTLT01EZM156N",
                f"{FRED_BASE}IRLTLT01EZM156N",
                release_lag_days=30,
                note="Moyenne mensuelle, publiée avec ~1 mois de retard.",
            ),
        ),
    ),
    "rate_2y": IndicatorSpec(
        key="rate_2y",
        label="Taux souverain 2 ans zone euro (courbe AAA BCE)",
        unit="%",
        frequency="quotidienne -> fin de mois",
        description=(
            "Taux zéro-coupon 2 ans de la courbe AAA BCE. Substitut : taux interbancaire "
            "3 mois OCDE (FRED) — la pente devient alors 10 ans – 3 mois (signalé)."
        ),
        sources=(
            SourceSpec(
                "ECB", "YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y",
                f"{ECB_BASE}/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y?format=csvdata",
                release_lag_days=1,
            ),
            SourceSpec(
                "FRED", "IR3TIB01EZM156N",
                f"{FRED_BASE}IR3TIB01EZM156N",
                release_lag_days=30,
                note="Taux 3 mois (substitut du 2 ans).",
            ),
        ),
    ),
}

DERIVED_INDICATORS = {
    "slope": dict(
        label="Pente de la courbe 10 ans – 2 ans",
        unit="pp",
        description="Différence rate_10y – rate_2y ; connue quand les deux composantes le sont.",
    )
}

ALL_INDICATORS = list(INDICATORS) + list(DERIVED_INDICATORS)


def indicator_label(key: str) -> str:
    if key in INDICATORS:
        return INDICATORS[key].label
    return DERIVED_INDICATORS[key]["label"]


def indicator_unit(key: str) -> str:
    if key in INDICATORS:
        return INDICATORS[key].unit
    return DERIVED_INDICATORS[key]["unit"]


# ---------------------------------------------------------------------------
# 3. Signaux : transformation et sens attendu
# ---------------------------------------------------------------------------

SIGNALS = {
    # clé du signal : (indicateur source, transformation, libellé, interprétation d'un signal > 0)
    "growth": dict(
        indicator="activity",
        transform="level",
        label="Activité",
        positive_means="Confiance industrielle supérieure à sa moyenne 10 ans : activité robuste.",
    ),
    "inflation": dict(
        indicator="inflation",
        transform="level",
        label="Inflation",
        positive_means="Inflation supérieure à sa moyenne 10 ans : pressions sur les prix.",
    ),
    "rates": dict(
        indicator="rate_10y",
        transform=f"change_{RATE_CHANGE_MONTHS}m",
        label="Taux 10 ans (variation 6 mois)",
        positive_means="Hausse des taux longs plus forte que d'habitude : resserrement financier.",
    ),
    "slope": dict(
        indicator="slope",
        transform="level",
        label="Pente 10–2 ans",
        positive_means="Courbe plus pentue que d'habitude : anticipations de croissance, marges bancaires.",
    ),
}
SIGNAL_KEYS = list(SIGNALS)


# ---------------------------------------------------------------------------
# 4. Matrice de sensibilités sectorielles (théorique, justifiée)
# ---------------------------------------------------------------------------
# Échelle : -1 (fortement pénalisé) / -0.5 / 0 (neutre) / +0.5 / +1 (fortement favorisé)
# lorsqu'un signal est positif (indicateur au-dessus de sa norme historique).

SENSITIVITY_MATRIX = pd.DataFrame(
    {
        #                         growth inflation rates slope
        "Energy":                 [0.5,  1.0,  0.0,  0.0],
        "Materials":              [1.0,  0.5,  0.0,  0.5],
        "Industrials":            [1.0,  0.0, -0.5,  0.5],
        "Consumer Discretionary": [1.0, -0.5, -0.5,  0.5],
        "Consumer Staples":       [-1.0, 0.0, -0.5,  0.0],
        "Health Care":            [-0.5, 0.0, -0.5,  0.0],
        "Financials":             [0.5,  0.0,  1.0,  1.0],
        "Information Technology": [0.5, -0.5, -1.0,  0.0],
        "Communication Services": [0.0, -0.5, -0.5,  0.0],
        "Utilities":              [-1.0, 0.0, -1.0,  0.0],
        "Real Estate":            [0.0,  0.0, -1.0, -0.5],
    },
    index=SIGNAL_KEYS,
).T

SENSITIVITY_JUSTIFICATIONS = {
    "Energy": "Revenus indexés sur le pétrole et le gaz : l'inflation (souvent tirée par l'énergie) "
              "et l'activité soutiennent les prix ; peu sensible à la duration.",
    "Materials": "Secteur le plus cyclique (chimie, métaux, matériaux de construction) : très lié au "
                 "cycle industriel ; pouvoir de prix partiel en période inflationniste.",
    "Industrials": "Carnets de commandes liés à l'investissement et au cycle manufacturier ; "
                   "valorisations sensibles à la hausse des taux ; profite d'une reprise (pente).",
    "Consumer Discretionary": "Automobile, luxe, loisirs : dépend de la croissance et du revenu réel ; "
                              "l'inflation érode le pouvoir d'achat ; achats à crédit sensibles aux taux.",
    "Consumer Staples": "Le plus défensif des secteurs actions : demande inélastique, surperforme nettement en "
                        "ralentissement ; « bond proxy » modérément pénalisé par la hausse des taux ; "
                        "pouvoir de prix qui neutralise l'inflation.",
    "Health Care": "Défensif mais moins que la consommation de base (biotech, medtech plus cycliques) ; flux longs et dividendes stables, donc sensibilité "
                   "modérée à la hausse des taux.",
    "Financials": "Banques et assureurs : marge d'intérêt nette et rendements de réinvestissement "
                  "améliorés par des taux plus élevés et une courbe pentue ; risque de crédit plus "
                  "faible quand l'activité est solide.",
    "Information Technology": "Actifs de « longue duration » : valorisation très sensible au taux "
                              "d'actualisation ; bénéficie de la croissance ; marges pénalisées par "
                              "l'inflation des coûts.",
    "Communication Services": "Télécoms régulés et endettés (coût de la dette) avec revenus peu indexés "
                              "à l'inflation ; médias faiblement cycliques.",
    "Utilities": "Défensif par excellence ; fort endettement et valorisation de type obligataire, "
                 "donc très pénalisé par la hausse des taux ; relativement favorisé en ralentissement.",
    "Real Estate": "Foncières très endettées et valorisées par capitalisation des loyers : forte "
                   "sensibilité négative aux taux ; loyers partiellement indexés (inflation neutre) ; "
                   "une pentification non expliquée par la croissance renchérit le refinancement.",
}

SIGNAL_JUSTIFICATIONS = {
    "growth": "Les secteurs cycliques (matériaux, industrie, consommation discrétionnaire) ont des "
              "bénéfices à fort levier opérationnel ; les défensifs surperforment relativement "
              "quand l'activité ralentit (logique de cycle d'investissement).",
    "inflation": "Les producteurs de matières premières répercutent les hausses de prix ; les "
                 "secteurs à coûts fixes et revenus non indexés subissent un effet de ciseaux.",
    "rates": "Une hausse des taux réduit la valeur actualisée des flux lointains (technologie, "
             "utilities, immobilier) et améliore la rentabilité des banques et assureurs.",
    "slope": "Une courbe pentue accompagne les phases de reprise et améliore la transformation "
             "bancaire ; une courbe plate ou inversée signale un ralentissement à venir.",
}


# ---------------------------------------------------------------------------
# 5. Téléchargement et parsing des sources
# ---------------------------------------------------------------------------

class MacroDataError(RuntimeError):
    """Aucune donnée macro n'a pu être récupérée."""


_CACHE: dict[str, tuple[float, pd.Series]] = {}


def _http_get_text(url: str) -> str:
    resp = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": "polaris-macro/1.0"})
    resp.raise_for_status()
    return resp.text


def _http_get_json(url: str) -> dict:
    resp = requests.get(url, timeout=HTTP_TIMEOUT, headers={"User-Agent": "polaris-macro/1.0"})
    resp.raise_for_status()
    return resp.json()


def parse_ecb_csv(text: str) -> pd.Series:
    """Parse le format `csvdata` de l'API BCE (colonnes TIME_PERIOD, OBS_VALUE)."""
    df = pd.read_csv(io.StringIO(text))
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        raise ValueError("Format BCE inattendu (TIME_PERIOD / OBS_VALUE absents)")
    s = pd.Series(
        pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
        index=pd.to_datetime(df["TIME_PERIOD"].astype(str)),
    )
    return s.dropna().sort_index()


def parse_fred_csv(text: str) -> pd.Series:
    """Parse fredgraph.csv (1re colonne = date : 'observation_date' ou 'DATE'; '.' = manquant)."""
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    if df.shape[1] < 2:
        raise ValueError("Format FRED inattendu")
    s = pd.Series(
        pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
        index=pd.to_datetime(df.iloc[:, 0]),
    )
    return s.dropna().sort_index()


def _parse_eurostat_period(p: str) -> pd.Timestamp:
    p = str(p)
    if "M" in p and "-" not in p:          # ancien format 2024M01
        p = p.replace("M", "-")
    return pd.Timestamp(p + "-01") if len(p) == 7 else pd.Timestamp(p)


def parse_eurostat_json(payload: dict) -> pd.Series:
    """Parse le JSON-stat 2.0 de l'API Eurostat (une seule série après filtrage)."""
    time_index = payload["dimension"]["time"]["category"]["index"]  # {"2024-01": 0, ...}
    values = payload.get("value", {})
    # Le JSON-stat aplatit les dimensions ; après filtrage toutes les autres ont une taille 1,
    # donc la position = index temporel.
    sizes = payload.get("size", [])
    if sizes and int(np.prod(sizes)) == 0:
        raise ValueError("Requête Eurostat sans résultat : code de série ou zone inconnu "
                         "(nomenclature changée ?)")
    if sizes and int(np.prod(sizes)) != len(time_index):
        raise ValueError("Requête Eurostat ambiguë : plusieurs séries renvoyées")
    data = {}
    for period, pos in time_index.items():
        v = values.get(str(pos)) if isinstance(values, dict) else values[pos]
        if v is not None:
            data[_parse_eurostat_period(period)] = float(v)
    return pd.Series(data, dtype=float).sort_index()


def _to_month_end(s: pd.Series) -> pd.Series:
    """Ramène une série (quotidienne ou mensuelle) à une observation par fin de mois.

    Séries quotidiennes : dernière valeur disponible du mois (pas de moyenne, pour que la
    valeur soit effectivement connue à la fin du mois).
    """
    s = s.dropna().copy()
    s.index = pd.DatetimeIndex(s.index) + pd.offsets.MonthEnd(0)
    return s.groupby(level=0).last()


def _fetch_source(src: SourceSpec) -> pd.Series:
    key = src.url
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_SECONDS:
        return hit[1].copy()
    if src.provider == "ECB":
        raw = parse_ecb_csv(_http_get_text(src.url + f"&startPeriod={HISTORY_START[:7]}"))
    elif src.provider == "FRED":
        raw = parse_fred_csv(_http_get_text(src.url))
    elif src.provider == "EUROSTAT":
        raw = parse_eurostat_json(_http_get_json(src.url))
    else:  # pragma: no cover
        raise ValueError(f"Fournisseur inconnu : {src.provider}")
    s = _to_month_end(raw)
    if src.transform == "yoy":
        s = (s / s.shift(12) - 1.0) * 100.0
        s = s.dropna()
    if s.empty:
        raise ValueError("Série vide")
    _CACHE[key] = (time.time(), s)
    return s.copy()


# Point d'injection pour les tests (on peut remplacer le fetcher par un faux)
SourceFetcher = Callable[[SourceSpec], pd.Series]


@dataclass
class SeriesStatus:
    indicator: str
    source_used: str | None
    code: str | None
    is_fallback: bool
    first_obs: str | None
    last_obs: str | None
    n_obs: int
    errors: list[str]

    @property
    def available(self) -> bool:
        return self.source_used is not None


def fetch_macro_data(
    mode: str = "live",
    fetcher: SourceFetcher | None = None,
    demo_seed: int = 42,
) -> tuple[pd.DataFrame, list[SeriesStatus]]:
    """Récupère TOUT l'historique disponible des indicateurs.

    mode = "live" : sources officielles, avec substitution automatique par la source suivante
                    du catalogue en cas d'échec ; un indicateur sans aucune source est exclu
                    (jamais remplacé par des données inventées).
    mode = "demo" : données synthétiques générées par Python (tests / démonstration hors ligne).

    Retourne (série longue, rapport de disponibilité).
    """
    if mode == "demo":
        df = generate_demo_macro_series(seed=demo_seed)
        report = [
            SeriesStatus(k, "DEMO", "synthétique", False,
                         str(g.observation_date.min().date()), str(g.observation_date.max().date()),
                         len(g), [])
            for k, g in df.groupby("indicator")
        ]
        return df, report

    fetcher = fetcher or _fetch_source
    frames, report = [], []
    for key, spec in INDICATORS.items():
        errors: list[str] = []
        for i, src in enumerate(spec.sources):
            try:
                s = fetcher(src)
                s = s[s.index >= pd.Timestamp(HISTORY_START)]
                if s.empty:
                    raise ValueError("aucune observation après " + HISTORY_START)
                frames.append(_series_to_long(key, s, src))
                report.append(SeriesStatus(
                    key, src.provider, src.code, i > 0,
                    str(s.index.min().date()), str(s.index.max().date()), len(s), errors,
                ))
                break
            except Exception as exc:  # noqa: BLE001 - on veut documenter toute panne de source
                msg = f"{src.provider} {src.code} : {type(exc).__name__}: {exc}"
                logger.warning("Source indisponible — %s", msg)
                errors.append(msg)
        else:
            report.append(SeriesStatus(key, None, None, False, None, None, 0, errors))

    if not frames:
        raise MacroDataError(
            "Aucune source macro n'a répondu (BCE, Eurostat, FRED). Vérifiez la connexion "
            "réseau ou utilisez le mode démo."
        )
    long = pd.concat(frames, ignore_index=True)
    long = _add_slope(long)
    if "slope" in set(long.indicator):
        g = long[long.indicator == "slope"]
        rate2 = next(r for r in report if r.indicator == "rate_2y")
        report.append(SeriesStatus(
            "slope", "calcul", "rate_10y - rate_2y", rate2.is_fallback,
            str(g.observation_date.min().date()), str(g.observation_date.max().date()), len(g), [],
        ))
    else:
        report.append(SeriesStatus("slope", None, None, False, None, None, 0,
                                   ["Composante 10 ans ou 2 ans indisponible"]))
    return long, report


def _series_to_long(key: str, s: pd.Series, src: SourceSpec) -> pd.DataFrame:
    obs = pd.DatetimeIndex(s.index)
    return pd.DataFrame({
        "indicator": key,
        "observation_date": obs,
        "release_date": obs + pd.Timedelta(days=src.release_lag_days),
        "value": s.values.astype(float),
        "source": f"{src.provider}:{src.code}",
        "unit": INDICATORS[key].unit,
    })


def _add_slope(long: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la pente 10 ans – 2 ans (release = max des deux composantes)."""
    have = set(long.indicator)
    if not {"rate_10y", "rate_2y"} <= have:
        return long
    a = long[long.indicator == "rate_10y"].set_index("observation_date")
    b = long[long.indicator == "rate_2y"].set_index("observation_date")
    idx = a.index.intersection(b.index)
    if idx.empty:
        return long
    slope = pd.DataFrame({
        "indicator": "slope",
        "observation_date": idx,
        "release_date": np.maximum(a.loc[idx, "release_date"].values, b.loc[idx, "release_date"].values),
        "value": (a.loc[idx, "value"] - b.loc[idx, "value"]).values,
        "source": "calcul:" + a.loc[idx, "source"].iloc[0] + " - " + b.loc[idx, "source"].iloc[0],
        "unit": DERIVED_INDICATORS["slope"]["unit"],
    })
    return pd.concat([long, slope], ignore_index=True)


def generate_demo_macro_series(seed: int = 42, start: str = HISTORY_START,
                               end: str | None = None) -> pd.DataFrame:
    """Jeu de données SYNTHÉTIQUE (même format que les données réelles).

    Utilisé uniquement pour les tests et le mode démo hors ligne : les valeurs n'ont aucune
    signification économique réelle.
    """
    rng = np.random.default_rng(seed)
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    idx = pd.date_range(start, end, freq="ME")
    n = len(idx)
    t = np.arange(n)
    cycle = np.sin(2 * np.pi * t / 84)                                 # cycle de ~7 ans
    activity = -3 + 8 * cycle + np.cumsum(rng.normal(0, 0.8, n)) * 0.3 + rng.normal(0, 1.5, n)
    inflation = 2 + 1.2 * np.roll(cycle, 12) + np.cumsum(rng.normal(0, 0.15, n)) * 0.4
    rate10 = 2.5 + 1.0 * np.roll(cycle, 6) + np.cumsum(rng.normal(0, 0.08, n))
    rate2 = rate10 - (1.0 - 0.8 * cycle) + rng.normal(0, 0.1, n)
    frames = []
    for key, vals, lag in [("activity", activity, 0), ("inflation", inflation, 18),
                           ("rate_10y", rate10, 1), ("rate_2y", rate2, 1)]:
        frames.append(pd.DataFrame({
            "indicator": key,
            "observation_date": idx,
            "release_date": idx + pd.Timedelta(days=lag),
            "value": vals,
            "source": "DEMO:synthétique",
            "unit": INDICATORS[key].unit,
        }))
    return _add_slope(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------------------
# 6. Accès aux données (fonction de contrat)
# ---------------------------------------------------------------------------

_DATA: dict[str, tuple[pd.DataFrame, list[SeriesStatus]]] = {}


def load_macro_data(mode: str = "live", refresh: bool = False):
    """Charge (et met en cache mémoire) la série longue complète et son rapport."""
    if refresh or mode not in _DATA:
        _DATA[mode] = fetch_macro_data(mode=mode)
    df, report = _DATA[mode]
    return df.copy(), report


def get_macro_series(start: str | None = None, end: str | None = None,
                     mode: str = "live", series: pd.DataFrame | None = None) -> pd.DataFrame:
    """CONTRAT — séries macro brutes au format long.

    Colonnes : indicator, observation_date, release_date, value, source, unit.
    Le filtre [start, end] porte sur observation_date. Pour un backtest, filtrer en plus
    sur release_date <= date de décision (ou utiliser compute_sector_scores(as_of)).
    """
    df = series.copy() if series is not None else load_macro_data(mode)[0]
    if start:
        df = df[df.observation_date >= pd.Timestamp(start)]
    if end:
        df = df[df.observation_date <= pd.Timestamp(end)]
    return df.sort_values(["indicator", "observation_date"]).reset_index(drop=True)


def available_at(series: pd.DataFrame, as_of) -> pd.DataFrame:
    """Ne garde que l'information publiée au plus tard à `as_of` (anti look-ahead)."""
    return series[series.release_date <= pd.Timestamp(as_of)]


def to_wide(series: pd.DataFrame) -> pd.DataFrame:
    """Tableau mensuel indicateur x date (fin de mois)."""
    if series.empty:
        return pd.DataFrame(columns=ALL_INDICATORS, dtype=float)
    wide = series.pivot_table(index="observation_date", columns="indicator", values="value")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="ME")
    return wide.reindex(full)


# ---------------------------------------------------------------------------
# 7. Normalisation et signaux
# ---------------------------------------------------------------------------

def rolling_zscore(s: pd.Series, window: int = ZSCORE_WINDOW,
                   min_periods: int = ZSCORE_MIN_PERIODS) -> pd.Series:
    """z-score glissant causal : (x_t - moyenne_{t-w+1..t}) / écart-type_{t-w+1..t}."""
    s = s.astype(float)
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std()
    return (s - mean) / std.replace(0.0, np.nan)


def _transform(s: pd.Series, how: str) -> pd.Series:
    if how == "level":
        return s
    if how.startswith("change_"):
        k = int(how.split("_")[1].rstrip("m"))
        return s - s.shift(k)
    raise ValueError(how)


def compute_signal_history(series: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Historique des signaux calculés sur les données fournies (déjà filtrées si besoin).

    Retourne {"raw": valeurs transformées, "z": z-scores, "signal": z-scores bornés}.
    Chaque indicateur est traité sur sa propre série (sans remplissage), ce qui respecte les
    calendriers de publication décalés (« ragged edge »).
    """
    wide = to_wide(series)
    raw, z = {}, {}
    for key, spec in SIGNALS.items():
        if spec["indicator"] not in wide.columns:
            continue
        s = wide[spec["indicator"]].dropna()
        x = _transform(s, spec["transform"])
        raw[key] = x
        z[key] = rolling_zscore(x.dropna())
    raw_df = pd.DataFrame(raw).reindex(columns=SIGNAL_KEYS)
    z_df = pd.DataFrame(z).reindex(columns=SIGNAL_KEYS)
    return {"raw": raw_df, "z": z_df, "signal": z_df.clip(-SIGNAL_CLIP, SIGNAL_CLIP)}


def get_macro_signals(as_of=None, series: pd.DataFrame | None = None,
                      mode: str = "live",
                      max_staleness_months: int = MAX_STALENESS_MONTHS) -> pd.DataFrame:
    """Signaux normalisés connus à `as_of` (dernière valeur publiée de chaque indicateur).

    Colonnes : signal, label, indicator, observation_date, raw_value, zscore, signal_value,
               status ("ok" | "exclu : ...").
    """
    series = series if series is not None else load_macro_data(mode)[0]
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    hist = compute_signal_history(available_at(series, as_of))
    rows = []
    for key, spec in SIGNALS.items():
        row = dict(signal=key, label=spec["label"], indicator=spec["indicator"],
                   observation_date=pd.NaT, raw_value=np.nan, zscore=np.nan,
                   signal_value=np.nan, status="")
        z = hist["z"][key].dropna() if key in hist["z"] else pd.Series(dtype=float)
        if z.empty:
            row["status"] = "exclu : historique insuffisant ou indicateur indisponible"
        else:
            obs = z.index[-1]
            stale = (as_of.to_period("M") - obs.to_period("M")).n
            row.update(observation_date=obs, raw_value=hist["raw"].loc[obs, key],
                       zscore=z.iloc[-1], signal_value=float(np.clip(z.iloc[-1], -SIGNAL_CLIP, SIGNAL_CLIP)))
            if stale > max_staleness_months:
                row["status"] = f"exclu : dernière observation trop ancienne ({stale} mois)"
                row["signal_value"] = np.nan
            else:
                row["status"] = "ok"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["as_of"] = as_of
    return out


# ---------------------------------------------------------------------------
# 8. Scores sectoriels
# ---------------------------------------------------------------------------

def score_sectors_from_signals(signals: pd.Series,
                               matrix: pd.DataFrame = SENSITIVITY_MATRIX) -> pd.DataFrame:
    """Formule du score sectoriel (stable et bornée).

        score_s = Σ_k β_{s,k} · x_k  /  Σ_{k disponibles} |β_{s,k}|        ∈ [-2, +2]
        tilt_s  = score_s / 2                                               ∈ [-1, +1]

    x_k : signal k borné dans [-2, 2] ; β : matrice de sensibilités.
    Règle d'exclusion : un signal manquant (NaN) est retiré du numérateur ET du dénominateur ;
    le score reste donc une moyenne pondérée des signaux disponibles. Un secteur sans aucune
    sensibilité active reçoit un score neutre de 0.
    """
    x = signals.reindex(matrix.columns).astype(float)
    avail = x.notna()
    beta = matrix.loc[:, avail[avail].index]
    xv = x[avail]
    contrib_raw = beta.mul(xv, axis=1)
    denom = beta.abs().sum(axis=1).replace(0.0, np.nan)
    contrib = contrib_raw.div(denom, axis=0).reindex(columns=matrix.columns)
    score = contrib.sum(axis=1, min_count=1).fillna(0.0)
    out = pd.DataFrame({
        "sector": matrix.index,
        "macro_score": score.values,
        "tilt": (score / SIGNAL_CLIP).clip(-1, 1).values,
    })
    for k in matrix.columns:
        out[f"contrib_{k}"] = contrib[k].values
    out["n_signals"] = int(avail.sum())
    out["rank"] = out["macro_score"].rank(ascending=False, method="min").astype(int)
    return out


def compute_sector_scores(as_of=None, series: pd.DataFrame | None = None,
                          matrix: pd.DataFrame = SENSITIVITY_MATRIX,
                          mode: str = "live") -> pd.DataFrame:
    """CONTRAT — scores macro sectoriels point-in-time à la date `as_of`.

    Colonnes : date, sector, sector_fr, macro_score ([-2, 2]), tilt ([-1, 1]),
               contrib_growth, contrib_inflation, contrib_rates, contrib_slope,
               n_signals, rank.
    Aucune information publiée après `as_of` n'est utilisée.
    """
    sig = get_macro_signals(as_of, series=series, mode=mode)
    out = score_sectors_from_signals(sig.set_index("signal")["signal_value"], matrix)
    out.insert(0, "date", pd.Timestamp(sig.attrs["as_of"]))
    out.insert(2, "sector_fr", out["sector"].map(SECTOR_LABELS_FR))
    return out.sort_values("macro_score", ascending=False).reset_index(drop=True)


def get_sector_tilts(as_of=None, series: pd.DataFrame | None = None,
                     mode: str = "live") -> pd.Series:
    """Pour le membre 3 : secteur (GICS) -> tilt dans [-1, 1].

    Suggestion d'usage (au choix du membre 3) : w_i ∝ w_i^GARP · (1 + λ · tilt_secteur(i)),
    avec λ ∈ [0, 1], puis renormalisation à 100 %. λ = 0 redonne le portefeuille GARP.
    """
    sc = compute_sector_scores(as_of, series=series, mode=mode)
    return sc.set_index("sector")["tilt"].reindex(SECTORS)


def compute_sector_scores_history(dates: Iterable | None = None,
                                  series: pd.DataFrame | None = None,
                                  start: str = "2008-01-01", end: str | None = None,
                                  freq: str = "QE", mode: str = "live",
                                  matrix: pd.DataFrame = SENSITIVITY_MATRIX) -> pd.DataFrame:
    """Pour le membre 4 : scores sectoriels recalculés à chaque date de décision.

    Par défaut : fins de trimestre entre `start` et `end`. Chaque date n'utilise que les données
    publiées à cette date (re-normalisation incluse) : aucun look-ahead.
    Format long : date, sector, macro_score, tilt, contributions...
    """
    series = series if series is not None else load_macro_data(mode)[0]
    if dates is None:
        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        dates = pd.date_range(start, end, freq=freq)
    frames = [compute_sector_scores(d, series=series, matrix=matrix) for d in dates]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def get_signals_history_pit(dates: Iterable, series: pd.DataFrame | None = None,
                            mode: str = "live") -> pd.DataFrame:
    """Signaux point-in-time à chaque date (format large : date x signal)."""
    series = series if series is not None else load_macro_data(mode)[0]
    rows = {}
    for d in dates:
        s = get_macro_signals(d, series=series)
        rows[pd.Timestamp(d)] = s.set_index("signal")["signal_value"]
    return pd.DataFrame(rows).T.reindex(columns=SIGNAL_KEYS)


# ---------------------------------------------------------------------------
# 9. Diagnostic de régime macro
# ---------------------------------------------------------------------------

REGIMES = {
    ("up", "down"): ("Reprise", "Croissance qui accélère et inflation qui reflue : environnement "
                     "historiquement favorable aux cycliques et aux actions en général."),
    ("up", "up"): ("Expansion / surchauffe", "Croissance et inflation en hausse : matières premières, "
                   "énergie et financières tendent à mieux se comporter ; risque de resserrement monétaire."),
    ("down", "up"): ("Stagflation", "Ralentissement de l'activité avec inflation persistante : "
                     "environnement difficile ; privilégier défensifs et énergie."),
    ("down", "down"): ("Ralentissement / désinflation", "Activité et inflation en baisse : les "
                       "secteurs défensifs et de longue duration (santé, utilities) sont relativement favorisés."),
}


def get_macro_regime(as_of=None, series: pd.DataFrame | None = None, mode: str = "live",
                     months: int = REGIME_MOMENTUM_MONTHS) -> dict:
    """Régime (horloge d'investissement simplifiée) : direction sur `months` mois de la
    confiance industrielle (croissance) et de l'inflation, à partir des seules données publiées.
    """
    series = series if series is not None else load_macro_data(mode)[0]
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    wide = to_wide(available_at(series, as_of))
    out = {"as_of": as_of, "regime": "Indéterminé", "description": "Données insuffisantes.",
           "growth_momentum": np.nan, "inflation_momentum": np.nan}
    if not {"activity", "inflation"} <= set(wide.columns):
        return out
    g = wide["activity"].dropna()
    i = wide["inflation"].dropna()
    if len(g) <= months or len(i) <= months:
        return out
    gm = g.iloc[-1] - g.iloc[-1 - months]
    im = i.iloc[-1] - i.iloc[-1 - months]
    name, desc = REGIMES[("up" if gm >= 0 else "down", "up" if im >= 0 else "down")]
    out.update(regime=name, description=desc, growth_momentum=float(gm),
               inflation_momentum=float(im), growth_obs=g.index[-1], inflation_obs=i.index[-1])
    return out


def regime_history(series: pd.DataFrame, months: int = REGIME_MOMENTUM_MONTHS) -> pd.DataFrame:
    """Régime mensuel (sur données révisées, à usage descriptif uniquement)."""
    wide = to_wide(series)
    if not {"activity", "inflation"} <= set(wide.columns):
        return pd.DataFrame()
    gm = wide["activity"].diff(months)
    im = wide["inflation"].diff(months)
    df = pd.DataFrame({"growth_momentum": gm, "inflation_momentum": im}).dropna()
    df["regime"] = [REGIMES[("up" if a >= 0 else "down", "up" if b >= 0 else "down")][0]
                    for a, b in zip(df.growth_momentum, df.inflation_momentum)]
    return df


# ---------------------------------------------------------------------------
# 9 bis. Signaux de vigilance (procédure « pas d'action sur un seul signal »)
# ---------------------------------------------------------------------------
# Reprend la procédure de réduction du risque définie pour le fonds Polaris :
# un signal n'est dégradé qu'après ALERT_CONSECUTIVE publications consécutives,
# et l'environnement n'est jugé dégradé qu'à partir de ALERT_MIN_COUNT signaux.

ALERT_RULES = {
    "activity": ("Confiance industrielle sous sa moyenne 10 ans",
                 "équivalent du « PMI < 50 » : z-score de la confiance industrielle < 0"),
    "inflation": ("Inflation en hausse", "hausse du glissement annuel de l'IPCH d'une publication à l'autre"),
    "rate_10y": ("Taux 10 ans en hausse", "hausse du taux 10 ans en fin de mois d'un mois à l'autre"),
    "slope": ("Courbe inversée", "pente 10 ans – 2 ans négative"),
}


def get_macro_alerts(as_of=None, series: pd.DataFrame | None = None, mode: str = "live",
                     consecutive: int = ALERT_CONSECUTIVE) -> pd.DataFrame:
    """Feux de vigilance à `as_of` : un indicateur est en alerte si la condition est vraie sur
    les `consecutive` dernières publications connues. Colonnes : indicator, label, rule,
    last_obs, alert (bool ou NaN si données insuffisantes). attrs : n_alerts, degraded.
    """
    series = series if series is not None else load_macro_data(mode)[0]
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    wide = to_wide(available_at(series, as_of))
    conds = {}
    if "activity" in wide:
        conds["activity"] = rolling_zscore(wide["activity"].dropna()) < 0
    if "inflation" in wide:
        s = wide["inflation"].dropna()
        conds["inflation"] = (s.diff() > 0).where(s.diff().notna())
    if "rate_10y" in wide:
        s = wide["rate_10y"].dropna()
        conds["rate_10y"] = (s.diff() > 0).where(s.diff().notna())
    if "slope" in wide:
        conds["slope"] = wide["slope"].dropna() < 0
    rows = []
    for key, (label, rule) in ALERT_RULES.items():
        c = conds.get(key, pd.Series(dtype=object)).dropna()
        alert, last = np.nan, pd.NaT
        if len(c) >= consecutive:
            alert, last = bool(c.iloc[-consecutive:].astype(bool).all()), c.index[-1]
        rows.append(dict(indicator=key, label=label, rule=rule, last_obs=last, alert=alert))
    out = pd.DataFrame(rows)
    n = int(out["alert"].fillna(False).astype(bool).sum())
    out.attrs.update(as_of=as_of, n_alerts=n, degraded=n >= ALERT_MIN_COUNT)
    return out


# ---------------------------------------------------------------------------
# 10. Tests de sensibilité et validation empirique
# ---------------------------------------------------------------------------

def matrix_robustness(signals: pd.Series, matrix: pd.DataFrame = SENSITIVITY_MATRIX,
                      n_draws: int = 500, noise: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Perturbe chaque coefficient de ±`noise` (uniforme) et mesure la stabilité du classement.

    Retourne, par secteur : rang de base, rang moyen, écart-type du rang, % de tirages où le
    secteur reste dans la même moitié (sur/sous-pondération) — et en attrs la corrélation
    de Spearman moyenne avec le classement de base.
    """
    rng = np.random.default_rng(seed)
    base = score_sectors_from_signals(signals, matrix).set_index("sector")
    ranks, same_sign, spearman = [], [], []
    for _ in range(n_draws):
        pert = (matrix + rng.uniform(-noise, noise, matrix.shape)).clip(-1, 1)
        sc = score_sectors_from_signals(signals, pert).set_index("sector")
        ranks.append(sc["rank"])
        same_sign.append(np.sign(sc["macro_score"]) == np.sign(base["macro_score"]))
        spearman.append(sc["macro_score"].rank().corr(base["macro_score"].rank()))
    r = pd.concat(ranks, axis=1)
    out = pd.DataFrame({
        "base_rank": base["rank"],
        "mean_rank": r.mean(axis=1),
        "rank_std": r.std(axis=1),
        "same_sign_pct": pd.concat(same_sign, axis=1).mean(axis=1) * 100,
    }).sort_values("base_rank")
    out.attrs["mean_spearman"] = float(np.nanmean(spearman))
    return out


# ETF iShares STOXX Europe 600 sectoriels (Xetra) : proxys sectoriels pour la validation
# empirique et le backtest de repli du membre 4. Correspondance approximative avec GICS.
SECTOR_ETFS = {
    "Energy": "EXH1.DE",                  # Oil & Gas
    "Materials": "EXV6.DE",               # Basic Resources
    "Industrials": "EXH4.DE",             # Industrial Goods & Services
    "Consumer Discretionary": "EXV5.DE",  # Automobiles & Parts
    "Consumer Staples": "EXH3.DE",        # Food & Beverage
    "Health Care": "EXV4.DE",             # Health Care
    "Financials": "EXV1.DE",              # Banks
    "Information Technology": "EXV3.DE",  # Technology
    "Communication Services": "EXV2.DE",  # Telecommunications
    "Utilities": "EXH9.DE",               # Utilities
    "Real Estate": "EXI5.DE",             # Real Estate
}
BENCHMARK_ETF = "EXSA.DE"                 # iShares STOXX Europe 600


def get_sector_etf_prices(start: str = "2005-01-01", end: str | None = None) -> pd.DataFrame:
    """Prix ajustés mensuels (fin de mois) des ETF sectoriels + benchmark via yfinance."""
    import yfinance as yf  # import local : dépendance optionnelle pour ce module

    tickers = list(SECTOR_ETFS.values()) + [BENCHMARK_ETF]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame()
    px = px.resample("ME").last()
    inv = {v: k for k, v in SECTOR_ETFS.items()}
    inv[BENCHMARK_ETF] = "Benchmark"
    return px.rename(columns=inv)


def empirical_sensitivities(series: pd.DataFrame, prices: pd.DataFrame,
                            horizon: int = 3) -> pd.DataFrame:
    """Corrélation entre le signal macro connu à fin de mois t et la performance relative
    du secteur vs benchmark sur les `horizon` mois suivants.

    Les signaux sont reconstruits point-in-time à chaque date (pas de look-ahead).
    Retourne une matrice secteur x signal de corrélations, avec en attrs le nombre d'observations
    et le taux d'accord de signe avec la matrice théorique.
    """
    prices = prices.dropna(how="all")
    rel = {}
    for s in SECTORS:
        if s in prices and "Benchmark" in prices:
            fwd_s = prices[s].shift(-horizon) / prices[s] - 1
            fwd_b = prices["Benchmark"].shift(-horizon) / prices["Benchmark"] - 1
            rel[s] = fwd_s - fwd_b
    rel = pd.DataFrame(rel).dropna(how="all")
    if rel.empty:
        return pd.DataFrame()
    dates = [d for d in rel.index if d <= rel.dropna(how="all").index.max()]
    sig = get_signals_history_pit(dates, series=series)
    joined = sig.join(rel, how="inner")
    corr = pd.DataFrame(index=[s for s in SECTORS if s in rel], columns=SIGNAL_KEYS, dtype=float)
    for s in corr.index:
        for k in SIGNAL_KEYS:
            pair = joined[[k, s]].dropna()
            corr.loc[s, k] = pair[k].corr(pair[s]) if len(pair) > 12 else np.nan
    theo = SENSITIVITY_MATRIX.loc[corr.index, SIGNAL_KEYS]
    mask = (theo != 0) & corr.notna()
    agree = (np.sign(theo[mask]) == np.sign(corr[mask])).sum().sum()
    corr.attrs["n_obs"] = int(len(joined))
    corr.attrs["sign_agreement_pct"] = float(agree / mask.sum().sum() * 100) if mask.sum().sum() else np.nan
    return corr


# ---------------------------------------------------------------------------
# 11. Documentation (contrat get_macro_explanations)
# ---------------------------------------------------------------------------

def get_macro_explanations() -> dict:
    """CONTRAT — règles de calcul, sources, justification des coefficients et limites."""
    indicators = []
    for key, spec in INDICATORS.items():
        indicators.append({
            "indicator": key,
            "label": spec.label,
            "unit": spec.unit,
            "frequency": spec.frequency,
            "description": spec.description,
            "sources": [
                {"priority": i + 1, "provider": s.provider, "code": s.code,
                 "release_lag_days": s.release_lag_days, "note": s.note}
                for i, s in enumerate(spec.sources)
            ],
        })
    indicators.append({"indicator": "slope", **DERIVED_INDICATORS["slope"], "frequency": "mensuelle",
                       "sources": [{"priority": 1, "provider": "calcul", "code": "rate_10y - rate_2y",
                                    "release_lag_days": 1, "note": ""}]})
    return {
        "indicators": indicators,
        "signals": {
            k: {**v, "justification": SIGNAL_JUSTIFICATIONS[k]} for k, v in SIGNALS.items()
        },
        "normalization": (
            f"Chaque signal est un z-score glissant causal sur {ZSCORE_WINDOW} mois "
            f"(minimum {ZSCORE_MIN_PERIODS} mois) : z_t = (x_t − moyenne) / écart-type, calculés "
            f"uniquement avec les données publiées à la date du calcul, puis borné à "
            f"[−{SIGNAL_CLIP:g} ; +{SIGNAL_CLIP:g}] pour limiter l'effet des valeurs extrêmes "
            "(2020, 2022). Le taux 10 ans entre en variation sur "
            f"{RATE_CHANGE_MONTHS} mois (c'est le choc de taux, plus que son niveau, qui "
            "réévalue les secteurs) ; les autres indicateurs entrent en niveau."
        ),
        "score_formula": (
            "score_s = Σ_k β_s,k · x_k / Σ_k |β_s,k|  ∈ [−2 ; 2]   puis   tilt_s = score_s / 2 ∈ [−1 ; 1]. "
            "Le dénominateur fait du score une moyenne pondérée des signaux : chaque secteur a la "
            "même échelle quel que soit le nombre de sensibilités non nulles."
        ),
        "missing_rule": (
            "Substitution : si la source prioritaire échoue, la source suivante du catalogue est "
            "utilisée (signalée dans le tableau de disponibilité). Exclusion : si aucun substitut "
            "n'existe, ou si la dernière observation publiée a plus de "
            f"{MAX_STALENESS_MONTHS} mois à la date de calcul, le signal est retiré du numérateur "
            "et du dénominateur. Aucune valeur n'est remplacée par zéro."
        ),
        "sensitivity_matrix": SENSITIVITY_MATRIX.copy(),
        "sector_justifications": SENSITIVITY_JUSTIFICATIONS,
        "signal_justifications": SIGNAL_JUSTIFICATIONS,
        "point_in_time": (
            "observation_date = fin du mois de référence ; release_date = observation_date + "
            "délai de publication documenté par source. À une date T, seules les lignes avec "
            "release_date ≤ T sont utilisées, et la normalisation est recalculée sur cet "
            "échantillon. Le dernier mois disponible peut donc différer selon les indicateurs."
        ),
        "backtest_dates": (
            "Les courbes BCE démarrent en septembre 2004 ; avec 36 mois minimum de normalisation, "
            "les quatre signaux sont disponibles à partir de fin 2007. Période de backtest "
            "recommandée : 2008-T1 à aujourd'hui, rééquilibrage trimestriel."
        ),
        "limits": [
            "Révisions : les API renvoient le dernier millésime des séries. L'IPCH est peu révisé, "
            "mais les enquêtes de confiance subissent des révisions de désaisonnalisation ; un "
            "backtest ne reproduit donc pas exactement l'information disponible à l'époque "
            "(pas de base « vintage » type ALFRED pour la zone euro dans ce module).",
            "Délais de publication : approximés par un nombre de jours fixe et conservateur, et non "
            "par le calendrier exact de chaque publication.",
            "Le PMI manufacturier est remplacé par la confiance industrielle de la Commission "
            "européenne (accès libre) ; les deux indicateurs sont proches mais non identiques.",
            "La matrice de sensibilités est théorique (littérature sur la rotation sectorielle et "
            "l'horloge d'investissement) : elle simplifie des secteurs hétérogènes et suppose des "
            "relations stables dans le temps. Sa robustesse est testée par perturbation et "
            "confrontée aux corrélations empiriques (ETF sectoriels STOXX 600).",
            "Les indicateurs sont ceux de la zone euro, alors que l'univers inclut des pays hors "
            "zone euro (Royaume-Uni, Suisse, pays nordiques).",
            "Les scores mesurent une préférence relative entre secteurs, pas une prévision de "
            "rendement absolu.",
        ],
    }
