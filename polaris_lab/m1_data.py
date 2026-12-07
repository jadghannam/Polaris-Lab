# -*- coding: utf-8 -*-
"""
Membre 1 - couche de donnees : univers, cours, fondamentaux.

Aucune dependance a Streamlit et aucun fichier prepare a la main : tout est
reconstruit par script, puis garde dans un cache local (.cache/, non versionne)
pour ne pas reinterroger les sources a chaque lancement.

Sources
-------
- Composition du STOXX Europe 600 : fichier public des constituants du fonds
  Xtrackers Stoxx Europe 600 UCITS ETF 1C (ISIN LU0328475792, DWS). Il donne
  l'ISIN (identifiant stable), le nom, le pays, la devise, la place principale,
  le secteur (classification ICB, niveau industrie) et le poids dans l'indice.
- Ticker Yahoo : recherche par ISIN sur l'API publique de Yahoo Finance.
- Cours, comptes annuels, devise de cotation et de publication : Yahoo Finance
  via la bibliotheque yfinance.
- Benchmark : le meme ETF, XSX6.DE (capitalisant, en euros), ce qui aligne
  l'univers et l'indice de reference.

Chaque table porte la source et la date de collecte (colonnes `source`,
`collecte_le`) : c'est la tracabilite demandee par le cahier des charges.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RACINE = Path(__file__).resolve().parent.parent
CACHE = RACINE / ".cache"

URL_CONSTITUANTS = ("https://etf.dws.com/etfdata/export/GBR/ENG/csv/product/"
                    "constituent/LU0328475792/")
SOURCE_CONSTITUANTS = "DWS - Xtrackers Stoxx Europe 600 UCITS ETF 1C (LU0328475792)"
URL_RECHERCHE_YAHOO = "https://query2.finance.yahoo.com/v1/finance/search"
BENCHMARK = {"ticker": "XSX6.DE", "nom": "Xtrackers Stoxx Europe 600 UCITS ETF 1C",
             "isin": "LU0328475792", "devise": "EUR",
             "note": "ETF capitalisant : dividendes reinvestis, cote en euros"}

# Duree de validite du cache. Les comptes ne bougent qu'aux publications ; la
# composition de l'indice change a chaque revision trimestrielle.
TTL_UNIVERS = dt.timedelta(days=7)
TTL_FONDAMENTAUX = dt.timedelta(days=7)
TTL_COURS = dt.timedelta(hours=12)

# Second passage de collecte des comptes (titres refuses par Yahoo au premier) :
# duree maximale, au-dela les titres restants sont reportes au chargement suivant.
DUREE_MAX_SECOND_PASSAGE = 90          # secondes
REPORTE = "reporte au prochain chargement (delai depasse)"

# Places de cotation du fichier DWS -> codes de place Yahoo, pour choisir la
# bonne ligne quand un ISIN est cote sur plusieurs places.
PLACES_YAHOO = {
    "London Stock Exchange": {"LSE"}, "Euronext Amsterdam": {"AMS"},
    "Euronext Paris": {"PAR"}, "Euronext Brussels": {"BRU"},
    "Euronext Lisbon": {"LIS"}, "Euronext Dublin": {"ISE"},
    "Xetra": {"GER"}, "Frankfurt Stock Exchange": {"FRA", "GER"},
    "Deutsche Boerse AG": {"GER"}, "Scoach Switzerland": {"EBS"},
    "SIX Swiss Exchange": {"EBS"}, "Borsa Italiana": {"MIL"},
    "Bolsa de Madrid": {"MCE"}, "Nasdaq Stockholm": {"STO"},
    "Nasdaq Copenhagen": {"CPH"}, "Nasdaq Helsinki": {"HEL"},
    "Oslo Bors": {"OSL"}, "Wiener Boerse": {"VIE"}, "Warsaw Stock Exchange": {"WSE"},
}
SUFFIXES_EUROPE = (".L", ".AS", ".PA", ".BR", ".LS", ".IR", ".DE", ".F", ".SW",
                   ".MI", ".MC", ".ST", ".CO", ".HE", ".OL", ".VI", ".WA")
ISIN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


# --------------------------------------------------------------- cache -------
def _cache(nom: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    return CACHE / nom


def _frais(chemin: Path, ttl: dt.timedelta) -> bool:
    if not chemin.exists():
        return False
    age = dt.datetime.now() - dt.datetime.fromtimestamp(chemin.stat().st_mtime)
    return age < ttl


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (projet academique Polaris)"
    return s


# ------------------------------------------------------------- univers -------
def lire_constituants(texte: str) -> pd.DataFrame:
    """Fichier DWS -> une ligne par action. Ecarte liquidites, futures et
    lignes sans ISIN valide (elles ne sont pas des actions de l'indice)."""
    df = pd.read_csv(io.StringIO(texte), sep=";", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "Constituent ISIN": "id", "Constituent Name": "nom",
        "Constituent Country": "pays", "Constituent Currency ISO Code": "devise",
        "Constituent Weighting": "poids_indice",
        "Constituent Main Exchange Name": "place",
        "Constituent Industry Classification Name": "secteur"})
    df["id"] = df["id"].str.strip()
    df = df[df["id"].str.match(ISIN, na=False)].copy()
    df["poids_indice"] = pd.to_numeric(df["poids_indice"], errors="coerce")
    df = df[df["poids_indice"] > 0]
    for c in ("nom", "pays", "devise", "place", "secteur"):
        df[c] = df[c].fillna("").str.strip()
    df["secteur"] = df["secteur"].replace({"unknown": np.nan, "": np.nan})
    # Un meme ISIN peut apparaitre deux fois (ligne de change, rebalancement) :
    # on additionne les poids et on garde une ligne.
    df = df.groupby("id", as_index=False).agg(
        {"nom": "first", "pays": "first", "devise": "first", "place": "first",
         "secteur": "first", "poids_indice": "sum"})
    return df.sort_values("poids_indice", ascending=False).reset_index(drop=True)


def _choisir_ticker(quotes: list[dict], place: str) -> str | None:
    actions = [q for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol")]
    voulues = PLACES_YAHOO.get(place, set())
    for q in actions:
        if q.get("exchange") in voulues:
            return q["symbol"]
    for q in actions:
        if q["symbol"].endswith(SUFFIXES_EUROPE):
            return q["symbol"]
    return actions[0]["symbol"] if actions else None


# Secteurs Yahoo -> industries ICB du fichier DWS, pour completer les titres
# que DWS classe "unknown" (Roche, Unilever...). Une seule nomenclature.
SECTEURS_YAHOO_ICB = {
    "Technology": "Technology", "Healthcare": "Health Care",
    "Financial Services": "Financials", "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples", "Industrials": "Industrials",
    "Basic Materials": "Basic Materials", "Energy": "Energy", "Utilities": "Utilities",
    "Real Estate": "Real Estate", "Communication Services": "Telecommunications",
}


def secteurs_yahoo(tickers: list[str]) -> dict[str, str | None]:
    """Secteur Yahoo converti en industrie ICB, avec cache permanent."""
    import yfinance as yf
    chemin = _cache("secteurs_yahoo.json")
    connus = json.loads(chemin.read_text()) if chemin.exists() else {}
    manquants = [t for t in tickers if t not in connus]

    def un(t):
        try:
            return t, SECTEURS_YAHOO_ICB.get((yf.Ticker(t).info or {}).get("sector"))
        except Exception:                               # noqa: BLE001
            return t, None
    if manquants:
        with ThreadPoolExecutor(max_workers=8) as ex:
            connus.update(dict(ex.map(un, manquants)))
        chemin.write_text(json.dumps(connus, indent=0))
    return {t: connus.get(t) for t in tickers}


def tickers_depuis_isin(lignes: pd.DataFrame, rafraichir: bool = False) -> dict[str, str | None]:
    """ISIN -> ticker Yahoo, avec cache permanent (la correspondance est stable)."""
    chemin = _cache("tickers.json")
    connus = {} if rafraichir or not chemin.exists() else json.loads(chemin.read_text())
    a_chercher = [(r.id, r.place) for r in lignes.itertuples() if r.id not in connus]
    s = _session()

    noms = dict(zip(lignes["id"], lignes["nom"]))

    def requete(q):
        for essai in range(3):
            try:
                r = s.get(URL_RECHERCHE_YAHOO, params={"q": q, "quotesCount": 10,
                                                        "newsCount": 0}, timeout=15)
                if r.status_code == 429:
                    time.sleep(2 * (essai + 1))
                    continue
                return r.json().get("quotes", [])
            except Exception:                           # noqa: BLE001
                time.sleep(1)
        return []

    def chercher(item):
        isin, place = item
        t = _choisir_ticker(requete(isin), place)
        if t is None:
            # Repli : recherche par nom, en ne gardant qu'une place europeenne.
            nom = re.sub(r"\b(SA|AG|PLC|NV|N|SE|ASA|AB|OYJ|SPA|S\.A\.|CLASS [A-Z]|PS PAR)\b", "",
                         noms.get(isin, ""), flags=re.I).strip()
            q = [x for x in requete(nom) if str(x.get("symbol", "")).endswith(SUFFIXES_EUROPE)]
            t = _choisir_ticker(q, place)
        return isin, t

    if a_chercher:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for isin, t in ex.map(chercher, a_chercher):
                connus[isin] = t
        chemin.write_text(json.dumps(connus, indent=0))
    return connus


def get_universe(rafraichir: bool = False) -> pd.DataFrame:
    """Univers de reference : constituants du STOXX Europe 600.

    Colonnes : id (ISIN), ticker (Yahoo), nom, pays, secteur, devise, place,
    poids_indice, eligible, motif_exclusion, source, collecte_le.
    Un titre n'est pas eligible s'il n'a pas de ticker Yahoo ou pas de secteur ;
    il reste visible avec son motif, il ne disparait pas en silence.
    """
    chemin = _cache("univers.pkl")
    if not rafraichir and _frais(chemin, TTL_UNIVERS):
        return pd.read_pickle(chemin)
    r = _session().get(URL_CONSTITUANTS, timeout=30)
    r.raise_for_status()
    u = lire_constituants(r.content.decode("utf-8-sig"))
    u["ticker"] = u["id"].map(tickers_depuis_isin(u))
    sans = u["secteur"].isna() & u["ticker"].notna()
    if sans.any():
        u.loc[sans, "secteur"] = u.loc[sans, "ticker"].map(secteurs_yahoo(u.loc[sans, "ticker"].tolist()))
    u["motif_exclusion"] = np.select(
        [u["ticker"].isna(), u["secteur"].isna()],
        ["ticker Yahoo introuvable (souvent une ligne de fidelite en double, "
         "un fonds monetaire ou un titre radie)", "secteur inconnu"], default="")
    u["eligible"] = u["motif_exclusion"] == ""
    u["source"] = SOURCE_CONSTITUANTS
    u["collecte_le"] = dt.date.today().isoformat()
    u = u[["id", "ticker", "nom", "pays", "secteur", "devise", "place",
           "poids_indice", "eligible", "motif_exclusion", "source", "collecte_le"]]
    u.to_pickle(chemin)
    return u


# ----------------------------------------------------------- fondamentaux ----
POSTES = {
    "ca": (["Total Revenue", "Operating Revenue"], "income"),
    "cout_ventes": (["Cost Of Revenue", "Reconciled Cost Of Revenue"], "income"),
    "marge_brute": (["Gross Profit"], "income"),
    "resultat_net": (["Net Income", "Net Income Common Stockholders"], "income"),
    "ebit": (["EBIT", "Operating Income"], "income"),
    "actif_total": (["Total Assets"], "balance"),
    "fonds_propres": (["Stockholders Equity", "Common Stock Equity"], "balance"),
    "dette_totale": (["Total Debt"], "balance"),
    "tresorerie": (["Cash And Cash Equivalents",
                    "Cash Cash Equivalents And Short Term Investments"], "balance"),
    "actions": (["Ordinary Shares Number", "Share Issued"], "balance"),
}


def _poste(df: pd.DataFrame, cles: list[str], col) -> float:
    for k in cles:
        if k in df.index:
            v = df.loc[k, col]
            if pd.notna(v):
                return float(v)
    return np.nan


def comptes_d_un_titre(ticker: str) -> tuple[list[dict], dict]:
    """Comptes annuels publies par Yahoo (jusqu'a 4 exercices) et devises."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    inc, bil = t.income_stmt, t.balance_sheet
    info = t.info or {}
    meta = {"ticker": ticker,
            "devise_comptes": info.get("financialCurrency"),
            "devise_cours": info.get("currency"),
            "nom_yahoo": info.get("longName") or info.get("shortName"),
            # Nombre d'actions retenu par Yahoo pour sa capitalisation, toutes
            # categories en equivalent de la ligne cotee (Lindt : 1 nominative
            # = 10 bons de participation). Sert a corriger le bilan.
            "actions_yahoo": info.get("impliedSharesOutstanding") or info.get("sharesOutstanding"),
            "capitalisation_yahoo": info.get("marketCap"),
            "secteur_yahoo": info.get("sector")}
    lignes = []
    exercices = sorted(set(list(getattr(inc, "columns", [])) + list(getattr(bil, "columns", []))),
                       reverse=True)
    for col in exercices:
        l = {"ticker": ticker, "fin_exercice": pd.Timestamp(col).date().isoformat()}
        for nom, (cles, etat) in POSTES.items():
            src = inc if etat == "income" else bil
            l[nom] = _poste(src, cles, col) if src is not None and col in src.columns else np.nan
        lignes.append(l)
    return lignes, meta


def get_fundamentals(tickers: list[str], rafraichir: bool = False,
                     progression=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Comptes annuels (une ligne par titre et exercice) et devises par titre.

    Les montants restent en devise de publication ; la conversion en euros se
    fait au calcul des facteurs. `progression(fait, total)` sert a l'affichage.
    """
    ch_c, ch_m = _cache("comptes.pkl"), _cache("meta.pkl")
    if not rafraichir and _frais(ch_c, TTL_FONDAMENTAUX) and ch_m.exists():
        comptes, meta = pd.read_pickle(ch_c), pd.read_pickle(ch_m)
        # Un titre reste a collecter tant qu'il n'a rien rendu : un echec
        # passager de Yahoo ne doit pas etre garde comme une absence de comptes.
        complets = set(meta.loc[meta.get("complet", pd.Series(True, index=meta.index)).fillna(False)
                                .astype(bool), "ticker"])
        # Mais un titre deja retente aujourd'hui sans succes attend demain :
        # quand Yahoo limite le debit, le retenter a chaque lancement ajoutait
        # une minute d'attente sans rien rapporter.
        essayes_aujourdhui = set(meta.loc[meta.get("collecte_le", pd.Series(dtype=str))
                                          .eq(dt.date.today().isoformat()), "ticker"])
        manquants = sorted(set(tickers) - complets - essayes_aujourdhui)
    else:
        comptes, meta, manquants = pd.DataFrame(), pd.DataFrame(), list(tickers)
    if manquants:
        resultats, fait = {}, 0
        limite = [None]          # heure limite du passage en cours (None : aucune)

        def un(t):
            err = ""
            for essai in range(3):
                if limite[0] is not None and time.monotonic() > limite[0]:
                    return t, [], {"ticker": t, "erreur": REPORTE}
                try:
                    l, m = comptes_d_un_titre(t)
                    if l:
                        return t, l, m
                    err = "aucun etat financier renvoye"
                except Exception as e:                  # noqa: BLE001
                    err = str(e)
                time.sleep(2 * (essai + 1))
            return t, [], {"ticker": t, "erreur": err}

        # Premier passage en parallele, puis un second, lent, pour les echecs :
        # Yahoo limite le debit (erreur 401 "Invalid Crumb", 429). Le second
        # passage est borne dans le temps : quand Yahoo refuse beaucoup de
        # titres, il durait plus de dix minutes et bloquait le premier
        # affichage. Les titres non tentes sont reportes au chargement suivant.
        for passe, (workers, pause) in enumerate(((8, 0), (2, 15))):
            reste = [t for t in manquants if not resultats.get(t, ([], {}))[0]]
            if not reste:
                break
            time.sleep(pause)
            limite[0] = time.monotonic() + DUREE_MAX_SECOND_PASSAGE if passe == 1 else None
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for t, l, m in ex.map(un, reste):
                    resultats[t] = (l, m)
                    if passe == 0:
                        fait += 1
                        if progression:
                            progression(fait, len(manquants))
        # Un titre reporte n'a pas ete retente : on ne le note pas comme
        # « essaye aujourd'hui », pour qu'il soit repris au prochain chargement.
        resultats = {t: (l, m) for t, (l, m) in resultats.items() if m.get("erreur") != REPORTE}
        lignes = [x for l, _ in resultats.values() for x in l]
        neuf_c = pd.DataFrame(lignes)
        neuf_m = pd.DataFrame([dict(m, complet=bool(l)) for l, m in resultats.values()])
        neuf_m["collecte_le"] = dt.date.today().isoformat()
        if len(comptes) and len(neuf_c):
            comptes = comptes[~comptes["ticker"].isin(neuf_c["ticker"])]
        comptes = pd.concat([comptes, neuf_c], ignore_index=True)
        meta = pd.concat([meta, neuf_m], ignore_index=True).drop_duplicates("ticker", keep="last")
        comptes.to_pickle(ch_c)
        meta.to_pickle(ch_m)
    return (comptes[comptes["ticker"].isin(tickers)].reset_index(drop=True) if len(comptes) else comptes,
            meta[meta["ticker"].isin(tickers)].reset_index(drop=True))


# ---------------------------------------------------------------- cours ------
def get_prices(tickers: list[str], debut: str = "2021-01-01",
               rafraichir: bool = False) -> pd.DataFrame:
    """Clôtures non ajustées : reprise de collecte par lots, sans cache vide.

    Une erreur Yahoo sur un lot ne détruit jamais les prix déjà récupérés.
    Les tickers sans cours valides restent à collecter lors du prochain essai.
    """
    import os
    import yfinance as yf

    demandes = list(dict.fromkeys(t for t in tickers if isinstance(t, str) and t))
    chemin = _cache("cours.pkl")
    cours = pd.DataFrame()
    if chemin.exists():
        try:
            ancien = pd.read_pickle(chemin)
            if isinstance(ancien, pd.DataFrame):
                cours = ancien.copy()
                cours.index = pd.DatetimeIndex(pd.to_datetime(cours.index)).tz_localize(None)
                cours = cours.sort_index()
                cours = cours.loc[~cours.index.duplicated(keep="last")]
                cours = cours.apply(pd.to_numeric, errors="coerce")
                cours = cours.where(cours > 0)
                cours = cours.dropna(axis=1, how="all")
        except (EOFError, OSError, ValueError, ImportError, AttributeError) as exc:
            print(f"[Polaris] Cache des cours illisible : {exc}. Nouveau téléchargement.")

    # Sur une demande normale, un cours valide de moins de 12 h suffit.
    if not rafraichir and _frais(chemin, TTL_COURS) and all(
        t in cours and cours[t].notna().any() for t in demandes
    ):
        return cours.reindex(columns=demandes)

    # Réutiliser les colonnes déjà présentes plutôt que de recharger 600 titres.
    # Un rafraîchissement explicite permet de retenter les titres manquants,
    # et actualise les cours si le cache est devenu ancien.
    if not rafraichir and _frais(chemin, TTL_COURS):
        manquants = [t for t in demandes if t not in cours or not cours[t].notna().any()]
    else:
        manquants = demandes

    def sauvegarder():
        if cours.empty or not cours.notna().any().any():
            return
        temporaire = chemin.with_name(chemin.name + ".tmp")
        try:
            cours.to_pickle(temporaire)
            os.replace(temporaire, chemin)
        finally:
            if temporaire.exists():
                temporaire.unlink()

    echecs_consecutifs = 0
    taille_lot = 25
    for i in range(0, len(manquants), taille_lot):
        lot = manquants[i:i + taille_lot]
        try:
            brut = yf.download(
                lot, start=debut, auto_adjust=False, progress=False,
                threads=False, group_by="column", timeout=20,
            )
            if brut is None or brut.empty or "Close" not in brut:
                raise ValueError("aucune clôture renvoyée")
            fermeture = brut["Close"]
            if isinstance(fermeture, pd.Series):
                fermeture = fermeture.to_frame(name=lot[0])
            elif not isinstance(fermeture, pd.DataFrame):
                raise ValueError("format de clôtures inattendu")
            if len(lot) == 1 and len(fermeture.columns) == 1:
                fermeture.columns = lot
            fermeture.index = pd.DatetimeIndex(pd.to_datetime(fermeture.index)).tz_localize(None)
            fermeture = fermeture.apply(pd.to_numeric, errors="coerce")
            fermeture = fermeture.where(fermeture > 0)
            fermeture = fermeture.dropna(axis=1, how="all")
            succes = [t for t in lot if t in fermeture.columns]
            if not succes:
                raise ValueError("aucun des titres du lot n'a de cours valide")
            cours = cours.reindex(cours.index.union(fermeture.index))
            for ticker in succes:
                # Met à jour seulement les valeurs réellement reçues.
                nouveau = fermeture[ticker].dropna()
                cours.loc[nouveau.index, ticker] = nouveau.to_numpy()
            cours = cours.sort_index()
            sauvegarder()  # checkpoint après chaque lot : reprise possible
            echecs_consecutifs = 0
            if len(succes) < len(lot):
                print(f"[Polaris] {len(succes)}/{len(lot)} cours valides dans le lot {i // taille_lot + 1}.")
        except (Exception, KeyboardInterrupt) as exc:
            if isinstance(exc, KeyboardInterrupt):
                sauvegarder()
                raise
            echecs_consecutifs += 1
            print(f"[Polaris] Lot de cours non récupéré ({len(lot)} titres) : {exc}")
            if echecs_consecutifs >= 2:
                print("[Polaris] Collecte interrompue après deux lots en échec. Cours déjà reçus conservés.")
                break
        if i + taille_lot < len(manquants):
            time.sleep(2)  # ralentir la sollicitation de Yahoo

    n_valides = sum(t in cours and cours[t].notna().any() for t in demandes)
    if demandes and n_valides == 0:
        raise RuntimeError(
            "Yahoo n'a fourni aucun cours exploitable. Les données partielles "
            "ne seront pas enregistrées comme une collecte réussie. "
            "Erreurs 401/429 possibles : ne pas relancer en boucle."
        )
    if demandes and n_valides < len(demandes) * 0.8:
        raise RuntimeError(
            f"Cours incomplets : {n_valides}/{len(demandes)} titres disponibles. "
            "Les lots déjà reçus sont sauvegardés, mais la table GARP "
            "n'est pas fiable tant que Yahoo bloque les requêtes."
        )
    return cours.reindex(columns=demandes)


def get_fx(devises: set[str], debut: str = "2021-01-01") -> pd.DataFrame:
    """Unites de devise pour 1 euro, quotidien (EURGBP=X, ...)."""
    import yfinance as yf
    devises = sorted({d for d in devises if d and d not in ("EUR",)})
    chemin = _cache("fx.pkl")
    if _frais(chemin, TTL_COURS):
        fx = pd.read_pickle(chemin)
        if set(devises) <= set(fx.columns):
            return fx
    paires = [f"EUR{d}=X" for d in devises]
    data = yf.download(paires, start=debut, progress=False, auto_adjust=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(paires[0])
    fx = data.rename(columns={f"EUR{d}=X": d for d in devises})
    fx.index = pd.to_datetime(fx.index).tz_localize(None)
    fx["EUR"] = 1.0
    fx = fx.sort_index().ffill()
    fx.to_pickle(chemin)
    return fx


def get_benchmark_prices(debut: str = "2021-01-01") -> pd.Series:
    """Cours de l'ETF de reference (capitalisant, dividendes reinvestis)."""
    import yfinance as yf
    h = yf.download(BENCHMARK["ticker"], start=debut, progress=False, auto_adjust=True)["Close"]
    if isinstance(h, pd.DataFrame):
        h = h.iloc[:, 0]
    h.index = pd.to_datetime(h.index).tz_localize(None)
    return h.dropna()
