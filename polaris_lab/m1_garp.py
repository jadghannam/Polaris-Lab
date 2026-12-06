# -*- coding: utf-8 -*-
"""
Membre 1 - facteurs et score GARP (qualite / valorisation).

  Qualite       = marge brute / actif total          (Novy-Marx, 2013)
  Valorisation  = fonds propres / capitalisation     (book-to-market)
  Score         = 50 % rang qualite + 50 % rang valorisation, en centiles (0-1,
                  1 = meilleur)

Precision imposee par le cahier des charges : "GARP" est ici le nom de la
strategie qualite/valorisation. Le modele ne mesure pas la croissance future.

Conventions de classement (comparees dans comparer_conventions) :
  - "mixte" (retenue) : qualite = centile du GP/A diminue de la mediane de son
    secteur, valorisation = centile global du B/M. L'intensite capitalistique
    varie fortement d'un secteur a l'autre (une banque, un editeur de logiciels),
    le GP/A brut classerait donc des secteurs plutot que des societes ; le B/M,
    lui, reste compare globalement pour garder un vrai pari de valorisation.
    C'est la convention du fonds Polaris depuis septembre 2026.
  - "global" : centiles bruts sur tout l'univers ;
  - "sectoriel" : centiles calcules a l'interieur de chaque secteur.

Regles fixes d'exclusion (le titre reste visible avec son motif) :
  - secteur financier : la marge brute n'a pas de sens pour une banque ou un
    assureur (Novy-Marx les exclut aussi) ;
  - donnee manquante pour le facteur ; fonds propres nuls ou negatifs ;
  - comptes de plus de 18 mois a la date de calcul ;
  - B/M hors de [0,01 ; 3] : symptome d'un cours ou de comptes dans la mauvaise
    unite (Compass Group, InterContinental et Metlen sur Londres, nov. 2026).

Les filtres secteur / pays de l'utilisateur ne recalculent rien : ils
selectionnent des lignes d'un classement calcule sur l'univers complet.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import m1_data as data

POIDS_QUALITE = 0.5
POIDS_VALORISATION = 0.5
CONVENTION = "mixte"
CONVENTIONS = ("mixte", "global", "sectoriel")
SECTEURS_FINANCIERS = {"Financials", "Banks", "Insurance", "Financial Services",
                       "Real Estate"}
BM_PLAUSIBLE = (0.01, 3.0)
DELAI_PUBLICATION = pd.Timedelta(days=120)   # comptes annuels utilisables 4 mois
                                             # apres la cloture de l'exercice
AGE_MAX_COMPTES = pd.Timedelta(days=548)     # 18 mois
SOUS_UNITES = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ZAc": ("ZAR", 100.0),
               "ILA": ("ILS", 100.0)}


# ------------------------------------------------------------ outils ---------
def centile(serie: pd.Series) -> pd.Series:
    """Rang en centile, 1 = valeur la plus haute. NaN reste NaN."""
    if serie.notna().sum() < 2:
        return pd.Series(np.nan, index=serie.index)
    return serie.rank(pct=True, method="average", na_option="keep")


def centile_par_groupe(serie: pd.Series, groupes: pd.Series) -> pd.Series:
    """Centile a l'interieur de chaque groupe. Un titre seul dans son groupe
    n'a pas de pair a qui se comparer : il recoit le rang neutre 0,5 plutot
    que de disparaitre du classement."""
    def f(s):
        return s.where(s.isna(), 0.5) if s.notna().sum() == 1 else centile(s)
    return serie.groupby(groupes).transform(f)


def unite_de_cours(devise: str | None) -> tuple[str, float]:
    """'GBp' -> ('GBP', 100) : Londres cote en pence."""
    if not devise:
        return "EUR", 1.0
    return SOUS_UNITES.get(devise, (devise.upper(), 1.0))


def _taux(fx: pd.DataFrame, devise: str, date: pd.Timestamp) -> float:
    if devise == "EUR":
        return 1.0
    if devise not in fx.columns:
        return np.nan
    s = fx[devise].loc[:date].dropna()
    return float(s.iloc[-1]) if len(s) else np.nan


def _dernier_cours(cours: pd.DataFrame, ticker: str, date: pd.Timestamp) -> tuple[float, str | None]:
    if ticker not in cours.columns:
        return np.nan, None
    s = cours[ticker].loc[:date].dropna()
    if not len(s):
        return np.nan, None
    return float(s.iloc[-1]), s.index[-1].date().isoformat()


# ------------------------------------------------------ table des facteurs ---
def calculer_facteurs(univers: pd.DataFrame, comptes: pd.DataFrame, meta: pd.DataFrame,
                      cours: pd.DataFrame, fx: pd.DataFrame, as_of,
                      convention: str = CONVENTION) -> pd.DataFrame:
    """Coeur du calcul, sans reseau : testable avec des donnees fictives.

    Pour chaque titre : le dernier exercice publie a la date `as_of` (cloture
    + 120 jours <= as_of), le dernier cours connu a cette date, la conversion
    en euros, les deux facteurs, les regles d'exclusion, puis les rangs et le
    score sur l'univers eligible complet.
    """
    if convention not in CONVENTIONS:
        raise ValueError(f"convention inconnue : {convention}")
    as_of = pd.Timestamp(as_of)
    m = meta.set_index("ticker") if len(meta) else pd.DataFrame()
    c = comptes.copy()
    if len(c):
        c["fin_exercice"] = pd.to_datetime(c["fin_exercice"])
        # Actions du bilan le plus recent, pour le controle des categories.
        actions_bilan = (c.sort_values("fin_exercice").dropna(subset=["actions"])
                         .groupby("ticker")["actions"].last())
        c = c[c["fin_exercice"] + DELAI_PUBLICATION <= as_of]
        c = c.sort_values("fin_exercice").groupby("ticker").tail(1).set_index("ticker")

    lignes = []
    for u in univers.itertuples():
        l = {"date": as_of.date().isoformat(), "id": u.id, "ticker": u.ticker,
             "nom": u.nom, "pays": u.pays, "secteur": u.secteur,
             "poids_indice": u.poids_indice}
        motifs = [] if u.eligible else [u.motif_exclusion]
        cp = c.loc[u.ticker] if (len(c) and u.ticker in c.index) else None
        mt = m.loc[u.ticker] if (len(m) and u.ticker in m.index) else None
        dev_comptes = (mt["devise_comptes"] if mt is not None and pd.notna(mt.get("devise_comptes")) else None)
        dev_cours, diviseur = unite_de_cours(mt["devise_cours"] if mt is not None
                                             and pd.notna(mt.get("devise_cours")) else u.devise)
        prix, date_prix = _dernier_cours(cours, u.ticker, as_of) if pd.notna(u.ticker) else (np.nan, None)
        prix = prix / diviseur
        l.update(devise_cours=dev_cours, devise_comptes=dev_comptes, date_cours=date_prix)

        if cp is None:
            motifs.append("aucun exercice publie a cette date")
            l["fin_exercice"] = None
        else:
            l["fin_exercice"] = cp["fin_exercice"].date().isoformat()
            if as_of - cp["fin_exercice"] > AGE_MAX_COMPTES:
                motifs.append("comptes de plus de 18 mois")
            tx_c = _taux(fx, dev_comptes or dev_cours, as_of)
            tx_p = _taux(fx, dev_cours, as_of)
            mb = cp["marge_brute"]
            if pd.isna(mb) and pd.notna(cp["ca"]) and pd.notna(cp["cout_ventes"]):
                mb = cp["ca"] - cp["cout_ventes"]
            l.update(
                ca_eur=cp["ca"] / tx_c, marge_brute_eur=mb / tx_c,
                actif_total_eur=cp["actif_total"] / tx_c,
                fonds_propres_eur=cp["fonds_propres"] / tx_c,
                resultat_net_eur=cp["resultat_net"] / tx_c, ebit_eur=cp["ebit"] / tx_c,
                dette_totale_eur=cp["dette_totale"] / tx_c,
                tresorerie_eur=cp["tresorerie"] / tx_c, actions=cp["actions"],
                cours_eur=prix / tx_p)
            # Plusieurs categories d'actions (Lindt, Schindler...) : le bilan
            # compte une categorie, le cours en est une autre. Si le nombre
            # d'actions de Yahoo s'ecarte de plus de 50 % de celui du bilan, on
            # applique ce rapport ; sinon on garde le bilan, date de l'exercice.
            actions = cp["actions"]
            ay = mt.get("actions_yahoo") if mt is not None else np.nan
            ab = actions_bilan.get(u.ticker, np.nan) if len(comptes) else np.nan
            l["actions_corrigees"] = False
            if pd.notna(ay) and pd.notna(ab) and ab > 0 and not (0.67 <= ay / ab <= 1.5):
                actions = actions * ay / ab
                l["actions_corrigees"] = True
            l["actions"] = actions
            l["capitalisation_eur"] = l["cours_eur"] * actions
        lignes.append((l, motifs))

    rows = []
    for l, motifs in lignes:
        mb, actif = l.get("marge_brute_eur", np.nan), l.get("actif_total_eur", np.nan)
        fp, cap = l.get("fonds_propres_eur", np.nan), l.get("capitalisation_eur", np.nan)
        if l["secteur"] in SECTEURS_FINANCIERS:
            motifs.append("secteur financier : marge brute non comparable")
        if l.get("actions_corrigees"):
            motifs_info = "nombre d'actions corrige (plusieurs categories d'actions)"
            l["note_donnees"] = motifs_info
        if l.get("fin_exercice"):
            if pd.isna(mb):
                motifs.append("marge brute absente")
            if pd.isna(actif) or actif <= 0:
                motifs.append("actif total absent")
            if pd.isna(cap) or cap <= 0:
                motifs.append("capitalisation incalculable (cours, actions ou change)")
            if pd.notna(fp) and fp <= 0:
                motifs.append("fonds propres nuls ou negatifs")
            elif pd.isna(fp):
                motifs.append("fonds propres absents")
        l["gpa"] = mb / actif if pd.notna(mb) and pd.notna(actif) and actif > 0 else np.nan
        l["bm"] = fp / cap if pd.notna(fp) and pd.notna(cap) and cap > 0 and fp > 0 else np.nan
        if pd.notna(l["bm"]) and not (BM_PLAUSIBLE[0] <= l["bm"] <= BM_PLAUSIBLE[1]):
            motifs.append(f"book-to-market implausible ({l['bm']:.3g}) : unite de cours ou de comptes ?")
        l["exclu"] = bool(motifs)
        l["motifs"] = " ; ".join(dict.fromkeys(m for m in motifs if m))
        rows.append(l)
    df = pd.DataFrame(rows)
    return classer(df, convention)


def classer(df: pd.DataFrame, convention: str = CONVENTION) -> pd.DataFrame:
    """Rangs et score sur les titres non exclus. Les exclus gardent NaN."""
    df = df.copy()
    ok = ~df["exclu"]
    gpa, bm = df["gpa"].where(ok), df["bm"].where(ok)
    df["mediane_secteur_gpa"] = gpa.groupby(df["secteur"]).transform("median")
    df["gpa_ajuste"] = gpa - df["mediane_secteur_gpa"]
    df["rang_qualite_global"] = centile(gpa)
    df["rang_valorisation_global"] = centile(bm)
    df["rang_qualite_secteur"] = centile_par_groupe(gpa, df["secteur"])
    df["rang_valorisation_secteur"] = centile_par_groupe(bm, df["secteur"])
    df["rang_qualite_ajuste"] = centile(df["gpa_ajuste"])
    q, v = {
        "mixte": ("rang_qualite_ajuste", "rang_valorisation_global"),
        "global": ("rang_qualite_global", "rang_valorisation_global"),
        "sectoriel": ("rang_qualite_secteur", "rang_valorisation_secteur"),
    }[convention]
    df["rang_qualite"], df["rang_valorisation"] = df[q], df[v]
    df["score"] = POIDS_QUALITE * df["rang_qualite"] + POIDS_VALORISATION * df["rang_valorisation"]
    df["convention"] = convention
    df["rang"] = df["score"].rank(ascending=False, method="min")
    return df.sort_values(["rang", "nom"], na_position="last").reset_index(drop=True)


# --------------------------------------------------- contrat du membre 1 -----
def _donnees(rafraichir: bool = False, progression=None, limite: int | None = None):
    u = data.get_universe(rafraichir)
    if limite:
        u = u.head(limite)
    tickers = u.loc[u["ticker"].notna(), "ticker"].tolist()
    comptes, meta = data.get_fundamentals(tickers, rafraichir, progression)
    cours = data.get_prices(tickers, rafraichir=rafraichir)
    devises = set(meta.get("devise_comptes", pd.Series(dtype=str)).dropna()) | \
        {unite_de_cours(d)[0] for d in meta.get("devise_cours", pd.Series(dtype=str)).dropna()} | \
        set(u["devise"].dropna())
    fx = data.get_fx(devises)
    return u, comptes, meta, cours, fx


def get_factor_table(as_of=None, convention: str = CONVENTION, rafraichir: bool = False,
                     progression=None, limite: int | None = None) -> pd.DataFrame:
    """Table des facteurs a une date : facteurs bruts, rangs, score, motifs
    d'exclusion, dates des comptes et des cours (contrat du membre 1)."""
    as_of = pd.Timestamp(as_of or dt.date.today())
    u, comptes, meta, cours, fx = _donnees(rafraichir, progression, limite)
    t = calculer_facteurs(u, comptes, meta, cours, fx, as_of, convention)
    t["source"] = "Yahoo Finance (yfinance) ; univers " + data.SOURCE_CONSTITUANTS
    t["collecte_le"] = meta["collecte_le"].max() if "collecte_le" in meta else None
    return t


def filtrer(table: pd.DataFrame, secteurs=None, pays=None) -> pd.DataFrame:
    """Selectionne des lignes sans rien recalculer : les scores de reference,
    calcules sur l'univers complet, ne changent pas avec les filtres."""
    m = pd.Series(True, index=table.index)
    if secteurs:
        m &= table["secteur"].isin(secteurs)
    if pays:
        m &= table["pays"].isin(pays)
    return table[m]


def couverture(table: pd.DataFrame) -> dict:
    n = len(table)
    return {"titres": n,
            "avec_comptes": int(table["fin_exercice"].notna().sum()),
            "avec_gpa": int(table["gpa"].notna().sum()),
            "avec_bm": int(table["bm"].notna().sum()),
            "classes": int(table["score"].notna().sum()),
            "exclus": int(table["exclu"].sum())}


def expliquer_score(table: pd.DataFrame, ticker: str) -> list[str]:
    """Le calcul d'un titre, etape par etape (critere d'acceptation)."""
    r = table.loc[table["ticker"] == ticker]
    if r.empty:
        return [f"{ticker} absent de la table"]
    r = r.iloc[0]
    e = [f"{r['nom']} ({ticker}) : comptes clos le {r.get('fin_exercice')}, cours du {r.get('date_cours')}"]
    if r["exclu"]:
        return e + [f"Exclu du classement : {r['motifs']}"]
    e += [
        f"Qualité : marge brute {r['marge_brute_eur']/1e6:,.0f} M EUR / actif {r['actif_total_eur']/1e6:,.0f} M EUR = GP/A {r['gpa']:.4f}",
        f"Médiane GP/A du secteur {r['secteur']} : {r['mediane_secteur_gpa']:.4f}, d'où un GP/A ajusté de {r['gpa_ajuste']:+.4f}",
        f"Valorisation : fonds propres {r['fonds_propres_eur']/1e6:,.0f} M EUR / capitalisation {r['capitalisation_eur']/1e6:,.0f} M EUR = B/M {r['bm']:.4f}",
        f"Méthode {r['convention']} : rang qualité {r['rang_qualite']:.3f}, rang valorisation {r['rang_valorisation']:.3f}",
        f"Score = {POIDS_QUALITE:.0%} × {r['rang_qualite']:.3f} + {POIDS_VALORISATION:.0%} × {r['rang_valorisation']:.3f} = {r['score']:.4f} (rang {int(r['rang'])})",
    ]
    return e


def comparer_conventions(table_brute: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    """Les trois conventions sur les memes donnees : correlation de rang avec
    la convention retenue et recouvrement du top n."""
    # Alignement sur l'ISIN (id), unique : plusieurs titres peuvent n'avoir
    # aucun ticker Yahoo, et des tickers vides en double font echouer reindex.
    ref = classer(table_brute, CONVENTION)
    top_ref = set(ref.nsmallest(n, "rang")["id"])
    lignes = []
    for c in CONVENTIONS:
        t = classer(table_brute, c)
        # Spearman = correlation de Pearson des rangs. Calculee ainsi pour ne
        # pas dependre de scipy, que pandas exige pour method="spearman".
        a = ref.set_index("id")["score"]
        b = t.set_index("id")["score"].reindex(a.index)
        ok = a.notna() & b.notna()
        s = a[ok].rank().corr(b[ok].rank())
        top = set(t.nsmallest(n, "rang")["id"])
        lignes.append({"convention": c, "spearman_vs_retenue": s,
                       f"top{n}_communs": len(top & top_ref)})
    return pd.DataFrame(lignes)


RATIOS = {
    "gpa": "Marge brute / actif (GP/A)", "bm": "Book-to-market",
    "marge_brute_pct": "Marge brute / CA", "roa": "Resultat net / actif (ROA)",
    "roe": "Resultat net / fonds propres (ROE)", "pb": "Cours / valeur comptable (P/B)",
    "marge_ebit": "EBIT / CA", "dette_nette_fp": "Dette nette / fonds propres",
}


def ajouter_ratios(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    div = lambda a, b: np.where((b > 0) & pd.notna(a) & pd.notna(b), a / b, np.nan)  # noqa: E731
    t["marge_brute_pct"] = div(t["marge_brute_eur"], t["ca_eur"])
    t["roa"] = div(t["resultat_net_eur"], t["actif_total_eur"])
    t["roe"] = div(t["resultat_net_eur"], t["fonds_propres_eur"])
    t["pb"] = div(t["capitalisation_eur"], t["fonds_propres_eur"])
    t["marge_ebit"] = div(t["ebit_eur"], t["ca_eur"])
    t["dette_nette_fp"] = div(t["dette_totale_eur"] - t["tresorerie_eur"].fillna(0), t["fonds_propres_eur"])
    return t


def get_company_profile(identifiant: str, table: pd.DataFrame) -> dict:
    """Fiche entreprise : identite, ratios, comparaison aux pairs du secteur,
    provenance des donnees. `identifiant` = ISIN ou ticker."""
    t = ajouter_ratios(table)
    r = t[(t["id"] == identifiant) | (t["ticker"] == identifiant)]
    if r.empty:
        raise KeyError(identifiant)
    r = r.iloc[0]
    pairs = t[(t["secteur"] == r["secteur"]) & (t["id"] != r["id"])]
    comp = []
    for k, lib in RATIOS.items():
        v = r.get(k)
        p = pairs[k].dropna()
        comp.append({"ratio": lib, "cle": k, "titre": v,
                     "mediane_pairs": float(p.median()) if len(p) else np.nan,
                     "centile_dans_secteur": float((p < v).mean()) if len(p) and pd.notna(v) else np.nan,
                     "nb_pairs": int(len(p))})
    return {
        "identite": {k: r.get(k) for k in ("id", "ticker", "nom", "pays", "secteur",
                                           "devise_cours", "devise_comptes", "poids_indice")},
        "score": {k: r.get(k) for k in ("rang", "score", "rang_qualite", "rang_valorisation",
                                        "gpa", "gpa_ajuste", "bm", "exclu", "motifs", "convention")},
        "montants_eur": {k: r.get(k) for k in ("ca_eur", "marge_brute_eur", "resultat_net_eur",
                                               "actif_total_eur", "fonds_propres_eur",
                                               "capitalisation_eur", "dette_totale_eur", "tresorerie_eur")},
        "comparaison": pd.DataFrame(comp),
        "pairs": pairs.sort_values("rang")[["ticker", "nom", "pays", "rang", "score", "gpa", "bm",
                                            "roe", "marge_brute_pct", "capitalisation_eur"]],
        "provenance": {"comptes": f"Yahoo Finance, exercice clos le {r.get('fin_exercice')}",
                       "cours": f"Yahoo Finance, cloture du {r.get('date_cours')}",
                       "univers": data.SOURCE_CONSTITUANTS,
                       "collecte_le": r.get("collecte_le")},
    }


# ------------------------------------------------------------ historique -----
AVERTISSEMENT_HISTORIQUE = (
    "Facteurs historiques NON point-in-time : univers d'aujourd'hui (biais du "
    "survivant), comptes tels que Yahoo les sert aujourd'hui (retraitements "
    "possibles), date de publication supposee a cloture + 120 jours, au plus "
    "4 exercices disponibles. A ne pas presenter comme un backtest GARP valide.")


def get_historical_factors(dates, convention: str = CONVENTION, limite: int | None = None) -> pd.DataFrame:
    """Facteurs recalcules a des dates passees, avec les seules informations
    datees avant chaque date (exercice publie, cours de cloture). Les limites
    sont dans AVERTISSEMENT_HISTORIQUE et dans la colonne `point_in_time`."""
    u, comptes, meta, cours, fx = _donnees(limite=limite)
    sorties = []
    for d in dates:
        t = calculer_facteurs(u, comptes, meta, cours, fx, d, convention)
        sorties.append(t)
    out = pd.concat(sorties, ignore_index=True) if sorties else pd.DataFrame()
    out["point_in_time"] = False
    out["avertissement"] = AVERTISSEMENT_HISTORIQUE
    return out


def faisabilite_historique(dates, limite: int | None = None) -> pd.DataFrame:
    """Avis de faisabilite pour le membre 4 : part de l'univers classable a
    chaque date passee."""
    h = get_historical_factors(dates, limite=limite)
    return h.groupby("date").agg(titres=("ticker", "size"),
                                 classes=("score", lambda s: int(s.notna().sum())),
                                 sans_comptes=("fin_exercice", lambda s: int(s.isna().sum()))
                                 ).assign(part_classee=lambda x: x["classes"] / x["titres"]).reset_index()
