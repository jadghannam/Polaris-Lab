# POLARIS — Equity Research & Portfolio Construction Lab

Projet Python · M2 222 Asset Management · Université Paris-Dauphine–PSL

Application Streamlit de sélection factorielle d'actions européennes, d'analyse
macroéconomique, de construction de portefeuille et de backtesting. Aucun agent
IA n'est intégré à l'application.

## Lancer l'application

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Aucun fichier de données n'est nécessaire : tout est téléchargé au premier
lancement (3 à 5 minutes pour les 600 titres), puis gardé dans `.cache/`
(non versionné) pendant 7 jours pour les comptes et 12 heures pour les cours.
Le bouton « Rafraîchir les données » de la barre latérale force une nouvelle
collecte.

Tests (sans réseau) :

```bash
python -m pytest -q
```

## Pages et responsables

| Page | Responsable | Code |
|---|---|---|
| Stock Screener | Membre 1 | `polaris_lab/m1_data.py`, `polaris_lab/m1_garp.py` |
| Company Analysis | Membre 1 | idem |
| Macro Dashboard | Membre 2 | à intégrer |
| Portfolio & Risk | Membre 3 | à intégrer |
| Backtesting | Membre 4 | à intégrer |

Règle commune : les calculs ne dépendent pas de Streamlit. `app.py` affiche des
objets produits par les fonctions des modules.

## Membre 1 — Data, GARP & Company Analysis

### Univers et benchmark

- **Univers** : constituants du STOXX Europe 600, lus dans le fichier public
  des positions du fonds *Xtrackers Stoxx Europe 600 UCITS ETF 1C*
  (ISIN LU0328475792, DWS). Il donne l'ISIN (identifiant stable), le nom, le
  pays, la devise, la place principale, le secteur ICB (niveau industrie) et
  le poids dans l'indice.
- **Ticker Yahoo** : recherche par ISIN sur l'API publique de Yahoo Finance,
  en privilégiant la place principale ; repli sur une recherche par nom.
  Les lignes sans ticker sont des doublons de fidélité (Air Liquide, L'Oréal,
  Engie), un fonds monétaire ou un titre radié : elles restent visibles avec
  leur motif.
- **Secteurs manquants** chez DWS (Roche, Unilever…) : complétés par le secteur
  Yahoo, converti dans la même nomenclature ICB.
- **Benchmark** : le même ETF, `XSX6.DE`, capitalisant (dividendes réinvestis)
  et coté en euros.

### Données et nettoyage

Comptes annuels (Yahoo Finance via `yfinance`) : chiffre d'affaires, coût des
ventes, marge brute, résultat net, EBIT, actif total, fonds propres, dette,
trésorerie, nombre d'actions. Cours de clôture non ajustés (pour la
capitalisation), taux de change BCE via Yahoo.

- Tous les montants sont convertis en euros. La devise de publication des
  comptes et la devise de cotation sont lues pour chaque titre : Shell publie
  en dollars, Londres cote en pence (`GBp`, divisé par 100).
- Une ligne de cours sans clôture est ignorée (Yahoo en publie en soirée).
- Un exercice n'est utilisé qu'à partir de sa clôture + 120 jours (date de
  publication supposée) : pas de regard vers le futur.
- Chaque ligne porte ses dates (exercice, cours, collecte) et sa source.

### Score GARP

| Facteur | Définition |
|---|---|
| Qualité | marge brute / actif total (Novy-Marx, 2013) |
| Valorisation | fonds propres / capitalisation (book-to-market) |
| Score | 50 % rang qualité + 50 % rang valorisation, en centiles (1 = meilleur) |

« GARP » est ici le nom d'une stratégie qualité/valorisation : le modèle ne
mesure pas la croissance future.

**Exclusions, règle fixe** (le titre reste affiché avec son motif) : secteur
financier (marge brute non comparable pour une banque ou un assureur), donnée
manquante, fonds propres nuls ou négatifs, comptes de plus de 18 mois,
book-to-market hors de [0,01 ; 3] (symptôme d'une erreur d'unité de cours).

**Convention de classement retenue : « mixte »**. La qualité est le centile du
GP/A diminué de la médiane de son secteur ; la valorisation est le centile
global du B/M. L'intensité capitalistique varie fortement d'un secteur à
l'autre : sans ajustement, le GP/A classerait des secteurs plutôt que des
sociétés. Le B/M reste comparé globalement pour garder un vrai pari de
valorisation. Les conventions « global » et « sectoriel » sont calculées et
comparées dans l'écran (corrélation de Spearman, titres communs du top 30).

**Filtres** : les filtres secteur et pays sélectionnent des lignes d'un
classement calculé sur l'univers complet ; ils ne modifient jamais les scores.

### Contrat de sortie

| Fonction | Contenu | Pour |
|---|---|---|
| `m1_data.get_universe()` | id (ISIN), ticker, nom, pays, secteur, devise, place, poids, statut éligible, motif | 2, 3, 4 |
| `m1_garp.get_factor_table(as_of)` | date, facteurs bruts en euros, GP/A, B/M, rangs, score, motifs, dates des comptes et des cours | 3, 4 |
| `m1_garp.get_company_profile(id, table)` | identité, score, ratios, comparaison aux pairs, provenance | page 2 |
| `m1_garp.get_historical_factors(dates)` | facteurs recalculés à des dates passées, avec avertissement | 4 |
| `m1_garp.filtrer(table, secteurs, pays)` | sous-ensemble sans recalcul | 3 |
| `m1_garp.expliquer_score(table, ticker)` | calcul détaillé d'un titre | page 1 |
| `m1_data.get_prices(tickers)`, `get_benchmark_prices()` | clôtures quotidiennes | 3, 4 |

Exemple :

```python
from polaris_lab import m1_garp
t = m1_garp.get_factor_table()                    # aujourd'hui
top30 = m1_garp.filtrer(t, pays=["France"]).nsmallest(30, "rang")
print("\n".join(m1_garp.expliquer_score(t, "TTE.PA")))
```

### Backtest : avis de faisabilité pour le membre 4

Voir [`docs/membre1_faisabilite_backtest.md`](docs/membre1_faisabilite_backtest.md).

## Sources et limites

- Yahoo Finance n'a pas de conditions d'usage commercial ouvertes : usage
  strictement académique. Les comptes sont ceux que Yahoo sert aujourd'hui,
  éventuellement retraités.
- La composition de l'univers est celle d'aujourd'hui : un backtest dessus a
  un biais du survivant.
- Les financières (un cinquième de l'indice) sont exclues par construction.
