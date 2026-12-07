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
collecte. Si Yahoo Finance refuse des titres, un second essai plus lent est
limité à 90 secondes ; les titres restants sont repris au chargement suivant.

## Version en ligne

**https://polaris-lab.streamlit.app** (Streamlit Community Cloud, redéployée
automatiquement à chaque push sur `main`). Il suffit d'un navigateur : rien à
installer. Le cache des données est sur le serveur et commun à tous les
visiteurs ; seul le premier affichage après un redémarrage du serveur
(mise à jour, mise en veille) télécharge les données.

Pour que personne n'attende, un **robot de réveil** (GitHub Actions,
`.github/workflows/reveil.yml`) ouvre l'application comme un visiteur toutes
les 3 heures et 4 minutes après chaque push : il la sort de veille et charge
l'accueil, Diagnostic, Robustesse, Vue d'ensemble et Risque. Il ne modifie
rien. Lancement manuel : onglet **Actions** du dépôt → « Réveil de
l'application » → **Run workflow**. Le journal de chaque passage indique le
temps de chargement de chaque page.

Tests (sans réseau, 123 tests) :

```bash
python -m pytest -q tests polaris_module2/tests
```

Les scripts `test_backtest_3ans.py` et `test_macro_live.py`, à la racine,
interrogent les sources en direct : ce sont des contrôles manuels, pas des tests
automatiques.

## Pages et responsables

L'application s'ouvre sur un **Accueil** (chiffres clés et accès direct à
chaque fonction), puis les sections ci-dessous. Chaque fonction est une page qui tient
sur un écran ; la barre latérale vert foncé les liste toutes et se replie avec
la flèche en haut.

| Section | Pages | Responsable | Code | Documentation |
|---|---|---|---|---|
| Sélection | Classement GARP, Carte qualité / valorisation, Qualité des données, Méthode de classement | Membre 1 | `polaris_lab/m1_data.py`, `m1_garp.py`, `pages_m1.py` | ci-dessous |
| Analyse société | Fiche société, Comparaison aux pairs, Cours contre l'indice | Membre 1 | idem | ci-dessous |
| Macro | Diagnostic, Indicateurs, Scores sectoriels, Historique des scores, Robustesse, Méthodologie | Membre 2 | `polaris_module2/macro/macro_engine.py`, `macro_dashboard.py` | [`polaris_module2/docs/module2_macro.md`](polaris_module2/docs/module2_macro.md) |
| Portefeuilles | Mes portefeuilles | commun | `polaris_lab/portefeuilles.py`, `pages_portefeuilles.py` | ci-dessous |
| Portefeuille · *nom* | Vue d'ensemble, Expositions, Tilts macro, Risque, Méthodologie | Membre 3 | `polaris_lab/m3_portfolio.py`, `polaris_lab/m3_page.py` | [`docs/membre3_guide_backtest.md`](docs/membre3_guide_backtest.md) |
| Portefeuille · *nom* | Backtest | Membre 4 | `m4_backtest.py`, `polaris_lab/m4_page.py` | voir la page |

**Paramètres communs** : le bouton « Paramètres » en haut de chaque page ouvre
un seul panneau (secteurs, pays, nombre de titres, filtre et intensité macro,
plafonds, horizon de risque). Les réglages valent pour toutes les pages et sont
rappelés sous le titre ; le portefeuille et le backtest utilisent donc les
mêmes paramètres sans ressaisie (`polaris_lab/ui_commun.py`). Des raccourcis
relient les sections : une ligne du classement ouvre la fiche de la société,
« Créer un portefeuille avec ces filtres », « Tester cette stratégie sur le
passé ».

**Portefeuilles enregistrés** (`polaris_lab/pages_portefeuilles.py`) :

- **Mes portefeuilles** est le point d'entrée : une carte par portefeuille
  (paramètres, date, répartition sectorielle), « Ouvrir », et un menu « ⋯ »
  pour télécharger la composition, renommer ou supprimer (avec confirmation).
  Sans portefeuille, un guide en trois étapes propose d'en créer un.
- **Nouveau portefeuille** ouvre une fenêtre (nom, nombre de titres, macro,
  secteurs, pays) ; le portefeuille est construit puis enregistré aussitôt.
- La section suivante de la barre latérale porte le nom du portefeuille ouvert
  (« Portefeuille · *nom* ») : ses pages le recalculent avec les données du
  jour. Une liste en haut de chacune permet d'en changer sans quitter la page.
- La **Vue d'ensemble** signale un portefeuille non enregistré, des
  modifications non enregistrées (Enregistrer, Enregistrer sous, Annuler), ou
  les titres entrés et sortis depuis l'enregistrement (Mettre à jour).
- Stockage : dossier `portefeuilles/`, un fichier JSON par portefeuille
  (paramètres et composition du jour), non versionné : chacun garde les siens.

Les réglages survivent à la navigation : Streamlit réinitialise un widget de
même clé quand on change de page, donc les valeurs sont gardées hors des clés
de widgets et réécrites à chaque affichage (`ui_commun._widget`). Toute
nouvelle page qui ajoute un réglage partagé doit passer par cette fonction.

Le thème (palette claire de Polaris-Suivi, icônes, logo) est commun à toutes
les pages : `.streamlit/config.toml` et `polaris_lab/theme.py`.

Règle commune : les calculs ne dépendent pas de Streamlit. `app.py` affiche des
objets produits par les fonctions des modules.

### Sources macro (membre 2), à savoir

Depuis janvier 2026, deux séries ont changé de code chez Eurostat : l'IPCH est
publié en classification ECOICOP version 2 (jeu `prc_hicp_minr`), et la zone
euro à 21 pays (entrée de la Bulgarie) remplace EA20 pour la confiance
industrielle (`ei_bssi_m_r2`, indicateur `BS-ICI-BAL`, zone `EA21`). Les
anciennes séries s'arrêtent en décembre 2025 et restent en repli pour
l'historique.

### Fichier de données versionné

`stoxx600_xtrackers_holdings_2023-06-30.csv` est la composition de l'indice au
30/06/2023. Il ne sert pas à l'application : il alimente l'audit du biais du
survivant (`comparer_univers_stoxx.py`). Une composition passée ne peut plus être
téléchargée, d'où l'exception à la règle « aucune donnée versionnée ».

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
valorisation. C'est la seule convention utilisée par l'application ; les
conventions « global » et « sectoriel » ne servent plus qu'au contrôle de
robustesse de la page Méthode de classement (corrélation de Spearman, titres
communs du top 30).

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
