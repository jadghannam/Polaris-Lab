# POLARIS — Module 2 : Macroeconomic Analysis & Sector Scoring

**Projet Python — M2 222 Asset Management | Université Paris-Dauphine–PSL**

Ce module transforme quatre indicateurs macroéconomiques de la zone euro en **scores sectoriels
transparents et datés** (point-in-time), consommés par le Portfolio Builder (membre 3) et par le
Backtesting (membre 4). Il fournit aussi l'onglet Streamlit **Macroeconomic Dashboard**.

```
macro/
├── macro_engine.py      # calculs, sans dépendance à Streamlit (contrat de sortie)
└── macro_dashboard.py   # page Streamlit : render_macro_dashboard()
macro_app.py             # lanceur autonome du module (dev / démo)
tests/test_macro.py      # 23 tests (pytest)
```

## Installation et lancement

```bash
python -m pip install -r requirements.txt
```

```bash
streamlit run macro_app.py
```

```bash
python -m pytest -q
```

Aucune clé API ni fichier CSV n'est nécessaire : toutes les séries sont téléchargées
automatiquement. Si aucune source ne répond, la page l'indique et propose un **mode démo**
(données synthétiques générées par Python, clairement signalées).

### Intégration dans `app.py` (membre 4)

```python
from macro.macro_dashboard import render_macro_dashboard
render_macro_dashboard()          # la page appelle st.title, pas st.set_page_config
```

## Contrat de sortie

| Fonction | Contenu | Consommateur |
|---|---|---|
| `get_macro_series(start, end)` | `indicator, observation_date, release_date, value, source, unit` | membre 4, interface 2 |
| `compute_sector_scores(as_of)` | `date, sector, sector_fr, macro_score, tilt, contrib_growth, contrib_inflation, contrib_rates, contrib_slope, n_signals, rank` | membres 3 et 4 |
| `get_macro_explanations()` | sources, règles de calcul, matrice et justifications, limites | interfaces 2 et 3 |
| `get_sector_tilts(as_of)` | `pd.Series` secteur GICS → tilt ∈ [−1 ; 1] | membre 3 |
| `compute_sector_scores_history(dates)` | scores recalculés à chaque date de décision (trimestrielle par défaut) | membre 4 |
| `get_macro_signals(as_of)`, `get_macro_regime(as_of)`, `get_macro_alerts(as_of)` | signaux normalisés, régime, feux de vigilance | interface 2 |
| `SECTOR_ETFS`, `get_sector_etf_prices()` | ETF iShares STOXX Europe 600 sectoriels (proxys) | membre 4 (backtest de repli) |

Exemple (membre 3) :

```python
from macro import macro_engine as me

tilts = me.get_sector_tilts("2026-11-15")          # pd.Series : secteur GICS -> tilt dans [-1, 1]
# Suggestion : w_i ∝ w_i_GARP × (1 + λ × tilt[secteur_i]), λ ∈ [0, 1], puis renormalisation à 100 %.
# λ = 0 redonne exactement le portefeuille GARP.
```

Exemple (membre 4) :

```python
hist = me.compute_sector_scores_history(start="2008-01-01", freq="QE")   # aucun look-ahead
```

### Conventions communes

- Dates `YYYY-MM-DD`. `observation_date` = dernier jour du mois de référence ; `release_date` =
  date à partir de laquelle la valeur est réputée connue.
- À une date T, seules les lignes avec `release_date ≤ T` sont utilisées, **normalisation comprise**.
- Secteurs : **GICS, 11 secteurs, noms anglais**. `normalize_sector_name()` convertit les noms
  Yahoo Finance (`Financial Services`, `Technology`, `Consumer Cyclical`…) et français.
- Valeur manquante = `NaN` explicite, jamais remplacée par 0.

## Méthodologie

### 1. Indicateurs et sources

| Indicateur | Source principale | Substitut | Délai de publication retenu |
|---|---|---|---|
| Activité (proxy PMI manufacturier) | Eurostat `ei_bssi_m_r2`, Industrial Confidence Indicator, EA20, CVS | FRED `BSCICP03EZM665S` (OCDE) | fin du mois de référence |
| Inflation IPCH, a/a | BCE `ICP.M.U2.N.000000.4.ANR` | FRED `CP0000EZ19M086NEST` (indice → a/a) | M + 18 jours |
| Taux 10 ans | BCE `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y` (courbe AAA) | FRED `IRLTLT01EZM156N` | J + 1 (fin de mois) |
| Taux 2 ans | BCE `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y` | FRED `IR3TIB01EZM156N` (3 mois) | J + 1 (fin de mois) |
| Pente 10 – 2 ans | calcul | — | max des deux composantes |

Le **PMI** de S&P Global/HCOB n'est pas diffusé gratuitement par une API réutilisable : il est
remplacé par la confiance industrielle de la Commission européenne, publiée à la même période et
très corrélée au PMI. Les séries quotidiennes sont ramenées à la **dernière valeur du mois**
(et non à la moyenne) pour que la valeur soit effectivement connue en fin de mois.

### 2. Normalisation

| Signal | Transformation | Signal > 0 signifie |
|---|---|---|
| `growth` | niveau de la confiance industrielle | activité supérieure à sa norme 10 ans |
| `inflation` | niveau de l'IPCH a/a | pressions sur les prix |
| `rates` | variation sur 6 mois du taux 10 ans | resserrement financier |
| `slope` | niveau de la pente 10 – 2 ans | courbe pentue (reprise, marges bancaires) |

Chaque signal est un **z-score glissant causal sur 120 mois** (minimum 36), calculé uniquement avec
les données publiées à la date du calcul, puis **borné à [−2 ; +2]**. Le taux entre en variation :
c'est le choc de taux, plus que son niveau, qui réévalue les secteurs.

### 3. Score sectoriel

$$\text{score}_s = \frac{\sum_k \beta_{s,k}\,x_k}{\sum_k |\beta_{s,k}|} \in [-2 ; 2] \qquad \text{tilt}_s = \frac{\text{score}_s}{2} \in [-1 ; 1]$$

Le dénominateur fait du score une moyenne pondérée des signaux : tous les secteurs ont la même
échelle. Les contributions de chaque signal sont publiées (elles somment exactement au score).

**Matrice de sensibilités β** (hypothèses théoriques, justifiées ligne par ligne dans le code et
dans l'application) :

| Secteur | Activité | Inflation | Taux 10 ans (Δ6m) | Pente |
|---|---:|---:|---:|---:|
| Energy | +0.5 | +1 | 0 | 0 |
| Materials | +1 | +0.5 | 0 | +0.5 |
| Industrials | +1 | 0 | −0.5 | +0.5 |
| Consumer Discretionary | +1 | −0.5 | −0.5 | +0.5 |
| Consumer Staples | −1 | 0 | −0.5 | 0 |
| Health Care | −0.5 | 0 | −0.5 | 0 |
| Financials | +0.5 | 0 | +1 | +1 |
| Information Technology | +0.5 | −0.5 | −1 | 0 |
| Communication Services | 0 | −0.5 | −0.5 | 0 |
| Utilities | −1 | 0 | −1 | 0 |
| Real Estate | 0 | 0 | −1 | −0.5 |

### 4. Données manquantes

- **Substitution** : si la source principale échoue, la suivante est utilisée et signalée
  (onglet *Méthodologie & données*).
- **Exclusion** : sans substitut, ou si la dernière observation publiée a plus de 3 mois à la date
  de calcul, le signal est retiré du numérateur **et** du dénominateur.

### 5. Diagnostic et vigilance

- **Régime** (horloge d'investissement simplifiée) : direction sur 6 mois de la confiance
  industrielle et de l'inflation → Reprise / Expansion-surchauffe / Stagflation / Ralentissement.
- **Feux de vigilance** (procédure Polaris « pas d'action sur un seul signal ») : un signal est en
  alerte après 2 publications consécutives dégradées ; l'environnement est jugé dégradé à partir
  de 2 alertes.

### 6. Robustesse

- **Perturbation de la matrice** : 500 tirages où chaque β est perturbé de ±0,5 ; on mesure la
  stabilité du classement (corrélation de rang moyenne, % de tirages où le signe est conservé).
- **Validation empirique** : corrélation entre le signal connu en t et la performance relative à
  3 mois des ETF sectoriels iShares STOXX Europe 600 (vs `EXSA.DE`), comparée au signe théorique.

## Dates utilisables en backtest

Les courbes de taux BCE démarrent en septembre 2004 ; avec 36 mois minimum de normalisation, les
quatre signaux sont disponibles **à partir de fin 2007**. Période recommandée :
**2008-T1 → aujourd'hui, rééquilibrage trimestriel**.

## Limites

- **Révisions** : les API renvoient le dernier millésime. L'IPCH est peu révisé, les enquêtes de
  confiance le sont via la désaisonnalisation ; un backtest ne reproduit donc pas exactement
  l'information de l'époque.
- **Délais de publication** approximés par un nombre de jours fixe et conservateur.
- **PMI remplacé** par la confiance industrielle de la Commission européenne.
- **Matrice théorique** : secteurs hétérogènes, relations supposées stables dans le temps.
- **Zone géographique** : indicateurs zone euro, alors que l'univers inclut le Royaume-Uni, la
  Suisse et les pays nordiques.
- Les scores expriment une **préférence relative** entre secteurs, pas une prévision de rendement.
