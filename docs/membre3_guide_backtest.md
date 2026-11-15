# Poids historiques du membre 3

Les fonctions de `polaris_lab.m3_portfolio` livrent les positions, les poids
et leurs dates de décision. Le membre 4 applique ces poids, simule les frais
et mesure les performances.

## GARP et GARP + Macro

```python
build_portfolio_history(
    dates, sectors=None, countries=None, n=20, lam=0.5,
    max_stock_weight=0.10, max_sector_weight=0.30, convention="mixte",
    factor_history=None, macro_series=None, macro_mode="live",
)
```

La fonction collecte les sources une fois par historique. On peut injecter
la table GARP empilée du membre 1 via `factor_history` et les séries longues du
membre 2 via `macro_series`. Conserver toutes les lignes de l'univers pour
chaque date, avec leur score et leur provenance. Dans chaque appel à
`build_portfolio`, la table de la date sert également d'univers injecté.

```python
import pandas as pd
from polaris_lab.m3_portfolio import build_portfolio_history
from polaris_module2.macro import macro_engine as me

dates = pd.date_range("2023-06-30", "2026-09-30", freq="QE")
series, _ = me.load_macro_data(mode="live")
poids, journal = build_portfolio_history(dates, n=20, lam=0.5, macro_series=series)
```

- `poids` contient `date, id, ticker, sector, country, weight_garp,
  weight_garp_macro, sector_tilt`.
- `journal` contient `date, n_effectif, n_macro_signals, active_share,
  n_warnings, point_in_time, avertissement, warnings`. Une date sans
  portefeuille exploitable figure dans le journal avec `n_effectif=0`.

## Plan B macro-sectoriel

```python
build_sector_allocation(
    as_of, lam=0.5, base="equal", max_sector_weight=None,
    macro_series=None, macro_mode="live",
)
build_sector_allocation_history(
    dates, lam=0.5, base="equal", max_sector_weight=None,
    macro_series=None, macro_mode="live",
)
```

```python
from polaris_lab.m3_portfolio import build_sector_allocation_history

dates_b = pd.date_range("2008-03-31", "2026-09-30", freq="QE")
poids_b = build_sector_allocation_history(dates_b, lam=0.5, macro_series=series)
```

`poids_b` contient `date, sector, etf_ticker, weight_base, tilt, weight_macro`.
Les tickers proviennent de `me.SECTOR_ETFS`. La base attribue 1/11 à chaque
secteur GICS. La version historique collecte la macro une seule fois.
Les avertissements sont disponibles dans `attrs["warnings_by_date"]`
pour l'historique et dans `attrs["warnings"]` à date unique.

## Conventions de décision et de prix

- Fixer T à la fin du trimestre et appliquer les poids à partir de la séance
  du benchmark qui suit T, jusqu'au prochain rééquilibrage. Le membre 4
  choisit et applique la convention d'exécution.
- Pour construire les poids à T, utiliser la table GARP de T, les cours
  de clôture au plus tard à T et les signaux macro dont la publication est
  datée au plus tard à T. Le membre 1 estime la disponibilité des comptes à
  leur date de clôture augmentée de 120 jours.
- Reprendre les conventions de la mission D. Convertir les clôtures locales
  en euros avec la sous-unité de cotation et le change, puis calculer des
  rendements simples quotidiens sur le calendrier du benchmark. Reporter les
  cours pendant au plus trois jours calendaires. Garder les autres trous
  explicites. Les clôtures des titres sont non ajustées des dividendes et
  le benchmark est capitalisant.
- GARP est équipondéré après classement et filtres. En cas de ticker Yahoo
  partagé, seul l'ISIN le mieux classé reste candidat. Si nécessaire, le plafond
  sectoriel est relevé au minimum compatible avec le nombre de positions et
  le plafond par titre à `1/N effectif`.
- Dans les deux stratégies macro, les poids bruts valent
  `poids_base × (1 + λ × tilt)` avant normalisation et contrôle des plafonds.
  Si le plafond du plan B est inférieur à 1/11, il est relevé à 1/11. Les
  secteurs GARP restent en ICB pour les filtres et plafonds. La jointure macro
  utilise GICS avec l'approximation Telecommunications → Communication
  Services. Une panne macro ramène aux poids de base avec avertissement.

## Disponibilité et limites

Le [membre 1](membre1_faisabilite_backtest.md) juge le GARP historique
exploitable à titre exploratoire à partir de juin 2023. Son indicateur
`point_in_time=False` est conservé. L'univers courant crée un biais du
survivant, les comptes peuvent avoir été retraités et la correction du
nombre d'actions utilise des métadonnées Yahoo actuelles. La sélection de
la table datée ne corrige pas ces biais.

Les signaux macro sont disponibles à partir de fin 2007 selon le membre 2.
Les dates de publication bornent les observations utilisées et les révisions
des séries sources restent possibles. Le plan B est la référence recommandée
par le membre 1. Vérifier les dates de cotation et la disponibilité de chaque
ETF avant de simuler son exécution. Le catalogue sectoriel est celui
fourni actuellement par le membre 2.
