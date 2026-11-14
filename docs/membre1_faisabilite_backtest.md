# Avis de faisabilité du backtest GARP — membre 1 → membre 4

*Test réalisé le 14 novembre 2026 sur l'univers complet (606 lignes du
STOXX Europe 600), avec `m1_garp.faisabilite_historique(dates)`.*

## Ce que les données permettent

Yahoo Finance sert les comptes de résultat des **quatre derniers exercices**
(2022 à 2025, plus 2026 pour les clôtures décalées) et les bilans sur cinq.
Un exercice n'est utilisé qu'à partir de sa clôture + 120 jours (date de
publication supposée).

| Date de décision | Titres classables | Part de l'univers |
|---|---|---|
| 30/06/2022 | 0 | 0 % (comptes de résultat 2021 absents) |
| 30/06/2023 | 377 | 62 % |
| 30/06/2024 | 422 | 70 % |
| 30/06/2025 | 424 | 70 % |
| 30/06/2026 | 421 | 69 % |
| 12/11/2026 | 420 | 69 % |

La part non classable est surtout structurelle : les financières (≈ 155
titres) sont exclues par construction, quelle que soit la date.

Corrélation de rang (Spearman) entre le classement au 30/06/2025 et celui du
12/11/2026 : 0,89. Le score bouge, mais lentement : un rééquilibrage
trimestriel est cohérent avec la vitesse du signal.

## Fenêtre utilisable

**De juin 2023 à aujourd'hui**, soit environ 14 rééquilibrages trimestriels.
Les cours quotidiens sont disponibles depuis 2021, le benchmark `XSX6.DE`
aussi.

## Biais à annoncer (cahier des charges, section 09)

1. **Biais du survivant** : l'univers est la composition d'aujourd'hui. Les
   sociétés sorties de l'indice depuis 2023 (faillites, rachats,
   déclassements) manquent, ce qui embellit le passé. Aucune source gratuite
   et automatisable des compositions historiques n'a été trouvée.
2. **Comptes retraités** : Yahoo sert les comptes tels qu'ils sont
   aujourd'hui, pas tels qu'ils ont été publiés à l'époque.
3. **Date de publication supposée** : clôture + 120 jours, faute de date de
   publication réelle. C'est prudent pour la plupart des grandes
   capitalisations européennes (publication en février-mars pour une clôture
   au 31/12), mais ce n'est pas une date observée.
4. **Nombre d'actions** : celui du bilan de l'exercice, corrigé pour les
   sociétés à plusieurs catégories d'actions avec le rapport actuel de Yahoo.

## Recommandation

Le critère de passage au plan B du cahier des charges est : « si l'historique
point-in-time ne peut pas être reconstitué ». Il ne l'est pas strictement
(points 1 et 2).

- **Backtest principal** : le plan B macro-sectoriel (ETF ou indices
  sectoriels contre le benchmark), avec les signaux du membre 2.
- **Backtest GARP** : possible à titre **exploratoire** sur juin 2023 à
  aujourd'hui, en affichant les quatre biais ci-dessus à côté des résultats,
  sans le présenter comme une validation de la stratégie.

## Appel

```python
from polaris_lab import m1_garp
dates = pd.date_range("2023-06-30", "2026-09-30", freq="QE")
h = m1_garp.get_historical_factors(dates)       # une table par date, empilées
# colonnes utiles : date, id, ticker, secteur, pays, score, rang, exclu,
# fin_exercice (exercice utilisé), date_cours, point_in_time (= False)
```

La colonne `avertissement` porte le texte des limites, à afficher dans la page
Backtesting.
