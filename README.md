# autocall-pitch-simulator

Simulateur pédagogique de pitch pour un produit structuré **Phoenix Autocall**.

## Produit de référence

- Sous-jacent : EuroStoxx 50
- Spot initial : 100
- Barrière de rappel (autocall) : 100%
- Barrière de protection (capital) : 60%
- Coupon conditionnel : 8% / an
- Maturité : 3 ans
- Observations : annuelles (fréquence configurable dans le dashboard : annuel/semestriel/trimestriel)

## Structure du projet

- `engine/` : logique de payoff du Phoenix Autocall (`PhoenixAutocall`)
- `pricing/` : pricer Monte Carlo
- `greeks/` : calcul des Greeks (delta, vega) par différences finies
- `hedging/` : simulation du delta-hedging quotidien et P&L de couverture
- `viz/` : graphiques matplotlib
- `app/` : dashboard Streamlit
- `tests/` : tests pytest

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer le dashboard

```bash
streamlit run app/dashboard.py
```

Le dashboard s'ouvre dans le navigateur (par défaut sur http://localhost:8501).
Tous les paramètres (barrières, coupon, maturité, fréquence d'observation,
volatilité, taux sans risque, nombre de simulations, fréquence de
rebalancing du hedging) sont ajustables dans la barre latérale ; le
pricing, les Greeks, les scénarios, le hedging desk et la distribution des
prix se recalculent automatiquement.

## Statut

Étapes 1 à 7 complétées : structure du projet, payoff engine, pricer Monte
Carlo, Greeks (delta/vega), delta-hedging dynamique, visualisations
matplotlib, et dashboard Streamlit interactif.
