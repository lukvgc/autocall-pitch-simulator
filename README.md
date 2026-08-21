# autocall-pitch-simulator

Simulateur pédagogique de pitch pour un produit structuré **Phoenix Autocall**.

## Produit de référence

- Sous-jacent : EuroStoxx 50
- Spot initial : 100
- Barrière de rappel (autocall) : 100%
- Barrière de protection (capital) : 60%
- Coupon conditionnel : 8% / an
- Maturité : 3 ans
- Observations : trimestrielles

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

## Statut

Étape 1 : structure du projet uniquement. La logique métier sera ajoutée à l'étape 2.
