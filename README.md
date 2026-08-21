# autocall-pitch-simulator

Simulateur de structuration et de pricing d'un **Phoenix Autocall**, côté client (pitch, scénarios, dashboard) ET côté desk (pricing Monte Carlo, Greeks, delta-hedging dynamique).

## Pourquoi ce projet

Ce projet reproduit, à petite échelle, le travail quotidien d'un desk d'equity derivatives sales/structuring sur un produit autocallable : comprendre comment le pricer, comment le pitcher à un client avec des scénarios concrets, et comment le desk le couvre une fois vendu. L'objectif est pédagogique — relier la mécanique de payoff, le pricing risque-neutre et la gestion du risque de couverture (delta, gap risk) dans un seul outil cohérent, du moteur de calcul jusqu'au support de présentation.

## Fonctionnalités

- **Payoff engine** (`engine/`) : logique de rappel anticipé, coupon conditionnel et protection du capital d'un Phoenix Autocall (`PhoenixAutocall.calculer_payoff`)
- **Pricer Monte Carlo** (`pricing/`) : simulation vectorisée de trajectoires (mouvement brownien géométrique), prix actualisé, intervalle de confiance, probabilités de rappel et de perte en capital
- **Greeks** (`greeks/`) : delta et vega par différences finies (bump-and-reprice), profil de delta selon le spot
- **Delta-hedging desk** (`hedging/`) : simulation du rebalancing dynamique du desk, P&L de couverture et distribution du gap risk résiduel
- **Dashboard interactif** (`app/`) : interface Streamlit réunissant tous les modules, recalcul automatique selon les paramètres
- **Export pitch Excel** (`export/`) : classeur Excel autonome (openpyxl) avec termes du produit, pricing/risque et scénarios clients chiffrés

## Installation

```bash
git clone <url-du-repo>
cd autocall-pitch-simulator
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

## Structure du projet

```
autocall-pitch-simulator/
├── engine/           # Logique de payoff (PhoenixAutocall)
│   └── payoff.py
├── pricing/          # Pricer Monte Carlo
│   └── monte_carlo.py
├── greeks/           # Delta, vega (différences finies)
│   └── greeks.py
├── hedging/          # Simulation du delta-hedging dynamique du desk
│   └── delta_hedging.py
├── viz/              # Graphiques matplotlib (payoff, trajectoires, delta, distribution)
│   └── scenarios.py
├── app/              # Dashboard Streamlit
│   └── dashboard.py
├── export/           # Export du pitch en Excel (openpyxl)
│   └── excel_export.py
├── tests/            # Tests pytest
│   ├── conftest.py
│   ├── test_payoff.py
│   ├── test_pricing.py
│   ├── test_greeks.py
│   └── test_hedging.py
├── output/           # Fichiers générés (PNG, XLSX) — non versionnés
├── requirements.txt
└── README.md
```

## Méthodologie

**Pricing Monte Carlo.** Le sous-jacent est simulé sous la mesure risque-neutre par un mouvement brownien géométrique (`dS = r·S·dt + σ·S·dW`), de façon entièrement vectorisée (aucune boucle Python sur les trajectoires). Pour chaque trajectoire simulée, on extrait les prix aux seules dates d'observation du produit et on y applique la logique de payoff de l'engine (rappel anticipé si la barrière est franchie, sinon coupon conditionnel, puis traitement du capital à maturité). Le payoff de chaque trajectoire est actualisé au taux sans risque jusqu'à aujourd'hui, et le prix du produit est la moyenne de ces valeurs actualisées sur l'ensemble des simulations — avec un intervalle de confiance à 95% qui se resserre à mesure que le nombre de simulations augmente (erreur standard en 1/√N).

**Delta-hedging.** Le desk qui vend la note encaisse la prime et se couvre en détenant un nombre d'unités du sous-jacent égal au delta du produit (sensibilité du prix au spot, elle-même estimée par bump-and-reprice), rééquilibré à intervalles réguliers ; le solde de cash est placé/emprunté au taux sans risque. Cette couverture n'est jamais parfaite : entre deux dates de rebalancing le vrai delta continue de bouger avec le spot, et ce risque résiduel ("gap risk") est particulièrement marqué près des barrières, où le payoff contient des sauts de valeur (rappel, coupon, protection) et où le delta varie donc très vite. La distribution du P&L de couverture sur de nombreuses trajectoires simulées permet de visualiser l'ampleur de ce risque résiduel malgré une couverture dynamique.

## Dashboard

`[SCREENSHOT ICI]`

## Tests

```bash
pytest tests/ -v
```
