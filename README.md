# autocall-pitch-simulator

Simulateur de structuration et de pricing d'un **Phoenix Autocall sur AAPL (Apple Inc.)**, côté client (pitch, scénarios, dashboard) ET côté desk (pricing Monte Carlo, Greeks, delta-hedging dynamique).

## Pourquoi ce projet

Ce projet reproduit, à petite échelle, le travail quotidien d'un desk d'equity derivatives sales/structuring sur un produit autocallable : comprendre comment le pricer, comment le pitcher à un client avec des scénarios concrets, et comment le desk le couvre une fois vendu. L'objectif est pédagogique — relier la mécanique de payoff, le pricing risque-neutre et la gestion du risque de couverture (delta, gap risk) dans un seul outil cohérent, du moteur de calcul jusqu'au support de présentation.

## Fonctionnalités

- **Payoff engine** (`engine/`) : logique de rappel anticipé, coupon conditionnel et protection du capital d'un Phoenix Autocall (`PhoenixAutocall.calculer_payoff`)
- **Pricer Monte Carlo** (`pricing/`) : simulation vectorisée de trajectoires (mouvement brownien géométrique ajusté du dividende), prix actualisé, intervalle de confiance, probabilités de rappel et de perte en capital
- **Greeks** (`greeks/`) : delta et vega par différences finies (bump-and-reprice), profil de delta selon le spot
- **Delta-hedging desk** (`hedging/`) : simulation du rebalancing dynamique du desk (dividende inclus dans la comptabilité du portefeuille de couverture), P&L de couverture et distribution du gap risk résiduel
- **Données de marché** (`data/`) : spot, historique de prix et rendement du dividende d'AAPL en direct via l'API Twelve Data, avec cache local (4h)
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

Pour activer la récupération de données de marché en direct (bouton "Récupérer spot & vol en direct" du dashboard), copiez `.env.example` en `.env` et renseignez votre clé [Twelve Data](https://twelvedata.com/) :

```bash
cp .env.example .env
```

Sans clé API, le dashboard reste pleinement fonctionnel avec les paramètres manuels.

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
├── data/             # Données de marché AAPL en direct (Twelve Data) + cache local
│   ├── market_data.py
│   └── cache/        # Fichiers JSON horodatés — non versionnés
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
├── .env              # TWELVE_DATA_API_KEY (non versionné, voir .env.example)
├── requirements.txt
└── README.md
```

## Méthodologie

**Pricing Monte Carlo.** Le sous-jacent (une action, AAPL) est simulé sous la mesure risque-neutre par un mouvement brownien géométrique ajusté du dividende (`dS = (r - q)·S·dt + σ·S·dW`, où `q` est le rendement du dividende), de façon entièrement vectorisée (aucune boucle Python sur les trajectoires). Une action qui verse un dividende s'apprécie moins vite en moyenne que le taux sans risque : la différence est restituée au détenteur sous forme de dividende plutôt que de plus-value, sans quoi le pricing créerait un arbitrage. Pour chaque trajectoire simulée, on extrait les prix aux seules dates d'observation du produit et on y applique la logique de payoff de l'engine (rappel anticipé si la barrière est franchie, sinon coupon conditionnel, puis traitement du capital à maturité). Le payoff de chaque trajectoire est actualisé au taux sans risque jusqu'à aujourd'hui, et le prix du produit est la moyenne de ces valeurs actualisées sur l'ensemble des simulations — avec un intervalle de confiance à 95% qui se resserre à mesure que le nombre de simulations augmente (erreur standard en 1/√N).

**Delta-hedging.** Le desk qui vend la note encaisse la prime et se couvre en détenant un nombre d'unités du sous-jacent égal au delta du produit (sensibilité du prix au spot, elle-même estimée par bump-and-reprice), rééquilibré à intervalles réguliers ; le solde de cash est placé/emprunté au taux sans risque, et le dividende perçu sur les actions détenues entre deux rebalancing est crédité au compte de cash (sans quoi la réplication serait systématiquement déficitaire par rapport au prix risque-neutre, qui suppose ce dividende perçu). Cette couverture n'est jamais parfaite : entre deux dates de rebalancing le vrai delta continue de bouger avec le spot, et ce risque résiduel ("gap risk") est particulièrement marqué près des barrières, où le payoff contient des sauts de valeur (rappel, coupon, protection) et où le delta varie donc très vite. La distribution du P&L de couverture sur de nombreuses trajectoires simulées permet de visualiser l'ampleur de ce risque résiduel malgré une couverture dynamique.

## Dashboard

`[SCREENSHOT ICI]`

## Tests

```bash
pytest tests/ -v
```
