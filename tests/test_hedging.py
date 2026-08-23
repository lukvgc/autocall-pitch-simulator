"""Tests de hedging/delta_hedging.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

from hedging.delta_hedging import simuler_hedging, simuler_hedging_multi

TAUX_SANS_RISQUE = 0.03
VOLATILITE = 0.20
TAUX_DIVIDENDE = 0.0035
SPOT_INITIAL = 309.42
# Simulations réduites pour des tests rapides : cf. la remarque sur la
# performance dans hedging/delta_hedging.py (le repricing local est répété
# à chaque date de rebalancing).
NOMBRE_SIMULATIONS_PRICING_LOCALE = 200


def test_hedging_pnl_quasi_nul_sur_trajectoire_a_rappel_garanti(params_autocall):
    """
    Test de non-régression : sur une trajectoire plate au niveau de la
    barrière de rappel (rappel garanti dès la première date, quel que soit
    le chemin), le desk réplique quasi parfaitement le payoff avec un
    rebalancing raisonnablement fréquent. Le P&L de hedging final doit donc
    être proche de zéro. (Une régression passée avait produit un P&L
    d'environ -105 sur un notionnel de 100 à cause d'un double décompte de
    la prime dans la formule de P&L.)
    """
    nb_pas_par_an = 252
    trajectoire_plate = np.full(
        round(params_autocall["maturite_annees"] * nb_pas_par_an) + 1, SPOT_INITIAL * params_autocall["barriere_rappel"]
    )

    resultat = simuler_hedging(
        trajectoire_plate,
        params_autocall,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        frequence_rebalancing_par_an=12,
        nombre_pas_par_an=nb_pas_par_an,
        nombre_simulations_pricing_locale=NOMBRE_SIMULATIONS_PRICING_LOCALE,
        taux_dividende=TAUX_DIVIDENDE,
    )

    # Le produit doit être rappelé dès la première date d'observation
    assert resultat["date_arret_annees"] == 1 / params_autocall["frequence_observations_par_an"]
    assert resultat["capital_protege"] is True
    # Tolérance large mais qui aurait immédiatement détecté le bug passé
    # (P&L de l'ordre de -105 au lieu de ~0)
    assert abs(resultat["pnl_final"]) < 5


def test_hedging_serie_temporelle_coherente(params_autocall):
    """Les séries retournées doivent être alignées et démarrer à t=0 avec un P&L nul par construction."""
    nb_pas_par_an = 252
    trajectoire_plate = np.full(
        round(params_autocall["maturite_annees"] * nb_pas_par_an) + 1, SPOT_INITIAL * params_autocall["barriere_rappel"]
    )

    resultat = simuler_hedging(
        trajectoire_plate,
        params_autocall,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        frequence_rebalancing_par_an=12,
        nombre_pas_par_an=nb_pas_par_an,
        nombre_simulations_pricing_locale=NOMBRE_SIMULATIONS_PRICING_LOCALE,
        taux_dividende=TAUX_DIVIDENDE,
    )

    assert len(resultat["temps"]) == len(resultat["delta"]) == len(resultat["valeur_portefeuille"]) == len(resultat["pnl"])
    assert resultat["temps"][0] == 0.0
    assert resultat["pnl"][0] == 0.0
    # Temps strictement croissant
    assert np.all(np.diff(resultat["temps"]) > 0)


def test_hedging_multi_pnl_moyen_proche_de_zero(params_autocall):
    """
    Sur un lot de trajectoires Monte Carlo, le hedging dynamique doit être
    globalement non biaisé : le P&L moyen doit rester proche de zéro par
    rapport à l'écart-type observé (le hedging n'est ni systématiquement
    gagnant ni systématiquement perdant, seule sa variance -- le gap risk
    -- doit être non nulle).
    """
    params_pricing = dict(
        spot_initial=SPOT_INITIAL, taux_sans_risque=TAUX_SANS_RISQUE, volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE, graine=123,
    )

    stats = simuler_hedging_multi(
        nombre_simulations=15,
        params_pricing=params_pricing,
        params_autocall=params_autocall,
        frequence_rebalancing_par_an=4,
        nombre_simulations_pricing_locale=NOMBRE_SIMULATIONS_PRICING_LOCALE,
    )

    assert stats["pnl_ecart_type"] > 0
    # Le P&L moyen doit rester d'un ordre de grandeur bien inférieur à la
    # dispersion (pas de biais grossier de la stratégie de couverture)
    assert abs(stats["pnl_moyen"]) < 2 * stats["pnl_ecart_type"]
