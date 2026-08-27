"""Calibration du coupon "fair value" d'un Phoenix Autocall (coupon qui fait pricer le produit au pair)."""

import sys
from pathlib import Path

# Permet d'importer `pricing.monte_carlo` que ce fichier soit exécuté
# directement (python pricing/coupon_solver.py) ou importé comme module.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

from pricing.monte_carlo import pricer_autocall


def solver_coupon(
    spot_initial,
    taux_sans_risque,
    volatilite,
    params_autocall,
    nombre_simulations=10_000,
    taux_dividende=0.0,
    nombre_pas_par_an=252,
    graine=None,
    prix_cible_pct_notionnel=100.0,
    coupon_reference=0.08,
):
    """
    Résout le taux de coupon annuel qui fait pricer le Phoenix Autocall
    exactement à `prix_cible_pct_notionnel` (100% du notionnel = émission
    au pair, par défaut) : c'est le coupon "fair value" qu'un desk
    afficherait pour que le produit s'émette au pair, aux barrières et
    hypothèses de marché données (typiquement les données de marché en
    direct, cf. data/market_data.py).

    Intuition / astuce de calcul : dans engine/payoff.py, le coupon n'entre
    JAMAIS dans la décision "à quelle date le produit s'arrête et si le
    capital est protégé" (cette décision ne dépend que des barrières,
    comparées au spot). Le coupon n'intervient que dans le MONTANT versé,
    de façon purement additive (+ coupon_periodique à chaque date
    qualifiante, un nombre de fois qui dépend du chemin mais pas du taux de
    coupon lui-même). Pour un jeu de trajectoires simulées donné (graine
    fixée), le prix Monte Carlo est donc une fonction EXACTEMENT AFFINE du
    taux de coupon : prix(coupon) = A + B * coupon. Il suffit donc de
    repricer à DEUX taux de coupon différents (même graine, pour que A et B
    soient mesurés sur exactement les mêmes trajectoires) pour reconstruire
    cette droite et en déduire le coupon exact par résolution linéaire —
    pas besoin de recherche itérative (bissection, Newton...) comme pour un
    solver de calibration générique.

    Paramètres
    ----------
    spot_initial, taux_sans_risque, volatilite : float
        Hypothèses de marché (idéalement les valeurs de marché en direct).
    params_autocall : dict
        Paramètres du produit, `coupon_taux` inclus ou non (il est de toute
        façon ignoré : c'est justement l'inconnue à déterminer).
    nombre_simulations, taux_dividende, nombre_pas_par_an, graine :
        Transmis à `pricer_autocall`.
    prix_cible_pct_notionnel : float
        Prix visé, en % du notionnel (100.0 = émission au pair).
    coupon_reference : float
        Second taux de coupon utilisé pour repricer et reconstruire la
        droite prix/coupon (n'importe quelle valeur non nulle convient ;
        0.08 par défaut).

    Retourne
    -------
    float : le taux de coupon annuel (décimal, ex : 0.081 pour 8.1%) qui
        fait pricer le produit au prix visé.
    """
    if graine is None:
        graine = int(np.random.default_rng().integers(0, 2**31 - 1))

    params_autocall_sans_coupon = {k: v for k, v in params_autocall.items() if k != "coupon_taux"}

    def _prix(coupon_taux):
        params = dict(params_autocall_sans_coupon, coupon_taux=coupon_taux)
        resultat = pricer_autocall(
            nombre_simulations=nombre_simulations,
            spot_initial=spot_initial,
            taux_sans_risque=taux_sans_risque,
            volatilite=volatilite,
            taux_dividende=taux_dividende,
            params_autocall=params,
            nombre_pas_par_an=nombre_pas_par_an,
            graine=graine,
        )
        return resultat["prix_moyen_pct_notionnel"]

    # Deux repricings à coupon 0% et à coupon_reference, même graine :
    # reconstruit exactement la droite prix(coupon) = A + B*coupon.
    prix_a_coupon_nul = _prix(0.0)
    prix_a_coupon_reference = _prix(coupon_reference)

    pente = (prix_a_coupon_reference - prix_a_coupon_nul) / coupon_reference
    if abs(pente) < 1e-9:
        raise ValueError(
            "Le prix ne réagit pas au coupon avec ces paramètres (barrière de "
            "coupon jamais atteinte dans les trajectoires simulées ?) : "
            "impossible de résoudre un coupon fair-value."
        )

    return (prix_cible_pct_notionnel - prix_a_coupon_nul) / pente


if __name__ == "__main__":
    # Produit de référence du projet : action Apple Inc. (AAPL), rappel
    # 100%, coupon 70%, protection 60%, maturité 3 ans, observations
    # annuelles. Données de marché en direct (Twelve Data, 23/08/2026) :
    # spot 309.42, volatilité historique 25.2%, dividende prospectif 0.35%.
    params_autocall = dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        maturite_annees=3,
        frequence_observations_par_an=1,
        notional=100,
    )

    coupon_fair_value = solver_coupon(
        spot_initial=309.42,
        taux_sans_risque=0.03,
        volatilite=0.252,
        taux_dividende=0.0035,
        params_autocall=params_autocall,
        nombre_simulations=20_000,
        graine=42,
    )

    print(f"Coupon fair-value (émission au pair) : {coupon_fair_value:.2%}")
