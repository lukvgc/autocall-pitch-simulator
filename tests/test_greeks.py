"""Tests de greeks/greeks.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from greeks.greeks import calculer_delta, calculer_vega

TAUX_SANS_RISQUE = 0.03
VOLATILITE = 0.20
TAUX_DIVIDENDE = 0.0035
NOMBRE_SIMULATIONS = 8000
GRAINE = 11

# Spot de référence AAPL (Twelve Data, 23/08/2026) : les niveaux testés
# ci-dessous (proche barrière de protection / de rappel / loin au-dessus)
# sont exprimés en ratio de ce spot, pas en valeurs absolues, pour rester
# valides quel que soit le sous-jacent de référence du projet.
SPOT_REFERENCE = 309.42


def _params_pricing():
    # spot_reference_barrieres=SPOT_REFERENCE : les barrières du produit
    # restent ancrées au spot de fixing d'origine même quand on calcule le
    # delta à un spot courant différent (60%, 140% de la référence...).
    # Sans cela, calculer_delta ancre par défaut les barrières sur le
    # spot_initial qu'on lui passe, ce qui revient à "réémettre" un produit
    # différent à chaque niveau testé et annule artificiellement le delta
    # (cf. le correctif apporté à pricer_autocall/calculer_delta à l'étape 4).
    return dict(
        nombre_simulations=NOMBRE_SIMULATIONS, taux_sans_risque=TAUX_SANS_RISQUE, volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE, graine=GRAINE, spot_reference_barrieres=SPOT_REFERENCE,
    )


def test_delta_positif_et_eleve_pres_de_la_barriere_de_protection(params_autocall):
    """
    Près de la barrière de protection (spot bas), une petite hausse du
    spot réduit fortement le risque de perte en capital : le delta doit
    être nettement positif et significatif (le produit gagne rapidement
    de la valeur quand le spot s'éloigne de la zone de perte).
    """
    delta = calculer_delta(0.6 * SPOT_REFERENCE, _params_pricing(), params_autocall)
    assert delta > 0.35


def test_delta_faible_pres_de_la_barriere_de_rappel(params_autocall):
    """
    Au niveau de la barrière de rappel (spot = 100% du spot de référence),
    le produit est presque certain d'être rappelé très bientôt quel que
    soit le sens du marché : le delta doit être proche de zéro (upside
    plafonné par le rappel, le produit se comporte presque comme un
    instrument à échéance quasi certaine et insensible au spot).
    """
    delta = calculer_delta(SPOT_REFERENCE, _params_pricing(), params_autocall)
    assert abs(delta) < 0.3


def test_delta_decroit_en_s_eloignant_de_la_barriere_de_protection(params_autocall):
    """
    Cohérence de forme du profil de delta : la sensibilité doit être plus
    forte près de la barrière de protection (spot bas, où un franchissement
    change le sort du capital) qu'au niveau de la barrière de rappel ou
    au-delà (spot haut, où le produit est de toute façon rappelé).
    """
    params_pricing = _params_pricing()
    delta_pres_protection = calculer_delta(0.6 * SPOT_REFERENCE, params_pricing, params_autocall)
    delta_pres_rappel = calculer_delta(SPOT_REFERENCE, params_pricing, params_autocall)
    delta_loin_au_dessus = calculer_delta(1.4 * SPOT_REFERENCE, params_pricing, params_autocall)

    assert delta_pres_protection > delta_pres_rappel
    assert delta_pres_protection > delta_loin_au_dessus


def test_vega_negatif(params_autocall):
    """
    Le Phoenix Autocall combine une protection conditionnelle du capital
    (short put implicite sous la barrière de protection) : plus de
    volatilité augmente le risque de perte en capital et de non-versement
    des coupons, ce qui doit réduire le prix du produit -> vega négatif.
    """
    params_pricing_vega = dict(
        nombre_simulations=NOMBRE_SIMULATIONS, spot_initial=SPOT_REFERENCE, taux_sans_risque=TAUX_SANS_RISQUE,
        taux_dividende=TAUX_DIVIDENDE, graine=GRAINE,
    )
    vega = calculer_vega(VOLATILITE, params_pricing_vega, params_autocall)
    assert vega < 0
