"""Tests de greeks/greeks.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from greeks.greeks import calculer_delta, calculer_vega

TAUX_SANS_RISQUE = 0.03
VOLATILITE = 0.20
NOMBRE_SIMULATIONS = 8000
GRAINE = 11


def _params_pricing():
    # spot_reference_barrieres=100 : les barrières du produit restent
    # ancrées au spot de fixing d'origine (100) même quand on calcule le
    # delta à un spot courant différent (60, 140...). Sans cela,
    # calculer_delta ancre par défaut les barrières sur le spot_initial
    # qu'on lui passe, ce qui revient à "réémettre" un produit différent à
    # chaque niveau testé et annule artificiellement le delta (cf. le
    # correctif apporté à pricer_autocall/calculer_delta à l'étape 4).
    return dict(
        nombre_simulations=NOMBRE_SIMULATIONS, taux_sans_risque=TAUX_SANS_RISQUE, volatilite=VOLATILITE,
        graine=GRAINE, spot_reference_barrieres=100,
    )


def test_delta_positif_et_eleve_pres_de_la_barriere_de_protection(params_autocall):
    """
    Près de la barrière de protection (spot bas), une petite hausse du
    spot réduit fortement le risque de perte en capital : le delta doit
    être nettement positif et significatif (le produit gagne rapidement
    de la valeur quand le spot s'éloigne de la zone de perte).
    """
    delta = calculer_delta(60, _params_pricing(), params_autocall)
    assert delta > 0.5


def test_delta_faible_pres_de_la_barriere_de_rappel(params_autocall):
    """
    Au niveau de la barrière de rappel (spot = 100% du spot de référence),
    le produit est presque certain d'être rappelé très bientôt quel que
    soit le sens du marché : le delta doit être proche de zéro (upside
    plafonné par le rappel, le produit se comporte presque comme un
    instrument à échéance quasi certaine et insensible au spot).
    """
    delta = calculer_delta(100, _params_pricing(), params_autocall)
    assert abs(delta) < 0.3


def test_delta_decroit_en_s_eloignant_de_la_barriere_de_protection(params_autocall):
    """
    Cohérence de forme du profil de delta : la sensibilité doit être plus
    forte près de la barrière de protection (spot bas, où un franchissement
    change le sort du capital) qu'au niveau de la barrière de rappel ou
    au-delà (spot haut, où le produit est de toute façon rappelé).
    """
    params_pricing = _params_pricing()
    delta_pres_protection = calculer_delta(60, params_pricing, params_autocall)
    delta_pres_rappel = calculer_delta(100, params_pricing, params_autocall)
    delta_loin_au_dessus = calculer_delta(140, params_pricing, params_autocall)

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
        nombre_simulations=NOMBRE_SIMULATIONS, spot_initial=100, taux_sans_risque=TAUX_SANS_RISQUE, graine=GRAINE
    )
    vega = calculer_vega(VOLATILITE, params_pricing_vega, params_autocall)
    assert vega < 0
