"""Fixtures partagées entre les tests du projet autocall-pitch-simulator."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from engine.payoff import PhoenixAutocall


@pytest.fixture
def params_autocall():
    """
    Paramètres du produit de référence du projet (sans spot_initial, celui-ci
    étant fourni séparément par les fonctions de pricing/greeks/hedging) :
    EuroStoxx 50, rappel 100%, protection 60%, coupon 60%, coupon 8%/an,
    maturité 3 ans, observations annuelles, notional 100.
    """
    return dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.6,
        coupon_taux=0.08,
        maturite_annees=3,
        frequence_observations_par_an=1,
        notional=100,
    )


@pytest.fixture
def spot_initial():
    return 100.0


@pytest.fixture
def produit(params_autocall, spot_initial):
    """Instance de PhoenixAutocall construite avec le produit de référence."""
    return PhoenixAutocall(spot_initial=spot_initial, **params_autocall)
