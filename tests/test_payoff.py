"""Tests de engine/payoff.py (PhoenixAutocall)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from engine.payoff import PhoenixAutocall


def test_payoff_toujours_borne(produit):
    """
    Le montant versé au client doit toujours rester entre 0 (perte totale)
    et le maximum théorique atteignable : le capital intégral plus un
    coupon à CHAQUE date d'observation (le meilleur cas possible, si le
    produit n'est jamais rappelé mais paie systématiquement le coupon).
    """
    rng = np.random.default_rng(0)
    montant_max_theorique = produit.notional + produit.nb_observations * produit.coupon_periodique

    # Un grand nombre de trajectoires aléatoires variées (niveaux de prix
    # très divers, y compris des extrêmes) pour balayer largement l'espace
    # des scénarios possibles.
    for _ in range(500):
        trajectoire = rng.uniform(0, 3 * produit.spot_initial, size=produit.nb_observations)
        montant, date_arret, capital_protege = produit.calculer_payoff(trajectoire)

        assert montant >= 0
        assert montant <= montant_max_theorique + 1e-9
        assert 0 <= date_arret < produit.nb_observations
        assert isinstance(capital_protege, (bool, np.bool_))


@pytest.mark.parametrize("valeur_prix", [0.0, 1e-9])
def test_payoff_borne_cas_extremes(produit, valeur_prix):
    """
    Cas limites explicites : trajectoire nulle (ou quasi nulle) sur TOUTE
    la durée de vie -> perte totale, montant proche de 0. La trajectoire
    est construite dynamiquement à partir de `produit.nb_observations`
    (pas une longueur codée en dur) pour rester valide quelle que soit la
    maturité de référence du produit.
    """
    trajectoire_prix = np.full(produit.nb_observations, valeur_prix)
    montant, _, capital_protege = produit.calculer_payoff(trajectoire_prix)
    assert 0 <= montant < 1.0
    assert capital_protege is False


def test_rappel_immediat_si_barriere_franchie_des_la_premiere_date(produit):
    """
    Si le spot dépasse la barrière de rappel dès la toute première date
    d'observation, le produit doit être rappelé immédiatement (index 0),
    avec versement du capital + coupon de la période, capital protégé.
    """
    trajectoire = np.full(produit.nb_observations, produit.spot_initial * produit.barriere_rappel * 1.5)

    montant, date_arret, capital_protege = produit.calculer_payoff(trajectoire)

    assert date_arret == 0
    assert capital_protege is True
    assert montant == pytest.approx(produit.notional + produit.coupon_periodique)


def test_rappel_immediat_meme_si_dates_suivantes_chutent(produit):
    """Le rappel à la première date doit arrêter le produit, peu importe ce qui suit dans la trajectoire."""
    trajectoire = np.zeros(produit.nb_observations)
    trajectoire[0] = produit.spot_initial * produit.barriere_rappel * 1.2
    # Les dates suivantes s'effondrent : ne doit avoir aucun effet, le
    # produit est déjà arrêté à la date 0.
    if produit.nb_observations > 1:
        trajectoire[1:] = 0.0

    montant, date_arret, capital_protege = produit.calculer_payoff(trajectoire)

    assert date_arret == 0
    assert capital_protege is True
    assert montant == pytest.approx(produit.notional + produit.coupon_periodique)


def test_perte_en_capital_si_effondrement_sous_barriere_protection(produit):
    """
    Si le spot reste toujours sous la barrière de rappel (jamais rappelé)
    et termine sous la barrière de protection à maturité, le client doit
    subir une perte en capital proportionnelle, versée à la toute
    dernière date d'observation.
    """
    ratio_final = produit.barriere_protection * 0.5  # nettement sous la barrière
    trajectoire = np.zeros(produit.nb_observations)
    trajectoire[-1] = produit.spot_initial * ratio_final

    montant, date_arret, capital_protege = produit.calculer_payoff(trajectoire)

    assert date_arret == produit.nb_observations - 1
    assert capital_protege is False
    # Aucun coupon n'a été déclenché (toutes les dates avant la dernière
    # sont à 0, sous la barrière de coupon) : seul le capital proportionnel
    # est versé.
    assert montant == pytest.approx(produit.notional * ratio_final)
    assert montant < produit.notional


def test_capital_protege_a_maturite_sans_avoir_ete_rappele(produit):
    """
    Si le spot reste toujours sous la barrière de rappel mais termine
    AU-DESSUS de la barrière de protection, le capital est protégé (rendu
    intégralement) même si le produit n'a jamais été rappelé.
    """
    niveau_intermediaire = produit.spot_initial * (produit.barriere_coupon + produit.barriere_rappel) / 2
    trajectoire = np.full(produit.nb_observations, niveau_intermediaire)

    montant, date_arret, capital_protege = produit.calculer_payoff(trajectoire)

    assert date_arret == produit.nb_observations - 1
    assert capital_protege is True


def test_capital_protege_sans_coupon_zone_intermediaire(produit):
    """
    Barrière de coupon et barrière de protection sont deux paramètres
    indépendants (cf. engine/payoff.py) : si le spot final se situe ENTRE
    les deux (au-dessus de la protection, mais en dessous du coupon), le
    capital doit être rendu intégralement... mais SANS le coupon de cette
    dernière période. Ce scénario n'existe que parce que les deux barrières
    sont distinctes (produit de référence : coupon 70%, protection 60%).
    """
    assert produit.barriere_coupon > produit.barriere_protection, (
        "Ce test suppose barriere_coupon > barriere_protection (sinon la "
        "zone intermédiaire n'existe pas sur ce produit)."
    )
    ratio_final = (produit.barriere_coupon + produit.barriere_protection) / 2  # pile entre les deux
    trajectoire = np.zeros(produit.nb_observations)
    trajectoire[-1] = produit.spot_initial * ratio_final

    montant, date_arret, capital_protege = produit.calculer_payoff(trajectoire)

    assert date_arret == produit.nb_observations - 1
    assert capital_protege is True
    # Capital protégé (= notional) SANS coupon (aucune date n'a atteint la
    # barrière de coupon, y compris la dernière) : montant == notional pile.
    assert montant == pytest.approx(produit.notional)
    assert montant >= produit.notional
