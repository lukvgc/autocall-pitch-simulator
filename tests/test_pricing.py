"""Tests de pricing/monte_carlo.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from pricing.monte_carlo import pricer_autocall

TAUX_SANS_RISQUE = 0.03
VOLATILITE = 0.20
TAUX_DIVIDENDE = 0.0035
SPOT_INITIAL = 309.42


def test_prix_moyen_dans_une_plage_realiste(params_autocall):
    """Sanity check grossier : le prix doit rester dans une plage large mais réaliste (pas de valeur aberrante)."""
    resultat = pricer_autocall(
        nombre_simulations=3000,
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE,
        params_autocall=params_autocall,
        graine=1,
    )
    assert 0 <= resultat["prix_moyen_pct_notionnel"] <= 200


def test_intervalle_confiance_se_resserre_avec_plus_de_simulations(params_autocall):
    """
    Le pricer Monte Carlo doit converger : l'erreur standard (et donc la
    largeur de l'intervalle de confiance à 95%) doit diminuer quand on
    augmente le nombre de simulations, à hypothèses de marché identiques.
    """
    resultat_peu_simule = pricer_autocall(
        nombre_simulations=500,
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE,
        params_autocall=params_autocall,
        graine=7,
    )
    resultat_tres_simule = pricer_autocall(
        nombre_simulations=20_000,
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE,
        params_autocall=params_autocall,
        graine=7,
    )

    def largeur_ic(resultat):
        borne_basse, borne_haute = resultat["intervalle_confiance_95"]
        return borne_haute - borne_basse

    largeur_peu_simule = largeur_ic(resultat_peu_simule)
    largeur_tres_simule = largeur_ic(resultat_tres_simule)

    assert largeur_tres_simule < largeur_peu_simule
    # L'erreur standard décroît en 1/racine(N) : avec 40x plus de
    # simulations, on attend une largeur d'IC divisée par environ
    # racine(40) ~ 6.3. On vérifie une réduction substantielle (facteur >=3)
    # pour rester robuste au bruit Monte Carlo plutôt que d'exiger le
    # facteur théorique exact.
    assert largeur_tres_simule < largeur_peu_simule / 3


def test_erreur_standard_coherente_avec_intervalle_confiance(params_autocall):
    """L'intervalle de confiance à 95% doit correspondre à +/- 1.96 erreurs standards autour du prix moyen."""
    resultat = pricer_autocall(
        nombre_simulations=2000,
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE,
        params_autocall=params_autocall,
        graine=3,
    )
    borne_basse, borne_haute = resultat["intervalle_confiance_95"]
    prix_moyen = resultat["prix_moyen_pct_notionnel"]
    erreur_standard = resultat["erreur_standard"]

    assert borne_basse == pytest.approx(prix_moyen - 1.96 * erreur_standard)
    assert borne_haute == pytest.approx(prix_moyen + 1.96 * erreur_standard)


def test_probabilites_rappel_et_perte_sont_des_probabilites_valides(params_autocall):
    """Les probabilités retournées doivent être dans [0, 1], et leur somme (avec la proba de maturité) ne peut pas dépasser 1."""
    resultat = pricer_autocall(
        nombre_simulations=3000,
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE,
        params_autocall=params_autocall,
        graine=5,
    )
    probas_rappel = resultat["probabilite_rappel_par_date"]
    proba_perte = resultat["probabilite_perte_capital"]

    assert len(probas_rappel) == params_autocall["frequence_observations_par_an"] * params_autocall["maturite_annees"] - 1
    assert all(0 <= p <= 1 for p in probas_rappel)
    assert 0 <= proba_perte <= 1
    assert probas_rappel.sum() <= 1 + 1e-9
