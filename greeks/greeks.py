"""Calcul des Greeks (delta, vega) du Phoenix Autocall par différences finies."""

import sys
from pathlib import Path

# Permet d'importer `pricing.monte_carlo` que ce fichier soit exécuté
# directement (python greeks/greeks.py) ou importé comme module du package.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

from engine.payoff import PhoenixAutocall
from pricing.monte_carlo import extraire_prix_observations, pricer_autocall, simuler_trajectoires_gbm

UN_JOUR_EN_ANNEES = 1 / 365


def calculer_delta(spot_initial, params_pricing, params_autocall, bump=0.01):
    """
    Delta du produit par différences finies centrées (bump-and-reprice) :
    on reprice avec un spot légèrement au-dessus et légèrement en-dessous
    du spot de référence, et on approxime la dérivée du prix par rapport
    au spot par la pente de la sécante.

    Point important : les barrières du produit (rappel, coupon, protection)
    sont exprimées en % du spot de fixing à l'émission, et ce niveau de
    fixing reste FIXE quand on calcule un delta — seul le point de départ
    de la diffusion simulée est bumpé (via `spot_reference_barrieres` de
    `pricer_autocall`). Si on laissait les barrières se recaler sur le spot
    bumpé (comme si on restructurait le produit à chaque fois), le prix en
    % du notionnel deviendrait indépendant du niveau absolu du spot (les
    trajectoires GBM générées avec les mêmes chocs sont de simples mises à
    l'échelle les unes des autres, donc le ratio prix/spot resterait
    identique) : le delta mesuré serait alors systématiquement nul, quel
    que soit le bump. Garder les barrières fixes évite cet artefact et
    donne le vrai delta de couverture d'un produit déjà émis.

    Paramètres
    ----------
    spot_initial : float
        Spot de référence autour duquel on calcule le delta (à la fois le
        centre du bump et, sauf indication contraire, le niveau de fixing
        des barrières).
    params_pricing : dict
        Arguments de `pricer_autocall` autres que `spot_initial` et
        `params_autocall` (nombre_simulations, taux_sans_risque,
        volatilite, nombre_pas_par_an, graine...).
    params_autocall : dict
        Paramètres du produit transmis à `pricer_autocall`.
    bump : float
        Amplitude relative du bump sur le spot (ex : 0.01 = +/-1%).

    Retourne
    -------
    float : delta = (prix_up - prix_down) / (2 * spot_initial * bump)
    """
    params_pricing = dict(params_pricing)  # copie pour ne pas modifier l'appelant

    # On force la MÊME graine aléatoire pour les deux simulations (spot up
    # et spot down). Sans cela, chaque simulation Monte Carlo tirerait des
    # chemins aléatoires différents et le bruit d'échantillonnage entre les
    # deux prix dominerait largement le petit écart de prix dû au bump —
    # le delta obtenu serait inexploitable. Avec la même graine, les deux
    # simulations utilisent les mêmes chocs gaussiens et seul l'effet du
    # bump de spot subsiste dans la différence de prix.
    graine = params_pricing.pop("graine", None)
    if graine is None:
        graine = int(np.random.default_rng().integers(0, 2**31 - 1))

    # Niveau de fixing des barrières : fixe, pris AVANT de bumper le spot
    # (voir l'explication ci-dessus). Un appelant peut le fournir via
    # params_pricing s'il veut un fixing différent du spot testé (cf.
    # calculer_profil_delta).
    spot_reference_barrieres = params_pricing.pop("spot_reference_barrieres", spot_initial)

    spot_up = spot_initial * (1 + bump)
    spot_down = spot_initial * (1 - bump)

    resultat_up = pricer_autocall(
        spot_initial=spot_up,
        spot_reference_barrieres=spot_reference_barrieres,
        params_autocall=params_autocall,
        graine=graine,
        **params_pricing,
    )
    resultat_down = pricer_autocall(
        spot_initial=spot_down,
        spot_reference_barrieres=spot_reference_barrieres,
        params_autocall=params_autocall,
        graine=graine,
        **params_pricing,
    )

    prix_up = resultat_up["prix_moyen_pct_notionnel"]
    prix_down = resultat_down["prix_moyen_pct_notionnel"]

    return (prix_up - prix_down) / (2 * spot_initial * bump)


def calculer_vega(volatilite, params_pricing, params_autocall, bump=0.01):
    """
    Vega du produit par différences finies centrées (bump-and-reprice) :
    même logique que `calculer_delta`, mais on bump la volatilité au lieu
    du spot.

    Contrairement au spot (bumpé en relatif, car c'est un niveau de prix),
    la volatilité est déjà exprimée en proportion décimale (ex : 0.20 pour
    20%) : on la bump donc en absolu, `bump=0.01` représentant directement
    +/-1 point de volatilité (20% -> 21% / 19%). C'est la convention usuelle
    de desk pour le vega ("variation de prix pour 1 point de vol").

    Paramètres
    ----------
    volatilite : float
        Volatilité de référence autour de laquelle on calcule le vega.
    params_pricing : dict
        Arguments de `pricer_autocall` autres que `volatilite` et
        `params_autocall` (nombre_simulations, spot_initial,
        taux_sans_risque, nombre_pas_par_an, graine...).
    params_autocall : dict
        Paramètres du produit transmis à `pricer_autocall`.
    bump : float
        Amplitude absolue du bump sur la volatilité (ex : 0.01 = 1 point de vol).

    Retourne
    -------
    float : vega = (prix_up - prix_down) / (2 * bump)
    """
    params_pricing = dict(params_pricing)

    # Même graine pour les deux simulations, pour la même raison que dans
    # calculer_delta : isoler l'effet du bump du bruit Monte Carlo.
    graine = params_pricing.pop("graine", None)
    if graine is None:
        graine = int(np.random.default_rng().integers(0, 2**31 - 1))

    vol_up = volatilite + bump
    vol_down = max(volatilite - bump, 1e-6)  # la volatilité ne peut pas être négative

    resultat_up = pricer_autocall(
        volatilite=vol_up, params_autocall=params_autocall, graine=graine, **params_pricing
    )
    resultat_down = pricer_autocall(
        volatilite=vol_down, params_autocall=params_autocall, graine=graine, **params_pricing
    )

    prix_up = resultat_up["prix_moyen_pct_notionnel"]
    prix_down = resultat_down["prix_moyen_pct_notionnel"]

    return (prix_up - prix_down) / (2 * bump)


def calculer_gamma(spot_initial, params_pricing, params_autocall, bump=0.01):
    """
    Gamma du produit par différences finies centrées (bump-and-reprice) :
    dérivée SECONDE du prix par rapport au spot, obtenue avec trois
    repricings (spot bumpé vers le haut, spot inchangé au centre, spot
    bumpé vers le bas) plutôt que deux comme pour le delta.

    Intuition financière : le gamma mesure à quelle vitesse le DELTA
    lui-même varie quand le spot bouge. Comme le montre
    `calculer_profil_delta`, le delta d'un Phoenix Autocall varie très vite
    (pic, puis passage par zéro) juste autour des barrières, à cause des
    sauts de valeur du payoff (rappel, coupon, protection) : le gamma y est
    donc élevé en valeur absolue. Un gamma élevé signifie concrètement,
    pour le desk, que le delta calculé aujourd'hui devient rapidement
    obsolète si le spot bouge un peu — c'est la cause directe du "gap
    risk" quantifié dans hedging/delta_hedging.py : plus le gamma est
    fort près d'une barrière, plus un rebalancing peu fréquent laisse le
    desk mal couvert entre deux dates. Loin des barrières, le gamma est
    proche de zéro (le delta y varie doucement, cf. le profil de delta).

    Paramètres
    ----------
    spot_initial : float
        Spot de référence autour duquel on calcule le gamma (centre du
        bump et, sauf indication contraire, niveau de fixing des barrières,
        cf. `calculer_delta`).
    params_pricing : dict
        Arguments de `pricer_autocall` autres que `spot_initial` et
        `params_autocall`.
    params_autocall : dict
        Paramètres du produit transmis à `pricer_autocall`.
    bump : float
        Amplitude relative du bump sur le spot (ex : 0.01 = +/-1%).

    Retourne
    -------
    float : gamma = (prix_up - 2*prix_central + prix_down) / (spot_initial * bump)^2
    """
    params_pricing = dict(params_pricing)  # copie pour ne pas modifier l'appelant

    # Même graine pour les TROIS repricings (up, centre, down) : le gamma
    # est une différence de second ordre, beaucoup plus fine que celle du
    # delta — sans nombres aléatoires communs, le bruit Monte Carlo
    # indépendant de chaque prix la noierait complètement.
    graine = params_pricing.pop("graine", None)
    if graine is None:
        graine = int(np.random.default_rng().integers(0, 2**31 - 1))

    # Même logique que calculer_delta : les barrières restent ancrées au
    # spot de fixing d'origine, indépendamment du spot bumpé.
    spot_reference_barrieres = params_pricing.pop("spot_reference_barrieres", spot_initial)

    spot_up = spot_initial * (1 + bump)
    spot_down = spot_initial * (1 - bump)

    resultat_up = pricer_autocall(
        spot_initial=spot_up,
        spot_reference_barrieres=spot_reference_barrieres,
        params_autocall=params_autocall,
        graine=graine,
        **params_pricing,
    )
    resultat_central = pricer_autocall(
        spot_initial=spot_initial,
        spot_reference_barrieres=spot_reference_barrieres,
        params_autocall=params_autocall,
        graine=graine,
        **params_pricing,
    )
    resultat_down = pricer_autocall(
        spot_initial=spot_down,
        spot_reference_barrieres=spot_reference_barrieres,
        params_autocall=params_autocall,
        graine=graine,
        **params_pricing,
    )

    prix_up = resultat_up["prix_moyen_pct_notionnel"]
    prix_central = resultat_central["prix_moyen_pct_notionnel"]
    prix_down = resultat_down["prix_moyen_pct_notionnel"]

    return (prix_up - 2 * prix_central + prix_down) / (spot_initial * bump) ** 2


def calculer_theta(params_pricing, params_autocall, bump_jours=1):
    """
    Theta du produit : perte de valeur mécanique par jour qui passe (à
    spot et volatilité inchangés), en % du notionnel.

    Intuition financière : le theta mesure combien de valeur le produit
    perd (ou gagne) chaque jour, uniquement parce que le temps avance et
    qu'il reste une date d'observation de moins à venir. Pour un Phoenix
    Autocall, le theta est généralement positif (le produit "perd de la
    valeur temps") : plus la maturité approche, moins il reste
    d'occasions de percevoir un coupon ou d'être rappelé, et l'incertitude
    sur le sort du capital (protégé ou perte) se résout plus vite. Une
    valeur négative signifierait au contraire un léger gain de valeur
    mécanique ce jour-là.

    Différence de méthode avec calculer_delta/calculer_vega/calculer_gamma
    -------------------------------------------------------------------
    On ne peut PAS se contenter d'appeler `pricer_autocall` deux fois avec
    une `maturite_annees` différente de 1 jour (1/365), contrairement au
    spot ou à la vol. `pricer_autocall` dérive son nombre de pas de
    simulation directement de `maturite_annees`
    (nombre_pas = round(maturite_annees * nombre_pas_par_an)) : réduire la
    maturité d'un jour change ce nombre de pas, ce qui décale l'alignement
    des tirages aléatoires entre les deux appels — même avec la même
    graine, un générateur rempli en (N simulations x nombre_pas) ne
    retombe pas sur les mêmes valeurs quand nombre_pas change (vérifié
    empiriquement : le bruit Monte Carlo entre les deux prix dépassait
    largement le signal recherché, qui ne représente qu'un seul jour sur
    plusieurs années). On simule donc UNE seule trajectoire, à la maturité
    normale, et on compare le prix obtenu en lisant les dates d'observation
    normalement à celui obtenu en les lisant `bump_jours` plus tôt sur
    cette MÊME trajectoire (mêmes chocs aléatoires du début à la fin) :
    cela isole proprement l'effet du temps qui passe du bruit
    d'échantillonnage, exactement dans l'esprit du bump-and-reprice à
    graine commune utilisé partout ailleurs dans ce module.

    Ce theta ne capture que l'effet d'un déplacement d'un jour des dates
    d'observation elles-mêmes : pour un produit à barrières observées
    ponctuellement (pas en continu), cet effet ne devient significatif que
    pour les trajectoires dont le sort (rappel ou non, coupon ou non) est
    sur le point de basculer ce jour précis — le signal est donc
    naturellement faible et peut rester bruyant même avec un grand nombre
    de simulations.

    Paramètres
    ----------
    params_pricing : dict
        Arguments de `pricer_autocall` (nombre_simulations, spot_initial,
        taux_sans_risque, volatilite, et optionnellement taux_dividende,
        nombre_pas_par_an, graine...).
    params_autocall : dict
        Paramètres du produit transmis à `pricer_autocall`.
    bump_jours : int
        Nombre de jours dont on avance la lecture des dates d'observation
        (1 par défaut, comme demandé).

    Retourne
    -------
    float : theta = prix_moyen_maturite_normale - prix_moyen_maturite_raccourcie,
        en % du notionnel perdu par `bump_jours` jour(s) (theta > 0 = perte de valeur).
    """
    params_pricing = dict(params_pricing)

    graine = params_pricing.pop("graine", None)
    if graine is None:
        graine = int(np.random.default_rng().integers(0, 2**31 - 1))

    spot_initial = params_pricing.pop("spot_initial")
    taux_sans_risque = params_pricing.pop("taux_sans_risque")
    volatilite = params_pricing.pop("volatilite")
    taux_dividende = params_pricing.pop("taux_dividende", 0.0)
    nombre_pas_par_an = params_pricing.pop("nombre_pas_par_an", 252)
    nombre_simulations = params_pricing.pop("nombre_simulations")

    produit = PhoenixAutocall(spot_initial=spot_initial, **params_autocall)

    trajectoires = simuler_trajectoires_gbm(
        nombre_simulations, spot_initial, taux_sans_risque, volatilite,
        produit.maturite_annees, nombre_pas_par_an, graine, taux_dividende=taux_dividende,
    )

    # Indices de pas correspondant aux dates d'observation, à la date
    # normale et décalées de `bump_jours` plus tôt sur la MÊME trajectoire
    dates_annees = np.arange(1, produit.nb_observations + 1) / produit.frequence_observations_par_an
    indices_normal = np.round(dates_annees * nombre_pas_par_an).astype(int)
    decalage_pas = max(1, round(bump_jours * UN_JOUR_EN_ANNEES * nombre_pas_par_an))
    indices_raccourci = np.clip(indices_normal - decalage_pas, 0, trajectoires.shape[1] - 1)

    prix_observations_normal = trajectoires[:, indices_normal]
    prix_observations_raccourci = trajectoires[:, indices_raccourci]

    def _prix_moyen_pct_notionnel(prix_observations):
        valeurs_actualisees = np.empty(nombre_simulations)
        for i in range(nombre_simulations):
            montant, date_arret, _ = produit.calculer_payoff(prix_observations[i])
            temps_actualisation = (date_arret + 1) / produit.frequence_observations_par_an
            valeurs_actualisees[i] = montant * np.exp(-taux_sans_risque * temps_actualisation)
        return valeurs_actualisees.mean() / produit.notional * 100

    prix_normal = _prix_moyen_pct_notionnel(prix_observations_normal)
    prix_raccourci = _prix_moyen_pct_notionnel(prix_observations_raccourci)

    return prix_normal - prix_raccourci


def calculer_profil_delta(
    range_spots, params_pricing, params_autocall, bump=0.01, spot_reference_barrieres=None
):
    """
    Calcule le delta pour une série de spots courants différents (ex : de
    60% à 140% du spot de référence), afin de visualiser comment le delta
    évolue selon la distance du sous-jacent aux barrières du produit.

    Les barrières restent fixées au niveau de fixing d'origine du trade
    (`spot_reference_barrieres`, par défaut le premier spot de
    `range_spots`) tout au long du profil : on simule ici "le marché bouge,
    le produit déjà émis garde ses barrières", et non "on réémettrait un
    produit différent à chaque niveau de spot" (qui donnerait un delta nul
    à chaque point, cf. `calculer_delta`).

    Intuition financière : le payoff d'un Phoenix Autocall contient des
    effets "digitaux" (des sauts de valeur) à chaque barrière :
      - Barrière de rappel : franchir ce niveau fait brutalement passer le
        payoff d'une simple valeur de continuation (coupons futurs espérés)
        à un remboursement immédiat du capital + coupon. Autour de cette
        barrière, une petite variation du spot change fortement la
        probabilité de déclencher ce saut, donc le delta y est localement
        très élevé (voire irrégulier).
      - Barrière de coupon : idem, franchir ce niveau fait apparaître ou
        disparaître un coupon versé immédiatement, ce qui crée aussi une
        bosse locale de delta.
      - Barrière de protection : à maturité, passer sous ce niveau fait
        basculer le remboursement d'un capital protégé (100%) à un capital
        proportionnel à la baisse du sous-jacent, un autre saut de payoff.
        Le delta y devient très négatif à l'approche de la barrière (le
        risque de perte en capital augmente vite quand le spot baisse).
    Loin de toutes les barrières, le produit se comporte plus "normalement"
    (le delta varie doucement), un peu comme une obligation avec un coupon
    conditionnel : c'est uniquement à proximité des barrières que le
    delta devient fortement non linéaire, car c'est là que de petites
    variations du sous-jacent ont le plus d'impact sur la probabilité de
    déclencher (ou d'éviter) ces sauts de payoff.

    Paramètres
    ----------
    range_spots : array-like
        Niveaux de spot initial à tester (ex : np.linspace(60, 140, 17)
        pour un spot de référence à 100).
    params_pricing : dict
        Arguments de `pricer_autocall` autres que `spot_initial` et
        `params_autocall`.
    params_autocall : dict
        Paramètres du produit transmis à `pricer_autocall`.
    bump : float
        Amplitude relative du bump sur le spot, transmise à `calculer_delta`.
    spot_reference_barrieres : float ou None
        Niveau de fixing auquel les barrières du produit restent ancrées
        pour tout le profil. Par défaut (None), on prend le premier spot
        de `range_spots`.

    Retourne
    -------
    array numpy des deltas, un par spot de `range_spots`.
    """
    range_spots = np.asarray(range_spots, dtype=float)
    params_pricing = dict(params_pricing)

    if spot_reference_barrieres is None:
        spot_reference_barrieres = range_spots[0]
    params_pricing["spot_reference_barrieres"] = spot_reference_barrieres

    # On fixe UNE SEULE graine, partagée par tous les spots du profil (et
    # réutilisée pour chaque paire up/down à l'intérieur de calculer_delta).
    # Cela donne une courbe de delta lisse et comparable d'un spot à
    # l'autre : sans cela, chaque point du profil aurait son propre bruit
    # Monte Carlo indépendant, et la courbe serait hachée au lieu de
    # refléter la vraie forme du delta autour des barrières.
    if params_pricing.get("graine") is None:
        params_pricing["graine"] = int(np.random.default_rng().integers(0, 2**31 - 1))

    return np.array(
        [
            calculer_delta(spot, params_pricing, params_autocall, bump=bump)
            for spot in range_spots
        ]
    )


if __name__ == "__main__":
    # Produit de référence du projet : action Apple Inc. (AAPL), spot
    # 309.42 (dernier prix récupéré via Twelve Data), rappel 100%,
    # coupon 70%, protection 60%, coupon 8%/an, maturité 3 ans, observations
    # annuelles (3 dates). taux_dividende = 0.35% (dividende prospectif
    # AAPL, Twelve Data /statistics, relevé le 23/08/2026).
    params_autocall = dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=3,
        frequence_observations_par_an=1,
        notional=100,
    )

    params_pricing_delta = dict(
        nombre_simulations=10_000,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=0.0035,
        nombre_pas_par_an=252,
        graine=42,
    )

    delta = calculer_delta(
        spot_initial=309.42,
        params_pricing=params_pricing_delta,
        params_autocall=params_autocall,
    )
    print(f"Delta au spot de référence (309.42) : {delta:.4f}")

    params_pricing_vega = dict(
        nombre_simulations=10_000,
        spot_initial=309.42,
        taux_sans_risque=0.03,
        taux_dividende=0.0035,
        nombre_pas_par_an=252,
        graine=42,
    )

    vega = calculer_vega(
        volatilite=0.20,
        params_pricing=params_pricing_vega,
        params_autocall=params_autocall,
    )
    print(f"Vega à la vol de référence (20%) : {vega:.4f} (pour 1 point de vol)")

    gamma = calculer_gamma(
        spot_initial=309.42,
        params_pricing=params_pricing_delta,
        params_autocall=params_autocall,
    )
    print(f"Gamma au spot de référence (309.42) : {gamma:.6f}")

    params_pricing_theta = dict(
        nombre_simulations=10_000,
        spot_initial=309.42,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=0.0035,
        nombre_pas_par_an=252,
        graine=42,
    )
    theta = calculer_theta(
        params_pricing=params_pricing_theta,
        params_autocall=params_autocall,
    )
    print(f"Theta (perte de valeur par jour) : {theta:+.4f}% du notionnel/jour")

    # Profil de delta de 60% à 140% du spot de référence, pour visualiser
    # les zones de non-linéarité autour des barrières (60% et 100%)
    spot_reference = 309.42
    range_spots = np.linspace(0.6 * spot_reference, 1.4 * spot_reference, 17)
    profil_delta = calculer_profil_delta(
        range_spots=range_spots,
        params_pricing=params_pricing_delta,
        params_autocall=params_autocall,
        spot_reference_barrieres=spot_reference,
    )

    print("\nProfil de delta selon le spot initial :")
    for spot, d in zip(range_spots, profil_delta):
        pourcentage = spot / spot_reference * 100
        print(f"  Spot {spot:6.1f} ({pourcentage:5.0f}% du spot de référence) : delta = {d:+.4f}")
