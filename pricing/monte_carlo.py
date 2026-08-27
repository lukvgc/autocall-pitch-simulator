"""Pricer Monte Carlo pour un produit Phoenix Autocall."""

import sys
from pathlib import Path

# Permet d'importer `engine.payoff` que ce fichier soit exécuté directement
# (python pricing/monte_carlo.py) ou importé comme module du package.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

from engine.payoff import PhoenixAutocall


def simuler_trajectoires_gbm(
    nombre_simulations,
    spot_initial,
    taux_sans_risque,
    volatilite,
    maturite_annees,
    nombre_pas_par_an,
    graine=None,
    taux_dividende=0.0,
):
    """
    Simule N trajectoires d'un mouvement brownien géométrique (GBM) sous la
    mesure risque-neutre, entièrement en matriciel (aucune boucle Python sur
    les trajectoires).

    dS_t = (r - q) * S_t * dt + sigma * S_t * dW_t
    => S_t = S_0 * exp((r - q - sigma^2/2) * t + sigma * W_t)

    Le sous-jacent est une action (AAPL) qui verse un dividende : sous la
    mesure risque-neutre, un détenteur de l'action perçoit ce dividende en
    plus de l'appréciation du prix, donc le prix seul ne peut pas driver au
    taux sans risque complet r — sinon on créerait un arbitrage (détenir
    l'action rapporterait strictement plus que le taux sans risque, dividende
    inclus). Le drift du PRIX est donc r - q (`taux_dividende` = q), le
    dividende étant retranché comme un "rendement" versé séparément du prix.

    Retourne une matrice numpy de forme (nombre_simulations, nombre_pas + 1),
    la colonne 0 correspondant à t=0 (spot_initial) pour chaque trajectoire.
    """
    rng = np.random.default_rng(graine)

    # Nombre total de pas de temps sur la durée de vie du produit et pas de
    # temps élémentaire (ex : 3 ans x 252 pas/an = 756 pas, dt = 1/252)
    nombre_pas = round(maturite_annees * nombre_pas_par_an)
    dt = 1.0 / nombre_pas_par_an

    # Tous les chocs gaussiens d'un coup : matrice (N simulations x nombre_pas)
    chocs = rng.standard_normal((nombre_simulations, nombre_pas))

    # Rendements log sur chaque pas de temps, sous la mesure risque-neutre
    # (drift r - q - sigma^2/2, diffusion sigma * sqrt(dt))
    rendements_log = (
        taux_sans_risque - taux_dividende - 0.5 * volatilite**2
    ) * dt + volatilite * np.sqrt(dt) * chocs

    # Cumul des rendements log le long du temps (axis=1) pour obtenir
    # log(S_t / S_0) à chaque pas, pour toutes les trajectoires à la fois
    log_cumules = np.cumsum(rendements_log, axis=1)

    # On préfixe une colonne de zéros pour représenter t=0 (log-rendement nul)
    log_cumules = np.hstack([np.zeros((nombre_simulations, 1)), log_cumules])

    # Prix = spot_initial * exp(log-rendement cumulé), toujours en matriciel
    trajectoires = spot_initial * np.exp(log_cumules)

    return trajectoires


def extraire_prix_observations(
    trajectoires, maturite_annees, frequence_observations_par_an, nombre_pas_par_an
):
    """
    Extrait, pour chaque trajectoire simulée, uniquement les prix aux dates
    d'observation du produit (ex : annuelles) parmi les pas de temps fins
    de la simulation (ex : quotidiens à 252 pas/an) : c'est uniquement à
    ces dates que les barrières (rappel, coupon) sont vérifiées, pas à
    chaque pas de la simulation.

    Retourne une matrice (N simulations, nombre_observations).
    """
    nb_observations = round(maturite_annees * frequence_observations_par_an)

    # Dates d'observation en années (ex : 1.0, 2.0, 3.0 pour de l'annuel sur
    # 3 ans), converties en index de colonne dans la matrice de trajectoires
    # simulée au pas fin
    dates_observations_annees = np.arange(1, nb_observations + 1) / frequence_observations_par_an
    indices_pas = np.round(dates_observations_annees * nombre_pas_par_an).astype(int)

    # Les dates d'observation ci-dessus sont dérivées de nb_observations
    # (un entier obtenu par arrondi), pas directement de `maturite_annees` :
    # si celle-ci n'est pas un multiple exact de 1/frequence_observations_par_an
    # (ex : une maturité raccourcie de quelques jours pour un calcul de
    # theta, cf. greeks/greeks.py), le dernier index calculé peut dépasser
    # de un pas le nombre de colonnes réellement simulées. On le ramène au
    # dernier pas disponible plutôt que de lever une IndexError : l'écart
    # est au plus 1/nombre_pas_par_an d'année, négligeable devant l'usage
    # visé (bump de plusieurs jours au minimum).
    indices_pas = np.clip(indices_pas, 0, trajectoires.shape[1] - 1)

    # Sélection matricielle directe des colonnes correspondant aux dates
    # d'observation, pour toutes les trajectoires simultanément
    return trajectoires[:, indices_pas]


def pricer_autocall(
    nombre_simulations,
    spot_initial,
    taux_sans_risque,
    volatilite,
    params_autocall,
    nombre_pas_par_an=252,
    graine=None,
    spot_reference_barrieres=None,
    retourner_details=False,
    taux_dividende=0.0,
):
    """
    Price un Phoenix Autocall par Monte Carlo.

    Paramètres
    ----------
    nombre_simulations : int
        Nombre de trajectoires Monte Carlo à simuler.
    spot_initial : float
        Niveau de départ de la diffusion simulée du sous-jacent.
    taux_sans_risque : float
        Taux sans risque annualisé, utilisé à la fois comme drift
        risque-neutre de la simulation et comme taux d'actualisation.
    volatilite : float
        Volatilité annualisée du sous-jacent.
    taux_dividende : float
        Rendement du dividende annualisé du sous-jacent (ex : ~0.0035 pour
        AAPL, cf. data/market_data.recuperer_dividende_yield). Réduit le
        drift risque-neutre de la simulation (r - q au lieu de r) : une
        action qui verse un dividende s'apprécie moins vite en moyenne que
        le taux sans risque, la différence étant restituée au détenteur
        sous forme de dividende plutôt que de plus-value. Par défaut 0.0
        (pas de dividende).
    params_autocall : dict
        Paramètres du produit transmis à `PhoenixAutocall` (tous les
        paramètres du constructeur sauf `spot_initial`) : barriere_rappel,
        barriere_protection, barriere_coupon, coupon_taux, maturite_annees,
        frequence_observations_par_an, notional.
    nombre_pas_par_an : int
        Nombre de pas de temps par an pour la simulation du sous-jacent
        (finesse de la trajectoire, ex : 252 pour du quotidien).
    graine : int ou None
        Graine du générateur aléatoire, pour la reproductibilité.
    spot_reference_barrieres : float ou None
        Niveau par rapport auquel les barrières (rappel, coupon,
        protection) sont exprimées, c'est-à-dire le spot de fixing à
        l'émission du produit. Par défaut (None), on utilise `spot_initial`
        (cas normal : on price le produit à l'émission). Ce paramètre
        distinct existe pour le calcul du delta par bump-and-reprice
        (cf. greeks/greeks.py) : quand on fait varier `spot_initial` pour
        estimer une sensibilité, il faut garder les barrières fixes au
        niveau de fixing d'origine du trade. Si on les laissait bouger avec
        `spot_initial` (ce que ferait la valeur par défaut), les barrières
        étant définies en ratio de `spot_initial`, le prix en % du
        notionnel ne dépendrait plus du tout du niveau absolu du spot — le
        delta calculé serait alors systématiquement nul, quel que soit le
        bump.
    retourner_details : bool
        Si True, ajoute au dict retourné la clé
        `valeurs_actualisees_pct_notionnel` (array de longueur
        `nombre_simulations`, la valeur actualisée individuelle de chaque
        trajectoire, avant moyenne) : utile pour visualiser la distribution
        complète des prix (ex : histogramme), pas seulement sa moyenne.

    Retourne
    -------
    dict avec les clés :
        prix_moyen_pct_notionnel : prix moyen actualisé, en % du notionnel
        intervalle_confiance_95 : tuple (borne_basse, borne_haute) à 95%
        erreur_standard : erreur standard Monte Carlo, en % du notionnel
        probabilite_rappel_par_date : array, proba de rappel anticipé à
            chaque date d'observation avant la maturité (longueur
            nb_observations - 1 ; la dernière date d'observation coïncide
            avec la maturité et n'est donc pas comptée comme un rappel
            "anticipé", même si le produit peut y être remboursé au même
            titre qu'un rappel)
        probabilite_perte_capital : proba de subir une perte en capital
            à maturité
    """
    # Barrières exprimées par rapport au spot de fixing d'origine (voir
    # explication du paramètre `spot_reference_barrieres` ci-dessus)
    if spot_reference_barrieres is None:
        spot_reference_barrieres = spot_initial

    # Construction du produit : ses barrières restent fixes au niveau de
    # fixing d'origine, indépendamment du spot de départ de la diffusion
    produit = PhoenixAutocall(spot_initial=spot_reference_barrieres, **params_autocall)

    # Étape 1 : simulation vectorisée des trajectoires du sous-jacent
    trajectoires = simuler_trajectoires_gbm(
        nombre_simulations,
        spot_initial,
        taux_sans_risque,
        volatilite,
        produit.maturite_annees,
        nombre_pas_par_an,
        graine,
        taux_dividende=taux_dividende,
    )

    # Étape 2 : on ne garde que les prix aux dates d'observation du produit
    prix_observations = extraire_prix_observations(
        trajectoires,
        produit.maturite_annees,
        produit.frequence_observations_par_an,
        nombre_pas_par_an,
    )

    # Étape 3 : calcul du payoff trajectoire par trajectoire. Le payoff est
    # intrinsèquement séquentiel (le rappel anticipé dépend de l'historique
    # du chemin, cf. engine/payoff.py), on réutilise donc directement la
    # classe PhoenixAutocall pour chaque trajectoire simulée.
    valeurs_actualisees = np.empty(nombre_simulations)
    dates_arret = np.empty(nombre_simulations, dtype=int)
    capitaux_proteges = np.empty(nombre_simulations, dtype=bool)

    for i in range(nombre_simulations):
        montant, date_arret, protege = produit.calculer_payoff(prix_observations[i])

        # Actualisation du flux perçu à la date d'arrêt jusqu'à aujourd'hui,
        # au taux sans risque
        temps_actualisation = (date_arret + 1) / produit.frequence_observations_par_an
        valeurs_actualisees[i] = montant * np.exp(-taux_sans_risque * temps_actualisation)

        dates_arret[i] = date_arret
        capitaux_proteges[i] = protege

    # Étape 4 : prix Monte Carlo = moyenne des flux actualisés, en % du notionnel
    prix_moyen = valeurs_actualisees.mean() / produit.notional * 100

    # Erreur standard Monte Carlo (écart-type / racine(N)) et intervalle de
    # confiance à 95% (+/- 1.96 erreurs standards, approximation normale)
    erreur_standard = (
        valeurs_actualisees.std(ddof=1) / np.sqrt(nombre_simulations) / produit.notional * 100
    )
    intervalle_confiance_95 = (
        prix_moyen - 1.96 * erreur_standard,
        prix_moyen + 1.96 * erreur_standard,
    )

    # Étape 5 : probabilité de rappel anticipé à chaque date d'observation
    # avant la maturité (proportion des trajectoires arrêtées à cette date)
    probabilite_rappel_par_date = np.array(
        [np.mean(dates_arret == i) for i in range(produit.nb_observations - 1)]
    )

    # Étape 6 : probabilité de perte en capital à maturité (capital non
    # protégé ne peut survenir que si le produit est allé jusqu'à maturité)
    probabilite_perte_capital = np.mean(~capitaux_proteges)

    resultat = {
        "prix_moyen_pct_notionnel": prix_moyen,
        "intervalle_confiance_95": intervalle_confiance_95,
        "erreur_standard": erreur_standard,
        "probabilite_rappel_par_date": probabilite_rappel_par_date,
        "probabilite_perte_capital": probabilite_perte_capital,
    }

    if retourner_details:
        # Distribution complète des valeurs actualisées par simulation, en
        # % du notionnel (utile par ex. pour tracer un histogramme des prix)
        resultat["valeurs_actualisees_pct_notionnel"] = valeurs_actualisees / produit.notional * 100

    return resultat


if __name__ == "__main__":
    # Exemple d'utilisation avec des paramètres réalistes de pricing et le
    # produit de référence du projet : action Apple Inc. (AAPL), spot
    # ~309.42 (dernier prix récupéré via Twelve Data), rappel 100%,
    # coupon 70%, protection 60%, coupon 8%/an, maturité 7 ans, observations
    # ANNUELLES (7 dates d'observation, fin d'année 1 à 7). La trajectoire
    # sous-jacente est simulée à un pas fin (252 pas/an, cf. nombre_pas_par_an
    # ci-dessous) pour la précision de la diffusion, mais les barrières de
    # rappel et de coupon ne sont vérifiées qu'à ces 7 dates annuelles.
    # barriere_coupon > barriere_protection : deux paramètres indépendants,
    # cf. engine/payoff.py pour la zone intermédiaire que cet écart ouvre.
    #
    # taux_dividende = 0.35% : rendement du dividende annuel prospectif
    # d'AAPL (Twelve Data, endpoint /statistics, forward_annual_dividend_yield,
    # relevé le 23/08/2026 — https://twelvedata.com, plan gratuit).
    params_autocall = dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=7,
        frequence_observations_par_an=1,
        notional=100,
    )

    resultats = pricer_autocall(
        nombre_simulations=10_000,
        spot_initial=309.42,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=0.0035,
        params_autocall=params_autocall,
        nombre_pas_par_an=252,
        graine=42,
    )

    print("=== Pricing Monte Carlo du Phoenix Autocall ===")
    print(f"Prix moyen actualisé : {resultats['prix_moyen_pct_notionnel']:.2f}% du notionnel")

    borne_basse, borne_haute = resultats["intervalle_confiance_95"]
    print(f"Intervalle de confiance 95% : [{borne_basse:.2f}%, {borne_haute:.2f}%]")
    print(f"Erreur standard Monte Carlo : {resultats['erreur_standard']:.3f}%")

    print("\nProbabilité de rappel anticipé par date d'observation :")
    for i, proba in enumerate(resultats["probabilite_rappel_par_date"], start=1):
        print(f"  Date {i} : {proba:.2%}")

    print(f"\nProbabilité de perte en capital à maturité : {resultats['probabilite_perte_capital']:.2%}")
