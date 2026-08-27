"""Simulation du delta-hedging dynamique du desk sur un Phoenix Autocall."""

import sys
from pathlib import Path

# Permet d'importer `engine` et `pricing` que ce fichier soit exécuté
# directement (python hedging/delta_hedging.py) ou importé comme module.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

from engine.payoff import PhoenixAutocall
from pricing.monte_carlo import pricer_autocall, simuler_trajectoires_gbm

# Graine fixe utilisée pour TOUTES les repricings locaux (bump up/down, et
# d'une date de rebalancing à l'autre). L'utilisation de nombres aléatoires
# communs isole l'effet du spot/du temps du bruit Monte Carlo et donne une
# série de delta lisse dans le temps, au lieu d'un delta qui "saute" à
# chaque date uniquement à cause du tirage aléatoire du repricing interne.
GRAINE_PRICING_LOCALE_DEFAUT = 20260821


def _nombre_observations_restantes(params_autocall, temps_ecoule_annees):
    """Nombre de dates d'observation du produit strictement postérieures à `temps_ecoule_annees`."""
    nb_observations = round(params_autocall["maturite_annees"] * params_autocall["frequence_observations_par_an"])
    dates_observations = np.arange(1, nb_observations + 1) / params_autocall["frequence_observations_par_an"]
    return int(np.sum(dates_observations > temps_ecoule_annees + 1e-9))


def _prix_reliquat(
    spot_actuel,
    spot_reference_origine,
    temps_ecoule_annees,
    params_autocall,
    taux_sans_risque,
    volatilite,
    nombre_simulations_pricing_locale,
    graine_pricing_locale,
    taux_dividende=0.0,
):
    """
    Reprice le reliquat du produit (les dates d'observation encore à venir)
    à partir d'aujourd'hui, en % du notionnel. Les barrières restent
    ancrées au spot de fixing d'origine (`spot_reference_origine`), pas au
    spot actuel : le produit déjà émis ne "change pas de barrières" au
    fil du temps, seul le sous-jacent bouge.

    Simplification (cf. commentaires en bas de fichier) : le reliquat est
    traité comme un mini Phoenix Autocall dont les dates d'observation
    restantes sont régulièrement espacées à partir d'aujourd'hui (et non à
    la date exacte de la prochaine observation du produit d'origine), ce
    qui est suffisant pour une estimation de delta/valeur mais introduit
    une petite approximation en cours de période.
    """
    nb_restantes = _nombre_observations_restantes(params_autocall, temps_ecoule_annees)
    if nb_restantes <= 0:
        return 0.0

    params_reliquat = dict(params_autocall)
    params_reliquat["maturite_annees"] = nb_restantes / params_autocall["frequence_observations_par_an"]

    # Astuce de performance : puisque le payoff ne dépend que des prix aux
    # dates d'observation (cf. engine/payoff.py), simuler UN pas par
    # période restante suffit à obtenir exactement la même distribution
    # qu'une diffusion fine — inutile de repayer le coût d'une simulation
    # quotidienne à chaque date de rebalancing.
    resultat = pricer_autocall(
        nombre_simulations=nombre_simulations_pricing_locale,
        spot_initial=spot_actuel,
        taux_sans_risque=taux_sans_risque,
        volatilite=volatilite,
        params_autocall=params_reliquat,
        nombre_pas_par_an=params_autocall["frequence_observations_par_an"],
        graine=graine_pricing_locale,
        spot_reference_barrieres=spot_reference_origine,
        taux_dividende=taux_dividende,
    )
    return resultat["prix_moyen_pct_notionnel"]


def _delta_local(
    spot_actuel,
    spot_reference_origine,
    temps_ecoule_annees,
    params_autocall,
    taux_sans_risque,
    volatilite,
    nombre_simulations_pricing_locale,
    graine_pricing_locale,
    bump=0.01,
    taux_dividende=0.0,
):
    """
    Delta local (à la date courante, pas seulement à l'émission) par
    bump-and-reprice du reliquat du produit, exprimé en nombre d'unités du
    sous-jacent à détenir pour couvrir une note de `notional` donné.
    """
    if _nombre_observations_restantes(params_autocall, temps_ecoule_annees) <= 0:
        return 0.0

    spot_up = spot_actuel * (1 + bump)
    spot_down = spot_actuel * (1 - bump)

    prix_up = _prix_reliquat(
        spot_up, spot_reference_origine, temps_ecoule_annees, params_autocall,
        taux_sans_risque, volatilite, nombre_simulations_pricing_locale, graine_pricing_locale,
        taux_dividende=taux_dividende,
    )
    prix_down = _prix_reliquat(
        spot_down, spot_reference_origine, temps_ecoule_annees, params_autocall,
        taux_sans_risque, volatilite, nombre_simulations_pricing_locale, graine_pricing_locale,
        taux_dividende=taux_dividende,
    )

    # Sensibilité en % du notionnel par unité de spot, convertie en nombre
    # d'unités du sous-jacent : d(valeur en devise)/dS est, par construction
    # de la réplication de Black-Scholes, exactement le nombre de parts du
    # sous-jacent à détenir pour être localement couvert.
    delta_pct_notionnel = (prix_up - prix_down) / (2 * spot_actuel * bump)
    return delta_pct_notionnel / 100 * params_autocall["notional"]


def simuler_hedging(
    trajectoire_prix,
    params_autocall,
    taux_sans_risque,
    volatilite,
    frequence_rebalancing_par_an,
    nombre_pas_par_an=252,
    nombre_simulations_pricing_locale=500,
    graine_pricing_locale=GRAINE_PRICING_LOCALE_DEFAUT,
    bump=0.01,
    taux_dividende=0.0,
):
    """
    Simule la stratégie de delta-hedging dynamique du desk sur UNE
    trajectoire déjà simulée du sous-jacent.

    Le desk a vendu la note au client (encaissé le prix théorique à
    l'émission) et se couvre en détenant `delta` unités du sous-jacent,
    rééquilibrées à intervalles réguliers (`frequence_rebalancing_par_an`),
    le solde de cash étant placé/emprunté au taux sans risque. À la date
    de rappel anticipé ou de maturité, le desk solde sa position en actions
    et paie le payoff au client.

    Note : la volatilité n'apparaît pas dans la signature suggérée par
    l'énoncé, mais elle est indispensable pour calculer un delta local (on
    ne peut pas repricer une option sans hypothèse de volatilité) — elle a
    donc été ajoutée comme paramètre explicite.

    Paramètres
    ----------
    trajectoire_prix : array numpy
        Une trajectoire fine du sous-jacent (issue de
        `simuler_trajectoires_gbm`), de spot_initial (indice 0) à maturité.
    params_autocall : dict
        Paramètres du produit (sans spot_initial ; celui-ci est déduit de
        `trajectoire_prix[0]`).
    taux_sans_risque, volatilite : float
        Hypothèses de marché du desk pour le pricing/hedging (ici, les
        mêmes que celles utilisées pour simuler la trajectoire réalisée :
        le desk "a le bon modèle", seul le rebalancing discret crée du
        risque résiduel).
    taux_dividende : float
        Rendement du dividende annualisé du sous-jacent (ex : ~0.0035 pour
        AAPL). Utilisé à la fois pour le repricing du reliquat (drift r - q,
        cf. pricing/monte_carlo.py) et pour créditer le dividende perçu sur
        la position en actions détenue par le desk entre deux dates de
        rebalancing : sans ce second point, la réplication serait
        systématiquement biaisée par rapport au prix risque-neutre, qui
        suppose implicitement ce dividende perçu et réinvesti.
    frequence_rebalancing_par_an : int
        Nombre de rééquilibrages du delta par an (ex : 52 pour hebdomadaire).
    nombre_pas_par_an : int
        Doit correspondre à la finesse de `trajectoire_prix`.
    nombre_simulations_pricing_locale : int
        Nombre de simulations Monte Carlo utilisées pour repricer le
        reliquat à chaque date de rebalancing (volontairement modeste :
        c'est un calcul répété à chaque date, la précision est secondaire
        par rapport à la rapidité pour cette version pédagogique).
    graine_pricing_locale : int
        Graine partagée par tous les repricings locaux (cf. commentaire du
        module).
    bump : float
        Amplitude relative du bump spot pour le calcul du delta local.

    Retourne
    -------
    dict avec les clés :
        temps : array des dates de rebalancing (en années, 0 = émission)
        delta : array de la position en delta (nombre d'unités du
            sous-jacent détenues) à chaque date
        valeur_portefeuille : array de la valeur du portefeuille de
            couverture (cash + actions) à chaque date
        pnl : array du P&L cumulé de la stratégie de hedging (valeur du
            portefeuille moins le prix théorique encaissé à l'émission)
        pnl_final : P&L final, une fois le payoff payé au client (dernière
            valeur de `pnl`)
        montant_payoff : montant effectivement payé au client
        date_arret_annees : date (en années) de rappel anticipé ou de maturité
        capital_protege : bool, capital protégé ou perte en capital
        prix_theorique_initial_pct : prix théorique à l'émission, % du notionnel
    """
    spot_initial = trajectoire_prix[0]
    notional = params_autocall["notional"]
    frequence_observations_par_an = params_autocall["frequence_observations_par_an"]
    maturite_annees = params_autocall["maturite_annees"]
    nb_observations = round(maturite_annees * frequence_observations_par_an)

    produit = PhoenixAutocall(spot_initial=spot_initial, **params_autocall)

    # Dates et indices (dans la trajectoire fine) des observations du
    # produit, et payoff réellement obtenu sur cette trajectoire
    dates_observations = np.arange(1, nb_observations + 1) / frequence_observations_par_an
    indices_observations = np.round(dates_observations * nombre_pas_par_an).astype(int)
    prix_observations = trajectoire_prix[indices_observations]

    montant_payoff, date_arret_idx, capital_protege = produit.calculer_payoff(prix_observations)
    temps_terminaison = dates_observations[date_arret_idx]
    index_terminaison = indices_observations[date_arret_idx]

    # Dates de rebalancing (hors t=0, ajouté séparément), tronquées à la
    # date de terminaison du produit (inutile de couvrir après coup)
    nb_rebalancing_total = round(maturite_annees * frequence_rebalancing_par_an)
    dates_rebalancing = np.arange(1, nb_rebalancing_total + 1) / frequence_rebalancing_par_an
    dates_rebalancing = dates_rebalancing[dates_rebalancing <= temps_terminaison + 1e-9]
    indices_rebalancing = np.round(dates_rebalancing * nombre_pas_par_an).astype(int)

    # On s'assure que la toute dernière étape tombe exactement sur la date
    # de terminaison (prix exact auquel le payoff est réellement calculé)
    indices_rebalancing = np.unique(np.append(indices_rebalancing, index_terminaison))
    indices_rebalancing = indices_rebalancing[indices_rebalancing <= index_terminaison]

    kwargs_pricing_locale = dict(
        params_autocall=params_autocall,
        taux_sans_risque=taux_sans_risque,
        volatilite=volatilite,
        nombre_simulations_pricing_locale=nombre_simulations_pricing_locale,
        graine_pricing_locale=graine_pricing_locale,
        taux_dividende=taux_dividende,
    )

    # --- Initialisation à l'émission (t=0) ---------------------------------
    prix_theorique_initial_pct = _prix_reliquat(
        spot_initial, spot_initial, 0.0, **kwargs_pricing_locale
    )
    valeur_theorique_initiale = prix_theorique_initial_pct / 100 * notional

    delta_0 = _delta_local(spot_initial, spot_initial, 0.0, **kwargs_pricing_locale, bump=bump)

    # Le desk encaisse le prix théorique du client, puis achète delta_0
    # unités du sous-jacent : le solde de cash restant est ce qu'il reste
    # à financer/placer.
    cash = valeur_theorique_initiale - delta_0 * spot_initial
    position_delta = delta_0
    temps_precedent = 0.0
    spot_precedent = spot_initial

    temps_serie = [0.0]
    delta_serie = [delta_0]
    valeur_portefeuille_serie = [cash + position_delta * spot_initial]
    pnl_serie = [valeur_portefeuille_serie[-1] - valeur_theorique_initiale]

    # --- Boucle de rebalancing ----------------------------------------------
    for index_i in indices_rebalancing:
        temps_i = index_i / nombre_pas_par_an
        spot_i = trajectoire_prix[index_i]
        dt = temps_i - temps_precedent

        # Le cash accumule (ou paie) des intérêts au taux sans risque
        # depuis le dernier rebalancing
        cash *= np.exp(taux_sans_risque * dt)

        # Le desk détient physiquement `position_delta` actions depuis la
        # date précédente : il perçoit le dividende sur cette position
        # (approximé en continu, base spot_precedent). Sans ce crédit, la
        # réplication serait systématiquement déficitaire par rapport au
        # prix risque-neutre du reliquat, qui suppose ce dividende perçu.
        cash += position_delta * spot_precedent * taux_dividende * dt

        est_terminaison = index_i == index_terminaison
        if est_terminaison:
            # Le produit s'arrête ici : on solde toute la position en
            # actions et on paie le payoff au client. Le P&L de hedging
            # n'est presque jamais exactement nul : cf. les commentaires
            # en bas de fichier pour l'intuition (rebalancing discret, gap
            # risk près des barrières, coûts de transaction non modélisés).
            nouveau_delta = 0.0
        else:
            nouveau_delta = _delta_local(spot_i, spot_initial, temps_i, **kwargs_pricing_locale, bump=bump)

        # Achat/vente d'actions pour passer de l'ancienne à la nouvelle
        # position en delta, au prix courant du sous-jacent
        cash -= (nouveau_delta - position_delta) * spot_i
        position_delta = nouveau_delta

        if est_terminaison:
            # Règlement du payoff au client à la date de rappel/maturité :
            # une fois payé, il ne reste plus rien à devoir (valeur du
            # reliquat = 0), donc le P&L final est directement ce qu'il
            # reste dans le portefeuille après ce règlement.
            cash -= montant_payoff
            valeur_reliquat = 0.0
        else:
            # Valeur actuelle du reliquat (repricing Monte Carlo), pour
            # comparer le portefeuille de couverture à ce qu'il "devrait"
            # valoir aujourd'hui s'il répliquait parfaitement le produit —
            # c'est l'écart entre les deux qui constitue le vrai P&L de
            # hedging (et pas un écart par rapport au prix payé à
            # l'émission, qui évolue lui-même dans le temps).
            valeur_reliquat = _prix_reliquat(spot_i, spot_initial, temps_i, **kwargs_pricing_locale) / 100 * notional

        valeur_portefeuille = cash + position_delta * spot_i

        temps_serie.append(temps_i)
        delta_serie.append(position_delta)
        valeur_portefeuille_serie.append(valeur_portefeuille)
        pnl_serie.append(valeur_portefeuille - valeur_reliquat)

        temps_precedent = temps_i
        spot_precedent = spot_i

    return {
        "temps": np.array(temps_serie),
        "delta": np.array(delta_serie),
        "valeur_portefeuille": np.array(valeur_portefeuille_serie),
        "pnl": np.array(pnl_serie),
        "pnl_final": pnl_serie[-1],
        "montant_payoff": montant_payoff,
        "date_arret_annees": temps_terminaison,
        "capital_protege": capital_protege,
        "prix_theorique_initial_pct": prix_theorique_initial_pct,
    }


def simuler_hedging_multi(
    nombre_simulations,
    params_pricing,
    params_autocall,
    frequence_rebalancing_par_an,
    nombre_simulations_pricing_locale=500,
    graine_pricing_locale=GRAINE_PRICING_LOCALE_DEFAUT,
    afficher_progression=False,
):
    """
    Applique `simuler_hedging` sur N trajectoires Monte Carlo indépendantes,
    pour visualiser la distribution du P&L final de la stratégie de
    hedging — le risque résiduel de couverture ("gap risk") qui subsiste
    malgré un hedging dynamique, à cause du rebalancing discret et des
    sauts de payoff aux barrières.

    Paramètres
    ----------
    nombre_simulations : int
        Nombre de trajectoires (chemins du desk) à simuler.
    params_pricing : dict
        spot_initial, taux_sans_risque, volatilite, et optionnellement
        nombre_pas_par_an, graine, taux_dividende (pour la simulation des
        trajectoires sous-jacentes).
    params_autocall : dict
        Paramètres du produit (sans spot_initial).
    frequence_rebalancing_par_an : int
    nombre_simulations_pricing_locale, graine_pricing_locale :
        Transmis à `simuler_hedging` (cf. sa docstring).
    afficher_progression : bool
        Si True, affiche un message tous les 10% de simulations traitées
        (ce calcul peut prendre du temps : un repricing Monte Carlo est
        effectué à chaque date de rebalancing de chaque trajectoire).

    Retourne
    -------
    dict avec les clés :
        pnl_finaux : array des P&L finaux, un par trajectoire
        pnl_moyen, pnl_ecart_type : moyenne et écart-type du P&L final
        percentile_5, percentile_95 : bornes de l'intervalle à 90% du P&L
        proportion_capital_protege : proportion de trajectoires où le
            capital a été protégé
    """
    params_pricing = dict(params_pricing)
    spot_initial = params_pricing.pop("spot_initial")
    taux_sans_risque = params_pricing["taux_sans_risque"]
    volatilite = params_pricing["volatilite"]
    taux_dividende = params_pricing.pop("taux_dividende", 0.0)
    nombre_pas_par_an = params_pricing.pop("nombre_pas_par_an", 252)
    graine = params_pricing.pop("graine", None)

    trajectoires = simuler_trajectoires_gbm(
        nombre_simulations,
        spot_initial,
        taux_sans_risque,
        volatilite,
        params_autocall["maturite_annees"],
        nombre_pas_par_an,
        graine,
        taux_dividende=taux_dividende,
    )

    pnl_finaux = np.empty(nombre_simulations)
    capitaux_proteges = np.empty(nombre_simulations, dtype=bool)

    dixieme = max(nombre_simulations // 10, 1)
    for i in range(nombre_simulations):
        resultat = simuler_hedging(
            trajectoires[i],
            params_autocall,
            taux_sans_risque,
            volatilite,
            frequence_rebalancing_par_an,
            nombre_pas_par_an=nombre_pas_par_an,
            nombre_simulations_pricing_locale=nombre_simulations_pricing_locale,
            graine_pricing_locale=graine_pricing_locale,
            taux_dividende=taux_dividende,
        )
        pnl_finaux[i] = resultat["pnl_final"]
        capitaux_proteges[i] = resultat["capital_protege"]

        if afficher_progression and (i + 1) % dixieme == 0:
            print(f"  simuler_hedging_multi : {i + 1}/{nombre_simulations} trajectoires traitées")

    return {
        "pnl_finaux": pnl_finaux,
        "pnl_moyen": pnl_finaux.mean(),
        "pnl_ecart_type": pnl_finaux.std(ddof=1),
        "percentile_5": np.percentile(pnl_finaux, 5),
        "percentile_95": np.percentile(pnl_finaux, 95),
        "proportion_capital_protege": capitaux_proteges.mean(),
    }


if __name__ == "__main__":
    import time

    # Produit et hypothèses de marché de référence du projet : action Apple
    # Inc. (AAPL), spot 309.42 (dernier prix récupéré via Twelve Data),
    # rappel 100%, coupon 70%, protection 60%, coupon 8%/an, maturité 7 ans,
    # observations annuelles, vol 20%, taux sans risque 3%, taux de
    # dividende 0.35% (dividende prospectif AAPL, Twelve Data /statistics,
    # relevé le 23/08/2026).
    params_autocall = dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=7,
        frequence_observations_par_an=1,
        notional=100,
    )

    SPOT_INITIAL = 309.42
    TAUX_DIVIDENDE = 0.0035
    FREQUENCE_REBALANCING_HEBDOMADAIRE = 52

    # --- Exemple 1 : hedging sur une seule trajectoire, rebalancing hebdomadaire
    trajectoire_unique = simuler_trajectoires_gbm(
        nombre_simulations=1,
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=0.03,
        volatilite=0.20,
        maturite_annees=7,
        nombre_pas_par_an=252,
        graine=7,
        taux_dividende=TAUX_DIVIDENDE,
    )[0]

    debut = time.time()
    resultat = simuler_hedging(
        trajectoire_unique,
        params_autocall,
        taux_sans_risque=0.03,
        volatilite=0.20,
        frequence_rebalancing_par_an=FREQUENCE_REBALANCING_HEBDOMADAIRE,
        taux_dividende=TAUX_DIVIDENDE,
    )
    duree = time.time() - debut

    print("=== Hedging sur une trajectoire (rebalancing hebdomadaire) ===")
    print(f"Temps de calcul : {duree:.1f}s pour {len(resultat['temps'])} dates de rebalancing")
    print(f"Prix théorique à l'émission : {resultat['prix_theorique_initial_pct']:.2f}% du notionnel")
    print(f"Date de terminaison : année {resultat['date_arret_annees']:.2f}")
    print(f"Montant payé au client : {resultat['montant_payoff']:.2f}")
    print(f"Capital protégé : {resultat['capital_protege']}")
    print(f"P&L final de hedging : {resultat['pnl_final']:+.2f} (sur un notionnel de {params_autocall['notional']})")

    # --- Exemple 2 : distribution du P&L de hedging sur plusieurs trajectoires
    params_pricing = dict(
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=TAUX_DIVIDENDE,
        nombre_pas_par_an=252,
        graine=42,
    )

    debut = time.time()
    stats = simuler_hedging_multi(
        nombre_simulations=100,
        params_pricing=params_pricing,
        params_autocall=params_autocall,
        frequence_rebalancing_par_an=FREQUENCE_REBALANCING_HEBDOMADAIRE,
        afficher_progression=True,
    )
    duree = time.time() - debut

    print("\n=== Distribution du P&L de hedging (100 trajectoires, rebalancing hebdomadaire) ===")
    print(f"Temps de calcul : {duree:.1f}s")
    print(f"P&L moyen : {stats['pnl_moyen']:+.2f}")
    print(f"Écart-type du P&L : {stats['pnl_ecart_type']:.2f}")
    print(f"Intervalle à 90% (percentiles 5/95) : [{stats['percentile_5']:+.2f}, {stats['percentile_95']:+.2f}]")
    print(f"Proportion de trajectoires avec capital protégé : {stats['proportion_capital_protege']:.1%}")

    # --- Intuition : pourquoi le P&L de hedging n'est jamais parfaitement nul
    #
    # 1. Rebalancing discret : le vrai delta bouge en continu avec le spot,
    #    mais on ne le recalcule et rééquilibre le portefeuille qu'à des
    #    dates espacées (ici, chaque semaine). Entre deux dates, le
    #    portefeuille reste couvert avec l'ANCIEN delta pendant que le
    #    "bon" delta a déjà bougé : cet écart crée un P&L résiduel à
    #    chaque période, positif ou négatif selon le sens du mouvement du
    #    spot et la convexité (gamma) locale du produit.
    #
    # 2. Gap risk près des barrières : le payoff du Phoenix Autocall
    #    contient des sauts de valeur aux barrières (rappel, coupon,
    #    protection). Juste à côté d'une barrière, le delta varie donc
    #    très vite avec le spot (gamma élevé, cf. greeks/greeks.py). Si le
    #    spot franchit une barrière ENTRE deux dates de rebalancing (un
    #    "gap"), le desk se retrouve avec une position couverte pour
    #    l'ancien régime de payoff au moment même où celui-ci bascule
    #    brutalement : la perte de couverture associée peut être
    #    importante et n'est pas rattrapable a posteriori, contrairement
    #    au risque de rebalancing "ordinaire" qui se moyenne dans le temps.
    #
    # 3. Coûts de transaction non modélisés : dans cette version simple,
    #    chaque achat/vente d'actions lors du rebalancing est supposé sans
    #    frais (pas de bid-ask spread, pas de commission). En réalité,
    #    rééquilibrer plus souvent réduit le risque de rebalancing (1) mais
    #    augmente les coûts de transaction cumulés — un vrai desk cherche
    #    un compromis entre les deux, absent de cette simulation.
    #
    # 4. Bruit numérique du delta local lui-même : le delta à chaque date
    #    est estimé par un repricing Monte Carlo avec un nombre de
    #    simulations volontairement réduit (nombre_simulations_pricing_locale)
    #    pour rester rapide, ce qui ajoute un peu de bruit d'estimation en
    #    plus du "vrai" risque de couverture ci-dessus.
