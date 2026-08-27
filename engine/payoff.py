"""Logique de payoff d'un produit structuré Phoenix Autocall."""

import numpy as np


class PhoenixAutocall:
    """
    Représente un produit structuré de type Phoenix Autocall.

    À chaque date d'observation (ex : annuelle, trimestrielle... selon
    `frequence_observations_par_an`), on vérifie dans l'ordre :
      1. La barrière de rappel : si le sous-jacent est au-dessus, le produit
         est remboursé par anticipation (capital + coupon de la période en
         cours) et s'arrête là.
      2. La barrière de coupon : si le sous-jacent est au-dessus (mais sous
         la barrière de rappel), un coupon conditionnel est versé et le
         produit continue jusqu'à la date suivante.
      3. À la toute dernière date d'observation (maturité), si le produit
         n'a jamais été rappelé, on vérifie la barrière de protection pour
         déterminer si le capital est rendu intégralement ou si le client
         subit une perte en capital proportionnelle à la baisse du sous-jacent.
    """

    def __init__(
        self,
        spot_initial,
        barriere_rappel,
        barriere_protection,
        barriere_coupon,
        coupon_taux,
        maturite_annees,
        frequence_observations_par_an,
        notional=100,
    ):
        # Niveau du sous-jacent au moment de l'émission (ex : 100)
        self.spot_initial = spot_initial

        # Barrières exprimées en ratio du spot initial (ex : 1.0 = 100%, 0.6 = 60%)
        self.barriere_rappel = barriere_rappel
        self.barriere_protection = barriere_protection
        self.barriere_coupon = barriere_coupon

        # Taux de coupon conditionnel annualisé (ex : 0.08 pour 8%/an)
        self.coupon_taux = coupon_taux

        # Durée de vie du produit et fréquence des observations
        self.maturite_annees = maturite_annees
        self.frequence_observations_par_an = frequence_observations_par_an

        # Montant nominal investi par le client
        self.notional = notional

        # Nombre total de dates d'observation sur la durée de vie du produit
        # (ex : 3 ans x 1 observation/an = 3 dates annuelles,
        #       3 ans x 4 observations/an = 12 dates trimestrielles, etc.)
        self.nb_observations = round(maturite_annees * frequence_observations_par_an)

        # Coupon versé à chaque date d'observation où la barrière de coupon
        # est atteinte : on annualise le taux en le divisant par la fréquence
        self.coupon_periodique = notional * coupon_taux / frequence_observations_par_an

    def calculer_payoff(self, trajectoire_prix):
        """
        Calcule le payoff du produit pour une trajectoire de prix donnée.

        Paramètres
        ----------
        trajectoire_prix : array numpy
            Prix du sous-jacent à chaque date d'observation (une valeur par
            période, ex : par an ou par trimestre selon la fréquence choisie),
            de longueur `self.nb_observations`. Ne contient pas le spot
            initial (celui-ci est un paramètre du constructeur).

        Retourne
        -------
        montant_total : float
            Montant total versé au client (capital + coupons cumulés).
        date_arret : int
            Index de la date d'observation à laquelle le produit s'est
            arrêté (rappel anticipé) ou de la maturité si jamais rappelé.
        capital_protege : bool
            True si le capital a été rendu intégralement, False si le
            client a subi une perte en capital.
        """
        trajectoire_prix = np.asarray(trajectoire_prix, dtype=float)

        if len(trajectoire_prix) != self.nb_observations:
            raise ValueError(
                f"La trajectoire doit contenir {self.nb_observations} prix "
                f"(un par date d'observation), reçu {len(trajectoire_prix)}."
            )

        montant_total = 0.0
        capital_protege = True
        date_arret = self.nb_observations - 1

        for i, prix in enumerate(trajectoire_prix):
            # Ratio du sous-jacent par rapport au spot initial (ex : 1.05 = +5%)
            ratio = prix / self.spot_initial
            derniere_date = i == self.nb_observations - 1

            # Étape 1 : barrière de rappel -> remboursement anticipé
            if ratio >= self.barriere_rappel:
                montant_total += self.notional + self.coupon_periodique
                date_arret = i
                capital_protege = True
                return montant_total, date_arret, capital_protege

            # Étape 2 : barrière de coupon -> coupon versé, le produit continue
            if ratio >= self.barriere_coupon:
                montant_total += self.coupon_periodique

            # Étape 3 : à la maturité, si jamais rappelé, on regarde la
            # barrière de protection pour déterminer le sort du capital
            if derniere_date:
                if ratio >= self.barriere_protection:
                    # Capital protégé : remboursement intégral du nominal
                    montant_total += self.notional
                    capital_protege = True
                else:
                    # Barrière de protection franchie : perte en capital
                    # proportionnelle à la baisse du sous-jacent
                    montant_total += self.notional * ratio
                    capital_protege = False
                date_arret = i

        return montant_total, date_arret, capital_protege


if __name__ == "__main__":
    # Exemple d'utilisation avec le produit de référence du projet, mais en
    # observations annuelles (frequence_observations_par_an=1) plutôt que
    # trimestrielles : action Apple Inc. (AAPL), spot 309.42 (dernier prix
    # récupéré via Twelve Data), rappel 100%, coupon 70%, protection 60%,
    # coupon 8%/an, maturité 7 ans -> 7 dates d'observation.
    #
    # barriere_coupon (70%) > barriere_protection (60%) volontairement : ces
    # deux barrières sont deux paramètres indépendants du constructeur, pas
    # une seule valeur partagée. L'écart entre elles ouvre une vraie zone
    # intermédiaire (illustrée par le scénario 3 ci-dessous) où le capital
    # est protégé à maturité mais où le coupon de cette dernière période
    # n'est PAS versé (ratio sous la barrière de coupon, mais au-dessus de
    # la barrière de protection).
    SPOT_INITIAL = 309.42

    produit = PhoenixAutocall(
        spot_initial=SPOT_INITIAL,
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=7,
        frequence_observations_par_an=1,
        notional=100,
    )

    # Scénario 1 : le sous-jacent progresse et déclenche le rappel dès la
    # 2e année (ratio >= 100%) ; les 5 années suivantes n'ont plus aucun
    # effet, le produit s'est déjà arrêté.
    trajectoire_rappel = SPOT_INITIAL * np.array([0.95, 1.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    montant, date_arret, protege = produit.calculer_payoff(trajectoire_rappel)
    print("Scénario rappel anticipé :")
    print(f"  Montant total versé : {montant:.2f}")
    print(f"  Arrêt à la date (index) : {date_arret}")
    print(f"  Capital protégé : {protege}")
    print()

    # Scénario 2 : le sous-jacent reste toujours au-dessus de la barrière de
    # coupon (70%), sur les 7 années -> coupon versé chaque année, jamais
    # rappelé, capital protégé à maturité
    trajectoire_coupons = SPOT_INITIAL * np.array([0.80, 0.85, 0.90, 0.95, 0.85, 0.90, 0.75])
    montant, date_arret, protege = produit.calculer_payoff(trajectoire_coupons)
    print("Scénario coupons réguliers, capital protégé à maturité :")
    print(f"  Montant total versé : {montant:.2f}")
    print(f"  Arrêt à la date (index) : {date_arret}")
    print(f"  Capital protégé : {protege}")
    print()

    # Scénario 3 (zone intermédiaire) : à maturité (année 7), le sous-jacent
    # est sous la barrière de coupon (70%) mais au-dessus de la barrière de
    # protection (60%) -> pas de coupon cette dernière année, mais le
    # capital reste protégé. Ce scénario n'existe QUE parce que les deux
    # barrières sont distinctes.
    trajectoire_protege_sans_coupon = SPOT_INITIAL * np.array([0.80, 0.85, 0.90, 0.95, 0.85, 0.90, 0.65])
    montant, date_arret, protege = produit.calculer_payoff(trajectoire_protege_sans_coupon)
    print("Scénario capital protégé SANS coupon la dernière année :")
    print(f"  Montant total versé : {montant:.2f}")
    print(f"  Arrêt à la date (index) : {date_arret}")
    print(f"  Capital protégé : {protege}")
    print()

    # Scénario 4 : déclin progressif sur 7 ans, coupons perçus tant que le
    # sous-jacent reste au-dessus de la barrière de coupon puis chute sous
    # la barrière de protection à maturité -> perte en capital
    trajectoire_perte = SPOT_INITIAL * np.array([0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.50])
    montant, date_arret, protege = produit.calculer_payoff(trajectoire_perte)
    print("Scénario perte en capital à maturité :")
    print(f"  Montant total versé : {montant:.2f}")
    print(f"  Arrêt à la date (index) : {date_arret}")
    print(f"  Capital protégé : {protege}")
