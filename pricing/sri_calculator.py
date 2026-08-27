"""
Summary Risk Indicator (SRI) du produit selon la méthodologie PRIIPs
(Commission Delegated Regulation (EU) 2017/653, Annexes II et III).

Le SRI affiché sur le KID (Key Information Document) d'un PRIIP combine deux
mesures indépendantes :
  - le Market Risk Measure (MRM, 1 à 7) : le risque de marché, estimé ici à
    partir de la distribution Monte Carlo déjà simulée par
    `pricing.monte_carlo.pricer_autocall` (méthodologie "Catégorie 3", celle
    des produits valorisés par simulation, qui inclut les autocalls) ;
  - le Credit Risk Measure (CRM, 1 à 6) : le risque de défaut de l'émetteur,
    dérivé en pratique de sa notation de crédit. Ce module ne le calcule pas
    (il dépend de données externes — notation de l'émetteur, pas du produit
    lui-même) et le prend en paramètre, par défaut 1 (émetteur investment
    grade, cas le plus favorable).

Les deux classes sont ensuite combinées via la matrice officielle de
combinaison pour obtenir le SRI final (1 à 7).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np

# N^-1(0.975) : quantile à 97.5% de la loi normale centrée réduite. Valeur
# fixe utilisée par la régulation PRIIPs elle-même (pas recalculée via une
# dépendance type scipy.stats, pour rester sur les seules dépendances déjà
# présentes dans le projet — numpy ne fournit pas l'inverse de la CDF
# normale).
Z_97_5 = 1.959964

# Seuils officiels de classification MRM (Annexe III, tableau 1). Chaque
# tuple (seuil_haut, classe) signifie "VEV < seuil_haut => cette classe" ;
# le premier seuil dépassé dans l'ordre croissant détermine la classe. Un
# VEV supérieur ou égal au dernier seuil (80%) donne la classe 7.
SEUILS_MRM = [
    (0.005, 1),
    (0.05, 2),
    (0.12, 3),
    (0.20, 4),
    (0.30, 5),
    (0.80, 6),
]

# Matrice officielle de combinaison MRM x CRM -> SRI (Annexe III). Ligne =
# classe MRM (1 à 7, index 0 à 6), colonne = classe CRM (1 à 6, index 0 à
# 5). Un CRM faible (émetteur solide) laisse le SRI égal au MRM ; un CRM
# élevé peut le faire remonter, mais jamais au-delà de 7, et un MRM de 7
# domine toujours (risque de marché maximal quel que soit l'émetteur).
MATRICE_COMBINAISON_SRI = np.array(
    [
        [1, 1, 2, 3, 4, 5],
        [2, 2, 3, 4, 5, 6],
        [3, 3, 4, 5, 6, 6],
        [4, 4, 5, 6, 6, 6],
        [5, 5, 6, 6, 6, 6],
        [6, 6, 6, 6, 6, 6],
        [7, 7, 7, 7, 7, 7],
    ]
)


def calculer_var_cornish_fisher(rendements, niveau_confiance=0.975):
    """
    VaR paramétrique à `niveau_confiance` (97.5% par défaut, celui exigé par
    PRIIPs) d'un échantillon de rendements, ajustée par expansion de
    Cornish-Fisher pour tenir compte de l'asymétrie (skewness) et de
    l'aplatissement (excess kurtosis) de la distribution simulée.

    Pourquoi Cornish-Fisher plutôt que le quantile empirique brut : le
    payoff d'un Phoenix Autocall est fortement non-gaussien (sauts aux
    barrières, plafond au rappel, queue de perte à la baisse) — un simple
    quantile empirique à 2.5% serait bruyant tant que le nombre de
    simulations n'est pas très grand (par construction, il n'y a que
    ~2.5% des tirages dans la zone qui l'estime). L'expansion de
    Cornish-Fisher réutilise TOUT l'échantillon (via les 4 premiers
    moments) pour extrapoler ce quantile de queue, ce qui le rend
    beaucoup plus stable à budget de simulations égal — c'est la méthode
    retenue par la régulation PRIIPs elle-même pour les produits de
    catégorie 3 (Annexe II).

    Retourne le rendement au quantile visé (négatif si perte), pas un
    montant.
    """
    rendements = np.asarray(rendements, dtype=float)
    moyenne = rendements.mean()
    ecart_type = rendements.std(ddof=1)

    ecarts = rendements - moyenne
    asymetrie = np.mean(ecarts**3) / ecart_type**3
    aplatissement_exces = np.mean(ecarts**4) / ecart_type**4 - 3.0

    # z du quantile visé (négatif pour un quantile bas, ex. -1.96 pour 2.5%)
    z = -Z_97_5 if niveau_confiance == 0.975 else np.nan
    if np.isnan(z):
        raise ValueError("Seul niveau_confiance=0.975 (celui de PRIIPs) est supporté.")

    z_ajuste = (
        z
        + (z**2 - 1) / 6 * asymetrie
        + (z**3 - 3 * z) / 24 * aplatissement_exces
        - (2 * z**3 - 5 * z) / 36 * asymetrie**2
    )

    return moyenne + ecart_type * z_ajuste


def calculer_vev(rendements, horizon_recommande_annees):
    """
    VaR-Equivalent Volatility (VEV) au sens PRIIPs : la volatilité annualisée
    qui, sous un modèle log-normal simple à drift nul, produirait exactement
    la même VaR à 97.5% que celle observée sur `horizon_recommande_annees`.

    C'est le mécanisme qui rend le MRM comparable entre PRIIPs de nature très
    différente (un fonds actions et un autocall structuré, par exemple) :
    peu importe la forme réelle de la distribution simulée, on la résume par
    une seule volatilité équivalente, sur l'échelle familière de la vol
    annualisée.

    Formule (Annexe II) : en univers log-normal à drift nul, le quantile à
    2.5% du rendement sur T années s'écrit exp(-1.96 * sigma * sqrt(T)) - 1,
    donc sigma = -ln(1 + VaR_97.5) / (1.96 * sqrt(T)).

    Retourne (vev, var_97_5) : la VEV (toujours >= 0) et la VaR à 97.5%
    utilisée pour l'obtenir (utile pour audit/affichage).
    """
    var_97_5 = calculer_var_cornish_fisher(rendements, niveau_confiance=0.975)

    # Garde-fou numérique : l'expansion de Cornish-Fisher est une
    # approximation polynomiale, pas une vraie fonction de répartition — sur
    # un échantillon à forte asymétrie/aplatissement, elle peut en théorie
    # extrapoler un quantile légèrement en dessous de -100% (perte totale),
    # ce qui rendrait ln(1 + var_97_5) indéfini. On la borne juste au-dessus
    # de -100%, sans quoi une configuration extrême planterait le calcul du
    # SRI au lieu de simplement classer le produit en risque maximal.
    var_97_5_borne = max(var_97_5, -0.999_999)

    vev = -np.log(1 + var_97_5_borne) / (Z_97_5 * np.sqrt(horizon_recommande_annees))

    return max(vev, 0.0), var_97_5


def classer_mrm(vev):
    """Classe MRM (1 à 7) correspondant à une VEV, selon les seuils officiels PRIIPs (Annexe III)."""
    for seuil_haut, classe in SEUILS_MRM:
        if vev < seuil_haut:
            return classe
    return 7


def combiner_sri(classe_mrm, classe_crm=1):
    """SRI final (1 à 7), lecture de la matrice officielle de combinaison MRM x CRM (Annexe III)."""
    if not 1 <= classe_mrm <= 7:
        raise ValueError(f"classe_mrm doit être entre 1 et 7 (reçu {classe_mrm}).")
    if not 1 <= classe_crm <= 6:
        raise ValueError(f"classe_crm doit être entre 1 et 6 (reçu {classe_crm}).")

    return int(MATRICE_COMBINAISON_SRI[classe_mrm - 1, classe_crm - 1])


def calculer_sri(
    resultat_pricing,
    params_autocall,
    classe_crm=1,
    prix_achat_pct_notionnel=100.0,
    horizon_recommande_annees=None,
):
    """
    Calcule le SRI complet du produit à partir d'un pricing Monte Carlo déjà
    effectué.

    Paramètres
    ----------
    resultat_pricing : dict
        Sortie de `pricing.monte_carlo.pricer_autocall(..., retourner_details=True)`.
        Le flag `retourner_details=True` est indispensable : c'est la
        distribution complète des valeurs actualisées par trajectoire
        (`valeurs_actualisees_pct_notionnel`) qui sert de base à la VaR, pas
        seulement le prix moyen.
    params_autocall : dict
        Paramètres du produit (au moins `maturite_annees`), utilisé comme
        horizon de recommandation par défaut (cf. `horizon_recommande_annees`).
    classe_crm : int
        Classe de risque de crédit de l'émetteur (1 à 6), fixée en paramètre
        plutôt que calculée : elle dépend de la notation de l'émetteur, pas
        du produit. Par défaut 1 (émetteur investment grade).
    prix_achat_pct_notionnel : float
        Prix d'achat du produit, en % du notionnel, servant de base 100 au
        calcul des rendements (`valeur_actualisee / prix_achat - 1`). Par
        défaut 100.0 (émission au pair) : un investisseur qui souscrit à
        l'émission investit 100% du notionnel.
    horizon_recommande_annees : float ou None
        Horizon de détention recommandé (RHP), en années. Par défaut (None),
        la maturité du produit (`params_autocall["maturite_annees"]") : c'est
        l'horizon naturel pour un autocall, puisqu'un rappel anticipé rend
        simplement l'investisseur liquide plus tôt (déjà reflété dans les
        valeurs actualisées de `resultat_pricing`, qui actualisent chaque
        trajectoire jusqu'à sa date d'arrêt effective).

    Retourne
    -------
    dict avec les clés :
        vev : VaR-Equivalent Volatility (décimale, ex. 0.15 pour 15%)
        var_97_5 : VaR à 97.5% sous-jacente (rendement, négatif si perte)
        classe_mrm : Market Risk Measure (1 à 7)
        classe_crm : Credit Risk Measure utilisée (reprise du paramètre)
        sri : Summary Risk Indicator final (1 à 7)
        horizon_recommande_annees : horizon effectivement utilisé
    """
    if "valeurs_actualisees_pct_notionnel" not in resultat_pricing:
        raise ValueError(
            "resultat_pricing doit provenir de pricer_autocall(..., retourner_details=True) : "
            "la distribution complète des valeurs actualisées par simulation est nécessaire "
            "pour estimer la VaR à 97.5%, pas seulement le prix moyen."
        )

    valeurs_actualisees = resultat_pricing["valeurs_actualisees_pct_notionnel"]
    rendements = valeurs_actualisees / prix_achat_pct_notionnel - 1.0

    horizon = (
        horizon_recommande_annees
        if horizon_recommande_annees is not None
        else params_autocall["maturite_annees"]
    )

    vev, var_97_5 = calculer_vev(rendements, horizon)
    classe_mrm = classer_mrm(vev)
    sri = combiner_sri(classe_mrm, classe_crm)

    return {
        "vev": vev,
        "var_97_5": var_97_5,
        "classe_mrm": classe_mrm,
        "classe_crm": classe_crm,
        "sri": sri,
        "horizon_recommande_annees": horizon,
    }


if __name__ == "__main__":
    # Même produit et données de marché illustratives que les autres
    # scripts du projet (pricing/monte_carlo.py, greeks/greeks.py...) :
    # action Apple Inc. (AAPL), spot ~309.42, rappel 100%, coupon 70%,
    # protection 60%, coupon 8%/an, maturité 7 ans, observations annuelles.
    from pricing.monte_carlo import pricer_autocall

    params_autocall = dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=7,
        frequence_observations_par_an=1,
        notional=100,
    )

    resultat_pricing = pricer_autocall(
        nombre_simulations=20_000,
        spot_initial=309.42,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=0.0035,
        params_autocall=params_autocall,
        nombre_pas_par_an=252,
        graine=42,
        retourner_details=True,
    )

    print("=== Summary Risk Indicator (SRI) — méthodologie PRIIPs ===")
    for classe_crm in (1, 2, 4, 6):
        resultat_sri = calculer_sri(resultat_pricing, params_autocall, classe_crm=classe_crm)
        print(
            f"CRM {classe_crm} : VEV {resultat_sri['vev']:.2%} "
            f"(VaR 97.5% = {resultat_sri['var_97_5']:+.2%}) -> "
            f"MRM {resultat_sri['classe_mrm']} + CRM {classe_crm} => SRI {resultat_sri['sri']}"
        )
