"""Visualisations matplotlib du Phoenix Autocall, pour présentation client."""

import sys
from pathlib import Path

# Permet d'importer `engine`, `pricing` et `greeks` que ce fichier soit
# exécuté directement (python viz/scenarios.py) ou importé comme module.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from engine.payoff import PhoenixAutocall
from greeks.greeks import calculer_profil_delta
from pricing.monte_carlo import extraire_prix_observations, pricer_autocall, simuler_trajectoires_gbm

# --- Palette sobre et professionnelle -------------------------------------
BLEU_MARINE = "#1F3A5F"      # couleur principale (courbes, barres)
GRIS = "#8A94A6"              # trajectoires secondaires, texte discret
GRIS_CLAIR = "#E5E7EB"        # grille
GRIS_FONCE = "#33404F"        # texte, axes
ACCENT_BARRIERE = "#C9962F"   # couleur d'accent pour les barrières
VERT_PROTEGE = "#2E7D5B"      # issues où le capital est protégé / rappel
ROUGE_PERTE = "#B3453A"       # issues de perte en capital

plt.rcParams["font.family"] = "sans-serif"


def _appliquer_style(ax):
    """Applique un habillage sobre et cohérent à tous les graphiques."""
    ax.set_facecolor("white")
    ax.grid(True, color=GRIS_CLAIR, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRIS)
    ax.tick_params(colors=GRIS_FONCE, labelsize=9)
    ax.title.set_color(GRIS_FONCE)
    ax.xaxis.label.set_color(GRIS_FONCE)
    ax.yaxis.label.set_color(GRIS_FONCE)


def plot_payoff_diagram(params_autocall):
    """
    Diagramme du payoff final du client en fonction du spot final à
    maturité (de 0% à 150% du spot initial).

    Paramètres
    ----------
    params_autocall : dict
        Tous les paramètres du constructeur de `PhoenixAutocall`, y
        compris `spot_initial` (contrairement aux autres fonctions de ce
        module, ce diagramme ne dépend d'aucune hypothèse de pricing : il
        se contente de représenter la structure du remboursement final).

    Retourne
    -------
    matplotlib.figure.Figure
    """
    produit = PhoenixAutocall(**params_autocall)

    spots_finaux = np.linspace(0, 1.5 * produit.spot_initial, 300)
    payoffs_pct = np.empty_like(spots_finaux)

    for i, spot_final in enumerate(spots_finaux):
        # On construit une trajectoire "muette" : toutes les dates
        # d'observation avant la dernière sont fixées à 0 (bien en dessous
        # de toute barrière), pour neutraliser tout rappel ou coupon
        # anticipé et n'observer que le remboursement final en fonction du
        # seul spot à maturité. On réutilise directement calculer_payoff
        # pour rester rigoureusement cohérent avec la logique de l'engine.
        trajectoire = np.zeros(produit.nb_observations)
        trajectoire[-1] = spot_final
        montant, _, _ = produit.calculer_payoff(trajectoire)
        payoffs_pct[i] = montant / produit.notional * 100

    x_pct = spots_finaux / produit.spot_initial * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    _appliquer_style(ax)

    ax.plot(x_pct, payoffs_pct, color=BLEU_MARINE, linewidth=2.5, zorder=3)
    ax.axhline(100, color=GRIS, linewidth=1, linestyle=":", zorder=1)

    # Barrières marquées par des lignes verticales annotées. Les trois
    # barrières sont des paramètres indépendants : quand barriere_coupon >
    # barriere_protection (cas du produit de référence, 70% vs 60%), la
    # courbe ci-dessus a un vrai PALIER INTERMÉDIAIRE entre les deux — le
    # capital est protégé (>= barriere_protection) mais le coupon de cette
    # dernière période n'est pas versé (< barriere_coupon). On annote donc
    # les TROIS barrières, pas seulement rappel et protection.
    niveau_rappel = produit.barriere_rappel * 100
    niveau_coupon = produit.barriere_coupon * 100
    niveau_protection = produit.barriere_protection * 100

    # Coordonnées x en données, y en fraction des axes (0 à 1) : les
    # étiquettes restent bien positionnées quelle que soit l'échelle des
    # payoffs, sans jamais chevaucher le titre.
    transform_texte = ax.get_xaxis_transform()

    ax.axvline(niveau_rappel, color=ACCENT_BARRIERE, linestyle="--", linewidth=1.5, zorder=2)
    ax.text(
        niveau_rappel + 3, 0.90, f"Barrière de rappel\n({niveau_rappel:.0f}%)",
        transform=transform_texte, color=ACCENT_BARRIERE, fontsize=9, fontweight="bold",
    )

    # Barrière de coupon : même famille de couleur que le rappel (les deux
    # sont des seuils "à la hausse" qui augmentent ce que touche le
    # client), mais un tireté différent pour la distinguer visuellement.
    ax.axvline(niveau_coupon, color=ACCENT_BARRIERE, linestyle="-.", linewidth=1.5, zorder=2)
    ax.text(
        niveau_coupon + 3, 0.55, f"Barrière de coupon\n({niveau_coupon:.0f}%)",
        transform=transform_texte, color=ACCENT_BARRIERE, fontsize=9, fontweight="bold",
    )

    ax.axvline(niveau_protection, color=ROUGE_PERTE, linestyle="--", linewidth=1.5, zorder=2)
    ax.text(
        niveau_protection - 3, 0.15, f"Barrière de protection\n({niveau_protection:.0f}%)",
        transform=transform_texte, color=ROUGE_PERTE, fontsize=9, fontweight="bold",
        horizontalalignment="right",
    )

    ax.set_xlabel("Spot final (% du spot initial)")
    ax.set_ylabel("Montant remboursé au client (% du notionnel)")
    ax.set_title("Diagramme de payoff à maturité — Phoenix Autocall", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 150)

    fig.tight_layout()
    return fig


def plot_trajectoires_exemple(params_pricing, params_autocall, nombre_trajectoires=15):
    """
    Affiche quelques trajectoires simulées du sous-jacent sur la durée de
    vie du produit, avec les barrières de rappel et de protection en
    lignes horizontales, et un marqueur sur chaque trajectoire à la date
    où elle a été rappelée (ou son sort à maturité si elle ne l'a pas été).

    Paramètres
    ----------
    params_pricing : dict
        spot_initial, taux_sans_risque, volatilite, et optionnellement
        nombre_pas_par_an, graine, taux_dividende.
    params_autocall : dict
        Paramètres du produit (sans spot_initial).
    nombre_trajectoires : int
        Nombre de trajectoires à afficher (par défaut 15 ; en garder peu
        pour que le graphique reste lisible).

    Retourne
    -------
    matplotlib.figure.Figure
    """
    params_pricing = dict(params_pricing)
    spot_initial = params_pricing.pop("spot_initial")
    nombre_pas_par_an = params_pricing.pop("nombre_pas_par_an", 252)
    graine = params_pricing.pop("graine", None)
    taux_dividende = params_pricing.pop("taux_dividende", 0.0)

    produit = PhoenixAutocall(spot_initial=spot_initial, **params_autocall)

    trajectoires = simuler_trajectoires_gbm(
        nombre_trajectoires,
        spot_initial,
        params_pricing["taux_sans_risque"],
        params_pricing["volatilite"],
        produit.maturite_annees,
        nombre_pas_par_an,
        graine,
        taux_dividende=taux_dividende,
    )
    prix_observations = extraire_prix_observations(
        trajectoires, produit.maturite_annees, produit.frequence_observations_par_an, nombre_pas_par_an
    )

    temps_annees = np.linspace(0, produit.maturite_annees, trajectoires.shape[1])

    fig, ax = plt.subplots(figsize=(10, 6))
    _appliquer_style(ax)

    a_deja_legende_rappel = a_deja_legende_protege = a_deja_legende_perte = False

    for i in range(nombre_trajectoires):
        montant, date_arret, capital_protege = produit.calculer_payoff(prix_observations[i])
        rappel_anticipe = date_arret < produit.nb_observations - 1

        ax.plot(temps_annees, trajectoires[i], color=GRIS, alpha=0.55, linewidth=1, zorder=2)

        temps_arret = (date_arret + 1) / produit.frequence_observations_par_an
        prix_arret = prix_observations[i, date_arret]

        if rappel_anticipe:
            ax.scatter(
                temps_arret, prix_arret, color=ACCENT_BARRIERE, marker="o", s=45, zorder=5,
                label=None if a_deja_legende_rappel else "Rappelé par anticipation",
            )
            a_deja_legende_rappel = True
        elif capital_protege:
            ax.scatter(
                temps_arret, prix_arret, color=VERT_PROTEGE, marker="D", s=45, zorder=5,
                label=None if a_deja_legende_protege else "Arrivé à maturité, capital protégé",
            )
            a_deja_legende_protege = True
        else:
            ax.scatter(
                temps_arret, prix_arret, color=ROUGE_PERTE, marker="X", s=55, zorder=5,
                label=None if a_deja_legende_perte else "Arrivé à maturité, perte en capital",
            )
            a_deja_legende_perte = True

    niveau_rappel = produit.barriere_rappel * spot_initial
    niveau_coupon = produit.barriere_coupon * spot_initial
    niveau_protection = produit.barriere_protection * spot_initial

    ax.axhline(niveau_rappel, color=ACCENT_BARRIERE, linestyle="--", linewidth=1.3, zorder=1,
               label=f"Barrière de rappel ({produit.barriere_rappel:.0%})")
    ax.axhline(niveau_coupon, color=ACCENT_BARRIERE, linestyle="-.", linewidth=1.3, zorder=1,
               label=f"Barrière de coupon ({produit.barriere_coupon:.0%})")
    ax.axhline(niveau_protection, color=ROUGE_PERTE, linestyle="--", linewidth=1.3, zorder=1,
               label=f"Barrière de protection ({produit.barriere_protection:.0%})")

    ax.set_xlabel("Temps (années)")
    ax.set_ylabel("Niveau du sous-jacent")
    ax.set_title(
        f"Exemples de trajectoires simulées ({nombre_trajectoires} chemins)", fontsize=13, fontweight="bold"
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    return fig


def plot_profil_delta(range_spots, params_pricing, params_autocall, spot_reference_barrieres=309.42):
    """
    Profil de delta en fonction du spot initial (calculé à l'étape 4 via
    `calculer_profil_delta`), avec les barrières marquées, pour visualiser
    le pic de delta près de la barrière de protection.

    Paramètres
    ----------
    range_spots : array-like
        Niveaux de spot courant à tester (ex : de 60% à 140% du spot de
        référence).
    params_pricing : dict
        nombre_simulations, taux_sans_risque, volatilite, et
        optionnellement nombre_pas_par_an, graine (PAS de spot_initial :
        c'est `range_spots` qui fait varier le spot, cf. `greeks.greeks`).
    params_autocall : dict
        Paramètres du produit (sans spot_initial).
    spot_reference_barrieres : float
        Niveau de fixing auquel les barrières du produit restent ancrées
        pendant tout le profil (par défaut 309.42, le spot de référence
        AAPL du produit du projet).

    Retourne
    -------
    matplotlib.figure.Figure
    """
    range_spots = np.asarray(range_spots, dtype=float)
    deltas = calculer_profil_delta(
        range_spots, params_pricing, params_autocall, spot_reference_barrieres=spot_reference_barrieres
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    _appliquer_style(ax)

    ax.plot(range_spots, deltas, color=BLEU_MARINE, linewidth=2, marker="o", markersize=4, zorder=3)
    ax.axhline(0, color=GRIS, linewidth=1, zorder=1)

    niveau_rappel = params_autocall["barriere_rappel"] * spot_reference_barrieres
    niveau_coupon = params_autocall["barriere_coupon"] * spot_reference_barrieres
    niveau_protection = params_autocall["barriere_protection"] * spot_reference_barrieres

    ax.axvline(niveau_rappel, color=ACCENT_BARRIERE, linestyle="--", linewidth=1.3, zorder=2,
               label=f"Barrière de rappel ({params_autocall['barriere_rappel']:.0%})")
    ax.axvline(niveau_coupon, color=ACCENT_BARRIERE, linestyle="-.", linewidth=1.3, zorder=2,
               label=f"Barrière de coupon ({params_autocall['barriere_coupon']:.0%})")
    ax.axvline(niveau_protection, color=ROUGE_PERTE, linestyle="--", linewidth=1.3, zorder=2,
               label=f"Barrière de protection ({params_autocall['barriere_protection']:.0%})")

    ax.set_xlabel("Spot courant (barrières fixées au spot de référence)")
    ax.set_ylabel("Delta (variation de prix pour 1% de variation du spot)")
    ax.set_title("Profil de delta selon le spot", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    return fig


def plot_distribution_prix(nombre_simulations, params_pricing, params_autocall):
    """
    Histogramme de la distribution des payoffs actualisés sur toutes les
    simulations Monte Carlo, pour visualiser le risque de perte en capital.

    Paramètres
    ----------
    nombre_simulations : int
    params_pricing : dict
        spot_initial, taux_sans_risque, volatilite, et optionnellement
        nombre_pas_par_an, graine, taux_dividende.
    params_autocall : dict
        Paramètres du produit (sans spot_initial).

    Retourne
    -------
    matplotlib.figure.Figure
    """
    resultat = pricer_autocall(
        nombre_simulations=nombre_simulations,
        params_autocall=params_autocall,
        retourner_details=True,
        **params_pricing,
    )
    valeurs = resultat["valeurs_actualisees_pct_notionnel"]
    notional_pct = 100.0

    fig, ax = plt.subplots(figsize=(10, 6))
    _appliquer_style(ax)

    ax.hist(valeurs, bins=60, color=BLEU_MARINE, alpha=0.85, edgecolor="white", zorder=2)

    ax.axvline(
        resultat["prix_moyen_pct_notionnel"], color=ACCENT_BARRIERE, linestyle="-", linewidth=2, zorder=3,
        label=f"Prix moyen : {resultat['prix_moyen_pct_notionnel']:.1f}%",
    )
    ax.axvline(
        notional_pct, color=GRIS_FONCE, linestyle=":", linewidth=1.3, zorder=3,
        label="Capital nominal (100%)",
    )

    # Zone de perte en capital (valeurs actualisées sous le nominal reflète
    # ici surtout le risque de perte, l'actualisation elle-même n'étant que
    # de quelques points sur la durée de vie du produit)
    proba_perte = resultat["probabilite_perte_capital"]
    ax.text(
        0.98, 0.95,
        f"Probabilité de perte en capital à maturité : {proba_perte:.1%}",
        transform=ax.transAxes,
        color=ROUGE_PERTE,
        fontsize=9,
        fontweight="bold",
        verticalalignment="top",
        horizontalalignment="right",
    )

    ax.set_xlabel("Valeur actualisée du produit (% du notionnel)")
    ax.set_ylabel("Nombre de simulations")
    ax.set_title(
        f"Distribution des prix Monte Carlo ({nombre_simulations:,} simulations)".replace(",", " "),
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # Produit et hypothèses de marché de référence du projet : action Apple
    # Inc. (AAPL), spot 309.42 (dernier prix récupéré via Twelve Data),
    # rappel 100%, coupon 70%, protection 60%, coupon 8%/an, maturité 3 ans,
    # observations annuelles, vol 20%, taux sans risque 3%, taux de
    # dividende 0.35% (dividende prospectif AAPL, Twelve Data /statistics,
    # relevé le 23/08/2026).
    SPOT_INITIAL = 309.42
    TAUX_DIVIDENDE = 0.0035

    params_autocall = dict(
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=3,
        frequence_observations_par_an=1,
        notional=100,
    )
    params_autocall_avec_spot = dict(params_autocall, spot_initial=SPOT_INITIAL)

    params_pricing_avec_spot = dict(
        spot_initial=SPOT_INITIAL,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=TAUX_DIVIDENDE,
        nombre_pas_par_an=252,
        graine=42,
    )
    params_pricing_sans_spot = dict(
        nombre_simulations=10_000,
        taux_sans_risque=0.03,
        volatilite=0.20,
        taux_dividende=TAUX_DIVIDENDE,
        nombre_pas_par_an=252,
        graine=42,
    )

    dossier_output = Path(__file__).resolve().parent.parent / "output"
    dossier_output.mkdir(exist_ok=True)

    fig1 = plot_payoff_diagram(params_autocall_avec_spot)
    fig1.savefig(dossier_output / "payoff_diagram.png", dpi=150)
    print(f"Enregistré : {dossier_output / 'payoff_diagram.png'}")

    fig2 = plot_trajectoires_exemple(params_pricing_avec_spot, params_autocall, nombre_trajectoires=15)
    fig2.savefig(dossier_output / "trajectoires_exemple.png", dpi=150)
    print(f"Enregistré : {dossier_output / 'trajectoires_exemple.png'}")

    range_spots = np.linspace(0.6 * SPOT_INITIAL, 1.4 * SPOT_INITIAL, 33)
    fig3 = plot_profil_delta(range_spots, params_pricing_sans_spot, params_autocall, spot_reference_barrieres=SPOT_INITIAL)
    fig3.savefig(dossier_output / "profil_delta.png", dpi=150)
    print(f"Enregistré : {dossier_output / 'profil_delta.png'}")

    fig4 = plot_distribution_prix(10_000, params_pricing_avec_spot, params_autocall)
    fig4.savefig(dossier_output / "distribution_prix.png", dpi=150)
    print(f"Enregistré : {dossier_output / 'distribution_prix.png'}")

    plt.close("all")
