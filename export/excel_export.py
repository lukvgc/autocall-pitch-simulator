"""Génération d'un pitch Excel autonome (openpyxl) pour le Phoenix Autocall."""

import io
import sys
from pathlib import Path

# Permet d'importer `engine`, `pricing`, `greeks`, `viz` que ce fichier soit
# exécuté directement (python export/excel_export.py) ou importé comme module.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from engine.payoff import PhoenixAutocall
from viz.scenarios import plot_payoff_diagram

# --- Palette (cohérente avec viz/scenarios.py) ------------------------------
COULEUR_ENTETE = "1F3A5F"       # bleu marine
COULEUR_TEXTE_ENTETE = "FFFFFF"
COULEUR_BORDURE = "8A94A6"
COULEUR_LIGNE_ALT = "F3F4F6"

_COTE = Side(style="thin", color=COULEUR_BORDURE)
BORDURE_FINE = Border(left=_COTE, right=_COTE, top=_COTE, bottom=_COTE)
POLICE_ENTETE = Font(bold=True, color=COULEUR_TEXTE_ENTETE, size=11)
REMPLISSAGE_ENTETE = PatternFill(start_color=COULEUR_ENTETE, end_color=COULEUR_ENTETE, fill_type="solid")
REMPLISSAGE_LIGNE_ALT = PatternFill(start_color=COULEUR_LIGNE_ALT, end_color=COULEUR_LIGNE_ALT, fill_type="solid")

_LIBELLES_FREQUENCE = {1: "Annuelle", 2: "Semestrielle", 4: "Trimestrielle", 12: "Mensuelle"}


# ============================================================================
# Utilitaires de mise en forme
# ============================================================================


def _ecrire_titre(ws, cellule, texte):
    ws[cellule] = texte
    ws[cellule].font = Font(bold=True, size=16, color=COULEUR_ENTETE)


def _ecrire_tableau(ws, ligne, colonne, entetes, donnees):
    """
    Écrit un tableau stylé (en-tête bleu marine/texte blanc, bordures,
    lignes alternées) à partir de (ligne, colonne). Retourne la première
    ligne libre après le tableau.
    """
    for j, entete in enumerate(entetes):
        cellule = ws.cell(row=ligne, column=colonne + j, value=entete)
        cellule.font = POLICE_ENTETE
        cellule.fill = REMPLISSAGE_ENTETE
        cellule.border = BORDURE_FINE
        cellule.alignment = Alignment(horizontal="center", vertical="center")

    for i, ligne_donnees in enumerate(donnees):
        for j, valeur in enumerate(ligne_donnees):
            cellule = ws.cell(row=ligne + 1 + i, column=colonne + j, value=valeur)
            cellule.border = BORDURE_FINE
            cellule.alignment = Alignment(horizontal="center", vertical="center")
            if i % 2 == 1:
                cellule.fill = REMPLISSAGE_LIGNE_ALT

    return ligne + 1 + len(donnees)


def _ajuster_largeurs_colonnes(ws, largeur_min=12, marge=2):
    """Ajuste la largeur de chaque colonne au contenu le plus long."""
    for colonne in ws.columns:
        longueur_max = 0
        lettre_colonne = None
        for cellule in colonne:
            lettre_colonne = lettre_colonne or getattr(cellule, "column_letter", None)
            if cellule.value is not None:
                longueur_max = max(longueur_max, len(str(cellule.value)))
        if lettre_colonne:
            ws.column_dimensions[lettre_colonne].width = max(largeur_min, longueur_max + marge)


def _params_produit(params_autocall):
    """params_autocall sans `nom_sous_jacent` (pas un paramètre de PhoenixAutocall, seulement un libellé d'affichage)."""
    return {k: v for k, v in params_autocall.items() if k != "nom_sous_jacent"}


def _image_depuis_figure_ou_chemin(source, largeur_cible_px=640):
    """
    Convertit une Figure matplotlib (sauvegardée en mémoire, sans fichier
    temporaire) ou un chemin vers un PNG déjà généré en image openpyxl,
    redimensionnée à une largeur d'affichage raisonnable pour Excel.
    """
    if isinstance(source, (str, Path)):
        image = XLImage(str(source))
    else:
        tampon = io.BytesIO()
        source.savefig(tampon, format="png", dpi=150, bbox_inches="tight")
        tampon.seek(0)
        image = XLImage(tampon)

    ratio = image.height / image.width
    image.width = largeur_cible_px
    image.height = int(largeur_cible_px * ratio)
    return image


# ============================================================================
# Feuille 1 — Termes du produit
# ============================================================================


def _feuille_termes(ws, params_autocall):
    ws.sheet_view.showGridLines = False
    _ecrire_titre(ws, "B2", "Phoenix Autocall — Termes du produit")

    frequence = params_autocall["frequence_observations_par_an"]
    lignes = [
        ("Sous-jacent", params_autocall.get("nom_sous_jacent", "Action de référence")),
        ("Spot initial", params_autocall["spot_initial"]),
        ("Barrière de rappel", f"{params_autocall['barriere_rappel']:.0%}"),
        ("Barrière de protection", f"{params_autocall['barriere_protection']:.0%}"),
        ("Barrière de coupon", f"{params_autocall['barriere_coupon']:.0%}"),
        ("Coupon annuel", f"{params_autocall['coupon_taux']:.1%}"),
        ("Maturité", f"{params_autocall['maturite_annees']} ans"),
        ("Fréquence d'observation", _LIBELLES_FREQUENCE.get(frequence, f"{frequence}x/an")),
    ]
    _ecrire_tableau(ws, 4, 2, ["Caractéristique", "Valeur"], lignes)
    _ajuster_largeurs_colonnes(ws)


# ============================================================================
# Feuille 2 — Pricing & Risque
# ============================================================================


def _feuille_pricing_risque(ws, params_autocall, resultats_pricing, resultats_greeks):
    ws.sheet_view.showGridLines = False
    _ecrire_titre(ws, "B2", "Pricing & Risque")

    borne_basse, borne_haute = resultats_pricing["intervalle_confiance_95"]
    lignes_synthese = [
        ("Prix moyen (% du notionnel)", f"{resultats_pricing['prix_moyen_pct_notionnel']:.2f}%"),
        ("Intervalle de confiance 95%", f"[{borne_basse:.2f}%, {borne_haute:.2f}%]"),
        ("Probabilité de perte en capital", f"{resultats_pricing['probabilite_perte_capital']:.1%}"),
        ("Delta", f"{resultats_greeks['delta']:+.4f}"),
        ("Vega (pour 1 point de vol)", f"{resultats_greeks['vega']:+.3f}"),
    ]
    ligne = _ecrire_tableau(ws, 4, 2, ["Indicateur", "Valeur"], lignes_synthese)

    ligne += 2
    ws.cell(row=ligne, column=2, value="Probabilité de rappel anticipé par date d'observation").font = Font(
        bold=True, size=12, color=COULEUR_ENTETE
    )
    ligne += 1

    frequence = params_autocall["frequence_observations_par_an"]
    probas_rappel = resultats_pricing["probabilite_rappel_par_date"]
    if len(probas_rappel) > 0:
        lignes_proba = [
            (f"Année {((i + 1) / frequence):.2f}", f"{proba:.1%}") for i, proba in enumerate(probas_rappel)
        ]
        ligne = _ecrire_tableau(ws, ligne, 2, ["Date d'observation", "Probabilité de rappel"], lignes_proba)
    else:
        ws.cell(row=ligne, column=2, value="Aucune date de rappel anticipé possible avant la maturité.")
        ligne += 1

    _ajuster_largeurs_colonnes(ws)

    # Graphiques déjà produits par viz/scenarios.py, insérés directement
    # dans la feuille (pas de fichier intermédiaire sur disque nécessaire
    # pour le diagramme de payoff, régénéré ici à la volée : il ne dépend
    # que de params_autocall, déjà disponible).
    ligne_image = ligne + 2
    ws.cell(row=ligne_image, column=2, value="Diagramme de payoff à maturité").font = Font(
        bold=True, size=12, color=COULEUR_ENTETE
    )
    fig_payoff = plot_payoff_diagram(_params_produit(params_autocall))
    ws.add_image(_image_depuis_figure_ou_chemin(fig_payoff), f"B{ligne_image + 1}")

    # Le profil de delta dépend d'hypothèses de marché (vol, taux, nombre
    # de simulations) qui ne font pas partie de la signature de cette
    # fonction : on s'attend à recevoir le graphique déjà généré par
    # viz.scenarios.plot_profil_delta (Figure matplotlib ou chemin d'un
    # PNG déjà sauvegardé) via resultats_greeks["fig_profil_delta"].
    fig_profil_delta = resultats_greeks.get("fig_profil_delta")
    if fig_profil_delta is not None:
        ligne_image_delta = ligne_image + 24
        ws.cell(row=ligne_image_delta, column=2, value="Profil de delta selon le spot").font = Font(
            bold=True, size=12, color=COULEUR_ENTETE
        )
        ws.add_image(_image_depuis_figure_ou_chemin(fig_profil_delta), f"B{ligne_image_delta + 1}")


# ============================================================================
# Feuille 3 — Scénarios clients
# ============================================================================


def _construire_scenarios_clients(produit):
    """
    Construit 3 scénarios concrets (haussier / neutre / baissier) en
    réutilisant directement `PhoenixAutocall.calculer_payoff` sur des
    trajectoires synthétiques ciblées, pour rester rigoureusement cohérent
    avec la logique de l'engine (plutôt que de redupliquer les règles de
    payoff ici).

    Chaque trajectoire ne fixe que les dates d'observation nécessaires au
    scénario ; les autres sont mises à 0 (bien en dessous de toute
    barrière) pour ne jouer aucun rôle dans le résultat.
    """
    nb = produit.nb_observations
    frequence = produit.frequence_observations_par_an

    idx_haussier = 0
    idx_neutre = (nb - 1) // 2 if nb >= 3 else (1 if nb == 2 else 0)
    idx_baissier = nb - 1

    # Haussier : le sous-jacent atteint la barrière de rappel dès la
    # première date d'observation -> remboursement anticipé immédiat
    trajectoire_haussier = np.zeros(nb)
    trajectoire_haussier[idx_haussier] = produit.spot_initial * produit.barriere_rappel * 1.05
    montant_haussier, date_idx_haussier, _ = produit.calculer_payoff(trajectoire_haussier)

    # Neutre : le sous-jacent oscille entre la barrière de coupon et la
    # barrière de rappel (coupons perçus sans être rappelé), puis atteint
    # la barrière de rappel à une date intermédiaire
    trajectoire_neutre = np.zeros(nb)
    niveau_coupon_sans_rappel = produit.spot_initial * (produit.barriere_coupon + produit.barriere_rappel) / 2
    trajectoire_neutre[:idx_neutre] = niveau_coupon_sans_rappel
    trajectoire_neutre[idx_neutre] = produit.spot_initial * produit.barriere_rappel * 1.05
    montant_neutre, date_idx_neutre, _ = produit.calculer_payoff(trajectoire_neutre)

    # Baissier : le sous-jacent ne déclenche jamais ni rappel ni coupon, et
    # termine sous la barrière de protection à maturité -> perte en capital
    trajectoire_baissier = np.zeros(nb)
    trajectoire_baissier[idx_baissier] = produit.spot_initial * produit.barriere_protection * 0.5
    montant_baissier, date_idx_baissier, _ = produit.calculer_payoff(trajectoire_baissier)

    return [
        (
            "Haussier",
            "Le sous-jacent atteint la barrière de rappel dès la première "
            "date d'observation : remboursement anticipé du capital et du "
            "coupon de la période.",
            montant_haussier,
            (date_idx_haussier + 1) / frequence,
        ),
        (
            "Neutre",
            "Le sous-jacent reste sous la barrière de rappel (coupons "
            "perçus) puis l'atteint à une date intermédiaire : rappel "
            "anticipé après plusieurs coupons déjà encaissés.",
            montant_neutre,
            (date_idx_neutre + 1) / frequence,
        ),
        (
            "Baissier",
            "Le sous-jacent reste sous la barrière de coupon et termine "
            "sous la barrière de protection à maturité : perte en capital "
            "proportionnelle à la baisse du sous-jacent.",
            montant_baissier,
            (date_idx_baissier + 1) / frequence,
        ),
    ]


def _feuille_scenarios_clients(ws, params_autocall):
    ws.sheet_view.showGridLines = False
    investissement = 100_000
    _ecrire_titre(ws, "B2", f"Scénarios clients (sur un investissement de {investissement:,} €)".replace(",", " "))

    produit = PhoenixAutocall(**_params_produit(params_autocall))
    scenarios = _construire_scenarios_clients(produit)

    lignes = []
    for nom, description, montant, date_annees in scenarios:
        # Le montant de l'engine est exprimé pour le notional du produit ;
        # on le met à l'échelle du montant investi par le client (100 000 €)
        montant_client = montant / produit.notional * investissement
        gain_pct = (montant_client - investissement) / investissement
        lignes.append(
            (
                nom,
                description,
                f"Année {date_annees:.2f}",
                f"{montant_client:,.0f} €".replace(",", " "),
                f"{gain_pct:+.1%}",
            )
        )

    ligne_suivante = _ecrire_tableau(
        ws, 4, 2, ["Scénario", "Description", "Date de l'événement", "Montant reçu", "Gain / perte"], lignes
    )
    for i in range(len(lignes)):
        ws.row_dimensions[4 + 1 + i].height = 45
        ws.cell(row=4 + 1 + i, column=3).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ws.cell(
        row=ligne_suivante + 2, column=2,
        value="Ces scénarios sont illustratifs (trajectoires synthétiques), pas des prévisions de marché.",
    ).font = Font(italic=True, size=9, color=COULEUR_BORDURE)

    _ajuster_largeurs_colonnes(ws)
    ws.column_dimensions["C"].width = 60


# ============================================================================
# Fonction principale
# ============================================================================


def generer_pitch_excel(params_autocall, resultats_pricing, resultats_greeks, chemin_sortie):
    """
    Génère un classeur Excel de pitch client, autonome (consultable sans
    rien installer d'autre qu'Excel), à partir des résultats déjà calculés
    par les autres modules du projet.

    Paramètres
    ----------
    params_autocall : dict
        Paramètres du produit, DOIT inclure `spot_initial` (contrairement
        à la convention utilisée dans pricing/greeks/hedging où il est
        fourni séparément) : ce classeur affiche et utilise le spot comme
        une caractéristique du produit à part entière. Peut optionnellement
        contenir `nom_sous_jacent` (ex : "Apple Inc. (AAPL)") pour
        l'afficher en Feuille 1 ; à défaut, un libellé générique est utilisé.
    resultats_pricing : dict
        Le dict retourné par `pricing.monte_carlo.pricer_autocall` (clés
        prix_moyen_pct_notionnel, intervalle_confiance_95,
        probabilite_rappel_par_date, probabilite_perte_capital).
    resultats_greeks : dict
        Doit contenir `delta` et `vega` (floats, cf.
        `greeks.greeks.calculer_delta`/`calculer_vega`). Peut optionnellement
        contenir `fig_profil_delta` (une Figure matplotlib déjà produite par
        `viz.scenarios.plot_profil_delta`, ou le chemin d'un PNG déjà
        sauvegardé) pour l'insérer en Feuille 2 : ce graphique dépend
        d'hypothèses de marché qui ne font pas partie des paramètres de
        cette fonction, il doit donc être généré en amont par l'appelant.
    chemin_sortie : str ou Path
        Chemin du fichier .xlsx à créer (le dossier parent est créé si
        besoin).

    Retourne
    -------
    Path du fichier Excel généré.
    """
    wb = Workbook()

    ws_termes = wb.active
    ws_termes.title = "Termes du produit"
    _feuille_termes(ws_termes, params_autocall)

    ws_pricing = wb.create_sheet("Pricing & Risque")
    _feuille_pricing_risque(ws_pricing, params_autocall, resultats_pricing, resultats_greeks)

    ws_scenarios = wb.create_sheet("Scénarios clients")
    _feuille_scenarios_clients(ws_scenarios, params_autocall)

    chemin_sortie = Path(chemin_sortie)
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    wb.save(chemin_sortie)
    return chemin_sortie


if __name__ == "__main__":
    from greeks.greeks import calculer_delta, calculer_vega
    from pricing.monte_carlo import pricer_autocall
    from viz.scenarios import plot_profil_delta

    # Produit et hypothèses de marché de référence du projet : action Apple
    # Inc. (AAPL), spot 309.42 (dernier prix récupéré via Twelve Data),
    # rappel 100%, coupon 70%, protection 60%, coupon 8%/an, maturité 3 ans,
    # observations annuelles, vol 20%, taux sans risque 3%, taux de
    # dividende 0.35% (dividende prospectif AAPL, Twelve Data /statistics,
    # relevé le 23/08/2026).
    params_autocall = dict(
        nom_sous_jacent="Apple Inc. (AAPL)",
        spot_initial=309.42,
        barriere_rappel=1.0,
        barriere_protection=0.6,
        barriere_coupon=0.7,
        coupon_taux=0.08,
        maturite_annees=3,
        frequence_observations_par_an=1,
        notional=100,
    )
    # Certaines fonctions de pricing/greeks attendent params_autocall SANS
    # spot_initial (celui-ci leur est fourni séparément) : on dérive donc
    # une copie sans cette clé pour ces appels.
    params_autocall_sans_spot = {k: v for k, v in params_autocall.items() if k not in ("spot_initial", "nom_sous_jacent")}

    TAUX_SANS_RISQUE = 0.03
    VOLATILITE = 0.20
    TAUX_DIVIDENDE = 0.0035
    NOMBRE_SIMULATIONS = 10_000
    GRAINE = 42

    resultats_pricing = pricer_autocall(
        nombre_simulations=NOMBRE_SIMULATIONS,
        spot_initial=params_autocall["spot_initial"],
        taux_sans_risque=TAUX_SANS_RISQUE,
        volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE,
        params_autocall=params_autocall_sans_spot,
        graine=GRAINE,
    )

    params_pricing_delta = dict(
        nombre_simulations=NOMBRE_SIMULATIONS, taux_sans_risque=TAUX_SANS_RISQUE, volatilite=VOLATILITE,
        taux_dividende=TAUX_DIVIDENDE, graine=GRAINE,
    )
    delta = calculer_delta(params_autocall["spot_initial"], params_pricing_delta, params_autocall_sans_spot)

    params_pricing_vega = dict(
        nombre_simulations=NOMBRE_SIMULATIONS, spot_initial=params_autocall["spot_initial"],
        taux_sans_risque=TAUX_SANS_RISQUE, taux_dividende=TAUX_DIVIDENDE, graine=GRAINE,
    )
    vega = calculer_vega(VOLATILITE, params_pricing_vega, params_autocall_sans_spot)

    range_spots = np.linspace(0.6 * params_autocall["spot_initial"], 1.4 * params_autocall["spot_initial"], 25)
    fig_profil_delta = plot_profil_delta(
        range_spots, params_pricing_delta, params_autocall_sans_spot,
        spot_reference_barrieres=params_autocall["spot_initial"],
    )

    resultats_greeks = dict(delta=delta, vega=vega, fig_profil_delta=fig_profil_delta)

    chemin_sortie = Path(__file__).resolve().parent.parent / "output" / "pitch_autocall.xlsx"
    chemin_genere = generer_pitch_excel(params_autocall, resultats_pricing, resultats_greeks, chemin_sortie)

    print(f"Pitch Excel généré : {chemin_genere}")
