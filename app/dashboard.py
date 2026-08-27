"""Dashboard Streamlit interactif du Phoenix Autocall — pitch client."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Permet d'importer `engine`, `pricing`, `greeks`, `hedging`, `viz` que ce
# fichier soit lancé via `streamlit run app/dashboard.py` depuis n'importe
# quel dossier.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # rendu serveur, pas d'affichage interactif nécessaire

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from data.database import dernier_snapshot, enregistrer_snapshot, recuperer_historique
from data.market_data import (
    ErreurMarketData,
    SYMBOLE_AAPL,
    calculer_volatilite_historique,
    recuperer_dividende_yield,
    recuperer_historique_prix,
    recuperer_spot_actuel,
)
from greeks.greeks import calculer_delta, calculer_gamma, calculer_profil_delta, calculer_theta, calculer_vega
from hedging.delta_hedging import simuler_hedging_multi
from pricing.coupon_solver import solver_coupon
from pricing.monte_carlo import pricer_autocall
from pricing.sri_calculator import calculer_sri
from viz.scenarios import (
    ACCENT_BARRIERE,
    BLEU_MARINE,
    GRIS_FONCE,
    ROUGE_PERTE,
    VERT_PROTEGE,
    _appliquer_style,
    plot_distribution_prix,
    plot_payoff_diagram,
    plot_profil_delta,
    plot_trajectoires_exemple,
)

# Notional et graine fixés (non exposés dans la sidebar, pour ne pas la
# surcharger) : le notional de référence du produit est 100, et une graine
# fixe assure des résultats stables entre deux réglages identiques.
NOTIONAL = 100
GRAINE = 42
# Nombre de simulations utilisées pour le repricing local à chaque date de
# rebalancing du hedging (cf. hedging/delta_hedging.py) : volontairement
# modeste, ce calcul est répété à de nombreuses dates.
NOMBRE_SIMULATIONS_PRICING_LOCALE = 300

st.set_page_config(page_title="Phoenix Autocall — Simulateur de pitch", layout="wide")


# ============================================================================
# Fonctions de calcul mises en cache (st.cache_data) : ne recalculent que
# lorsque les paramètres dont elles dépendent changent réellement, pour que
# le dashboard reste réactif malgré des simulations coûteuses.
# ============================================================================


def _params_autocall(barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an):
    return dict(
        barriere_rappel=barriere_rappel,
        barriere_protection=barriere_protection,
        barriere_coupon=barriere_coupon,
        coupon_taux=coupon_taux,
        maturite_annees=maturite_annees,
        frequence_observations_par_an=frequence_observations_par_an,
        notional=NOTIONAL,
    )


@st.cache_data(show_spinner="Pricing Monte Carlo en cours...")
def calculer_pricing(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_simulations):
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    return pricer_autocall(
        nombre_simulations=nombre_simulations,
        spot_initial=spot_initial,
        taux_sans_risque=taux_sans_risque,
        volatilite=volatilite,
        taux_dividende=taux_dividende,
        params_autocall=params_autocall,
        graine=GRAINE,
        retourner_details=True,
    )


@st.cache_data(show_spinner="Calcul du coupon fair-value...")
def calculer_coupon_fair_value(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_simulations):
    # coupon_taux (le coupon FIXE de la sidebar) n'est pas utilisé ici : le
    # solveur détermine justement le coupon indépendamment de ce réglage,
    # à barrières/marché donnés. Gardé dans la signature uniquement pour
    # rester cohérent avec `args_produit`, réutilisé tel quel partout
    # ailleurs dans le dashboard.
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    return solver_coupon(
        spot_initial=spot_initial,
        taux_sans_risque=taux_sans_risque,
        volatilite=volatilite,
        taux_dividende=taux_dividende,
        params_autocall=params_autocall,
        nombre_simulations=nombre_simulations,
        graine=GRAINE,
    )


@st.cache_data(show_spinner="Calcul du delta et du vega...")
def calculer_greeks_actuels(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_simulations):
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    # Nombre de simulations réduit pour les Greeks : deux repricings
    # (bump up/down) sont nécessaires par Greek, on garde un budget de
    # calcul raisonnable pour rester interactif.
    nombre_simulations_greeks = min(nombre_simulations, 4000)

    params_pricing_delta = dict(
        nombre_simulations=nombre_simulations_greeks, taux_sans_risque=taux_sans_risque,
        volatilite=volatilite, taux_dividende=taux_dividende, graine=GRAINE,
    )
    delta = calculer_delta(spot_initial, params_pricing_delta, params_autocall)

    params_pricing_vega = dict(
        nombre_simulations=nombre_simulations_greeks, spot_initial=spot_initial,
        taux_sans_risque=taux_sans_risque, taux_dividende=taux_dividende, graine=GRAINE,
    )
    vega = calculer_vega(volatilite, params_pricing_vega, params_autocall)

    gamma = calculer_gamma(spot_initial, dict(params_pricing_delta), params_autocall)

    params_pricing_theta = dict(
        nombre_simulations=nombre_simulations_greeks, spot_initial=spot_initial,
        taux_sans_risque=taux_sans_risque, volatilite=volatilite,
        taux_dividende=taux_dividende, graine=GRAINE,
    )
    theta = calculer_theta(params_pricing_theta, params_autocall)

    return delta, vega, gamma, theta, nombre_simulations_greeks


@st.cache_data(show_spinner="Simulation du hedging desk (peut prendre une minute)...")
def calculer_hedging(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_trajectoires_hedging, frequence_rebalancing_par_an):
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    params_pricing = dict(
        spot_initial=spot_initial, taux_sans_risque=taux_sans_risque, volatilite=volatilite,
        taux_dividende=taux_dividende, graine=GRAINE,
    )
    return simuler_hedging_multi(
        nombre_trajectoires_hedging,
        params_pricing,
        params_autocall,
        frequence_rebalancing_par_an,
        nombre_simulations_pricing_locale=NOMBRE_SIMULATIONS_PRICING_LOCALE,
    )


# --- Figures matplotlib (viz/scenarios.py), également mises en cache -------


@st.cache_data(show_spinner="Génération du diagramme de payoff...")
def fig_payoff(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an):
    params_autocall_avec_spot = dict(
        _params_autocall(barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an),
        spot_initial=spot_initial,
    )
    return plot_payoff_diagram(params_autocall_avec_spot)


@st.cache_data(show_spinner="Simulation de trajectoires...")
def fig_trajectoires(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_trajectoires):
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    params_pricing = dict(
        spot_initial=spot_initial, taux_sans_risque=taux_sans_risque, volatilite=volatilite,
        taux_dividende=taux_dividende, graine=GRAINE,
    )
    return plot_trajectoires_exemple(params_pricing, params_autocall, nombre_trajectoires=nombre_trajectoires)


@st.cache_data(show_spinner="Calcul du profil de delta...")
def fig_profil_delta(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_simulations):
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    nombre_simulations_greeks = min(nombre_simulations, 4000)
    params_pricing = dict(
        nombre_simulations=nombre_simulations_greeks, taux_sans_risque=taux_sans_risque,
        volatilite=volatilite, taux_dividende=taux_dividende, graine=GRAINE,
    )
    range_spots = np.linspace(0.6 * spot_initial, 1.4 * spot_initial, 25)
    return plot_profil_delta(range_spots, params_pricing, params_autocall, spot_reference_barrieres=spot_initial)


@st.cache_data(show_spinner="Distribution des prix Monte Carlo...")
def fig_distribution(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an, taux_sans_risque, volatilite, taux_dividende, nombre_simulations):
    params_autocall = _params_autocall(
        barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an
    )
    params_pricing = dict(
        spot_initial=spot_initial, taux_sans_risque=taux_sans_risque, volatilite=volatilite,
        taux_dividende=taux_dividende, graine=GRAINE,
    )
    return plot_distribution_prix(nombre_simulations, params_pricing, params_autocall)


def fig_distribution_pnl_hedging(pnl_finaux, pnl_moyen, percentile_5, percentile_95):
    """Histogramme du P&L de hedging (pas de fonction dédiée dans viz/scenarios.py : construit ici avec la même palette)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    _appliquer_style(ax)

    ax.hist(pnl_finaux, bins=40, color=BLEU_MARINE, alpha=0.85, edgecolor="white", zorder=2)
    ax.axvline(0, color=GRIS_FONCE, linestyle=":", linewidth=1.3, zorder=3, label="P&L nul")
    ax.axvline(pnl_moyen, color=ACCENT_BARRIERE, linewidth=2, zorder=3, label=f"P&L moyen : {pnl_moyen:+.2f}")
    ax.axvline(percentile_5, color=ROUGE_PERTE, linestyle="--", linewidth=1.3, zorder=3, label=f"Percentile 5% : {percentile_5:+.2f}")
    ax.axvline(percentile_95, color=VERT_PROTEGE, linestyle="--", linewidth=1.3, zorder=3, label=f"Percentile 95% : {percentile_95:+.2f}")

    ax.set_xlabel("P&L final de la stratégie de hedging (par unité de notionnel de 100)")
    ax.set_ylabel("Nombre de trajectoires")
    ax.set_title("Distribution du P&L de hedging", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    return fig


def fig_historique_mtm(df_historique):
    """
    Évolution dans le temps du prix, du coupon fair-value et du delta,
    d'après l'historique SQLite (data/database.py) — 3 sous-graphiques
    empilés partageant le même axe des dates, même palette que
    viz/scenarios.py.
    """
    fig, (ax_prix, ax_coupon, ax_delta) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax in (ax_prix, ax_coupon, ax_delta):
        _appliquer_style(ax)

    dates = df_historique["date"]

    ax_prix.plot(dates, df_historique["prix_produit_pct"], color=BLEU_MARINE, marker="o", markersize=3, linewidth=1.5, zorder=3)
    ax_prix.set_ylabel("Prix (% notionnel)")
    ax_prix.set_title("Historique MTM du produit", fontsize=13, fontweight="bold")

    ax_coupon.plot(dates, df_historique["coupon_fair_value"] * 100, color=ACCENT_BARRIERE, marker="o", markersize=3, linewidth=1.5, zorder=3)
    ax_coupon.set_ylabel("Coupon fair-value (%)")

    ax_delta.plot(dates, df_historique["delta"], color=VERT_PROTEGE, marker="o", markersize=3, linewidth=1.5, zorder=3)
    ax_delta.axhline(0, color=GRIS_FONCE, linewidth=1, zorder=1)
    ax_delta.set_ylabel("Delta")
    ax_delta.set_xlabel("Date")

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _enregistrer_snapshot_si_necessaire(
    spot, vol, dividende, barriere_rappel, barriere_coupon, barriere_protection,
    prix, coupon, delta, vega, gamma, theta,
):
    """
    Enregistre un nouveau snapshot MTM dans l'historique SQLite, SAUF si
    le dernier snapshot enregistré a moins d'une heure : Streamlit
    ré-exécute tout le script à chaque interaction avec un widget (curseur,
    bouton...), donc sans ce throttling on insérerait une nouvelle ligne à
    chaque petit réglage de la barre latérale plutôt qu'un point par
    consultation réelle du dashboard dans le temps.
    """
    dernier = dernier_snapshot()
    maintenant = datetime.now(timezone.utc)

    if dernier is not None:
        date_dernier = datetime.fromisoformat(dernier["date"])
        if maintenant - date_dernier < timedelta(hours=1):
            return  # dernier snapshot trop récent : on ne réenregistre pas

    enregistrer_snapshot(
        spot, vol, dividende, barriere_rappel, barriere_coupon, barriere_protection,
        prix, coupon, delta, vega, gamma, theta,
    )


# ============================================================================
# Titre et description
# ============================================================================

st.title("Phoenix Autocall — Simulateur de pitch")
st.markdown(
    """
    Produit structuré autocallable sur une action (**Apple Inc., AAPL**) :
    versement d'un **coupon conditionnel** tant que le sous-jacent reste
    au-dessus de la barrière de coupon, **remboursement anticipé** du capital
    dès que le sous-jacent atteint la barrière de rappel, et **protection du
    capital** à maturité si le sous-jacent reste au-dessus de la barrière de
    protection (sinon, perte en capital proportionnelle à la baisse). Le
    sous-jacent versant un dividende, la diffusion simulée en tient compte
    (drift risque-neutre r - q). Ajustez les paramètres dans la barre
    latérale : tout le dashboard se recalcule automatiquement.
    """
)

# ============================================================================
# Données de marché en direct (Twelve Data)
# ============================================================================


def _recuperer_donnees_marche():
    """
    Callback du bouton "Récupérer en direct" : va chercher le spot, la
    volatilité historique (252 jours) et le rendement du dividende sur
    Twelve Data, et pré-remplit les widgets Spot initial / Volatilité /
    Taux de dividende (via st.session_state, lues par les widgets grâce à
    leur `key`). En cas d'échec (clé API manquante, quota dépassé, symbole
    non accessible sur le plan...), affiche un message d'erreur clair et
    laisse les valeurs manuelles inchangées — le dashboard reste utilisable
    sans connexion à l'API.
    """
    try:
        spot = recuperer_spot_actuel(SYMBOLE_AAPL)
        historique = recuperer_historique_prix(SYMBOLE_AAPL, nombre_jours=252)
        volatilite = calculer_volatilite_historique(historique)
        dividende = recuperer_dividende_yield(SYMBOLE_AAPL)
    except ErreurMarketData as exc:
        st.session_state["erreur_donnees_marche"] = str(exc)
        st.session_state["info_donnees_marche"] = None
        return

    st.session_state["erreur_donnees_marche"] = None
    st.session_state["spot_initial"] = float(spot)
    st.session_state["volatilite_pct"] = min(60.0, max(5.0, round(volatilite * 100, 1)))
    st.session_state["taux_dividende_pct"] = min(10.0, max(0.0, round(dividende * 100, 2)))
    st.session_state["info_donnees_marche"] = (
        f"Spot {spot:.2f}, vol {volatilite:.1%} et dividende {dividende:.2%} récupérés (AAPL, Twelve Data)."
    )


# ============================================================================
# Barre latérale — paramètres
# ============================================================================

st.sidebar.header("Données de marché")
st.sidebar.button(
    "🔄 Récupérer spot & vol en direct",
    on_click=_recuperer_donnees_marche,
    help=(
        "Récupère le dernier spot, la volatilité historique (252 jours) et "
        f"le rendement du dividende de l'action AAPL ({SYMBOLE_AAPL}) via "
        "Twelve Data, et pré-remplit le spot initial, la volatilité et le "
        "taux de dividende ci-dessous. Nécessite TWELVE_DATA_API_KEY dans "
        ".env ; résultat mis en cache 4h."
    ),
)
if st.session_state.get("erreur_donnees_marche"):
    st.sidebar.error(st.session_state["erreur_donnees_marche"])
elif st.session_state.get("info_donnees_marche"):
    st.sidebar.success(st.session_state["info_donnees_marche"])

st.sidebar.header("Paramètres du produit")
spot_initial = st.sidebar.number_input("Spot initial", min_value=1.0, value=309.42, step=1.0, key="spot_initial")
barriere_rappel_pct = st.sidebar.slider("Barrière de rappel (%)", 50, 150, 100, step=5)
barriere_protection_pct = st.sidebar.slider(
    "Barrière de protection (%)", 0, 100, 60, step=5,
    help="En dessous de ce niveau à maturité, le capital n'est plus protégé (perte proportionnelle à la baisse).",
)
barriere_coupon_pct = st.sidebar.slider(
    "Barrière de coupon (%)", 0, 100, 70, step=5,
    help="Au-dessus de ce niveau à une date d'observation, le coupon de la période est versé. Indépendante de la barrière de protection : entre les deux, le capital peut être protégé sans coupon.",
)
if barriere_coupon_pct < barriere_protection_pct:
    st.sidebar.warning(
        "⚠️ La barrière de coupon (%.0f%%) est sous la barrière de protection (%.0f%%) : "
        "configuration inhabituelle (normalement barrière de coupon ≥ barrière de protection)."
        % (barriere_coupon_pct, barriere_protection_pct)
    )
coupon_taux_pct = st.sidebar.slider("Coupon annuel (%)", 0.0, 20.0, 8.0, step=0.5)
maturite_annees = st.sidebar.slider("Maturité (années)", 1, 10, 7, step=1)
frequence_label = st.sidebar.selectbox("Fréquence d'observation", ["Annuel", "Semestriel", "Trimestriel"], index=0)
frequence_observations_par_an = {"Annuel": 1, "Semestriel": 2, "Trimestriel": 4}[frequence_label]

st.sidebar.header("Hypothèses de marché")
volatilite_pct = st.sidebar.slider("Volatilité (%)", 5.0, 60.0, 20.0, step=1.0, key="volatilite_pct")
taux_dividende_pct = st.sidebar.slider(
    "Taux de dividende (%)", 0.0, 10.0, 0.35, step=0.05, key="taux_dividende_pct",
    help="Rendement du dividende annualisé du sous-jacent (AAPL ~0.35% au 23/08/2026, Twelve Data). Réduit le drift risque-neutre de la simulation (r - q).",
)
taux_sans_risque_pct = st.sidebar.slider("Taux sans risque (%)", -2.0, 10.0, 3.0, step=0.25)

st.sidebar.header("Simulation")
nombre_simulations = st.sidebar.select_slider(
    "Nombre de simulations Monte Carlo", options=[1000, 2000, 5000, 10000, 20000], value=5000
)
rebalancing_label = st.sidebar.selectbox(
    "Fréquence de rebalancing (hedging)", ["Hebdomadaire", "Mensuel", "Trimestriel"], index=1
)
frequence_rebalancing_par_an = {"Hebdomadaire": 52, "Mensuel": 12, "Trimestriel": 4}[rebalancing_label]
nombre_trajectoires_hedging = st.sidebar.slider(
    "Nombre de trajectoires (hedging desk)", 10, 100, 30, step=10,
    help="Le hedging desk est beaucoup plus coûteux à simuler que le pricing (un repricing Monte Carlo à chaque date de rebalancing) : ce nombre est gardé plus faible pour rester interactif.",
)

st.sidebar.header("Risque de crédit (SRI)")
LABELS_CRM = {
    1: "1 — Investment grade",
    2: "2 — Bonne qualité",
    3: "3 — Qualité moyenne",
    4: "4 — Spéculatif",
    5: "5 — Très spéculatif",
    6: "6 — Défaut imminent / non noté",
}
classe_crm = st.sidebar.selectbox(
    "Classe de risque de crédit de l'émetteur (CRM)",
    options=list(LABELS_CRM.keys()),
    index=0,
    format_func=lambda x: LABELS_CRM[x],
    help=(
        "Credit Risk Measure PRIIPs (1 à 6) : dépend de la notation de "
        "l'émetteur, pas du produit lui-même, donc fixé ici plutôt que "
        "calculé. Par défaut 1 (émetteur investment grade)."
    ),
)

# Conversion des barrières/taux en ratios/décimales pour les modules de calcul
barriere_rappel = barriere_rappel_pct / 100
barriere_protection = barriere_protection_pct / 100
barriere_coupon = barriere_coupon_pct / 100
coupon_taux = coupon_taux_pct / 100
volatilite = volatilite_pct / 100
taux_dividende = taux_dividende_pct / 100
taux_sans_risque = taux_sans_risque_pct / 100

args_produit = (
    spot_initial, barriere_rappel, barriere_protection, barriere_coupon,
    coupon_taux, maturite_annees, frequence_observations_par_an,
)
args_marche = (taux_sans_risque, volatilite, taux_dividende)

# ============================================================================
# Onglets
# ============================================================================

onglet_pricing, onglet_scenarios, onglet_greeks, onglet_hedging, onglet_distribution, onglet_historique = st.tabs(
    ["Pricing", "Scénarios", "Risque (Greeks)", "Hedging desk", "Distribution des prix", "Historique MTM"]
)

# --- Onglet Pricing ----------------------------------------------------------
with onglet_pricing:
    resultat_pricing = calculer_pricing(*args_produit, *args_marche, nombre_simulations)

    col1, col2, col3 = st.columns(3)
    col1.metric("Prix moyen", f"{resultat_pricing['prix_moyen_pct_notionnel']:.2f}% du notionnel")
    borne_basse, borne_haute = resultat_pricing["intervalle_confiance_95"]
    col2.metric("Intervalle de confiance 95%", f"[{borne_basse:.2f}%, {borne_haute:.2f}%]")
    col3.metric("Probabilité de perte en capital", f"{resultat_pricing['probabilite_perte_capital']:.1%}")

    st.subheader("Coupon fair-value")
    coupon_fair_value = calculer_coupon_fair_value(*args_produit, *args_marche, nombre_simulations)
    col_coupon_1, col_coupon_2 = st.columns(2)
    col_coupon_1.metric(
        "Coupon fair-value calculé",
        f"{coupon_fair_value:+.2%}",
        help=(
            "Coupon annuel qui ferait pricer le produit exactement au pair "
            "(100% du notionnel), aux barrières et données de marché "
            "actuelles (spot, volatilité, dividende) — calculé par "
            "pricing/coupon_solver.py, indépendamment du coupon fixe réglé "
            "ci-contre dans la barre latérale."
        ),
    )
    col_coupon_2.metric(
        "Coupon fixe (barre latérale)",
        f"{coupon_taux_pct:.2f}%",
        help="Le coupon actuellement utilisé pour tous les autres calculs du dashboard (Pricing, Greeks, Hedging...) : réglable via le curseur 'Coupon annuel (%)'.",
    )
    if coupon_fair_value < 0:
        st.caption("⚠️ Coupon fair-value négatif : aux paramètres actuels, le produit vaut plus de 100% du notionnel même sans coupon (barrières trop favorables au client).")

    st.subheader("Probabilité de rappel anticipé par date d'observation")
    probas_rappel = resultat_pricing["probabilite_rappel_par_date"]
    if len(probas_rappel) > 0:
        fig_proba, ax = plt.subplots(figsize=(10, 3.5))
        _appliquer_style(ax)
        dates = np.arange(1, len(probas_rappel) + 1)
        ax.bar(dates, probas_rappel * 100, color=BLEU_MARINE, zorder=2)
        ax.set_xticks(dates)
        ax.set_xlabel("Date d'observation")
        ax.set_ylabel("Probabilité (%)")
        fig_proba.tight_layout()
        st.pyplot(fig_proba)
        plt.close(fig_proba)
    else:
        st.caption("Aucune date de rappel anticipé possible avant la maturité avec cette configuration.")

    st.subheader("Diagramme de payoff à maturité")
    fig1 = fig_payoff(spot_initial, barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an)
    st.pyplot(fig1)
    plt.close(fig1)

    st.subheader("Indicateur de risque (SRI — méthodologie PRIIPs)")
    resultat_sri = calculer_sri(
        resultat_pricing,
        _params_autocall(barriere_rappel, barriere_protection, barriere_coupon, coupon_taux, maturite_annees, frequence_observations_par_an),
        classe_crm=classe_crm,
    )
    col_sri1, col_sri2, col_sri3 = st.columns(3)
    col_sri1.metric(
        "VEV (VaR-Equivalent Volatility)", f"{resultat_sri['vev']:.2%}",
        help=(
            "Volatilité annualisée équivalente à la VaR à 97.5% du produit sur son horizon "
            f"de recommandation ({resultat_sri['horizon_recommande_annees']:.0f} ans), obtenue par "
            "expansion de Cornish-Fisher sur la distribution Monte Carlo déjà simulée "
            "(pricing/sri_calculator.py)."
        ),
    )
    col_sri2.metric(
        "Market Risk Measure (MRM)", f"{resultat_sri['classe_mrm']} / 7",
        help="Classe de risque de marché déduite de la VEV selon les seuils officiels PRIIPs (Annexe III).",
    )
    col_sri3.metric(
        "Summary Risk Indicator (SRI)", f"{resultat_sri['sri']} / 7",
        help=(
            f"Combine le MRM ({resultat_sri['classe_mrm']}) et le CRM choisi dans la barre latérale "
            f"({classe_crm}) via la matrice officielle de combinaison PRIIPs."
        ),
    )
    st.caption(
        f"VaR à 97.5% sous-jacente : {resultat_sri['var_97_5']:+.2%}. Échelle SRI : 1 (risque le plus "
        "faible) à 7 (risque le plus élevé)."
    )

# --- Onglet Scénarios --------------------------------------------------------
with onglet_scenarios:
    nombre_trajectoires_affichees = st.slider("Nombre de trajectoires affichées", 5, 40, 15, step=5)
    fig2 = fig_trajectoires(*args_produit, *args_marche, nombre_trajectoires_affichees)
    st.pyplot(fig2)
    plt.close(fig2)

# --- Onglet Risque (Greeks) --------------------------------------------------
with onglet_greeks:
    delta, vega, gamma, theta, nombre_simulations_greeks = calculer_greeks_actuels(*args_produit, *args_marche, nombre_simulations)
    if nombre_simulations_greeks < nombre_simulations:
        st.caption(f"Greeks calculés avec {nombre_simulations_greeks:,} simulations (plafonnées pour rester interactif).".replace(",", " "))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Delta", f"{delta:+.4f}", help="Variation du prix (% du notionnel) pour 1 unité de variation du spot.")
    col2.metric("Vega", f"{vega:+.3f}", help="Variation du prix (% du notionnel) pour 1 point de volatilité.")
    col3.metric(
        "Gamma", f"{gamma:+.6f}",
        help=(
            "Variation du delta pour 1 unité de variation du spot (dérivée seconde du prix). "
            "Élevé près des barrières : le delta y devient rapidement obsolète si le spot bouge, "
            "d'où le gap risk vu dans l'onglet Hedging desk."
        ),
    )
    col4.metric(
        "Theta", f"{theta:+.4f}",
        help=(
            "Perte de valeur du produit (% du notionnel) pour chaque jour qui passe, à spot et "
            "volatilité inchangés : moins de dates d'observation restantes, incertitude sur le "
            "capital qui se résout plus vite. Signal fin (un seul jour sur plusieurs années), "
            "peut rester bruyant même avec beaucoup de simulations."
        ),
    )

    st.subheader("Profil de delta selon le spot")
    fig3 = fig_profil_delta(*args_produit, *args_marche, nombre_simulations)
    st.pyplot(fig3)
    plt.close(fig3)

# --- Onglet Hedging desk ------------------------------------------------------
with onglet_hedging:
    stats_hedging = calculer_hedging(*args_produit, *args_marche, nombre_trajectoires_hedging, frequence_rebalancing_par_an)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("P&L moyen", f"{stats_hedging['pnl_moyen']:+.2f}")
    col2.metric("Écart-type", f"{stats_hedging['pnl_ecart_type']:.2f}")
    col3.metric("Percentile 5%", f"{stats_hedging['percentile_5']:+.2f}")
    col4.metric("Percentile 95%", f"{stats_hedging['percentile_95']:+.2f}")

    fig4 = fig_distribution_pnl_hedging(
        stats_hedging["pnl_finaux"], stats_hedging["pnl_moyen"], stats_hedging["percentile_5"], stats_hedging["percentile_95"]
    )
    st.pyplot(fig4)
    plt.close(fig4)

    st.markdown(
        """
        **Pourquoi le P&L de hedging n'est jamais parfaitement nul ("gap risk")**

        Le desk couvre sa position en rééquilibrant son delta à intervalles
        réguliers (ici, {rebalancing}). Entre deux rééquilibrages, le vrai
        delta continue de bouger avec le spot — l'écart crée un P&L résiduel.
        Ce risque est particulièrement marqué **près des barrières** : le
        payoff du Phoenix Autocall y contient des sauts de valeur (rappel,
        coupon, protection), donc le delta y varie très vite. Si le spot
        franchit une barrière *entre* deux dates de rebalancing, la
        couverture était calibrée pour l'ancien régime de payoff et la perte
        associée n'est pas rattrapable. Les coûts de transaction ne sont pas
        modélisés dans cette version.
        """.format(rebalancing=rebalancing_label.lower())
    )

# --- Onglet Distribution des prix --------------------------------------------
with onglet_distribution:
    fig5 = fig_distribution(*args_produit, *args_marche, nombre_simulations)
    st.pyplot(fig5)
    plt.close(fig5)

# --- Onglet Historique MTM (SQLite) ------------------------------------------
with onglet_historique:
    st.caption(
        "Un snapshot (prix, coupon fair-value, Greeks) est enregistré automatiquement à "
        "chaque consultation du dashboard, au maximum une fois par heure."
    )
    nombre_jours_historique = st.slider("Nombre de jours d'historique affichés", 1, 90, 30, step=1)
    df_historique = recuperer_historique(nombre_jours=nombre_jours_historique)

    if df_historique.empty:
        st.info(
            "Aucun snapshot enregistré pour l'instant. Revenez consulter le dashboard "
            "plus tard pour voir l'historique se construire."
        )
    else:
        fig6 = fig_historique_mtm(df_historique)
        st.pyplot(fig6)
        plt.close(fig6)
        st.caption(f"{len(df_historique)} snapshot(s) sur les {nombre_jours_historique} derniers jours.")

# ============================================================================
# Historique MTM — enregistrement automatique (throttlé à 1 snapshot/heure)
# ============================================================================
# Placé en fin de script : Streamlit exécute tous les blocs `with onglet_...`
# ci-dessus à chaque rerun (quel que soit l'onglet visuellement actif), donc
# resultat_pricing, coupon_fair_value et les Greeks sont déjà calculés ici.
_enregistrer_snapshot_si_necessaire(
    spot_initial, volatilite, taux_dividende,
    barriere_rappel, barriere_coupon, barriere_protection,
    resultat_pricing["prix_moyen_pct_notionnel"], coupon_fair_value,
    delta, vega, gamma, theta,
)
