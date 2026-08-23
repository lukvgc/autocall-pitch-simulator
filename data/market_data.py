"""Récupération de données de marché via l'API Twelve Data, avec cache local."""

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Permet d'importer les autres modules du projet et de localiser le .env à
# la racine, que ce fichier soit exécuté directement ou importé.
RACINE_PROJET = Path(__file__).resolve().parent.parent
sys.path.append(str(RACINE_PROJET))

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv(RACINE_PROJET / ".env")

DOSSIER_CACHE = Path(__file__).resolve().parent / "cache"
DUREE_VALIDITE_CACHE = timedelta(hours=4)
URL_BASE = "https://api.twelvedata.com"

# Symbole Twelve Data pour l'action Apple Inc. (NASDAQ), sous-jacent de
# référence du projet.
SYMBOLE_AAPL = "AAPL"


class ErreurMarketData(Exception):
    """
    Erreur claire et explicite en cas d'échec de récupération de données
    de marché (clé API manquante, quota dépassé, symbole invalide, panne
    réseau...), à distinguer d'un plantage brut du programme.
    """


# ============================================================================
# Clé API
# ============================================================================


def _cle_api():
    cle = os.environ.get("TWELVE_DATA_API_KEY")
    if not cle:
        raise ErreurMarketData(
            "Clé API Twelve Data introuvable. Définissez TWELVE_DATA_API_KEY "
            "dans un fichier .env à la racine du projet (voir .env.example)."
        )
    return cle


# ============================================================================
# Cache local (fichiers JSON horodatés, valides 4h)
# ============================================================================


def _chemin_cache(nom):
    DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
    return DOSSIER_CACHE / f"{nom}.json"


def _lire_cache(nom):
    """Retourne les données en cache si elles existent et datent de moins de 4h, sinon None."""
    chemin = _chemin_cache(nom)
    if not chemin.exists():
        return None

    try:
        with open(chemin, "r", encoding="utf-8") as f:
            contenu = json.load(f)
        horodatage = datetime.fromisoformat(contenu["horodatage"])
    except (json.JSONDecodeError, KeyError, ValueError, OSError):
        return None  # cache corrompu ou illisible : on ignore, on rappellera l'API

    if datetime.now(timezone.utc) - horodatage > DUREE_VALIDITE_CACHE:
        return None  # cache expiré

    return contenu["donnees"]


def _ecrire_cache(nom, donnees):
    chemin = _chemin_cache(nom)
    contenu = {"horodatage": datetime.now(timezone.utc).isoformat(), "donnees": donnees}
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, indent=2)


# ============================================================================
# Appel API générique
# ============================================================================


def _appeler_api(endpoint, params):
    params = dict(params)
    params["apikey"] = _cle_api()

    try:
        reponse = requests.get(f"{URL_BASE}/{endpoint}", params=params, timeout=10)
    except requests.RequestException as exc:
        raise ErreurMarketData(f"Échec de l'appel à l'API Twelve Data ({endpoint}) : {exc}") from exc

    # Twelve Data renvoie {"status": "error", "code": ..., "message": ...}
    # dans le corps JSON, PARFOIS avec un code HTTP d'erreur (404, 429...),
    # parfois avec un 200. On lit donc toujours le corps en priorité (il
    # contient le message le plus utile) avant de se rabattre sur l'erreur
    # HTTP brute si la réponse n'est même pas du JSON exploitable.
    try:
        donnees = reponse.json()
    except ValueError:
        try:
            reponse.raise_for_status()
        except requests.RequestException as exc:
            raise ErreurMarketData(f"Échec de l'appel à l'API Twelve Data ({endpoint}) : {exc}") from exc
        raise ErreurMarketData(f"Réponse non-JSON inattendue de l'API Twelve Data ({endpoint}).")

    if isinstance(donnees, dict) and donnees.get("status") == "error":
        code = donnees.get("code")
        message = donnees.get("message", str(donnees))
        raise ErreurMarketData(f"Erreur API Twelve Data (code {code}) : {message}")

    try:
        reponse.raise_for_status()
    except requests.RequestException as exc:
        raise ErreurMarketData(f"Échec de l'appel à l'API Twelve Data ({endpoint}) : {exc}") from exc

    return donnees


# ============================================================================
# Fonctions publiques
# ============================================================================


def recuperer_spot_actuel(symbole):
    """
    Retourne le dernier prix de clôture disponible pour `symbole` (ex :
    SYMBOLE_AAPL pour l'action Apple Inc.).

    Le résultat est mis en cache localement (data/cache/) pendant 4h : un
    relancement du dashboard dans cet intervalle ne consomme pas de quota
    API supplémentaire (plan gratuit limité à 800 appels/jour).
    """
    nom_cache = f"spot_{symbole}"
    valeur_cache = _lire_cache(nom_cache)
    if valeur_cache is not None:
        return valeur_cache["prix"]

    donnees = _appeler_api("price", {"symbol": symbole})
    if "price" not in donnees:
        raise ErreurMarketData(f"Réponse inattendue de l'API Twelve Data pour le symbole '{symbole}' : {donnees}")

    prix = float(donnees["price"])
    _ecrire_cache(nom_cache, {"prix": prix})
    return prix


def recuperer_historique_prix(symbole, nombre_jours=252):
    """
    Retourne l'historique des `nombre_jours` derniers prix de clôture
    journaliers de `symbole`, en array numpy trié du plus ancien au plus
    récent. Même mécanisme de cache local (4h) que `recuperer_spot_actuel`.
    """
    nom_cache = f"historique_{symbole}_{nombre_jours}j"
    valeur_cache = _lire_cache(nom_cache)
    if valeur_cache is not None:
        return np.array(valeur_cache["prix"], dtype=float)

    donnees = _appeler_api(
        "time_series", {"symbol": symbole, "interval": "1day", "outputsize": nombre_jours}
    )
    valeurs = donnees.get("values")
    if not valeurs:
        raise ErreurMarketData(f"Réponse inattendue de l'API Twelve Data pour le symbole '{symbole}' : {donnees}")

    # L'API renvoie les valeurs du plus récent au plus ancien : on inverse
    # pour obtenir une série chronologique croissante
    prix = [float(v["close"]) for v in reversed(valeurs)]
    _ecrire_cache(nom_cache, {"prix": prix})
    return np.array(prix, dtype=float)


def recuperer_dividende_yield(symbole):
    """
    Retourne le rendement du dividende annualisé (en décimal, ex : 0.0035
    pour 0.35%) de `symbole`, via l'endpoint /statistics de Twelve Data
    (`dividends_and_splits.forward_annual_dividend_yield`, ou le rendement
    "trailing" si le prospectif est indisponible). Même mécanisme de cache
    local (4h) que les autres fonctions de ce module.
    """
    nom_cache = f"dividende_{symbole}"
    valeur_cache = _lire_cache(nom_cache)
    if valeur_cache is not None:
        return valeur_cache["rendement"]

    donnees = _appeler_api("statistics", {"symbol": symbole})
    try:
        dividendes = donnees["statistics"]["dividends_and_splits"]
    except (KeyError, TypeError):
        raise ErreurMarketData(f"Réponse inattendue de l'API Twelve Data pour le symbole '{symbole}' : {donnees}")

    rendement = dividendes.get("forward_annual_dividend_yield")
    if rendement is None:
        rendement = dividendes.get("trailing_annual_dividend_yield")
    if rendement is None:
        raise ErreurMarketData(f"Aucun rendement de dividende disponible pour le symbole '{symbole}'.")

    rendement = float(rendement)
    _ecrire_cache(nom_cache, {"rendement": rendement})
    return rendement


def calculer_volatilite_historique(historique_prix, jours_par_an=252):
    """
    Volatilité annualisée estimée à partir des log-rendements journaliers
    de `historique_prix` (array de prix, du plus ancien au plus récent) :
    écart-type des log-rendements journaliers, annualisé par
    racine(jours_par_an).
    """
    historique_prix = np.asarray(historique_prix, dtype=float)
    if len(historique_prix) < 2:
        raise ErreurMarketData("Au moins 2 prix sont nécessaires pour calculer une volatilité historique.")

    log_rendements = np.diff(np.log(historique_prix))
    return float(log_rendements.std(ddof=1) * np.sqrt(jours_par_an))


if __name__ == "__main__":
    try:
        spot = recuperer_spot_actuel(SYMBOLE_AAPL)
        print(f"Spot actuel AAPL ({SYMBOLE_AAPL}) : {spot}")

        historique = recuperer_historique_prix(SYMBOLE_AAPL, nombre_jours=252)
        print(
            f"Historique récupéré : {len(historique)} prix "
            f"(du {historique[0]:.2f} au {historique[-1]:.2f})"
        )

        volatilite = calculer_volatilite_historique(historique)
        print(f"Volatilité historique annualisée : {volatilite:.2%}")

        dividende = recuperer_dividende_yield(SYMBOLE_AAPL)
        print(f"Rendement du dividende (prospectif) : {dividende:.2%}")
    except ErreurMarketData as exc:
        print(f"Erreur de récupération des données de marché : {exc}")
