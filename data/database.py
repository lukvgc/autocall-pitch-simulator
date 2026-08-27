"""Historique du mark-to-market (MTM) du produit, stocké en local via SQLite (module natif, pas de serveur à installer)."""

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Permet d'importer ce module que ce fichier soit exécuté directement
# (python data/database.py) ou importé comme module du projet.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

# Fichier de base de données local, à côté de ce script (dans /data). Créé
# automatiquement au premier appel s'il n'existe pas encore.
CHEMIN_DB = Path(__file__).resolve().parent / "autocall_history.db"


def _connexion():
    """Ouvre une connexion SQLite vers le fichier local et s'assure que la table existe."""
    connexion = sqlite3.connect(CHEMIN_DB)
    _creer_table(connexion)
    return connexion


def _creer_table(connexion):
    """
    Crée la table mtm_history si elle n'existe pas encore.

    `CREATE TABLE IF NOT EXISTS` : ne fait rien si la table est déjà là
    (pas d'erreur), donc sûr à appeler à CHAQUE connexion plutôt qu'une
    seule fois à l'installation — pas besoin d'un script de migration
    séparé pour un projet de cette taille.
    """
    connexion.execute(
        """
        CREATE TABLE IF NOT EXISTS mtm_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,  -- identifiant unique auto-incrémenté, une ligne = un snapshot
            date TEXT NOT NULL,                    -- horodatage ISO 8601 UTC (ex : 2026-08-23T19:05:12+00:00)
            spot_sous_jacent REAL NOT NULL,
            volatilite_utilisee REAL NOT NULL,
            dividende_utilise REAL NOT NULL,
            barriere_rappel REAL NOT NULL,          -- les 3 barrières sont stockées séparément (paramètres
            barriere_coupon REAL NOT NULL,          -- indépendants du produit, cf. engine/payoff.py) : sans
            barriere_protection REAL NOT NULL,      -- elles, un snapshot ancien ne serait plus interprétable
            prix_produit_pct REAL NOT NULL,        -- prix moyen Monte Carlo, en % du notionnel
            coupon_fair_value REAL NOT NULL,        -- coupon annuel (décimal, ex : 0.0673), cf. pricing/coupon_solver.py
            delta REAL NOT NULL,
            vega REAL NOT NULL,
            gamma REAL NOT NULL,
            theta REAL NOT NULL
        )
        """
    )
    connexion.commit()


def enregistrer_snapshot(
    spot, vol, dividende, barriere_rappel, barriere_coupon, barriere_protection,
    prix, coupon, delta, vega, gamma, theta,
):
    """
    Insère un nouveau snapshot MTM dans l'historique, horodaté à
    maintenant (UTC).

    La requête INSERT est PARAMÉTRÉE : les valeurs sont passées à part
    (le tuple après la requête), à la place de points d'interrogation `?`
    dans le texte SQL, plutôt que d'être insérées directement dans la
    chaîne de caractères (ex : f"...VALUES ({spot}, ...)"). C'est la
    protection standard contre les injections SQL — ici les valeurs
    viennent du code de calcul et pas d'un formulaire utilisateur, mais
    c'est une habitude à prendre systématiquement : SQLite (comme toute
    base) ne fait aucune différence entre du SQL et de la donnée tant
    qu'on les mélange soi-même dans une chaîne.
    """
    horodatage = datetime.now(timezone.utc).isoformat()

    connexion = _connexion()
    try:
        # `with connexion:` fait un COMMIT automatique à la sortie du bloc
        # (ou un ROLLBACK si une exception est levée à l'intérieur) : la
        # transaction est validée ou annulée en bloc, jamais à moitié.
        with connexion:
            connexion.execute(
                """
                INSERT INTO mtm_history (
                    date, spot_sous_jacent, volatilite_utilisee, dividende_utilise,
                    barriere_rappel, barriere_coupon, barriere_protection,
                    prix_produit_pct, coupon_fair_value, delta, vega, gamma, theta
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    horodatage, spot, vol, dividende,
                    barriere_rappel, barriere_coupon, barriere_protection,
                    prix, coupon, delta, vega, gamma, theta,
                ),
            )
    finally:
        connexion.close()


def recuperer_historique(nombre_jours=30):
    """
    Retourne l'historique des `nombre_jours` derniers jours, sous forme de
    DataFrame pandas trié du plus ancien au plus récent (une ligne par
    snapshot).

    La date limite (aujourd'hui moins `nombre_jours`) est calculée côté
    Python puis passée en paramètre lié (`?`) à la clause WHERE, plutôt
    que formatée directement dans le texte SQL — même logique de sécurité
    que pour l'INSERT ci-dessus. `ORDER BY date ASC` trie chronologiquement
    (le plus ancien en premier), pratique pour tracer une courbe dans le
    temps sans avoir à retrier côté Python.
    """
    date_limite = (datetime.now(timezone.utc) - timedelta(days=nombre_jours)).isoformat()

    connexion = _connexion()
    try:
        return pd.read_sql_query(
            "SELECT * FROM mtm_history WHERE date >= ? ORDER BY date ASC",
            connexion,
            params=(date_limite,),
            parse_dates=["date"],
        )
    finally:
        connexion.close()


def dernier_snapshot():
    """
    Retourne le dernier snapshot enregistré (le plus récent), sous forme
    de dict, ou None si la table est encore vide.

    `ORDER BY date DESC` trie de la date la plus récente à la plus
    ancienne (DESC = décroissant), et `LIMIT 1` ne garde que la première
    ligne du résultat trié — donc exactement la ligne la plus récente.
    C'est la requête utilisée par le dashboard pour savoir si un nouveau
    snapshot doit être enregistré (throttling à 1h, cf. app/dashboard.py).
    """
    connexion = _connexion()
    connexion.row_factory = sqlite3.Row  # permet d'accéder aux colonnes par nom (comme un dict)
    try:
        ligne = connexion.execute("SELECT * FROM mtm_history ORDER BY date DESC LIMIT 1").fetchone()
    finally:
        connexion.close()

    return dict(ligne) if ligne is not None else None


if __name__ == "__main__":
    # Exemple d'utilisation : enregistre un snapshot avec des valeurs
    # illustratives (produit de référence AAPL), puis relit l'historique.
    enregistrer_snapshot(
        spot=309.42, vol=0.252, dividende=0.0035,
        barriere_rappel=1.0, barriere_coupon=0.7, barriere_protection=0.6,
        prix=102.17, coupon=0.0673, delta=0.0208, vega=-53.145, gamma=-0.01118, theta=0.0306,
    )
    print("Snapshot enregistré.")

    print("\nDernier snapshot :")
    print(dernier_snapshot())

    print("\nHistorique des 30 derniers jours :")
    print(recuperer_historique(nombre_jours=30))
