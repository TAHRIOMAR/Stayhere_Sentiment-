"""Configuration du projet : résidences StayHere à analyser.

Pour chaque résidence, copiez l'URL de sa page Booking, par exemple :
    https://www.booking.com/hotel/ma/stayhere-massira-twin-tower-square.fr.html
Le « slug » est la partie entre /hotel/ma/ et le premier point :
    stayhere-massira-twin-tower-square
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DATA_RAW = RACINE / "data" / "raw"
DATA_PROCESSED = RACINE / "data" / "processed"

# À compléter : une ligne par résidence (vérifiez chaque slug sur Booking).
RESIDENCES = [
    # « court » : libellé court utilisé dans les graphiques (doit être unique)
    {"ville": "Casablanca", "residence": "Maarif - Elite Residence", "court": "Maarif",
     "slug": "stayhere-massira-twin-tower-square"},
    {"ville": "Casablanca", "residence": "Oasis Premium Residence", "court": "Oasis",
     "slug": "stayhere-casablanca-oasis-premium-residence"},
    {"ville": "Casablanca", "residence": "CFC", "court": "CFC",
     "slug": "stayhere-cil-central-charm"},
    # {"ville": "Casablanca", "residence": "Gauthier 1", "slug": "..."},
    {"ville": "Rabat", "residence": "Agdal Collection", "court": "Agdal Collection",
     "slug": "stayhere-arribat-center-mall-agdal"},
    {"ville": "Rabat", "residence": "Agdal Quiet Living", "court": "Agdal Quiet",
     "slug": "stayhere"},
    {"ville": "Rabat", "residence": "Hassan Heritage", "court": "Hassan",
     "slug": "stayhere-hassan-av-mly-ismail"},
    {"ville": "Rabat", "residence": "Agdal Boutique Hotel", "court": "Agdal Boutique",
     "slug": "stayhere-agdal-elegance-retreat"},
    {"ville": "Rabat", "residence": "Hay Riad Residential Living", "court": "Hay Riad",
     "slug": "stayhere-hay-riad"},
    {"ville": "Agadir", "residence": "Marina Residential Living", "court": "Marina",
     "slug": "stayhere-agadir"},
]

# Collecte « polie »
PAUSE_MIN_S = 2.0
PAUSE_MAX_S = 5.0
AVIS_PAR_PAGE = 10                  # taille de page utilisée par Booking
MAX_PAGES_PAR_RESIDENCE = 300       # garde-fou (300 × 10 = 3 000 avis)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
