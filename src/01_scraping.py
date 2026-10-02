"""Phase 1 — Collecte des avis Booking des résidences StayHere.

Booking charge désormais ses avis en JavaScript (requête GraphQL « ReviewList »)
et protège ses pages par une vérification anti-robot : de simples requêtes HTTP
ne suffisent plus. On pilote donc un vrai navigateur Chromium avec Playwright :
  1. ouverture de la fiche de la résidence et du panneau « Lire tous les commentaires » ;
  2. capture de la requête ReviewList envoyée par la page elle-même ;
  3. rejeu de cette requête depuis la page, triée du plus récent au plus ancien,
     page par page, jusqu'à dépasser la date de début de la période demandée.

La fenêtre du navigateur doit rester visible : en mode headless, Booking refuse
de renvoyer les avis (« Request not supported »).

Installation (une fois) :
    pip install -r requirements.txt
    python -m playwright install chromium

Exemple :
    python src/01_scraping.py --debut 2025-10-01 --fin 2026-09-30 --langue fr
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from datetime import date, datetime, timezone

import pandas as pd
from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from tqdm import tqdm

import config

URL_FICHE = "https://www.booking.com/hotel/ma/{slug}.{langue}.html"

SELECTEURS = {
    "cookies": "#onetrust-accept-btn-handler",
    "bouton_avis": "[data-testid='fr-read-all-reviews']",
}

# Rejoue la requête GraphQL depuis la page (mêmes cookies, mêmes en-têtes).
JS_FETCH = """async ([url, headers, body]) => {
    const r = await fetch(url, {method: 'POST', headers, body: JSON.stringify(body),
                                credentials: 'include'});
    return {status: r.status, text: await r.text()};
}"""


def capturer_requete_avis(page: Page, residence: dict, langue: str) -> dict | None:
    """Ouvre la fiche et renvoie le modèle de requête ReviewList envoyé par Booking."""
    modele: dict = {}

    def sur_requete(req):
        if (not modele and "graphql" in req.url and req.post_data
                and "ReviewList" in req.post_data):
            modele["url"] = req.url
            modele["headers"] = {k: v for k, v in req.headers.items()
                                 if not k.startswith(":")
                                 and k.lower() not in ("content-length", "cookie")}
            modele["body"] = json.loads(req.post_data)

    page.on("request", sur_requete)
    try:
        page.goto(URL_FICHE.format(slug=residence["slug"], langue=langue),
                  wait_until="domcontentloaded", timeout=60_000)
        # La vérification anti-robot de Booking peut prendre quelques secondes
        # avant d'afficher la vraie fiche : on attend le bouton des avis.
        bouton = page.locator(SELECTEURS["bouton_avis"])
        try:
            bouton.first.wait_for(state="visible", timeout=45_000)
        except PlaywrightTimeout:
            print(f"  Bouton des avis introuvable — vérifiez le slug : {page.url}")
            return None
        page.wait_for_timeout(3_000)
        if page.locator(SELECTEURS["cookies"]).count():
            page.locator(SELECTEURS["cookies"]).first.click()
        # Le bouton peut être affiché avant que le JavaScript soit prêt :
        # on reclique tant que la requête ReviewList n'est pas partie.
        for _ in range(3):
            bouton.first.click()
            for _ in range(20):
                if modele:
                    break
                page.wait_for_timeout(500)
            if modele:
                break
    finally:
        page.remove_listener("request", sur_requete)
    if not modele:
        print("  Requête ReviewList non capturée (page modifiée par Booking ?)")
        return None
    return modele


def a_plat(carte: dict) -> dict:
    """Transforme une carte d'avis GraphQL en ligne du CSV."""
    client = carte.get("guestDetails") or {}
    sejour = carte.get("bookingDetails") or {}
    texte = carte.get("textDetails") or {}
    return {
        "note": carte.get("reviewScore"),
        "titre": texte.get("title"),
        "date_avis": datetime.fromtimestamp(carte["reviewedDate"], timezone.utc).date(),
        "pays": client.get("countryName"),
        "type_voyageur": client.get("guestTypeTranslation"),
        "chambre": (sejour.get("roomType") or {}).get("name"),
        "nuits": sejour.get("numNights"),
        "date_arrivee": sejour.get("checkinDate"),
        "positif": texte.get("positiveText"),
        "negatif": texte.get("negativeText"),
        "langue_avis": texte.get("lang"),
        "reponse_etablissement": bool(carte.get("partnerReply")),
        # Le nom de l'auteur n'est volontairement PAS collecté (loi 09-08).
    }


def collecter_residence(page: Page, residence: dict,
                        debut: date, fin: date, langue: str) -> list[dict]:
    modele = capturer_requete_avis(page, residence, langue)
    if modele is None:
        return []

    resultats = []
    for num in tqdm(range(config.MAX_PAGES_PAR_RESIDENCE),
                    desc=residence["residence"], unit="page"):
        corps = copy.deepcopy(modele["body"])
        corps["variables"]["input"].update({
            "sorter": "NEWEST_FIRST",
            "skip": num * config.AVIS_PAR_PAGE,
            "limit": config.AVIS_PAR_PAGE,
        })
        # Erreur serveur passagère (5xx) ou limitation (429) : on patiente et on réessaie
        for attente_s in (15, 30, 60, None):
            rep = page.evaluate(JS_FETCH, [modele["url"], modele["headers"], corps])
            if (rep["status"] != 429 and rep["status"] < 500) or attente_s is None:
                break
            tqdm.write(f"  HTTP {rep['status']} — nouvel essai dans {attente_s} s")
            page.wait_for_timeout(attente_s * 1000)
        if rep["status"] != 200:
            print(f"  HTTP {rep['status']} — arrêt pour {residence['residence']}")
            break
        donnees = json.loads(rep["text"])["data"]["reviewListFrontend"]
        if donnees.get("__typename") != "ReviewListFrontendResult":
            print(f"  Erreur Booking : {donnees.get('message')} — arrêt")
            break
        cartes = donnees.get("reviewCard") or []
        if not cartes:
            break

        trop_ancien = False
        for carte in cartes:
            avis = a_plat(carte)
            d = avis["date_avis"]
            if d > fin:
                continue
            if d < debut:
                trop_ancien = True
                continue
            resultats.append({**residence, **avis})
        if trop_ancien or len(cartes) < config.AVIS_PAR_PAGE:
            break
        page.wait_for_timeout(random.uniform(config.PAUSE_MIN_S, config.PAUSE_MAX_S) * 1000)
    return resultats


def main() -> None:
    p = argparse.ArgumentParser(description="Collecte des avis Booking StayHere")
    p.add_argument("--debut", required=True, help="AAAA-MM-JJ")
    p.add_argument("--fin", default=date.today().isoformat(), help="AAAA-MM-JJ")
    p.add_argument("--langue", default="fr",
                   help="langue d'affichage de Booking (fr, en-gb, …) : traduit les "
                        "pays / types de voyageur ; les avis restent dans leur langue d'origine")
    p.add_argument("--residence", action="append",
                   help="ne collecter que cette résidence (nom ou slug, option "
                        "répétable) ; ses avis remplacent les siens dans le CSV existant")
    args = p.parse_args()
    debut, fin = date.fromisoformat(args.debut), date.fromisoformat(args.fin)

    residences = config.RESIDENCES
    if args.residence:
        residences = [r for r in config.RESIDENCES
                      if r["residence"] in args.residence or r["slug"] in args.residence]
        inconnues = set(args.residence) - {v for r in residences
                                           for v in (r["residence"], r["slug"])}
        if inconnues:
            p.error(f"résidence(s) absente(s) de config.py : {', '.join(inconnues)}")

    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    tous = []
    with sync_playwright() as pw:
        navigateur = pw.chromium.launch(headless=False)
        for residence in residences:
            page = navigateur.new_page(locale="fr-FR",
                                       viewport={"width": 1400, "height": 900})
            try:
                avis = collecter_residence(page, residence, debut, fin, args.langue)
            except Exception as e:  # une résidence en échec ne bloque pas les autres
                print(f"  Échec pour {residence['residence']} : {e}")
                avis = []
            finally:
                page.close()
            if avis:
                # Un fichier dédié par résidence, en plus du fichier global
                fichier = config.DATA_RAW / f"avis_{residence['slug']}.csv"
                pd.DataFrame(avis).to_csv(fichier, index=False, encoding="utf-8-sig")
                print(f"  {len(avis)} avis → {fichier.name}")
            tous += avis
        navigateur.close()

    sortie = config.DATA_RAW / "avis_bruts.csv"
    df = pd.DataFrame(tous)
    if args.residence and sortie.exists():
        # Collecte partielle : on conserve les avis des autres résidences
        anciens = pd.read_csv(sortie)
        slugs = {r["slug"] for r in residences}
        df = pd.concat([anciens[~anciens["slug"].isin(slugs)], df], ignore_index=True)
    df.to_csv(sortie, index=False, encoding="utf-8-sig")
    print(f"{len(tous)} avis collectés — {len(df)} avis au total dans {sortie}")


if __name__ == "__main__":
    main()
