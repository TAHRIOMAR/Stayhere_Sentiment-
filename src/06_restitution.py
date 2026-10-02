"""Phase 6 — Restitution : rapport au propriétaire et tableau de bord (PDF).

Assemble les résultats des phases 3 à 5 (figures et tableaux de rapport/) :
  - rapport/rapport_proprietaire.pdf : rapport rédigé (A4 portrait)
  - rapport/tableau_de_bord.pdf      : synthèse visuelle (A4 paysage, 2 pages)

Le rapport est construit pour la décision :
  - une page « Décisions à prendre » en tête ;
  - la comparaison des villes et le classement des résidences ;
  - une TRIANGULATION par résidence (note, ton des textes, irritants cités) : un
    constat n'est retenu que si plusieurs sources concordent ;
  - la distinction problèmes du réseau / d'une ville / d'une résidence ;
  - un plan d'action en quatre volets : faire (étendre), corriger, améliorer, ajuster.

Les chiffres et les classements sont recalculés à chaque exécution. Les textes
qualitatifs (CONSTATS, ACTIONS) résument la lecture des verbatims : à relire si de
nouvelles résidences ou périodes sont ajoutées.

    python src/03_eda.py && python src/04_sentiment.py && python src/05_aspects.py
    python src/06_restitution.py
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import config
import graphes as g

RAPPORT = config.RACINE / "rapport"
FIG, TAB = g.FIGURES, g.TABLES

# Règles de triangulation
ECART_POINTS = 5.0        # écart (points de %) à la moyenne pour juger texte / irritants
MIN_TEXTE_VILLE = 100     # avis avec texte minimum pour qu'une ville compte dans la portée
SEUIL_RESEAU = 7.0        # % d'irritants dans chaque grande ville => problème du réseau
MIN_TEXTE_RESIDENCE = 50  # avis avec texte minimum pour désigner un « point chaud »

# ------------------------------------------------------------------ contenu

# Ce que disent concrètement les clients, par thème (lecture des verbatims)
CONSTATS = {
    "Propreté": "cheveux ou taches sur la literie, logement pas remis en état entre deux "
                "séjours, ménage non fait pendant les séjours de plusieurs nuits",
    "Salle de bain & eau": "pression ou eau chaude insuffisante, fuites, douche étroite ou "
                           "abîmée, tuyauterie et aération bruyantes",
    "Personnel & accueil": "première force citée, mais plaintes sur l'absence de personnel "
                           "le soir et à l'arrivée, et sur un accueil peu chaleureux",
    "État & décoration": "mobilier ou poignées cassés, peinture qui s'écaille, logements "
                         "qui vieillissent",
    "Bruit & calme": "voisins bruyants la nuit, circulation, travaux, bruits de couloir et "
                     "de tuyauterie",
    "Équipements & cuisine": "ustensiles de cuisine manquants, une seule serviette pour "
                             "plusieurs personnes, produits de base absents, télévision ou "
                             "machine à laver en panne",
    "Check-in & communication": "serrure électronique en panne, attente à l'arrivée "
                                "(jusqu'à 25 min), message de reconfirmation jugé anxiogène",
    "Emplacement": "emplacement très apprécié ; quelques clients jugent le quartier peu "
                   "sûr ou la localisation GPS erronée",
    "Literie & confort": "matelas, oreillers ou canapé-lit inconfortables",
    "Climatisation & chauffage": "climatisation en panne ou absente dans certaines chambres",
    "Accès & signalétique": "aucune enseigne à l'extérieur, adresse mal référencée sur "
                            "Google Maps et les applications de VTC",
    "Espace & taille": "logements ou salles de bain jugés petits, chambre attribuée plus "
                       "petite que celle réservée",
    "Rapport qualité/prix": "prix jugé élevé au regard de l'état du logement et des services",
    "Wi-Fi & internet": "connexion instable, gênante pour le télétravail",
    "Parking": "places de stationnement étroites",
}

# Action recommandée et indicateur de suivi, par thème
ACTIONS = {
    "Propreté": ("Check-list de ménage avec contrôle avant chaque arrivée (literie, sols, "
                 "salle de bain), audit surprise mensuel, ménage intermédiaire pour les "
                 "séjours de 3 nuits et plus.",
                 "% d'avis citant la propreté comme irritant"),
    "Salle de bain & eau": ("Maintenance préventive de la plomberie (pression, chauffe-eau, "
                            "fuites, portes et rideaux de douche, aération), intervention "
                            "sous 24 h.",
                            "Tickets plomberie ; % d'avis citant la salle de bain"),
    "Personnel & accueil": ("Présence ou astreinte joignable le soir, ou arrivée autonome "
                            "fiable (code et instructions envoyés la veille) ; formation à "
                            "l'accueil.",
                            "% d'avis citant l'accueil comme irritant"),
    "État & décoration": ("Tournée d'entretien trimestrielle (mobilier, peinture, poignées) "
                          "et budget de remise en état des logements les moins bien notés.",
                          "Note moyenne par logement"),
    "Bruit & calme": ("Règlement intérieur sur le bruit nocturne remis à l'arrivée, "
                      "intervention du gardien la nuit, étude d'insonorisation des fenêtres "
                      "côté rue.",
                      "% d'avis citant le bruit"),
    "Équipements & cuisine": ("Inventaire standard par logement (vaisselle, ustensiles, "
                              "serviettes selon le nombre de voyageurs, produits de base) "
                              "vérifié à chaque ménage ; réparation des appareils sous 48 h.",
                              "% d'avis citant les équipements"),
    "Check-in & communication": ("Tester les serrures électroniques chaque semaine ; message "
                                 "d'arrivée clair envoyé la veille.",
                                 "% d'avis citant le check-in"),
    "Accès & signalétique": ("Enseigne extérieure et fiche Google Maps corrigée.",
                             "% d'avis citant l'accès"),
    "Literie & confort": ("Plan de remplacement des matelas, oreillers et canapés-lits les "
                          "plus anciens.", "% d'avis citant la literie"),
    "Climatisation & chauffage": ("Contrôle de la climatisation avant chaque saison chaude.",
                                  "% d'avis citant la climatisation"),
    "Espace & taille": ("Attribuer le logement réservé (ou surclasser) ; photos et surfaces "
                        "exactes sur Booking.", "% d'avis citant l'espace"),
    "Rapport qualité/prix": ("Traiter d'abord les irritants d'état et de propreté, qui "
                             "nourrissent le sentiment de prix trop élevé.",
                             "% d'avis citant le prix"),
}
ACTION_DEFAUT = ("Analyser les verbatims et définir une action ciblée.",
                 "% d'avis citant le thème")

PLURIELS = {"Voyageur individuel": "voyageurs individuels", "Couple": "couples",
            "Famille": "familles", "Groupe": "groupes"}

COULEURS_VERDICT = {"Référence": "#2a78d6", "Dans la moyenne": "#898781",
                    "Vigilance": "#c98500", "Prioritaire": "#d03b3b"}

# ------------------------------------------------------------------ utilitaires


def fr(x: float, d: int = 1) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{fr(x, 0)} %"


def liste_fr(elements: list[str]) -> str:
    elements = list(elements)
    if len(elements) <= 1:
        return "".join(elements)
    return ", ".join(elements[:-1]) + " et " + elements[-1]


def enregistrer_polices() -> tuple[str, str]:
    """Segoe UI (Windows) si présente, sinon DejaVu Sans fournie avec matplotlib."""
    candidats = [
        (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf")),
        (Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf",
         Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"),
    ]
    for normal, gras in candidats:
        if normal.exists() and gras.exists():
            pdfmetrics.registerFont(TTFont("Texte", str(normal)))
            pdfmetrics.registerFont(TTFont("Texte-Gras", str(gras)))
            pdfmetrics.registerFontFamily("Texte", normal="Texte", bold="Texte-Gras")
            return "Texte", "Texte-Gras"
    return "Helvetica", "Helvetica-Bold"


POLICE, POLICE_GRAS = enregistrer_polices()
C = {k: colors.HexColor(v) for k, v in {
    "encre": g.ENCRE, "encre2": g.ENCRE_2, "discret": g.DISCRET, "grille": g.GRILLE,
    "surface": "#ffffff", "fond": "#f4f3ef", "positif": g.POSITIF, "negatif": g.NEGATIF,
}.items()}

S = {
    "titre": ParagraphStyle("titre", fontName=POLICE_GRAS, fontSize=24, leading=29,
                            textColor=C["encre"], spaceAfter=6),
    "soustitre": ParagraphStyle("soustitre", fontName=POLICE, fontSize=12, leading=16,
                                textColor=C["encre2"], spaceAfter=3),
    "h1": ParagraphStyle("h1", fontName=POLICE_GRAS, fontSize=15, leading=19,
                         textColor=C["encre"], spaceBefore=12, spaceAfter=7, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=POLICE_GRAS, fontSize=11.5, leading=15,
                         textColor=C["encre"], spaceBefore=9, spaceAfter=4, keepWithNext=1),
    "corps": ParagraphStyle("corps", fontName=POLICE, fontSize=10, leading=14.5,
                            textColor=C["encre"], spaceAfter=6, alignment=TA_LEFT),
    "puce": ParagraphStyle("puce", fontName=POLICE, fontSize=10, leading=14.5,
                           textColor=C["encre"], leftIndent=12, bulletIndent=2, spaceAfter=3),
    "decision": ParagraphStyle("decision", fontName=POLICE, fontSize=10, leading=14,
                               textColor=C["encre"], leftIndent=22, bulletIndent=0,
                               bulletFontName=POLICE_GRAS, bulletFontSize=11,
                               spaceAfter=7),
    "legende": ParagraphStyle("legende", fontName=POLICE, fontSize=8.5, leading=11,
                              textColor=C["discret"], spaceAfter=8),
    "cellule": ParagraphStyle("cellule", fontName=POLICE, fontSize=8.3, leading=10.8,
                              textColor=C["encre"]),
    "cellule_gras": ParagraphStyle("cellule_gras", fontName=POLICE_GRAS, fontSize=8.3,
                                   leading=10.8, textColor=C["encre"]),
    "verbatim": ParagraphStyle("verbatim", fontName=POLICE, fontSize=8.5, leading=11.5,
                               textColor=C["encre2"], leftIndent=10, spaceAfter=3),
}


def image(nom: str, largeur: float, hauteur_max: float | None = None) -> Image:
    chemin = FIG / f"{nom}.png"
    w, h = PILImage.open(chemin).size
    l, ht = largeur, largeur * h / w
    if hauteur_max and ht > hauteur_max:
        l, ht = hauteur_max * w / h, hauteur_max
    return Image(str(chemin), width=l, height=ht)


def tableau(lignes: list[list], largeurs: list[float], entete: bool = True,
            styles_sup: list | None = None) -> Table:
    lignes = [[c if not isinstance(c, str) else
               Paragraph(c, S["cellule_gras"] if (entete and i == 0) else S["cellule"])
               for c in ligne] for i, ligne in enumerate(lignes)]
    t = Table(lignes, colWidths=largeurs, repeatRows=1 if entete else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, C["grille"]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if entete:
        style += [("BACKGROUND", (0, 0), (-1, 0), C["fond"]),
                  ("LINEBELOW", (0, 0), (-1, 0), 0.8, C["discret"])]
    t.setStyle(TableStyle(style + (styles_sup or [])))
    return t


def puces(textes: list[str]) -> list[Paragraph]:
    return [Paragraph(t, S["puce"], bulletText="•") for t in textes]


def pastille(verdict: str) -> str:
    return f"<font color='{COULEURS_VERDICT[verdict]}'><b>● {verdict}</b></font>"


# ------------------------------------------------------------------ données


def charger() -> dict:
    lire = lambda nom, **kw: pd.read_csv(TAB / f"{nom}.csv", **kw)  # noqa: E731
    d = {
        "avis": pd.read_csv(config.DATA_PROCESSED / "avis_propres.csv",
                            parse_dates=["date_avis"]),
        "sentiment_avis": pd.read_csv(config.DATA_PROCESSED / "avis_sentiment.csv"),
        "kpi": lire("kpi_satisfaction", index_col=0),
        "kpi_villes": lire("kpi_villes", index_col=0),
        "tests": lire("tests_ecarts", index_col=0),
        "sentiment": lire("sentiment_par_residence", index_col=0),
        "sentiment_villes": lire("sentiment_par_ville", index_col=0),
        "irritants": lire("taux_irritants_par_residence", index_col=0),
        "themes": lire("themes_synthese", index_col=0),
        "voyageur": lire("note_par_type_voyageur", index_col=0),
        "trimestre": lire("evolution_trimestrielle", header=[0, 1], index_col=0),
        "verbatims": lire("verbatims_irritants"),
        "discordants": lire("avis_a_examiner"),
    }
    d["residences"] = [r for r in d["kpi"].index if r != "Ensemble"]
    d["villes"] = [v for v in d["kpi_villes"].index if v != "Ensemble"]
    d["themes_res"] = {r: lire(f"themes_{g.cle_residence(r)}", index_col=0)
                       for r in d["residences"]}
    d["themes_villes"] = {v: lire(f"themes_ville_{v.lower()}", index_col=0) for v in d["villes"]}
    d["periode"] = (f"{d['avis']['date_avis'].min():%d/%m/%Y} au "
                    f"{d['avis']['date_avis'].max():%d/%m/%Y}")
    d["priorites"] = d["themes"].dropna(subset=["priorite"]).sort_values(
        "priorite", ascending=False)
    s = d["sentiment_avis"][d["sentiment_avis"]["a_du_texte"]]
    d["n_texte"] = len(s)
    d["pct_positif"] = 100 * (s["sentiment"] == "positif").mean()
    d["pct_negatif"] = 100 * (s["sentiment"] == "négatif").mean()
    d["n_note_haute_texte_negatif"] = int(
        (d["discordants"]["concordance_note_texte"] == "note haute, texte négatif").sum())
    d["triangulation"] = trianguler(d)
    d["portee"] = portee_themes(d)
    d["reponse"] = effet_reponse(d)
    return d


def signal_proportion(p_res: float, n: int, p_moy: float) -> float:
    """Signal d'une proportion (en %) par rapport à la moyenne, pour un indicateur où
    « plus » est défavorable : ±2 écart significatif (≥ ECART_POINTS et test de
    proportion à 95 %), ±1 tendance (≥ ECART_POINTS mais non significatif), 0 sinon.
    Positif = favorable."""
    ecart = p_res - p_moy
    if abs(ecart) < ECART_POINTS or n == 0:
        return 0
    se = ((p_moy / 100) * (1 - p_moy / 100) / n) ** 0.5 * 100
    fort = abs(ecart) / se >= 1.96
    return (-1 if ecart > 0 else 1) * (2 if fort else 1)


def trianguler(d: dict) -> pd.DataFrame:
    """Confronte trois sources par résidence ; verdict selon leur concordance.
    Chaque signal : ±2 écart significatif, ±1 tendance, 0 dans la moyenne."""
    kpi, ens = d["kpi"], d["kpi"].loc["Ensemble"]
    irr = d["irritants"]
    irr_moy = (irr["pct_avec_irritant"] * irr["avis_texte"]).sum() / irr["avis_texte"].sum()
    lignes = []
    for r in d["residences"]:
        k = kpi.loc[r]
        n_texte = int(d["sentiment"].loc[r, "avis_texte"])
        # Note : significatif seulement si l'intervalle de confiance exclut la moyenne
        s_note = 2 if k["ic95_bas"] > ens["note_moyenne"] else (
            -2 if k["ic95_haut"] < ens["note_moyenne"] else 0)
        neg = d["sentiment"].loc[r, "pct_negatif"]
        s_texte = signal_proportion(neg, n_texte, d["pct_negatif"])
        ir = irr.loc[r, "pct_avec_irritant"]
        s_irr = signal_proportion(ir, int(irr.loc[r, "avis_texte"]), irr_moy)
        autres = [s_texte, s_irr]
        forts_moins = [s for s in [s_note] + autres if s == -2]
        forts_plus = [s for s in [s_note] + autres if s == 2]
        if (s_note == -2 and min(autres) < 0) or len(forts_moins) >= 2:
            verdict = "Prioritaire"
        elif len(forts_plus) >= 2 and s_note == 2 and min(autres) >= 0:
            verdict = "Référence"
        elif s_note >= 0 and (min(autres) == -2 or max(autres) < 0):
            verdict = "Vigilance"
        else:
            verdict = "Dans la moyenne"
        lignes.append({"residence": r, "ville": k["ville"], "avis": int(k["avis"]),
                       "note": k["note_moyenne"], "s_note": s_note,
                       "pct_negatif": neg, "s_texte": s_texte,
                       "pct_irritant": ir, "s_irritant": s_irr,
                       "reponse": k["pct_reponse_etablissement"], "verdict": verdict})
    t = pd.DataFrame(lignes).set_index("residence")
    t.attrs["irritant_moyen"] = irr_moy
    return t.sort_values("note", ascending=False)


def portee_themes(d: dict) -> pd.DataFrame:
    """Pour chaque thème : problème du réseau, d'une ville ou de quelques résidences ?"""
    grandes = [v for v in d["villes"] if d["themes_villes"][v]["avis_texte"].max() >= MIN_TEXTE_VILLE]
    lignes = []
    for theme, row in d["themes"].iterrows():
        par_ville = {v: d["themes_villes"][v].loc[theme, "pct_irritants"] for v in d["villes"]}
        seuil_chaud = max(10.0, 1.5 * row["pct_irritants"])
        chauds = [r for r in d["residences"]
                  if d["themes_res"][r].loc[theme, "avis_texte"] >= MIN_TEXTE_RESIDENCE
                  and d["themes_res"][r].loc[theme, "pct_irritants"] >= seuil_chaud]
        villes_chaudes = sorted({g.ville_de(r) for r in chauds}, key=g.rang_ville)
        if grandes and all(par_ville[v] >= SEUIL_RESEAU for v in grandes):
            portee = "Réseau"
        elif len(chauds) == 1:
            portee = "Résidence"
        elif chauds and len(villes_chaudes) == 1:
            portee = f"Ville : {villes_chaudes[0]}"
        elif chauds:
            portee = "Résidences"
        else:
            portee = "Diffus"
        lignes.append({"theme": theme, **{f"pct_{v}": par_ville[v] for v in d["villes"]},
                       "points_chauds": ", ".join(g.nom_court(r) for r in chauds),
                       "portee": portee, "priorite": row["priorite"],
                       "pct_irritants": row["pct_irritants"]})
    return pd.DataFrame(lignes).set_index("theme")


def effet_reponse(d: dict) -> dict:
    """Lien entre taux de réponse aux avis et satisfaction (association, pas causalité)."""
    t = d["triangulation"]
    res = {"rho": None, "p": None}
    try:
        from scipy.stats import spearmanr
        r = spearmanr(t["reponse"], t["note"])
        res.update(rho=r.statistic, p=r.pvalue)
    except ImportError:
        pass
    a = d["avis"]
    res["note_avec"] = a.loc[a["reponse_etablissement"], "note"].mean()
    res["note_sans"] = a.loc[~a["reponse_etablissement"], "note"].mean()
    return res


def p_texte(p: float) -> str:
    return "p &lt; 0,001" if p < 0.001 else f"p = {fr(p, 3)}"


# ------------------------------------------------------------------ décisions et plan


def residences_par_verdict(d: dict, verdict: str) -> list[str]:
    t = d["triangulation"]
    return list(t.index[t["verdict"] == verdict])


def top_irritants(d: dict, residence: str, n: int = 3) -> list[str]:
    tr = d["themes_res"][residence].sort_values("pct_irritants", ascending=False).head(n)
    return [f"{t.lower()} ({pct(tr.loc[t, 'pct_irritants'])})" for t in tr.index]


def decisions(d: dict) -> list[str]:
    """Les décisions clés, construites à partir des résultats."""
    t, por, ens = d["triangulation"], d["portee"], d["kpi"].loc["Ensemble"]
    out = []
    prio = residences_par_verdict(d, "Prioritaire")
    if prio:
        details = " ; ".join(f"<b>{g.nom_court(r)}</b> ({fr(t.loc[r, 'note'], 2)}/10, "
                             f"{pct(t.loc[r, 'pct_negatif'])} de textes négatifs)" for r in prio)
        out.append(f"<b>Lancer un plan de redressement ciblé</b> pour {details}. Leur note "
                   "est significativement sous la moyenne et au moins une autre source (ton "
                   "des textes, irritants cités) le confirme : ce sont les résidences qui "
                   "pèsent le plus sur l'image du réseau.")
    reseau = por[por["portee"] == "Réseau"].sort_values("priorite", ascending=False)
    if not reseau.empty:
        themes = liste_fr([f"<b>{th.lower()}</b> ({pct(reseau.loc[th, 'pct_irritants'])} des avis)"
                           for th in reseau.index[:3]])
        out.append(f"<b>Définir des standards communs à tout le réseau</b> pour {themes} : "
                   "ces irritants apparaissent dans toutes les grandes villes, ils relèvent "
                   "de l'organisation (process de ménage, maintenance, inventaire) et non "
                   "d'un site en particulier.")
    villes_th = por[por["portee"].str.startswith("Ville")]
    for th, row in villes_th.sort_values("priorite", ascending=False).head(2).iterrows():
        ville = row["portee"].split(" : ")[1]
        out.append(f"<b>{ville} : traiter en priorité « {th.lower()} »</b> "
                   f"({pct(row[f'pct_{ville}'])} des avis de {ville}), concentré sur "
                   f"{row['points_chauds']}.")
    # Thème du réseau avec un écart marqué entre villes
    for th, row in reseau.iterrows():
        vals = {v: row[f"pct_{v}"] for v in d["villes"]
                if d["themes_villes"][v]["avis_texte"].max() >= MIN_TEXTE_VILLE}
        if len(vals) >= 2 and max(vals.values()) >= 1.6 * min(vals.values()):
            haute, basse = max(vals, key=vals.get), min(vals, key=vals.get)
            out.append(f"<b>{haute} : renforcer en priorité « {th.lower()} »</b>, cité dans "
                       f"{pct(vals[haute])} des avis contre {pct(vals[basse])} à {basse}.")
            break
    meilleures = residences_par_verdict(d, "Référence")
    out.append(f"<b>Généraliser la réponse aux avis</b> (aujourd'hui "
               f"{pct(ens['pct_reponse_etablissement'])} en moyenne, de "
               f"{pct(t['reponse'].min())} à {pct(t['reponse'].max())} selon les sites) et "
               f"transférer les pratiques des résidences de référence "
               f"({liste_fr([g.nom_court(r) for r in meilleures])}).")
    v = d["voyageur"]
    if "Famille" in v.index:
        out.append(f"<b>Adapter l'offre aux familles</b>, clientèle la moins satisfaite "
                   f"({fr(v.loc['Famille', 'mean'], 2)}/10 contre "
                   f"{fr(v['mean'].max(), 2)} pour les {PLURIELS.get(v['mean'].idxmax(), '')}) : "
                   "équipements en quantité suffisante, literie d'appoint, calme.")
    return out


def classes_priorite(d: dict, n_corriger: int = 4, n_ameliorer: int = 3):
    """Classement par score de priorité (fréquence × points de note perdus) :
    les premiers thèmes sont à corriger, les suivants à améliorer."""
    ordre = list(d["priorites"].index)
    return ordre[:n_corriger], ordre[n_corriger:n_corriger + n_ameliorer]


def plan_action(d: dict) -> list[list[str]]:
    """Plan en quatre volets : Faire (étendre) · Corriger · Améliorer · Ajuster."""
    t, por, ens = d["triangulation"], d["portee"], d["kpi"].loc["Ensemble"]
    corriger, ameliorer = classes_priorite(d)
    m = d["priorites"]
    lignes = []

    def perimetre(theme: str) -> str:
        p = por.loc[theme, "portee"]
        chauds = por.loc[theme, "points_chauds"]
        if p == "Réseau":
            return "Groupe" + (f" (surtout {chauds})" if chauds else "")
        if p.startswith("Ville"):
            return f"{p.split(' : ')[1]} ({chauds})"
        return chauds or "Groupe"

    rep = d["reponse"]
    meilleures = residences_par_verdict(d, "Référence")
    lignes.append(["FAIRE", "Généraliser la réponse aux avis sous 48 h, en priorité aux avis "
                   "notés moins de 8, en citant l'action corrective.", "Groupe",
                   f"Taux de réponse : {pct(ens['pct_reponse_etablissement'])} en moyenne, "
                   f"{pct(t['reponse'].max())} au mieux ; avis avec réponse notés "
                   f"{fr(rep['note_avec'], 2)} contre {fr(rep['note_sans'], 2)}",
                   "Taux de réponse"])
    lignes.append(["FAIRE", "Documenter et transférer les pratiques des résidences de "
                   "référence (ménage, accueil, préparation des logements).", "Groupe",
                   f"Référence : {liste_fr([g.nom_court(r) for r in meilleures])}",
                   "Écart de note entre sites"])
    forces = d["themes"].sort_values("pct_forces", ascending=False).head(2)
    lignes.append(["FAIRE", "Mettre en avant dans les annonces les points forts reconnus : "
                   + liste_fr([f.lower() for f in forces.index]) + ".", "Groupe",
                   " ; ".join(f"{f} cité en positif par {pct(forces.loc[f, 'pct_forces'])}"
                              for f in forces.index), "Taux de conversion"])
    for th in corriger:
        action, suivi = ACTIONS.get(th, ACTION_DEFAUT)
        lignes.append(["CORRIGER", f"<b>{th}</b> — {action}", perimetre(th),
                       f"{pct(m.loc[th, 'pct_irritants'])} des avis ; −{fr(-m.loc[th, 'impact_note'], 1)} "
                       f"pt de note quand cité. {CONSTATS.get(th, '').capitalize()}", suivi])
    for th in ameliorer:
        action, suivi = ACTIONS.get(th, ACTION_DEFAUT)
        lignes.append(["AMÉLIORER", f"<b>{th}</b> — {action}", perimetre(th),
                       f"{pct(m.loc[th, 'pct_irritants'])} des avis ; −{fr(-m.loc[th, 'impact_note'], 1)} "
                       f"pt quand cité. {CONSTATS.get(th, '').capitalize()}", suivi])
    for r in residences_par_verdict(d, "Prioritaire"):
        lignes.append(["AJUSTER", f"Plan de redressement de <b>{g.nom_court(r)}</b> : audit "
                       "complet du site et traitement de ses principaux irritants.",
                       g.nom_court(r),
                       f"Note {fr(t.loc[r, 'note'], 2)} ; irritants : " + ", ".join(top_irritants(d, r)),
                       "Note mensuelle du site"])
    for r in residences_par_verdict(d, "Vigilance"):
        lignes.append(["AJUSTER", f"Surveiller <b>{g.nom_court(r)}</b> : la note reste "
                       "correcte mais les textes sont plus critiques que la moyenne.",
                       g.nom_court(r),
                       f"{pct(t.loc[r, 'pct_negatif'])} de textes négatifs (moyenne "
                       f"{pct(d['pct_negatif'])}) ; irritants : " + ", ".join(top_irritants(d, r, 2)),
                       "% de textes négatifs"])
    for th, row in por[por["portee"].isin(["Résidences"]) | por["portee"].str.startswith("Ville")] \
            .sort_values("priorite", ascending=False).head(3).iterrows():
        if th in corriger or th in ameliorer:
            continue
        action, suivi = ACTIONS.get(th, ACTION_DEFAUT)
        lignes.append(["AJUSTER", f"<b>{th}</b> — {action}", row["points_chauds"],
                       f"Irritant local : {row['points_chauds']}", suivi])
    v = d["voyageur"]
    if "Famille" in v.index:
        lignes.append(["AJUSTER", "Offre « famille » : serviettes et vaisselle selon le nombre "
                       "d'occupants, lit d'appoint, logements au calme attribués en priorité.",
                       "Groupe (surtout Rabat)",
                       f"Familles : {fr(v.loc['Famille', 'mean'], 2)}/10, profil le moins satisfait",
                       "Note des familles"])
    return lignes


# ------------------------------------------------------------------ rapport


def pied_de_page(c: rl_canvas.Canvas, doc) -> None:
    c.saveState()
    c.setFont(POLICE, 8)
    c.setFillColor(C["discret"])
    c.drawString(2 * cm, 1.2 * cm, "StayHere — Satisfaction des clients (avis Booking.com)")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    c.setStrokeColor(C["grille"])
    c.setLineWidth(0.5)
    c.line(2 * cm, 1.55 * cm, A4[0] - 2 * cm, 1.55 * cm)
    c.restoreState()


def tableau_villes(d: dict, largeur: float) -> Table:
    kv, sv = d["kpi_villes"], d["sentiment_villes"]
    cols = d["villes"] + ["Ensemble"]
    nb_res = d["avis"].groupby("ville")["residence"].nunique()
    lignes = [["Indicateur"] + cols]
    lignes.append(["Résidences"] + [str(nb_res.get(v, "")) for v in d["villes"]]
                  + [str(len(d["residences"]))])
    for lib, col, dec, suf in [
            ("Avis analysés", "avis", 0, ""), ("Note moyenne /10", "note_moyenne", 2, ""),
            ("Clients satisfaits (note ≥ 8)", "pct_satisfaits", 0, " %"),
            ("Clients insatisfaits (note < 6)", "pct_insatisfaits", 0, " %"),
            ("Avis avec réponse de l'établissement", "pct_reponse_etablissement", 0, " %")]:
        lignes.append([lib] + [fr(kv.loc[v, col], dec) + suf for v in cols])
    lignes.append(["Textes au ton négatif (modèle)"]
                  + [pct(sv.loc[v, "pct_negatif"]) for v in d["villes"]] + [pct(d["pct_negatif"])])
    n = len(cols)
    return tableau(lignes, [6.3 * cm] + [(largeur - 6.3 * cm) / n] * n)


def tableau_triangulation(d: dict, largeur: float) -> Table:
    t = d["triangulation"]
    sym = {2: "▲", 1: "(▲)", 0: "=", -1: "(▼)", -2: "▼"}
    coul = {2: g.POSITIF, 1: g.POSITIF, 0: g.DISCRET, -1: g.NEGATIF, -2: g.NEGATIF}

    def cellule(valeur: str, signe: int) -> str:
        return f"{valeur} <font color='{coul[signe]}'><b>{sym[signe]}</b></font>"

    lignes = [["Résidence", "Ville", "Note /10", "Textes négatifs", "Avis citant un irritant",
               "Verdict"]]
    for r, row in t.iterrows():
        lignes.append([f"<b>{g.nom_court(r)}</b> ({row['avis']})", row["ville"],
                       cellule(fr(row["note"], 2), row["s_note"]),
                       cellule(pct(row["pct_negatif"]), row["s_texte"]),
                       cellule(pct(row["pct_irritant"]), row["s_irritant"]),
                       pastille(row["verdict"])])
    lignes.append(["<i>Moyenne</i>", "", fr(d["kpi"].loc["Ensemble", "note_moyenne"], 2),
                   pct(d["pct_negatif"]), pct(t.attrs["irritant_moyen"]), ""])
    return tableau(lignes, [3.9 * cm, 2.3 * cm, 2.1 * cm, 2.6 * cm, 3.2 * cm,
                            largeur - 14.1 * cm])


def rapport(d: dict) -> Path:
    kpi, kv, res = d["kpi"], d["kpi_villes"], d["residences"]
    ens = kpi.loc["Ensemble"]
    t, por = d["triangulation"], d["portee"]
    largeur = A4[0] - 4 * cm
    story = []

    # --- Page 1 : décisions
    story += [
        Paragraph("Satisfaction des clients StayHere", S["titre"]),
        Paragraph(f"Analyse comparative des avis Booking.com — {len(d['villes'])} villes, "
                  f"{len(res)} résidences", S["soustitre"]),
        Paragraph(f"Période : du {d['periode']} · {int(ens['avis'])} avis analysés · "
                  f"rapport du {date.today():%d/%m/%Y}", S["soustitre"]),
        Spacer(1, 0.3 * cm),
        Paragraph("Les décisions à prendre", S["h1"]),
    ]
    for i, texte in enumerate(decisions(d), 1):
        story.append(Paragraph(texte, S["decision"], bulletText=f"{i}."))
    story += [Paragraph("Les chiffres clés par ville", S["h2"]), tableau_villes(d, largeur)]
    tv = d["tests"]
    if "Entre villes" in tv.index:
        story.append(Paragraph(
            f"Écart entre villes statistiquement significatif ({p_texte(tv.loc['Entre villes', 'p_valeur'])}). "
            + ("Agadir ne compte qu'une résidence et peu d'avis : ses chiffres sont indicatifs."
               if "Agadir" in d["villes"] and kv.loc["Agadir", "avis"] < 200 else ""),
            S["legende"]))
    story.append(PageBreak())

    # --- 1. Comparaison des villes
    meilleure_ville = kv.drop(index="Ensemble")["note_moyenne"].idxmax()
    moins_bonne_ville = kv.drop(index="Ensemble")["note_moyenne"].idxmin()
    ecart_intra = {v: t.loc[t["ville"] == v, "note"] for v in d["villes"]}
    story += [
        Paragraph("1. Comparaison des villes", S["h1"]),
        Paragraph(
            f"<b>{meilleure_ville}</b> obtient la meilleure note moyenne "
            f"({fr(kv.loc[meilleure_ville, 'note_moyenne'], 2)}), <b>{moins_bonne_ville}</b> la "
            f"plus basse ({fr(kv.loc[moins_bonne_ville, 'note_moyenne'], 2)}), avec "
            f"{pct(kv.loc[moins_bonne_ville, 'pct_insatisfaits'])} de clients insatisfaits contre "
            f"{pct(kv.loc[meilleure_ville, 'pct_insatisfaits'])}. Mais <b>l'écart se joue "
            "davantage entre résidences qu'entre villes</b> : "
            + " ; ".join(f"à {v}, les notes vont de {fr(n.min(), 2)} à {fr(n.max(), 2)}"
                         for v, n in ecart_intra.items() if len(n) > 1)
            + ". Les actions doivent donc cibler des sites précis plutôt qu'une ville entière.",
            S["corps"]),
        image("01_repartition_satisfaction", largeur, hauteur_max=13.5 * cm),
        image("02_distribution_notes", largeur, hauteur_max=5.6 * cm),
        PageBreak(),
    ]

    # --- 2. Triangulation
    story += [
        Paragraph("2. Classement des résidences et triangulation", S["h1"]),
        Paragraph(
            "Chaque résidence est jugée sur <b>trois sources indépendantes</b> : sa note Booking, "
            "le ton de ses avis écrits (analysé par un modèle d'intelligence artificielle) et la "
            "part d'avis qui citent au moins un irritant. Un verdict n'est posé que si plusieurs "
            "sources concordent.", S["corps"]),
        image("01b_classement_residences", largeur, hauteur_max=8.8 * cm),
        tableau_triangulation(d, largeur),
        Paragraph(
            f"▲ / ▼ meilleur / moins bon que la moyenne, écart statistiquement significatif · "
            f"(▲) / (▼) tendance (écart d'au moins {fr(ECART_POINTS, 0)} points, non significatif, "
            "souvent faute d'avis) · = dans la moyenne. Note : significative si l'intervalle de "
            "confiance à 95 % exclut la moyenne. <b>Prioritaire</b> = note significativement basse "
            "et une autre source défavorable ; <b>Référence</b> = note et une autre source "
            "significativement meilleures, aucune défavorable ; <b>Vigilance</b> = note correcte "
            "mais avis écrits plus critiques.", S["legende"]),
    ]
    for verdict, phrase in [("Référence", "modèles à suivre, confirmés par plusieurs sources"),
                            ("Prioritaire", "difficultés confirmées par plusieurs sources"),
                            ("Vigilance", "note correcte mais avis écrits plus critiques "
                                          "que la moyenne : signal précoce à surveiller")]:
        rs = residences_par_verdict(d, verdict)
        if rs:
            story.append(Paragraph(f"{pastille(verdict)} — "
                                   f"<b>{liste_fr([g.nom_court(r) for r in rs])}</b> : {phrase}.",
                                   S["corps"]))
    story.append(PageBreak())

    # --- 3. Évolution et profils
    q = d["trimestre"]
    tri = [["Trimestre"] + d["villes"]]
    for tr in q.index:
        tri.append([tr.replace("Q", " T")] +
                   [f"{fr(q.loc[tr, ('mean', v)], 2)}  ({int(q.loc[tr, ('count', v)])} avis)"
                    if ("mean", v) in q.columns and pd.notna(q.loc[tr, ("mean", v)]) else "—"
                    for v in d["villes"]])
    v = d["voyageur"]
    story += [
        Paragraph("3. Évolution dans le temps et profils de clients", S["h1"]),
        image("03_evolution_mensuelle", largeur, hauteur_max=8.3 * cm),
        KeepTogether([Paragraph("Note moyenne par trimestre", S["h2"]),
                      tableau(tri, [3 * cm] + [(largeur - 3 * cm) / len(d["villes"])] * len(d["villes"]))]),
        Paragraph("La tendance se lit par trimestre : les variations mensuelles reflètent en "
                  "partie le faible nombre d'avis. Le dernier trimestre est à surveiller.",
                  S["legende"]),
        Paragraph(
            f"Les <b>familles</b> sont les clients les moins satisfaits "
            f"({fr(v.loc['Famille', 'mean'], 2)}/10, {int(v.loc['Famille', 'count'])} avis), "
            f"les <b>{PLURIELS.get(v['mean'].idxmax(), v['mean'].idxmax())}</b> les plus "
            f"satisfaits ({fr(v['mean'].max(), 2)}).", S["corps"]),
        image("04_note_type_voyageur", largeur * 0.9, hauteur_max=6.2 * cm),
        PageBreak(),
    ]

    # --- 4. Ce que disent les clients
    story += [
        Paragraph("4. Ce que disent les clients", S["h1"]),
        Paragraph(
            f"Sur les {d['n_texte']} avis écrits, {pct(d['pct_positif'])} ont un ton positif et "
            f"{pct(d['pct_negatif'])} un ton négatif. La note et le texte concordent le plus "
            f"souvent, mais <b>{d['n_note_haute_texte_negatif']} clients ont mis 8/10 ou plus "
            "tout en décrivant un vrai problème</b> : autant d'irritants que la note seule masque "
            "(liste dans <i>avis_a_examiner.csv</i>).", S["corps"]),
        image("07_sentiment_par_residence", largeur, hauteur_max=9.5 * cm),
        image("08_note_vs_sentiment", largeur * 0.62),
        PageBreak(),
    ]

    # --- 5. Forces et irritants
    story += [
        Paragraph("5. Forces et irritants : réseau, ville ou résidence ?", S["h1"]),
        Paragraph(
            "Distinguer les problèmes <b>communs à tout le réseau</b> (à traiter par un "
            "standard de groupe) des problèmes <b>propres à une ville ou à quelques sites</b> "
            "(à traiter localement) évite de disperser les efforts.", S["corps"]),
        image("09_forces_irritants_par_theme", largeur, hauteur_max=10.5 * cm),
    ]
    p = por.sort_values("priorite", ascending=False)
    p = p.head(9)
    lignes = [["Irritant"] + d["villes"] + ["Points chauds", "Portée"]]
    for th, row in p.iterrows():
        lignes.append([f"<b>{th}</b>"] + [pct(row[f"pct_{v}"]) for v in d["villes"]]
                      + [row["points_chauds"] or "—", f"<b>{row['portee']}</b>"])
    n = len(d["villes"])
    story += [KeepTogether([
        Paragraph("Portée des principaux irritants (% des avis écrits de chaque ville)", S["h2"]),
        tableau(lignes, [4.2 * cm] + [2.0 * cm] * n + [largeur - 4.2 * cm - 2.0 * cm * n - 2.9 * cm,
                                                        2.9 * cm]),
        Paragraph(f"Réseau : au moins {fr(SEUIL_RESEAU, 0)} % des avis dans chaque ville d'au "
                  f"moins {MIN_TEXTE_VILLE} avis écrits. Point chaud : résidence où le thème "
                  "dépasse 10 % et une fois et demie la moyenne.", S["legende"])])]
    story += [PageBreak(),
              Paragraph("Irritants par résidence", S["h2"]),
              image("09b_irritants_par_residence", largeur, hauteur_max=12 * cm),
              Spacer(1, 0.2 * cm)]
    story += puces([f"<b>{g.nom_court(r)}</b> ({r_ville}) — " + ", ".join(top_irritants(d, r))
                    for r, r_ville in t["ville"].items()])
    story.append(PageBreak())

    # --- 6. Priorités
    m = d["priorites"]
    corriger, ameliorer = classes_priorite(d)
    x, y = m["pct_irritants"], -m["impact_note"]
    surveiller = [th for th in m.index[(x < x.median()) & (y >= y.median())]
                  if th not in corriger + ameliorer]
    story += [
        Paragraph("6. Priorités d'action", S["h1"]),
        Paragraph(
            "Un irritant est prioritaire s'il est à la fois <b>fréquent</b> et <b>coûteux</b> "
            "(les clients qui le citent donnent une note nettement plus basse). Le score de "
            "priorité combine les deux : c'est le nombre de points de note perdus pour 100 avis "
            "écrits.", S["corps"]),
        image("10_matrice_priorites", largeur, hauteur_max=10.5 * cm),
    ]
    story += puces([
        "<b>À corriger en premier</b> (scores les plus élevés) : "
        + ", ".join(f"{th.lower()} ({fr(m.loc[th, 'priorite'], 0)})" for th in corriger) + ".",
        "<b>À améliorer ensuite</b> : "
        + ", ".join(f"{th.lower()} ({fr(m.loc[th, 'priorite'], 0)})" for th in ameliorer) + ".",
    ] + ([f"<b>À surveiller</b> (rares mais coûteux) : "
          + ", ".join(th.lower() for th in surveiller) + "."] if surveiller else []))
    story.append(PageBreak())

    # --- 7. Plan d'action
    story += [
        Paragraph("7. Plan d'action : faire, corriger, améliorer, ajuster", S["h1"]),
        Paragraph("<b>Faire</b> : étendre ce qui fonctionne · <b>Corriger</b> : irritants "
                  "fréquents et coûteux · <b>Améliorer</b> : gains rapides · <b>Ajuster</b> : "
                  "adapter à une résidence, une ville ou un profil de clients.", S["corps"]),
    ]
    lignes = [["Volet", "Action", "Périmètre", "Pourquoi (données)", "Indicateur de suivi"]]
    couleurs_volet = {"FAIRE": g.POSITIF, "CORRIGER": g.NEGATIF, "AMÉLIORER": "#c98500",
                      "AJUSTER": g.ENCRE_2}
    for ligne in plan_action(d):
        lignes.append([f"<font color='{couleurs_volet[ligne[0]]}'><b>{ligne[0]}</b></font>"]
                      + ligne[1:])
    story.append(tableau(lignes, [1.95 * cm, 5.4 * cm, 2.6 * cm, 4.6 * cm,
                                  largeur - 14.55 * cm]))
    story.append(PageBreak())

    # --- Méthode, limites, annexe
    kv_ag = kv.loc["Agadir", "avis"] if "Agadir" in kv.index else None
    story += [Paragraph("Méthode et limites", S["h1"])]
    story += puces([
        f"Avis publics Booking.com de {len(res)} résidences ({liste_fr(d['villes'])}), du "
        f"{d['periode']}, sans conserver le nom des auteurs (loi 09-08). Les avis Airbnb et "
        "Google ne sont pas couverts.",
        f"Les {d['n_texte']} avis écrits ({pct(ens['pct_avec_texte'])} des avis) ont été classés "
        "par un modèle multilingue (XLM-RoBERTa) et découpés en propositions pour détecter "
        "15 thèmes dans 9 langues.",
        "Les tests statistiques (Kruskal-Wallis, intervalles de confiance à 95 %) distinguent "
        "les écarts réels des variations dues au hasard.",
        "L'analyse automatique peut se tromper sur des phrases courtes : les tendances sont "
        "fiables, les cas individuels doivent être relus.",
        "Le lien entre réponse aux avis et satisfaction est une association "
        + (f"(ρ = {fr(d['reponse']['rho'], 2)}, {p_texte(d['reponse']['p'])}, non significative "
           f"sur {len(res)} résidences)" if d["reponse"]["rho"] is not None else "")
        + ", pas une preuve de cause à effet.",
    ] + ([f"Agadir : une seule résidence et {int(kv_ag)} avis. Ses constats par thème reposent "
          "sur 2 à 10 citations : ce sont des signaux à confirmer, pas des conclusions."]
         if kv_ag is not None and kv_ag < 200 else []) + [
        "Recommandation : relancer l'analyse chaque trimestre pour mesurer l'effet des actions.",
    ])
    story += [Paragraph("Annexe — verbatims des irritants prioritaires", S["h1"]),
              Paragraph("Extraits d'avis (langue d'origine), un par ville quand c'est possible.",
                        S["legende"])]
    vb = d["verbatims"]
    # Extraits parlants ; l'alphabet arabe est exclu car le moteur PDF ne gère pas
    # l'écriture de droite à gauche (ces avis restent dans le CSV).
    vb = vb[(vb["verbatim"].str.len() >= 25)
            & ~vb["verbatim"].str.contains("[\u0600-\u06FF]", regex=True)]
    vb = vb.assign(longueur=vb["verbatim"].str.len()).query("longueur <= 200")
    deja = set()
    for theme in d["priorites"].head(6).index:
        # Pour chaque ville, l'avis le plus sévère (note la plus basse), sans répéter un
        # extrait déjà cité sous un autre thème
        x = vb[(vb["theme"] == theme) & ~vb["verbatim"].isin(deja)].sort_values(["note", "longueur"])
        choix = pd.concat([x[x["ville"] == v].head(1) for v in d["villes"]]
                          + [x]).drop_duplicates(subset="verbatim").head(4)
        deja.update(choix["verbatim"])
        story.append(Paragraph(theme, S["h2"]))
        for _, a in choix.iterrows():
            texte = str(a["verbatim"]).replace("&", "&amp;").replace("<", "&lt;")
            story.append(Paragraph(
                f"« {texte[:220]}{'…' if len(texte) > 220 else ''} » "
                f"<font color='{g.DISCRET}'>— {g.nom_court(a['residence'])} "
                f"({a['ville']}), note {fr(a['note'], 0)}</font>", S["verbatim"]))

    sortie = RAPPORT / "rapport_proprietaire.pdf"
    doc = SimpleDocTemplate(str(sortie), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.7 * cm, bottomMargin=2 * cm,
                            title="Satisfaction des clients StayHere",
                            author="Analyse des avis Booking.com")
    doc.build(story, onFirstPage=pied_de_page, onLaterPages=pied_de_page)
    return sortie


# ------------------------------------------------------------------ tableau de bord


def tuile(c, x, y, w, h, libelle, valeur, details: list[tuple[str, str]]) -> None:
    c.setFillColor(C["surface"])
    c.setStrokeColor(C["grille"])
    c.setLineWidth(0.6)
    c.roundRect(x, y, w, h, 6, stroke=1, fill=1)
    c.setFillColor(C["encre2"])
    c.setFont(POLICE, 8.5)
    c.drawString(x + 10, y + h - 16, libelle)
    c.setFillColor(C["encre"])
    c.setFont(POLICE_GRAS, 22)
    c.drawString(x + 10, y + h - 42, valeur)
    c.setFont(POLICE, 7.5)
    for i, (couleur, texte) in enumerate(details):
        yy = y + 11 + (len(details) - 1 - i) * 11
        c.setFillColor(colors.HexColor(couleur))
        c.circle(x + 13, yy + 2.5, 2.5, stroke=0, fill=1)
        c.setFillColor(C["encre2"])
        c.drawString(x + 20, yy, texte)


def dessiner_image(c, nom: str, x: float, y: float, w: float, h: float) -> tuple[float, float]:
    """Image ajustée dans le cadre (x, y, w, h), calée en haut à gauche, proportions
    conservées. Renvoie (largeur, hauteur) réellement occupées."""
    chemin = FIG / f"{nom}.png"
    iw, ih = PILImage.open(chemin).size
    echelle = min(w / iw, h / ih)
    dw, dh = iw * echelle, ih * echelle
    c.drawImage(str(chemin), x, y + h - dh, dw, dh)
    return dw, dh


def texte_multiligne(c, texte: str, x: float, y: float, largeur: float, police: str,
                     taille: float, couleur, interligne: float | None = None,
                     max_lignes: int = 3) -> float:
    """Écrit un texte sur plusieurs lignes ; renvoie la hauteur utilisée."""
    interligne = interligne or taille * 1.25
    c.setFont(police, taille)
    c.setFillColor(couleur)
    lignes = simpleSplit(texte, police, taille, largeur)[:max_lignes]
    for k, ligne in enumerate(lignes):
        c.drawString(x, y - k * interligne, ligne)
    return len(lignes) * interligne


def entete_tdb(c, d: dict, W: float, H: float, sous_titre: str, page: int) -> None:
    c.setFillColor(colors.HexColor("#f9f9f7"))
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(C["encre"])
    c.setFont(POLICE_GRAS, 17)
    c.drawString(1.2 * cm, H - 1.45 * cm, "Tableau de bord — Satisfaction des clients StayHere")
    c.setFont(POLICE, 9.5)
    c.setFillColor(C["encre2"])
    c.drawString(1.2 * cm, H - 2.0 * cm,
                 f"{sous_titre} · avis Booking.com du {d['periode']} · "
                 f"{len(d['residences'])} résidences, {liste_fr(d['villes'])}")
    c.setFont(POLICE, 7.5)
    c.setFillColor(C["discret"])
    c.drawRightString(W - 1.2 * cm, 0.6 * cm, f"Généré le {date.today():%d/%m/%Y} · page {page}/2")


def tableau_de_bord(d: dict) -> Path:
    W, H = landscape(A4)
    sortie = RAPPORT / "tableau_de_bord.pdf"
    c = rl_canvas.Canvas(str(sortie), pagesize=(W, H))
    c.setTitle("Tableau de bord — Satisfaction des clients StayHere")
    kv, sv = d["kpi_villes"], d["sentiment_villes"]
    ens = kv.loc["Ensemble"]
    marge, gouttiere = 1.2 * cm, 0.3 * cm

    # ---- Page 1 : indicateurs par ville + classement + évolution
    entete_tdb(c, d, W, H, "Vue d'ensemble", 1)
    tuiles = [
        ("Note moyenne /10", fr(ens["note_moyenne"], 2), "note_moyenne", 2, ""),
        ("Clients satisfaits (note ≥ 8)", pct(ens["pct_satisfaits"]), "pct_satisfaits", 0, " %"),
        ("Clients insatisfaits (< 6)", pct(ens["pct_insatisfaits"]), "pct_insatisfaits", 0, " %"),
        ("Textes au ton négatif", pct(d["pct_negatif"]), None, 0, " %"),
        ("Avis analysés", f"{int(ens['avis'])}", "avis", 0, ""),
        ("Avis avec réponse", pct(ens["pct_reponse_etablissement"]),
         "pct_reponse_etablissement", 0, " %"),
    ]
    tw = (W - 2 * marge - gouttiere * (len(tuiles) - 1)) / len(tuiles)
    th = 2.0 * cm + 11 * len(d["villes"])
    ty = H - 2.5 * cm - th
    for i, (lib, val, col, dec, suf) in enumerate(tuiles):
        details = []
        for v in d["villes"]:
            valeur = sv.loc[v, "pct_negatif"] if col is None else kv.loc[v, col]
            details.append((g.couleur_ville(v), f"{v} : {fr(valeur, dec)}{suf}"))
        tuile(c, marge + i * (tw + gouttiere), ty, tw, th, lib, val, details)

    bas, haut = 1.1 * cm, ty - 0.45 * cm
    gauche_w = (W - 2 * marge - gouttiere) * 0.47
    droite_w = W - 2 * marge - gouttiere - gauche_w
    dessiner_image(c, "01b_classement_residences", marge, bas, gauche_w, haut - bas)
    dessiner_image(c, "03_evolution_mensuelle", marge + gauche_w + gouttiere, bas,
                   droite_w, haut - bas)
    c.showPage()

    # ---- Page 2 : irritants par résidence + triangulation + décisions
    entete_tdb(c, d, W, H, "Irritants, triangulation et décisions", 2)
    haut = H - 2.5 * cm
    gauche_w = (W - 2 * marge - gouttiere) * 0.6
    droite_w = W - 2 * marge - gouttiere - gauche_w
    _, h_carte = dessiner_image(c, "09b_irritants_par_residence", marge, bas, gauche_w, haut - bas)

    # Verdicts de triangulation sous la carte
    y = haut - h_carte - 0.7 * cm
    c.setFont(POLICE_GRAS, 11)
    c.setFillColor(C["encre"])
    c.drawString(marge, y, "Triangulation par résidence (note · ton des textes · irritants cités)")
    y -= 0.55 * cm
    t = d["triangulation"]
    for verdict in ["Référence", "Vigilance", "Prioritaire", "Dans la moyenne"]:
        rs = list(t.index[t["verdict"] == verdict])
        if not rs:
            continue
        c.setFillColor(colors.HexColor(COULEURS_VERDICT[verdict]))
        c.circle(marge + 4, y + 3, 3.5, stroke=0, fill=1)
        c.setFont(POLICE_GRAS, 9)
        c.drawString(marge + 12, y, verdict)
        texte = ", ".join(f"{g.nom_court(r)} ({fr(t.loc[r, 'note'], 2)})" for r in rs)
        y -= texte_multiligne(c, texte, marge + 3.3 * cm, y, gauche_w - 3.4 * cm, POLICE, 9,
                              C["encre2"], max_lignes=3) + 4

    # Décisions à droite, sans troncature
    xd = marge + gauche_w + gouttiere + 0.2 * cm
    y = haut - 0.3 * cm
    c.setFont(POLICE_GRAS, 11)
    c.setFillColor(C["encre"])
    c.drawString(xd, y, "Les décisions à prendre")
    y -= 0.6 * cm
    for i, texte in enumerate(decisions(d), 1):
        brut = texte.replace("<b>", "").replace("</b>", "").replace("&lt;", "<")
        c.setFillColor(C["negatif"] if i <= 3 else C["discret"])
        c.circle(xd + 6, y + 3, 6, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont(POLICE_GRAS, 7.5)
        c.drawCentredString(xd + 6, y + 0.8, str(i))
        y -= texte_multiligne(c, brut, xd + 17, y, droite_w - 22, POLICE, 8.4, C["encre"],
                              max_lignes=99) + 0.3 * cm
    if y < bas:
        print("  ⚠ tableau de bord : les décisions débordent de la page 2")
    c.showPage()
    c.save()
    return sortie


def main() -> None:
    d = charger()
    print("Triangulation :\n", d["triangulation"][["ville", "note", "pct_negatif",
                                                  "pct_irritant", "verdict"]].round(1).to_string())
    print("\nPortée des irritants :\n",
          d["portee"][["portee", "points_chauds"]].to_string(), "\n")
    for chemin in (rapport(d), tableau_de_bord(d)):
        print(f"→ {chemin.relative_to(config.RACINE)}")


if __name__ == "__main__":
    main()
