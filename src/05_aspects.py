"""Phase 5 — Thèmes (aspects) : forces, irritants et priorités d'action.

Répond aux questions business 3 et 4 :
  3. Quels thèmes tirent la satisfaction vers le haut ou vers le bas ?
  4. Quelles actions prioriser (impact × fréquence) ?

Méthode :
- Chaque champ est découpé en propositions (phrases, puis « mais / but / pero /
  aber… ») ; les thèmes y sont détectés par mots-clés multilingues (fr, en, es,
  it, de, nl, pt, ro, ar).
- Polarité d'une proposition : celle du champ Booking où elle est écrite
  (« a aimé » = force, « n'a pas aimé » = irritant), sauf si le modèle de
  sentiment la classe à l'opposé avec une confiance ≥ SEUIL_INVERSION. Cela
  corrige « la chambre était sale, mais le personnel a réagi vite » (le
  personnel n'est pas un irritant) ou « un peu cher » écrit dans « a aimé ».
- Impact d'un irritant = note moyenne des avis qui le citent − note moyenne des
  autres avis avec texte. Priorité = fréquence × perte de note.

Entrée  : data/processed/avis_propres.csv
Sorties : data/processed/aspects_par_avis.csv, rapport/figures/09-10*.png,
          rapport/tables/themes_*.csv, rapport/tables/verbatims_irritants.csv

    python src/05_aspects.py
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import graphes as g
from modele_sentiment import classer

SEUIL_INVERSION = 0.7   # confiance du modèle pour inverser la polarité d'une proposition
MIN_CITATIONS = 5       # citations négatives minimales pour calculer un impact

# Mots-clés par thème : préfixes en alphabet latin (début de mot) | arabe (partout)
THEMES = {
    "Propreté": (
        r"propre|propret|sale\b|salet|poussi|tache|odeur|clean|dirt|dust|stain|smell|"
        r"limpi|sucio|sucied|pulit|pulizi|sporc|sauber|schmutz|schoon|vies\b|limp[oe]|"
        r"sujo|curat|murdar",
        r"نظيف|نظاف|وسخ|متسخ|رائح"),
    "Personnel & accueil": (
        r"personnel|staff|équipes?\b|equipes?\b|accueil|réception|reception|employ|gérant|"
        r"hôtes?\b|gentil|aimable|serviable|sympa|host\b|team\b|friendly|helpful|welcom|"
        r"manager|personal\b|amable|atent|recepci|personale|disponibile\b|cortes|"
        r"freundlich|hilfsbereit|personeel|vriendelijk|funcionári|simpátic|recepționer|"
        r"receptioner|amabil",
        r"موظف|الاستقبال|التعامل|طاقم|ترحيب|استقبال"),
    "Emplacement": (
        r"emplacement|situé|localisation|quartier|proche de|centre|central|"
        r"location\b|located|neighbo|district|close to|ubicaci|ubicad|barrio|"
        r"céntric|posizion|quartier|lage\b|zentral|gegend|ligging|localiza|bairro|"
        r"locați|amplasa",
        r"موقع|المنطقة|قريب"),
    "Accès & signalétique": (
        r"trouver|indiqu|panneau|enseigne|signal|adresse|find\b|finding|sign\b|signage|"
        r"address|entrance|gps\b|encontrar|dirección|trovare|indirizzo|finden|schild|"
        r"adresse|găsi|endereço",
        r"العنوان|عنوان|الوصول|لافتة"),
    "Check-in & communication": (
        r"check.?in|check.?out|arrivée|enregistrement|clé|clef|code\b|serrure|badge|"
        r"attente|attendre|communication|whatsapp|key\b|keys\b|lock\b|arrival|waiting|"
        r"wait\b|llegada|llave|cerradura|arrivo|chiav|serratura|ankunft|schlüssel|"
        r"kommunikation|sleutel|chave|cheie|comunica",
        r"تسجيل|المفتاح|مفتاح|الانتظار|انتظار"),
    "Wi-Fi & internet": (
        r"wi.?fi|internet|connexion|wlan|réseau",
        r"واي|انترنت|الإنترنت|الانترنت"),
    "Bruit & calme": (
        r"bruit|bruyant|sonore|insonoris|calme|silencieu|noise|noisy|loud|quiet|"
        r"soundproof|ruido|ruidos|tranquil|silencio|rumor|rumore|rumoros|silenzios|"
        r"lärm|laut\b|ringhörig|ruhig|lawaai|stil\b|barulho|silêncio|zgomot|liniște",
        r"ضجيج|ازعاج|إزعاج|هادئ|هدوء|صوت"),
    "Climatisation & chauffage": (
        r"clim|chauffage|air condition|a/c\b|ac\b|aircon|heating|heater|"
        r"aire acondicionado|calefacci|aria condizionata|condizionator|riscaldament|"
        r"klima|heizung|airco|ar condicionado|aer(ul)? condiționat|aerul conditionat",
        r"تكييف|مكيف|المكيف|تدفئة"),
    "Salle de bain & eau": (
        r"douche|salle de bain|salle d'eau|eau chaude|toilette|wc\b|lavabo|fuite|"
        r"pression|shower|bathroom|hot water|toilet|water pressure|leak|ducha|baño|"
        r"agua caliente|doccia|bagno|acqua calda|dusche|badezimmer|wasserdruck|"
        r"badkamer|chuveiro|banheiro|casa de banho|duș|dus\b",
        r"حمام|الماء الساخن|دش|تسريب|الحمام"),
    "Literie & confort": (
        r"lit\b|lits\b|literie|litterie|matelas|oreiller|draps|confort|bed\b|beds\b|"
        r"mattress|pillow|comfort|comfy|cama|colch|almohad|cómod|letto|materass|"
        r"cuscin|comod|bett\b|betten|matratze|kissen|bequem|gemütlich|matras|"
        r"confortável|colchão|pat\b|saltea",
        r"سرير|مريح|الراحة|وسادة|مرتبة"),
    "Équipements & cuisine": (
        r"équip|equip|cuisine|vaisselle|frigo|réfrigérateur|micro.?onde|cafeti|"
        r"nespresso|machine à laver|lave.?linge|télé\b|tv\b|serviette|produits|"
        r"kitchen|amenit|fridge|microwave|kettle|washing machine|towel|utensil|"
        r"cocina|nevera|toalla|cucina|attrezzat|asciugaman|küche|ausstattung|"
        r"ausgestattet|handtücher|keuken|uitgerust|cozinha|bucătări|prosop",
        r"مطبخ|ثلاجة|مناشف|أدوات|تجهيز|مجهز"),
    "Espace & taille": (
        r"spacieu|espace|exigu|étroit|trop petit|très petit|petite chambre|"
        r"petit studio|petit appartement|taille|spacious|space\b|small|tiny|cramped|"
        r"large\b|big\b|espacios|amplio|pequeñ|spazios|ampio|piccol|geräumig|"
        r"großzügig|klein|ruim|espaçoso|pequeno|spațios|mic\b",
        r"واسع|صغير|ضيق|مساحة"),
    "État & décoration": (
        r"déco\b|décor|design\b|moderne|neuf|récent|rénov|abîm|abim|vétuste|usé\b|cassé|dégrad|"
        r"peinture|meubl|mobilier|decor|stylish|modern|new\b|renovat|worn|broken|"
        r"old\b|furniture|paint|nuevo|roto|arredament|nuov|rott|einrichtung|neu\b|"
        r"kaputt|renoviert|ingericht|pintura|descasc|mobili",
        r"ديكور|حديث|جديد|قديم|مكسور|أثاث"),
    "Rapport qualité/prix": (
        r"prix|cher\b|chère|tarif|qualité.?prix|value|price|expensive|overpriced|"
        r"cheap|worth|affordable|precio|caro\b|barato|calidad.?precio|prezzo|"
        r"costos|economic|preis|teuer|günstig|prijs|duur\b|preço|preț",
        r"السعر|سعر|غالي|مكلف|رخيص"),
    "Parking": (
        r"parking|garer|stationnement|park\b|parked|aparca|estacionamiento|"
        r"parcheggi|parkplatz|parken|estacionamento|parcare",
        r"موقف|مواقف|باركينج"),
}

MOTIFS = {theme: re.compile(rf"\b(?:{latin})|(?:{arabe})", re.IGNORECASE)
          for theme, (latin, arabe) in THEMES.items()}


COUPURES = re.compile(
    r"[.!?;,\n•]+|\s[-–]\s|\b(?:mais|but|however|cependant|toutefois|heureusement|"
    r"although|though|pero|sin embargo|aunque|ma|però|tuttavia|aber|jedoch|maar|mas|"
    r"porém|dar)\b|لكن|ولكن",
    re.IGNORECASE)


def propositions(texte: str) -> list[str]:
    return [p.strip(" ,:-") for p in COUPURES.split(texte) if len(p.strip(" ,:-")) >= 3]


def detecter_themes(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (une colonne par thème : +1 force, −1 irritant, 0 les deux, NaN absent ;
    le détail des propositions citant un thème, avec leur polarité)."""
    citations = []
    for idx, ligne in df.iterrows():
        for champ, defaut in (("positif", "positif"), ("negatif", "négatif")):
            texte = ligne[champ]
            if not isinstance(texte, str) or not texte:
                continue
            for prop in propositions(texte):
                trouves = [t for t, m in MOTIFS.items() if m.search(prop)]
                if trouves:
                    citations.append({"idx": idx, "champ": champ, "defaut": defaut,
                                      "proposition": prop, "themes": trouves})
    citations = pd.DataFrame(citations)

    res = classer(citations["proposition"].tolist())
    oppose = np.where(citations["defaut"] == "positif", "négatif", "positif")
    inverse = (res["sentiment"].values == oppose) & (res["confiance"].values >= SEUIL_INVERSION)
    citations["polarite"] = np.where(inverse, oppose, citations["defaut"])
    print(f"  {len(citations)} propositions citant un thème, dont {int(inverse.sum())} "
          f"de polarité corrigée par le modèle")

    detail = citations.explode("themes").rename(columns={"themes": "theme"})
    detail["signe"] = np.where(detail["polarite"] == "positif", 1, -1)
    agrege = detail.groupby(["idx", "theme"])["signe"].agg(["min", "max"])
    valeur = np.where(agrege["min"] == agrege["max"], agrege["min"], 0)
    themes = (pd.Series(valeur, index=agrege.index).unstack("theme")
              .reindex(index=df.index, columns=list(THEMES)))
    return themes, detail


def synthese_themes(df: pd.DataFrame, themes: pd.DataFrame) -> pd.DataFrame:
    """Fréquence des forces / irritants et impact sur la note, par thème."""
    lignes = []
    for theme in themes.columns:
        v = themes[theme]
        # 0 = cité à la fois en positif et en négatif : compte des deux côtés
        force = v.isin([1, 0])
        irritant = v.isin([-1, 0])
        n = len(v)
        note_irritant = df.loc[irritant, "note"].mean()
        note_autres = df.loc[~irritant, "note"].mean()
        impact = note_irritant - note_autres if irritant.sum() >= MIN_CITATIONS else np.nan
        lignes.append({
            "theme": theme,
            "avis_texte": n,
            "citations_positives": int(force.sum()),
            "citations_negatives": int(irritant.sum()),
            "pct_forces": 100 * force.mean(),
            "pct_irritants": 100 * irritant.mean(),
            "solde": 100 * (force.mean() - irritant.mean()),
            "note_si_irritant": note_irritant,
            "impact_note": impact,
            # points de note perdus pour 100 avis : fréquence × perte
            "priorite": irritant.mean() * 100 * -impact if pd.notna(impact) else np.nan,
        })
    return pd.DataFrame(lignes).set_index("theme").round(2)


# ---------------------------------------------------------------- graphiques

RAMPE_FORCES = ["#f4f3ef", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95"]
RAMPE_IRRITANTS = ["#f4f3ef", "#f8d3d2", "#f0a3a2", "#e36b6a", "#c93c3b", "#962524"]


def _carte(ax, valeurs: pd.DataFrame, rampe: list[str], etiquettes: list[str],
           separateurs: list[float]) -> None:
    """Carte de chaleur annotée (valeurs en %), une teinte séquentielle."""
    from matplotlib.colors import LinearSegmentedColormap

    vmax = max(valeurs.max().max(), 1)
    ax.imshow(valeurs.values, cmap=LinearSegmentedColormap.from_list("rampe", rampe),
              vmin=0, vmax=vmax, aspect="auto")
    for i in range(valeurs.shape[0]):
        for j in range(valeurs.shape[1]):
            v = valeurs.values[i, j]
            ax.text(j, i, f"{v:.0f} %", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 * vmax else g.ENCRE)
    for x in separateurs:
        ax.axvline(x, color=g.SURFACE, linewidth=4)
    ax.set_xticks(range(valeurs.shape[1]), etiquettes, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(valeurs)), valeurs.index)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_forces_irritants(par_ville: dict[str, pd.DataFrame], ensemble: pd.DataFrame) -> None:
    """Deux cartes de chaleur (forces | irritants) : thèmes × villes + ensemble."""
    ordre = ensemble["solde"].sort_values(ascending=False).index
    tables = {**par_ville, "Ensemble": ensemble}
    colonnes = list(tables)
    etiquettes = [f"{c}\n({int(tables[c]['avis_texte'].max())} avis)" for c in colonnes]

    fig, axes = plt.subplots(1, 2, figsize=(4.2 + 2.4 * len(colonnes), 0.36 * len(ordre) + 2.4),
                             sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (col, titre, rampe) in zip(axes, [
            ("pct_forces", "Cité comme point fort (% des avis avec texte)", RAMPE_FORCES),
            ("pct_irritants", "Cité comme irritant (% des avis avec texte)", RAMPE_IRRITANTS)]):
        valeurs = pd.DataFrame({c: tables[c][col] for c in colonnes}).reindex(ordre)
        _carte(ax, valeurs, rampe, etiquettes, [len(colonnes) - 1.5])
        ax.set_title(titre, fontsize=11, pad=34)
    fig.suptitle("Forces et irritants par thème et par ville",
                 x=0.01, y=0.995, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    g.enregistrer(fig, "09_forces_irritants_par_theme")


def fig_irritants_residences(par_residence: dict[str, pd.DataFrame],
                             ensemble: pd.DataFrame) -> None:
    """Irritants : thèmes × résidences (groupées par ville) + ensemble, un seul panneau."""
    ordre = ensemble["pct_irritants"].sort_values(ascending=False).index
    residences = list(par_residence)
    tables = {**par_residence, "Ensemble": ensemble}
    colonnes = residences + ["Ensemble"]
    etiquettes = [f"{g.nom_court(c).replace(' ', chr(10))}\n({int(tables[c]['avis_texte'].max())})"
                  if c != "Ensemble" else f"Ensemble\n({int(ensemble['avis_texte'].max())})"
                  for c in colonnes]
    # Séparateurs entre villes et avant « Ensemble »
    villes_col = [g.ville_de(r) for r in residences]
    separateurs = [i + 0.5 for i in range(len(residences) - 1) if villes_col[i] != villes_col[i + 1]]
    separateurs.append(len(residences) - 0.5)

    fig, ax = plt.subplots(figsize=(3.4 + 1.05 * len(colonnes), 0.36 * len(ordre) + 2.6))
    valeurs = pd.DataFrame({c: tables[c]["pct_irritants"] for c in colonnes}).reindex(ordre)
    _carte(ax, valeurs, RAMPE_IRRITANTS, etiquettes, separateurs)
    # Nom de la ville au-dessus de ses colonnes
    debut = 0
    for i in range(len(residences)):
        if i == len(residences) - 1 or villes_col[i] != villes_col[i + 1]:
            ax.text((debut + i) / 2, len(ordre) - 0.5 + 0.35, villes_col[i].upper(),
                    ha="center", va="top", fontsize=9.5, fontweight="bold",
                    color=g.couleur_ville(villes_col[i]))
            debut = i + 1
    ax.set_title("Irritants par résidence (% des avis avec texte citant le thème comme irritant)",
                 fontsize=12, pad=52, loc="left")
    fig.tight_layout()
    g.enregistrer(fig, "09b_irritants_par_residence")


def fig_matrice_priorites(synthese: pd.DataFrame) -> None:
    t = synthese.dropna(subset=["impact_note"])
    x, y = t["pct_irritants"], -t["impact_note"]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    mx, my = x.median(), y.median()
    ax.axvline(mx, color=g.AXE, linewidth=1)
    ax.axhline(my, color=g.AXE, linewidth=1)
    prioritaire = (x >= mx) & (y >= my)
    ax.scatter(x[~prioritaire], y[~prioritaire], s=70, color=g.DISCRET,
               edgecolor=g.SURFACE, linewidth=2, zorder=3)
    ax.scatter(x[prioritaire], y[prioritaire], s=90, color=g.NEGATIF,
               edgecolor=g.SURFACE, linewidth=2, zorder=4)
    # Étiquettes : à droite du point, ou en dessous si un point voisin à droite
    # est à la même hauteur (évite les chevauchements)
    for theme in t.index:
        voisin = ((x > x[theme]) & (x - x[theme] < 3) & ((y - y[theme]).abs() < 0.15)).any()
        decalage = (7, -13) if voisin else (7, 4)
        ax.annotate(theme, (x[theme], y[theme]), xytext=decalage, textcoords="offset points",
                    fontsize=9, color=g.ENCRE if prioritaire[theme] else g.ENCRE_2,
                    fontweight="bold" if prioritaire[theme] else "normal")
    ax.text(0.99, 0.98, "À TRAITER EN PRIORITÉ\nfréquent et coûteux", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=g.NEGATIF, fontweight="bold")
    ax.text(0.01, 0.98, "Rare mais coûteux\n(surveiller)", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color=g.DISCRET)
    ax.text(0.99, 0.02, "Fréquent mais peu coûteux\n(gains rapides)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=g.DISCRET)
    ax.set_xlabel("Fréquence : part des avis avec texte citant le thème comme irritant")
    ax.set_ylabel("Impact : points de note perdus quand l'irritant est cité")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    ax.set_xlim(0, x.max() * 1.25)
    ax.set_ylim(min(0, y.min() - 0.2), y.max() * 1.15)
    ax.set_title("Matrice de priorisation des irritants (toutes résidences)")
    g.sous_titre(ax, f"Thèmes cités au moins {MIN_CITATIONS} fois comme irritant ; "
                     "lignes = médianes")
    g.enregistrer(fig, "10_matrice_priorites")


def verbatims(df: pd.DataFrame, detail: pd.DataFrame, par_theme: int = 5) -> pd.DataFrame:
    """Exemples de propositions négatives par thème et résidence (notes les plus basses d'abord)."""
    neg = detail[detail["signe"] < 0].join(
        df[["ville", "residence", "note", "date_avis", "langue"]], on="idx")
    neg = neg.sort_values(["theme", "residence", "note"])
    exemples = neg.groupby(["theme", "residence"]).head(par_theme)
    return exemples[["theme", "ville", "residence", "note", "date_avis", "langue",
                     "proposition"]].rename(columns={"proposition": "verbatim"})


def taux_irritants(df: pd.DataFrame, themes: pd.DataFrame, par: str) -> pd.DataFrame:
    """Part des avis avec texte citant au moins un irritant (mesure de triangulation)."""
    avec_irritant = themes.isin([-1, 0]).any(axis=1)
    t = pd.DataFrame({par: df[par], "irritant": avec_irritant, "note": df["note"]})
    res = t.groupby(par).agg(avis_texte=("irritant", "size"),
                             pct_avec_irritant=("irritant", lambda s: 100 * s.mean()))
    cle = g.rang_residence if par == "residence" else g.rang_ville
    return res.loc[sorted(res.index, key=cle)].round(2)


def main() -> None:
    g.appliquer_style()
    df = pd.read_csv(config.DATA_PROCESSED / "avis_propres.csv")
    df = df[df["a_du_texte"]].copy()
    print(f"=== Analyse par thème — {len(df)} avis avec texte ===")

    themes, detail = detecter_themes(df)
    couverts = themes.notna().any(axis=1).mean() * 100
    print(f"  {couverts:.0f} % des avis avec texte citent au moins un thème\n")

    sortie = config.DATA_PROCESSED / "aspects_par_avis.csv"
    df[["id_avis", "residence", "note"]].join(themes).to_csv(
        sortie, index=False, encoding="utf-8-sig")

    synthese = synthese_themes(df, themes).sort_values("priorite", ascending=False)
    g.enregistrer_table(synthese, "themes_synthese")
    print("Q3/Q4. Synthèse par thème (toutes résidences) :\n",
          synthese[["pct_forces", "pct_irritants", "solde", "note_si_irritant",
                    "impact_note", "priorite"]].to_string(), "\n")

    par_residence = {}
    for res in sorted(df["residence"].unique(), key=g.rang_residence):
        masque = df["residence"] == res
        par_residence[res] = synthese_themes(df[masque], themes[masque])
        g.enregistrer_table(par_residence[res], f"themes_{g.cle_residence(res)}")
        top = par_residence[res].sort_values("pct_irritants", ascending=False).head(5)
        print(f"Q3. {res} — 5 irritants les plus cités :\n",
              top[["pct_irritants", "pct_forces", "impact_note"]].to_string(), "\n")

    par_ville = {}
    for ville in sorted(df["ville"].unique(), key=g.rang_ville):
        masque = df["ville"] == ville
        par_ville[ville] = synthese_themes(df[masque], themes[masque])
        g.enregistrer_table(par_ville[ville], f"themes_ville_{ville.lower()}")
        top = par_ville[ville].sort_values("pct_irritants", ascending=False).head(5)
        print(f"Q3. {ville.upper()} — 5 irritants les plus cités :\n",
              top[["pct_irritants", "pct_forces", "impact_note"]].to_string(), "\n")

    for par in ("residence", "ville"):
        taux = taux_irritants(df, themes, par)
        g.enregistrer_table(taux, f"taux_irritants_par_{par}")
    print("Part des avis avec texte citant au moins un irritant :\n",
          taux_irritants(df, themes, "residence").to_string(), "\n")

    exemples = verbatims(df, detail)
    exemples.to_csv(g.TABLES / "verbatims_irritants.csv", index=False, encoding="utf-8-sig")
    print(f"{len(exemples)} verbatims d'irritants → rapport/tables/verbatims_irritants.csv")

    fig_forces_irritants(par_ville, synthese)
    fig_irritants_residences(par_residence, synthese)
    fig_matrice_priorites(synthese)


if __name__ == "__main__":
    main()
