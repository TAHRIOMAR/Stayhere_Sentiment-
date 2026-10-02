# Analyse de sentiment des avis clients — StayHere (Booking.com)

Projet data analyst : mesurer la satisfaction des clients de StayHere (location
courte durée à Casablanca, Rabat et Agadir) à partir des avis Booking, identifier
les points forts / irritants par ville et par thème, et en tirer des
recommandations actionnables pour la direction.

## Question business

1. Quel est le niveau de satisfaction global, et comment évolue-t-il dans le temps ?
2. Quelles différences entre Casablanca, Rabat et Agadir (et entre résidences) ?
3. Quels thèmes (propreté, personnel, emplacement, Wi-Fi, bruit, check-in,
   équipements, rapport qualité/prix…) tirent la satisfaction vers le haut ou vers le bas ?
4. Quelles actions prioriser (impact × fréquence) ?

## Feuille de route

| Phase | Livrable | Fichier |
|---|---|---|
| 1. Collecte | CSV brut des avis par résidence, sur une période donnée | `src/01_scraping.py` |
| 2. Nettoyage | Jeu de données propre + contrôle qualité | `src/02_nettoyage.py` |
| 3. EDA | Indicateurs de satisfaction, distribution des notes, évolution mensuelle, profils voyageurs | `src/03_eda.py` |
| 4. Sentiment | Classification positif / neutre / négatif de chaque avis (modèle multilingue), comparée à la note Booking | `src/04_sentiment.py` |
| 5. Thèmes (aspects) | Forces et irritants par thème × résidence, impact sur la note, matrice de priorisation | `src/05_aspects.py` |
| 6. Restitution | Rapport au propriétaire + tableau de bord (PDF, dans `rapport/`) | `src/06_restitution.py` |
| 7. Export Power BI | Tables d'un modèle en étoile (faits + dimensions, CSV dans `data/powerbi/`) | `src/07_export_powerbi.py` |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python -m playwright install chromium   # navigateur utilisé pour la collecte
```

## Utilisation

```bash
# 1) Renseigner les résidences dans src/config.py (slug de l'URL Booking de chaque établissement)
# 2) Collecter les avis d'une période (toutes les résidences de config.py)
python src/01_scraping.py --debut 2025-10-01 --fin 2026-09-30 --langue fr
#    ... ou une seule résidence, ajoutée au CSV global sans re-collecter les autres
python src/01_scraping.py --debut 2025-10-01 --fin 2026-09-30 --residence "Oasis Premium Residence"
# 3) Nettoyer
python src/02_nettoyage.py
# 4) Analyser (figures dans rapport/figures, tableaux dans rapport/tables)
python src/03_eda.py
python src/04_sentiment.py     # télécharge le modèle (~1 Go) au premier lancement
python src/05_aspects.py
# 5) Produire le rapport et le tableau de bord (rapport/*.pdf)
python src/06_restitution.py
# 6) Exporter les tables pour Power BI (data/powerbi/*.csv)
python src/07_export_powerbi.py
```

### Import dans Power BI

Dans Power BI Desktop : *Obtenir les données → Texte/CSV*, importer les six
fichiers de `data/powerbi/`. Ils sont au format français (séparateur `;`,
décimale `,`), donc aucun paramètre régional n'est à changer. Ensuite, dans la
vue *Modèle*, créer ces relations (plusieurs-à-un, filtrage simple) :

| De | Vers |
|---|---|
| `fait_avis[id_residence]` | `dim_residence[id_residence]` |
| `fait_avis[date_avis]` | `dim_date[date]` |
| `fait_aspects[id_avis]` | `fait_avis[id_avis]` |
| `fait_aspects[theme]` | `dim_theme[theme]` |
| `fait_verbatims[id_residence]` | `dim_residence[id_residence]` |
| `fait_verbatims[theme]` | `dim_theme[theme]` |

Puis marquer `dim_date` comme table de dates et trier les colonnes texte selon
leur colonne d'ordre (*Trier par colonne*) : `residence` par `ordre_residence`,
`ville` par `ordre_ville`, `annee_mois` par `ordre_mois`, `annee_trimestre` par
`ordre_trimestre`, `jour_semaine` par `num_jour_semaine`.

`dim_theme[impact_note_reseau]` et `[priorite_reseau]` sont calculés sur
l'ensemble du réseau : ils ne réagissent pas aux filtres du rapport.

Sorties :
- `data/raw/avis_<slug>.csv` : un fichier par résidence ;
- `data/raw/avis_bruts.csv` : toutes les résidences (entrée du nettoyage) ;
- `data/processed/avis_propres.csv` : jeu de données nettoyé.

### Comment fonctionne la collecte

Booking charge ses avis en JavaScript et vérifie que le visiteur est un vrai
navigateur : le script pilote donc Chromium avec **Playwright**. Il ouvre la
fiche de la résidence, capture la requête d'avis envoyée par la page, puis la
rejoue page par page (10 avis, du plus récent au plus ancien) jusqu'à dépasser
la date de début, avec une pause aléatoire entre les pages et de nouveaux
essais en cas d'erreur serveur passagère (5xx / 429).

- Une **fenêtre Chrome visible** s'ouvre pendant la collecte : ne la fermez pas
  (en mode headless, Booking refuse de renvoyer les avis).
- Compter environ 5 minutes pour 500 avis.
- **N'ouvrez pas les CSV dans Excel pendant l'exécution, et ne les enregistrez
  jamais depuis Excel** : Excel bloque leur écriture par les scripts et, à
  l'enregistrement, corrompt le fichier (séparateurs `;` ajoutés).

## Éthique et cadre légal

- Les CGU de Booking.com interdisent la collecte automatisée. Pour un projet
  destiné au propriétaire, la voie la plus solide est de **lui demander un export
  de ses avis depuis l'Extranet Booking** (ou son accord écrit). Le script
  `02_nettoyage.py` accepte les deux sources.
- Collecte raisonnable : délais entre requêtes, volume limité, aucun contournement
  de protection.
- Données personnelles (loi marocaine 09-08) : le nom des auteurs n'est **pas**
  conservé ; seuls le pays, le type de voyageur et le texte de l'avis sont gardés.
