"""Phase 2 — Nettoyage et contrôle qualité des avis.

Entrée  : data/raw/avis_bruts.csv (sortie du scraping)
          OU un export de l'Extranet Booking (CSV/XLSX) via --source
Sortie  : data/processed/avis_propres.csv + un rapport qualité dans la console

    python src/02_nettoyage.py
    python src/02_nettoyage.py --source data/raw/export_extranet.xlsx --ville Rabat --residence Agdal
"""
from __future__ import annotations

import argparse
import re

import pandas as pd
from langdetect import DetectorFactory, detect, LangDetectException

import config

DetectorFactory.seed = 42  # détection de langue reproductible

# Correspondance des colonnes d'un export Extranet (noms FR/EN possibles)
RENOMMAGE_EXTRANET = {
    "Review date": "date_avis", "Date du commentaire": "date_avis",
    "Review score": "note", "Note": "note", "Score": "note",
    "Review title": "titre", "Titre": "titre",
    "Positive review": "positif", "Commentaire positif": "positif",
    "Negative review": "negatif", "Commentaire négatif": "negatif",
    "Guest country": "pays", "Pays": "pays",
    "Traveller type": "type_voyageur", "Type de voyageur": "type_voyageur",
    "Room type": "chambre", "Type d'hébergement": "chambre",
}

# Textes « vides » que les clients écrivent souvent
VIDES = re.compile(r"^\s*(rien|nothing|n/?a|non|no|ras|-+|\.+|aucun\w*|none)\s*[.!]*\s*$",
                   re.IGNORECASE)


def charger(source: str | None, ville: str | None, residence: str | None) -> pd.DataFrame:
    if source is None:
        return pd.read_csv(config.DATA_RAW / "avis_bruts.csv")
    df = pd.read_excel(source) if source.endswith((".xlsx", ".xls")) else pd.read_csv(source)
    df = df.rename(columns=RENOMMAGE_EXTRANET)
    if ville:
        df["ville"] = ville
    if residence:
        df["residence"] = residence
    return df


def nettoyer_texte(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return s.mask(s.str.match(VIDES) | (s.str.len() < 3), "")


def langue(texte: str) -> str:
    if len(texte) < 15:
        return "inconnue"
    try:
        return detect(texte)
    except LangDetectException:
        return "inconnue"


def categorie_note(note: float) -> str:
    # Seuils usuels Booking (note sur 10)
    if pd.isna(note):
        return "inconnue"
    if note >= 8:
        return "satisfait"
    if note >= 6:
        return "mitigé"
    return "insatisfait"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", help="export Extranet (csv/xlsx) à la place du scraping")
    p.add_argument("--ville")
    p.add_argument("--residence")
    args = p.parse_args()

    df = charger(args.source, args.ville, args.residence)
    n0 = len(df)

    for col in ("titre", "positif", "negatif"):
        df[col] = nettoyer_texte(df.get(col, pd.Series(index=df.index, dtype=str)))

    df["note"] = pd.to_numeric(df["note"].astype(str).str.replace(",", "."), errors="coerce")
    df["date_avis"] = pd.to_datetime(df["date_avis"], errors="coerce")

    # Doublons (même résidence, même date, mêmes textes, même client/séjour).
    # Les champs client/séjour évitent de fusionner deux avis « note seule »
    # déposés le même jour avec la même note par des clients différents.
    cles = ["residence", "date_avis", "positif", "negatif", "note"]
    cles += [c for c in ("pays", "type_voyageur", "chambre", "date_arrivee") if c in df]
    df = df.drop_duplicates(subset=cles)
    n_doublons = n0 - len(df)

    # Avis sans aucun texte : on les garde pour les stats de notes, mais on les marque
    df["texte_complet"] = df[["titre", "positif", "negatif"]].apply(
        lambda r: ". ".join(t.rstrip(" .!") for t in r if t), axis=1)
    df["a_du_texte"] = (df["positif"] != "") | (df["negatif"] != "")

    df["langue"] = df["texte_complet"].apply(langue)
    df["categorie_note"] = df["note"].apply(categorie_note)
    df["mois"] = df["date_avis"].dt.to_period("M").astype(str)
    df["nb_mots"] = df["texte_complet"].str.split().str.len()

    # Nettoyage des champs descriptifs
    for col in ("pays", "type_voyageur", "chambre"):
        if col in df:
            df[col] = df[col].fillna("Non renseigné").astype(str).str.strip()

    df = df.sort_values(["ville", "residence", "date_avis"]).reset_index(drop=True)
    df.insert(0, "id_avis", range(1, len(df) + 1))

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    sortie = config.DATA_PROCESSED / "avis_propres.csv"
    df.to_csv(sortie, index=False, encoding="utf-8-sig")

    # --- Rapport qualité ---
    print("=== Contrôle qualité ===")
    print(f"Avis bruts : {n0} | doublons retirés : {n_doublons} | avis finaux : {len(df)}")
    print(f"Période : {df['date_avis'].min():%d/%m/%Y} → {df['date_avis'].max():%d/%m/%Y}")
    print(f"Notes manquantes : {df['note'].isna().sum()} | "
          f"dates manquantes : {df['date_avis'].isna().sum()} | "
          f"avis sans texte : {(~df['a_du_texte']).sum()}")
    print("\nAvis par ville :\n", df["ville"].value_counts().to_string())
    print("\nLangues :\n", df["langue"].value_counts().head(6).to_string())
    print("\nNote moyenne par ville :\n",
          df.groupby("ville")["note"].agg(["mean", "count"]).round(2).to_string())
    print(f"\n→ {sortie}")


if __name__ == "__main__":
    main()
