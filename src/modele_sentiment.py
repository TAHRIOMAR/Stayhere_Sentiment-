"""Modèle de sentiment multilingue partagé par les phases 4 et 5.

cardiffnlp/twitter-xlm-roberta-base-sentiment (XLM-RoBERTa) : positif / neutre /
négatif, entraîné notamment en fr, en, ar, es, it, de, pt ; les autres langues
sont couvertes en transfert (qualité moindre).
"""
from __future__ import annotations

import os

import pandas as pd

MODELE = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
ETIQUETTES = {"positive": "positif", "neutral": "neutre", "negative": "négatif"}

_pipeline = None


def _preparer_reseau() -> None:
    """Téléchargement du modèle derrière un antivirus / proxy qui inspecte le HTTPS :
    on utilise le magasin de certificats du système (truststore) s'il est installé."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass


def classer(textes: list[str]) -> pd.DataFrame:
    """Une ligne par texte : sentiment, confiance, score (P(pos) − P(nég)) et probabilités."""
    global _pipeline
    if _pipeline is None:
        _preparer_reseau()
        from transformers import pipeline
        _pipeline = pipeline("text-classification", model=MODELE, top_k=None,
                             truncation=True, max_length=512)
    lignes = []
    for scores in _pipeline(textes, batch_size=16):
        p = {ETIQUETTES[s["label"]]: s["score"] for s in scores}
        lignes.append({
            "sentiment": max(p, key=p.get),
            "confiance": max(p.values()),
            "score_sentiment": p["positif"] - p["négatif"],
            "p_positif": p["positif"], "p_neutre": p["neutre"], "p_negatif": p["négatif"],
        })
    return pd.DataFrame(lignes)
