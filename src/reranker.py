"""
Reranker cross-encoder : relit chaque couple (question, passage) et lui donne un score de pertinence.

La recherche hybride classe les passages sans jamais lire la question et le passage ensemble :
les vecteurs comparent deux résumés calculés séparément, BM25 compte des mots communs. Un
cross-encoder lit les deux textes ensemble ; il est plus lent (un passage à la fois), donc on ne
l'applique qu'aux config.RERANKER_CANDIDATS premiers passages de la fusion RRF.

Le modèle (config.RERANKER, nom Hugging Face) est téléchargé une fois puis tourne en local.
"""

from functools import lru_cache

import config
from chunking import texte_a_vectoriser


@lru_cache(maxsize=2)
def get_reranker(nom=None):
    from sentence_transformers import CrossEncoder
    nom = nom or config.RERANKER
    try:
        return CrossEncoder(nom, max_length=512)
    except OSError as e:
        raise RuntimeError(f"reranker « {nom} » introuvable (téléchargement Hugging Face impossible ?) : {e}")


def reordonner(question, passages, k):
    """Les k passages les mieux notés par le cross-encoder, avec leur score (champ score_reranker)."""
    if not passages:
        return []
    paires = [(question, texte_a_vectoriser(p["titre"], p["texte"])) for p in passages]
    scores = get_reranker(config.RERANKER).predict(paires)
    for p, s in zip(passages, scores):
        p["score_reranker"] = round(float(s), 4)
    return sorted(passages, key=lambda p: -p["score_reranker"])[:k]
