"""
Étape 3b - Vectorisation locale des passages.

Modèle par défaut : intfloat/multilingual-e5-base (sentence-transformers).
  - multilingue : le corpus mélange français et anglais ;
  - 768 dimensions, ~280 M de paramètres : tourne sur un portable sans GPU (e5-small : 384 dimensions) ;
  - les modèles e5 attendent un préfixe "query: " pour les questions et "passage: " pour les textes.

Les vecteurs sont normalisés (norme 1) : le produit scalaire est alors égal à la similarité cosinus.

Usage :
    python src/embeddings.py          # vectorise data/processed/chunks.jsonl
"""

import json
import time

import numpy as np

import config
from chunking import texte_a_vectoriser

_modeles = {}


class Embedder:
    def __init__(self, nom=None):
        from sentence_transformers import SentenceTransformer
        self.nom = nom or config.EMBEDDING_MODELE
        self.modele = SentenceTransformer(self.nom)
        self.e5 = "e5" in self.nom.lower()
        self.dimension = self.modele.get_sentence_embedding_dimension()

    def _encoder(self, textes, prefixe, progression):
        if self.e5:
            textes = [prefixe + t for t in textes]
        return self.modele.encode(textes, batch_size=config.EMBEDDING_BATCH, normalize_embeddings=True,
                                  show_progress_bar=progression, convert_to_numpy=True).astype(np.float32)

    def encoder_passages(self, textes, progression=True):
        return self._encoder(textes, "passage: ", progression)

    def encoder_question(self, question):
        return self._encoder([question], "query: ", False)[0]


def get_embedder(nom=None):
    nom = nom or config.EMBEDDING_MODELE
    if nom not in _modeles:
        _modeles[nom] = Embedder(nom)
    return _modeles[nom]


def top_k(vecteur_question, matrice, k):
    """Similarité cosinus (vecteurs normalisés) et indices des k passages les plus proches."""
    scores = matrice @ vecteur_question
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx, scores[idx]


def main():
    chemin = config.PROCESSED / "chunks.jsonl"
    if not chemin.exists():
        raise SystemExit("data/processed/chunks.jsonl absent : lance d'abord python src/chunking.py")
    with open(chemin, encoding="utf-8") as f:
        chunks = [json.loads(l) for l in f]

    debut = time.time()
    emb = get_embedder()
    print(f"Modèle {emb.nom} chargé ({emb.dimension} dimensions). {len(chunks)} passages à vectoriser...")
    vecteurs = emb.encoder_passages([texte_a_vectoriser(c["titre"], c["texte"]) for c in chunks])
    np.save(config.PROCESSED / "embeddings.npy", vecteurs)
    duree = time.time() - debut
    print(f"Matrice {vecteurs.shape} enregistrée dans data/processed/embeddings.npy "
          f"en {duree:.0f} s ({len(chunks) / duree:.0f} passages/s)")

    q = "Quel est le montant maximal de l'amende pour une pratique d'IA interdite ?"
    idx, scores = top_k(emb.encoder_question(q), vecteurs, 3)
    print(f"\nTest : {q}")
    for i, s in zip(idx, scores):
        c = chunks[i]
        print(f"  {s:.3f}  {c['doc_id']} p.{c['page']}  {c['texte'][:120]}...")


if __name__ == "__main__":
    main()
