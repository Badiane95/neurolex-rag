"""
Étape 5b - Recherche hybride : BM25 (mots exacts) + vecteurs (sens), fusion par Reciprocal Rank Fusion.

Les vecteurs retrouvent les reformulations et font le lien français / anglais, mais diluent
les termes rares : noms propres (« Villani »), numéros d'articles, références (« 2026/1744 »).
BM25 (rank_bm25) retrouve ces mots exacts. La fusion RRF combine les deux classements sans
avoir à rendre leurs scores comparables :

    score(passage) = somme, sur les deux classements, de 1 / (RRF_K + rang)

On prend les HYBRIDE_CANDIDATS premiers passages de chaque méthode, puis les K meilleurs après fusion.
L'index BM25 est construit en mémoire à partir de Chroma à la première question (quelques secondes).
"""

import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi

import config
import vectorstore
from chunking import texte_a_vectoriser

MOTS_VIDES = set("""le la les l un une des de du d et ou en a au aux ce ces cet cette est sont
qui que qu quel quelle quels quelles dans sur par pour pas plus ne se sa son ses leur leurs il elle
ils elles on y the of and to in for is are on by an be as it""".split())

_base = None


def tokeniser(texte):
    # minuscules, accents retirés (« règlement » = « reglement »), mots vides retirés
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    return [m for m in re.findall(r"\w+", texte) if m not in MOTS_VIDES]


class IndexBM25:
    def __init__(self, textes):
        self.bm25 = BM25Okapi([tokeniser(t) for t in textes])

    def classer(self, question, n, garder=None):
        """Indices des n passages les mieux classés (score > 0), parmi ceux à garder si un masque est donné."""
        scores = self.bm25.get_scores(tokeniser(question))
        resultat = []
        for i in np.argsort(-scores):
            if scores[i] <= 0 or len(resultat) == n:
                break
            if garder is None or garder[i]:
                resultat.append(int(i))
        return resultat


def fusion_rrf(classements, k, poids=None):
    """classements : listes d'identifiants, du meilleur au moins bon. Renvoie [(identifiant, score)]."""
    poids = poids or [1] * len(classements)
    scores = {}
    for classement, p in zip(classements, poids):
        for rang, ident in enumerate(classement, 1):
            scores[ident] = scores.get(ident, 0) + p / (config.RRF_K + rang)
    return sorted(scores.items(), key=lambda x: -x[1])[:k]


def index_base():
    """Index BM25 des passages de Chroma, reconstruit si la base a changé de taille."""
    global _base
    col = vectorstore.collection()
    if _base is None or len(_base["ids"]) != col.count():
        r = col.get(include=["documents", "metadatas"])
        textes = [texte_a_vectoriser(m["titre"], d) for d, m in zip(r["documents"], r["metadatas"])]
        _base = {"ids": r["ids"], "documents": r["documents"], "metadatas": r["metadatas"],
                 "position": {ident: i for i, ident in enumerate(r["ids"])}, "bm25": IndexBM25(textes)}
    return _base


def invalider():
    global _base
    _base = None


def rechercher(question, vecteur, k=None, filtre=None):
    k = k or config.TOP_K
    if vectorstore.collection().count() == 0:
        return []
    base = index_base()
    candidats = max(config.HYBRIDE_CANDIDATS, k)

    par_vecteurs = vectorstore.rechercher(vecteur, candidats, filtre)
    garder = None
    if filtre:
        garder = [all(m.get(cle) == valeur for cle, valeur in filtre.items()) for m in base["metadatas"]]
    par_bm25 = [base["ids"][i] for i in base["bm25"].classer(question, candidats, garder)]

    ids_vecteurs = [p["id"] for p in par_vecteurs]
    passages = []
    for ident, score in fusion_rrf([ids_vecteurs, par_bm25], k, [1, config.BM25_POIDS]):
        i = base["position"][ident]
        p = vectorstore.passage(ident, base["documents"][i], base["metadatas"][i], round(score, 4))
        p["rang_vecteurs"] = ids_vecteurs.index(ident) + 1 if ident in ids_vecteurs else None
        p["rang_bm25"] = par_bm25.index(ident) + 1 if ident in par_bm25 else None
        passages.append(p)
    return passages
