"""
Étape 5b - Recherche hybride : BM25 (mots exacts) + vecteurs (sens), fusion par Reciprocal Rank Fusion.

Les vecteurs retrouvent les reformulations et font le lien français / anglais, mais diluent
les termes rares : noms propres (« Villani »), numéros d'articles, références (« 2026/1744 »).
BM25 (rank_bm25) retrouve ces mots exacts. La fusion RRF combine les deux classements sans
avoir à rendre leurs scores comparables :

    score(passage) = somme, sur les deux classements, de 1 / (RRF_K + rang)

On prend les HYBRIDE_CANDIDATS premiers passages de chaque méthode, puis les K meilleurs après fusion.
Options (src/config.py) :
  - RERANKER : un cross-encoder (src/reranker.py) relit les RERANKER_CANDIDATS premiers passages
    de la fusion et garde les K mieux notés ; avec RERANKER_FUSION, son classement s'ajoute aux
    deux autres dans une nouvelle fusion RRF (un passage fort en vecteurs et en BM25 n'est pas
    écarté par le seul avis du reranker) ;
  - PASSAGES_VOISINS : les VOISINS_POUR premiers passages sont complétés par les passages qui les
    précèdent et les suivent dans le même document (une liste coupée par le découpage redevient entière).
L'index BM25 est construit en mémoire à partir de Chroma à la première question (quelques secondes).
"""

import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi

import config
import reranker
import vectorstore
from chunking import texte_a_vectoriser

MOTS_VIDES = set("""le la les l un une des de du d et ou en a au aux ce ces cet cette est sont
qui que qu quel quelle quels quelles dans sur par pour pas plus ne se sa son ses leur leurs il elle
ils elles on y the of and to in for is are on by an be as it""".split())

_base = None


_racineur = None


def raciner(mots):
    global _racineur
    if _racineur is None:
        import snowballstemmer
        _racineur = snowballstemmer.stemmer("french")
    return _racineur.stemWords(mots)


def tokeniser(texte):
    # minuscules, mots vides retirés, racines si BM25_RACINISATION, accents retirés (« règlement » = « reglement »)
    mots = [m for m in re.findall(r"\w+", texte.lower()) if m not in MOTS_VIDES]
    if config.BM25_RACINISATION:
        mots = raciner(mots)
    mots = ["".join(c for c in unicodedata.normalize("NFD", m) if unicodedata.category(c) != "Mn") for m in mots]
    return [m for m in mots if m not in MOTS_VIDES]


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


def coller(debut, suite, max_chevauchement=200):
    """Concatène deux passages consécutifs en retirant le texte commun (chevauchement du découpage)."""
    for n in range(min(len(debut), len(suite), max_chevauchement), 9, -1):
        if debut.endswith(suite[:n]):
            return debut + suite[n:]
    return debut + " " + suite


def ordre_passages(ids):
    """Pour chaque passage, (précédent, suivant) dans son document, d'après les identifiants doc::pN::cM."""
    par_doc = {}
    voisins = {}
    for ident in ids:
        m = re.fullmatch(r"(.+)::p(-?\d+)::c(\d+)", ident)
        if m is None:  # identifiant d'un autre format : pas de voisins
            voisins[ident] = (None, None)
            continue
        par_doc.setdefault(m[1], []).append((int(m[2]), int(m[3]), ident))
    for liste in par_doc.values():
        liste.sort()
        for i, (_, _, ident) in enumerate(liste):
            voisins[ident] = (liste[i - 1][2] if i > 0 else None, liste[i + 1][2] if i + 1 < len(liste) else None)
    return voisins


def elargir(passages, base, n):
    """Ajoute aux VOISINS_POUR premiers passages leurs n voisins de chaque côté (chacun une seule fois).

    Si un voisin est sur une autre page, le passage indique la plage : page (première) et page_fin (dernière)."""
    retenus = {p["id"] for p in passages}
    texte = lambda ident: base["documents"][base["position"][ident]]
    page_de = lambda ident: base["metadatas"][base["position"][ident]]["page"]
    for p in passages[:config.VOISINS_POUR]:
        avant, apres = [], []
        precedent, suivant = base["voisins"].get(p["id"], (None, None))
        for _ in range(n):
            if precedent and precedent not in retenus:
                avant.insert(0, precedent)
                retenus.add(precedent)
                precedent = base["voisins"][precedent][0]
            if suivant and suivant not in retenus:
                apres.append(suivant)
                retenus.add(suivant)
                suivant = base["voisins"][suivant][1]
        morceaux = [texte(i) for i in avant] + [p["texte"]] + [texte(i) for i in apres]
        resultat = morceaux[0]
        for m in morceaux[1:]:
            resultat = coller(resultat, m)
        p["texte"] = resultat
        pages = [page_de(i) for i in avant + apres if page_de(i) >= 0]
        if p.get("page") is not None and pages and (min(pages) < p["page"] or max(pages) > p["page"]):
            p["page"], p["page_fin"] = min(pages + [p["page"]]), max(pages + [p["page"]])
    return passages


def index_base():
    """Index BM25 des passages de Chroma, reconstruit si la base a changé de taille."""
    global _base
    col = vectorstore.collection()
    if _base is None or len(_base["ids"]) != col.count() or _base["racinisation"] != config.BM25_RACINISATION:
        r = col.get(include=["documents", "metadatas"])
        textes = [texte_a_vectoriser(m["titre"], d) for d, m in zip(r["documents"], r["metadatas"])]
        _base = {"ids": r["ids"], "documents": r["documents"], "metadatas": r["metadatas"],
                 "position": {ident: i for i, ident in enumerate(r["ids"])}, "bm25": IndexBM25(textes),
                 "voisins": ordre_passages(r["ids"]), "racinisation": config.BM25_RACINISATION}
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
    nombre = max(config.RERANKER_CANDIDATS, k) if config.RERANKER else k
    for ident, score in fusion_rrf([ids_vecteurs, par_bm25], nombre, [1, config.BM25_POIDS]):
        i = base["position"][ident]
        p = vectorstore.passage(ident, base["documents"][i], base["metadatas"][i], round(score, 4))
        p["rang_vecteurs"] = ids_vecteurs.index(ident) + 1 if ident in ids_vecteurs else None
        p["rang_bm25"] = par_bm25.index(ident) + 1 if ident in par_bm25 else None
        passages.append(p)
    if config.RERANKER:
        relus = reranker.reordonner(question, passages, len(passages))
        if config.RERANKER_FUSION:
            ids_reranker = [p["id"] for p in relus]
            par_id = {p["id"]: p for p in relus}
            passages = []
            for ident, score in fusion_rrf([ids_vecteurs, par_bm25, ids_reranker], k, [1, config.BM25_POIDS, 1]):
                p = par_id.get(ident)
                if p is None:  # hors des candidats relus : fort en vecteurs ou en BM25 seulement
                    i = base["position"][ident]
                    p = vectorstore.passage(ident, base["documents"][i], base["metadatas"][i])
                    p["rang_vecteurs"] = ids_vecteurs.index(ident) + 1 if ident in ids_vecteurs else None
                    p["rang_bm25"] = par_bm25.index(ident) + 1 if ident in par_bm25 else None
                p["score"] = round(score, 4)
                p["rang_reranker"] = ids_reranker.index(ident) + 1 if ident in ids_reranker else None
                passages.append(p)
        else:
            passages = relus[:k]
    if config.PASSAGES_VOISINS:
        passages = elargir(passages, base, config.PASSAGES_VOISINS)
    return passages
