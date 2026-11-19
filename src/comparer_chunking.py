"""
Étape 3c - Comparaison de l'impact de la stratégie et de la taille des passages.

Pour chaque configuration, le corpus est découpé et vectorisé, puis chaque question
de data/questions_validation.json est posée, en recherche vectorielle seule puis en
recherche hybride (BM25 + vecteurs, fusion RRF, voir src/hybride.py). On mesure :

  - doc@K      : part des questions dont un document attendu est dans le Top-K ;
  - réponse@K  : part des questions dont les K passages contiennent la réponse
                 (tous les motifs regex de la question, comme dans evaluer_rag.py) ;
  - MRR réponse : moyenne de 1/r, où r est le nombre de passages à lire, dans l'ordre,
                 pour avoir toute la réponse (0 si elle n'est pas dans le Top-K).

Le bon document ne suffit pas : un rapport de 300 pages peut être retrouvé par un passage
qui ne contient pas la réponse.

Usage (compter plusieurs minutes par configuration sur un portable) :
    python src/comparer_chunking.py
    python src/comparer_chunking.py --configs recursif:300:50 recursif:600:100 recursif:1000:150 fixe:600:100
"""

import argparse
import json
import time

import config
from chunking import charger_corpus, decouper_corpus, statistiques, texte_a_vectoriser
from embeddings import get_embedder, top_k
from evaluer_rag import contient
from hybride import IndexBM25, fusion_rrf

CONFIGS_DEFAUT = ["recursif:300:50", "recursif:600:100", "recursif:1000:150", "fixe:600:100"]


def charger_questions():
    with open(config.ROOT / "data" / "questions_validation.json", encoding="utf-8") as f:
        return [q for q in json.load(f) if q["documents_attendus"]]


def rang_reponse(chunks, idx, motifs):
    """Nombre de passages à lire, dans l'ordre, pour réunir tous les motifs (None si jamais)."""
    for r in range(1, len(idx) + 1):
        if contient(" ".join(chunks[i]["texte"] for i in idx[:r]), motifs):
            return r
    return None


def mesurer(chunks, classements, questions, k):
    doc, rep, rr, details = 0, 0, 0.0, []
    for q, idx in zip(questions, classements):
        idx = idx[:k]
        docs = [chunks[i]["doc_id"] for i in idx]
        rang_doc = next((r for r, d in enumerate(docs, 1) if d in q["documents_attendus"]), None)
        rang_rep = rang_reponse(chunks, idx, q["motifs"])
        doc += rang_doc is not None
        rep += rang_rep is not None
        rr += 1 / rang_rep if rang_rep else 0
        details.append({"id": q["id"], "rang_doc": rang_doc, "rang_reponse": rang_rep, "top": docs})
    n = len(questions)
    return {"doc": round(doc / n, 2), "reponse": round(rep / n, 2), "mrr_reponse": round(rr / n, 2),
            "details": details}


def evaluer(chunks, vecteurs, questions, emb, k):
    bm25 = IndexBM25([texte_a_vectoriser(c["titre"], c["texte"]) for c in chunks])
    par_vecteurs, par_hybride = [], []
    for q in questions:
        candidats = max(config.HYBRIDE_CANDIDATS, k)
        idx, _ = top_k(emb.encoder_question(q["question"]), vecteurs, candidats)
        idx = [int(i) for i in idx]
        par_vecteurs.append(idx)
        par_hybride.append([i for i, _ in fusion_rrf([idx, bm25.classer(q["question"], candidats)], k)])
    return {"vecteurs": mesurer(chunks, par_vecteurs, questions, k),
            "hybride": mesurer(chunks, par_hybride, questions, k)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=CONFIGS_DEFAUT,
                   help="strategie:taille:chevauchement")
    p.add_argument("--k", type=int, default=config.TOP_K)
    a = p.parse_args()

    corpus = charger_corpus()
    questions = charger_questions()
    emb = get_embedder()
    present = {e["doc_id"] for e in corpus}
    absents = {d for q in questions for d in q["documents_attendus"]} - present
    if absents:
        print(f"Attention, documents attendus absents du corpus : {sorted(absents)}\n")

    resultats = []
    for cfg in a.configs:
        strategie, taille, chev = cfg.split(":")
        debut = time.time()
        chunks = decouper_corpus(corpus, strategie, int(taille), int(chev))
        vecteurs = emb.encoder_passages([texte_a_vectoriser(c["titre"], c["texte"]) for c in chunks])
        r = {"config": cfg, **statistiques(chunks), **evaluer(chunks, vecteurs, questions, emb, a.k),
             "duree_s": round(time.time() - debut)}
        resultats.append(r)
        print(f"{cfg:<20} {r['nb_chunks']:>6} passages  ({r['duree_s']} s)")
        for mode in ("vecteurs", "hybride"):
            m = r[mode]
            print(f"   {mode:<9} doc@{a.k}={m['doc']:.2f}  réponse@{a.k}={m['reponse']:.2f}  "
                  f"MRR réponse={m['mrr_reponse']:.2f}", flush=True)
        # sauvegarde à chaque configuration : un arrêt en cours de route ne perd pas tout
        (config.PROCESSED / "comparaison_chunking.json").write_text(
            json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")

    lignes = [f"| Configuration | Passages | Longueur moy. | Coupés milieu de phrase "
              f"| Vecteurs doc@{a.k} | Vecteurs réponse@{a.k} | Vecteurs MRR réponse "
              f"| Hybride doc@{a.k} | Hybride réponse@{a.k} | Hybride MRR réponse |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in resultats:
        v, h = r["vecteurs"], r["hybride"]
        lignes.append(f"| {r['config']} | {r['nb_chunks']} | {r['longueur_moyenne']} "
                      f"| {r['pct_coupe_milieu_phrase']} % | {v['doc']} | {v['reponse']} | {v['mrr_reponse']} "
                      f"| {h['doc']} | {h['reponse']} | {h['mrr_reponse']} |")
    tableau = "\n".join(lignes)
    (config.PROCESSED / "comparaison_chunking.md").write_text(tableau + "\n", encoding="utf-8")
    print("\n" + tableau)
    print("\nDétail par question : data/processed/comparaison_chunking.json")


if __name__ == "__main__":
    main()
