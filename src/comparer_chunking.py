"""
Étape 3c - Comparaison de l'impact de la stratégie et de la taille des passages.

Pour chaque configuration, le corpus est découpé et vectorisé, puis chaque question
de data/questions_validation.json est posée. On mesure si un des documents attendus
apparaît parmi les K passages retrouvés :

  - hit@K : part des questions dont un document attendu est dans le Top-K ;
  - MRR   : moyenne de 1/rang du premier passage pertinent (1 = toujours en tête).

Usage (compter plusieurs minutes par configuration sur un portable) :
    python src/comparer_chunking.py
    python src/comparer_chunking.py --configs recursif:300:50 recursif:600:100 recursif:1000:150 fixe:600:100
"""

import argparse
import json
import time

import config
from chunking import charger_corpus, decouper_corpus, statistiques
from embeddings import get_embedder, top_k

CONFIGS_DEFAUT = ["recursif:300:50", "recursif:600:100", "recursif:1000:150", "fixe:600:100"]


def charger_questions():
    with open(config.ROOT / "data" / "questions_validation.json", encoding="utf-8") as f:
        return [q for q in json.load(f) if q["documents_attendus"]]


def evaluer(chunks, vecteurs, questions, emb, k):
    hits, rr, details = 0, 0.0, []
    for q in questions:
        idx, _ = top_k(emb.encoder_question(q["question"]), vecteurs, k)
        docs = [chunks[i]["doc_id"] for i in idx]
        rang = next((r for r, d in enumerate(docs, 1) if d in q["documents_attendus"]), None)
        hits += rang is not None
        rr += 1 / rang if rang else 0
        details.append({"id": q["id"], "rang": rang, "top": docs})
    return hits / len(questions), rr / len(questions), details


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
        vecteurs = emb.encoder_passages([c["texte"] for c in chunks])
        hit, mrr, details = evaluer(chunks, vecteurs, questions, emb, a.k)
        r = {"config": cfg, **statistiques(chunks), f"hit@{a.k}": round(hit, 2), "mrr": round(mrr, 2),
             "duree_s": round(time.time() - debut), "details": details}
        resultats.append(r)
        print(f"{cfg:<20} {r['nb_chunks']:>6} passages  hit@{a.k}={hit:.2f}  MRR={mrr:.2f}  "
              f"coupés en milieu de phrase={r['pct_coupe_milieu_phrase']} %  ({r['duree_s']} s)")

    (config.PROCESSED / "comparaison_chunking.json").write_text(
        json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")

    lignes = ["| Configuration | Passages | Longueur moy. | Coupés milieu de phrase | "
              f"hit@{a.k} | MRR |", "|---|---|---|---|---|---|"]
    for r in resultats:
        lignes.append(f"| {r['config']} | {r['nb_chunks']} | {r['longueur_moyenne']} | "
                      f"{r['pct_coupe_milieu_phrase']} % | {r[f'hit@{a.k}']} | {r['mrr']} |")
    tableau = "\n".join(lignes)
    (config.PROCESSED / "comparaison_chunking.md").write_text(tableau + "\n", encoding="utf-8")
    print("\n" + tableau)
    print("\nDétail par question : data/processed/comparaison_chunking.json")


if __name__ == "__main__":
    main()
