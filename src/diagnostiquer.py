"""
Diagnostic d'une question ratée : où se trouve le bon passage dans chaque classement ?

Pour chaque question, les « bons passages » sont ceux d'un document attendu qui contiennent au moins
un motif de la question. Pour chacun, on calcule son rang dans :
  - le classement vectoriel complet (similarité cosinus avec toute la base) ;
  - le classement BM25 complet ;
  - la fusion RRF telle que la fait la recherche (HYBRIDE_CANDIDATS premiers de chaque côté) ;
  - la fusion RRF sur les classements complets (ce que donnerait un nombre de candidats illimité).
Le passage est envoyé au LLM seulement si son rang RRF (candidats) est <= TOP_K.

Usage :
    python src/diagnostiquer.py --questions data/questions_validation.json --ids 2 3 4 8
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

import config
import hybride
from embeddings import get_embedder


def rang(classement, ident):
    """Rang (1 = premier) de ident dans classement, None s'il n'y est pas."""
    try:
        return classement.index(ident) + 1
    except ValueError:
        return None


def classements(question, base, vecteurs):
    q = get_embedder().encoder_question(question)
    par_vecteurs = [base["ids"][i] for i in np.argsort(-(vecteurs @ q))]
    scores = base["bm25"].bm25.get_scores(hybride.tokeniser(question))
    par_bm25 = [base["ids"][i] for i in np.argsort(-scores) if scores[i] > 0]
    n = config.HYBRIDE_CANDIDATS
    rrf_candidats = [i for i, _ in hybride.fusion_rrf([par_vecteurs[:n], par_bm25[:n]], 10 ** 6,
                                                      [1, config.BM25_POIDS])]
    rrf_complet = [i for i, _ in hybride.fusion_rrf([par_vecteurs, par_bm25], 10 ** 6, [1, config.BM25_POIDS])]
    return {"vecteurs": par_vecteurs, "bm25": par_bm25, "rrf_candidats": rrf_candidats, "rrf_complet": rrf_complet}


def bons_passages(q, base):
    texte = lambda i: base["documents"][i].replace(" ", " ").replace(" ", " ")
    resultat = []
    for i, m in enumerate(base["metadatas"]):
        if m["doc_id"] not in q["documents_attendus"]:
            continue
        motifs = [mo for mo in q["motifs"] if re.search(mo, texte(i), re.IGNORECASE)]
        if motifs:
            resultat.append((base["ids"][i], m, motifs))
    return resultat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=config.ROOT / "data" / "questions_validation.json")
    parser.add_argument("--ids", type=int, nargs="*")
    parser.add_argument("--max", type=int, default=8, help="nombre de bons passages affichés par question")
    args = parser.parse_args()

    questions = [q for q in json.loads(args.questions.read_text(encoding="utf-8"))
                 if q["reponse_attendue"] != "HORS_CORPUS" and (not args.ids or q["id"] in args.ids)]
    base = hybride.index_base()
    import vectorstore
    emb = vectorstore.collection().get(include=["embeddings"])
    position = {ident: i for i, ident in enumerate(emb["ids"])}
    vecteurs = np.array([emb["embeddings"][position[ident]] for ident in base["ids"]], dtype=np.float32)

    print(f"Base : {len(base['ids'])} passages, candidats = {config.HYBRIDE_CANDIDATS}, K = {config.TOP_K}")
    for q in questions:
        c = classements(q["question"], base, vecteurs)
        bons = bons_passages(q, base)
        print(f"\n## Q{q['id']}. {q['question']}\nmotifs : {q['motifs']}\n"
              f"bons passages (doc attendu + au moins un motif) : {len(bons)}")
        print("| doc | page | motifs trouvés | rang vecteurs | rang BM25 | rang RRF (candidats) | rang RRF (complet) |")
        print("|---|---|---|---|---|---|---|")
        lignes = []
        for ident, m, motifs in bons:
            rangs = {nom: rang(cl, ident) for nom, cl in c.items()}
            lignes.append((rangs["rrf_candidats"] or 10 ** 6, rangs["rrf_complet"], m, motifs, rangs))
        for _, _, m, motifs, r in sorted(lignes, key=lambda x: (x[0], x[1]))[:args.max]:
            print(f"| {m['doc_id']} | {m.get('page')} | {len(motifs)}/{len(q['motifs'])} | {r['vecteurs']} "
                  f"| {r['bm25']} | {r['rrf_candidats']} | {r['rrf_complet']} |")
        print("Top-K actuel : " + ", ".join(
            f"{base['metadatas'][base['position'][i]]['doc_id']} p.{base['metadatas'][base['position'][i]].get('page')}"
            for i in c["rrf_candidats"][:config.TOP_K]))


if __name__ == "__main__":
    main()
