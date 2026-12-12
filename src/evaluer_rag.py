"""
Évaluation du pipeline RAG sur les questions de validation (data/questions_validation.json).

Pour chaque question : réponse de rag.repondre(), sources citées (fichier + page), présence d'un
document attendu parmi les sources citées et parmi les K passages récupérés, temps de réponse.
Pour la question hors corpus, on vérifie que la réponse commence par « Je ne sais pas ».

L'information attendue est contrôlée par les motifs (regex) de chaque question, dans la réponse
et dans les passages récupérés. Une réponse est correcte si elle contient tous les motifs ET cite
un document attendu. Cause d'un échec :
  - recherche  : les passages récupérés ne contiennent pas l'information ;
  - génération : l'information est dans les passages mais la réponse est fausse ou mal sourcée.

Sorties : data/processed/evaluation_rag.md (rapport) et evaluation_rag.json (résultats bruts).

Usage :
    python src/evaluer_rag.py
    python src/evaluer_rag.py --questions data/questions_test.json --repetitions 3
    python src/evaluer_rag.py --ids 2 3 --repetitions 3      (seulement certaines questions)

Avec --repetitions N, les N exécutions sont enregistrées dans le JSON (clé "executions") ; le rapport
détaille la dernière et résume le score de chacune.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import config
import rag
import vectorstore

QUESTIONS = config.ROOT / "data" / "questions_validation.json"


def nom_sortie(questions):
    # la validation garde ses noms historiques ; un autre jeu de questions a ses propres fichiers
    if Path(questions).resolve() == QUESTIONS.resolve():
        return "evaluation_rag"
    return f"evaluation_{Path(questions).stem}"


def filtrer_questions(questions, ids):
    return [q for q in questions if not ids or q["id"] in ids]


def resume_executions(executions):
    par_question = {}
    for execution in executions:
        for r in execution:
            par_question.setdefault(r["id"], []).append(r["cause"])
    return {"scores": [sum(r["correct"] for r in e) for e in executions], "par_question": par_question}


def doc_id(source):
    # les fichiers sont nommés <doc_id>.<extension>
    return Path(source["fichier"]).stem


def documents_indexes(doc_ids):
    col = vectorstore.collection()
    return {d for d in doc_ids if col.get(where={"doc_id": d}, limit=1)["ids"]}


def contient(texte, motifs):
    texte = texte.replace("\u00a0", " ").replace("\u202f", " ")
    return all(re.search(m, texte, re.IGNORECASE) for m in motifs)


def est_je_ne_sais_pas(reponse):
    return reponse.strip().strip("«» \"'").lower().startswith("je ne sais pas")


def evaluer_question(q):
    r = rag.repondre(q["question"])
    attendus = set(q["documents_attendus"])
    citees = [s for s in r["sources"] if s["citee"]]
    resultat = {
        "id": q["id"],
        "question": q["question"],
        "reponse_attendue": q["reponse_attendue"],
        "documents_attendus": q["documents_attendus"],
        "reponse": r["reponse"],
        "reponse_brute": r.get("reponse_brute", r["reponse"]),
        "duree_s": r.get("duree_s"),
        "sources": [{"numero": s["numero"], "doc_id": doc_id(s), "fichier": s["fichier"], "page": s["page"],
                     "score": s["score"], "citee": s["citee"]} for s in r["sources"]],
    }
    if q["reponse_attendue"] == "HORS_CORPUS":
        resultat["hors_corpus"] = True
        resultat["je_ne_sais_pas"] = est_je_ne_sais_pas(r["reponse"])
        resultat["correct"] = resultat["je_ne_sais_pas"]
        resultat["cause"] = "OK" if resultat["correct"] else "génération"
    else:
        resultat["hors_corpus"] = False
        resultat["attendu_recupere"] = any(doc_id(s) in attendus for s in r["sources"])
        resultat["attendu_cite"] = any(doc_id(s) in attendus for s in citees)
        resultat["info_passages"] = contient(" ".join(s["extrait"] for s in r["sources"]), q["motifs"])
        resultat["info_reponse"] = contient(r["reponse"], q["motifs"])
        resultat["correct"] = resultat["info_reponse"] and resultat["attendu_cite"]
        if resultat["correct"]:
            resultat["cause"] = "OK"
        else:
            resultat["cause"] = "génération" if resultat["info_passages"] else "recherche"
    return resultat


def oui_non(valeur):
    return "oui" if valeur else "**non**"


def ecrire_rapport(resultats, absents, sortie_md, titre, executions):
    normales = [r for r in resultats if not r["hors_corpus"]]
    hors = [r for r in resultats if r["hors_corpus"]]
    lignes = [
        f"# Évaluation du RAG : {titre}",
        "",
        f"Modèle LLM : `{config.LLM_MODELE}` (température {config.LLM_TEMPERATURE}), "
        f"embedding : `{config.EMBEDDING_MODELE}`, Top-K = {config.TOP_K}, "
        f"chunking {config.CHUNK_STRATEGIE} {config.CHUNK_TAILLE}/{config.CHUNK_CHEVAUCHEMENT}.",
        f"Date : {time.strftime('%Y-%m-%d %H:%M')}.",
        "",
        "## Synthèse",
        "",
        f"- Exécutions : {len(executions)}, score par exécution (questions correctes, hors corpus compris) : "
        + ", ".join(f"{n}/{len(resultats)}" for n in resume_executions(executions)["scores"]),
        "- Le détail ci-dessous porte sur la dernière exécution.",
        "",
        f"- **Correct (bonne information + document attendu cité) : "
        f"{sum(r['correct'] for r in normales)}/{len(normales)}**",
        f"- Bonne information dans la réponse : {sum(r['info_reponse'] for r in normales)}/{len(normales)}",
        f"- Information présente dans les passages récupérés : "
        f"{sum(r['info_passages'] for r in normales)}/{len(normales)}",
        f"- Document attendu parmi les {config.TOP_K} passages récupérés : "
        f"{sum(r['attendu_recupere'] for r in normales)}/{len(normales)}",
        f"- Document attendu cité dans la réponse : {sum(r['attendu_cite'] for r in normales)}/{len(normales)}",
        f"- Hors corpus, réponse « Je ne sais pas » : {sum(r['je_ne_sais_pas'] for r in hors)}/{len(hors)}",
        f"- Temps moyen : {sum(r['duree_s'] for r in resultats) / len(resultats):.1f} s par question",
        "",
        f"- Échecs dus à la recherche : {sum(r['cause'] == 'recherche' for r in resultats)}, "
        f"à la génération : {sum(r['cause'] == 'génération' for r in resultats)}",
        "",
        "L'information est contrôlée par motifs (champ `motifs` de questions_validation.json) : "
        "relire les réponses en cas de doute (formulation inattendue, motif trop large).",
        "",
        "| # | Info dans les passages | Doc. attendu récupéré | Doc. attendu cité | Bonne info | Correct "
        "| Cause | Temps (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in resultats:
        if r["hors_corpus"]:
            lignes.append(f"| {r['id']} (hors corpus) | - | - | - | - | {oui_non(r['correct'])} "
                          f"| {r['cause']} | {r['duree_s']} |")
        else:
            lignes.append(f"| {r['id']} | {oui_non(r['info_passages'])} | {oui_non(r['attendu_recupere'])} "
                          f"| {oui_non(r['attendu_cite'])} | {oui_non(r['info_reponse'])} "
                          f"| {oui_non(r['correct'])} | {r['cause']} | {r['duree_s']} |")
    if absents:
        lignes += ["", "Documents attendus absents de la base (non téléchargés ou non indexés) : "
                   + ", ".join(f"`{d}`" for d in sorted(absents)) + "."]

    lignes += ["", "## Détail par question"]
    for r in resultats:
        lignes += ["", f"### Q{r['id']}. {r['question']}", ""]
        if r["hors_corpus"]:
            lignes.append(f"- Attendu : « Je ne sais pas » (question hors corpus) → "
                          f"{'conforme' if r['je_ne_sais_pas'] else '**non conforme**'}")
        else:
            lignes.append(f"- Réponse attendue : {r['reponse_attendue']}")
            lignes.append("- Documents attendus : " + ", ".join(f"`{d}`" for d in r["documents_attendus"]))
            lignes.append(f"- Information dans les passages : {oui_non(r['info_passages'])}, "
                          f"dans la réponse : {oui_non(r['info_reponse'])}")
            lignes.append(f"- Document attendu récupéré : {oui_non(r['attendu_recupere'])}, "
                          f"cité : {oui_non(r['attendu_cite'])}")
        lignes += [f"- Correct : {oui_non(r['correct'])} ({r['cause']})",
                   f"- Temps : {r['duree_s']} s", "", "Réponse :", ""]
        lignes += ["> " + l if l else ">" for l in r["reponse"].splitlines()]
        if r["reponse_brute"] != r["reponse"]:
            lignes += ["", "Réponse brute du LLM, avant vérification des citations ou remplacement par « Je ne sais pas » :", ""]
            lignes += ["> " + l if l else ">" for l in r["reponse_brute"].splitlines()]
        lignes += ["", "| Source | Fichier | Page | Score | Citée |", "|---|---|---|---|---|"]
        for s in r["sources"]:
            page = s["page"] if s["page"] is not None else "-"
            fichier = Path(s["fichier"]).name
            if s["doc_id"] in r["documents_attendus"]:
                fichier += " (attendu)"
            lignes.append(f"| [{s['numero']}] | {fichier} | {page} | {s['score']} | "
                          f"{'oui' if s['citee'] else ''} |")

    sortie_md.write_text("\n".join(lignes) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Évaluation du RAG sur un jeu de questions")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--repetitions", type=int, default=1, choices=range(1, 21), metavar="N (1 à 20)")
    parser.add_argument("--ids", type=int, nargs="*", help="seulement ces questions (par exemple les ratées)")
    args = parser.parse_args()

    modeles = rag.ollama_disponible()
    if modeles is None:
        sys.exit(f"Ollama ne répond pas sur {config.OLLAMA_URL} : lance « ollama serve »")
    if not any(m.split(":latest")[0] == config.LLM_MODELE for m in modeles):
        sys.exit(f"modèle {config.LLM_MODELE} absent : lance « ollama pull {config.LLM_MODELE} »")
    if vectorstore.collection().count() == 0:
        sys.exit("base Chroma vide : lance « python src/indexation.py »")

    questions = filtrer_questions(json.loads(args.questions.read_text(encoding="utf-8")), args.ids)
    attendus = {d for q in questions for d in q["documents_attendus"]}
    absents = attendus - documents_indexes(attendus)

    executions = []
    for n in range(1, args.repetitions + 1):
        if args.repetitions > 1:
            print(f"\n=== Exécution {n}/{args.repetitions} ===", flush=True)
        resultats = []
        for q in questions:
            print(f"Q{q['id']}. {q['question']}", flush=True)
            r = evaluer_question(q)
            resultats.append(r)
            if r["hors_corpus"]:
                print(f"   je ne sais pas : {r['je_ne_sais_pas']}  ({r['duree_s']} s)")
            else:
                print(f"   info passages : {r['info_passages']}, info réponse : {r['info_reponse']}, "
                      f"doc cité : {r['attendu_cite']} -> {r['cause']}  ({r['duree_s']} s)")
        executions.append(resultats)
        print(f"Score : {sum(r['correct'] for r in resultats)}/{len(resultats)}, temps moyen "
              f"{sum(r['duree_s'] for r in resultats) / len(resultats):.1f} s", flush=True)

    resume = resume_executions(executions)
    toutes = [r for e in executions for r in e]
    nom = nom_sortie(args.questions) + ("_partiel" if args.ids else "")  # ne pas écraser l'évaluation complète
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    sortie_json = config.PROCESSED / f"{nom}.json"
    sortie_md = config.PROCESSED / f"{nom}.md"
    sortie_json.write_text(json.dumps({
        "questions": str(args.questions),
        "scores": resume["scores"],
        "duree_moyenne_s": round(sum(r["duree_s"] for r in toutes) / len(toutes), 1),
        "executions": executions,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    titre = "questions de validation" if nom == "evaluation_rag" else args.questions.name
    ecrire_rapport(executions[-1], absents, sortie_md, titre, executions)

    print("\nScores par exécution : " + ", ".join(f"{s}/{len(questions)}" for s in resume["scores"]))
    for qid, causes in resume["par_question"].items():
        if any(c != "OK" for c in causes):
            print(f"   Q{qid} : {', '.join(causes)}")
    print(f"Rapport : {sortie_md.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
