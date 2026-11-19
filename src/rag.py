"""
Étape 5 - Recherche sémantique et pipeline RAG avec un LLM local (Ollama).

1. La question est vectorisée (préfixe "query: " du modèle e5).
2. Chroma renvoie les K passages les plus proches (similarité cosinus).
3. Les passages sont numérotés et injectés dans un prompt qui impose de répondre
   uniquement à partir du contexte et de citer les numéros de sources.
4. Ollama génère la réponse ; on renvoie la réponse et les sources (fichier, page, score).

Usage :
    python src/rag.py "Quel est le montant maximal de l'amende pour une pratique interdite ?"
"""

import re
import sys
import time

import requests

import config
import vectorstore
from embeddings import get_embedder

REPONSE_INCONNUE = "Je ne sais pas : l'information n'est pas dans les documents du corpus."

PROMPT_SYSTEME = f"""Tu es NeuroLex, un assistant spécialisé dans la réglementation de l'intelligence artificielle.
Règles strictes :
1. Réponds uniquement à partir du CONTEXTE fourni. N'utilise aucune connaissance extérieure.
2. Si la réponse n'est pas dans le contexte, réponds exactement : « {REPONSE_INCONNUE} »
3. Après chaque information, cite le numéro de la source entre crochets, par exemple [1] ou [2][3].
4. Réponds en français, de façon précise et concise, même si le contexte est en anglais.
5. Recopie exactement les chiffres, dates et numéros d'articles du contexte."""


def rechercher(question, k=None, filtre=None):
    vecteur = get_embedder().encoder_question(question)
    return vectorstore.rechercher(vecteur, k or config.TOP_K, filtre)


def construire_contexte(passages):
    blocs = []
    for n, p in enumerate(passages, 1):
        page = f", page {p['page']}" if p.get("page") is not None else ""
        blocs.append(f"[{n}] {p['titre']} ({p['fichier']}{page})\n{p['texte']}")
    return "\n\n".join(blocs)


def construire_messages(question, passages):
    utilisateur = f"CONTEXTE :\n{construire_contexte(passages)}\n\nQUESTION : {question}"
    return [{"role": "system", "content": PROMPT_SYSTEME},
            {"role": "user", "content": utilisateur}]


def appeler_ollama(messages, modele=None):
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", timeout=300, json={
            "model": modele or config.LLM_MODELE,
            "messages": messages,
            "stream": False,
            "options": {"temperature": config.LLM_TEMPERATURE, "num_ctx": 8192},
        })
    except requests.ConnectionError:
        raise RuntimeError(f"Ollama ne répond pas sur {config.OLLAMA_URL} : lance « ollama serve »")
    if r.status_code == 404:
        raise RuntimeError(f"modèle {modele or config.LLM_MODELE} absent : lance « ollama pull "
                           f"{modele or config.LLM_MODELE} »")
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def ollama_disponible():
    try:
        tags = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).json()
        return [m["name"] for m in tags.get("models", [])]
    except requests.RequestException:
        return None


def repondre(question, k=None, modele=None, filtre=None):
    debut = time.time()
    passages = rechercher(question, k, filtre)
    if not passages:
        return {"question": question, "reponse": REPONSE_INCONNUE, "sources": [],
                "erreur": "base vide : lance l'indexation (POST /index)"}

    reponse = appeler_ollama(construire_messages(question, passages), modele)
    citees = {int(n) for n in re.findall(r"\[(\d+)\]", reponse)}
    sources = [{
        "numero": n,
        "citee": n in citees,
        "titre": p["titre"],
        "fichier": p["fichier"],
        "page": p["page"],
        "format": p["format"],
        "url": p["url"] or None,
        "score": p["score"],
        "extrait": p["texte"],
    } for n, p in enumerate(passages, 1)]
    return {"question": question, "reponse": reponse, "sources": sources,
            "modele": modele or config.LLM_MODELE, "duree_s": round(time.time() - debut, 1)}


def main():
    question = " ".join(sys.argv[1:]) or "Quel est le montant maximal de l'amende pour une pratique d'IA interdite ?"
    r = repondre(question)
    print(f"Question : {question}\n\n{r['reponse']}\n\nSources :")
    for s in r["sources"]:
        page = f" p.{s['page']}" if s["page"] is not None else ""
        marque = "*" if s["citee"] else " "
        print(f" {marque}[{s['numero']}] {s['fichier']}{page}  (score {s['score']})")
    print(f"\n({r.get('duree_s')} s, modèle {r.get('modele')}, * = source citée dans la réponse)")


if __name__ == "__main__":
    main()
