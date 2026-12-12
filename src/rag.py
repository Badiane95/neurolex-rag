"""
Étape 5 - Recherche sémantique et pipeline RAG avec un LLM local (Ollama).

1. La question est vectorisée (préfixe "query: " du modèle e5).
2. Chroma renvoie les K passages les plus proches (similarité cosinus), ou, si
   config.RECHERCHE_HYBRIDE, la fusion RRF des classements vecteurs et BM25 (src/hybride.py).
3. Les passages sont numérotés et injectés dans un prompt qui impose de répondre
   uniquement à partir du contexte et de citer les numéros de sources.
4. Ollama génère la réponse ; on renvoie la réponse et les sources (fichier, page, score).
5. Une réponse sans citation valide, ou faite uniquement de citations, est remplacée par
   « Je ne sais pas » : une affirmation non sourcée ne doit pas être affichée.
6. Option config.REGENERER_SANS_CITATION : une réponse sans citation est redemandée une fois.
7. Option config.VERIFIER_CITATIONS : une citation qui n'appuie pas sa phrase est recalée sur le
   passage qui contient l'information (verifier_citations).

Usage :
    python src/rag.py "Quel est le montant maximal de l'amende pour une pratique interdite ?"
"""

import json
import re
import sys
import time

import requests

import config
import hybride
import vectorstore
from embeddings import get_embedder

REPONSE_INCONNUE = "Je ne sais pas : l'information n'est pas dans les documents du corpus."

PROMPT_SYSTEME = f"""Tu es NeuroLex, un assistant spécialisé dans la réglementation de l'intelligence artificielle.
Règles strictes :
1. Réponds uniquement à partir du CONTEXTE fourni. N'utilise aucune connaissance extérieure.
2. Si la réponse n'est pas dans le contexte, réponds exactement : « {REPONSE_INCONNUE} »
3. Après chaque information, cite entre crochets le numéro du passage qui la contient, par exemple [1] ou [2][3].
   Une réponse sans citation n'est pas acceptée.
4. Réponds en français, même si le contexte est en anglais, par une ou deux phrases complètes qui
   reprennent les termes de la question et donnent tous les éléments demandés, sans en omettre.
5. Recopie exactement les chiffres, dates, noms propres et numéros d'articles du contexte.
6. Réponds exactement à la question posée : un lieu si elle demande où, une date si elle demande quand,
   un nombre si elle demande combien, un nom si elle demande qui ou quel.
7. Si des passages se contredisent, privilégie les sources officielles (textes juridiques, institutions
   européennes, autorités publiques comme la CNIL) plutôt que Wikipédia.

Exemple de format (contenu fictif). Pour la question « Quand le texte X est-il entré en vigueur ? »,
une bonne réponse est :
Le texte X est entré en vigueur le 1er janvier 2020 [2]. Il s'applique aux entreprises de plus de 50 salariés [1][3]."""

RELANCE_SANS_CITATION = ("Ta réponse ne cite aucun passage. Réécris-la en citant après chaque information le "
                         "numéro du passage entre crochets, par exemple [1]. Si le contexte ne contient pas la "
                         f"réponse, réponds exactement : « {REPONSE_INCONNUE} »")


def rechercher(question, k=None, filtre=None):
    vecteur = get_embedder().encoder_question(question)
    if config.RECHERCHE_HYBRIDE:
        return hybride.rechercher(question, vecteur, k or config.TOP_K, filtre)
    return vectorstore.rechercher(vecteur, k or config.TOP_K, filtre)


SOURCES_PRIORITAIRES = ("texte_juridique", "rapport_officiel")
_types = None


def types_sources():
    """Type de chaque document (data/types_sources.json) : texte_juridique, rapport_officiel, communique..."""
    global _types
    if _types is None:
        _types = json.loads(config.TYPES_SOURCES.read_text(encoding="utf-8")) if config.TYPES_SOURCES.exists() else {}
    return _types


def ordonner_par_source(passages):
    """Textes juridiques et rapports officiels d'abord ; ordre de la recherche conservé dans chaque groupe."""
    types = types_sources()
    return sorted(passages, key=lambda p: types.get(p["doc_id"]) not in SOURCES_PRIORITAIRES)


def construire_contexte(passages):
    blocs = []
    for n, p in enumerate(passages, 1):
        page = f", page {p['page']}" if p.get("page") is not None else ""
        if p.get("page_fin") is not None:
            page = f", pages {p['page']}-{p['page_fin']}"
        blocs.append(f"[{n}] {p['titre']} ({p['fichier']}{page})\n{p['texte']}")
    return "\n\n".join(blocs)


def construire_messages(question, passages):
    utilisateur = f"CONTEXTE :\n{construire_contexte(passages)}\n\nQUESTION : {question}"
    return [{"role": "system", "content": PROMPT_SYSTEME},
            {"role": "user", "content": utilisateur}]


def options_ollama():
    options = {"temperature": config.LLM_TEMPERATURE, "num_ctx": 4096}
    if config.LLM_SEED is not None:
        options["seed"] = config.LLM_SEED
    return options


def appeler_ollama(messages, modele=None):
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", timeout=300, json={
            "model": modele or config.LLM_MODELE,
            "messages": messages,
            "stream": False,
            "options": options_ollama(),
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


def citations(reponse, passages):
    return {int(n) for n in re.findall(r"\[(\d+)\]", reponse)} & set(range(1, len(passages) + 1))


def reponse_vide(reponse, citees):
    # aucune citation, ou rien d'autre que des citations et de la ponctuation
    sans_citations = re.sub(r"\[\d+\]", "", reponse)
    return not citees or not re.search(r"\w", sans_citations)


def verifier_citations(reponse, passages, question):
    """Recale les citations qui n'appuient pas leur phrase.

    Pour chaque groupe de citations ([2] ou [1][3]), on prend la phrase qui le précède et ses termes
    absents de la question (le chiffre, la date, le nom ajoutés par la réponse), en ne gardant que ceux
    présents dans au moins un passage. Si aucun passage cité ne contient tous ces termes, le groupe est
    remplacé par les passages qui les contiennent tous (deux au plus). Sinon, rien ne change.
    """
    mots_passages = [set(hybride.tokeniser(p["titre"] + " " + p["texte"])) for p in passages]
    mots_question = set(hybride.tokeniser(question))
    morceaux = re.split(r"((?:\[\d+\])+)", reponse)
    for i in range(1, len(morceaux), 2):
        phrase = re.split(r"[.!?]\s", morceaux[i - 1])[-1]
        termes = {m for m in hybride.tokeniser(phrase) if m not in mots_question}
        termes = {m for m in termes if any(m in mots for mots in mots_passages)}
        citees = [int(n) for n in re.findall(r"\d+", morceaux[i]) if 1 <= int(n) <= len(passages)]
        if not termes or any(termes <= mots_passages[n - 1] for n in citees):
            continue
        appuis = [n for n, mots in enumerate(mots_passages, 1) if termes <= mots][:2]
        if appuis:
            morceaux[i] = "".join(f"[{n}]" for n in appuis)
    return "".join(morceaux)


def repondre(question, k=None, modele=None, filtre=None):
    debut = time.time()
    passages = rechercher(question, k, filtre)
    if not passages:
        return {"question": question, "reponse": REPONSE_INCONNUE, "sources": [],
                "erreur": "base vide : lance l'indexation (POST /index)"}
    if config.ORDRE_SOURCES:
        passages = ordonner_par_source(passages)

    messages = construire_messages(question, passages)
    reponse_brute = appeler_ollama(messages, modele)
    if config.REGENERER_SANS_CITATION and citations(reponse_brute, passages) == set() \
            and not reponse_brute.strip(" «»\"").lower().startswith("je ne sais pas"):
        # une seule relance : le modèle a souvent la bonne information mais oublie de citer
        relance = messages + [{"role": "assistant", "content": reponse_brute},
                              {"role": "user", "content": RELANCE_SANS_CITATION}]
        reponse_brute = appeler_ollama(relance, modele)
    reponse = reponse_brute
    if config.VERIFIER_CITATIONS:
        reponse = verifier_citations(reponse, passages, question)
    citees = citations(reponse, passages)
    if reponse_vide(reponse, citees):
        reponse, citees = REPONSE_INCONNUE, set()
    sources = [{
        "numero": n,
        "citee": n in citees,
        "titre": p["titre"],
        "fichier": p["fichier"],
        "page": p["page"],
        "page_fin": p.get("page_fin"),
        "format": p["format"],
        "url": p["url"] or None,
        "score": p["score"],
        "extrait": p["texte"],
    } for n, p in enumerate(passages, 1)]
    return {"question": question, "reponse": reponse, "reponse_brute": reponse_brute, "sources": sources,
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
