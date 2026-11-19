"""
Étape 4b - Pipeline d'indexation complet : parsing -> chunking -> embeddings -> Chroma.

Utilisé par la route POST /index de l'API, ou en ligne de commande :
    python src/indexation.py                 # indexe data/raw
    python src/indexation.py --dossier autre/dossier --garder
"""

import argparse
import time
from pathlib import Path

import config
import hybride
import vectorstore
from chunking import decouper_corpus, texte_a_vectoriser
from embeddings import get_embedder
from parsing import parser_dossier


def indexer_dossier(dossier=None, reinitialiser=True, strategie=None, taille=None, chevauchement=None,
                    verbeux=False):
    debut = time.time()
    dossier = Path(dossier) if dossier else config.RAW
    if not dossier.is_absolute():
        dossier = config.ROOT / dossier
    if not dossier.is_dir():
        raise FileNotFoundError(f"dossier introuvable : {dossier}")

    enregistrements, rapport = parser_dossier(dossier, verbeux=verbeux)
    if not enregistrements:
        raise ValueError(f"aucun texte extrait dans {dossier} (formats acceptés : pdf, html, docx, txt)")
    chunks = decouper_corpus(enregistrements, strategie, taille, chevauchement)
    if verbeux:
        print(f"{len(chunks)} passages, vectorisation en cours...")
    vecteurs = get_embedder().encoder_passages([texte_a_vectoriser(c["titre"], c["texte"]) for c in chunks],
                                               progression=verbeux)

    if reinitialiser:
        vectorstore.reinitialiser()
    total = vectorstore.ajouter(chunks, vecteurs)
    hybride.invalider()

    par_format = {}
    for c in chunks:
        par_format[c["format"]] = par_format.get(c["format"], 0) + 1
    echecs = [r for r in rapport if r.get("statut") != "ok"]
    return {
        "dossier": str(dossier),
        "nb_documents": len({e["doc_id"] for e in enregistrements}),
        "nb_passages_indexes": len(chunks),
        "nb_passages_dans_la_base": total,
        "passages_par_format": par_format,
        "echecs": [{"doc_id": r["doc_id"], "erreur": r["statut"]} for r in echecs],
        "modele_embedding": config.EMBEDDING_MODELE,
        "chunking": {"strategie": strategie or config.CHUNK_STRATEGIE,
                     "taille": taille or config.CHUNK_TAILLE,
                     "chevauchement": config.CHUNK_CHEVAUCHEMENT if chevauchement is None else chevauchement},
        "duree_s": round(time.time() - debut, 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", default=str(config.RAW))
    p.add_argument("--garder", action="store_true", help="ajoute à la base existante au lieu de la vider")
    a = p.parse_args()
    r = indexer_dossier(a.dossier, reinitialiser=not a.garder, verbeux=True)
    print(f"\n{r['nb_passages_indexes']} passages indexés depuis {r['nb_documents']} documents "
          f"en {r['duree_s']} s. Base : {r['nb_passages_dans_la_base']} passages.")


if __name__ == "__main__":
    main()
