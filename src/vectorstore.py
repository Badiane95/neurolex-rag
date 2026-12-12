"""
Étape 4a - Base vectorielle locale (Chroma, mode persistant sur disque : data/chroma/).

Schéma d'un enregistrement :
    id         "<doc_id>::p<page>::c<n>"   (stable : réindexer remplace au lieu de dupliquer)
    embedding  vecteur normalisé du passage
    document   texte du passage
    metadata   doc_id, fichier, format, titre, url, langue, page (-1 si le document n'est pas paginé), nb_caracteres

Distance : cosinus (hnsw:space = cosine). Chroma renvoie une distance d = 1 - similarité.
"""

import chromadb
from chromadb.config import Settings

import config

_client = None
LOT = 1000


def client():
    global _client
    if _client is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR),
                                            settings=Settings(anonymized_telemetry=False))
    return _client


class ModeleIncompatible(RuntimeError):
    """La collection a été indexée avec un autre modèle d'embedding que celui de la configuration."""


def collection():
    # le modèle d'embedding est noté à la création de la collection (Chroma garde ces métadonnées ensuite)
    col = client().get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine", "modele_embedding": config.EMBEDDING_MODELE},
        embedding_function=None)
    modele = (col.metadata or {}).get("modele_embedding")
    if modele and modele != config.EMBEDDING_MODELE:
        raise ModeleIncompatible(
            f"la collection « {config.COLLECTION} » a été indexée avec {modele}, mais la configuration utilise "
            f"{config.EMBEDDING_MODELE} : réindexe (python src/indexation.py) ou choisis la collection de ce "
            f"modèle avec NEUROLEX_COLLECTION")
    return col


def reinitialiser():
    noms = [c if isinstance(c, str) else c.name for c in client().list_collections()]
    if config.COLLECTION in noms:
        client().delete_collection(config.COLLECTION)
    return collection()


def _metadonnees(c):
    return {
        "doc_id": c["doc_id"],
        "fichier": c["fichier"],
        "format": c["format"],
        "titre": c.get("titre") or c["doc_id"],
        "url": c.get("url") or "",
        "langue": c.get("langue") or "fr",
        "page": c["page"] if c.get("page") is not None else -1,
        "nb_caracteres": c["nb_caracteres"],
    }


def ajouter(chunks, vecteurs):
    col = collection()
    for i in range(0, len(chunks), LOT):
        lot = chunks[i:i + LOT]
        col.upsert(ids=[c["id"] for c in lot],
                   embeddings=vecteurs[i:i + LOT].tolist(),
                   documents=[c["texte"] for c in lot],
                   metadatas=[_metadonnees(c) for c in lot])
    return col.count()


def rechercher(vecteur, k=None, filtre=None):
    col = collection()
    if col.count() == 0:
        return []
    r = col.query(query_embeddings=[vecteur.tolist()], n_results=min(k or config.TOP_K, col.count()),
                  where=filtre or None, include=["documents", "metadatas", "distances"])
    return [passage(id_, texte, meta, round(1 - dist, 4))
            for id_, texte, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]


def passage(id_, texte, meta, score=None):
    return {"id": id_, "texte": texte, "score": score, **meta, "page": meta["page"] if meta["page"] >= 0 else None}


def statistiques():
    col = collection()
    total = col.count()
    par_format, par_doc = {}, {}
    if total:
        metas = col.get(include=["metadatas"])["metadatas"]
        for m in metas:
            par_format[m["format"]] = par_format.get(m["format"], 0) + 1
            par_doc[m["doc_id"]] = par_doc.get(m["doc_id"], 0) + 1
    return {"nb_passages": total, "nb_documents": len(par_doc), "par_format": par_format,
            "par_document": dict(sorted(par_doc.items(), key=lambda x: -x[1]))}
