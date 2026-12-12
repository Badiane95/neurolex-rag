"""
Étapes 4 et 5 - API REST NeuroLex RAG (FastAPI).

Lancement (depuis la racine du projet, venv activé) :
    uvicorn api:app --app-dir src --reload

Documentation interactive : http://127.0.0.1:8000/docs

Routes :
    GET  /          état du service (base, modèles, Ollama)
    POST /index     indexe un dossier de documents, renvoie le nombre de passages indexés
    GET  /stats     contenu de la base vectorielle
    POST /search    recherche Top-K, vecteurs seuls ou hybride selon config.py (sans LLM)
    POST /chat      réponse du LLM local + sources
"""

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
import rag
import vectorstore
from indexation import indexer_dossier

app = FastAPI(title="NeuroLex RAG", version="0.3",
              description="RAG local sur la réglementation de l'intelligence artificielle")


class DemandeIndexation(BaseModel):
    dossier: str = Field("data/raw", description="dossier à indexer, relatif à la racine du projet ou absolu")
    reinitialiser: bool = Field(True, description="vider la base avant d'indexer")
    strategie: Optional[str] = Field(None, description="fixe ou recursif")
    taille: Optional[int] = Field(None, ge=100, le=4000)
    chevauchement: Optional[int] = Field(None, ge=0, le=1000)


class Question(BaseModel):
    question: str = Field(..., min_length=3, examples=["Quel est le montant maximal de l'amende pour une pratique d'IA interdite ?"])
    k: int = Field(config.TOP_K, ge=1, le=20)
    format: Optional[str] = Field(None, description="filtrer sur un format : pdf, html, docx, txt")


class QuestionChat(Question):
    modele: Optional[str] = Field(None, description="modèle Ollama, par défaut celui de config.py")


@app.get("/")
def etat():
    modeles = rag.ollama_disponible()
    try:
        nb_passages, erreur_base = vectorstore.collection().count(), None
    except vectorstore.ModeleIncompatible as e:
        nb_passages, erreur_base = 0, str(e)
    recherche = "hybride BM25 + vecteurs (RRF)" if config.RECHERCHE_HYBRIDE else "vecteurs seuls"
    if config.RECHERCHE_HYBRIDE and config.RERANKER:
        recherche = "hybride BM25 + vecteurs + reranker (RRF)"
    return {
        "service": "NeuroLex RAG",
        "nb_passages": nb_passages,
        "erreur_base": erreur_base,
        "modele_embedding": config.EMBEDDING_MODELE,
        "recherche": recherche,
        "llm": config.LLM_MODELE,
        "ollama": "indisponible" if modeles is None else "ok",
        "llm_installe": None if modeles is None else any(m.startswith(config.LLM_MODELE) for m in modeles),
    }


@app.post("/index")
def indexer(d: DemandeIndexation):
    if d.strategie and d.strategie not in ("fixe", "recursif"):
        raise HTTPException(422, "strategie doit valoir fixe ou recursif")
    try:
        return indexer_dossier(d.dossier, d.reinitialiser, d.strategie, d.taille, d.chevauchement)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/stats")
def stats():
    try:
        return vectorstore.statistiques()
    except vectorstore.ModeleIncompatible as e:
        raise HTTPException(503, str(e))


@app.post("/search")
def search(q: Question):
    filtre = {"format": q.format} if q.format else None
    try:
        passages = rag.rechercher(q.question, q.k, filtre)
    except vectorstore.ModeleIncompatible as e:
        raise HTTPException(503, str(e))
    return {"question": q.question, "k": q.k, "passages": passages}


@app.post("/chat")
def chat(q: QuestionChat):
    try:
        return rag.repondre(q.question, q.k, q.modele, {"format": q.format} if q.format else None)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
