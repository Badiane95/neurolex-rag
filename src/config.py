"""Paramètres du projet, modifiables par variables d'environnement."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "data" / "chroma"

# Étape 3 : découpage
CHUNK_STRATEGIE = os.getenv("NEUROLEX_CHUNK_STRATEGIE", "recursif")
CHUNK_TAILLE = int(os.getenv("NEUROLEX_CHUNK_TAILLE", "1000"))
CHUNK_CHEVAUCHEMENT = int(os.getenv("NEUROLEX_CHUNK_CHEVAUCHEMENT", "150"))
CHUNK_MIN = 50

# Étape 3 : modèle d'embedding
EMBEDDING_MODELE = os.getenv("NEUROLEX_EMBEDDING", "intfloat/multilingual-e5-small")
EMBEDDING_BATCH = int(os.getenv("NEUROLEX_EMBEDDING_BATCH", "32"))

# Étape 4 : base vectorielle
COLLECTION = os.getenv("NEUROLEX_COLLECTION", "neurolex")

# Étape 5 : RAG
TOP_K = int(os.getenv("NEUROLEX_TOP_K", "5"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODELE = os.getenv("NEUROLEX_LLM", "qwen2.5:3b")
LLM_TEMPERATURE = float(os.getenv("NEUROLEX_LLM_TEMPERATURE", "0.1"))

# Étape 5 : recherche hybride BM25 + vecteurs, fusion RRF (NEUROLEX_HYBRIDE=0 : vecteurs seuls)
RECHERCHE_HYBRIDE = os.getenv("NEUROLEX_HYBRIDE", "1") == "1"
HYBRIDE_CANDIDATS = int(os.getenv("NEUROLEX_HYBRIDE_CANDIDATS", "30"))
RRF_K = int(os.getenv("NEUROLEX_RRF_K", "60"))
BM25_POIDS = float(os.getenv("NEUROLEX_BM25_POIDS", "1"))   # poids du classement BM25 dans la fusion
