"""Paramètres du projet, modifiables par variables d'environnement."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "data" / "chroma"

# Étape 3 : découpage
CHUNK_STRATEGIE = os.getenv("NEUROLEX_CHUNK_STRATEGIE", "recursif")
CHUNK_TAILLE = int(os.getenv("NEUROLEX_CHUNK_TAILLE", "600"))
CHUNK_CHEVAUCHEMENT = int(os.getenv("NEUROLEX_CHUNK_CHEVAUCHEMENT", "100"))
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
