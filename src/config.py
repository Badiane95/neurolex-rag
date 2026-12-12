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
EMBEDDING_MODELE = os.getenv("NEUROLEX_EMBEDDING", "intfloat/multilingual-e5-base")
EMBEDDING_BATCH = int(os.getenv("NEUROLEX_EMBEDDING_BATCH", "32"))

# Étape 4 : base vectorielle
# une collection par modèle d'embedding (dimensions différentes) : "neurolex" contient l'ancien index e5-small
COLLECTION = os.getenv("NEUROLEX_COLLECTION", "neurolex_e5base")

# Étape 5 : RAG
TOP_K = int(os.getenv("NEUROLEX_TOP_K", "5"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODELE = os.getenv("NEUROLEX_LLM", "qwen2.5:7b")
LLM_TEMPERATURE = float(os.getenv("NEUROLEX_LLM_TEMPERATURE", "0.1"))
# 1 = une réponse sans citation est redemandée une fois au modèle (sinon « Je ne sais pas »)
REGENERER_SANS_CITATION = os.getenv("NEUROLEX_REGENERER_SANS_CITATION", "1") == "1"
# 1 = après génération, une citation qui n'appuie pas sa phrase est recalée sur le bon passage (rag.verifier_citations)
VERIFIER_CITATIONS = os.getenv("NEUROLEX_VERIFIER_CITATIONS", "0") == "1"
# 1 = dans le prompt, les passages des textes juridiques et rapports officiels passent en premier
# (mêmes passages retenus, seul l'ordre change ; types dans data/types_sources.json)
ORDRE_SOURCES = os.getenv("NEUROLEX_ORDRE_SOURCES", "0") == "1"
TYPES_SOURCES = ROOT / "data" / "types_sources.json"
# graine fixe : même question, même réponse (vide = pas de graine, tirage différent à chaque appel)
LLM_SEED = int(os.getenv("NEUROLEX_LLM_SEED", "")) if os.getenv("NEUROLEX_LLM_SEED", "") else None

# Étape 5 : recherche hybride BM25 + vecteurs, fusion RRF (NEUROLEX_HYBRIDE=0 : vecteurs seuls)
RECHERCHE_HYBRIDE = os.getenv("NEUROLEX_HYBRIDE", "1") == "1"
HYBRIDE_CANDIDATS = int(os.getenv("NEUROLEX_HYBRIDE_CANDIDATS", "50"))
RRF_K = int(os.getenv("NEUROLEX_RRF_K", "60"))
BM25_POIDS = float(os.getenv("NEUROLEX_BM25_POIDS", "1"))   # poids du classement BM25 dans la fusion
# 1 = BM25 compare des racines (snowball français : « amendes » = « amende ») ; réindexer BM25 en mémoire
BM25_RACINISATION = os.getenv("NEUROLEX_BM25_RACINISATION", "0") == "1"
# Reranker cross-encoder (vide = désactivé) : relit les RERANKER_CANDIDATS premiers passages de la fusion
RERANKER = os.getenv("NEUROLEX_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANKER_CANDIDATS = int(os.getenv("NEUROLEX_RERANKER_CANDIDATS", "30"))
# 1 = le classement du reranker devient un 3e classement de la fusion RRF au lieu de remplacer les deux autres
RERANKER_FUSION = os.getenv("NEUROLEX_RERANKER_FUSION", "1") == "1"
# Passages voisins : nombre de passages ajoutés avant et après chaque passage retenu (même document)
PASSAGES_VOISINS = int(os.getenv("NEUROLEX_PASSAGES_VOISINS", "1"))
# seuls les VOISINS_POUR premiers passages sont complétés (le contexte, donc le temps de réponse, reste limité)
VOISINS_POUR = int(os.getenv("NEUROLEX_VOISINS_POUR", "2"))
