# NeuroLex RAG - contexte pour Claude Code

Projet individuel de M1 Informatique (parcours IID, Université Paris 8) : assistant RAG 100 % local
sur un corpus consacré à la réglementation de l'intelligence artificielle (AI Act, CNIL, rapports
français, UNESCO, Conseil de l'Europe). Validation : 5 séances présentées, démo finale le 3 décembre 2026.

## Règles du projet (énoncé)

- Tout tourne en local : pas d'API cloud payante, LLM via Ollama.
- Chaque choix d'outil doit être comparé et justifié dans le README (tableaux « Pour / Contre »).
- Chaque réponse du chat affiche ses sources exactes : fichier et page.
- Le corpus reste dans `data/raw/` (non modifié), le code dans `src/`.

## Environnement

- Ubuntu, Python 3.12, venv dans `.venv/` : toujours `source .venv/bin/activate` avant d'exécuter.
- Lancer les scripts depuis la racine du projet : `python src/<script>.py`.
- API : `uvicorn api:app --app-dir src --reload` puis http://127.0.0.1:8000/docs
- Ollama sur http://localhost:11434, modèle par défaut `qwen2.5:3b`.
- Les modules de `src/` s'importent entre eux à plat (`import config`), pas de package.

## Pipeline

| Étape | Fichier | Sortie |
|---|---|---|
| 1 Corpus | `scripts/constituer_corpus.py` | `data/raw/{pdf,html,docx,txt}/`, `data/sources.json` |
| 2 Parsing | `src/parsing.py` | `data/processed/corpus.jsonl` (une ligne par page) |
| 3 Chunking | `src/chunking.py`, `src/embeddings.py`, `src/comparer_chunking.py` | `chunks.jsonl`, `embeddings.npy`, `comparaison_chunking.md` |
| 4 Base + API | `src/vectorstore.py` (Chroma, `data/chroma/`), `src/indexation.py`, `src/api.py` | routes `/index`, `/stats`, `/search` |
| 5 RAG | `src/rag.py` | route `/chat` (réponse + sources) |
| 6 Front | à faire (Streamlit) | interface de chat reliée à l'API |
| 7 Dataviz | à faire | camembert des formats, barres par document, mots-clés, tailles de passages |
| 8 Finalisation | à faire | tests pytest, README complet, démo |

Paramètres centralisés dans `src/config.py` (taille des chunks, modèles, Top-K), modifiables par variables d'environnement.

## Évaluation

- `data/questions_validation.json` : 10 questions avec `documents_attendus` + 1 question hors corpus (réponse attendue : « Je ne sais pas »).
- Une réponse est correcte si elle contient l'information attendue ET cite un document attendu.

## Style

- Code simple et lisible, noms de variables en français, pas de sur-ingénierie.
- Textes (README, commentaires) en français, phrases directes, sans remplissage.
- Ne jamais modifier les fichiers de `data/raw/`.
- Commits en français, un commit par étape ou par fonctionnalité.
