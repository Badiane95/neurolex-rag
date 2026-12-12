# NeuroLex RAG - contexte pour Claude Code

Projet individuel de M1 Informatique (parcours IID, Université Paris 8) : assistant RAG 100 % local
sur un corpus consacré à la réglementation de l'intelligence artificielle (AI Act, CNIL, rapports
français, UNESCO, Conseil de l'Europe). Validation : 5 séances présentées, démo finale le 3 décembre 2026.

## Règles du projet (énoncé)

- Tout tourne en local : pas d'API cloud payante, LLM via Ollama.
- Chaque choix d'outil doit être comparé et justifié dans le README (tableaux « Pour / Contre »).
- Chaque réponse du chat affiche ses sources exactes : fichier et page.
- Le corpus reste dans `data/raw/` (non modifié, non versionné : `.gitignore`), le code dans `src/`.
  `data/sources.json` est versionné ; `scripts/constituer_corpus.py` reconstitue `data/raw/`.

## Environnement

- Ubuntu, Python 3.12 ou 3.13, venv dans `.venv/` : toujours `source .venv/bin/activate` avant d'exécuter.
- Lancer les scripts depuis la racine du projet : `python src/<script>.py`.
- API : `uvicorn api:app --app-dir src --reload` puis http://127.0.0.1:8000/docs
- Interface : `streamlit run src/app.py` (depuis la racine, pour lire `.streamlit/config.toml`)
- Tests : `python -m pytest` (sans modèle ni Ollama : faux embedder et faux LLM)
- Ollama sur http://localhost:11434, modèle par défaut `qwen2.5:7b` (5,5 Go de RAM).
- Les modules de `src/` s'importent entre eux à plat (`import config`), pas de package.

## Pipeline

| Étape | Fichier | Sortie |
|---|---|---|
| 1 Corpus | `scripts/constituer_corpus.py` | `data/raw/{pdf,html,docx,txt}/`, `data/sources.json` |
| 2 Parsing | `src/parsing.py` | `data/processed/corpus.jsonl` (une ligne par page) |
| 3 Chunking | `src/chunking.py`, `src/embeddings.py`, `src/comparer_chunking.py`, `src/graphique_chunking.py` | `chunks.jsonl`, `embeddings.npy`, `comparaison_chunking.{md,json}`, `docs/img/comparaison_chunking.png` |
| 4 Base + API | `src/vectorstore.py` (Chroma, `data/chroma/`), `src/indexation.py`, `src/api.py` | routes `/index`, `/stats`, `/search` |
| 5 RAG | `src/hybride.py` (BM25 + vecteurs + reranker, RRF, voisins), `src/reranker.py`, `src/rag.py`, `src/evaluer_rag.py`, `src/diagnostiquer.py` | route `/chat` (réponse + sources), `evaluation_rag.{md,json}` |
| 6 Front | `src/app.py` (Streamlit, onglet Chat) | chat relié à l'API par httpx, sources dépliables |
| 7 Dataviz | `src/analyse.py` (calculs), `src/app.py` (onglet Analyse, Plotly) | formats, passages par document, tailles, mots-clés, langues, évaluation avant/après |
| 8 Finalisation | `tests/` (pytest), README | tests, README final ; reste la démo du 3 décembre |

Paramètres centralisés dans `src/config.py` (taille des chunks, modèles, Top-K, recherche hybride), modifiables par variables d'environnement.
Configuration retenue : `recursif:600:100`, `multilingual-e5-base` (collection `neurolex_e5base`), hybride 50 candidats,
reranker `mmarco-mMiniLMv2-L12-H384-v1` en 3e classement RRF, voisins des 2 premiers passages, K = 5,
`qwen2.5:7b` à température 0,1, relance si aucune citation.

## Évaluation

- `data/questions_validation.json` : 10 questions avec `documents_attendus` + 1 question hors corpus (réponse attendue : « Je ne sais pas »).
- `data/questions_test.json` : 10 autres questions, servent seulement à vérifier qu'un changement ne fait pas baisser le score.
- Une réponse est correcte si elle contient l'information attendue ET cite un document attendu.
- `python src/evaluer_rag.py --repetitions 3` (validation) ; `--questions data/questions_test.json` pour le test ; `--ids` pour un sous-ensemble.
- Scores (3 exécutions) : départ 8, 7, 8 /11 et test 8/10 ; configuration retenue 10/11 ×3 et test 10/10 ×3, 10,3 s (validation) et 12,7 s (test) par question sur 4 cœurs.
- Limite connue : Q3 (le 7B cite le communiqué [4], « 7 % », au lieu de l'article 99 §3 du règlement [2], présent dans le contexte).
- Journal des essais : `data/journal_ameliorations.md` ; diagnostic : `data/diagnostic_echecs.md`.
- Règle : rien de codé pour une question précise ; un changement n'est gardé que s'il ne fait pas baisser le test.

## Style

- Code simple et lisible, noms de variables en français, pas de sur-ingénierie.
- Textes (README, commentaires) en français, phrases directes, sans remplissage.
- Ne jamais modifier les fichiers de `data/raw/`.
- Commits en français, un commit par étape ou par fonctionnalité.
