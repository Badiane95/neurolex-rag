# Amélioration du RAG (10/10 stable) - plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** passer de 6-7/10 à 10/10 stable (3 exécutions de suite) sur `data/questions_validation.json`, sans faire baisser le score de `data/questions_test.json` par rapport à son départ.

**Architecture:** chaque piste est un réglage de `src/config.py` (variable d'environnement `NEUROLEX_*`), testé par pytest avec un faux embedder et un faux LLM, puis mesuré 3 fois sur la validation et le test. Une piste n'est gardée que si la validation monte sans que le test baisse. Le journal `data/journal_ameliorations.md` garde la trace de chaque mesure.

**Tech Stack:** Python 3.12, Chroma, rank_bm25, sentence-transformers (embedding et cross-encoder), Ollama `qwen2.5:3b`, pytest.

**Spec:** la demande de l'utilisateur, résumée dans la conversation (objectif, règles anti-triche, pistes, critère d'arrêt). Les règles sont recopiées ci-dessous.

## Global Constraints

- Tout en local : Ollama, modèles Hugging Face téléchargés une fois. Pas d'API payante.
- Ne jamais modifier `data/raw/`.
- Aucune règle, aucun mot-clé, aucune réponse codée en dur pour une question précise.
- Ne pas assouplir les motifs de `data/questions_validation.json` sans bug prouvé et accord de l'utilisateur.
- Un changement n'est gardé que s'il améliore la validation SANS faire baisser le jeu de test.
- qwen2.5:7b seulement s'il reste au moins 6 Go de RAM libres (PC de l'utilisateur : 29 Go).
- Commits en français, un commit par amélioration gardée ; noms de variables en français.
- Les tests pytest tournent sans modèle ni Ollama (faux embedder, faux LLM).

## Review Focus

- Évaluation lancée sur un autre fichier de questions : le rapport et le JSON ne doivent pas écraser ceux de la validation (nom de sortie dérivé du fichier de questions).
- Seed et température 0 : les options envoyées à Ollama doivent rester valides si `NEUROLEX_LLM_SEED` est vide (pas de seed envoyé).
- Reranker indisponible (modèle non téléchargé, hors ligne) : erreur claire, pas de plantage silencieux ; désactivé par défaut tant qu'il n'est pas retenu.
- Passages voisins : ne pas dupliquer un passage déjà présent dans le Top-K, ne pas sortir du document.
- Vérification des citations : une régénération ne doit pas boucler (au plus une nouvelle tentative).

---

### Task 1: Évaluation paramétrable (fichier de questions, répétitions)

**Files:**
- Modify: `src/evaluer_rag.py`
- Test: `tests/test_evaluer_rag.py` (nouveau)

**Interfaces:**
- Produces: `python src/evaluer_rag.py [--questions CHEMIN] [--repetitions N] [--sortie NOM]`. Sorties `data/processed/<nom>.md` et `<nom>.json`, avec `nom` = `evaluation_rag` pour la validation et `evaluation_<stem du fichier>` sinon. Le JSON contient `{"executions": [[resultat, ...], ...], "scores": [int, ...], "duree_moyenne_s": float}`.
- Produces: `resume_executions(executions: list[list[dict]]) -> dict` avec `scores` (nombre de questions correctes par exécution, hors corpus compris) et `par_question` (`{id: [cause, ...]}`).

- [ ] Test : `resume_executions` sur deux exécutions factices (Q1 correcte deux fois, Q2 recherche puis OK) donne `scores == [1, 2]` et `par_question[2] == ["recherche", "OK"]`.
- [ ] Test : `nom_sortie(Path("data/questions_test.json")) == "evaluation_questions_test"` et `nom_sortie(QUESTIONS) == "evaluation_rag"`.
- [ ] Lancer, vérifier l'échec, implémenter, vérifier le succès (`python -m pytest tests/test_evaluer_rag.py -v`).
- [ ] Commit « Évaluation : options --questions et --repetitions ».

### Task 2: Départ du jeu de test et journal

- [ ] `python src/evaluer_rag.py --questions data/questions_test.json --repetitions 3`, code inchangé.
- [ ] Créer `data/journal_ameliorations.md` : tableau `Piste | Validation (3 exécutions) | Test (3 exécutions) | Temps moyen (s) | Gardée`, ligne « Départ ».
- [ ] Commit « Journal des améliorations : état de départ validation et test ».

### Task 3: Piste 1 - stabilité (température 0, seed)

**Files:** `src/config.py`, `src/rag.py`, `tests/test_rag.py`

**Interfaces:**
- Produces: `config.LLM_SEED: int | None` (`NEUROLEX_LLM_SEED`, défaut `42`, vide = pas de seed) ; `rag.options_ollama() -> dict` renvoie `{"temperature", "num_ctx", "seed"?}`.

- [ ] Test : avec `LLM_SEED = 42` et `LLM_TEMPERATURE = 0`, `options_ollama() == {"temperature": 0.0, "num_ctx": 4096, "seed": 42}` ; avec `LLM_SEED = None`, pas de clé `seed`.
- [ ] Implémenter, tests verts, 3 évaluations validation + test, ligne du journal, garder ou revenir.

### Task 4: Diagnostic des échecs

- [ ] Script `src/diagnostiquer.py` : pour une question et un motif, rang du premier passage d'un document attendu contenant le motif dans le classement vecteurs complet et dans le classement BM25 complet, et rang dans la fusion RRF.
- [ ] Remplir `data/diagnostic_echecs.md` (Q2, Q3, Q4, Q8 et tout échec du test) : question, cause classée (recherche, découpage, génération, évaluation), preuve (rangs, extrait, sortie du modèle).

### Task 5+: Pistes choisies d'après le diagnostic

Ordre : candidats (30 → 50/100), racinisation BM25, reranker cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` puis `BAAI/bge-reranker-v2-m3`, temps mesuré), passages voisins, prompt et vérification des citations, puis 7B si la RAM le permet.

Chaque piste suit le même cycle :
- [ ] Réglage dans `config.py`, désactivé par défaut.
- [ ] Test pytest d'abord (faux embedder et faux LLM), qui échoue.
- [ ] Implémentation, tests verts.
- [ ] 3 évaluations validation + test avec le réglage activé, ligne du journal.
- [ ] Gardée : défaut activé dans `config.py` et commit. Sinon : retour en arrière, ligne « non gardée » dans le journal.

### Task final: Finalisation

- [ ] Défauts de `config.py`, README (tableaux Pour/Contre des nouveaux outils, section évaluation avant/après sur validation ET test), graphique avant/après dans l'onglet Analyse (test dans `tests/test_analyse.py`), ligne « Évaluation » de CLAUDE.md.
- [ ] `python -m pytest` vert, sortie brute des 3 dernières évaluations, revue de code (requesting-code-review).
- [ ] Commande PowerShell pour relancer l'évaluation finale sur le PC (11 371 passages).
