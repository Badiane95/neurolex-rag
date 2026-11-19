# NeuroLex RAG

Assistant RAG 100 % local sur un corpus consacré à la **réglementation de l'intelligence artificielle** (règlement européen sur l'IA, recommandations CNIL, rapports français, textes internationaux).

## Étape 1 - Corpus

47 documents (42 en français, 5 en anglais), 4 formats :

| Format | Nombre | Origine |
|---|---|---|
| PDF | 18 | EUR-Lex, Conseil de l'UE, Commission européenne, CNIL et LINC, vie-publique.fr, Sénat, Assemblée nationale, UNESCO, Conseil de l'Europe, arXiv |
| HTML | 15 | CNIL, Commission européenne, vie-publique.fr, Conseil d'État, info.gouv.fr, Conseil de l'Europe |
| DOCX | 6 | Générés à partir de PDF et de pages HTML officielles (format rare nativement dans les sources publiques) |
| TXT | 8 | Articles Wikipédia via l'API officielle (5) et exports texte brut de pages CNIL et Commission (3) |

### Constituer le corpus

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python scripts/constituer_corpus.py
```

Le script télécharge les documents dans `data/raw/<format>/`, génère les DOCX et les TXT, puis écrit `data/sources.json` (titre, URL, format, licence, date de collecte, statut). Les documents déjà présents ne sont pas retéléchargés. En cas d'échec (site qui bloque les scripts), le script affiche l'URL et le nom de fichier attendu pour un téléchargement manuel.

## Étape 2 - Parsing et prétraitement

```bash
python src/parsing.py
```

Lit tout `data/raw/`, extrait et nettoie le texte, puis écrit :

- `data/processed/corpus.jsonl` : une ligne par page (PDF, DOCX issus d'un PDF) ou par document (HTML, TXT), avec `doc_id`, `fichier`, `format`, `titre`, `url`, `langue`, `page`, `texte`, `nb_caracteres` ;
- `data/processed/rapport_parsing.json` : statistiques par document (unités, caractères, pages vides, en-têtes retirés, méthode d'extraction).

| Format | Outil retenu | Pourquoi |
|---|---|---|
| PDF | pdfplumber | Extraction page par page : le numéro de page est conservé pour citer la source à l'étape 6. Meilleur respect de l'ordre de lecture que PyPDF sur les rapports officiels. |
| HTML | trafilatura (repli BeautifulSoup) | Isole le contenu principal et écarte menus, pieds de page et bandeaux sans écrire de sélecteurs par site. BeautifulSoup sert de repli si moins de 300 caractères sont extraits. |
| DOCX | python-docx (lecture XML) | Les sauts de page sont détectés : les DOCX convertis depuis un PDF gardent leur pagination. Les tableaux sont lus ligne par ligne. |
| TXT | lecture directe | Détection de l'encodage (UTF-8, puis cp1252, puis latin-1) ; titres Wikipédia `== Titre ==` simplifiés. |

Nettoyage (module `re`) :
- normalisation Unicode NFC, ligatures (`ﬁ` → `fi`), espaces insécables, apostrophes typographiques, caractères invisibles ;
- suppression des en-têtes et pieds de page : une ligne présente en haut ou en bas de plus de la moitié des pages (chiffres ignorés dans la comparaison) est retirée ;
- suppression des numéros de page isolés (`12`, `- 12 -`, `12/192`, `Page 3 sur 10`) ;
- recollage des mots coupés en fin de ligne (`régle-\nment`) et des lignes coupées au milieu d'une phrase, en gardant les puces et les listes numérotées sur leur propre ligne ;
- espaces multiples, points de suite des sommaires, lignes vides.

Limite connue : sur les PDF en deux colonnes (présentations, certaines brochures), pdfplumber lit ligne par ligne sur toute la largeur et mélange les colonnes. Les textes juridiques et rapports du corpus sont en une colonne, donc peu touchés.

## Étape 3 - Chunking et vectorisation

Installation (une fois). Installer d'abord PyTorch en version CPU, sinon pip télécharge la version CUDA (plusieurs Go) :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

```bash
python src/chunking.py        # -> data/processed/chunks.jsonl + stats_chunking.json
python src/embeddings.py      # -> data/processed/embeddings.npy + test de recherche
python src/comparer_chunking.py   # comparaison des tailles (long : plusieurs minutes par configuration)
```

**Découpage.** Deux stratégies implémentées sans bibliothèque externe (`src/chunking.py`) :
- `fixe` : fenêtres de N caractères. Sert de référence : coupe au milieu des mots et des phrases ;
- `recursif` (retenue) : coupe d'abord sur les sauts de ligne, puis les fins de phrase, puis les virgules, puis les espaces, et regroupe les segments jusqu'à la taille cible. Le chevauchement reprend les dernières phrases entières du passage précédent.

Paramètres retenus : **600 caractères, 100 de chevauchement** (environ 150 tokens). Chaque passage garde son fichier, sa page et son format. Les passages de moins de 50 caractères (restes de mise en page) sont écartés.

**Titre du document dans le texte vectorisé.** Un passage ne nomme presque jamais son document : aucun passage du rapport Villani ne contient le mot « Villani », et la question « Quels secteurs le rapport Villani propose-t-il ? » ne le retrouvait qu'au 13e rang. Le texte vectorisé (embedding et BM25) est donc `titre du document + passage` (`texte_a_vectoriser()` dans `src/chunking.py`). Le passage d'origine reste seul pour l'affichage et le prompt.

**Comparaison.** `src/comparer_chunking.py` découpe et vectorise le corpus pour chaque configuration, pose les 10 questions de `data/questions_validation.json` en recherche vectorielle seule puis hybride (BM25 + vecteurs, voir étape 5), et mesure :
- **doc@5** : un document attendu est parmi les 5 passages ;
- **réponse@5** : les 5 passages contiennent la réponse, contrôlée par les motifs regex de chaque question (champ `motifs`) ;
- **MRR réponse** : moyenne de 1/r, où r est le nombre de passages à lire dans l'ordre pour réunir toute la réponse.

Le bon document ne suffit pas : un rapport de 300 pages peut être retrouvé par un passage qui ne contient pas la réponse. `python src/graphique_chunking.py` produit le graphique à partir de `data/processed/comparaison_chunking.json`.

| Configuration | Passages | Longueur moy. | Coupés en milieu de phrase | Vecteurs doc@5 | Vecteurs réponse@5 | Vecteurs MRR réponse | Hybride doc@5 | Hybride réponse@5 | Hybride MRR réponse |
|---|---|---|---|---|---|---|---|---|---|
| recursif:300:50 | 22 506 | 227 | 31,3 % | 0,90 | 0,50 | 0,37 | 1,00 | 0,60 | 0,34 |
| recursif:600:100 | 11 374 | 448 | 13,2 % | 1,00 | 0,60 | 0,50 | 1,00 | 0,70 | 0,60 |
| **recursif:1000:150** | 6 914 | 737 | 15,2 % | 1,00 | 0,70 | 0,45 | 1,00 | **0,80** | 0,53 |
| fixe:600:100 | 10 478 | 559 | 88,4 % | 0,90 | 0,60 | 0,42 | 1,00 | 0,80 | 0,61 |

![Comparaison des découpages](docs/img/comparaison_chunking.png)

La recherche hybride retrouve la réponse plus souvent que les vecteurs seuls dans les quatre configurations (+1 à +2 questions sur 10), surtout grâce aux termes exacts : le rapport Villani (Q10) et la liste des sept principes du Conseil d'État (Q8). Les passages de 300 caractères sont trop courts : ils coupent les listes et les phrases (31 % coupés) et donnent les plus mauvais scores. `recursif:1000:150` et `fixe:600:100` font jeu égal (8/10), mais le découpage fixe coupe 88 % des passages en milieu de phrase, ce qui gêne la lecture par le LLM : **`recursif:1000:150` en hybride est retenu**. Sur 10 questions, un écart de 0,10 représente une seule question : ces résultats orientent le choix sans le démontrer. L'hybride fait aussi sortir du Top-5 le passage sur l'amende de Q3, que les vecteurs seuls trouvaient.

**Modèle d'embedding : `intfloat/multilingual-e5-small`.**

| Modèle | Dimensions | Taille | Choix |
|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | 23 M paramètres | Écarté : entraîné sur l'anglais, alors que le corpus est surtout en français |
| multilingual-e5-small | 384 | 118 M | **Retenu** : multilingue (corpus FR + EN), assez rapide sur CPU pour vectoriser le corpus en quelques minutes |
| bge-m3 | 1024 | 568 M | Meilleure qualité, mais environ 5 fois plus lent sur un portable sans GPU. Utilisable via `NEUROLEX_EMBEDDING=BAAI/bge-m3` |

Les vecteurs sont normalisés : le produit scalaire est égal à la similarité cosinus. Les modèles e5 attendent les préfixes `query:` (question) et `passage:` (texte), gérés dans `src/embeddings.py`.

## Étape 4 - Base vectorielle et API REST

**Base : Chroma** en mode persistant (`data/chroma/`).

| Base | Pour | Contre |
|---|---|---|
| **Chroma** (retenue) | `pip install`, aucun serveur, stocke vecteurs + texte + métadonnées, filtres `where` (par format, document) | Moins performante au-delà de plusieurs millions de vecteurs (pas notre cas) |
| FAISS | Très rapide | Ne stocke que les vecteurs : texte et métadonnées à gérer à part |
| Qdrant | Complet, filtres riches | Serveur à lancer (Docker) |
| pgvector | SQL + vecteurs | Nécessite PostgreSQL |

Chaque passage est stocké avec un identifiant stable `doc_id::p<page>::c<n>` : réindexer remplace les passages au lieu de les dupliquer.

**API : FastAPI + Uvicorn.**

```bash
uvicorn api:app --app-dir src --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

| Route | Rôle |
|---|---|
| `GET /` | état : nombre de passages, modèles, Ollama joignable |
| `POST /index` | `{"dossier": "data/raw"}` : parsing, chunking, embeddings, stockage ; renvoie le nombre de passages indexés |
| `GET /stats` | passages par format et par document |
| `POST /search` | `{"question": "...", "k": 5}` : Top-K passages avec fichier, page et score (cosinus en recherche vectorielle, RRF en recherche hybride ; filtre optionnel `format`) |
| `POST /chat` | réponse du LLM local + sources |

L'indexation peut aussi se lancer sans l'API : `python src/indexation.py`.

## Étape 5 - Recherche sémantique et RAG

```bash
# une fois : installer Ollama (https://ollama.com) puis
ollama pull qwen2.5:3b
python src/rag.py "Quel est le montant maximal de l'amende pour une pratique d'IA interdite ?"
```

Fonctionnement (`src/rag.py`) : la question est vectorisée, Chroma renvoie les K = 5 passages les plus proches par similarité cosinus, ils sont numérotés `[1]`…`[5]` avec leur fichier et leur page et injectés dans le prompt. Le prompt système impose de répondre uniquement à partir du contexte, de répondre « Je ne sais pas : l'information n'est pas dans les documents du corpus. » sinon, de citer les numéros de sources et de recopier exactement chiffres et dates. Température 0,1 pour limiter les variations. La réponse indique quelles sources ont été citées.

**Recherche hybride** (`src/hybride.py`, activée par `NEUROLEX_HYBRIDE=1` ou `RECHERCHE_HYBRIDE` dans `src/config.py`). BM25 (`rank_bm25`) classe les passages sur les mots exacts de la question, Chroma sur le sens. On prend les 30 premiers de chaque méthode et on les fusionne par Reciprocal Rank Fusion : `score = Σ 1 / (60 + rang)`. RRF ne compare que des rangs : inutile de rendre comparables un score BM25 et une similarité cosinus. L'index BM25 est construit en mémoire depuis Chroma à la première question, puis reconstruit si la base change.

| Méthode | Pour | Contre |
|---|---|---|
| Vecteurs seuls | Trouve les reformulations et les synonymes ; fait le lien entre une question en français et un passage en anglais ; un seul index | Dilue les termes rares : noms propres (« Villani »), numéros d'articles (« article 5 »), références (« 2026/1744 ») |
| Hybride BM25 + vecteurs (RRF) | Rattrape les mots exacts ; RRF fusionne deux classements sans calibrer les scores ; `rank_bm25` est en Python pur, sans serveur | Index BM25 en mémoire à reconstruire après chaque indexation (quelques secondes) ; BM25 ne relie pas français et anglais ; le score affiché n'est plus une similarité ; deux paramètres de plus (candidats, constante RRF) |

**LLM : `qwen2.5:3b` via Ollama** (environ 2 Go de RAM, réponses en quelques secondes sur CPU, bon niveau en français). Alternative plus précise mais plus lente : `mistral` (7B, environ 5 Go), via `NEUROLEX_LLM=mistral`.

Tous les paramètres sont dans `src/config.py` et modifiables par variables d'environnement.

### Arborescence

```
neurolex-rag/
├── data/
│   ├── raw/{pdf,html,docx,txt}/   sources brutes (non modifiées)
│   ├── processed/                 sorties du parsing et du chunking
│   ├── chroma/                    base vectorielle
│   ├── sources.json               liste des sources
│   ├── questions_validation.md    10 questions de validation + 1 hors corpus
│   └── questions_validation.json  mêmes questions, format machine
├── scripts/
│   └── constituer_corpus.py
├── src/
│   ├── config.py                  paramètres (taille des chunks, modèles, Top-K)
│   ├── parsing.py                 étape 2
│   ├── chunking.py                étape 3 : découpage
│   ├── embeddings.py              étape 3 : vectorisation
│   ├── comparer_chunking.py       étape 3 : comparaison des tailles
│   ├── vectorstore.py             étape 4 : Chroma
│   ├── indexation.py              étape 4 : pipeline complet
│   ├── api.py                     étapes 4-5 : API FastAPI
│   ├── hybride.py                 étape 5 : recherche hybride BM25 + vecteurs
│   ├── rag.py                     étape 5 : recherche + LLM
│   └── evaluer_rag.py             étape 5 : évaluation sur les questions de validation
└── requirements.txt
```

### Choix et justifications

- **Thématique** : un sujet juridique délimité, riche en sources officielles en français, avec des réponses précises et vérifiables (dates, montants, articles), adaptées aux questions de validation.
- **Sources** : uniquement institutionnelles ou académiques en accès libre. Les licences sont relevées dans `sources.json` ; celles marquées « à vérifier » doivent être contrôlées sur la page d'origine.
- **DOCX générés** : les sources publiques ne diffusent presque jamais de Word. La conversion est faite par le script (pdfplumber ou trafilatura puis python-docx) et signalée par `"converti": true` dans `sources.json`.
- **TXT via l'API Wikipédia** : le paramètre `explaintext` renvoie le texte brut officiel de l'article, sans HTML.
- **Doublons évités** : une seule version du règlement sur l'IA (la consolidée de 2026, en français), pour ne pas fausser la recherche avec des passages identiques. Pour la même raison, ont été écartés : les versions anglaises du règlement (PDF, HTML EUR-Lex, extraits TXT et DOCX), les copies DOCX de la recommandation CNIL déjà présente en PDF, les traductions anglaises des fiches CNIL, et les pages de catalogue sans contenu (fiche op.europa.eu, index des FAQ de la Commission).
- **Corpus bilingue** : 5 documents en anglais (Commission européenne, CNIL), signalés par le champ `langue` de `sources.json`. Le modèle d'embedding doit donc être multilingue (bge-m3 ou multilingual-e5).
