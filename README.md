# NeuroLex RAG

Assistant de questions-réponses sur la réglementation de l'intelligence artificielle : règlement européen sur l'IA (AI Act), recommandations de la CNIL, rapports français, textes de l'UNESCO et du Conseil de l'Europe. Tout tourne en local. Le modèle d'embedding, la base vectorielle et le LLM (via Ollama) sont sur la machine, sans API payante.

Projet individuel de M1 Informatique (parcours IID, Université Paris 8).

Le principe est celui d'un RAG (retrieval-augmented generation). On cherche d'abord dans le corpus les passages les plus proches de la question, puis on demande au LLM de répondre uniquement à partir de ces passages. Chaque réponse cite ses sources par un numéro `[1]`, `[2]`… qui renvoie au fichier et à la page. Si l'information n'est pas dans le corpus, l'assistant répond « Je ne sais pas ».

![Interface NeuroLex](docs/img/interface_streamlit.png)

## Sommaire

1. [Architecture](#architecture)
2. [Installation](#installation)
3. [Corpus](#corpus)
4. [Parsing](#parsing)
5. [Découpage et vectorisation](#découpage-et-vectorisation)
6. [Base vectorielle et API](#base-vectorielle-et-api)
7. [Recherche et génération](#recherche-et-génération)
8. [Interface web](#interface-web)
9. [Analyse du corpus](#analyse-du-corpus)
10. [Résultats](#résultats)
11. [Tests](#tests)
12. [Limites](#limites)
13. [Arborescence](#arborescence)

## Architecture

```mermaid
flowchart LR
    A[data/raw<br>PDF, HTML, DOCX, TXT] --> B[parsing.py<br>texte nettoyé par page]
    B --> C[chunking.py<br>passages de 600 caractères]
    C --> D[embeddings.py<br>multilingual-e5-base]
    D --> E[(Chroma<br>data/chroma)]
    Q[Question] --> R[hybride.py<br>BM25 + vecteurs + reranker<br>fusion RRF, passages voisins]
    E --> R
    R --> G[rag.py<br>prompt avec 5 passages numérotés]
    G --> L[Ollama<br>qwen2.5:7b]
    L --> S[Réponse + sources<br>fichier et page]
    S --> API[api.py<br>FastAPI]
    API --> UI[app.py<br>Streamlit]
```

L'indexation (à gauche) se fait une fois, avec `python src/indexation.py` ou la route `POST /index`. À chaque question, l'API cherche les passages, construit le prompt et appelle Ollama. L'interface Streamlit ne parle qu'à l'API, en HTTP.

Tous les réglages sont dans `src/config.py` et se changent par variable d'environnement (`NEUROLEX_TOP_K=8`, `NEUROLEX_LLM=qwen2.5:3b`, etc.).

## Installation

Testé sur Ubuntu avec Python 3.12 et 3.13, sans GPU, et sous Windows (PowerShell). Il faut environ 9 Go sur le disque : 2 Go pour l'environnement Python (dont 780 Mo pour PyTorch CPU), 4,7 Go pour le LLM, 1,1 Go pour le modèle d'embedding, 450 Mo pour le reranker, 250 Mo pour le corpus et la base. Le LLM occupe environ 5,5 Go de RAM pendant les réponses : il faut au moins 8 Go de RAM, 16 Go conseillés.

1. Récupérer le projet et créer l'environnement virtuel.

   ```bash
   git clone https://github.com/Badiane95/neurolex-rag.git
   cd neurolex-rag
   python3 -m venv .venv
   source .venv/bin/activate        # Windows : .venv\Scripts\activate
   ```

2. Installer PyTorch en version CPU avant le reste. Sinon pip prend la version CUDA, soit plusieurs Go de paquets NVIDIA inutiles sans carte graphique.

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

3. Installer Ollama et télécharger le modèle.

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh     # Linux ; macOS et Windows : https://ollama.com/download
   ollama pull qwen2.5:7b
   ```

   Ollama tourne en service après l'installation. Sinon, le lancer avec `ollama serve`.

4. Constituer le corpus (voir [Reconstituer le corpus](#reconstituer-le-corpus) pour les deux façons de faire).

   ```bash
   python scripts/constituer_corpus.py
   ```

5. Indexer le corpus : parsing, découpage, vectorisation, enregistrement dans Chroma. Environ 15 minutes sur 4 cœurs (2 minutes de parsing, 13 de vectorisation). Le modèle d'embedding se télécharge au premier lancement, le reranker à la première question.

   ```bash
   python src/indexation.py
   ```

   L'index est enregistré dans la collection `neurolex_e5base`. Une base créée avec l'ancienne configuration (collection `neurolex`, modèle e5-small, 384 dimensions) n'est ni lue ni effacée ; on peut y revenir avec `NEUROLEX_EMBEDDING=intfloat/multilingual-e5-small NEUROLEX_COLLECTION=neurolex`. Le modèle d'embedding est noté dans la collection à l'indexation : si la configuration en utilise un autre, l'API et l'interface affichent « la collection a été indexée avec X, mais la configuration utilise Y » au lieu d'une erreur de dimensions.

6. Lancer l'API dans un premier terminal. La documentation interactive est sur http://127.0.0.1:8000/docs.

   ```bash
   source .venv/bin/activate
   uvicorn api:app --app-dir src
   ```

7. Lancer l'interface dans un second terminal, depuis la racine du projet (pour que le thème de `.streamlit/config.toml` soit lu), puis ouvrir http://localhost:8501.

   ```bash
   source .venv/bin/activate
   streamlit run src/app.py
   ```

8. Facultatif : vérifier l'installation et mesurer la qualité.

   ```bash
   python -m pytest              # 84 tests, 3 secondes, sans modèle ni Ollama
   python src/evaluer_rag.py --repetitions 3                                 # validation -> data/processed/evaluation_rag.md
   python src/evaluer_rag.py --questions data/questions_test.json --repetitions 3   # jeu de test
   ```

Cette procédure a été suivie de bout en bout dans un clone neuf, avec le corpus déjà téléchargé, car le réseau de la machine de test bloquait les sites sources. Résultat : le corpus entier indexé et une réponse correcte et sourcée de l'API et de l'interface.

## Corpus

40 documents en 4 formats, 35 en français et 5 en anglais. `data/sources.json` donne pour chacun le titre, l'URL, la langue, la licence, la date de collecte et le statut.

| Format | Documents | Origine |
|---|---|---|
| PDF | 17 | EUR-Lex et Commission européenne (règlement consolidé au 27/07/2026, règlement omnibus 2026, rapport de l'article 112), CNIL et LINC, Conseil d'État, Assemblée nationale, OPECST, Sénat, CSPLA, rapport Villani, UNESCO, Conseil de l'Europe, arXiv |
| HTML | 11 | CNIL (6 pages), Commission européenne (4), Conseil d'État (1) |
| DOCX | 5 | Convertis depuis des PDF officiels (Commission, Sénat, CNIL), car les sites publics ne diffusent presque pas de Word |
| TXT | 7 | 4 articles Wikipédia via l'API officielle (paramètre `explaintext`), 3 exports texte de pages CNIL et Commission |

Choix faits pendant la collecte :

- Le sujet est juridique et bien délimité. Les sources officielles en français sont nombreuses et les réponses sont vérifiables : dates, montants, numéros d'articles.
- Seules des sources institutionnelles ou académiques en accès libre ont été retenues. Les licences marquées « à vérifier » dans `sources.json` sont à contrôler sur la page d'origine.
- Le règlement sur l'IA n'existe qu'en une version, la consolidée de 2026 en français, pour ne pas remplir le Top-K de passages en double. Pour la même raison, on a écarté les versions anglaises du règlement, les copies DOCX d'une recommandation CNIL déjà présente en PDF, les traductions anglaises des fiches CNIL et les pages de catalogue sans contenu.
- Les DOCX convertis sont signalés par `"converti": true` dans `sources.json`.
- Le corpus est bilingue, donc le modèle d'embedding doit être multilingue.
- Le script de collecte échoue explicitement quand un titre Wikipédia n'existe pas, au lieu de prendre un article voisin. C'est ce repli qui avait introduit un mauvais article dans une première version du corpus (47 fichiers, dont un PDF mal étiqueté et des doublons), corrigée à 40 documents.

### Reconstituer le corpus

Les documents de `data/raw/` ne sont pas dans la branche `main` : ils appartiennent à leurs auteurs, et `.gitignore` les exclut. Deux façons de les obtenir :

1. Les télécharger avec le script, d'après `data/sources.json` :

   ```bash
   python scripts/constituer_corpus.py
   ```

   Les fichiers déjà présents ne sont pas retéléchargés. Les documents peuvent avoir changé en ligne depuis la collecte de novembre 2026. Six sources sur 46 bloquent les scripts ; le script affiche pour chacune l'URL et le nom de fichier attendu, si on veut les ajouter à la main depuis un navigateur. Sans elles, le corpus compte 40 documents.

   | Source bloquée | Cause | URL |
   |---|---|---|
   | `coe_rapport_explicatif_convention_2024` | erreur 403 | https://rm.coe.int/1680afae68 |
   | `viepublique_fiche_ria` | page presque vide (redirection JavaScript ou protection anti-robot) | https://www.vie-publique.fr/node/292157 |
   | `gouv_25_recommandations_ia` | erreur 403 | https://www.info.gouv.fr/actualite/25-recommandations-pour-lia-en-france |
   | `mesr_strategie_nationale_ia` | erreur 403 | https://www.enseignementsup-recherche.gouv.fr/cid136649/la-strategie-nationale-de-recherche-en-intelligence-artificielle.html |
   | `coe_page_cai_convention` | erreur 403 | https://www.coe.int/fr/web/artificial-intelligence/cai |
   | `consilium_politique_ia` | erreur 403 | https://www.consilium.europa.eu/fr/policies/artificial-intelligence/ |

2. Récupérer le corpus complet (les 40 documents collectés en novembre 2026) depuis le tag `corpus-brut-2026-11` :

   ```bash
   git fetch origin tag corpus-brut-2026-11
   git checkout corpus-brut-2026-11 -- data/raw
   git restore --staged data/raw
   ```

   La deuxième commande copie les 40 fichiers dans `data/raw/` et les ajoute à l'index Git ; la troisième les retire de l'index pour qu'ils ne soient pas committés dans `main` (`git status` ne les montre plus, car `data/raw/` est dans `.gitignore`). Les 6 sources bloquées n'y sont pas non plus : elles n'ont jamais pu être collectées.

   Ce tag a été créé à partir d'une collecte faite à une autre date que la copie utilisée pour les évaluations, et les pages web changent. 9 documents ont un texte un peu différent : 4 pages Wikipédia, 4 pages de la Commission européenne (dont la FAQ du service AI Act) et la fiche `ce_fiche_ai_act_en.pdf`. Le découpage donne 11 371 passages au lieu de 11 374. Les autres documents, dont le règlement, les textes de la CNIL et les rapports, donnent exactement le même texte. Les scores peuvent donc varier légèrement par rapport à ceux du README.

## Parsing

`src/parsing.py` lit tout `data/raw/`, extrait et nettoie le texte, et écrit `data/processed/corpus.jsonl` (une ligne par page de PDF ou de DOCX, une ligne par document HTML ou TXT) et `rapport_parsing.json`.

| Format | Outil retenu | Pourquoi |
|---|---|---|
| PDF | pdfplumber | Lecture page par page : le numéro de page est gardé pour citer la source. L'ordre de lecture est mieux respecté qu'avec PyPDF sur les rapports officiels. |
| HTML | trafilatura, BeautifulSoup en secours | trafilatura isole le contenu principal et écarte menus et pieds de page sans sélecteur propre à chaque site. BeautifulSoup prend le relais si moins de 300 caractères sont extraits. |
| DOCX | python-docx (lecture du XML) | Les sauts de page sont détectés, donc un DOCX converti depuis un PDF garde sa pagination. Les tableaux sont lus ligne par ligne. |
| TXT | lecture directe | Encodage détecté (UTF-8, puis cp1252, puis latin-1). Les titres Wikipédia `== Titre ==` sont simplifiés. |

Le nettoyage (module `re`) normalise l'Unicode (NFC, ligatures, espaces insécables, apostrophes), retire les en-têtes et pieds de page répétés sur plus de la moitié des pages et les numéros de page isolés, recolle les mots coupés en fin de ligne et les lignes coupées au milieu d'une phrase (sans toucher aux listes), et supprime les espaces en trop et les points de suite des sommaires.

Sur les PDF en deux colonnes, pdfplumber lit chaque ligne sur toute la largeur et mélange les colonnes. Les textes juridiques et les rapports du corpus sont presque tous en une colonne.

## Découpage et vectorisation

Deux stratégies sont codées sans bibliothèque externe dans `src/chunking.py` :

- `fixe` : des fenêtres de N caractères. Elle sert de référence et coupe au milieu des mots.
- `recursif` (retenue) : on coupe d'abord sur les sauts de ligne, puis sur les fins de phrase, les virgules et les espaces, et on regroupe les morceaux jusqu'à la taille voulue. Le chevauchement reprend les dernières phrases entières du passage précédent, sans jamais dépasser la taille.

Réglage retenu : 600 caractères avec 100 de chevauchement (environ 150 tokens), choisi par la comparaison et l'évaluation décrites dans [Résultats](#résultats). Chaque passage garde son fichier, sa page et son format. Les passages de moins de 50 caractères (restes de mise en page) sont écartés.

Un passage nomme rarement son document. Aucun passage du rapport Villani ne contient le mot « Villani », et la question sur ce rapport ne le trouvait qu'au 13e rang. Le texte vectorisé (et indexé par BM25) est donc `titre du document + passage`. Le passage seul sert à l'affichage et au prompt.

Modèle d'embedding : `intfloat/multilingual-e5-base` (depuis décembre 2026 ; avant : `multilingual-e5-small`). Les trois modèles multilingues ont été indexés chacun dans sa propre collection Chroma et évalués avec le même générateur (qwen2.5:7b, 3 exécutions) :

| Modèle | Dimensions | Taille | Indexation (4 cœurs) | Rang du bon passage de Q4 (vecteurs) | Validation | Pour | Contre |
|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | 23 M paramètres | – | – | non évalué | Très rapide | Entraîné sur l'anglais, alors que le corpus est surtout en français |
| multilingual-e5-small | 384 | 118 M | environ 6 min (portable) | 218 | 9/11 ×3 | Rapide, 470 Mo | Ne relie pas « depuis quand s'appliquent les interdictions » au passage du rapport de la Commission qui donne la date (Q4) |
| multilingual-e5-base (retenu) | 768 | 278 M | 15,5 min | 14 | 10/11 ×3 | Mêmes préfixes `query:`/`passage:` que e5-small ; Q4 passe ; base +63 Mo seulement | 1,1 Go à télécharger, indexation 3 fois plus longue que e5-small |
| bge-m3 | 1024 | 568 M | 52 min | 2 | 9/11 ×3 | Meilleurs rangs en recherche seule | Indexation 3,4 fois plus longue que e5-base pour un score plus bas (Q2 change de réponse) ; plus de 2 Go à télécharger |

Avec e5-base, les 19 questions (validation et test) ont l'information attendue et un passage d'un document attendu dans le contexte. Le détail est dans `data/journal_ameliorations.md`.

Les vecteurs sont normalisés, donc le produit scalaire est égal à la similarité cosinus. Les préfixes `query:` et `passage:` attendus par les modèles e5 sont ajoutés dans `src/embeddings.py`. La comparaison des tailles de passages est dans [Résultats](#résultats).

## Base vectorielle et API

Base : Chroma en mode persistant (`data/chroma/`). Chaque passage a un identifiant stable `doc_id::p<page>::c<n>`, donc réindexer remplace les passages au lieu de les dupliquer.

| Base | Pour | Contre |
|---|---|---|
| Chroma (retenue) | `pip install` et rien d'autre, aucun serveur, stocke vecteurs, texte et métadonnées, filtres `where` (par format, par document) | Moins performante au-delà de plusieurs millions de vecteurs, loin de nos 11 374 passages |
| FAISS | Très rapide | Ne stocke que les vecteurs : texte et métadonnées à gérer à part |
| Qdrant | Complet, filtres riches | Un serveur à lancer (Docker) |
| pgvector | SQL et vecteurs dans la même base | Demande PostgreSQL |

API : FastAPI servi par Uvicorn (`src/api.py`).

| Route | Rôle |
|---|---|
| `GET /` | État : nombre de passages, modèles, Ollama joignable ou non, modèle installé ou non |
| `POST /index` | `{"dossier": "data/raw"}` : parsing, découpage, vectorisation, enregistrement ; renvoie le nombre de passages indexés |
| `GET /stats` | Passages par format et par document |
| `POST /search` | `{"question": "...", "k": 5}` : les K meilleurs passages avec fichier, page et score, sans LLM ; filtre optionnel `format` |
| `POST /chat` | Réponse du LLM et sources ; erreur 503 si Ollama ne répond pas |

## Recherche et génération

La recherche est hybride (`src/hybride.py`). BM25 (`rank_bm25`) classe les passages sur les mots exacts de la question, Chroma sur le sens. On prend les 30 premiers de chaque méthode et on les fusionne par Reciprocal Rank Fusion : `score = Σ 1 / (60 + rang)`. RRF ne compare que des rangs, donc on n'a pas besoin de rendre comparables un score BM25 et une similarité cosinus. L'index BM25 est construit en mémoire depuis Chroma à la première question. `NEUROLEX_HYBRIDE=0` revient aux vecteurs seuls.

| Méthode | Pour | Contre |
|---|---|---|
| Vecteurs seuls | Trouve les reformulations et les synonymes, relie une question en français à un passage en anglais, un seul index | Dilue les termes rares : noms propres (« Villani »), numéros d'articles, références (« 2026/1744 ») |
| Hybride BM25 + vecteurs (retenue) | Rattrape les mots exacts ; RRF fusionne deux classements sans calibrer les scores ; `rank_bm25` est en Python pur | Index BM25 en mémoire à reconstruire après chaque indexation (quelques secondes) ; BM25 ne relie pas le français et l'anglais ; le score affiché n'est plus une similarité |

Depuis décembre 2026, deux étapes complètent la recherche hybride (réglages par défaut dans `src/config.py`) :

- On prend 50 candidats par méthode au lieu de 30. Un reranker cross-encoder multilingue (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, `src/reranker.py`) relit les 30 premiers passages de la fusion avec la question. Son classement devient un troisième classement de la fusion RRF, à côté de BM25 et des vecteurs, au lieu de remplacer les deux autres.
- Les 2 meilleurs passages sont complétés par le passage qui les précède et celui qui les suit dans le même document (le chevauchement est retiré). Si un voisin est sur une autre page, la source indique la plage (« p. 98-99 ») pour que la citation reste exacte. Une liste coupée entre deux passages, comme les sept principes du Conseil d'État (Q8), arrive alors entière. Limiter cet ajout aux 2 premiers passages garde le contexte autour de 3 700 caractères (5 900 si on complète les 5) et le temps de réponse sous 12 s.

| Reranker | Pour | Contre |
|---|---|---|
| Aucun (fusion BM25 + vecteurs seule) | Rien à charger | Q3 : le passage de l'amende est 1er en vecteurs mais 35e en BM25, donc hors du Top-5 |
| mMiniLM L12 en remplacement de la fusion | Remonte Q3 | Fait perdre Q5 : le reranker seul se trompe sur les questions où BM25 avait raison |
| mMiniLM L12 en 3e classement de la fusion (retenu) | Garde les points forts de BM25 et des vecteurs ; 450 Mo, quelques secondes par question sur CPU | Un modèle de plus à télécharger ; la première question est plus lente (chargement) |
| bge-reranker-v2-m3 | Plus précis en principe | Environ 95 s par question sur CPU, et perd aussi Q5 : écarté |

Génération (`src/rag.py`) : les 5 passages trouvés sont numérotés `[1]` à `[5]`, avec leur titre, leur fichier et leur page, et placés dans le prompt. Le prompt système demande de répondre uniquement à partir de ce contexte, de citer le numéro de la source après chaque information, de recopier les chiffres et les dates tels quels, et de répondre « Je ne sais pas : l'information n'est pas dans les documents du corpus. » quand la réponse n'y est pas. Depuis décembre 2026, il demande aussi de répondre exactement à la question posée (un lieu pour « où », une date pour « quand ») et, si des passages se contredisent, de privilégier les sources officielles plutôt que Wikipédia. Il contient un exemple de réponse bien formatée. La température est de 0,1. Si la réponse ne cite aucun passage, elle est redemandée une fois au modèle avec une consigne de citation.

Une réponse sans citation valide, ou faite seulement de numéros entre crochets, est remplacée par « Je ne sais pas ». Une affirmation sans source n'est donc jamais affichée. La réponse d'origine reste disponible dans le champ `reponse_brute`.

Les modèles ont été comparés avec la même recherche (e5-base), 3 exécutions chacun. Les modèles de 8 à 14B n'ont d'abord été essayés que sur les 6 questions fragiles (validation Q2, Q3, Q4, Q9 ; test Q3, Q5). Temps mesurés sur un serveur à 4 cœurs sans GPU.

| LLM | Questions fragiles | Temps par question | RAM | Pour | Contre |
|---|---|---|---|---|---|
| qwen2.5:3b (ancien) | – (validation complète 7/11) | 8 à 10 s | 2 Go | 1,9 Go, rapide | Recopie mal les noms (« Aion » pour « Aghion »), oublie la moitié d'un montant, répond « Je ne sais pas » quand le contexte s'allonge |
| qwen2.5:7b (retenu) | 5/6 (Q3 rate) | 10 à 13 s | 5,5 Go | Validation 10/11 et test 10/10 sur 3 exécutions ; proche du budget de 12 s de la démo | Q3 : cite le communiqué au lieu du règlement (voir [Limites](#limites)) |
| qwen2.5:14b | 5/6 (test Q5 rate) | 25 s | 11,3 Go | Corrige Q3 | Donne « article 56 » au lieu de 53 au test, deux fois plus lent |
| gemma2:9b | 5/6 (Q3 rate) | 10 s | 12,2 Go | Même qualité que le 7B ailleurs | Même erreur que le 7B sur Q3, deux fois plus de RAM |
| mistral-nemo (12B) | 5/6 (test Q5 rate) | 8 à 10,5 s | 8,9 Go | Corrige Q3 | Répond « Je ne sais pas » à la question 5 du test alors que la réponse est dans le contexte |
| llama3.1:8b | Q3 réussie 1 fois sur 3 | 10 à 16 s | 6,6 Go | Corrige Q3 parfois | Instable sur Q3, 16 s par question au test |

## Interface web

`src/app.py` (Streamlit) a deux onglets, Chat et Analyse du corpus. Le chat appelle l'API avec httpx et n'importe pas `rag.py`. Le modèle et la base restent chargés dans un seul processus, et on pourrait changer d'interface sans toucher au RAG.

- L'historique est gardé dans `st.session_state`. Les numéros `[1]`, `[2]`… sont mis en couleur dans la réponse.
- Sous chaque réponse, un bloc dépliable donne pour chaque passage son titre, son fichier, sa page, son format, son score et un extrait. Les passages cités viennent en premier, avec un badge « cité dans la réponse ».
- Pendant l'attente, un spinner affiche le temps écoulé. Le délai d'attente httpx est de 300 s et la durée de la réponse s'affiche en dessous.
- Si l'API est arrêtée, un message donne la commande `uvicorn` à lancer. Si Ollama est arrêté (erreur 503), le message reprend la cause renvoyée par l'API.
- La barre latérale montre l'état du service, le nombre de passages indexés, le réglage de K, un filtre par format et 4 questions d'exemple tirées de `data/questions_validation.json`.
- Le thème (`.streamlit/config.toml`) utilise des polices système : la page ne télécharge rien.

| Outil | Pour | Contre |
|---|---|---|
| Streamlit (retenu) | Tout en Python, composants de chat prêts (`st.chat_message`, `st.chat_input`), blocs dépliables, onglets, thème par fichier de configuration | Tout le script est réexécuté à chaque clic, l'état passe par `st.session_state` ; mise en page peu personnalisable |
| Gradio | `gr.ChatInterface` donne un chat en quelques lignes, partage par lien | Pensé pour montrer un modèle (entrée, sortie) : afficher des sources détaillées sous chaque réponse oblige à sortir du composant standard |
| HTML/JS (fetch sur l'API) | Contrôle total de l'apparence, affichage mot à mot facile | Une deuxième langue et beaucoup plus de code (historique, état, erreurs) ; CORS à ouvrir dans FastAPI |

## Analyse du corpus

`src/analyse.py` fait les calculs (pandas) à partir de `data/sources.json`, de la base Chroma et des deux évaluations : `data/evaluation_avant.json` (la première) et `data/processed/evaluation_rag.json` (la dernière sortie de `evaluer_rag.py`). `python src/analyse.py` affiche les chiffres en console. L'onglet Analyse du corpus de l'interface les met en cache (`st.cache_data`) et les trace avec Plotly.

![Onglet Analyse du corpus](docs/img/onglet_analyse.png)

Ce que montrent les graphiques :

- Le PDF représente 17 documents sur 40 (43 %) mais 9 479 passages sur 11 374 (83 %). Les 11 pages HTML ne donnent que 266 passages (2 %).
- Trois rapports fournissent 54 % des passages : Conseil d'État 2022 (2 438), OPECST 2024 (2 245) et Villani (1 497). Le règlement sur l'IA en compte 970 : dans un texte aussi long, le passage de l'amende (Q3) n'arrivait dans le Top-5 qu'avec le reranker.
- Les passages font 472 caractères en médiane, pour une cible de 600. 90 % font moins de 579 caractères et 13 % moins de 300 (fins de section, pages HTML courtes).
- 98 % des passages sont en français, avec 5 documents anglais sur 40.
- Les mots les plus fréquents, hors mots vides, sont « données » (4 268 occurrences), « systèmes » (3 956), « droit », « intelligence » et « modèles ». Les gros rapports pèsent lourd dans ces comptes : « algorithmes » (1 064) n'apparaît que dans 16 documents. Les pluriels simples sont regroupés avec le singulier. Le chevauchement compte certains mots deux fois, de la même façon pour tous.
- Thématiques par document (7 thématiques définies dans `analyse.py` avec des mots-clés en français et en anglais, comptés pour 1 000 mots de chaque document) : sur l'ensemble du corpus, la gouvernance (2,6 occurrences pour 1 000 mots) et l'éthique (2,2) dominent, et les sanctions sont le thème le plus rare (0,7). Chaque document spécialisé a un profil net (27,9 pour les données personnelles dans l'article Wikipédia sur le RGPD, 11,2 pour l'éthique dans la recommandation de l'UNESCO, 10,3 pour la propriété intellectuelle dans le rapport du Sénat sur la création), alors que les rapports généraux parlent de tout un peu (Villani 4,0, Conseil d'État 6,5) et que les pages très courtes donnent des valeurs instables (98 mots pour une page CNIL, d'où le nombre de mots affiché au survol).
- L'avant-dernier graphique compare, question par question, la première évaluation et la dernière. Le dernier compare les scores de départ et finaux de décembre 2026, sur la validation et sur le test (3 exécutions chacun).

Chaque format garde la même couleur dans tous les graphiques. La palette a été vérifiée pour les daltoniens avec un script de validation (écart minimal de 9,1 entre couleurs voisines en protanopie). Les parts du camembert portent leur nom et leur pourcentage, et les cases de l'évaluation portent ✓ ou ✗, pour ne pas dépendre de la couleur seule.

| Bibliothèque | Pour | Contre |
|---|---|---|
| Plotly (retenu pour l'interface) | Graphiques interactifs : au survol, titre du document, nombre de documents par mot, réponse obtenue ; intégré par `st.plotly_chart` | Une dépendance de plus, rendu en JavaScript, export d'image moins direct |
| Matplotlib (gardé pour `docs/img/comparaison_chunking.png`) | Référence en Python, export PNG simple pour le README | Images fixes : pas de survol, il faut écrire les valeurs sur le graphique |

## Résultats

### Amélioration de décembre 2026 : avant / après

Objectif : monter le score de validation de façon stable (3 exécutions de suite) sans règle ni réponse codée pour une question précise, et sans faire baisser un jeu de test de 10 autres questions (`data/questions_test.json`), écrit à part et jamais utilisé pour régler le système. Chaque piste a été mesurée sur 3 exécutions de chaque jeu ; elle n'a été gardée que si la validation montait sans que le test baisse. Les 14 pistes essayées, avec leurs scores et leurs temps, sont dans `data/journal_ameliorations.md`.

| | Départ (qwen2.5:3b, e5-small, hybride 30 candidats) | Configuration retenue |
|---|---|---|
| Validation (11 questions, dont 1 hors corpus) | 8, 7, 8 | 10, 10, 10 |
| Test (10 questions) | 8, 8, 8 | 10, 10, 10 |
| Temps moyen par question (4 cœurs, sans GPU) | 5,8 s | 10,3 s en validation, 12,7 s en test |

![Avant / après](docs/img/evaluation_avant_apres.png)

Ce qui a compté, dans l'ordre des gains :

1. Le modèle d'embedding `multilingual-e5-base` : le passage qui donne la date des interdictions (Q4) passe du 218e au 14e rang en recherche vectorielle. Avec lui, les 19 questions ont l'information et un bon document dans le contexte.
2. Le reranker en 3e classement de la fusion et 50 candidats : le passage de l'amende (Q3) entre dans le Top-5, même si le 7B le reprend mal (voir [Limites](#limites)).
3. Les passages voisins des 2 premiers passages : la liste des 7 principes de Q8 arrive entière.
4. qwen2.5:7b au lieu de qwen2.5:3b : noms recopiés exactement (« Aghion »), montants complets, et une seule relance quand la réponse ne cite rien.
5. Deux règles générales du prompt : répondre exactement à la question (« où » appelle un lieu : Q9) et préférer les sources officielles à Wikipédia en cas de contradiction (Q2 : « quatre niveaux » au lieu des « cinq catégories » de l'article Wikipédia).

Pistes essayées et écartées : température 0 et graine fixe (aucun gain), vérification automatique des citations (aucun effet), bge-m3 (9/11), règle « texte juridique avant communiqué » et tri des passages par type de source (aucun effet sur Q3), qwen2.5:14b, gemma2:9b, mistral-nemo et llama3.1:8b (voir [Recherche et génération](#recherche-et-génération)). Deux corrections du barème ont été faites, chacune après preuve dans les documents et accord, en commit séparé : un document attendu ajouté pour Q6 de la validation, deux motifs du jeu de test (Q2 et Q5) précisés lors de sa validation.

Pour refaire l'évaluation finale :

```bash
python src/evaluer_rag.py --repetitions 3
python src/evaluer_rag.py --questions data/questions_test.json --repetitions 3
python src/graphique_evaluation.py     # après avoir copié les deux JSON en data/evaluation_finale.json et data/evaluation_test_finale.json
```

### Évaluation de bout en bout (avant décembre 2026)

`python src/evaluer_rag.py` pose les 11 questions de `data/questions_validation.json` (version lisible : `data/questions_validation.md`). Une réponse est correcte si elle contient l'information attendue (tous les motifs regex de la question) et cite au moins un des documents attendus. La question 11 est hors corpus et la réponse attendue est « Je ne sais pas ». Chaque échec est classé : échec de recherche si l'information n'est pas dans les 5 passages, échec de génération si elle y est mais que la réponse est fausse ou non sourcée.

| Q | Question | Première évaluation | Novembre 2026 | Ce qui a changé |
|---|---|---|---|---|
| 1 | Entrée en vigueur du règlement | ✓ 1er août 2024 | ✓ | |
| 2 | Niveaux de risque | ✗ « cinq niveaux » (a lu le « point 5 b) » d'un passage) | ✗ génération | « quatre niveaux », mais attribué au règlement lui-même plutôt qu'à la CNIL ou au rapport de l'article 112, pourtant dans les passages |
| 3 | Amende maximale | ✗ « 7 % » seul, sans source | ✗ recherche | Passage hors du Top-5 ; en décembre, le reranker le fait entrer, mais le 7B cite le communiqué (voir [Limites](#limites)) |
| 4 | Date des interdictions de l'article 5 | ✗ contresens | ✓ ou ✗ selon l'exécution | « 2 février 2025 » est bien donné ; une fois sur deux, la source citée n'est pas un document attendu |
| 5 | Règlement modificatif de 2026 | ✗ réponse vide « [1] » | ✓ règlement (UE) 2026/1744 du 8 juillet 2026 | Passages de 600 caractères : l'en-tête du règlement arrive 1er en BM25 |
| 6 | Contributions à la consultation CNIL | ✓ 43 | ✓ | |
| 7 | Adoption de la Recommandation UNESCO | ✓ 23 novembre 2021 | ✓ | |
| 8 | Principes du Conseil d'État | ✗ 6 principes sur 7, sans source | ✗ recherche : 6 principes sur 7, sourcés | La liste est coupée entre deux passages ; réglé en décembre par les passages voisins |
| 9 | Lieu de signature de la Convention-cadre | ✗ « adoptée le 17 mai 2024 » | ✓ Vilnius, sourcé | |
| 10 | Secteurs du rapport Villani | ✗ « Je ne sais pas » (rapport au 13e rang) | ✓ santé, écologie, transports-mobilités, défense-sécurité | Titre dans le texte vectorisé et BM25 |
| 11 | Tour de France 2024 (hors corpus) | autre question à l'époque | ✓ « Je ne sais pas » | |
| | Total | 3/10 | 7/10 (6/10 quand Q4 échoue) | |

« Première évaluation » : recherche vectorielle seule, passages de 600 caractères, règlement sur l'IA absent du corpus à cause d'un PDF mal étiqueté, pas de règle contre les réponses sans source. « Novembre 2026 » : corpus corrigé, titre dans le texte vectorisé, recherche hybride, découpage récursif corrigé (passages de 600 caractères au plus), règle anti-réponse non sourcée. Les deux colonnes sont notées avec le même barème. Deux corrections du barème ont été faites après lecture des sources et valent pour les deux colonnes : le rapport de l'article 112 (p. 3) est accepté pour Q2, et Q10 attend « écologie », le mot du rapport Villani, au lieu d'« environnement ».

Le LLM ne donne pas toujours la même réponse, même à température 0,1. Sur 6 exécutions de la configuration de novembre, le score a été 6, 7, 7, 6, 6 et 7 sur 10. Seule Q4 change d'une fois à l'autre. Avec l'ancienne configuration (passages de 1 000 caractères), il était de 5, 5, 5, 6, 6 et 5.

### Comparaison des découpages

`python src/comparer_chunking.py` découpe et vectorise le corpus pour chaque configuration, pose les 10 questions en recherche vectorielle seule puis hybride, et mesure sans LLM :

- doc@5 : un document attendu est parmi les 5 passages ;
- réponse@5 : les 5 passages contiennent la réponse (motifs regex de la question) ;
- MRR réponse : moyenne de 1/r, où r est le nombre de passages à lire dans l'ordre pour réunir toute la réponse.

Le bon document ne suffit pas : un rapport de 300 pages peut être retrouvé par un passage qui ne contient pas la réponse. `python src/graphique_chunking.py` trace le graphique.

| Configuration | Passages | Longueur moyenne | Coupés en milieu de phrase | Vecteurs doc@5 | Vecteurs réponse@5 | Vecteurs MRR | Hybride doc@5 | Hybride réponse@5 | Hybride MRR |
|---|---|---|---|---|---|---|---|---|---|
| recursif:300:50 | 22 506 | 226 | 31,4 % | 0,90 | 0,60 | 0,40 | 1,00 | 0,60 | 0,40 |
| recursif:600:100 (retenue) | 11 374 | 447 | 13,2 % | 1,00 | 0,60 | 0,50 | 1,00 | 0,80 | 0,62 |
| recursif:1000:150 | 6 914 | 737 | 15,2 % | 1,00 | 0,70 | 0,45 | 1,00 | 0,80 | 0,53 |
| fixe:600:100 | 10 478 | 559 | 88,4 % | 0,90 | 0,60 | 0,42 | 1,00 | 0,80 | 0,61 |

![Comparaison des découpages](docs/img/comparaison_chunking.png)

La recherche hybride trouve la réponse plus souvent que les vecteurs seuls, sauf avec les passages de 300 caractères. Elle rattrape surtout les termes exacts : le rapport Villani (Q10) et la liste du Conseil d'État (Q8). Les passages de 300 caractères coupent les listes et les phrases et donnent les plus mauvais scores. Trois configurations font jeu égal à 0,80 en hybride. Le découpage fixe coupe 88 % des passages au milieu d'une phrase, ce qui gêne la lecture par le LLM. Entre 600 et 1 000 caractères, le détail par question départage : 600 trouve Q5 au premier rang mais perd Q8, dont la liste de 7 principes ne tient plus dans le Top-5 ; 1 000 fait l'inverse. `recursif:600:100` est retenue : elle a le meilleur MRR (0,62), et l'évaluation complète avec le LLM lui donne 6 ou 7/10, contre 5 ou 6/10 pour `recursif:1000:150`, avec des réponses un peu plus rapides (prompt plus court). Sur 10 questions, un écart de 0,10 représente une seule question : ces chiffres orientent le choix sans le démontrer.

## Tests

```bash
python -m pytest
```

84 tests dans `tests/`, en 3 secondes, sans télécharger de modèle ni appeler Ollama. Un faux modèle d'embedding (sac de mots haché), un faux reranker et un faux LLM remplacent les vrais par `monkeypatch`, et la base Chroma est créée dans un dossier temporaire. `conftest.py` désactive par défaut le reranker, les passages voisins et la relance, que chaque test active quand il les vérifie.

| Fichier | Ce qui est vérifié |
|---|---|
| `test_chunking.py` | Taille maximale des passages, chevauchement, pas de mot coupé, métadonnées, titre dans le texte vectorisé |
| `test_parsing.py` | Un mini PDF (2 pages), HTML, DOCX (saut de page et tableau) et TXT (cp1252) générés pendant le test ; nettoyage du texte |
| `test_hybride.py` | Tokenisation et racinisation, BM25 sur un mot exact, fusion RRF avec et sans poids, filtre par format, reranker seul et en fusion, passages voisins (chevauchement retiré, seulement pour les 2 premiers) |
| `test_rag.py` | Sources citées, règle « Je ne sais pas » (sans citation, citation seule, numéro inexistant), base vide, prompt numéroté, relance si aucune citation, vérification des citations, ordre des passages par type de source, options Ollama (graine) |
| `test_evaluer_rag.py` | Nom des fichiers de sortie, filtre `--ids`, résumé de plusieurs exécutions |
| `test_interface.py` | Contraste des deux thèmes, pastilles de source, citations et échappement HTML des réponses, ordre des sources, réduction des animations, couleurs des graphiques |
| `test_api.py` | Routes `/index`, `/stats`, `/search`, `/chat`, erreurs 404, 422 et 503 |
| `test_analyse.py` | Calcul des thématiques pour 1 000 mots et tri des documents, lecture des évaluations à plusieurs exécutions, scores avant / après |

Le test de taille maximale a trouvé un vrai défaut : la reprise du chevauchement pouvait faire dépasser la taille cible (jusqu'à 1 130 caractères pour 1 000). Le découpage a été corrigé et le corpus réindexé.

## Limites

Temps de réponse. Sur la machine de test (serveur à 4 cœurs, sans GPU), une réponse prend 10 à 13 secondes avec qwen2.5:7b (10,3 s en moyenne sur la validation, 12,7 s sur le test, dont les questions appellent des réponses plus longues) : à la limite haute du budget de 10 à 12 s fixé pour la démo. La première question est plus lente (environ 30 s) : il faut charger le modèle d'embedding, le reranker et l'index BM25. Sur un portable moins puissant, il faut compter plus. Sur une machine avec moins de 8 Go de RAM, on peut revenir au 3B (`NEUROLEX_LLM=qwen2.5:3b`, 2 Go de RAM), au prix d'environ 3 questions de validation (7/11 au lieu de 10/11 avec la même recherche). L'interface affiche le temps écoulé pour que l'attente ne passe pas pour une panne.

Q3, échec de génération du 7B. Question : « Quel est le montant maximal de l'amende pour une pratique d'IA interdite ? ». Réponse attendue : 35 millions d'euros ou 7 % du chiffre d'affaires annuel mondial. La recherche fait son travail : le passage [2] du contexte est l'article 99, paragraphe 3, du règlement (page 116) : « Le non-respect de l'interdiction des pratiques en matière d'IA visées à l'article 5 fait l'objet d'amendes administratives pouvant aller jusqu'à 35 000 000 EUR ou, si l'auteur de l'infraction est une entreprise, jusqu'à 7 % de son chiffre d'affaires annuel mondial total ». Le passage [4] est le communiqué de la Commission : « Ces amendes pourraient aller jusqu'à 7 % du chiffre d'affaires annuel mondial pour les violations relatives aux applications d'IA interdites ». Sur les 3 exécutions, qwen2.5:7b répond « 7 % [...] [4] » : il suit le communiqué, dont la formulation est plus proche de la question, et oublie les 35 millions. Ce qui a été essayé sans succès : une règle de prompt « texte juridique avant communiqué » (aucun effet), placer les textes juridiques et rapports officiels en tête du contexte (`NEUROLEX_ORDRE_SOURCES=1`, aucun effet : le règlement était déjà en tête), et quatre autres modèles. Ceux qui corrigent Q3 (qwen2.5:14b, mistral-nemo, llama3.1:8b une fois sur trois) font tous perdre une question du jeu de test ou dépassent le budget de temps. Aucune règle propre à cette question n'a été ajoutée.

Q8 et la taille des passages. Le Conseil d'État énonce ses sept principes sous forme de liste, page 98 de son rapport. Avec des passages de 600 caractères, la liste est coupée en deux. Les passages voisins ajoutés aux 2 meilleurs passages règlent le cas, mais une liste plus longue que trois passages resterait coupée. Piste : découper sur la structure du document (titres, listes numérotées).

Réglages vérifiés sur peu de questions. Les choix de décembre 2026 (modèle d'embedding, reranker, voisins, LLM) ont été gardés seulement s'ils amélioraient la validation sans faire baisser un jeu de test de 10 autres questions, écrit à part et jamais utilisé pour régler le système. Le journal de chaque essai, avec ses scores et ses temps, est dans `data/journal_ameliorations.md`, et le diagnostic des échecs dans `data/diagnostic_echecs.md`.

Seulement 10 questions. Une question vaut 10 points de pourcentage, et le score varie déjà d'une question entre deux exécutions. Les comparaisons de ce README donnent donc une tendance. Pour départager deux réglages proches, il faudrait un jeu de 50 questions ou plus.

Corpus. 6 des 46 sources prévues n'ont pas pu être téléchargées par script (sites qui bloquent les robots). Les PDF en deux colonnes sont mal lus. Le corpus est figé à la date de collecte : le règlement consolidé est celui du 27 juillet 2026.

## Arborescence

```
neurolex-rag/
├── data/
│   ├── raw/{pdf,html,docx,txt}/   documents bruts (non versionnés, créés par constituer_corpus.py)
│   ├── processed/                 sorties du parsing, du découpage et des évaluations (non versionnées)
│   ├── chroma/                    base vectorielle (non versionnée)
│   ├── sources.json               liste des 46 sources : titre, URL, licence, statut
│   ├── questions_validation.json  10 questions + 1 hors corpus, avec motifs et documents attendus
│   ├── questions_validation.md    mêmes questions, version lisible
│   ├── questions_test.json        jeu de test : 10 autres questions, jamais utilisées pour régler le système
│   ├── types_sources.json         type de chaque document (texte juridique, rapport officiel, communiqué...)
│   ├── evaluation_avant.json      première évaluation (3/10)
│   ├── evaluation_depart.json     validation avant l'amélioration de décembre 2026 (3 exécutions)
│   ├── evaluation_finale.json     validation avec la configuration retenue (3 exécutions)
│   ├── evaluation_test_*.json     mêmes mesures sur le jeu de test
│   ├── journal_ameliorations.md   chaque piste essayée : scores, temps, gardée ou non
│   └── diagnostic_echecs.md       analyse des questions ratées (recherche ou génération)
├── docs/img/                      graphiques et captures du README
├── scripts/
│   └── constituer_corpus.py       téléchargement et conversion du corpus
├── src/
│   ├── config.py                  paramètres (modifiables par variables d'environnement)
│   ├── parsing.py                 extraction et nettoyage du texte
│   ├── chunking.py                découpage en passages
│   ├── embeddings.py              vectorisation
│   ├── comparer_chunking.py       comparaison des découpages
│   ├── graphique_chunking.py      graphique de la comparaison
│   ├── vectorstore.py             base Chroma
│   ├── indexation.py              chaîne complète d'indexation
│   ├── hybride.py                 recherche BM25 + vecteurs, fusion RRF, passages voisins
│   ├── reranker.py                reranker cross-encoder
│   ├── rag.py                     recherche, prompt, appel à Ollama
│   ├── evaluer_rag.py             évaluation (validation ou test, plusieurs exécutions)
│   ├── diagnostiquer.py           rang des bons passages dans chaque classement (vecteurs, BM25, RRF)
│   ├── graphique_evaluation.py    graphique avant / après
│   ├── api.py                     API FastAPI
│   ├── analyse.py                 statistiques du corpus et des évaluations
│   └── app.py                     interface Streamlit (chat et analyse)
├── tests/                         tests pytest
├── .streamlit/config.toml         thème de l'interface
└── requirements.txt
```
