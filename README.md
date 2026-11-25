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
    C --> D[embeddings.py<br>multilingual-e5-small]
    D --> E[(Chroma<br>data/chroma)]
    Q[Question] --> R[hybride.py<br>BM25 + vecteurs, fusion RRF]
    E --> R
    R --> G[rag.py<br>prompt avec 5 passages numérotés]
    G --> L[Ollama<br>qwen2.5:3b]
    L --> S[Réponse + sources<br>fichier et page]
    S --> API[api.py<br>FastAPI]
    API --> UI[app.py<br>Streamlit]
```

L'indexation (à gauche) se fait une fois, avec `python src/indexation.py` ou la route `POST /index`. À chaque question, l'API cherche les passages, construit le prompt et appelle Ollama. L'interface Streamlit ne parle qu'à l'API, en HTTP.

Tous les réglages sont dans `src/config.py` et se changent par variable d'environnement (`NEUROLEX_TOP_K=8`, `NEUROLEX_LLM=mistral`, etc.).

## Installation

Testé sur Ubuntu avec Python 3.12 et 3.13, sans GPU. Il faut environ 4,5 Go sur le disque : 2 Go pour l'environnement Python (dont 780 Mo pour PyTorch CPU), 1,9 Go pour le LLM, 470 Mo pour le modèle d'embedding, 150 Mo pour le corpus et la base.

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
   ollama pull qwen2.5:3b
   ```

   Ollama tourne en service après l'installation. Sinon, le lancer avec `ollama serve`.

4. Constituer le corpus. Les documents ne sont pas dans le dépôt : ils appartiennent à leurs auteurs. Le script les télécharge d'après `data/sources.json`.

   ```bash
   python scripts/constituer_corpus.py
   ```

   Les fichiers déjà présents ne sont pas retéléchargés. Six sources sur 46 bloquent les scripts (erreur 403 ou page vide). Le script affiche pour chacune l'URL et le nom de fichier attendu, si on veut les ajouter à la main. Sans elles, le corpus compte 40 documents.

5. Indexer le corpus : parsing, découpage, vectorisation, enregistrement dans Chroma. Environ 6 minutes sur un portable. Le modèle d'embedding se télécharge au premier lancement.

   ```bash
   python src/indexation.py
   ```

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
   python -m pytest              # 36 tests, 3 secondes, sans modèle ni Ollama
   python src/evaluer_rag.py     # 11 questions de validation -> data/processed/evaluation_rag.md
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

Modèle d'embedding : `intfloat/multilingual-e5-small`.

| Modèle | Dimensions | Taille | Pour | Contre |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | 23 M paramètres | Très rapide | Entraîné sur l'anglais, alors que le corpus est surtout en français |
| multilingual-e5-small (retenu) | 384 | 118 M | Multilingue, vectorise les 11 374 passages en quelques minutes sur CPU | Moins précis que les grands modèles |
| bge-m3 | 1024 | 568 M | Meilleure qualité | Environ 5 fois plus lent sans GPU ; utilisable avec `NEUROLEX_EMBEDDING=BAAI/bge-m3` |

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

Génération (`src/rag.py`) : les 5 passages trouvés sont numérotés `[1]` à `[5]`, avec leur titre, leur fichier et leur page, et placés dans le prompt. Le prompt système demande de répondre uniquement à partir de ce contexte, de citer le numéro de la source après chaque information, de recopier les chiffres et les dates tels quels, et de répondre « Je ne sais pas : l'information n'est pas dans les documents du corpus. » quand la réponse n'y est pas. Il contient un exemple de réponse bien formatée. La température est de 0,1.

Une réponse sans citation valide, ou faite seulement de numéros entre crochets, est remplacée par « Je ne sais pas ». Une affirmation sans source n'est donc jamais affichée. La réponse d'origine reste disponible dans le champ `reponse_brute`.

| LLM | Pour | Contre |
|---|---|---|
| qwen2.5:3b (retenu) | 1,9 Go, environ 2 Go de RAM, correct en français, suit bien le format demandé | Oublie parfois de citer ou ne reprend qu'une partie de l'information (voir [Limites](#limites)) |
| mistral (7B) | Plus gros, donc en principe plus fidèle au contexte (non évalué ici) | Environ 5 Go de RAM et plus lent sur CPU ; utilisable avec `NEUROLEX_LLM=mistral` |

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
- Trois rapports fournissent 54 % des passages : Conseil d'État 2022 (2 438), OPECST 2024 (2 245) et Villani (1 497). Le règlement sur l'IA en compte 970, et c'est dans ce long texte que se trouve l'échec de recherche de Q3.
- Les passages font 472 caractères en médiane, pour une cible de 600. 90 % font moins de 579 caractères et 13 % moins de 300 (fins de section, pages HTML courtes).
- 98 % des passages sont en français, avec 5 documents anglais sur 40.
- Les mots les plus fréquents, hors mots vides, sont « données » (4 268 occurrences), « systèmes » (3 956), « droit », « intelligence » et « modèles ». Les gros rapports pèsent lourd dans ces comptes : « algorithmes » (1 064) n'apparaît que dans 16 documents. Les pluriels simples sont regroupés avec le singulier. Le chevauchement compte certains mots deux fois, de la même façon pour tous.
- Thématiques par document (7 thématiques définies dans `analyse.py` avec des mots-clés en français et en anglais, comptés pour 1 000 mots de chaque document) : sur l'ensemble du corpus, la gouvernance (2,6 occurrences pour 1 000 mots) et l'éthique (2,2) dominent, et les sanctions sont le thème le plus rare (0,7). Chaque document spécialisé a un profil net (27,9 pour les données personnelles dans l'article Wikipédia sur le RGPD, 11,2 pour l'éthique dans la recommandation de l'UNESCO, 10,3 pour la propriété intellectuelle dans le rapport du Sénat sur la création), alors que les rapports généraux parlent de tout un peu (Villani 4,0, Conseil d'État 6,5) et que les pages très courtes donnent des valeurs instables (98 mots pour une page CNIL, d'où le nombre de mots affiché au survol).
- Le dernier graphique compare, question par question, la première évaluation et la dernière.

Chaque format garde la même couleur dans tous les graphiques. La palette a été vérifiée pour les daltoniens avec un script de validation (écart minimal de 9,1 entre couleurs voisines en protanopie). Les parts du camembert portent leur nom et leur pourcentage, et les cases de l'évaluation portent ✓ ou ✗, pour ne pas dépendre de la couleur seule.

| Bibliothèque | Pour | Contre |
|---|---|---|
| Plotly (retenu pour l'interface) | Graphiques interactifs : au survol, titre du document, nombre de documents par mot, réponse obtenue ; intégré par `st.plotly_chart` | Une dépendance de plus, rendu en JavaScript, export d'image moins direct |
| Matplotlib (gardé pour `docs/img/comparaison_chunking.png`) | Référence en Python, export PNG simple pour le README | Images fixes : pas de survol, il faut écrire les valeurs sur le graphique |

## Résultats

### Évaluation de bout en bout

`python src/evaluer_rag.py` pose les 11 questions de `data/questions_validation.json` (version lisible : `data/questions_validation.md`). Une réponse est correcte si elle contient l'information attendue (tous les motifs regex de la question) et cite au moins un des documents attendus. La question 11 est hors corpus et la réponse attendue est « Je ne sais pas ». Chaque échec est classé : échec de recherche si l'information n'est pas dans les 5 passages, échec de génération si elle y est mais que la réponse est fausse ou non sourcée.

| Q | Question | Première évaluation | Maintenant | Ce qui a changé |
|---|---|---|---|---|
| 1 | Entrée en vigueur du règlement | ✓ 1er août 2024 | ✓ | |
| 2 | Niveaux de risque | ✗ « cinq niveaux » (a lu le « point 5 b) » d'un passage) | ✗ génération | « quatre niveaux », mais attribué au règlement lui-même plutôt qu'à la CNIL ou au rapport de l'article 112, pourtant dans les passages |
| 3 | Amende maximale | ✗ « 7 % » seul, sans source | ✗ recherche | Voir [Limites](#limites) |
| 4 | Date des interdictions de l'article 5 | ✗ contresens | ✓ ou ✗ selon l'exécution | « 2 février 2025 » est bien donné ; une fois sur deux, la source citée n'est pas un document attendu |
| 5 | Règlement modificatif de 2026 | ✗ réponse vide « [1] » | ✓ règlement (UE) 2026/1744 du 8 juillet 2026 | Passages de 600 caractères : l'en-tête du règlement arrive 1er en BM25 |
| 6 | Contributions à la consultation CNIL | ✓ 43 | ✓ | |
| 7 | Adoption de la Recommandation UNESCO | ✓ 23 novembre 2021 | ✓ | |
| 8 | Principes du Conseil d'État | ✗ 6 principes sur 7, sans source | ✗ recherche : 6 principes sur 7, sourcés | La liste est coupée entre deux passages (voir [Limites](#limites)) |
| 9 | Lieu de signature de la Convention-cadre | ✗ « adoptée le 17 mai 2024 » | ✓ Vilnius, sourcé | |
| 10 | Secteurs du rapport Villani | ✗ « Je ne sais pas » (rapport au 13e rang) | ✓ santé, écologie, transports-mobilités, défense-sécurité | Titre dans le texte vectorisé et BM25 |
| 11 | Tour de France 2024 (hors corpus) | autre question à l'époque | ✓ « Je ne sais pas » | |
| | Total | 3/10 | 7/10 (6/10 quand Q4 échoue) | |

« Première évaluation » : recherche vectorielle seule, passages de 600 caractères, règlement sur l'IA absent du corpus à cause d'un PDF mal étiqueté, pas de règle contre les réponses sans source. « Maintenant » : corpus corrigé, titre dans le texte vectorisé, recherche hybride, découpage récursif corrigé (passages de 600 caractères au plus), règle anti-réponse non sourcée. Les deux colonnes sont notées avec le même barème. Deux corrections du barème ont été faites après lecture des sources et valent pour les deux colonnes : le rapport de l'article 112 (p. 3) est accepté pour Q2, et Q10 attend « écologie », le mot du rapport Villani, au lieu d'« environnement ».

Le LLM ne donne pas toujours la même réponse, même à température 0,1. Sur 6 exécutions de la configuration retenue, le score a été 6, 7, 7, 6, 6 et 7 sur 10. Seule Q4 change d'une fois à l'autre. Avec l'ancienne configuration (passages de 1 000 caractères), il était de 5, 5, 5, 6, 6 et 5.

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

36 tests dans `tests/`, en 3 secondes, sans télécharger de modèle ni appeler Ollama. Un faux modèle d'embedding (sac de mots haché) et un faux LLM remplacent les vrais par `monkeypatch`, et la base Chroma est créée dans un dossier temporaire.

| Fichier | Ce qui est vérifié |
|---|---|
| `test_chunking.py` | Taille maximale des passages, chevauchement, pas de mot coupé, métadonnées, titre dans le texte vectorisé |
| `test_parsing.py` | Un mini PDF (2 pages), HTML, DOCX (saut de page et tableau) et TXT (cp1252) générés pendant le test ; nettoyage du texte |
| `test_hybride.py` | Tokenisation, BM25 sur un mot exact, fusion RRF avec et sans poids, filtre par format |
| `test_rag.py` | Sources citées, règle « Je ne sais pas » (sans citation, citation seule, numéro inexistant), base vide, prompt numéroté |
| `test_api.py` | Routes `/index`, `/stats`, `/search`, `/chat`, erreurs 404, 422 et 503 |
| `test_analyse.py` | Calcul des thématiques pour 1 000 mots et tri des documents |

Le test de taille maximale a trouvé un vrai défaut : la reprise du chevauchement pouvait faire dépasser la taille cible (jusqu'à 1 130 caractères pour 1 000). Le découpage a été corrigé et le corpus réindexé.

## Limites

Temps de réponse. Sur un portable sans GPU, une réponse prend 70 à 85 secondes. La recherche n'en prend que 0,03 (8 secondes à la première question, le temps de charger le modèle d'embedding et l'index BM25) : presque tout le temps part dans la génération. Sur la machine de test, un serveur à 4 cœurs, la moyenne tombe à 5 secondes environ. L'interface affiche le temps écoulé pour que l'attente ne passe pas pour une panne.

Modèle de 3 milliards de paramètres. Deux des échecs restants viennent de lui. Pour Q2, la réponse est juste mais attribuée au mauvais document. Pour Q4, la date est juste mais la source citée change d'une exécution à l'autre. Un modèle de 7B (`NEUROLEX_LLM=mistral`) reste à essayer, avec un temps de réponse plus long.

Q8 et la taille des passages. Le Conseil d'État énonce ses sept principes sous forme de liste, page 98 de son rapport. Avec des passages de 600 caractères, la liste est coupée en deux : le passage retrouvé s'arrête après le sixième principe, et le septième (« autonomie stratégique ») ouvre le passage suivant, qui n'arrive pas dans le Top-5. Le modèle cite donc correctement six principes sur sept. Avec 1 000 caractères, la liste tenait dans un seul passage et Q8 réussissait, mais Q5 échouait (voir ci-dessous). C'est la limite de tout découpage de taille fixe : une liste ou un tableau plus long qu'un passage est toujours coupé. Pistes : découper sur la structure du document (titres, listes numérotées), ou ajouter au contexte le passage qui suit chaque passage trouvé.

Q3, dans le règlement sur l'IA (970 passages). Le passage de la page 116 (amende de 35 millions d'euros ou 7 % du chiffre d'affaires) arrive 1er côté vecteurs, mais 35e côté BM25. Comme il n'est pas dans les 30 candidats BM25, il ne reçoit que la moitié du score RRF et sort du Top-5. Avant le choix des passages de 600 caractères, plusieurs réglages ont été évalués avec des passages de 1 000 caractères, avec plusieurs exécutions chacun :

| Réglage | Scores sur 10 | Q3 et Q5 | Temps moyen par réponse (machine de test) |
|---|---|---|---|
| 1 000 caractères, 30 candidats, K = 5 (ancienne configuration) | 5, 5, 5, 6, 6, 5 | Non retrouvées | 6,6 s |
| 1 000 caractères, 50 candidats | 6, 6, 6, 5, 6, 6 | Q5 retrouvée, puis mal reprise par le LLM | comparable (K = 5) |
| 1 000 caractères, 100 candidats, poids BM25 0,5, K = 8 | 7, 6, 7, 7, 7, 6 | Toutes deux retrouvées, puis mal reprises | 12,9 s |
| 600 caractères, 30 candidats, K = 5 (retenue) | 6, 7, 7, 6, 6, 7 | Q5 corrigée, Q3 non retrouvée, Q8 perdue | 4,3 à 5,8 s |

Quand le passage de l'amende arrive dans le contexte (troisième ligne), le modèle 3B ne donne qu'une partie du montant (35 millions sans les 7 %, ou l'inverse). Les autres réglages se testent sans toucher au code, par exemple `NEUROLEX_HYBRIDE_CANDIDATS=100 NEUROLEX_BM25_POIDS=0.5 NEUROLEX_TOP_K=8`. Une piste non essayée : ajouter le titre de l'article de loi (« Article 99 - Sanctions ») au texte vectorisé de chaque passage du règlement, comme on l'a fait pour le titre du document.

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
│   └── evaluation_avant.json      première évaluation (3/10)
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
│   ├── hybride.py                 recherche BM25 + vecteurs, fusion RRF
│   ├── rag.py                     recherche, prompt, appel à Ollama
│   ├── evaluer_rag.py             évaluation sur les questions de validation
│   ├── api.py                     API FastAPI
│   ├── analyse.py                 statistiques du corpus et des évaluations
│   └── app.py                     interface Streamlit (chat et analyse)
├── tests/                         tests pytest
├── .streamlit/config.toml         thème de l'interface
└── requirements.txt
```
