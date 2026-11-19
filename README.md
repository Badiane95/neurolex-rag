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

Paramètres retenus : **1000 caractères, 150 de chevauchement** (environ 250 tokens), choisis par la comparaison ci-dessous (600/100 avant). Chaque passage garde son fichier, sa page et son format. Les passages de moins de 50 caractères (restes de mise en page) sont écartés.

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

Fonctionnement (`src/rag.py`) : la question est vectorisée, la recherche hybride (ci-dessous) renvoie les K = 5 meilleurs passages, ils sont numérotés `[1]`…`[5]` avec leur fichier et leur page et injectés dans le prompt. Le prompt système impose de répondre uniquement à partir du contexte, de répondre « Je ne sais pas : l'information n'est pas dans les documents du corpus. » sinon, de citer les numéros de sources et de recopier exactement chiffres et dates. Un exemple de réponse bien formatée figure dans le prompt. Température 0,1 pour limiter les variations. La réponse indique quelles sources ont été citées. Une réponse sans citation `[n]` valide, ou faite uniquement de citations, est remplacée par « Je ne sais pas » : une affirmation non sourcée n'est jamais affichée (la réponse brute reste dans `reponse_brute`).

**Recherche hybride** (`src/hybride.py`, activée par défaut ; `NEUROLEX_HYBRIDE=0` pour revenir aux vecteurs seuls). BM25 (`rank_bm25`) classe les passages sur les mots exacts de la question, Chroma sur le sens. On prend les 30 premiers de chaque méthode et on les fusionne par Reciprocal Rank Fusion : `score = Σ 1 / (60 + rang)`. RRF ne compare que des rangs : inutile de rendre comparables un score BM25 et une similarité cosinus. L'index BM25 est construit en mémoire depuis Chroma à la première question, puis reconstruit si la base change.

| Méthode | Pour | Contre |
|---|---|---|
| Vecteurs seuls | Trouve les reformulations et les synonymes ; fait le lien entre une question en français et un passage en anglais ; un seul index | Dilue les termes rares : noms propres (« Villani »), numéros d'articles (« article 5 »), références (« 2026/1744 ») |
| Hybride BM25 + vecteurs (RRF) | Rattrape les mots exacts ; RRF fusionne deux classements sans calibrer les scores ; `rank_bm25` est en Python pur, sans serveur | Index BM25 en mémoire à reconstruire après chaque indexation (quelques secondes) ; BM25 ne relie pas français et anglais ; le score affiché n'est plus une similarité ; deux paramètres de plus (candidats, constante RRF) |

**LLM : `qwen2.5:3b` via Ollama** (environ 2 Go de RAM, réponses en quelques secondes sur CPU, bon niveau en français). Alternative plus précise mais plus lente : `mistral` (7B, environ 5 Go), via `NEUROLEX_LLM=mistral`.

Tous les paramètres sont dans `src/config.py` et modifiables par variables d'environnement.

### Évaluation

```bash
python src/evaluer_rag.py     # -> data/processed/evaluation_rag.md (+ .json)
```

`src/evaluer_rag.py` pose les 11 questions de `data/questions_validation.json` à `rag.repondre()`. Une réponse est **correcte** si elle contient l'information attendue (tous les motifs regex de la question) **et** cite un document attendu. Pour la question hors corpus, la réponse doit être « Je ne sais pas ». Chaque échec est classé : **recherche** si l'information n'est pas dans les 5 passages, **génération** si elle y est mais que la réponse est fausse ou non sourcée.

**Avant / après.** « Ce matin » : première évaluation (vecteurs seuls, passages de 600 caractères, AI Act absent du corpus, pas de règle anti-réponse vide). « Maintenant » : corpus corrigé, titre dans le texte vectorisé, recherche hybride, passages `recursif:1000:150`, règle anti-réponse vide. Les deux colonnes sont notées avec le même barème, celui de `questions_validation.json` aujourd'hui.

| Q | Ce matin | Maintenant | Ce qui a changé |
|---|---|---|---|
| 1 | ✅ 1er août 2024 | ✅ 1er août 2024 | - |
| 2 | ❌ « cinq niveaux » (a lu le « point 5 b) » d'un passage) | ✅ « quatre niveaux » [rapport art. 112, p. 3] | génération plus fidèle |
| 3 | ❌ « 7 % » seul, sans source | ❌ « Je ne sais pas » | recherche : l'AI Act est indexé et sa page 116 est récupérée, mais pas le passage de cette page qui contient l'amende |
| 4 | ❌ contresens | ❌ « Je ne sais pas » | génération : « 2 février 2025 » est dans les passages, le modèle ne le reprend pas |
| 5 | ❌ réponse vide « [1] » | ❌ « Je ne sais pas » | recherche : « 2026/1744 » n'apparaît qu'une fois, dans l'en-tête de l'AI Act ; la réponse vide est maintenant remplacée |
| 6 | ✅ 43 contributions | ✅ 43 contributions | - |
| 7 | ✅ 23 novembre 2021 | ✅ 23 novembre 2021 | - |
| 8 | ❌ 6 principes sur 7, sans source | ✅ les 7 principes, sourcés | passages de 1000 caractères : la liste tient dans le Top-5 |
| 9 | ❌ « adoptée le 17 mai 2024 » (autre question) | ❌ « Je ne sais pas » | génération : le modèle trouve Vilnius mais ne cite pas sa source, la règle anti-réponse vide écarte la réponse |
| 10 | ❌ « Je ne sais pas » (rapport Villani au 13e rang) | ✅ santé, écologie, transports-mobilités, défense-sécurité | titre dans le texte vectorisé + BM25 : les 5 passages viennent du rapport Villani |
| 11 | question différente (Japon, présent dans le corpus) | ✅ « Je ne sais pas » (Tour de France 2024) | vraie question hors corpus |
| **Total** | **3/10** | **6/10** + hors corpus réussi | |

Deux corrections du jeu de validation ont été faites après lecture des sources, et s'appliquent aux deux colonnes : le rapport art. 112 (p. 3) est accepté pour Q2, et Q10 attend « écologie » (le mot du rapport Villani, p. 12) au lieu d'« environnement ». Sans elles, le score de maintenant est de 4/10. Il reste deux échecs de recherche (Q3, Q5 : une information présente une seule fois, dans un long document) et deux échecs de génération (Q4, Q9) propres au modèle 3B. Le temps moyen passe de 75 à 85 s par question sur CPU : les passages sont plus longs, malgré `num_ctx` réduit à 4096.

**Q3 et Q5 : réglages essayés (étape 8).** Le diagnostic montre deux échecs de recherche dans le règlement (587 passages). Pour Q3, le passage de la page 116 (amende de 35 millions d'euros ou 7 %) est 2e côté vecteurs mais 54e côté BM25 : il n'est pas dans les 30 candidats BM25, ne reçoit que la moitié du score RRF et sort du Top-5. Pour Q5, l'en-tête du règlement qui cite « 2026/1744 » est 16e en vecteurs et 32e en BM25. Après la correction du découpage (un passage ne dépasse plus 1 000 caractères), trois réglages ont été évalués avec `evaluer_rag.py`, sur plusieurs exécutions car le LLM ne donne pas toujours la même réponse :

| Réglage | Scores obtenus | Q3 / Q5 | Temps moyen |
|---|---|---|---|
| Actuel : 30 candidats, K = 5 | 5, 5, 5, 6, 6, 5 (température 0,1) ; 5, 5, 5 (température 0) | échecs de recherche | 6,6 s |
| 50 candidats, K = 5 | 6, 6, 6, 5, 6, 6 ; 5, 5 (température 0) | Q5 retrouvée, mal reprise par le LLM | identique |
| 100 candidats, poids BM25 0,5, K = 8 | 7, 6, 7, 7, 7, 6 ; 7, 6 (température 0) | les deux retrouvées, mal reprises par le LLM | 12,9 s (× 2) |

Aucun réglage ne corrige Q3 et Q5 : quand le bon passage arrive dans le contexte, le modèle 3B répond « Je ne sais pas » (Q5) ou ne donne qu'une partie du montant (Q3 : « 7 % » sans les 35 millions). Le gain de la dernière ligne vient surtout de Q9 et coûte le double de temps de réponse, soit environ 2 min 30 par question sur un portable. La configuration actuelle est donc gardée ; la dernière ligne s'active avec `NEUROLEX_HYBRIDE_CANDIDATS=100 NEUROLEX_BM25_POIDS=0.5 NEUROLEX_TOP_K=8`. La variation d'une exécution à l'autre porte sur Q2 : la réponse est juste mais sans citation une fois sur deux, et la règle anti-réponse non sourcée la remplace alors par « Je ne sais pas ».

## Étape 6 - Interface web (Streamlit)

```bash
# terminal 1 : API (Ollama doit tourner : `ollama serve`)
source .venv/bin/activate
uvicorn api:app --app-dir src

# terminal 2 : interface, puis http://localhost:8501
source .venv/bin/activate
streamlit run src/app.py
```

Lancer Streamlit depuis la racine du projet : le thème est lu dans `.streamlit/config.toml`. L'adresse de l'API se change avec `NEUROLEX_API_URL` (par défaut `http://127.0.0.1:8000`).

![Interface NeuroLex](docs/img/interface_streamlit.png)

`src/app.py` n'importe pas `rag.py` : il appelle l'API avec httpx. Le modèle d'embedding, la base et le LLM restent chargés dans un seul processus (Uvicorn), et l'interface pourrait être remplacée sans toucher au RAG.

- **Chat** : historique dans `st.session_state`, affiché avec `st.chat_message`. Les numéros `[1]`, `[2]`… de la réponse sont mis en gras et en couleur.
- **Sources** : sous chaque réponse, un bloc dépliable donne pour chaque passage son titre, son fichier, sa page, son format, son score et un extrait. Les passages cités dans la réponse viennent en premier, avec un badge « cité dans la réponse ». Une réponse « Je ne sais pas » s'affiche dans un encadré distinct.
- **Attente** : une réponse prend environ 70 s sur CPU. Un spinner indique l'étape en cours et le temps écoulé ; le timeout httpx est de 300 s ; la durée mesurée s'affiche sous la réponse.
- **Erreurs** : API injoignable → message avec la commande `uvicorn` à lancer ; erreur 503 de `/chat` (Ollama arrêté ou modèle absent) → message qui reprend la cause donnée par l'API ; timeout → invitation à réessayer.
- **Barre latérale** : état du service (`GET /` : Ollama, modèle installé, mode de recherche), nombre de passages et de documents indexés (`GET /stats`), choix de K (1 à 10), filtre par format, 4 questions d'exemple cliquables tirées de `data/questions_validation.json` (dont la question hors corpus), bouton « Nouvelle conversation ».
- **Thème** (`.streamlit/config.toml`) : fond papier clair, bleu institutionnel pour les citations et les boutons, titres en serif. Polices système seulement : la page ne télécharge rien.

| Outil | Pour | Contre |
|---|---|---|
| **Streamlit** (retenu) | Tout en Python, composants de chat prêts (`st.chat_message`, `st.chat_input`), blocs dépliables, thème par fichier de configuration ; l'interface tient en 200 lignes | Le script entier est réexécuté à chaque clic : l'état passe par `st.session_state` ; mise en page peu personnalisable (disposition, CSS non officiel) |
| Gradio | `gr.ChatInterface` donne un chat en quelques lignes ; partage d'une démo par lien | Pensé pour démontrer un modèle (entrée → sortie) : afficher des sources riches sous chaque réponse demande de sortir du composant standard ; thème moins simple à ajuster |
| HTML/JS (fetch sur l'API) | Contrôle total de l'apparence ; aucune dépendance Python côté interface ; diffusion mot à mot facile | Une deuxième langue (JS) et plus de code à écrire : historique, état, gestion des erreurs ; CORS à ouvrir dans FastAPI |

## Étape 7 - Analyse exploratoire et visualisations

```bash
python src/analyse.py        # chiffres en console
streamlit run src/app.py     # onglet « Analyse du corpus »
```

`src/analyse.py` fait les calculs (pandas) à partir de `data/sources.json`, de la base Chroma (texte et métadonnées de chaque passage) et des évaluations : `data/evaluation_avant.json` (première évaluation, recopiée du tableau de l'étape 5) et `data/processed/evaluation_rag.json` (dernière sortie de `python src/evaluer_rag.py`). L'onglet « Analyse du corpus » de `src/app.py` les met en cache (`st.cache_data`, 10 min) et les trace en Plotly : chiffres clés, camemberts des formats (documents et passages), langues, passages par document, histogramme des tailles, 20 mots les plus fréquents, résultat de chaque question avant/après.

![Onglet Analyse du corpus](docs/img/onglet_analyse.png)

**Ce que montrent les graphiques.** Le corpus indexé compte 40 documents (46 sources prévues dans `sources.json`, 6 échecs de collecte) et 6 914 passages. Le PDF représente 17 documents sur 40 (43 %) mais 5 800 passages (84 %), alors que les 11 pages HTML ne donnent que 151 passages (2 %). Trois rapports (Conseil d'État 2022 : 1 498 passages, OPECST 2024 : 1 391, rapport Villani : 913) fournissent 55 % des passages ; le règlement sur l'IA en compte 587. Dans un document aussi long, une information citée une seule fois est noyée parmi des centaines de passages proches : c'est le cas des deux échecs de recherche (Q3 et Q5, dans le règlement). Les passages font 793 caractères en médiane (cible 1 000, 90 % sous 968, 5 % sous 300). Le corpus est français à 98 % des passages (5 documents anglais sur 40). Les mots les plus fréquents (« données » 4 272 occurrences, « systèmes » 3 962, « droit », « modèles », « risque ») reflètent le cœur du sujet, mais les comptes viennent surtout des gros rapports : « algorithmes » (1 058) n'apparaît que dans 16 documents. Enfin, l'évaluation passe de 3/10 à 6/10 : Q2, Q8 et Q10 deviennent correctes ; il reste deux échecs de recherche (Q3, Q5) et deux de génération (Q4, Q9).

Les mots-clés sont comptés sur les passages : le chevauchement (150 caractères) compte certains mots deux fois, de la même façon pour tous. Les pluriels simples sont regroupés avec le singulier, sous la forme la plus fréquente.

Le tableau de l'étape 1 (47 documents) date d'avant le nettoyage du corpus : les chiffres à jour sont ceux de cette étape.

**Couleurs.** Une couleur par format, la même dans tous les graphiques, tirée d'une palette vérifiée pour les daltoniens (script de validation : écart minimal entre couleurs voisines 9,1 en protanopie). Les graphiques à une seule série prennent le bleu de l'interface. Les parts du camembert portent leur nom et leur pourcentage, et chaque case de l'évaluation porte ✓ ou ✗ : l'information ne repose jamais sur la couleur seule. Le détail des réponses est dans un tableau sous le graphique.

| Bibliothèque | Pour | Contre |
|---|---|---|
| **Plotly** (retenu pour l'interface) | Graphiques interactifs : survol (titre du document, nombre de documents par mot, réponse obtenue), zoom ; `st.plotly_chart` les intègre directement ; style réglé en Python (couleurs, polices, marges) | Dépendance de plus ; rendu en JavaScript dans le navigateur ; export d'image statique moins direct (paquet `kaleido`) |
| Matplotlib (gardé pour `docs/img/comparaison_chunking.png`) | Référence en Python, export PNG simple pour le README et les rapports, contrôle fin de chaque élément | Images statiques : pas de survol, donc il faut écrire les valeurs sur le graphique ; rendu moins net dans une page web ; style par défaut daté |

## Étape 8 - Tests

```bash
python -m pytest
```

34 tests dans `tests/`, en 2 secondes, sans modèle ni Ollama : un faux modèle d'embedding (sac de mots haché) et un faux LLM remplacent les vrais par `monkeypatch`, et la base Chroma est créée dans un dossier temporaire. Ils couvrent le découpage (taille maximale, chevauchement), le parsing d'un mini PDF, HTML, DOCX et TXT générés pendant le test, la recherche hybride, les routes `/index`, `/stats`, `/search` et `/chat`, et la règle « Je ne sais pas ».

## Arborescence

```
neurolex-rag/
├── data/
│   ├── raw/{pdf,html,docx,txt}/   sources brutes (non modifiées)
│   ├── processed/                 sorties du parsing et du chunking
│   ├── chroma/                    base vectorielle
│   ├── sources.json               liste des sources
│   ├── evaluation_avant.json      première évaluation (avant corrections)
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
│   ├── graphique_chunking.py      étape 3 : graphique de la comparaison
│   ├── vectorstore.py             étape 4 : Chroma
│   ├── indexation.py              étape 4 : pipeline complet
│   ├── api.py                     étapes 4-5 : API FastAPI
│   ├── hybride.py                 étape 5 : recherche hybride BM25 + vecteurs
│   ├── rag.py                     étape 5 : recherche + LLM
│   ├── evaluer_rag.py             étape 5 : évaluation sur les questions de validation
│   ├── analyse.py                 étape 7 : statistiques du corpus et de l'évaluation
│   └── app.py                     étapes 6-7 : interface Streamlit (chat + analyse)
├── .streamlit/config.toml         thème de l'interface
├── docs/img/                      graphiques et captures du README
└── requirements.txt
```

## Choix et justifications

- **Thématique** : un sujet juridique délimité, riche en sources officielles en français, avec des réponses précises et vérifiables (dates, montants, articles), adaptées aux questions de validation.
- **Sources** : uniquement institutionnelles ou académiques en accès libre. Les licences sont relevées dans `sources.json` ; celles marquées « à vérifier » doivent être contrôlées sur la page d'origine.
- **DOCX générés** : les sources publiques ne diffusent presque jamais de Word. La conversion est faite par le script (pdfplumber ou trafilatura puis python-docx) et signalée par `"converti": true` dans `sources.json`.
- **TXT via l'API Wikipédia** : le paramètre `explaintext` renvoie le texte brut officiel de l'article, sans HTML.
- **Doublons évités** : une seule version du règlement sur l'IA (la consolidée de 2026, en français), pour ne pas fausser la recherche avec des passages identiques. Pour la même raison, ont été écartés : les versions anglaises du règlement (PDF, HTML EUR-Lex, extraits TXT et DOCX), les copies DOCX de la recommandation CNIL déjà présente en PDF, les traductions anglaises des fiches CNIL, et les pages de catalogue sans contenu (fiche op.europa.eu, index des FAQ de la Commission).
- **Corpus bilingue** : 5 documents en anglais (Commission européenne, CNIL), signalés par le champ `langue` de `sources.json`. Le modèle d'embedding doit donc être multilingue (bge-m3 ou multilingual-e5).
