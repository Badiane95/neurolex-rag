# Diagnostic des questions ratées

Base cloud de 11 374 passages, configuration de départ (hybride 30 candidats, RRF k = 60, K = 5,
`qwen2.5:3b`). Rangs calculés par `python src/diagnostiquer.py --ids 2 3 4 8` : rang du bon passage
(document attendu + motif) dans le classement vectoriel complet, le classement BM25 complet, la fusion
RRF faite par la recherche (30 candidats de chaque côté) et la fusion RRF sur les classements complets.
Un passage n'est envoyé au LLM que si son rang RRF (candidats) est inférieur ou égal à 5.

Causes possibles : **recherche** (le bon passage n'est pas dans les 5), **découpage** (l'information est
coupée entre deux passages), **génération** (l'information est dans les 5 passages mais la réponse est
fausse ou mal sourcée), **évaluation** (le critère de correction est en cause).

## Synthèse

| Jeu | Q | Échecs au départ | Cause | Preuve |
|---|---|---|---|---|
| validation | Q2 | 3/3 | génération | Les passages [1] (CNIL) et [4] (rapport art. 112) disent « quatre niveaux ». La réponse dit « quatre niveaux » mais cite [3] (règlement consolidé p. 35, article 25), qui ne parle pas des niveaux de risque. Le passage [2] (Wikipédia) dit « cinq catégories ». |
| validation | Q3 | 3/3 | recherche | Le seul passage avec « 35 000 000 » et « 7 % » (règlement consolidé p. 116) est 1er côté vecteurs, mais 35e côté BM25 : hors des 30 candidats BM25, il finit 6e de la fusion, juste après le Top-5. |
| validation | Q4 | 1/3 | recherche + évaluation | Les passages attendus qui contiennent « 2 février 2025 » (rapport art. 112 p. 4, 10, 22) sont aux rangs 218 à 599 côté vecteurs et 613 à 1 733 côté BM25. Dans le Top-5, la date n'est que dans l'omnibus p. 91 (« les chapitres I et II s'appliquent à partir du 2 février 2025 »), document non attendu. Les réussites citent [1] (rapport art. 112 p. 5), qui ne contient pas la date : réussite par hasard. |
| validation | Q8 | 3/3 | découpage + recherche | Le passage 1er de la fusion (étude 2022 p. 98) contient 6 des 7 principes ; le 7e (« autonomie stratégique ») est dans le passage suivant de la même page, rang 472 côté vecteurs. Un passage de la p. 3 contient les 7 principes, mais il est 29e de la fusion (157e vecteurs, 15e BM25). |
| test | Q3 | 3/3 | génération | « Philippe Aghion » est écrit correctement dans le passage cité ; le modèle écrit « Philippe Aion » (2 fois sur 3) ou n'en cite qu'un (1 fois sur 3). Erreur de recopie du modèle 3B. |
| test | Q5 | 3/3 | génération | Le passage du règlement consolidé (p. 62) contient l'article 53 ; le modèle répond sans donner le numéro de l'article (2 fois sur 3) ou répond « Je ne sais pas » (1 fois sur 3). |

## Hypothèses de départ

| Hypothèse | Vérifiée ? |
|---|---|
| Q3 : page 116 hors des candidats BM25 | Oui : rang BM25 35 > 30. Mais passer à 50 ou 100 candidats ne suffit pas : le passage reste 6e de la fusion (la recherche seule le confirme). Il faut un reclassement plus fin (reranker). |
| Q8 : liste de 7 principes coupée par les passages de 600 caractères | Oui pour la p. 98 (6 principes + 1 dans le passage suivant). Les passages voisins remettent la liste entière dans le passage 1. |
| Q2 et Q4 : le modèle 3B cite le mauvais document | Oui pour Q2. Non pour Q4 : le seul passage du Top-5 qui contient la date vient de l'omnibus, non attendu ; le problème est d'abord la recherche. |

## Recherche seule par configuration (sans LLM)

`I` : tous les motifs sont dans les 5 passages ; `G` : rang des passages d'un document attendu qui
contiennent tous les motifs ; `-` : absent.

| Configuration | Validation | Test |
|---|---|---|
| Départ (30 candidats) | Q3 `--`, Q4 `I-`, Q8 `--`, autres `IG` | toutes `IG` |
| 50 ou 100 candidats | identique (Q3, Q4, Q8 toujours absentes) | toutes `IG` |
| Passages voisins (1 de chaque côté) | Q8 `IG1` ; Q3 `--`, Q4 `I-` | toutes `IG` |
| Reranker mMiniLM (30 candidats) | Q3 `IG1` ; Q4 `I-`, Q8 `--`, **Q5 `--`**, Q10 `I-` | toutes `IG` |
| Reranker mMiniLM + voisins | Q3 `IG1`, Q4 `IG5`, Q8 `IG1` ; **Q5 `--`** | toutes `IG` |
| Reranker mMiniLM en fusion RRF (3e classement) | Q5 `IG1` ; Q3 `--`, Q4 `I-`, Q8 `--` | toutes `IG` |
| Reranker mMiniLM en fusion + 50 candidats + voisins | toutes `IG` sauf **Q4 `I-`** | toutes `IG` |
| Reranker bge-reranker-v2-m3 + voisins | Q3, Q4, Q8 `IG` ; **Q5 `--`** ; ~95 s de recherche par question sur CPU | toutes `IG` |

Lecture : le reranker seul remonte Q3 (passage p. 116, 1er côté vecteurs) mais écarte le passage de Q5
(1er côté BM25, 9e côté vecteurs) au profit de passages qui contiennent « modifiant ». En fusion RRF, son
avis s'ajoute aux deux autres classements au lieu de les remplacer ; avec 50 candidats, le passage de Q3
reçoit aussi son score BM25 (rang 35) et entre dans le Top-5.

Q4 reste hors de portée de la recherche : les passages attendus qui contiennent la date sont au-delà du
200e rang dans les deux classements. Le Top-5 contient la date, mais seulement dans l'omnibus (p. 91).

## Q2 : conflit entre deux documents attendus

Le passage de Wikipédia (`wiki_reglement_ia`, document attendu pour Q2) dit : « La législation sur
l'intelligence artificielle classe les systèmes d'intelligence artificielle en cinq catégories ». Les
passages de la CNIL et du rapport art. 112 disent « quatre niveaux ». Le modèle 7B répond « cinq niveaux »
en citant Wikipédia : réponse fidèle à une source attendue, mais refusée par le motif `quatre|four|\b4\b`.
Le motif n'est pas modifié ; le point est signalé.

## Q4 : la date est-elle perdue au parsing ?

Non. Recherche de « 2 février 2025 » dans les fichiers bruts (pdfplumber pour le PDF, texte du HTML) et
dans `data/processed/corpus.jsonl` :

| Document | Fichier brut | corpus.jsonl |
|---|---|---|
| `ue_rapport_art112_2026` | p. 4 « est entré en application le 2 février 2025 », p. 10, p. 22 | mêmes pages, même texte |
| `ce_premieres_regles_applicables_2025` | « À partir du dimanche 2 février » (sans l'année) | même texte |

La date est donc bien dans un document attendu et conservée par le parsing. L'échec de Q4 vient de la
recherche (passages p. 4, 10, 22 au-delà du 200e rang dans les deux classements) : ajouter l'omnibus aux
documents attendus ne serait pas justifié.
