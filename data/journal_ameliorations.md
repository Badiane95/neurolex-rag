# Journal des améliorations du RAG

Chaque piste est mesurée sur 3 exécutions de suite, sur la validation (`data/questions_validation.json`,
10 questions + 1 hors corpus, score sur 11) et sur le jeu de test (`data/questions_test.json`,
9 questions + 1 hors corpus, score sur 10). Une piste est gardée si la validation monte sans que le
test baisse. Temps moyen : par question, sur les exécutions 2 et 3 (la première charge les modèles).
Mesures faites dans l'environnement cloud (4 CPU, 15 Go de RAM, base de 11 374 passages).

| # | Piste | Validation (3 exécutions) | Test (3 exécutions) | Temps moyen (s) | Gardée |
|---|---|---|---|---|---|
| 0 | Départ (température 0,1, sans graine) | 8/11, 7/11, 8/11 | 8/10, 8/10, 8/10 | 5,8 / 7,3 | référence |
| 1 | Température 0 + graine 42 | 7/11, 8/11, 8/11 | 8/10, 8/10, 8/10 | 4,6 / non mesurable* | non (aucun gain) |
| A | Reranker mMiniLM en fusion RRF + 50 candidats + voisins sur les 5 passages | 7/11, 7/11, 6/11 | 7/10, 7/10, 6/10 | 15,5* / 6,5 | non (test en baisse) |
| B | Comme A, voisins sur les 2 meilleurs passages + vérification des citations | 8/11, 7/11, 7/11 | 7/10, 7/10, 7/10 | 8,4 / 7,5 | non (test en baisse) |
| C | Recherche de B + prompt revu + une relance si aucune citation (3B) | 7/11, 7/11, 7/11 | 9/10, 9/10, 9/10 | 10,2 / 8,1 | non (validation sans gain) |
| D | C avec qwen2.5:7b | 7/11, 7/11, 7/11 | 10/10, 10/10, 10/10 | 15,2 / 13,4 | en attente (décision sur Q6) |
| E | D + Q6 corrigée + règles 6 (répondre exactement) et 7 (sources officielles avant Wikipédia), e5-small | 9/11, 9/11, 9/11 | à refaire (coupé) | contaminé** | en cours |
| F | E avec multilingual-e5-base (collection `neurolex_e5base`) | 10/11, 10/11, 10/11 | 10/10, 10/10, 10/10 | 9,6 / 11,5 | candidate |
| G | E avec bge-m3 (collection `neurolex_bgem3`) | 9/11, 9/11, 9/11 | 10/10, 10/10, 10/10 | 9,9 / 10,6 | non (Q2 retombe sur « cinq », indexation 3 fois plus longue) |
| H | F + règle 8 du prompt (texte juridique avant communiqué ou résumé) | 10/11, 10/11, 10/11 | 10/10, 10/10, 10/10 | 10,3 / 10,2 | non (aucun effet sur Q3) |
| I | F avec qwen2.5:14b, questions fragiles seulement (val. 2, 3, 4, 9 ; test 3, 5) | 4/4 ×3 | 1/2 ×3 (test Q5 : « article 56 ») | 25,4 / 24,2 | non (test en baisse, 25 s par question, 11,3 Go) |
| J | F + passages des textes juridiques et rapports officiels en premier dans le prompt (questions fragiles) | 3/4 ×3 (Q3 rate) | 2/2 ×3 | 11,3 / 10,0 | non (aucun effet sur Q3) |
| K | F avec gemma2:9b (questions fragiles) | 3/4 ×3 (Q3 rate) | 2/2 ×3 | 9,6 / 10,0 | non (Q3 identique au 7B, 12,2 Go) |
| L | F avec mistral-nemo 12B (questions fragiles) | 4/4 ×3 | 1/2 ×3 (test Q5 : « Je ne sais pas ») | 10,6 / 7,9 | non (test en baisse) |
| M | F avec llama3.1:8b (questions fragiles) | 4/4, 3/4, 3/4 (Q3 instable) | 2/2 ×3 | 10,2 / 16,1 | non (Q3 instable, 16 s en test) |
| **Final** | Configuration F par défaut dans `config.py`, après les corrections de la revue de code (plage de pages des voisins, contrôle du modèle de la collection) | **10/11, 10/11, 10/11** | **10/10, 10/10, 10/10** | 10,3 / 12,7 | **retenue** |

Note : les scores de validation de `data/evaluation_depart.json` (7/10, 6/10, 7/10) ne comptent pas la
question hors corpus ; ici elle est comptée (réussie à chaque fois), d'où 8/11, 7/11, 8/11.

## Piste E : 7B + règles 6 et 7 + Q6 corrigée (e5-small)

Validation 9/11 sur les 3 exécutions. Q2 passe désormais (« quatre niveaux », source officielle citée) grâce à la règle 7.
Restent :
- Q4 : « 2 décembre 2026 » ×3 (exception de l'omnibus ; les passages du rapport art. 112 qui donnent le 2 février 2025 sont trop loin dans le classement) ;
- Q9 : « ouverte à la signature des États membres... » ×3 : le 7B répond « à qui » au lieu de « où », malgré la règle 6. « Vilnius » est dans les passages.

** Le jeu de test a été coupé par la limite de temps des tâches de fond et les temps sont faussés par la réindexation e5-base lancée en parallèle. Test à refaire.

## Modèles d'embeddings : e5-base et bge-m3

Chaque modèle est indexé dans une collection Chroma séparée (`neurolex_e5base`, `neurolex_bgem3`) ; la collection
`neurolex` (e5-small) n'est pas touchée. Mêmes passages (11 374, `recursif:600:100`).

| Modèle | Dimensions | Indexation (4 CPU) | Taille ajoutée à data/chroma |
|---|---|---|---|
| multilingual-e5-small (actuel) | 384 | référence | 138 Mo (base seule) |
| multilingual-e5-base | 768 | 15,5 min (130 s parsing + 788 s vectorisation + 11 s Chroma) | +63 Mo |
| bge-m3 | 1024 | 49 min de vectorisation (2 946 s) + 10 s Chroma, parsing réutilisé | +93 Mo |

Rangs des bons passages (doc attendu + motif), e5-small -> e5-base :

| Question | Rang vecteurs e5-small | Rang vecteurs e5-base | Rang RRF (candidats) e5-base |
|---|---|---|---|
| Q3 (amende, p.116) | 1 | 1 | 8 |
| Q4 (2 février 2025, rapport art. 112 p.4) | 218 | 14 | 22 |
| Q8 (7 principes, p.3) | non relevé | 12 | 6 (e5-small : 29) |

Recherche seule avec e5-base + la recherche de la piste C (reranker en fusion, 50 candidats, voisins sur les 2 premiers) :
les 10 questions de validation et les 9 questions du test ont toutes l'information ET un passage d'un document attendu
dans le contexte (Q4 : bon passage en position 1). Contexte moyen 3 713 caractères.

## Piste F : e5-base + 7B

Validation 10/11 ×3, test 10/10 ×3, 9,6 s par question en validation et 11,5 s en test (exécutions 2 et 3, 4 CPU).
Q2, Q4 et Q9 passent désormais : Q4 trouve « 2 février 2025 » (rapport art. 112 p.4 en position 1) et Q9 répond « à Vilnius ».
Reste Q3 (génération, ×3) : la réponse cite le communiqué de la Commission ([4], « jusqu'à 7 % ») au lieu de
l'article 99 §3 du règlement ([2], « 35 000 000 EUR ou 7 % »), présent dans le contexte. Même schéma que Q2 :
une source secondaire préférée au texte officiel.

## Piste G : bge-m3 + 7B

Recherche seule : les 19 questions ont l'information et un bon passage dans le contexte (Q4 : rang vecteurs 2).
Mais validation 9/11 ×3 : Q2 (« cinq niveaux », Wikipédia) et Q3 (communiqué au lieu du règlement), toutes deux
en génération. Test 10/10 ×3. e5-base est retenu : meilleur score, indexation 15 min au lieu de 52, base plus légère.

## Piste H : règle 8 (texte juridique avant communiqué)

Q3 reste identique sur les 3 exécutions (« 7 % [...] [4] », communiqué cité). La règle est retirée.
Prochaine étape autorisée : qwen2.5:14b, d'abord sur Q3 seule.

## Piste I : qwen2.5:14b

Le 14B corrige Q3 (« 35 000 000 EUR ou [...] 7 % », règlement cité) mais casse la question 5 du test
(« article 56 » au lieu de 53, ×3), qui passait avec le 7B. Temps : 25 s par question (le double du 7B, au-delà
du budget de 10-12 s de la démo), mémoire du serveur llama 11,3 Go. Non retenu selon la règle « le test ne doit pas baisser ».

## Piste J : ordre des passages par type de source

Typologie des 46 documents dans `data/types_sources.json` (texte juridique, rapport officiel, page institutionnelle,
communiqué, encyclopédie, article académique). Option `NEUROLEX_ORDRE_SOURCES=1` : mêmes passages retenus, ceux des
textes juridiques et rapports officiels passent en premier. Sans effet sur Q3 : les trois passages du règlement
étaient déjà en tête et le communiqué en 4e position ; le 7B cite toujours [4]. Option laissée désactivée.

## Pistes K et L : autres modèles de 9-12B

Même recherche que F (e5-base), questions fragiles seulement (validation 2, 3, 4, 9 ; test 3, 5), 3 exécutions.
- gemma2:9b : Q3 identique au 7B (« 7 % du chiffre d'affaires annuel mondial [4] »), le reste passe. Mémoire 12,2 Go.
- mistral-nemo : Q3 passe (« 35 000 000 EUR ou [...] 7 % », règlement cité) mais la question 5 du test devient
  « Je ne sais pas » alors que le passage [1] (Sénat p.56) cite l'article 53. Mémoire 8,9 Go.
Aucun ne passe toutes les questions fragiles : pas d'évaluation complète.

## Piste M : llama3.1:8b et conclusion

llama3.1:8b réussit Q3 une fois sur trois et met 16,1 s par question sur le test : hors des conditions
(11/11 sur 3 exécutions, test 10/10, moins de 12 s).

**Configuration retenue : piste F** (multilingual-e5-base, recherche hybride 50 candidats, reranker mMiniLM en fusion RRF,
passages voisins pour les 2 premiers, qwen2.5:7b, relance si aucune citation, règles 6 et 7 du prompt).
Validation 10/11 ×3, test 10/10 ×3, environ 10 s par question. Q3 reste une limite connue du 7B : le passage [2]
(article 99 §3, « 35 000 000 EUR ou 7 % ») est dans le contexte, le modèle cite le communiqué [4] (« 7 % »).

## Détail

### 0. Départ

- Validation : Q2 (génération) ×3, Q3 (recherche) ×3, Q8 (recherche) ×3, Q4 (génération) 1 fois sur 3.
- Test : Q3 (génération) ×3, Q5 (génération) ×3.

### 1. Température 0 + graine fixe (`NEUROLEX_LLM_TEMPERATURE=0`, `NEUROLEX_LLM_SEED=42`)

- Validation : Q4 encore ratée à la 1re exécution (génération), réussie aux 2 suivantes. Q2, Q3, Q8 inchangées.
- Test : identique au départ (Q3 et Q5 en génération à chaque fois).
- \* temps du test faussé : un autre calcul (reranker bge) tournait en même temps.
- Non gardée : pas de gain de score. La 1re exécution diffère encore des suivantes : la graine ne rend
  pas Ollama totalement déterministe (premier appel après chargement du modèle).
- Le diagnostic montre que Q4 ne peut pas être stabilisée par la génération : voir `data/diagnostic_echecs.md`.

### Comparaison de la recherche seule (sans LLM)

Avant les mesures complètes, chaque réglage de recherche a été comparé sur la présence de l'information
attendue dans les 5 passages (tableau dans `data/diagnostic_echecs.md`). Résultats :
- 50 ou 100 candidats seuls : aucun changement (Q3 reste 6e de la fusion).
- Reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` seul : remonte Q3 mais perd Q5 (validation).
- Reranker `BAAI/bge-reranker-v2-m3` : même perte de Q5 et ~95 s de recherche par question sur 4 CPU,
  inutilisable pour la démo. Écarté sans mesure complète.
- Reranker mMiniLM en fusion RRF (3e classement) + 50 candidats + voisins : toute l'information attendue
  est dans les 5 passages, sauf Q4.

### A. Reranker en fusion + 50 candidats + voisins sur les 5 passages

- Q8 réussie (liste complète dans le passage 1). Mais Q2, Q3, Q10 (validation) et Q2, Q3, Q7 (test)
  échouent en génération : avec un contexte de ~5 900 caractères en moyenne (2 300 au départ), le modèle
  3B répond plus souvent « Je ne sais pas » (Q2, Q3, Q10) ou recopie mal le format (test Q7).
- \* temps de la validation faussé : des mesures de recherche seule tournaient en même temps.
- Non gardée : le test baisse. Conclusion : l'information est bien récupérée, mais il faut limiter la
  taille du contexte → voisins sur les 2 meilleurs passages seulement (contexte moyen 3 750 caractères).

### B. Reranker en fusion + 50 candidats + voisins sur les 2 meilleurs passages + vérification des citations

- Contexte moyen 3 750 caractères (5 900 en A, 2 300 au départ) ; temps 8,4 s (validation) et 7,5 s
  (test) par question, sous la limite de 10-12 s de la démo.
- Gain par rapport au départ : Q8 réussie 3 fois sur 3 (liste complète des 7 principes dans le passage 1).
- Vérification des citations : aucun effet sur le score. Les réponses brutes, notées avec le même
  critère, donnent exactement les mêmes scores (8, 7, 7 et 7, 7, 7). Elle ne corrige que des cas où la
  phrase et le passage partagent les termes ; ici les échecs viennent d'ailleurs.
- Échecs restants, tous en génération (l'information est dans les passages) :
  - Q2 : réponse juste (« quatre niveaux ») mais sans aucune citation → remplacée par « Je ne sais pas » ;
  - Q3 : « 35 000 000 EUR » sans les « 7 % » demandés (réponse incomplète) ;
  - Q4 : « Je ne sais pas » (date seulement dans l'omnibus, voir le diagnostic) ;
  - Q5 : le modèle répond avec le règlement 2024/1689 au lieu du 2026/1744 présent dans le passage 1 ;
  - test Q2 : « 60 [1] » (chiffre seul, sans « partenaires ») ; test Q3 : « Philippe Aion » ;
  - test Q7 : le modèle recopie le format de l'exemple du prompt (« QUESTION : … RÉPONSE : … »).
- Non gardée telle quelle : le test baisse (7 contre 8). La recherche est meilleure, mais le modèle 3B
  ne l'exploite pas : la suite porte sur la génération (prompt, modèle 7B).

### 7B sur les questions ratées (recherche de B, `NEUROLEX_LLM=qwen2.5:7b`)

Mesure limitée aux questions ratées par B (validation Q2, Q3, Q4, Q5 ; test Q2, Q3, Q5, Q7), 3 exécutions.

| Question | 3B (B) | 7B |
|---|---|---|
| Validation Q2 | « quatre niveaux » sans citation | « cinq niveaux » [2] (Wikipédia, qui dit « cinq catégories ») ×3 |
| Validation Q3 | 35 000 000 EUR sans les 7 % | complète (35 000 000 EUR ou 7 %) ×3 |
| Validation Q4 | « Je ne sais pas » | « 2 décembre 2026 » (exception de l'omnibus mal lue) ×3 |
| Validation Q5 | règlement 2024/1689 | règlement (UE) 2026/1744 ×3 |
| Test Q2 | « 60 [1] » | « 60 partenaires ont organisé… » ×3 |
| Test Q3 | « Philippe Aion » | « Philippe Aghion et Anne Bouverot » ×3 |
| Test Q5 | réponse sans l'article | « Je ne sais pas » ×3 |
| Test Q7 | recopie le format de l'exemple | titre complet ×3 |

- 5 questions sur 8 corrigées, de façon stable.
- Coût : 5,7 Go de RAM pour le modèle (mesure du processus llama-server), 17,3 s (validation) et 14,0 s
  (test) par question sur 4 CPU, contre 8,4 et 7,5 s pour le 3B : au-dessus de la limite de 10-12 s ici.
  Sur le PC de démo (29 Go de RAM), la condition « au moins 6 Go libres » est à vérifier avant de l'activer.

### C. Recherche de B + prompt revu + une relance si aucune citation (3B)

- Prompt : l'exemple n'a plus d'étiquettes « QUESTION : / RÉPONSE : » (le modèle les recopiait), la
  réponse doit être une ou deux phrases complètes qui reprennent les termes de la question et donnent tous
  les éléments demandés ; noms propres à recopier exactement. Une réponse sans citation est redemandée une
  fois (`NEUROLEX_REGENERER_SANS_CITATION=1`).
- Test : 9/10 stable (test Q2 et Q7 corrigées ; reste test Q3 « Aion »).
- Validation : 7/11 stable. Q8 et Q10 réussies ; Q2 « Je ne sais pas » même après la relance, Q3 sans
  les 7 %, Q5 répond avec le règlement 2024/1689, Q4 « Je ne sais pas ».
- Temps : 10,2 s et 8,1 s par question (la relance ajoute un appel quand la première réponse n'a pas de
  citation).
- Non gardée seule (la validation ne monte pas), mais c'est le meilleur réglage pour le test : mesurée
  ensuite avec le 7B.

### D. Configuration C avec `qwen2.5:7b`

- Test : 10/10 stable. Validation : 7/11 stable, Q3, Q5, Q8, Q10 réussies (ratées au départ ou en C).
- Échecs : Q2 « cinq niveaux » (Wikipédia, voir le diagnostic), Q4 « 2 décembre 2026 » (recherche),
  Q6 et Q9 (nouvelles) :
  - Q6 : « La CNIL a reçu 43 contributions… [2][3] ». Le passage [2] (`cnil_premieres_recommandations_2024`)
    contient « Lors la consultation publique, 43 contributions ont été reçues par la CNIL » : réponse juste
    et bien sourcée, refusée parce que ce document n'est pas dans `documents_attendus` (seul
    `cnil_webinaire_fiches_ia_2024`, qui contient la même phrase). Défaut de l'évaluation, à valider.
  - Q9 : le 7B comprend « Où » comme « à qui » (« ouverte à la signature des États membres… ») alors que
    Vilnius est dans les passages : erreur de génération.
- Temps : 15,2 s et 13,4 s par question sur 4 CPU, au-dessus de la limite de 10-12 s ici.
