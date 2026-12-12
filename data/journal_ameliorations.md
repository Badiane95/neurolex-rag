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

Note : les scores de validation de `data/evaluation_depart.json` (7/10, 6/10, 7/10) ne comptent pas la
question hors corpus ; ici elle est comptée (réussie à chaque fois), d'où 8/11, 7/11, 8/11.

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
