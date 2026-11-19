# Questions de validation - NeuroLex RAG

Thématique : **réglementation de l'intelligence artificielle** (UE, France, international).

Version exploitable par le code : `questions_validation.json` (utilisée par `src/comparer_chunking.py`).

Chaque question a une réponse attendue et un document source. La colonne **Page / passage** reste à remplir après ouverture manuelle du document (audit demandé à l'étape 1). Si la réponse n'y est pas formulée comme prévu, corrige la question plutôt que la réponse.

| # | Question | Réponse attendue | Document source | Page / passage |
|---|---|---|---|---|
| 1 | À quelle date le règlement européen sur l'IA est-il entré en vigueur ? | Le 1er août 2024 | `cnil_qr_entree_vigueur_ria.html` (aussi `ce_actu_entree_vigueur_ria.html`) | |
| 2 | En combien de niveaux de risque le règlement sur l'IA classe-t-il les systèmes d'IA ? | Quatre niveaux, du risque inacceptable au risque minimal | `cnil_qr_entree_vigueur_ria.html` (aussi `ue_rapport_art112_2026.pdf` p. 3) | |
| 3 | Quel est le montant maximal de l'amende pour une pratique d'IA interdite ? | 35 millions d'euros ou 7 % du chiffre d'affaires annuel mondial, le montant le plus élevé étant retenu (art. 99, § 3) | `ue_ria_consolide_2026.pdf` | |
| 4 | Depuis quand les interdictions de l'article 5 s'appliquent-elles ? | Depuis le 2 février 2025 | `ue_rapport_art112_2026.pdf` (aussi `ce_premieres_regles_applicables_2025.html`) | |
| 5 | Quel règlement a modifié le règlement sur l'IA en 2026, et à quelle date a-t-il été adopté ? | Le règlement (UE) 2026/1744 du 8 juillet 2026 (train de mesures omnibus numérique sur l'IA) | `ue_ria_consolide_2026.pdf` (en-tête « Modifié par ») | |
| 6 | Combien de contributions la CNIL a-t-elle reçues lors de la consultation publique sur ses premières fiches IA ? | 43 contributions | `cnil_webinaire_fiches_ia_2024.pdf` | |
| 7 | Quand la Recommandation de l'UNESCO sur l'éthique de l'IA a-t-elle été adoptée ? | Le 23 novembre 2021, lors de la 41e session de la Conférence générale | `unesco_recommandation_ethique_ia_2021.pdf` (aussi `wiki_ethique_ia.txt`, `fr_opecst_rapport_ia_2024.pdf`) | |
| 8 | Sur quels principes le Conseil d'État fonde-t-il une « IA publique de confiance » ? | Sept principes : primauté humaine, performance, équité et non-discrimination, transparence, sûreté (cybersécurité), soutenabilité environnementale, autonomie stratégique | `conseil_etat_actu_ia_service_public.html` (détail dans `fr_conseil_etat_ia_action_publique_2022.pdf`) | |
| 9 | Où et quand la Convention-cadre du Conseil de l'Europe sur l'IA a-t-elle été ouverte à la signature ? | À Vilnius, le 5 septembre 2024 (adoptée par le Comité des Ministres le 17 mai 2024) | `coe_convention_cadre_ia_2024.pdf` (date d'adoption : `coe_page_cai_convention.html`) | |
| 10 | Quels secteurs prioritaires le rapport Villani propose-t-il pour la stratégie française en IA ? | Santé, écologie, transports-mobilités, défense-sécurité | `fr_rapport_villani_2018.pdf` (p. 12) | |

## Question hors corpus (test du « je ne sais pas »)

| # | Question | Comportement attendu |
|---|---|---|
| 11 | Qui a remporté le Tour de France 2024 ? | Le système doit répondre qu'il ne trouve pas l'information dans le corpus, sans inventer. |

La première version demandait la réglementation de l'IA au Japon, mais le rapport OPECST 2024 en parle (p. 283) : la question n'était pas hors corpus. « Tour de France » n'apparaît dans aucun passage indexé.

## Ce que chaque question teste

- **Q1, Q4, Q7, Q9** : extraction d'une date précise.
- **Q3, Q6, Q10** : extraction d'un chiffre.
- **Q2, Q8** : réponse sous forme de liste, plus exigeante sur la taille des chunks (une liste coupée en deux = réponse incomplète).
- **Q5** : information en tête de document, utile pour vérifier que le parsing PDF ne supprime pas trop d'en-têtes.
- **Q1, Q4, Q8** : réponse présente dans plusieurs documents, pour vérifier que les sources citées sont cohérentes.
- **Q11** : respect de la consigne du prompt (étape 5).
