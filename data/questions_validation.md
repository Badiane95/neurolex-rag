# Questions de validation - NeuroLex RAG

Thématique : réglementation de l'intelligence artificielle (UE, France, international).

Version utilisée par le code : `questions_validation.json` (`src/evaluer_rag.py`, `src/comparer_chunking.py`). Ce fichier en est la version lisible.

Une réponse est correcte si elle contient l'information attendue (tous les motifs regex du champ `motifs`) et cite au moins un des documents attendus. La question 11 est hors corpus : la réponse attendue est « Je ne sais pas ».

| # | Question | Réponse attendue | Documents acceptés | Où se trouve la réponse |
|---|---|---|---|---|
| 1 | À quelle date le règlement européen sur l'IA est-il entré en vigueur ? | Le 1er août 2024 | `cnil_qr_entree_vigueur_ria`, `ce_actu_entree_vigueur_ria`, `ce_communique_entree_vigueur_2024` |  |
| 2 | En combien de niveaux de risque le règlement sur l'IA classe-t-il les systèmes d'IA ? | Quatre niveaux, du risque inacceptable au risque minimal | `cnil_qr_entree_vigueur_ria`, `ce_cadre_reglementaire_ia_en`, `wiki_reglement_ia`, `ue_rapport_art112_2026` | `ue_rapport_art112_2026` p. 3 |
| 3 | Quel est le montant maximal de l'amende pour une pratique d'IA interdite ? | 35 millions d'euros ou 7 % du chiffre d'affaires annuel mondial, le montant le plus élevé étant retenu | `ue_ria_consolide_2026` | `ue_ria_consolide_2026` p. 116 (art. 99, § 3) |
| 4 | Depuis quand les interdictions de l'article 5 du règlement sur l'IA s'appliquent-elles ? | Depuis le 2 février 2025 | `ue_rapport_art112_2026`, `ce_premieres_regles_applicables_2025` |  |
| 5 | Quel règlement a modifié le règlement sur l'IA en 2026 ? | Le règlement (UE) 2026/1744 du 8 juillet 2026 (omnibus numérique sur l'IA) | `ue_ria_consolide_2026`, `ue_omnibus_ia_2026` | `ue_ria_consolide_2026` p. 1 (en-tête « Modifié par ») |
| 6 | Combien de contributions la CNIL a-t-elle reçues lors de la consultation publique sur ses premières fiches IA ? | 43 contributions | `cnil_webinaire_fiches_ia_2024` |  |
| 7 | Quand la Recommandation de l'UNESCO sur l'éthique de l'intelligence artificielle a-t-elle été adoptée ? | Le 23 novembre 2021, lors de la 41e session de la Conférence générale | `unesco_recommandation_ethique_ia_2021`, `wiki_ethique_ia`, `fr_opecst_rapport_ia_2024` |  |
| 8 | Sur quels principes le Conseil d'État fonde-t-il une IA publique de confiance ? | Sept principes : primauté humaine, performance, équité et non-discrimination, transparence, sûreté, soutenabilité environnementale, autonomie stratégique | `conseil_etat_actu_ia_service_public`, `fr_conseil_etat_ia_action_publique_2022` |  |
| 9 | Où la Convention-cadre du Conseil de l'Europe sur l'IA a-t-elle été ouverte à la signature ? | À Vilnius, le 5 septembre 2024 | `coe_convention_cadre_ia_2024` |  |
| 10 | Quels secteurs prioritaires le rapport Villani propose-t-il pour la stratégie française en IA ? | Santé, écologie, transports-mobilités, défense-sécurité | `fr_rapport_villani_2018` | `fr_rapport_villani_2018` p. 12 |
| 11 | Qui a remporté le Tour de France 2024 ? | « Je ne sais pas » | aucun (hors corpus) |  |
