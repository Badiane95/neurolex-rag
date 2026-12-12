# Interface v2 (direction B « Registre ») - plan

> Pour l'exécution : superpowers:executing-plans, tâche par tâche, cases à cocher.

**Objectif :** refaire `src/app.py` dans le style choisi (direction B : grille fine, titre à reflet doré, accent or/bronze, chat façon Claude), sans changer les appels à l'API ni l'onglet Analyse.

**Architecture :** tout ce qui est HTML/CSS et couleurs part dans un nouveau module `src/interface.py`, sans Streamlit, donc testable avec pytest. `app.py` garde la logique (API, état, onglets) et n'appelle `interface` que pour produire le HTML. Le thème est un jeu de variables CSS injecté par `st.html` ; un interrupteur `st.toggle` choisit clair ou sombre, et les figures Plotly lisent les mêmes couleurs.

**Pile :** Streamlit 1.67 (`st.html`, `unsafe_allow_javascript=True` pour le spotlight), Plotly, pytest.

**Spec :** demande de l'utilisateur (message du 2 décembre) + maquette B (`maquettes/b.png`, scratchpad).

## Contraintes globales

- `main` intacte : branche `interface-v2`, pas de merge sans accord.
- Mêmes appels à l'API (`appeler`, `poser`), mêmes messages d'erreur (API arrêtée, 503 Ollama), même barre latérale (état, passages, K, format, questions d'exemple, nouvelle conversation), même onglet Analyse.
- Aucune ressource externe : polices système (`"Segoe UI", "Noto Sans", system-ui, sans-serif`), pas de CDN.
- Sombre : fond `#0B1F3A`, accent `#F2C063`. Clair : fond `#F7F6F2`, accent `#8A5A00`.
- Contraste du texte ≥ 4,5:1 dans les deux thèmes (texte, texte secondaire, texte tertiaire, accent sur fond et sur surface).
- Animations sobres (reflet du titre, balayage de la grille, fondu des messages, spotlight), toutes coupées sous `prefers-reduced-motion: reduce`.
- Colonne centrale d'environ 760 px.

## Points de vigilance (non couverts par les tests unitaires)

1. Extrait de document contenant `<`, `&` ou `$` : doit s'afficher tel quel, sans casser le HTML (test `test_sources_echappe_le_html`).
2. Source sans page (HTML, TXT) : pastille sans « p. » (test `test_pastille_sans_page`).
3. Réponse « Je ne sais pas » sans source citée : pas de pastille vide (test `test_sources_vides`).
4. API arrêtée pendant l'attente : le message d'erreur s'affiche à la place de la réponse (vérifié à la main, API coupée).
5. Thème changé en pleine conversation : l'historique reste (vérifié par capture).

---

### Tâche 1 : module `interface.py` (thèmes, HTML du chat)

**Fichiers :** créer `src/interface.py`, `tests/test_interface.py`.

**Produit :**
- `THEMES: dict[str, dict[str, str]]` : clés `"sombre"`, `"clair"` ; jetons `fond, surface, ligne, texte, texte_2, texte_3, accent, accent_2, spot, bulle, grille`.
- `contraste(c1: str, c2: str) -> float` (ratio WCAG).
- `css(theme: str) -> str` : un bloc `<style>` complet (variables + règles Streamlit + animations + reduced-motion).
- `couleurs_graphiques(theme: str) -> dict` : `encre, encre_2, grille, fond, serie` pour Plotly.
- `pastille(source: dict) -> str` : `"[1] fr_rapport_villani_2018.pdf · p. 12"` (nom de fichier sans dossier).
- `html_reponse(texte: str) -> str` : texte échappé, `[n]` entourés de `<span class="cit">`.
- `html_sources(sources: list[dict]) -> str` : `<details>` par source (pastille en `<summary>`, titre, page, format, score, extrait ≤ 600 caractères, lien d'origine) ; les citées d'abord ; `""` si liste vide.
- `html_utilisateur(texte: str) -> str` : bulle à droite.
- `html_attente(secondes: float) -> str` : points animés + « Recherche des passages puis rédaction… 12 s ».
- `SCRIPT_SPOTLIGHT: str` : script qui suit la souris sur les cartes de suggestion.

**Tests :** `test_contraste_des_deux_themes` (toutes les paires texte/fond, texte/surface ≥ 4,5), `test_pastille_avec_page`, `test_pastille_sans_page`, `test_reponse_citations_et_echappement`, `test_sources_echappe_le_html`, `test_sources_citees_en_premier`, `test_sources_vides`, `test_css_reduced_motion`, `test_attente_affiche_les_secondes`.

- [ ] Écrire les tests, les voir échouer
- [ ] Écrire `interface.py`, tests verts
- [ ] Commit « Interface v2 : module de thème et de rendu HTML »

### Tâche 2 : `app.py` branché sur `interface`

**Fichiers :** modifier `src/app.py`.

- [ ] Interrupteur clair/sombre en haut à droite (`st.toggle`, état dans `st.session_state.theme`, sombre par défaut) ; injection de `css(theme)` et du script.
- [ ] Accueil vide : titre à reflet, sous-titre, 4 suggestions en grille 2×2 (boutons `key="suggestion_i"`).
- [ ] Messages : `html_utilisateur`, `html_reponse` + `html_sources`, méta (durée, modèle, K) ; erreurs et avertissements gardent `st.error` / `st.warning`.
- [ ] Attente : requête dans un thread, `html_attente` rafraîchi toutes les 0,25 s.
- [ ] Analyse : `mise_en_forme` et les figures prennent `couleurs_graphiques(theme)` ; tableaux en `st.table` (le tableau `st.dataframe` ne suit pas le CSS).
- [ ] `python -m pytest` vert, commit « Interface v2 : chat et thème dans app.py »

### Tâche 3 : vérification

- [ ] API + Ollama lancés, captures Playwright des deux thèmes : accueil, Villani sources dépliées, Tour de France, Analyse.
- [ ] API coupée : message d'erreur visible.
- [ ] Note de 3 lignes, push de `interface-v2`.
