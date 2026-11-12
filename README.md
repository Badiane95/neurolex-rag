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

### Arborescence

```
neurolex-rag/
├── data/
│   ├── raw/{pdf,html,docx,txt}/   sources brutes (non modifiées)
│   ├── processed/                 sortie du parsing (corpus.jsonl, rapport)
│   ├── sources.json               liste des sources
│   └── questions_validation.md    10 questions de validation + 1 hors corpus
├── scripts/
│   └── constituer_corpus.py
├── src/
│   └── parsing.py                 étape 2
└── requirements.txt
```

### Choix et justifications

- **Thématique** : un sujet juridique délimité, riche en sources officielles en français, avec des réponses précises et vérifiables (dates, montants, articles), adaptées aux questions de validation.
- **Sources** : uniquement institutionnelles ou académiques en accès libre. Les licences sont relevées dans `sources.json` ; celles marquées « à vérifier » doivent être contrôlées sur la page d'origine.
- **DOCX générés** : les sources publiques ne diffusent presque jamais de Word. La conversion est faite par le script (pdfplumber ou trafilatura puis python-docx) et signalée par `"converti": true` dans `sources.json`.
- **TXT via l'API Wikipédia** : le paramètre `explaintext` renvoie le texte brut officiel de l'article, sans HTML.
- **Doublons évités** : une seule version du règlement sur l'IA (la consolidée de 2026, en français), pour ne pas fausser la recherche avec des passages identiques. Pour la même raison, ont été écartés : les versions anglaises du règlement (PDF, HTML EUR-Lex, extraits TXT et DOCX), les copies DOCX de la recommandation CNIL déjà présente en PDF, les traductions anglaises des fiches CNIL, et les pages de catalogue sans contenu (fiche op.europa.eu, index des FAQ de la Commission).
- **Corpus bilingue** : 5 documents en anglais (Commission européenne, CNIL), signalés par le champ `langue` de `sources.json`. Le modèle d'embedding doit donc être multilingue (bge-m3 ou multilingual-e5).
