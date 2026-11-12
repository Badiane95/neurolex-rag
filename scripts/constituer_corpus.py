"""
Constitution du corpus NeuroLex RAG - thématique : réglementation de l'IA.

Usage (depuis la racine du projet, venv activé) :
    pip install -r requirements.txt
    python scripts/constituer_corpus.py

Résultat :
    data/raw/pdf/   documents PDF téléchargés
    data/raw/html/  pages HTML téléchargées
    data/raw/docx/  documents Word générés à partir de PDF ou de pages HTML
    data/raw/txt/   articles Wikipédia en texte brut (API officielle)
    data/sources.json  liste des sources (URL, date, licence, format, statut)
"""

import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

import pdfplumber
import requests
import trafilatura
from bs4 import BeautifulSoup
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TMP = ROOT / "data" / "_tmp"
SOURCES_JSON = ROOT / "data" / "sources.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) NeuroLexRAG/1.0 (projet etudiant M1)",
    "Accept-Language": "fr-FR,fr;q=0.9",
}

LIC_UE = "Réutilisation autorisée (décision 2011/833/UE)"
LIC_FR = "Information publique réutilisable (Licence Ouverte / CRPA L321-1) - à vérifier"
LIC_CNIL = "Information publique CNIL - réutilisation à vérifier sur cnil.fr"
LIC_COE = "Texte officiel du Conseil de l'Europe - reproduction à vérifier"
LIC_UNESCO = "CC BY-NC-SA 3.0 IGO"
LIC_ARXIV = "arXiv - licence à vérifier sur la page abs"
LIC_WIKI = "CC BY-SA 4.0"

# fmt = format final dans data/raw ; src = format téléchargé
SOURCES = [
    # ---------- PDF ----------
    dict(id="ue_ria_consolide_2026", fmt="pdf", src="pdf", lic=LIC_UE,
         titre="Règlement (UE) 2024/1689 sur l'IA - version consolidée au 27/07/2026 (EUR-Lex)",
         url="https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/fra/pdf"),
    dict(id="ue_omnibus_ia_2026", fmt="pdf", src="pdf", lic=LIC_UE,
         titre="Règlement omnibus numérique sur l'IA - texte adopté PE-CONS 30/26 (Conseil de l'UE)",
         url="https://data.consilium.europa.eu/doc/document/PE-30-2026-INIT/fr/pdf"),
    dict(id="ue_rapport_art112_2026", fmt="pdf", src="pdf", lic=LIC_UE,
         titre="Rapport de la Commission COM(2026) 234 - réexamen des pratiques interdites et de l'annexe III",
         url="https://data.consilium.europa.eu/doc/document/ST-9543-2026-INIT/fr/pdf"),
    dict(id="cnil_recommandation_ia_lot1_2024", fmt="pdf", src="pdf", lic=LIC_CNIL,
         titre="CNIL - Recommandation sur l'application du RGPD au développement des systèmes d'IA (2024)",
         url="https://www.cnil.fr/sites/cnil/files/2024-04/recommandation_sur_l_application_du_rgpd_au_developpement_des_systemes_d_intelligence_artificielle_1.pdf"),
    dict(id="cnil_webinaire_fiches_ia_2024", fmt="pdf", src="pdf", lic=LIC_CNIL,
         titre="CNIL - Webinaire du 23 avril 2024 sur les premières fiches pratiques IA",
         url="https://www.cnil.fr/sites/cnil/files/2024-04/webinaire_fiches_ia.pdf"),
    dict(id="cnil_synthese_annotation_securite_2025", fmt="pdf", src="pdf", lic=LIC_CNIL,
         titre="CNIL - Synthèse de la consultation sur l'annotation et la sécurité des systèmes d'IA (2025)",
         url="https://cnil.fr/sites/default/files/2025-07/synthese_des_reponses_annotation_et_securite-ia_0.pdf"),
    dict(id="fr_rapport_villani_2018", fmt="pdf", src="pdf", lic=LIC_FR,
         titre="Rapport Villani - Donner un sens à l'intelligence artificielle (2018)",
         url="https://www.vie-publique.fr/files/rapport/pdf/184000159.pdf"),
    dict(id="fr_conseil_etat_ia_action_publique_2022", fmt="pdf", src="pdf", lic=LIC_FR,
         titre="Conseil d'État - IA et action publique : construire la confiance, servir la performance (2022)",
         url="https://medias.vie-publique.fr/data_storage_s3/rapport/pdf/288900.pdf"),
    dict(id="fr_an_audition_commission_ia_2024", fmt="pdf", src="pdf", lic=LIC_FR,
         titre="OPECST - Audition des co-présidents de la Commission de l'IA (26 mars 2024)",
         url="https://questions.assemblee-nationale.fr/dyn/16/comptes-rendus/ots/l16ots2324188_compte-rendu.pdf"),
    dict(id="fr_opecst_rapport_ia_2024", fmt="pdf", src="pdf", lic=LIC_FR,
         titre="OPECST - Rapport sur les nouveaux développements de l'IA (novembre 2024)",
         url="https://www.senat.fr/rap/r24-170/r24-1701.pdf"),
    dict(id="fr_senat_creation_ia_2025", fmt="pdf", src="pdf", lic=LIC_FR,
         titre="Sénat - Rapport Création et IA : de la prédation au partage de la valeur (2025)",
         url="https://www.senat.fr/rap/r24-842/r24-8421.pdf"),
    dict(id="fr_cspla_rapport_template_2024", fmt="pdf", src="pdf", lic=LIC_FR,
         titre="CSPLA - Rapport de mission sur la mise en œuvre du RIA (« template »)",
         url="https://www.vie-publique.fr/files/rapport/pdf/296595.pdf"),
    dict(id="unesco_recommandation_ethique_ia_2021", fmt="pdf", src="pdf", lic=LIC_UNESCO,
         titre="UNESCO - Recommandation sur l'éthique de l'intelligence artificielle (2021)",
         url="https://digitallibrary.un.org/record/4062376/files/1416674-FR.pdf"),
    dict(id="coe_convention_cadre_ia_2024", fmt="pdf", src="pdf", lic=LIC_COE,
         titre="Conseil de l'Europe - Convention-cadre sur l'IA, les droits de l'homme, la démocratie et l'État de droit (STCE 225)",
         url="https://rm.coe.int/1680afae3d"),
    dict(id="coe_rapport_explicatif_convention_2024", fmt="pdf", src="pdf", lic=LIC_COE,
         titre="Conseil de l'Europe - Rapport explicatif de la Convention-cadre sur l'IA",
         url="https://rm.coe.int/1680afae68"),
    dict(id="arxiv_hodac_decryptage_ai_act_2024", fmt="pdf", src="pdf", lic=LIC_ARXIV,
         titre="M. Ho-Dac - Premier décryptage du règlement européen sur l'IA (arXiv 2408.08318)",
         url="https://arxiv.org/pdf/2408.08318"),

    # ---------- HTML ----------
    dict(id="cnil_qr_entree_vigueur_ria", fmt="html", src="html", lic=LIC_CNIL,
         titre="CNIL - Entrée en vigueur du règlement européen sur l'IA : premières questions-réponses",
         url="https://cnil.fr/fr/entree-en-vigueur-du-reglement-europeen-sur-lia-les-premieres-questions-reponses-de-la-cnil"),
    dict(id="cnil_premieres_recommandations_2024", fmt="html", src="html", lic=LIC_CNIL,
         titre="CNIL - Premières recommandations sur le développement des systèmes d'IA (8 avril 2024)",
         url="https://www.cnil.fr/fr/ia-la-cnil-publie-ses-premieres-recommandations-sur-le-developpement-des-systemes-dintelligence"),
    dict(id="cnil_finalisation_recommandations_2025", fmt="html", src="html", lic=LIC_CNIL,
         titre="CNIL - Finalisation des recommandations sur le développement des systèmes d'IA (juillet 2025)",
         url="https://cnil.fr/fr/ia-finalisation-recommandations-developpement-des-systemes-ia"),
    dict(id="cnil_perimetre_fiches_ia", fmt="html", src="html", lic=LIC_CNIL,
         titre="CNIL - Quel est le périmètre des fiches pratiques sur l'IA ?",
         url="https://cnil.fr/fr/node/164327"),
    dict(id="viepublique_fiche_ria", fmt="html", src="html", lic=LIC_FR,
         titre="Vie-publique.fr - Le règlement européen sur l'intelligence artificielle",
         url="https://www.vie-publique.fr/node/292157"),
    dict(id="conseil_etat_actu_ia_service_public", fmt="html", src="html", lic=LIC_FR,
         titre="Conseil d'État - S'engager dans l'IA pour un meilleur service public",
         url="https://conseil-etat.fr/actualites/s-engager-dans-l-intelligence-artificielle-pour-un-meilleur-service-public"),
    dict(id="gouv_25_recommandations_ia", fmt="html", src="html", lic=LIC_FR,
         titre="info.gouv.fr - 25 recommandations pour l'IA en France",
         url="https://www.info.gouv.fr/actualite/25-recommandations-pour-lia-en-france"),
    dict(id="mesr_strategie_nationale_ia", fmt="html", src="html", lic=LIC_FR,
         titre="Ministère de l'Enseignement supérieur - La stratégie française en IA",
         url="https://www.enseignementsup-recherche.gouv.fr/cid136649/la-strategie-nationale-de-recherche-en-intelligence-artificielle.html"),
    dict(id="ce_actu_entree_vigueur_ria", fmt="html", src="html", lic=LIC_UE,
         titre="Commission européenne - Entrée en vigueur du règlement sur l'IA (1er août 2024)",
         url="https://commission.europa.eu/news-and-media/news/ai-act-enters-force-2024-08-01_fr"),
    dict(id="ce_premieres_regles_applicables_2025", fmt="html", src="html", lic=LIC_UE,
         titre="Commission européenne - Les premières règles de la législation sur l'IA sont applicables (2025)",
         url="https://digital-strategy.ec.europa.eu/fr/news/first-rules-artificial-intelligence-act-are-now-applicable"),
    dict(id="coe_page_cai_convention", fmt="html", src="html", lic=LIC_COE,
         titre="Conseil de l'Europe - Comité sur l'IA et Convention-cadre",
         url="https://www.coe.int/fr/web/artificial-intelligence/cai"),

    # ---------- DOCX (générés) ----------
    dict(id="ce_communique_entree_vigueur_2024", fmt="docx", src="pdf", lic=LIC_UE,
         titre="Commission européenne - Communiqué IP/24/4123 (converti PDF -> DOCX)",
         url="https://ec.europa.eu/commission/presscorner/api/files/document/print/fr/ip_24_4123/IP_24_4123_FR.pdf"),
    dict(id="senat_synthese_opecst_ia_generatives", fmt="docx", src="pdf", lic=LIC_FR,
         titre="OPECST - Synthèse du rapport sur les IA génératives (converti PDF -> DOCX)",
         url="https://senat.fr/fileadmin/Presse/Documents_pdf/Synthese_IA_generatives.pdf"),
    dict(id="cnil_ia_se_mettre_en_conformite", fmt="docx", src="html", lic=LIC_CNIL,
         titre="CNIL - IA : comment se mettre en conformité ? (converti HTML -> DOCX)",
         url="https://cnil.fr/fr/ia-comment-se-mettre-en-conformite"),
    dict(id="consilium_politique_ia", fmt="docx", src="html", lic=LIC_UE,
         titre="Conseil de l'UE - Politique en matière d'intelligence artificielle (converti HTML -> DOCX)",
         url="https://www.consilium.europa.eu/fr/policies/artificial-intelligence/"),

    # ---------- Ajouts (liste complémentaire) ----------
    dict(id="ce_fiche_ai_act_en", fmt="pdf", src="pdf", lic=LIC_UE, lang="en",
         titre="European Commission - AI Act, fiche officielle (printable PDF)",
         url="https://digital-strategy.ec.europa.eu/en/node/9745/printable/pdf"),
    dict(id="linc_dossier_ia_aide_decision_2024", fmt="pdf", src="pdf", lic=LIC_CNIL,
         titre="CNIL/LINC - Contrôle humain, décisions hybrides : quels enjeux ? (2024)",
         url="https://linc.cnil.fr/sites/default/files/2024-10/dossier_ia_et_aide_decision.pdf"),
    dict(id="ce_cadre_reglementaire_ia_en", fmt="html", src="html", lic=LIC_UE, lang="en",
         titre="European Commission - AI Act (regulatory framework for AI)",
         url="https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai"),
    dict(id="ce_navigating_ai_act_en", fmt="html", src="html", lic=LIC_UE, lang="en",
         titre="European Commission - Navigating the AI Act (FAQ)",
         url="https://digital-strategy.ec.europa.eu/en/faqs/navigating-ai-act"),
    dict(id="cnil_fiches_pratiques_ia", fmt="html", src="html", lic=LIC_CNIL,
         titre="CNIL - Les fiches pratiques IA",
         url="https://www.cnil.fr/fr/les-fiches-pratiques-ia"),
    dict(id="cnil_ethique_ia", fmt="html", src="html", lic=LIC_CNIL,
         titre="CNIL - Éthique et intelligence artificielle",
         url="https://www.cnil.fr/fr/ethique-et-intelligence-artificielle"),
    dict(id="cnil_rapport_annuel_2024", fmt="docx", src="pdf", lic=LIC_CNIL,
         titre="CNIL - Rapport annuel 2024 (converti PDF -> DOCX)",
         url="https://www.cnil.fr/sites/cnil/files/2025-04/rapport_annuel_2024.pdf",
         url_secours="https://cnil.fr/sites/default/files/2025-04/rapport_annuel_2024.pdf"),
    dict(id="cnil_rapport_garder_la_main_2017", fmt="docx", src="html", lic=LIC_CNIL,
         titre="CNIL - Comment permettre à l'Homme de garder la main ? (2017, converti -> DOCX)",
         url="https://www.cnil.fr/fr/comment-permettre-lhomme-de-garder-la-main-rapport-sur-les-enjeux-ethiques-des-algorithmes-et-de",
         suivre_pdf="garder"),
    dict(id="cnil_qr_ia_generative_en", fmt="txt", src="html", lic=LIC_CNIL, lang="en",
         titre="CNIL - Q&A on the use of generative AI systems (export texte brut)",
         url="https://www.cnil.fr/en/cnils-qa-use-generative-ai-systems"),
    dict(id="cnil_poursuit_travaux_ia", fmt="txt", src="html", lic=LIC_CNIL,
         titre="CNIL - L'IA : la CNIL poursuit ses travaux pour une IA innovante et respectueuse de la vie privée (export texte brut)",
         url="https://cnil.fr/fr/node/165792"),
    dict(id="ai_act_service_desk_faq_en", fmt="txt", src="html", lic=LIC_UE, lang="en",
         titre="AI Act Service Desk - FAQ (export texte brut)",
         url="https://ai-act-service-desk.ec.europa.eu/en/faq"),

    # ---------- TXT (API Wikipédia, texte brut) ----------
    dict(id="wiki_reglement_ia", fmt="txt", src="wiki", lic=LIC_WIKI,
         titre="Wikipédia - Règlement européen sur l'intelligence artificielle",
         wiki=["Règlement sur l'intelligence artificielle", "AI Act"],
         search="règlement européen intelligence artificielle 2024/1689"),
    dict(id="wiki_ethique_ia", fmt="txt", src="wiki", lic=LIC_WIKI,
         titre="Wikipédia - Éthique de l'intelligence artificielle",
         wiki=["Éthique de l'intelligence artificielle"], search="éthique de l'intelligence artificielle"),
    dict(id="wiki_rgpd", fmt="txt", src="wiki", lic=LIC_WIKI,
         titre="Wikipédia - Règlement général sur la protection des données",
         wiki=["Règlement général sur la protection des données"], search="RGPD règlement général protection des données"),
    dict(id="wiki_ia_generative", fmt="txt", src="wiki", lic=LIC_WIKI,
         titre="Wikipédia - Intelligence artificielle générative",
         wiki=["Intelligence artificielle générative"], search="intelligence artificielle générative"),
    dict(id="wiki_convention_cadre_coe_ia", fmt="txt", src="wiki", lic=LIC_WIKI,
         titre="Wikipédia - Convention-cadre du Conseil de l'Europe sur l'IA",
         wiki=["Convention-cadre sur l'intelligence artificielle"],
         search="convention-cadre Conseil de l'Europe intelligence artificielle droits de l'homme"),
]


def get(url, **kw):
    for essai in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if essai == 2:
                raise
            time.sleep(2 * (essai + 1))


def telecharger_pdf(url, dest):
    r = get(url)
    if not r.content.startswith(b"%PDF"):
        raise ValueError("la réponse n'est pas un PDF (page de protection anti-bot ?)")
    dest.write_bytes(r.content)


def telecharger_html(url, dest):
    r = get(url)
    r.encoding = r.apparent_encoding if not r.encoding else r.encoding
    if "html" not in r.headers.get("Content-Type", "text/html"):
        raise ValueError("la réponse n'est pas du HTML")
    dest.write_text(r.text, encoding="utf-8")


def wiki_texte(titres, recherche):
    api = "https://fr.wikipedia.org/w/api.php"
    base = dict(action="query", prop="extracts", explaintext=1, redirects=1, format="json")
    for t in titres:
        pages = get(api, params={**base, "titles": t}).json()["query"]["pages"]
        page = next(iter(pages.values()))
        if "missing" not in page and page.get("extract"):
            return page["title"], page["extract"]
    res = get(api, params=dict(action="query", list="search", srsearch=recherche,
                               srlimit=1, format="json")).json()
    hits = res["query"]["search"]
    if not hits:
        raise ValueError("aucun article trouvé")
    titre = hits[0]["title"]
    pages = get(api, params={**base, "titles": titre}).json()["query"]["pages"]
    return titre, next(iter(pages.values()))["extract"]


def nettoyer(t):
    t = t.replace(" ", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def pdf_vers_docx(pdf, dest, titre):
    doc = Document()
    doc.add_heading(titre, level=1)
    with pdfplumber.open(pdf) as p:
        for i, page in enumerate(p.pages, start=1):
            texte = nettoyer(page.extract_text() or "")
            if not texte:
                continue
            for para in texte.split("\n\n"):
                doc.add_paragraph(para.replace("\n", " "))
            if i < len(p.pages):
                doc.add_page_break()
    doc.save(dest)


def html_vers_docx(html, dest, titre):
    md = trafilatura.extract(html, output_format="markdown", include_tables=False,
                             include_comments=False, favor_precision=True)
    if not md:
        md = BeautifulSoup(html, "html.parser").get_text("\n")
    doc = Document()
    doc.add_heading(titre, level=1)
    for ligne in nettoyer(md).split("\n"):
        ligne = ligne.strip()
        if not ligne:
            continue
        m = re.match(r"^(#{1,4})\s+(.*)", ligne)
        if m:
            doc.add_heading(m.group(2), level=min(len(m.group(1)) + 1, 4))
        elif re.match(r"^[-*]\s+", ligne):
            doc.add_paragraph(re.sub(r"^[-*]\s+", "", ligne), style="List Bullet")
        else:
            doc.add_paragraph(re.sub(r"\*\*|__", "", ligne))
    doc.save(dest)


def html_vers_txt(html, dest, titre):
    texte = trafilatura.extract(html, include_tables=True, include_comments=False)
    if not texte or len(texte) < 500:
        raise ValueError("texte trop court : page probablement générée en JavaScript, "
                         "copie le texte à la main depuis le navigateur")
    dest.write_text(f"{titre}\n\n{nettoyer(texte)}\n", encoding="utf-8")


def lien_pdf(html, url_page, mot_cle):
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if ".pdf" in href.lower() and mot_cle in (href + a.get_text()).lower():
            return urljoin(url_page, href)
    return None


def telecharger_pdf_avec_secours(s, dest):
    try:
        telecharger_pdf(s["url"], dest)
    except Exception:
        if not s.get("url_secours"):
            raise
        telecharger_pdf(s["url_secours"], dest)
        s["url"] = s["url_secours"]


def traiter(s):
    dossier = RAW / s["fmt"]
    dossier.mkdir(parents=True, exist_ok=True)
    dest = dossier / f"{s['id']}.{s['fmt']}"
    if dest.exists() and dest.stat().st_size > 0:
        return dest, "déjà présent"

    if s["src"] == "wiki":
        titre, texte = wiki_texte(s["wiki"], s["search"])
        s["url"] = "https://fr.wikipedia.org/wiki/" + titre.replace(" ", "_")
        dest.write_text(f"{titre}\n\n{nettoyer(texte)}\n", encoding="utf-8")
        return dest, "ok"

    TMP.mkdir(parents=True, exist_ok=True)
    if s["fmt"] == s["src"] == "pdf":
        telecharger_pdf_avec_secours(s, dest)
    elif s["fmt"] == s["src"] == "html":
        telecharger_html(s["url"], dest)
    elif s["fmt"] == "docx" and s["src"] == "pdf":
        tmp = TMP / f"{s['id']}.pdf"
        telecharger_pdf_avec_secours(s, tmp)
        pdf_vers_docx(tmp, dest, s["titre"])
    elif s["fmt"] == "docx" and s["src"] == "html":
        r = get(s["url"])
        pdf = lien_pdf(r.text, s["url"], s["suivre_pdf"]) if s.get("suivre_pdf") else None
        if pdf:
            tmp = TMP / f"{s['id']}.pdf"
            telecharger_pdf(pdf, tmp)
            pdf_vers_docx(tmp, dest, s["titre"])
            s["url_pdf"] = pdf
        else:
            html_vers_docx(r.text, dest, s["titre"])
    elif s["fmt"] == "txt" and s["src"] == "html":
        r = get(s["url"])
        html_vers_txt(r.text, dest, s["titre"])
    return dest, "ok"


def main():
    aujourd_hui = date.today().isoformat()
    resultats, echecs = [], []
    for s in SOURCES:
        try:
            dest, statut = traiter(s)
            print(f"[{statut:>12}] {dest.relative_to(ROOT)}")
        except Exception as e:
            dest, statut = None, f"échec : {e}"
            echecs.append(s)
            print(f"[{'ÉCHEC':>12}] {s['id']} -> {e}")
        resultats.append({
            "id": s["id"],
            "titre": s["titre"],
            "url": s.get("url"),
            "url_pdf_converti": s.get("url_pdf"),
            "langue": s.get("lang", "fr"),
            "format": s["fmt"],
            "format_origine": s["src"] if s["src"] != "wiki" else "wikipedia-api",
            "converti": s["fmt"] != s["src"] and s["src"] != "wiki",
            "fichier": str(dest.relative_to(ROOT)) if dest else None,
            "date_collecte": aujourd_hui,
            "licence": s["lic"],
            "statut": statut,
        })
        time.sleep(1)

    SOURCES_JSON.parent.mkdir(parents=True, exist_ok=True)
    SOURCES_JSON.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")

    par_format = {}
    for r in resultats:
        if r["fichier"]:
            par_format[r["format"]] = par_format.get(r["format"], 0) + 1
    print(f"\n{sum(par_format.values())} documents prêts : {par_format}")
    print(f"Liste des sources : {SOURCES_JSON.relative_to(ROOT)}")
    if echecs:
        print(f"\n{len(echecs)} échec(s). Télécharge-les à la main depuis ton navigateur "
              "et place-les dans data/raw/<format>/ avec le nom indiqué :")
        for s in echecs:
            print(f"  - data/raw/{s['fmt']}/{s['id']}.{s['fmt']}  <-  {s.get('url')}")
        sys.exit(1)


if __name__ == "__main__":
    main()
