"""
Étape 2 - Pipeline de parsing et de prétraitement.

Lit tous les fichiers de data/raw/{pdf,html,docx,txt}, extrait le texte,
le nettoie et l'exporte dans un format unifié :

    data/processed/corpus.jsonl          une ligne = une page (PDF, DOCX converti) ou un document entier
    data/processed/rapport_parsing.json  statistiques par document

Usage :
    python src/parsing.py
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pdfplumber
import trafilatura
from bs4 import BeautifulSoup
from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SOURCES_JSON = ROOT / "data" / "sources.json"

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
FIN_DE_PHRASE = tuple(".!?:;»")
DEBUT_LISTE = re.compile(r"^([•\-–—*▪●◦]|\d+[.)]|[a-z][.)]|\(\w{1,3}\))\s")
NUMERO_PAGE = re.compile(
    r"^(page\s*)?[-–—\s]*\d{1,4}\s*([/|]\s*\d{1,4}|sur\s*\d{1,4})?[-–—\s]*$", re.IGNORECASE)


# ---------------------------------------------------------------- nettoyage

def normaliser(texte):
    texte = unicodedata.normalize("NFC", texte)
    for lig, rempl in LIGATURES.items():
        texte = texte.replace(lig, rempl)
    texte = texte.replace(" ", " ").replace(" ", " ").replace("­", "")
    texte = texte.replace("’", "'").replace("\r\n", "\n").replace("\r", "\n")
    texte = re.sub(r"[​-‍﻿]", "", texte)
    return texte


def recoller_lignes(texte):
    texte = re.sub(r"(\w)-\n(\w)", r"\1\2", texte)
    lignes = [l.strip() for l in texte.split("\n")]
    blocs, courant = [], ""
    for ligne in lignes:
        if not ligne:
            if courant:
                blocs.append(courant)
                courant = ""
            continue
        if not courant:
            courant = ligne
        elif courant.endswith(FIN_DE_PHRASE) or DEBUT_LISTE.match(ligne):
            blocs.append(courant)
            courant = ligne
        else:
            courant += " " + ligne
    if courant:
        blocs.append(courant)
    return "\n".join(blocs)


def nettoyer(texte, recoller=True):
    texte = normaliser(texte)
    texte = "\n".join(l for l in texte.split("\n") if not NUMERO_PAGE.match(l.strip()))
    if recoller:
        texte = recoller_lignes(texte)
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r" +([,.])", r"\1", texte)
    texte = re.sub(r"\.{4,}", "...", texte)
    texte = re.sub(r"\n{2,}", "\n", texte)
    return texte.strip()


# ---------------------------------------------------------------- PDF

def signature(ligne):
    return re.sub(r"\d+", "#", ligne.strip().lower())


def lignes_repetees(pages, nb_bord=2, seuil=0.5):
    if len(pages) < 4:
        return set()
    compteur = Counter()
    for texte in pages:
        lignes = [l for l in texte.split("\n") if l.strip()]
        bords = set(signature(l) for l in lignes[:nb_bord] + lignes[-nb_bord:])
        compteur.update(bords)
    return {sig for sig, n in compteur.items() if n >= seuil * len(pages) and sig}


def parser_pdf(chemin):
    with pdfplumber.open(chemin) as pdf:
        brut = [p.extract_text() or "" for p in pdf.pages]
    repetees = lignes_repetees(brut)
    pages, retirees = [], 0
    for numero, texte in enumerate(brut, start=1):
        gardees = []
        for ligne in texte.split("\n"):
            if signature(ligne) in repetees:
                retirees += 1
            else:
                gardees.append(ligne)
        pages.append((numero, nettoyer("\n".join(gardees))))
    return pages, {"entetes_pieds_retires": retirees, "signatures_repetees": len(repetees)}


# ---------------------------------------------------------------- HTML

def parser_html(chemin):
    html = chemin.read_text(encoding="utf-8", errors="replace")
    texte = trafilatura.extract(html, output_format="txt", include_tables=True,
                                include_comments=False, favor_recall=True)
    methode = "trafilatura"
    if not texte or len(texte) < 300:
        soup = BeautifulSoup(html, "html.parser")
        for balise in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
            balise.decompose()
        cible = soup.find("main") or soup.find("article") or soup.body or soup
        texte = cible.get_text("\n")
        methode = "beautifulsoup"
    return [(None, nettoyer(texte, recoller=False))], {"methode": methode}


# ---------------------------------------------------------------- DOCX

def parser_docx(chemin):
    doc = Document(chemin)
    pages, page, courant = [], 1, []
    for bloc in doc.element.body.iterchildren():
        if bloc.tag == qn("w:p"):
            texte = "".join(t.text or "" for t in bloc.iter(qn("w:t")))
            saut = any(br.get(qn("w:type")) == "page" for br in bloc.iter(qn("w:br")))
            if texte.strip():
                courant.append(texte)
            if saut:
                pages.append((page, "\n".join(courant)))
                page, courant = page + 1, []
        elif bloc.tag == qn("w:tbl"):
            for ligne in bloc.iter(qn("w:tr")):
                cellules = ["".join(t.text or "" for t in c.iter(qn("w:t"))) for c in ligne.iter(qn("w:tc"))]
                courant.append(" | ".join(c.strip() for c in cellules))
    pages.append((page, "\n".join(courant)))
    pages = [(n, nettoyer(t, recoller=False)) for n, t in pages]
    pages = [(n, t) for n, t in pages if t]
    if len(pages) == 1:
        pages = [(None, pages[0][1])]
    return pages, {"pages_detectees": len(pages)}


# ---------------------------------------------------------------- TXT

def lire_texte(chemin):
    donnees = chemin.read_bytes()
    for encodage in ("utf-8", "cp1252", "latin-1"):
        try:
            return donnees.decode(encodage), encodage
        except UnicodeDecodeError:
            continue


def parser_txt(chemin):
    texte, encodage = lire_texte(chemin)
    texte = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", texte, flags=re.MULTILINE)
    return [(None, nettoyer(texte, recoller=False))], {"encodage": encodage}


PARSEURS = {".pdf": parser_pdf, ".html": parser_html, ".htm": parser_html,
            ".docx": parser_docx, ".txt": parser_txt}
FORMATS = {".pdf": "pdf", ".html": "html", ".htm": "html", ".docx": "docx", ".txt": "txt"}


# ---------------------------------------------------------------- pipeline

def charger_metadonnees():
    if not SOURCES_JSON.exists():
        return {}
    sources = json.loads(SOURCES_JSON.read_text(encoding="utf-8"))
    return {s["id"]: s for s in sources}


def chemin_affiche(chemin):
    try:
        return str(chemin.resolve().relative_to(ROOT))
    except ValueError:
        return str(chemin)


def parser_dossier(dossier=RAW, verbeux=True):
    """Parse tous les fichiers supportés d'un dossier. Renvoie (enregistrements, rapport)."""
    dossier = Path(dossier)
    meta = charger_metadonnees()
    fichiers = sorted(f for f in dossier.rglob("*") if f.suffix.lower() in PARSEURS)
    enregistrements, rapport = [], []

    for chemin in fichiers:
        doc_id = chemin.stem
        m = meta.get(doc_id, {})
        try:
            pages, infos = PARSEURS[chemin.suffix.lower()](chemin)
        except Exception as e:
            if verbeux:
                print(f"[ÉCHEC] {chemin_affiche(chemin)} -> {e}")
            rapport.append({"doc_id": doc_id, "statut": f"échec : {e}"})
            continue

        vides = sum(1 for _, t in pages if len(t) < 30)
        for page, texte in pages:
            if not texte:
                continue
            enregistrements.append({
                "doc_id": doc_id,
                "fichier": chemin_affiche(chemin),
                "format": FORMATS[chemin.suffix.lower()],
                "format_origine": m.get("format_origine"),
                "titre": m.get("titre", doc_id),
                "url": m.get("url_page") or m.get("url"),  # page de présentation si le lien direct est peu fiable
                "langue": m.get("langue", "fr"),
                "date_collecte": m.get("date_collecte"),
                "page": page,
                "texte": texte,
                "nb_caracteres": len(texte),
            })
        nb_car = sum(len(t) for _, t in pages)
        rapport.append({"doc_id": doc_id, "format": FORMATS[chemin.suffix.lower()],
                        "unites": len(pages), "pages_quasi_vides": vides,
                        "nb_caracteres": nb_car, "statut": "ok", **infos})
        alerte = ""
        if len(pages) > 1 and vides > len(pages) / 2:
            alerte = "  <- plus de la moitié des pages sont vides : PDF scanné ?"
        elif nb_car < 1000:
            alerte = "  <- très peu de texte extrait, à vérifier"
        if verbeux:
            print(f"[ok] {chemin_affiche(chemin)}  {len(pages)} unité(s), {nb_car} caractères{alerte}")
    return enregistrements, rapport


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    enregistrements, rapport = parser_dossier(RAW)

    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
        for e in enregistrements:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (OUT / "rapport_parsing.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")

    par_format = Counter(r["format"] for r in rapport if r.get("statut") == "ok")
    print(f"\n{len(rapport)} documents, {len(enregistrements)} unités de texte, "
          f"{sum(e['nb_caracteres'] for e in enregistrements)} caractères - {dict(par_format)}")
    print(f"Export : {(OUT / 'corpus.jsonl').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
