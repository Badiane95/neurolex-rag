"""
Étape 3a - Découpage des textes en passages (chunks) avec chevauchement.

Deux stratégies :
  - fixe     : fenêtres de N caractères, sans tenir compte du texte (référence de comparaison) ;
  - recursif : coupe d'abord sur les sauts de ligne, puis les fins de phrase, puis les espaces,
               pour ne jamais couper au milieu d'un mot et rarement au milieu d'une phrase.

Chaque passage garde les métadonnées de sa page (fichier, page, format, titre, url).

Le texte vectorisé (embedding et BM25) est précédé du titre du document : beaucoup de passages
ne nomment pas leur document (aucun passage du rapport Villani ne contient « Villani »).
Le champ "texte" reste le passage d'origine, affiché et injecté dans le prompt.

Usage :
    python src/chunking.py                               # paramètres de config.py
    python src/chunking.py --strategie fixe --taille 500 --chevauchement 100
"""

import argparse
import json
import re
import statistics

import config

SEPARATEURS = ["\n", ". ", "? ", "! ", "; ", ", ", " "]
FIN_PHRASE = re.compile(r"[.!?»:;)\]]\s*$")


def decouper_fixe(texte, taille, chevauchement):
    pas = taille - chevauchement
    morceaux, debut = [], 0
    while debut < len(texte):
        morceaux.append(texte[debut:debut + taille])
        if debut + taille >= len(texte):
            break
        debut += pas
    return morceaux


def scinder(texte, taille, separateurs):
    """Coupe récursivement un texte en segments <= taille, en préférant les séparateurs forts."""
    if len(texte) <= taille:
        return [texte]
    for i, sep in enumerate(separateurs):
        if sep not in texte:
            continue
        parties = texte.split(sep)
        segments = [p + sep for p in parties[:-1]] + [parties[-1]]
        resultat = []
        for seg in segments:
            if len(seg) <= taille:
                resultat.append(seg)
            else:
                resultat.extend(scinder(seg, taille, separateurs[i + 1:]))
        return resultat
    return [texte[i:i + taille] for i in range(0, len(texte), taille)]


def decouper_recursif(texte, taille, chevauchement):
    segments = [s for s in scinder(texte, taille, SEPARATEURS) if s.strip()]
    morceaux, courant = [], []
    longueur = 0
    for seg in segments:
        if courant and longueur + len(seg) > taille:
            morceaux.append("".join(courant))
            # chevauchement : on reprend les derniers segments entiers du passage précédent
            reprise, lg = [], 0
            for s in reversed(courant):
                if lg + len(s) > chevauchement:
                    break
                reprise.insert(0, s)
                lg += len(s)
            # la reprise + le segment suivant ne doivent pas dépasser la taille
            while reprise and lg + len(seg) > taille:
                lg -= len(reprise.pop(0))
            courant, longueur = reprise, lg
        courant.append(seg)
        longueur += len(seg)
    if courant:
        morceaux.append("".join(courant))
    return morceaux


STRATEGIES = {"fixe": decouper_fixe, "recursif": decouper_recursif}


def texte_a_vectoriser(titre, texte):
    # on retire les mentions techniques du titre : « (converti PDF -> DOCX) », « (export texte brut) »
    titre = re.sub(r"\s*\((converti|export)[^)]*\)", "", titre or "")
    return f"{titre}\n{texte}" if titre else texte


def decouper_corpus(enregistrements, strategie=None, taille=None, chevauchement=None):
    strategie = strategie or config.CHUNK_STRATEGIE
    taille = taille or config.CHUNK_TAILLE
    chevauchement = config.CHUNK_CHEVAUCHEMENT if chevauchement is None else chevauchement
    if chevauchement >= taille:
        raise ValueError("le chevauchement doit être plus petit que la taille")
    fonction = STRATEGIES[strategie]

    chunks = []
    for e in enregistrements:
        page = e.get("page")
        for i, morceau in enumerate(fonction(e["texte"], taille, chevauchement)):
            morceau = morceau.strip()
            if len(morceau) < config.CHUNK_MIN:
                continue
            chunks.append({
                "id": f"{e['doc_id']}::p{page if page is not None else 0}::c{i}",
                "doc_id": e["doc_id"],
                "fichier": e["fichier"],
                "format": e["format"],
                "titre": e.get("titre") or e["doc_id"],
                "url": e.get("url"),
                "langue": e.get("langue", "fr"),
                "page": page,
                "texte": morceau,
                "nb_caracteres": len(morceau),
            })
    return chunks


def statistiques(chunks):
    longueurs = [c["nb_caracteres"] for c in chunks]
    if not longueurs:
        return {"nb_chunks": 0}
    coupes = sum(1 for c in chunks if not FIN_PHRASE.search(c["texte"]))
    return {
        "nb_chunks": len(chunks),
        "longueur_moyenne": round(statistics.mean(longueurs)),
        "longueur_mediane": round(statistics.median(longueurs)),
        "longueur_min": min(longueurs),
        "longueur_max": max(longueurs),
        "pct_coupe_milieu_phrase": round(100 * coupes / len(chunks), 1),
    }


def charger_corpus():
    chemin = config.PROCESSED / "corpus.jsonl"
    if not chemin.exists():
        raise SystemExit("data/processed/corpus.jsonl absent : lance d'abord python src/parsing.py")
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def ecrire_jsonl(chemin, lignes):
    with open(chemin, "w", encoding="utf-8") as f:
        for l in lignes:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategie", choices=STRATEGIES, default=config.CHUNK_STRATEGIE)
    p.add_argument("--taille", type=int, default=config.CHUNK_TAILLE)
    p.add_argument("--chevauchement", type=int, default=config.CHUNK_CHEVAUCHEMENT)
    a = p.parse_args()

    chunks = decouper_corpus(charger_corpus(), a.strategie, a.taille, a.chevauchement)
    ecrire_jsonl(config.PROCESSED / "chunks.jsonl", chunks)
    stats = {"strategie": a.strategie, "taille": a.taille, "chevauchement": a.chevauchement,
             **statistiques(chunks)}
    (config.PROCESSED / "stats_chunking.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("Export : data/processed/chunks.jsonl")


if __name__ == "__main__":
    main()
