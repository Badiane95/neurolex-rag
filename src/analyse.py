"""
Étape 7 - Analyse exploratoire du corpus (calculs uniquement, les graphiques sont dans app.py).

Sources lues :
    data/sources.json                    documents collectés (et échecs de collecte)
    data/chroma/                         passages indexés : texte, format, langue, taille
    data/evaluation_avant.json           première évaluation (avant corrections)
    data/processed/evaluation_rag.json   dernière évaluation (python src/evaluer_rag.py)

Lancement seul (affiche les chiffres) : python src/analyse.py
"""

import json
import re
from collections import Counter

import chromadb
import pandas as pd
from chromadb.config import Settings

import config

SOURCES = config.ROOT / "data" / "sources.json"
EVAL_AVANT = config.ROOT / "data" / "evaluation_avant.json"
EVAL_APRES = config.PROCESSED / "evaluation_rag.json"
QUESTIONS = config.ROOT / "data" / "questions_validation.json"
FORMATS = ["pdf", "html", "docx", "txt"]

MOTS_VIDES = set("""
a à afin ai aie aient ainsi alors après assez au aucun aucune aujourd auprès aussi autre autres aux avaient avait
avant avec avoir ayant bien c ça car ce ceci cela celle celles celui cependant certain certaines certains ces cet
cette ceux chaque chez ci comme comment compte concernant contre d dans de des dès deux devrait doit doivent donc
dont du durant elle elles en encore entre est et étaient était été être eu eux fait faire faut font fois hors
il ils j je jusqu l la là le les leur leurs lors lorsqu lorsque lui m ma mais me même mêmes moins mon n ne ni
non nos notamment notre nous on ont ou où par parce parmi pas pendant peu peut peuvent plus plusieurs pour
pourquoi pourrait pourraient qu quand que quel quelle quelles quels qui quoi s sa sans se selon sera seront ses
si sien soit sommes son sont sous sur t ta tant te tel telle telles tels tes toi ton tous tout toute toutes très
tu un une unes uns vers via voire vos votre vous y ainsi ici celle-ci celui-ci afin autant aussi doit
article articles paragraphe point points page pages voir également cas lieu manière notamment ex etc
the of and to in a an is are be by for on or as with that this these those it its from at which not have has
was were will shall may can should would such other any all also their there than into under within where who
""".split())


def client():
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def charger_passages():
    """Un passage par ligne : doc_id, titre, format, langue, page, nb_caracteres, texte."""
    col = client().get_or_create_collection(config.COLLECTION, embedding_function=None)
    lignes = []
    for debut in range(0, col.count(), 2000):
        lot = col.get(limit=2000, offset=debut, include=["metadatas", "documents"])
        for meta, texte in zip(lot["metadatas"], lot["documents"]):
            lignes.append({**meta, "texte": texte})
    return pd.DataFrame(lignes, columns=["doc_id", "titre", "format", "langue", "page", "nb_caracteres", "texte"])


def charger_sources():
    sources = pd.DataFrame(json.loads(SOURCES.read_text(encoding="utf-8")))
    sources["collecte"] = sources["statut"].str.startswith("échec").map({True: "échec", False: "ok"})
    return sources


def par_format(passages):
    t = passages.groupby("format").agg(documents=("doc_id", "nunique"), passages=("doc_id", "size"))
    t = t.reindex(FORMATS).fillna(0).astype(int).reset_index()
    t["part_documents"] = t["documents"] / t["documents"].sum()
    t["part_passages"] = t["passages"] / t["passages"].sum()
    return t


def par_document(passages):
    t = passages.groupby(["doc_id", "format", "titre"]).size().rename("passages").reset_index()
    return t.sort_values("passages", ascending=False).reset_index(drop=True)


def tailles(passages):
    n = passages["nb_caracteres"]
    return {"min": int(n.min()), "mediane": int(n.median()), "moyenne": round(float(n.mean())),
            "p90": int(n.quantile(0.9)), "max": int(n.max()), "cible": config.CHUNK_TAILLE,
            "part_moins_300": float((n < 300).mean())}


def mots(texte):
    for mot in re.findall(r"[a-zà-öø-ÿœæ'’-]+", texte.lower()):
        mot = re.split(r"['’]", mot)[-1].strip("-")
        if len(mot) >= 3 and mot not in MOTS_VIDES:
            yield mot


def mots_cles(passages, n=20):
    """Mots les plus fréquents (hors mots vides) et nombre de documents qui les emploient."""
    frequences, documents = Counter(), {}
    for doc_id, texte in zip(passages["doc_id"], passages["texte"]):
        liste = list(mots(texte))
        frequences.update(liste)
        for mot in set(liste):
            documents.setdefault(mot, set()).add(doc_id)
    # pluriel simple regroupé avec le singulier (systèmes + système), sous la forme la plus fréquente
    for mot in list(frequences):
        singulier = mot[:-1]
        if mot in frequences and mot[-1] in "sx" and singulier in frequences:
            garde, retire = (mot, singulier) if frequences[mot] > frequences[singulier] else (singulier, mot)
            frequences[garde] += frequences.pop(retire)
            documents[garde] |= documents.pop(retire)
    return pd.DataFrame([{"mot": m, "occurrences": f, "documents": len(documents[m])}
                         for m, f in frequences.most_common(n)])


def langues(passages):
    t = passages.groupby("langue").agg(documents=("doc_id", "nunique"), passages=("doc_id", "size"))
    return t.sort_values("documents", ascending=False).reset_index()


def evaluation():
    """Résultat par question : première évaluation et dernière évaluation (None si absente)."""
    questions = {q["id"]: q["question"] for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))}
    avant = {e["id"]: e for e in json.loads(EVAL_AVANT.read_text(encoding="utf-8"))}
    apres = {}
    if EVAL_APRES.exists():
        apres = {r["id"]: r for r in json.loads(EVAL_APRES.read_text(encoding="utf-8"))}
    lignes = []
    for i, question in questions.items():
        r = apres.get(i)
        if r is None:
            cause = None
        elif r["hors_corpus"]:
            cause = "OK" if r["correct"] else "hors corpus raté"
        else:
            cause = r["cause"]
        lignes.append({"id": i, "question": question, "hors_corpus": i not in avant or avant[i]["correct"] is None,
                       "avant": avant.get(i, {}).get("correct"), "note_avant": avant.get(i, {}).get("note", ""),
                       "apres": None if r is None else r["correct"], "cause_apres": cause,
                       "reponse_apres": "" if r is None else r["reponse"]})
    return pd.DataFrame(lignes)


def score(evaluation_df, colonne):
    t = evaluation_df[~evaluation_df["hors_corpus"]][colonne]
    return int((t == True).sum()), int(t.notna().sum())  # noqa: E712 (colonne avec des None)


def main():
    passages, sources = charger_passages(), charger_sources()
    print(f"Sources : {len(sources)} ({(sources['collecte'] == 'ok').sum()} collectées, "
          f"{(sources['collecte'] == 'échec').sum()} échecs)")
    print(f"Passages : {len(passages)} dans {passages['doc_id'].nunique()} documents\n")
    print(par_format(passages).to_string(index=False), "\n")
    print(langues(passages).to_string(index=False), "\n")
    print(par_document(passages)[["doc_id", "format", "passages"]].to_string(index=False), "\n")
    print("Tailles :", tailles(passages), "\n")
    print(mots_cles(passages).to_string(index=False), "\n")
    ev = evaluation()
    print(ev[["id", "avant", "apres", "cause_apres"]].to_string(index=False))
    print("Score avant : {}/{}, après : {}/{}".format(*score(ev, "avant"), *score(ev, "apres")))


if __name__ == "__main__":
    main()
