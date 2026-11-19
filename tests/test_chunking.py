import pytest

from chunking import decouper_corpus, decouper_fixe, decouper_recursif, texte_a_vectoriser

TEXTE = " ".join(f"Phrase numéro {i} du règlement, avec quelques mots de plus pour la longueur." for i in range(200))

PARAGRAPHES = "\n".join(["a" * 80, "b" * 290, "c" * 60, "d" * 280])


def test_fixe_taille_et_chevauchement():
    morceaux = decouper_fixe(TEXTE, 300, 50)
    for m in morceaux:
        assert len(m) <= 300
    for avant, apres in zip(morceaux, morceaux[1:]):
        assert avant[-50:] == apres[:50]
    assert morceaux[-1].endswith("longueur.")


def test_recursif_taille_max():
    for texte in [TEXTE, PARAGRAPHES]:
        for taille, chevauchement in [(300, 50), (300, 100), (600, 100), (1000, 150)]:
            for m in decouper_recursif(texte, taille, chevauchement):
                assert len(m) <= taille


def test_recursif_chevauchement():
    morceaux = decouper_recursif(TEXTE, 300, 100)
    assert len(morceaux) > 5
    for avant, apres in zip(morceaux, morceaux[1:]):
        debut = apres[:40]
        assert debut in avant
        assert len(debut.strip()) > 0


def test_recursif_ne_coupe_pas_les_mots():
    for m in decouper_recursif(TEXTE, 300, 50):
        assert m.strip().split(" ")[0] in TEXTE.split(" ")


def test_recursif_texte_court():
    assert decouper_recursif("Un texte court.", 1000, 150) == ["Un texte court."]


def test_decouper_corpus_metadonnees():
    enregistrements = [
        {"doc_id": "doc", "fichier": "data/raw/pdf/doc.pdf", "format": "pdf", "titre": "Un document",
         "page": 3, "texte": TEXTE},
        {"doc_id": "court", "fichier": "court.txt", "format": "txt", "page": None, "texte": "trop court"},
    ]
    chunks = decouper_corpus(enregistrements, "recursif", 500, 100)
    assert len(chunks) > 1
    assert {c["doc_id"] for c in chunks} == {"doc"}
    assert chunks[0]["page"] == 3
    assert chunks[0]["id"] == "doc::p3::c0"
    assert chunks[0]["nb_caracteres"] == len(chunks[0]["texte"])


def test_chevauchement_trop_grand():
    with pytest.raises(ValueError):
        decouper_corpus([], "recursif", 100, 100)


def test_titre_dans_le_texte_vectorise():
    assert texte_a_vectoriser("Rapport Villani", "Les secteurs") == "Rapport Villani\nLes secteurs"
    assert texte_a_vectoriser("CNIL (converti PDF -> DOCX)", "texte") == "CNIL\ntexte"
    assert texte_a_vectoriser("", "texte") == "texte"
