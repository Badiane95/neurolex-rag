import config
import hybride
import rag


def test_tokeniser():
    assert hybride.tokeniser("Le Règlement de l'IA") == ["reglement", "ia"]


def test_bm25_trouve_le_mot_exact():
    textes = ["Le règlement 2026/1744 modifie le texte.", "Les amendes sont élevées.", "Le calendrier du règlement."]
    index = hybride.IndexBM25(textes)
    assert index.classer("Quel texte porte le numéro 2026/1744 ?", 3)[0] == 0
    assert index.classer("amendes", 3) == [1]
    assert index.classer("amendes", 3, garder=[True, False, True]) == []


def test_fusion_rrf():
    vecteurs = ["a", "b", "c"]
    bm25 = ["c", "a"]
    resultat = hybride.fusion_rrf([vecteurs, bm25], 2)
    assert [ident for ident, score in resultat] == ["a", "c"]
    assert round(resultat[0][1], 6) == round(1 / (config.RRF_K + 1) + 1 / (config.RRF_K + 2), 6)


def test_recherche_hybride_sur_la_base(base_remplie):
    passages = rag.rechercher("Quel règlement porte le numéro 2026/1744 ?", 2)
    assert len(passages) == 2
    assert passages[0]["doc_id"] == "omnibus"
    assert passages[0]["rang_bm25"] == 1


def test_recherche_filtre_format(base_remplie):
    assert rag.rechercher("amendes", 3, {"format": "pdf"}) == []
    assert len(rag.rechercher("amendes", 3, {"format": "txt"})) == 3


def test_fusion_rrf_avec_poids():
    resultat = hybride.fusion_rrf([["a", "b"], ["b", "a"]], 2, [1, 0.5])
    assert resultat[0][0] == "a"
