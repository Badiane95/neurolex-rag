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


def test_coller_retire_le_chevauchement():
    assert hybride.coller("Les amendes sont élevées", "sont élevées pour les fournisseurs") == \
        "Les amendes sont élevées pour les fournisseurs"
    assert hybride.coller("Premier passage.", "Second passage.") == "Premier passage. Second passage."


def test_passages_voisins_elargit_le_texte(base, tmp_path, monkeypatch):
    import indexation
    dossier = tmp_path / "long"
    dossier.mkdir()
    phrases = ["Alpha ouvre la liste des principes de confiance du rapport.",
               "Bravo est le deuxième principe de confiance du rapport.",
               "Charlie est le troisième principe de confiance du rapport.",
               "Delta ferme la liste des principes de confiance du rapport."]
    (dossier / "principes.txt").write_text(" ".join(phrases), encoding="utf-8")
    indexation.indexer_dossier(dossier, taille=70, chevauchement=0)
    monkeypatch.setattr(config, "PASSAGES_VOISINS", 1)
    passage = rag.rechercher("Charlie troisième", 1)[0]
    assert "Bravo" in passage["texte"] and "Charlie" in passage["texte"] and "Delta" in passage["texte"]
    assert "Alpha" not in passage["texte"]


def test_reranker_reordonne_les_candidats(base_remplie, monkeypatch):
    import reranker

    class FauxReranker:
        def predict(self, paires):
            return [1.0 if "omnibus" in texte.lower() else 0.0 for _, texte in paires]

    monkeypatch.setattr(config, "RERANKER", "faux")
    monkeypatch.setattr(reranker, "get_reranker", lambda nom=None: FauxReranker())
    passages = rag.rechercher("amendes", 1)
    assert passages[0]["doc_id"] == "omnibus"
    assert passages[0]["score_reranker"] == 1.0


def test_reranker_en_fusion_garde_le_passage_fort_en_vecteurs_et_bm25(base_remplie, monkeypatch):
    import reranker

    class FauxReranker:
        def predict(self, paires):
            return [1.0 if "omnibus" in texte.lower() else 0.0 for _, texte in paires]

    monkeypatch.setattr(config, "RERANKER", "faux")
    monkeypatch.setattr(config, "RERANKER_FUSION", True)
    monkeypatch.setattr(reranker, "get_reranker", lambda nom=None: FauxReranker())
    passages = rag.rechercher("amendes", 1)
    assert passages[0]["doc_id"] == "amendes"
    assert passages[0]["rang_reranker"] is not None


def test_passages_voisins_seulement_pour_les_premiers_passages(base, tmp_path, monkeypatch):
    import indexation
    dossier = tmp_path / "long"
    dossier.mkdir()
    phrases = ["Alpha ouvre la liste des principes de confiance du rapport.",
               "Bravo est le deuxième principe de confiance du rapport.",
               "Charlie est le troisième principe de confiance du rapport.",
               "Delta ferme la liste des principes de confiance du rapport."]
    (dossier / "principes.txt").write_text(" ".join(phrases), encoding="utf-8")
    indexation.indexer_dossier(dossier, taille=70, chevauchement=0)
    monkeypatch.setattr(config, "PASSAGES_VOISINS", 1)
    monkeypatch.setattr(config, "VOISINS_POUR", 1)
    passages = rag.rechercher("Charlie troisième", 2)
    assert len(passages[0]["texte"]) > 70
    assert all(len(p["texte"]) <= 70 for p in passages[1:])


def test_tokeniser_avec_racinisation(monkeypatch):
    monkeypatch.setattr(config, "BM25_RACINISATION", True)
    assert hybride.tokeniser("les amendes") == hybride.tokeniser("une amende")
    assert hybride.tokeniser("l'application") == hybride.tokeniser("appliquer")


def fausse_base(ids_pages_textes):
    ids = [i for i, _, _ in ids_pages_textes]
    return {"ids": ids, "documents": [t for _, _, t in ids_pages_textes],
            "metadatas": [{"page": p} for _, p, _ in ids_pages_textes],
            "position": {i: n for n, i in enumerate(ids)}, "voisins": hybride.ordre_passages(ids)}


def test_ordre_passages_ignore_les_identifiants_sans_page():
    voisins = hybride.ordre_passages(["doc::p1::c0", "doc::p1::c1", "autre_format"])
    assert voisins["doc::p1::c0"] == (None, "doc::p1::c1")
    assert voisins["autre_format"] == (None, None)


def test_voisins_sur_la_page_suivante_donnent_une_plage_de_pages(monkeypatch):
    monkeypatch.setattr(config, "VOISINS_POUR", 1)
    base = fausse_base([("doc::p98::c0", 98, "Six principes."), ("doc::p99::c0", 99, "Le septième principe.")])
    passages = [{"id": "doc::p98::c0", "texte": "Six principes.", "page": 98}]
    p = hybride.elargir(passages, base, 1)[0]
    assert p["texte"] == "Six principes. Le septième principe."
    assert (p["page"], p["page_fin"]) == (98, 99)


def test_voisins_sur_la_meme_page_sans_plage(monkeypatch):
    monkeypatch.setattr(config, "VOISINS_POUR", 1)
    base = fausse_base([("doc::p5::c0", 5, "Un."), ("doc::p5::c1", 5, "Deux.")])
    p = hybride.elargir([{"id": "doc::p5::c0", "texte": "Un.", "page": 5}], base, 1)[0]
    assert p["page"] == 5 and p.get("page_fin") is None


def test_un_voisin_n_est_ajoute_qu_une_fois(monkeypatch):
    monkeypatch.setattr(config, "VOISINS_POUR", 2)
    base = fausse_base([("d::p1::c0", 1, "Premier."), ("d::p1::c1", 1, "Milieu."), ("d::p1::c2", 1, "Dernier.")])
    passages = [{"id": "d::p1::c0", "texte": "Premier.", "page": 1}, {"id": "d::p1::c2", "texte": "Dernier.", "page": 1}]
    textes = [p["texte"] for p in hybride.elargir(passages, base, 1)]
    assert sum(t.count("Milieu.") for t in textes) == 1


def test_changer_la_racinisation_reconstruit_l_index(base_remplie, monkeypatch):
    premier = hybride.index_base()
    monkeypatch.setattr(config, "BM25_RACINISATION", True)
    assert hybride.index_base() is not premier
