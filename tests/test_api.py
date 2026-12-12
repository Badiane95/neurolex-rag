from fastapi.testclient import TestClient

import api
import rag

client = TestClient(api.app)


def test_index_puis_stats(base, mini_corpus):
    r = client.post("/index", json={"dossier": str(mini_corpus)})
    assert r.status_code == 200
    assert r.json()["nb_documents"] == 3
    assert r.json()["nb_passages_dans_la_base"] == 3

    stats = client.get("/stats").json()
    assert stats["nb_passages"] == 3
    assert stats["par_format"] == {"txt": 3}


def test_index_dossier_absent(base, tmp_path):
    r = client.post("/index", json={"dossier": str(tmp_path / "absent")})
    assert r.status_code == 404


def test_index_strategie_inconnue(base, mini_corpus):
    r = client.post("/index", json={"dossier": str(mini_corpus), "strategie": "phrases"})
    assert r.status_code == 422


def test_search(base_remplie):
    r = client.post("/search", json={"question": "amendes pour une pratique interdite", "k": 2})
    assert r.status_code == 200
    passages = r.json()["passages"]
    assert len(passages) == 2
    assert passages[0]["doc_id"] == "amendes"
    assert passages[0]["fichier"].endswith("amendes.txt")


def test_search_question_trop_courte(base):
    assert client.post("/search", json={"question": "a"}).status_code == 422


def test_chat(base_remplie, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", lambda messages, modele=None: "Jusqu'à 35 millions d'euros [1].")
    r = client.post("/chat", json={"question": "Quel est le montant maximal de l'amende ?", "k": 3})
    assert r.status_code == 200
    assert r.json()["reponse"] == "Jusqu'à 35 millions d'euros [1]."
    assert r.json()["sources"][0]["citee"] is True


def test_chat_hors_corpus(base_remplie, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", lambda messages, modele=None: "Je ne sais pas.")
    r = client.post("/chat", json={"question": "Qui a remporté le Tour de France 2024 ?"})
    assert r.json()["reponse"] == rag.REPONSE_INCONNUE


def test_chat_ollama_indisponible(base_remplie, monkeypatch):
    def panne(messages, modele=None):
        raise RuntimeError("Ollama ne répond pas")
    monkeypatch.setattr(rag, "appeler_ollama", panne)
    r = client.post("/chat", json={"question": "Quel est le montant de l'amende ?"})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]


def test_collection_indexee_avec_un_autre_modele(base_remplie, monkeypatch):
    import config
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setattr(config, "EMBEDDING_MODELE", "autre/modele")
    client = TestClient(api.app)
    for r in [client.post("/search", json={"question": "amende maximale"}),
              client.post("/chat", json={"question": "amende maximale"})]:
        assert r.status_code == 503
        assert "réindexe" in r.json()["detail"] and "autre/modele" in r.json()["detail"]


def test_etat_signale_un_modele_incompatible(base_remplie, monkeypatch):
    import config
    monkeypatch.setattr(config, "EMBEDDING_MODELE", "autre/modele")
    monkeypatch.setattr(rag, "ollama_disponible", lambda: None)
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["nb_passages"] == 0 and "autre/modele" in r.json()["erreur_base"]
