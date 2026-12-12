import config
import rag


def faux_llm(reponse):
    def appeler(messages, modele=None):
        return reponse
    return appeler


def test_reponse_vide():
    assert rag.reponse_vide("Le 1er août 2024 [1].", {1}) is False
    assert rag.reponse_vide("Le 1er août 2024.", set()) is True
    assert rag.reponse_vide("[1][2].", {1, 2}) is True


def test_reponse_avec_sources(base_remplie, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", faux_llm("Le règlement est entré en vigueur le 1er août 2024 [1]."))
    r = rag.repondre("Quand le règlement est-il entré en vigueur ?", 3)
    assert r["reponse"].endswith("[1].")
    assert len(r["sources"]) == 3
    assert r["sources"][0]["citee"] is True
    assert r["sources"][1]["citee"] is False
    assert r["sources"][0]["fichier"].endswith(".txt")


def test_je_ne_sais_pas_sans_citation(base_remplie, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", faux_llm("Tadej Pogačar a gagné le Tour de France 2024."))
    r = rag.repondre("Qui a remporté le Tour de France 2024 ?", 3)
    assert r["reponse"] == rag.REPONSE_INCONNUE
    assert not any(s["citee"] for s in r["sources"])
    assert "Pogačar" in r["reponse_brute"]


def test_je_ne_sais_pas_citation_seule(base_remplie, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", faux_llm("[1]"))
    r = rag.repondre("Quel est le montant de l'amende ?", 3)
    assert r["reponse"] == rag.REPONSE_INCONNUE


def test_citation_hors_limites_ignoree(base_remplie, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", faux_llm("Une réponse qui cite une source inexistante [9]."))
    r = rag.repondre("Quel est le montant de l'amende ?", 3)
    assert r["reponse"] == rag.REPONSE_INCONNUE


def test_base_vide(base, monkeypatch):
    monkeypatch.setattr(rag, "appeler_ollama", faux_llm("ne doit pas être appelé [1]"))
    r = rag.repondre("Une question ?")
    assert r["reponse"] == rag.REPONSE_INCONNUE
    assert "base vide" in r["erreur"]


def test_prompt_contient_les_sources_numerotees():
    passages = [{"titre": "AI Act", "fichier": "ai_act.pdf", "page": 12, "texte": "Article 5"},
                {"titre": "CNIL", "fichier": "cnil.html", "page": None, "texte": "Fiche"}]
    messages = rag.construire_messages("Question ?", passages)
    assert messages[0]["role"] == "system"
    assert "[1] AI Act (ai_act.pdf, page 12)" in messages[1]["content"]
    assert "[2] CNIL (cnil.html)" in messages[1]["content"]


def test_options_ollama_avec_seed_et_temperature_nulle(monkeypatch):
    monkeypatch.setattr(config, "LLM_TEMPERATURE", 0.0)
    monkeypatch.setattr(config, "LLM_SEED", 42)
    assert rag.options_ollama() == {"temperature": 0.0, "num_ctx": 4096, "seed": 42}


def test_options_ollama_sans_seed(monkeypatch):
    monkeypatch.setattr(config, "LLM_SEED", None)
    assert "seed" not in rag.options_ollama()
