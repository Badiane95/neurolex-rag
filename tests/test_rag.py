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


def passage_test(texte):
    return {"titre": "T", "fichier": "f.txt", "page": None, "texte": texte}


def test_verifier_citations_recale_une_citation_sans_appui():
    passages = [passage_test("Le règlement classe les systèmes en quatre niveaux de risque."),
                passage_test("L'article 25 traite des responsabilités le long de la chaîne de valeur.")]
    reponse = "Le règlement classe les systèmes d'IA en quatre niveaux de risque [2]."
    question = "En combien de niveaux de risque le règlement classe-t-il les systèmes d'IA ?"
    assert rag.verifier_citations(reponse, passages, question) == \
        "Le règlement classe les systèmes d'IA en quatre niveaux de risque [1]."


def test_verifier_citations_garde_une_citation_appuyee():
    passages = [passage_test("Quatre niveaux de risque."), passage_test("Les quatre niveaux de risque du RIA.")]
    reponse = "Il existe quatre niveaux [2]."
    assert rag.verifier_citations(reponse, passages, "Combien de niveaux ?") == reponse


def test_verifier_citations_ne_change_rien_si_aucun_passage_ne_appuie():
    passages = [passage_test("Texte sans rapport."), passage_test("Autre texte.")]
    reponse = "Il existe quatre niveaux [2]."
    assert rag.verifier_citations(reponse, passages, "Combien de niveaux ?") == reponse


def test_repondre_recale_les_citations_si_active(base_remplie, monkeypatch):
    monkeypatch.setattr(config, "VERIFIER_CITATIONS", True)
    question = "Quand le règlement est-il entré en vigueur ?"
    passages = rag.rechercher(question, 3)
    faux = next(n for n, p in enumerate(passages, 1) if "août" not in p["texte"])
    vrai = next(n for n, p in enumerate(passages, 1) if "août" in p["texte"])
    monkeypatch.setattr(rag, "appeler_ollama", faux_llm(f"Il est entré en vigueur le 1er août 2024 [{faux}]."))
    r = rag.repondre(question, 3)
    assert r["reponse"].endswith(f"[{vrai}].")
    assert r["sources"][vrai - 1]["citee"] is True


def test_regenere_une_fois_une_reponse_sans_citation(base_remplie, monkeypatch):
    monkeypatch.setattr(config, "REGENERER_SANS_CITATION", True)
    appels = []

    def llm(messages, modele=None):
        appels.append(messages)
        return "Il est entré en vigueur le 1er août 2024." if len(appels) == 1 else "Le 1er août 2024 [1]."

    monkeypatch.setattr(rag, "appeler_ollama", llm)
    r = rag.repondre("Quand le règlement est-il entré en vigueur ?", 3)
    assert len(appels) == 2
    assert r["reponse"] == "Le 1er août 2024 [1]."
    assert appels[1][-2]["role"] == "assistant"


def test_regeneration_au_plus_une_fois(base_remplie, monkeypatch):
    monkeypatch.setattr(config, "REGENERER_SANS_CITATION", True)
    appels = []

    def llm(messages, modele=None):
        appels.append(messages)
        return "Toujours sans citation."

    monkeypatch.setattr(rag, "appeler_ollama", llm)
    r = rag.repondre("Quand le règlement est-il entré en vigueur ?", 3)
    assert len(appels) == 2
    assert r["reponse"] == rag.REPONSE_INCONNUE


def test_pas_de_regeneration_pour_je_ne_sais_pas(base_remplie, monkeypatch):
    monkeypatch.setattr(config, "REGENERER_SANS_CITATION", True)
    appels = []

    def llm(messages, modele=None):
        appels.append(messages)
        return rag.REPONSE_INCONNUE

    monkeypatch.setattr(rag, "appeler_ollama", llm)
    rag.repondre("Qui a gagné le Tour de France 2024 ?", 3)
    assert len(appels) == 1


def test_exemple_du_prompt_sans_etiquettes_a_recopier():
    assert "RÉPONSE :" not in rag.PROMPT_SYSTEME


def test_prompt_privilegie_les_sources_officielles():
    assert "Wikipédia" in rag.PROMPT_SYSTEME
    assert "sources officielles" in rag.PROMPT_SYSTEME


def test_prompt_demande_de_repondre_exactement_a_la_question():
    assert "exactement à la question" in rag.PROMPT_SYSTEME


def test_ordonner_par_source_met_les_textes_officiels_en_premier(monkeypatch):
    monkeypatch.setattr(rag, "types_sources", lambda: {
        "loi": "texte_juridique", "rapport": "rapport_officiel", "com": "communique", "wiki": "encyclopedie"})
    passages = [{"doc_id": d} for d in ["wiki", "com", "loi", "inconnu", "rapport", "com"]]
    ordre = [p["doc_id"] for p in rag.ordonner_par_source(passages)]
    assert ordre == ["loi", "rapport", "wiki", "com", "inconnu", "com"]


def test_repondre_numerote_les_passages_dans_l_ordre_des_sources(monkeypatch):
    monkeypatch.setattr(config, "ORDRE_SOURCES", True)
    monkeypatch.setattr(rag, "types_sources", lambda: {"loi": "texte_juridique", "com": "communique"})
    monkeypatch.setattr(rag, "rechercher", lambda *a, **k: [
        {"doc_id": "com", "texte": "sept pour cent", "titre": "C", "fichier": "c.docx", "page": 2, "format": "docx",
         "url": "", "score": 0.5},
        {"doc_id": "loi", "texte": "trente-cinq millions", "titre": "L", "fichier": "l.pdf", "page": 116,
         "format": "pdf", "url": "", "score": 0.4}])
    vus = []
    monkeypatch.setattr(rag, "appeler_ollama", lambda messages, modele=None: vus.append(messages) or "Réponse [1].")
    r = rag.repondre("question ?")
    assert vus[0][1]["content"].index("trente-cinq") < vus[0][1]["content"].index("sept pour cent")
    assert r["sources"][0]["fichier"] == "l.pdf"


def test_contexte_indique_la_plage_de_pages():
    contexte = rag.construire_contexte([{"titre": "T", "fichier": "f.pdf", "page": 98, "page_fin": 99, "texte": "x"}])
    assert "pages 98-99" in contexte


def test_je_ne_sais_pas_entre_guillemets_n_est_pas_relance(monkeypatch):
    monkeypatch.setattr(config, "REGENERER_SANS_CITATION", True)
    monkeypatch.setattr(rag, "rechercher", lambda *a, **k: [
        {"doc_id": "d", "texte": "x", "titre": "T", "fichier": "f.pdf", "page": 1, "format": "pdf", "url": "",
         "score": 0.1}])
    appels = []
    monkeypatch.setattr(rag, "appeler_ollama",
                        lambda messages, modele=None: appels.append(1) or " « Je ne sais pas : rien. »")
    rag.repondre("question ?")
    assert len(appels) == 1
