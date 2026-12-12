import pandas as pd

import analyse


def test_thematiques_pour_1000_mots():
    passages = pd.DataFrame([
        {"doc_id": "rgpd", "format": "txt", "titre": "RGPD", "texte": "Le RGPD protège les données personnelles."},
        {"doc_id": "rgpd", "format": "txt", "titre": "RGPD", "texte": "Une amende peut être prononcée."},
        {"doc_id": "autre", "format": "pdf", "titre": "Autre", "texte": "Un texte sans mot-clé particulier ici."},
    ])
    t = analyse.thematiques(passages)
    assert list(t["doc_id"]) == ["rgpd", "autre"]
    rgpd = t.iloc[0]
    assert rgpd["nb_mots"] == 11
    assert round(rgpd["Données personnelles et RGPD"], 1) == round(1000 * 2 / 11, 1)
    assert round(rgpd["Sanctions"], 1) == round(1000 * 1 / 11, 1)
    assert t.iloc[1]["total"] == 0


def test_evaluation_lit_la_derniere_execution_du_format_a_repetitions(tmp_path, monkeypatch):
    import json
    import analyse
    fichier = tmp_path / "evaluation_rag.json"
    r1 = {"id": 1, "hors_corpus": False, "correct": False, "cause": "recherche", "reponse": "a"}
    r2 = {"id": 1, "hors_corpus": False, "correct": True, "cause": "OK", "reponse": "b"}
    fichier.write_text(json.dumps({"scores": [0, 1], "executions": [[r1], [r2]]}), encoding="utf-8")
    monkeypatch.setattr(analyse, "EVAL_APRES", fichier)
    ligne = analyse.evaluation().set_index("id").loc[1]
    assert ligne["apres"] == True  # noqa: E712
    assert ligne["reponse_apres"] == "b"


def test_scores_avant_apres_par_jeu_et_par_execution(tmp_path, monkeypatch):
    import json
    def ecrire(nom, resultats):
        f = tmp_path / nom
        f.write_text(json.dumps({"executions": [[{"id": i, "correct": c} for i, c in enumerate(e)] for e in resultats]}),
                     encoding="utf-8")
        return f
    monkeypatch.setattr(analyse, "EVALUATIONS", {
        ("validation", "départ"): ecrire("a.json", [[True, False], [False, False]]),
        ("validation", "final"): ecrire("b.json", [[True, True], [True, True]]),
        ("test", "départ"): tmp_path / "absent.json",
    })
    s = analyse.scores_avant_apres()
    assert list(s.columns) == ["jeu", "etape", "execution", "score", "total", "pourcentage"]
    assert s[(s.jeu == "validation") & (s.etape == "départ")]["score"].tolist() == [1, 0]
    assert s[s.etape == "final"]["pourcentage"].tolist() == [100.0, 100.0]
    assert "test" not in set(s.jeu)
