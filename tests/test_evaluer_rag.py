from pathlib import Path

import evaluer_rag


def test_resume_executions_compte_les_reponses_correctes_par_execution():
    executions = [
        [{"id": 1, "correct": True, "cause": "OK"}, {"id": 2, "correct": False, "cause": "recherche"}],
        [{"id": 1, "correct": True, "cause": "OK"}, {"id": 2, "correct": True, "cause": "OK"}],
    ]
    resume = evaluer_rag.resume_executions(executions)
    assert resume["scores"] == [1, 2]
    assert resume["par_question"][2] == ["recherche", "OK"]


def test_nom_sortie_depend_du_fichier_de_questions():
    assert evaluer_rag.nom_sortie(evaluer_rag.QUESTIONS) == "evaluation_rag"
    assert evaluer_rag.nom_sortie(Path("data/questions_test.json")) == "evaluation_questions_test"


def test_rang_dans_classement_donne_le_rang_1_base_ou_none():
    import diagnostiquer
    assert diagnostiquer.rang(["a", "b", "c"], "c") == 3
    assert diagnostiquer.rang(["a", "b"], "z") is None


def test_filtrer_questions_par_identifiants():
    questions = [{"id": 1}, {"id": 2}, {"id": 3}]
    assert evaluer_rag.filtrer_questions(questions, [1, 3]) == [{"id": 1}, {"id": 3}]
    assert evaluer_rag.filtrer_questions(questions, None) == questions
