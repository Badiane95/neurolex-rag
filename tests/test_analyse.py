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
