import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import hybride
import indexation
import rag
import vectorstore


class FauxEmbedder:
    # vecteur « sac de mots » : chaque mot ajoute 1 dans une case choisie par un hachage simple
    dimension = 64

    def encoder(self, texte):
        v = np.zeros(self.dimension, dtype=np.float32)
        for mot in re.findall(r"\w+", texte.lower()):
            v[sum(ord(c) for c in mot) % self.dimension] += 1
        norme = np.linalg.norm(v)
        if norme > 0:
            v = v / norme
        return v

    def encoder_passages(self, textes, progression=True):
        return np.array([self.encoder(t) for t in textes])

    def encoder_question(self, question):
        return self.encoder(question)


@pytest.fixture(autouse=True)
def options_neutres(monkeypatch):
    # les tests ne chargent aucun vrai modèle : reranker, voisins et relance sont activés test par test
    monkeypatch.setattr(config, "RERANKER", "")
    monkeypatch.setattr(config, "RERANKER_FUSION", False)
    monkeypatch.setattr(config, "PASSAGES_VOISINS", 0)
    monkeypatch.setattr(config, "REGENERER_SANS_CITATION", False)


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(config, "COLLECTION", "test")
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setattr(indexation, "get_embedder", FauxEmbedder)
    monkeypatch.setattr(rag, "get_embedder", FauxEmbedder)
    hybride.invalider()
    yield
    hybride.invalider()


@pytest.fixture
def mini_corpus(tmp_path):
    dossier = tmp_path / "docs"
    dossier.mkdir()
    textes = {
        "amendes.txt": "Les amendes peuvent atteindre 35 millions d'euros ou 7 % du chiffre d'affaires "
                       "annuel mondial pour une pratique interdite.",
        "calendrier.txt": "Le règlement est entré en vigueur le 1er août 2024. Les interdictions "
                          "s'appliquent depuis le 2 février 2025.",
        "omnibus.txt": "Le règlement 2026/1744 du 8 juillet 2026 modifie le règlement sur l'intelligence "
                       "artificielle (omnibus numérique).",
    }
    for nom, texte in textes.items():
        (dossier / nom).write_text(texte, encoding="utf-8")
    return dossier


@pytest.fixture
def base_remplie(base, mini_corpus):
    indexation.indexer_dossier(mini_corpus)
    return mini_corpus
