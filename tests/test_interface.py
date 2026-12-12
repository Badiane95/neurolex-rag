import re

import interface

SOURCE = {"numero": 1, "fichier": "data/raw/pdf/fr_rapport_villani_2018.pdf", "titre": "Rapport Villani",
          "page": 12, "format": "pdf", "score": 0.0308, "citee": True,
          "extrait": "quatre secteurs prioritaires", "url": "https://exemple.fr/villani.pdf"}


def test_contraste_des_deux_themes():
    for nom, t in interface.THEMES.items():
        for texte in ["texte", "texte_2", "texte_3", "accent"]:
            for fond in ["fond", "surface", "bulle"]:
                ratio = interface.contraste(t[texte], t[fond])
                assert ratio >= 4.5, f"{nom} : {texte} sur {fond} = {ratio:.2f}"


def test_contraste_des_messages_d_etat():
    for nom, t in interface.THEMES.items():
        for type_ in ["erreur", "alerte", "succes", "info"]:
            ratio = interface.contraste(t[f"{type_}_texte"], t[f"{type_}_fond"])
            assert ratio >= 4.5, f"{nom} : {type_} = {ratio:.2f}"


def test_contraste_connu():
    assert round(interface.contraste("#000000", "#FFFFFF"), 1) == 21.0


def test_pastille_avec_page():
    assert interface.pastille(SOURCE) == "[1] fr_rapport_villani_2018.pdf · p. 12"


def test_pastille_sans_page():
    source = {**SOURCE, "numero": 3, "fichier": "data\\raw\\html\\cnil_qr.html", "page": None}
    assert interface.pastille(source) == "[3] cnil_qr.html"


def test_reponse_citations_et_echappement():
    html = interface.html_reponse("Santé & écologie <b> [1][2].")
    assert "&amp;" in html and "&lt;b&gt;" in html
    assert html.count('<span class="cit">') == 2


def test_sources_echappe_le_html():
    source = {**SOURCE, "extrait": "coût < 5 $ & <script>alert(1)</script>"}
    html = interface.html_sources([source])
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_sources_citees_en_premier():
    non_citee = {**SOURCE, "numero": 2, "citee": False, "page": 76}
    html = interface.html_sources([non_citee, SOURCE])
    assert html.index("p. 12") < html.index("p. 76")
    assert html.count("<details") == 2


def test_sources_vides():
    assert interface.html_sources([]) == ""


def test_css_reduced_motion():
    for theme in interface.THEMES:
        css = interface.css(theme)
        assert "prefers-reduced-motion" in css
        assert interface.THEMES[theme]["fond"] in css
        assert not re.search(r"https?://", css)


def test_attente_affiche_les_secondes():
    assert "12 s" in interface.html_attente(12.3)


def test_couleurs_graphiques_suivent_le_theme():
    assert interface.couleurs_graphiques("sombre")["encre"] == interface.THEMES["sombre"]["texte"]
    assert interface.couleurs_graphiques("clair")["encre"] == interface.THEMES["clair"]["texte"]


def test_pastille_avec_plage_de_pages():
    assert interface.pastille({**SOURCE, "page_fin": 13}) == "[1] fr_rapport_villani_2018.pdf · p. 12-13"
