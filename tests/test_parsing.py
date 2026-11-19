import matplotlib
from docx import Document

import parsing

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402


def creer_pdf(chemin, pages):
    with PdfPages(chemin) as pdf:
        for texte in pages:
            fig = plt.figure()
            fig.text(0.1, 0.5, texte)
            pdf.savefig(fig)
            plt.close(fig)


def test_pdf_une_unite_par_page(tmp_path):
    chemin = tmp_path / "test.pdf"
    creer_pdf(chemin, ["Le règlement entre en vigueur le 1er août 2024.", "Les amendes vont jusqu'à 7 %."])
    pages, infos = parsing.parser_pdf(chemin)
    assert [p[0] for p in pages] == [1, 2]
    assert "1er août 2024" in pages[0][1]
    assert "7 %" in pages[1][1]


def test_html_retire_le_menu(tmp_path):
    chemin = tmp_path / "test.html"
    chemin.write_text("""<html><body>
        <nav>Accueil | Contact | Plan du site</nav>
        <main><h1>Entrée en vigueur</h1><p>Le règlement sur l'IA est entré en vigueur le 1er août 2024.</p></main>
        <footer>Mentions légales</footer>
        </body></html>""", encoding="utf-8")
    pages, infos = parsing.parser_html(chemin)
    assert len(pages) == 1
    assert pages[0][0] is None
    assert "1er août 2024" in pages[0][1]
    assert "Plan du site" not in pages[0][1]


def test_docx_sauts_de_page(tmp_path):
    chemin = tmp_path / "test.docx"
    doc = Document()
    doc.add_paragraph("Page un : recommandations de la CNIL.")
    doc.add_page_break()
    doc.add_paragraph("Page deux : fiches pratiques.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Risque"
    table.rows[0].cells[1].text = "Élevé"
    doc.save(chemin)
    pages, infos = parsing.parser_docx(chemin)
    assert [p[0] for p in pages] == [1, 2]
    assert "CNIL" in pages[0][1]
    assert "Risque | Élevé" in pages[1][1]


def test_txt_encodage_et_titres(tmp_path):
    chemin = tmp_path / "test.txt"
    chemin.write_bytes("== Éthique ==\nLa recommandation de l'UNESCO date de 2021.".encode("cp1252"))
    pages, infos = parsing.parser_txt(chemin)
    assert infos["encodage"] == "cp1252"
    assert pages[0][1].startswith("Éthique\n")


def test_nettoyage():
    texte = parsing.nettoyer("La régle-\nmentation de l’IA\n\n12\n\nﬁn  du   texte")
    assert "réglementation" in texte
    assert "l'IA" in texte
    assert "fin du texte" in texte
    assert "\n12\n" not in texte


def test_parser_dossier_quatre_formats(tmp_path):
    creer_pdf(tmp_path / "a.pdf", ["Texte du PDF sur l'intelligence artificielle."])
    (tmp_path / "b.html").write_text("<html><body><p>Texte de la page HTML.</p></body></html>", encoding="utf-8")
    doc = Document()
    doc.add_paragraph("Texte du document Word.")
    doc.save(tmp_path / "c.docx")
    (tmp_path / "d.txt").write_text("Texte brut.", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("x,y", encoding="utf-8")

    enregistrements, rapport = parsing.parser_dossier(tmp_path, verbeux=False)
    formats = sorted(e["format"] for e in enregistrements)
    assert formats == ["docx", "html", "pdf", "txt"]
    assert all(r["statut"] == "ok" for r in rapport)
