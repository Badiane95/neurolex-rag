"""
Étapes 6 et 7 - Interface NeuroLex (Streamlit) : chat et analyse du corpus.

Le chat ne charge ni le modèle ni la base : il appelle l'API FastAPI avec httpx.
L'onglet « Analyse du corpus » affiche en Plotly les calculs de analyse.py.

Lancement (depuis la racine du projet, venv activé, deux terminaux) :
    uvicorn api:app --app-dir src           # terminal 1 : API
    streamlit run src/app.py                # terminal 2 : interface, http://localhost:8501
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analyse
import interface

API_URL = os.getenv("NEUROLEX_API_URL", "http://127.0.0.1:8000")
TIMEOUT_CHAT = 300
QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "questions_validation.json"
EXEMPLES = [1, 8, 10, 11]          # numéros des questions d'exemple dans questions_validation.json
FORMATS = ["Tous", "pdf", "html", "docx", "txt"]
COMMANDE_API = "uvicorn api:app --app-dir src"


class ErreurApi(Exception):
    pass


def appeler(methode, route, json_corps=None, timeout=10):
    """Appelle l'API et renvoie le JSON, ou lève ErreurApi avec un message lisible."""
    try:
        r = httpx.request(methode, API_URL + route, json=json_corps, timeout=timeout)
    except httpx.ConnectError:
        raise ErreurApi(f"L'API ne répond pas sur {API_URL}. Lance-la dans un autre terminal : `{COMMANDE_API}`")
    except httpx.TimeoutException:
        raise ErreurApi(f"Pas de réponse de l'API après {timeout} s. Le modèle est peut-être surchargé : réessaie.")
    if r.status_code == 503:
        detail = r.json().get("detail", "")
        raise ErreurApi(f"Le LLM local est indisponible (erreur 503) : {detail}")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ErreurApi(f"Erreur {r.status_code} de l'API : {detail}")
    return r.json()


@st.cache_data(ttl=15, show_spinner=False)
def etat_service():
    try:
        return appeler("GET", "/", timeout=5), None
    except ErreurApi as e:
        return None, str(e)


@st.cache_data(ttl=60, show_spinner=False)
def stats_base():
    try:
        return appeler("GET", "/stats", timeout=30)
    except ErreurApi:
        return None


@st.cache_data
def questions_exemple():
    try:
        questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [q["question"] for q in questions if q["id"] in EXEMPLES]


def nombre(n):
    return f"{n:,}".replace(",", " ")


def afficher_message(m):
    """Question dans une bulle à droite ; réponse en texte simple, pastilles de sources dessous."""
    if m["role"] == "user":
        st.html(interface.html_utilisateur(m["texte"]))
        return
    if m.get("erreur"):
        st.error(m["erreur"])
        return
    if m.get("avertissement"):
        st.warning(m["avertissement"])
    meta = (f"{m['duree']:.1f} s · {m['modele']} · K = {m['k']}" + (f" · format {m['format']}" if m.get("format") else "")
            + f" · {len(m['sources'])} passages consultés")
    st.html(interface.html_reponse(m["reponse"]) + interface.html_sources(m["sources"]) + interface.html_meta(meta))


def demander(question):
    st.session_state.question_en_cours = question


def saisie_envoyee():
    if st.session_state.saisie:
        demander(st.session_state.saisie)


def poser(question, k, format_choisi):
    corps = {"question": question, "k": k}
    if format_choisi != "Tous":
        corps["format"] = format_choisi
    debut = time.time()
    try:
        r = appeler("POST", "/chat", corps, timeout=TIMEOUT_CHAT)
    except ErreurApi as e:
        return {"role": "assistant", "erreur": str(e)}
    return {"role": "assistant", "reponse": r["reponse"], "sources": r.get("sources", []),
            "modele": r.get("modele", "?"), "duree": time.time() - debut, "k": k,
            "format": corps.get("format"), "avertissement": r.get("erreur")}


# ---------------------------------------------------------------- onglet « Analyse du corpus »

# Couleurs : une par format, toujours la même dans tous les graphiques (palette validée daltonisme)
COULEUR_FORMAT = {"pdf": "#2a78d6", "html": "#eb6834", "docx": "#1baf7a", "txt": "#eda100"}
COULEUR_LANGUE = {"fr": "#2a78d6", "en": "#eb6834"}
COULEUR_SERIE = "#1D4E89"       # graphiques à une seule série : accent du thème (remplacé plus bas)
# Thématiques : les 7 premières couleurs de la même palette, dans l'ordre validé (couleurs voisines distinctes)
COULEURS_THEMES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
ENCRE, ENCRE_2, GRILLE, FOND, SURFACE = "#1F2328", "#52514e", "#e1e0d9", "#FAFAF7", "white"  # remplacés par le thème choisi
STATUT = {"OK": ("#0ca30c", "✓"), "recherche": ("#d03b3b", "✗"), "génération": ("#ec835a", "✗"),
          "échec": ("#7a7974", "✗"), "sans objet": ("#d6d4cc", "–")}


@st.cache_data(ttl=600, show_spinner="Lecture de la base et calcul des statistiques…")
def donnees_analyse():
    passages, sources = analyse.charger_passages(), analyse.charger_sources()
    if passages.empty:
        return None
    ev = analyse.evaluation()
    return {
        "nb_sources": len(sources), "nb_echecs": int((sources["collecte"] == "échec").sum()),
        "nb_documents": passages["doc_id"].nunique(), "nb_passages": len(passages),
        "formats": analyse.par_format(passages), "documents": analyse.par_document(passages),
        "tailles": analyse.tailles(passages), "nb_caracteres": passages["nb_caracteres"].tolist(),
        "mots": analyse.mots_cles(passages, 20), "langues": analyse.langues(passages),
        "thematiques": analyse.thematiques(passages),
        "evaluation": ev, "score_avant": analyse.score(ev, "avant"), "score_apres": analyse.score(ev, "apres"),
        "avant_apres": analyse.scores_avant_apres(),
    }


def mise_en_forme(fig, hauteur, legende=False):
    fig.update_layout(
        height=hauteur, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif",
                                                 size=13, color=ENCRE),
        showlegend=legende, legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text=""),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(size=13, color=ENCRE), bordercolor=GRILLE), bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRILLE, zeroline=False, linecolor=GRILLE, tickfont_color=ENCRE_2, automargin=True)
    fig.update_yaxes(gridcolor=GRILLE, zeroline=False, linecolor=GRILLE, tickfont_color=ENCRE_2, automargin=True)
    return fig


def tracer(fig):
    st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch", theme=None)  # couleurs du thème NeuroLex


def figure_formats(formats):
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]],
                        subplot_titles=["Documents", "Passages"], horizontal_spacing=0.12)
    couleurs = [COULEUR_FORMAT[f] for f in formats["format"]]
    for col, mesure in [(1, "documents"), (2, "passages")]:
        fig.add_trace(go.Pie(
            labels=formats["format"].str.upper(), values=formats[mesure], hole=0.45, sort=False,
            direction="clockwise", automargin=True, marker=dict(colors=couleurs, line=dict(color=FOND, width=2)),
            textinfo="label+percent", textposition="outside", texttemplate="%{label} %{percent:.0%}",
            hovertemplate="%{label} : %{value} " + mesure + " (%{percent:.1%})<extra></extra>",
        ), 1, col)
    fig.update_annotations(font=dict(size=14, color=ENCRE), yshift=24)
    # pas de boîte de légende : chaque part porte son nom (étiquette directe)
    return mise_en_forme(fig, 340).update_layout(margin=dict(l=60, r=60, t=50, b=30))


def figure_langues(langues):
    fig = go.Figure()
    for _, ligne in langues.iterrows():
        valeurs = [ligne["documents"] / langues["documents"].sum(), ligne["passages"] / langues["passages"].sum()]
        bruts = [ligne["documents"], ligne["passages"]]
        fig.add_bar(y=["Documents", "Passages"], x=valeurs, orientation="h", name=ligne["langue"].upper(),
                    marker=dict(color=COULEUR_LANGUE.get(ligne["langue"], "#898781"), line=dict(color=FOND, width=2)),
                    text=[f"{ligne['langue'].upper()} {v:.0%}" if v >= 0.06 else "" for v in valeurs],
                    textposition="inside",
                    insidetextanchor="middle", textfont_color="white", customdata=bruts,
                    hovertemplate="%{y} en " + ligne["langue"].upper() + " : %{customdata} (%{x:.1%})<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=False)
    return mise_en_forme(fig, 170, legende=True)


def figure_documents(documents):
    fig = go.Figure()
    for f in analyse.FORMATS:
        d = documents[documents["format"] == f]
        fig.add_bar(y=d["doc_id"], x=d["passages"], orientation="h", name=f.upper(), customdata=d["titre"],
                    marker=dict(color=COULEUR_FORMAT[f], cornerradius=3),
                    hovertemplate="%{customdata}<br>%{x} passages<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=documents["doc_id"][::-1].tolist(),
                     tickfont=dict(size=11), showgrid=False)
    fig.update_xaxes(title_text="passages", title_font_color=ENCRE_2)
    return mise_en_forme(fig, 22 * len(documents) + 60, legende=True).update_layout(bargap=0.3)


def figure_tailles(nb_caracteres, tailles):
    fig = go.Figure(go.Histogram(x=nb_caracteres, xbins=dict(start=0, end=1200, size=50),
                                 marker=dict(color=COULEUR_SERIE, line=dict(color=FOND, width=2)),
                                 hovertemplate="%{x} caractères : %{y} passages<extra></extra>"))
    fig.add_vline(x=tailles["cible"], line=dict(color=ENCRE_2, width=1.5, dash="dash"),
                  annotation_text=f"taille cible {tailles['cible']}", annotation_position="top right",
                  annotation_font_color=ENCRE_2)
    fig.add_vline(x=tailles["mediane"], line=dict(color=ENCRE_2, width=1.5, dash="dot"),
                  annotation_text=f"médiane {tailles['mediane']}", annotation_position="top left",
                  annotation_font_color=ENCRE_2, annotation_yshift=-18)
    fig.update_xaxes(title_text="caractères par passage", title_font_color=ENCRE_2, showgrid=False)
    fig.update_yaxes(title_text="passages", title_font_color=ENCRE_2)
    return mise_en_forme(fig, 300)


def figure_thematiques(t):
    fig = go.Figure()
    for theme, couleur in zip(analyse.THEMATIQUES, COULEURS_THEMES):
        fig.add_bar(y=t["doc_id"], x=t[theme], orientation="h", name=theme,
                    marker=dict(color=couleur, line=dict(color=FOND, width=1)),
                    customdata=list(zip(t["titre"], t["nb_mots"])),
                    hovertemplate="%{customdata[0]}<br>" + theme + " : %{x:.1f} pour 1 000 mots"
                                  "<br>(%{customdata[1]} mots)<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(categoryorder="array", categoryarray=t["doc_id"][::-1].tolist(),
                     tickfont=dict(size=11), showgrid=False)
    fig.update_xaxes(title_text="occurrences pour 1 000 mots", title_font_color=ENCRE_2)
    fig = mise_en_forme(fig, 22 * len(t) + 110, legende=True)
    return fig.update_layout(bargap=0.3, legend=dict(traceorder="normal"))


def figure_mots(mots):
    mots = mots.iloc[::-1]
    fig = go.Figure(go.Bar(y=mots["mot"], x=mots["occurrences"], orientation="h", customdata=mots["documents"],
                           marker=dict(color=COULEUR_SERIE, cornerradius=3),
                           hovertemplate="%{y} : %{x} occurrences, dans %{customdata} documents<extra></extra>"))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(title_text="occurrences", title_font_color=ENCRE_2)
    return mise_en_forme(fig, 22 * len(mots) + 50).update_layout(bargap=0.3)


def statut(valeur, cause=None):
    if valeur is None:
        return "sans objet"
    if valeur:
        return "OK"
    return cause if cause in STATUT else "échec"


def figure_evaluation(ev):
    lignes = [("Première évaluation", [statut(v) for v in ev["avant"]], ev["note_avant"]),
              ("Maintenant", [statut(v, c) for v, c in zip(ev["apres"], ev["cause_apres"])], ev["reponse_apres"])]
    x = [f"Q{i}" for i in ev["id"]]
    fig = go.Figure()
    for nom, statuts, details in lignes:
        fig.add_scatter(
            x=x, y=[nom] * len(x), mode="markers+text", text=[STATUT[s][1] for s in statuts],
            textfont=dict(color="white", size=15), showlegend=False,
            marker=dict(symbol="square", size=34, color=[STATUT[s][0] for s in statuts],
                        line=dict(color=FOND, width=2)),
            customdata=list(zip(ev["question"], statuts, [str(d)[:160] for d in details])),
            hovertemplate="<b>%{x}</b> %{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}<extra></extra>")
    # légende : un exemple de chaque statut, avec son libellé
    for s, libelle in [("OK", "correct"), ("recherche", "échec de recherche"), ("génération", "échec de génération"),
                       ("échec", "échec (cause non classée)"), ("sans objet", "sans objet")]:
        fig.add_scatter(x=[None], y=[None], mode="markers", name=libelle,
                        marker=dict(symbol="square", size=12, color=STATUT[s][0]))
    fig.update_yaxes(categoryorder="array", categoryarray=["Maintenant", "Première évaluation"], showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return mise_en_forme(fig, 230, legende=True).update_layout(legend=dict(y=-0.12, yanchor="top"))


def figure_avant_apres(scores):
    """Barres groupées : part de réponses correctes (moyenne des 3 exécutions), départ en gris, final en accent."""
    fig = go.Figure()
    for etape, couleur in [("départ", ENCRE_2), ("final", COULEUR_SERIE)]:
        jeux, moyennes, textes, survols = [], [], [], []
        for jeu in ["validation", "test"]:
            t = scores[(scores["jeu"] == jeu) & (scores["etape"] == etape)]
            if t.empty:
                continue
            jeux.append(f"{jeu.capitalize()} ({t['total'].iloc[0]} questions)")
            moyennes.append(t["pourcentage"].mean())
            textes.append(" · ".join(str(v) for v in t["score"]) + f" / {t['total'].iloc[0]}")
            survols.append(f"{len(t)} exécutions, {t['pourcentage'].mean():.0f} % de réponses correctes en moyenne")
        fig.add_bar(x=jeux, y=moyennes, name="Départ (qwen2.5:3b, e5-small)" if etape == "départ"
                    else "Final (qwen2.5:7b, e5-base, reranker)", marker_color=couleur, text=textes,
                    textposition="outside", textfont=dict(color=ENCRE), customdata=survols,
                    hovertemplate="%{x}<br>%{customdata}<extra></extra>")
    fig.update_yaxes(range=[0, 115], ticksuffix=" %", title_text="Réponses correctes")
    fig.update_layout(barmode="group")
    return mise_en_forme(fig, 320, legende=True)


def afficher_analyse():
    try:
        d = donnees_analyse()
    except Exception as e:  # base absente ou fichier illisible
        st.error(f"Analyse impossible : {e}")
        return
    if d is None:
        st.warning("Base vide : indexe le corpus (`python src/indexation.py` ou `POST /index`).")
        return
    formats, t = d["formats"], d["tailles"]
    (bon_avant, total_avant), (bon_apres, total_apres) = d["score_avant"], d["score_apres"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", d["nb_documents"], help=f"{d['nb_sources']} sources prévues, {d['nb_echecs']} échecs de collecte")
    c2.metric("Passages", nombre(d["nb_passages"]))
    c3.metric("Taille médiane", f"{t['mediane']} car.")
    if total_apres:
        c4.metric("Évaluation", f"{bon_apres}/{total_apres}", f"{bon_apres - bon_avant:+d} vs première",
                  help="questions correctes : bonne information et document attendu cité")

    st.subheader("Formats")
    pdf = formats.set_index("format").loc["pdf"]
    st.caption(f"Le PDF compte {int(pdf['documents'])} documents sur {d['nb_documents']} mais {nombre(int(pdf['passages']))} "
               f"passages sur {nombre(d['nb_passages'])} : les rapports officiels sont longs, les pages HTML courtes.")
    tracer(figure_formats(formats))

    st.subheader("Langues")
    tracer(figure_langues(d["langues"]))

    st.subheader("Passages par document")
    top = d["documents"].head(3)
    part_top = top["passages"].sum() / d["nb_passages"]
    st.caption(f"Les 3 plus gros documents fournissent {part_top:.0%} des passages. Survoler une barre pour le titre.")
    tracer(figure_documents(d["documents"]))

    st.subheader("Taille des passages")
    st.caption(f"Découpage récursif, cible {t['cible']} caractères : médiane {t['mediane']}, 90 % sous {t['p90']}, "
               f"{t['part_moins_300']:.0%} de passages courts (moins de 300, fins de section ou pages HTML).")
    tracer(figure_tailles(d["nb_caracteres"], t))

    st.subheader("Mots les plus fréquents")
    st.caption("Hors mots vides français et anglais, pluriels regroupés. Le survol donne le nombre de documents.")
    tracer(figure_mots(d["mots"]))

    st.subheader("Thématiques par document")
    t = d["thematiques"]
    st.caption("Occurrences des mots-clés de chaque thématique (français et anglais) pour 1 000 mots du document, "
               "documents triés par total. Survoler une barre pour le titre et la taille du document : "
               "sur les pages très courtes, quelques mots suffisent à faire monter les valeurs.")
    tracer(figure_thematiques(t))
    with st.expander("Tableau des thématiques"):
        colonnes = ["doc_id", "nb_mots"] + list(analyse.THEMATIQUES)
        st.table(t[colonnes].round(1))

    st.subheader("Évaluation, question par question")
    if not total_apres:
        st.info("Pas encore d'évaluation récente : lance `python src/evaluer_rag.py`.")
    st.caption(f"Première évaluation {bon_avant}/{total_avant}, maintenant {bon_apres}/{total_apres}. "
               "Q11 est la question hors corpus (réponse attendue : « Je ne sais pas »).")
    ev = d["evaluation"]
    tracer(figure_evaluation(ev))

    st.subheader("Avant / après l'amélioration")
    if d["avant_apres"].empty:
        st.info("Fichiers data/evaluation_*depart.json et data/evaluation_*finale.json absents.")
    else:
        st.caption("Chaque jeu de questions a été évalué 3 fois. La barre donne la moyenne, le texte le score de "
                   "chaque exécution (la question hors corpus compte dans la validation). Le jeu de test n'a servi "
                   "qu'à vérifier qu'une amélioration ne le faisait pas baisser.")
        tracer(figure_avant_apres(d["avant_apres"]))
    with st.expander("Tableau détaillé"):
        tableau = ev[["id", "question", "note_avant", "cause_apres"]].rename(columns={
            "id": "Q", "question": "Question", "note_avant": "Première évaluation", "cause_apres": "Maintenant"})
        st.table(tableau)


# ---------------------------------------------------------------- page

st.set_page_config(page_title="NeuroLex RAG", page_icon="⚖️", layout="centered")
if "messages" not in st.session_state:
    st.session_state.messages = []
stats = None

with st.sidebar:
    st.header("NeuroLex")
    etat, erreur = etat_service()
    if erreur:
        st.error(erreur)
    else:
        if etat["ollama"] == "ok" and etat["llm_installe"]:
            st.success(f"Service prêt · {etat['llm']}")
        elif etat["ollama"] == "ok":
            st.warning(f"Modèle {etat['llm']} absent : `ollama pull {etat['llm']}`")
        else:
            st.warning("Ollama injoignable : lance `ollama serve`")
        stats = None if etat.get("erreur_base") else stats_base()
        if etat.get("erreur_base"):
            st.error(etat["erreur_base"].capitalize())
        elif stats and stats["nb_passages"]:
            col1, col2 = st.columns(2)
            col1.metric("Passages indexés", nombre(stats["nb_passages"]))
            col2.metric("Documents", stats["nb_documents"])
        else:
            st.warning("Base vide : indexe le corpus (`POST /index`).")
        st.caption(f"Recherche {etat['recherche']} · embeddings {etat['modele_embedding'].split('/')[-1]}")

    st.divider()
    st.subheader("Réglages")
    k = st.slider("Nombre de passages (K)", 1, 10, 5)
    format_choisi = st.selectbox("Format des sources", FORMATS)

    st.divider()
    st.subheader("Questions d'exemple")
    for i, q in enumerate(questions_exemple()):
        st.button(q, key=f"exemple_{i}", use_container_width=True, on_click=demander, args=(q,))

    st.divider()
    if st.button("Nouvelle conversation", icon=":material/refresh:", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# barre du haut : nom à gauche, interrupteur de thème à droite
gauche, droite = st.columns([3, 1], vertical_alignment="center")
gauche.html('<div class="nl-marque">NeuroLex</div>')
theme = "sombre" if droite.toggle("Thème sombre", value=True, key="theme_sombre") else "clair"
st.html(interface.css(theme))
st.html(interface.SCRIPT_SPOTLIGHT, unsafe_allow_javascript=True)
G = interface.couleurs_graphiques(theme)
ENCRE, ENCRE_2, GRILLE, FOND, SURFACE, COULEUR_SERIE = (G["encre"], G["encre_2"], G["grille"], G["fond"],
                                                        G["surface"], G["serie"])

onglet_chat, onglet_analyse = st.tabs(["Chat", "Analyse du corpus"])

with onglet_analyse:
    afficher_analyse()

with onglet_chat:
    question = st.session_state.pop("question_en_cours", None)
    if question:
        st.session_state.messages.append({"role": "user", "texte": question})

    if not st.session_state.messages:
        # accueil vide : titre, saisie, puis les questions d'exemple en cartes
        st.html(interface.html_accueil(stats["nb_documents"] if stats else None))
        st.chat_input("Pose une question sur la réglementation de l'IA…", key="saisie", on_submit=saisie_envoyee)
        colonnes = st.columns(2)
        for i, q in enumerate(questions_exemple()):
            colonnes[i % 2].button(q, key=f"suggestion_{i}", on_click=demander, args=(q,), use_container_width=True,
                                   wrap=True)
    else:
        for m in st.session_state.messages:
            afficher_message(m)
        attente = st.empty()
        st.chat_input("Pose une question…", key="saisie", on_submit=saisie_envoyee)
        if question:
            # la requête tourne dans un fil à part : l'indicateur affiche le temps écoulé pendant l'attente
            debut = time.time()
            with ThreadPoolExecutor(max_workers=1) as executeur:
                requete = executeur.submit(poser, question, k, format_choisi)
                while not requete.done():
                    attente.html(interface.html_attente(time.time() - debut))
                    time.sleep(0.25)
            st.session_state.messages.append(requete.result())
            st.rerun()
