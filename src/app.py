"""
Étape 6 - Interface de chat NeuroLex (Streamlit).

L'interface ne charge ni le modèle ni la base : elle appelle l'API FastAPI avec httpx.

Lancement (depuis la racine du projet, venv activé, deux terminaux) :
    uvicorn api:app --app-dir src           # terminal 1 : API
    streamlit run src/app.py                # terminal 2 : interface, http://localhost:8501
"""

import json
import os
import re
import time
from pathlib import Path

import httpx
import streamlit as st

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


def echapper(texte):
    """Neutralise le Markdown d'un extrait de document ($ = formule LaTeX pour Streamlit, * _ # etc.)."""
    return re.sub(r"([\\`*_{}\[\]<>#|$~])", r"\\\1", texte)


def nombre(n):
    return f"{n:,}".replace(",", " ")


def mettre_en_valeur_citations(reponse):
    """[1] -> [1] en gras et en couleur, pour faire le lien avec les sources."""
    return re.sub(r"\[(\d+)\]", r":blue[**[\1]**]", reponse)


def afficher_sources(sources):
    if not sources:
        return
    citees = [s for s in sources if s["citee"]]
    autres = [s for s in sources if not s["citee"]]
    if citees:
        titre = f"Sources : {len(citees)} citée{'s' if len(citees) > 1 else ''} sur {len(sources)} passages"
    else:
        titre = f"Passages consultés : {len(sources)}, aucun cité"
    with st.expander(titre):
        for s in citees + autres:
            with st.container(border=True):
                badge = ":green-badge[cité dans la réponse]" if s["citee"] else ":gray-badge[non cité]"
                st.markdown(f"**[{s['numero']}] {echapper(s['titre'] or s['fichier'])}** {badge}")
                page = f"page {s['page']}" if s["page"] is not None else "sans pagination"
                st.caption(f"`{s['fichier']}` · {page} · {s['format'].upper()} · score {s['score']:.4f}")
                extrait = s["extrait"] if len(s["extrait"]) <= 600 else s["extrait"][:600].rsplit(" ", 1)[0] + " …"
                st.caption(echapper(extrait))
                if s.get("url"):
                    st.caption(f"[Document d'origine]({s['url']})")


def afficher_message(m):
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "⚖️"):
        if m["role"] == "user":
            st.markdown(echapper(m["texte"]))
            return
        if m.get("erreur"):
            st.error(m["erreur"])
            return
        if m.get("avertissement"):
            st.warning(m["avertissement"])
        if m["reponse"].startswith("Je ne sais pas"):
            st.info(m["reponse"])
        else:
            st.markdown(mettre_en_valeur_citations(m["reponse"]))
        afficher_sources(m["sources"])
        st.caption(f"⏱ {m['duree']:.1f} s · modèle {m['modele']} · K = {m['k']}"
                   + (f" · format {m['format']}" if m.get("format") else ""))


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


# ---------------------------------------------------------------- page

st.set_page_config(page_title="NeuroLex RAG", page_icon="⚖️", layout="centered")
if "messages" not in st.session_state:
    st.session_state.messages = []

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
        stats = stats_base()
        if stats and stats["nb_passages"]:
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
    exemple = None
    for i, q in enumerate(questions_exemple()):
        if st.button(q, key=f"exemple_{i}", use_container_width=True):
            exemple = q

    st.divider()
    if st.button("Nouvelle conversation", icon=":material/refresh:", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("Réglementation de l'IA")
st.caption("Questions sur l'AI Act, la CNIL, les rapports français, l'UNESCO et le Conseil de l'Europe. "
           "Réponses générées en local, chaque affirmation renvoie à un passage du corpus.")

for m in st.session_state.messages:
    afficher_message(m)

question = st.chat_input("Pose une question sur la réglementation de l'IA…") or exemple
if question:
    message_utilisateur = {"role": "user", "texte": question}
    st.session_state.messages.append(message_utilisateur)
    afficher_message(message_utilisateur)
    with st.chat_message("assistant", avatar="⚖️"):
        with st.spinner("Recherche des passages puis rédaction par le modèle local. "
                        "Compter environ 70 s sur CPU…", show_time=True):
            reponse = poser(question, k, format_choisi)
    st.session_state.messages.append(reponse)
    st.rerun()
