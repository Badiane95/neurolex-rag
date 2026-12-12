"""
Habillage de l'interface Streamlit : thèmes clair et sombre, CSS, et HTML des messages du chat.

Aucun appel à Streamlit ici : les fonctions renvoient du texte (CSS ou HTML), ce qui permet de les tester.
Polices système uniquement, aucune ressource externe.
"""

import html
import re

THEMES = {
    "sombre": {
        "fond": "#0B1F3A", "surface": "#11294A", "ligne": "#2A4670", "bulle": "#1B3A63",
        "texte": "#EDF1F7", "texte_2": "#B3C2D6", "texte_3": "#9AACC4",
        "accent": "#F2C063", "accent_2": "#8A6D2E", "reflet": "#FFF3D6",
        "spot": "rgba(242, 192, 99, 0.16)", "grille": "rgba(255, 255, 255, 0.07)",
        "balayage": "rgba(242, 192, 99, 0.05)", "graphique_grille": "#2A4670",
        "erreur_fond": "#3A1A26", "erreur_texte": "#FFD3D3", "alerte_fond": "#3A2E12", "alerte_texte": "#FBE3A6",
        "succes_fond": "#12352C", "succes_texte": "#BFEBD6", "info_fond": "#13304F", "info_texte": "#CFE3FA",
    },
    "clair": {
        "fond": "#F7F6F2", "surface": "#FFFFFF", "ligne": "#D9DDE4", "bulle": "#ECEAE3",
        "texte": "#172033", "texte_2": "#475569", "texte_3": "#56657A",
        "accent": "#8A5A00", "accent_2": "#D8BE86", "reflet": "#C78F1C",
        "spot": "rgba(138, 90, 0, 0.08)", "grille": "rgba(23, 32, 51, 0.07)",
        "balayage": "rgba(138, 90, 0, 0.04)", "graphique_grille": "#E1E0D9",
        "erreur_fond": "#FDECEC", "erreur_texte": "#8A1C1C", "alerte_fond": "#FBF1DC", "alerte_texte": "#6B4A00",
        "succes_fond": "#E6F4EC", "succes_texte": "#1E5B3A", "info_fond": "#E8F0FA", "info_texte": "#1D3F6B",
    },
}

POLICE = '"Segoe UI", "Noto Sans", system-ui, -apple-system, sans-serif'


def _luminance(couleur):
    r, g, b = (int(couleur.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contraste(c1, c2):
    """Rapport de contraste WCAG entre deux couleurs #RRGGBB."""
    l1, l2 = sorted([_luminance(c1), _luminance(c2)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def couleurs_graphiques(theme):
    t = THEMES[theme]
    return {"encre": t["texte"], "encre_2": t["texte_2"], "grille": t["graphique_grille"],
            "fond": t["fond"], "surface": t["surface"], "serie": t["accent"]}


def pastille(source):
    """[1] fichier.pdf · p. 12 (nom du fichier sans le dossier, pas de page pour HTML et TXT)."""
    fichier = re.split(r"[\\/]", source["fichier"])[-1]
    page = f" · p. {source['page']}" if source.get("page") is not None else ""
    if source.get("page_fin") is not None:
        page += f"-{source['page_fin']}"
    return f"[{source['numero']}] {fichier}{page}"


def html_reponse(texte):
    texte = html.escape(texte)
    texte = re.sub(r"\[(\d+)\]", r'<span class="cit">[\1]</span>', texte)
    classe = "nl-rep nl-inconnu" if texte.startswith("Je ne sais pas") else "nl-rep"
    return f'<div class="{classe} nl-msg">{texte}</div>'


def html_utilisateur(texte):
    return f'<div class="nl-ligne-bulle nl-msg"><div class="nl-bulle">{html.escape(texte)}</div></div>'


def html_sources(sources):
    """Une pastille par passage (cités d'abord) ; un clic déplie titre, page, score et extrait."""
    if not sources:
        return ""
    blocs = []
    for s in sorted(sources, key=lambda s: not s["citee"]):
        page = f"page {s['page']}" if s.get("page") is not None else "sans pagination"
        if s.get("page_fin") is not None:
            page = f"pages {s['page']} à {s['page_fin']}"
        statut = "cité dans la réponse" if s["citee"] else "consulté, non cité"
        extrait = s["extrait"] if len(s["extrait"]) <= 600 else s["extrait"][:600].rsplit(" ", 1)[0] + " …"
        lien = ""
        if s.get("url"):
            lien = f'<a href="{html.escape(s["url"], quote=True)}" target="_blank" rel="noopener">Document d\'origine</a>'
        blocs.append(
            f'<details class="nl-src{" citee" if s["citee"] else ""}">'
            f'<summary>{html.escape(pastille(s))}</summary>'
            f'<div class="nl-detail"><b>{html.escape(s.get("titre") or s["fichier"])}</b>'
            f'<small>{page} · {s["format"].upper()} · score {s["score"]:.4f} · {statut}</small>'
            f'<p>{html.escape(extrait)}</p>{lien}</div></details>')
    return f'<div class="nl-sources">{"".join(blocs)}</div>'


def html_meta(texte):
    return f'<div class="nl-meta">{html.escape(texte)}</div>'


def html_attente(secondes):
    return ('<div class="nl-attente"><span class="nl-points"><i></i><i></i><i></i></span>'
            f'Recherche des passages puis rédaction par le modèle local… <b>{int(secondes)} s</b></div>')


def html_accueil(nb_documents=None):
    corpus = f"{nb_documents} documents : " if nb_documents else ""
    return ('<div class="nl-accueil nl-msg"><h1 class="nl-titre">Réglementation de l\'IA</h1>'
            f'<p class="nl-sous">{corpus}AI Act, CNIL, rapports français, UNESCO, Conseil de l\'Europe. '
            'Réponses générées en local, chaque affirmation renvoie à un passage du corpus.</p></div>')


# Spotlight des cartes de suggestion : la position de la souris est passée au CSS (--x, --y).
SCRIPT_SPOTLIGHT = """<script>
if (!window.nlSpotlight) {
  window.nlSpotlight = true;
  document.addEventListener("pointermove", (e) => {
    const b = e.target.closest && e.target.closest('[class*="st-key-suggestion"] button');
    if (!b) return;
    const r = b.getBoundingClientRect();
    b.style.setProperty("--x", (e.clientX - r.left) + "px");
    b.style.setProperty("--y", (e.clientY - r.top) + "px");
  });
}
</script>"""


def css(theme):
    t = THEMES[theme]
    variables = "".join(f"--nl-{cle.replace('_', '-')}: {valeur};" for cle, valeur in t.items())
    return f"<style>:root {{ {variables} --nl-police: {POLICE}; color-scheme: {'dark' if theme == 'sombre' else 'light'}; }}" + REGLES + "</style>"


REGLES = """
/* ---------- fond : grille fine qui s'efface vers le bas, balayage lumineux lent ---------- */
.stApp { background: var(--nl-fond); color: var(--nl-texte); font-family: var(--nl-police); }
.stApp::before { content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image: linear-gradient(var(--nl-grille) 1px, transparent 1px),
                    linear-gradient(90deg, var(--nl-grille) 1px, transparent 1px);
  background-size: 32px 32px;
  -webkit-mask: radial-gradient(75% 60% at 50% 0, #000 0, transparent 100%);
          mask: radial-gradient(75% 60% at 50% 0, #000 0, transparent 100%); }
.stApp::after { content: ""; position: fixed; left: 0; right: 0; top: -30vh; height: 30vh; pointer-events: none; z-index: 0;
  background: linear-gradient(180deg, transparent, var(--nl-balayage), transparent);
  animation: nl-balayage 14s linear infinite; }
@keyframes nl-balayage { from { transform: translateY(0); } to { transform: translateY(160vh); } }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] { position: relative; z-index: 1; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 760px; padding-top: 2.5rem; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: transparent; }
[data-testid="stBottomBlockContainer"] { max-width: 760px; }

/* ---------- texte et widgets Streamlit ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label, .stApp span,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] { color: var(--nl-texte); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"] p, [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {
  color: var(--nl-texte-2) !important; }
[data-testid="stCaptionContainer"] { opacity: 1 !important; }  /* Streamlit l'atténue à 60 % : contraste insuffisant */
[data-testid="stMetricValue"] { color: var(--nl-texte); }
.stApp h1, .stApp h2, .stApp h3 { font-family: var(--nl-police); letter-spacing: -0.01em; }
.stApp a { color: var(--nl-accent); }
[data-testid="stSidebar"] { background: var(--nl-surface); border-right: 1px solid var(--nl-ligne); }
[data-testid="stSidebar"] hr, .stApp hr { border-color: var(--nl-ligne); }
.stButton button, [data-testid="stBaseButton-secondary"] { background: var(--nl-surface); color: var(--nl-texte);
  border: 1px solid var(--nl-ligne); border-radius: 8px; }
.stButton button:hover { border-color: var(--nl-accent); color: var(--nl-texte); }
.stButton button:focus-visible, .stApp summary:focus-visible, .stApp a:focus-visible {
  outline: 2px solid var(--nl-accent); outline-offset: 2px; }
[data-testid="stSelectbox"] [role="group"], [role="listbox"], [role="option"] { background: var(--nl-fond) !important;
  color: var(--nl-texte); border-color: var(--nl-ligne); }
[role="option"]:hover, [role="option"][data-focused="true"] { background: var(--nl-bulle); }
[data-testid="stSelectbox"] input { color: var(--nl-texte); }
[data-testid="stSelectbox"] svg { fill: var(--nl-texte-2); color: var(--nl-texte-2); }
[data-testid="stSlider"] [role="slider"] { background: var(--nl-accent); }
[data-testid="stSliderThumbValue"] { color: var(--nl-texte); }
[data-testid="stExpander"] details { background: var(--nl-surface); border: 1px solid var(--nl-ligne); border-radius: 8px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--nl-texte); }
[data-testid="stTable"] table, [data-testid="stTable"] th, [data-testid="stTable"] td { color: var(--nl-texte);
  background: var(--nl-surface); border-color: var(--nl-ligne); font-size: 0.82rem; }
[data-testid="stTable"] th { color: var(--nl-texte-2); }

/* messages d'état (API arrêtée, Ollama 503, base vide…) : couleurs propres à chaque thème */
[data-testid="stAlertContainer"] { border-radius: 8px; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background: var(--nl-erreur-fond); }
[data-testid="stAlertContentError"] *, [data-testid="stAlertContentError"] svg { color: var(--nl-erreur-texte) !important; fill: var(--nl-erreur-texte); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background: var(--nl-alerte-fond); }
[data-testid="stAlertContentWarning"] *, [data-testid="stAlertContentWarning"] svg { color: var(--nl-alerte-texte) !important; fill: var(--nl-alerte-texte); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background: var(--nl-succes-fond); }
[data-testid="stAlertContentSuccess"] *, [data-testid="stAlertContentSuccess"] svg { color: var(--nl-succes-texte) !important; fill: var(--nl-succes-texte); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background: var(--nl-info-fond); }
[data-testid="stAlertContentInfo"] *, [data-testid="stAlertContentInfo"] svg { color: var(--nl-info-texte) !important; fill: var(--nl-info-texte); }
[data-testid="stAlertContainer"] code { background: rgba(127, 127, 127, 0.18); }
[data-testid="stAlertContainer"] a { text-decoration: underline; }

/* onglets */
[data-baseweb="tab-list"] { background: transparent; gap: 1.2rem; }
[data-baseweb="tab"] { background: transparent; }
[data-baseweb="tab"] p { color: var(--nl-texte-2); }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--nl-texte); font-weight: 600; }
[data-baseweb="tab-highlight"] { background: var(--nl-accent); }
[data-baseweb="tab-border"] { background: var(--nl-ligne); }

/* zone de saisie : grande, arrondie, bouton d'envoi plein */
[data-testid="stChatInput"] { background: var(--nl-surface); border: 1px solid var(--nl-ligne); border-radius: 22px;
  padding: 0.45rem 0.5rem 0.45rem 0.9rem; }
[data-testid="stChatInput"]:focus-within { border-color: var(--nl-accent); }
[data-testid="stChatInput"] > div { background: transparent; border: none; }
[data-testid="stChatInputTextArea"] { color: var(--nl-texte); font-size: 1rem; min-height: 2.6rem; }
[data-testid="stChatInputTextArea"]::placeholder { color: var(--nl-texte-3); opacity: 1; }
[data-testid="stChatInputSubmitButton"] { background: var(--nl-accent); border-radius: 50%; width: 2.3rem; height: 2.3rem; }
[data-testid="stChatInputSubmitButton"] svg { fill: var(--nl-fond); color: var(--nl-fond); }

/* ---------- accueil ---------- */
.nl-accueil { text-align: center; margin: 3.5rem 0 1.6rem; }
.nl-titre { font: 700 3rem/1.1 var(--nl-police); letter-spacing: -0.02em; margin: 0 0 0.8rem; padding: 0;
  background: linear-gradient(100deg, var(--nl-texte) 35%, var(--nl-accent) 47%, var(--nl-reflet) 50%,
                                      var(--nl-accent) 53%, var(--nl-texte) 65%);
  background-size: 250% 100%; background-position: 100% 0;
  -webkit-background-clip: text; background-clip: text; color: transparent !important;
  animation: nl-reflet 7s ease-in-out infinite; }
@keyframes nl-reflet { 0%, 15% { background-position: 100% 0; } 60%, 100% { background-position: 0 0; } }
.nl-sous { color: var(--nl-texte-2) !important; max-width: 30rem; margin: 0 auto; line-height: 1.55; }

/* cartes de suggestion avec spotlight */
[class*="st-key-suggestion"] button { position: relative; overflow: hidden; width: 100%; min-height: 5.2rem;
  text-align: left; justify-content: flex-start; align-items: flex-start; padding: 0.9rem 1rem;
  background: var(--nl-surface); border: 1px solid var(--nl-ligne); border-radius: 8px;
  transition: border-color 0.2s; animation: nl-apparition 0.5s ease-out both; }
[class*="st-key-suggestion"] button > div, [class*="st-key-suggestion"] [data-testid="stMarkdownContainer"] {
  width: 100%; justify-content: flex-start; text-align: left; }
[class*="st-key-suggestion"] button p { text-align: left; font-size: 0.92rem; line-height: 1.45; position: relative; z-index: 1; }
[class*="st-key-suggestion"] button::before { content: ""; position: absolute; inset: 0; opacity: 0; transition: opacity 0.25s;
  background: radial-gradient(240px circle at var(--x, 50%) var(--y, 50%), var(--nl-spot), transparent 70%); }
[class*="st-key-suggestion"] button:hover { border-color: var(--nl-accent-2); }
[class*="st-key-suggestion"] button:hover::before { opacity: 1; }
.st-key-suggestion_1 button { animation-delay: 0.06s; } .st-key-suggestion_2 button { animation-delay: 0.12s; }
.st-key-suggestion_3 button { animation-delay: 0.18s; }

/* ---------- messages ---------- */
.nl-msg { animation: nl-apparition 0.45s ease-out both; }
@keyframes nl-apparition { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.nl-ligne-bulle { display: flex; justify-content: flex-end; margin: 1.4rem 0 0.4rem; }
.nl-bulle { max-width: 78%; background: var(--nl-bulle); color: var(--nl-texte); border-radius: 18px 18px 4px 18px;
  padding: 0.7rem 1rem; line-height: 1.5; white-space: pre-wrap; }
.nl-rep { color: var(--nl-texte); font-size: 1.02rem; line-height: 1.7; margin: 0.6rem 0 0.7rem; }
.stApp .nl-inconnu { color: var(--nl-texte-2); }
.stApp .cit { color: var(--nl-accent); font-weight: 650; font-size: 0.85em; margin-left: 1px; }
.nl-sources { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.5rem; }
.nl-src summary { list-style: none; cursor: pointer; font-size: 0.8rem; color: var(--nl-texte-2);
  border: 1px dashed var(--nl-ligne); border-radius: 6px; padding: 0.22rem 0.65rem; background: var(--nl-surface);
  transition: border-color 0.15s, color 0.15s; }
.nl-src summary::-webkit-details-marker { display: none; }
.nl-src.citee summary { border: 1px solid var(--nl-accent); color: var(--nl-accent); }
.nl-src summary:hover { border-color: var(--nl-accent); color: var(--nl-texte); }
.nl-src[open] { flex-basis: 100%; }
.nl-src[open] summary { display: inline-block; border-style: solid; color: var(--nl-texte); }
.nl-detail { margin-top: 0.45rem; border: 1px solid var(--nl-ligne); border-left: 3px solid var(--nl-accent);
  border-radius: 8px; padding: 0.8rem 1rem; background: var(--nl-surface); font-size: 0.88rem; line-height: 1.55;
  animation: nl-apparition 0.25s ease-out both; }
.nl-detail b { color: var(--nl-texte); }
.nl-detail small { display: block; color: var(--nl-texte-2); margin: 0.15rem 0 0.5rem; }
.stApp .nl-detail p { color: var(--nl-texte-2); font-size: 0.88rem; line-height: 1.55; margin: 0 0 0.4rem; }
.nl-meta { color: var(--nl-texte-3); font-size: 0.78rem; margin-bottom: 1rem; }

/* attente : trois points qui pulsent + temps écoulé */
.nl-attente { color: var(--nl-texte-2); font-size: 0.92rem; display: flex; align-items: center; gap: 0.7rem; margin: 0.8rem 0; }
.nl-attente b { color: var(--nl-texte); font-variant-numeric: tabular-nums; }
.nl-points { display: inline-flex; gap: 4px; }
.nl-points i { width: 7px; height: 7px; border-radius: 50%; background: var(--nl-accent); animation: nl-point 1.2s infinite ease-in-out; }
.nl-points i:nth-child(2) { animation-delay: 0.15s; } .nl-points i:nth-child(3) { animation-delay: 0.3s; }
@keyframes nl-point { 0%, 80%, 100% { opacity: 0.25; transform: scale(0.8); } 40% { opacity: 1; transform: none; } }

/* barre du haut : marque + interrupteur */
.nl-marque { font-weight: 700; letter-spacing: -0.01em; color: var(--nl-texte); padding-top: 0.35rem; }

@media (prefers-reduced-motion: reduce) {
  .stApp::after { animation: none; display: none; }
  .nl-titre { animation: none; background-position: 0 0;
    background: none; color: var(--nl-texte) !important; }
  .nl-msg, .nl-detail, [class*="st-key-suggestion"] button { animation: none; }
  .nl-points i { animation: none; opacity: 1; }
  [class*="st-key-suggestion"] button::before, .nl-src summary { transition: none; }
}
"""
