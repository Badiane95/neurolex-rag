"""
Graphique avant / après de l'évaluation (validation et test, 3 exécutions chacune).

Une barre par étape (départ, final) pour chaque jeu de questions : part de réponses correctes en moyenne,
avec le score de chaque exécution écrit au-dessus. Données : analyse.scores_avant_apres().

Usage :
    python src/graphique_evaluation.py      # -> docs/img/evaluation_avant_apres.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyse
import config

SORTIE = config.ROOT / "docs" / "img" / "evaluation_avant_apres.png"

# même palette que graphique_chunking.py : départ en gris (référence), final en couleur d'accent
SURFACE, TEXTE, TEXTE_SECONDAIRE = "#fcfcfb", "#0b0b0b", "#52514e"
GRILLE, AXE = "#e1e0d9", "#c3c2b7"
ETAPES = [("départ", "Départ (qwen2.5:3b, e5-small)", "#a3a29a"),
          ("final", "Final (qwen2.5:7b, e5-base, reranker)", "#2a78d6")]
JEUX = ["validation", "test"]


def main():
    scores = analyse.scores_avant_apres()
    largeur = 0.34
    plt.rcParams.update({"font.size": 9, "text.color": TEXTE, "axes.labelcolor": TEXTE_SECONDAIRE,
                         "xtick.color": TEXTE_SECONDAIRE, "ytick.color": TEXTE_SECONDAIRE})
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    etiquettes = []
    for i, jeu in enumerate(JEUX):
        t_jeu = scores[scores["jeu"] == jeu]
        etiquettes.append(f"{jeu.capitalize()} ({t_jeu['total'].iloc[0]} questions)")
        for j, (etape, _, couleur) in enumerate(ETAPES):
            t = t_jeu[t_jeu["etape"] == etape]
            if t.empty:
                continue
            x = i + (j - 0.5) * (largeur + 0.02)
            moyenne = t["pourcentage"].mean()
            ax.bar(x, moyenne, width=largeur, color=couleur, zorder=3)
            texte = " · ".join(str(v) for v in t["score"]) + f" / {t['total'].iloc[0]}"
            ax.text(x, moyenne + 2, texte, ha="center", va="bottom", fontsize=8.5, color=TEXTE)
    for _, nom, couleur in ETAPES:
        ax.bar(0, 0, color=couleur, label=nom)
    ax.set_xticks(range(len(JEUX)))
    ax.set_xticklabels(etiquettes)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v} %" for v in range(0, 101, 20)])
    ax.set_ylabel("Réponses correctes (moyenne de 3 exécutions)")
    ax.set_title("Validation et test progressent ensemble", fontsize=11, color=TEXTE, loc="left")
    ax.grid(axis="y", color=GRILLE, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.spines["bottom"].set_color(AXE)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    fig.tight_layout()
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE, dpi=150, facecolor=SURFACE)
    print(f"Graphique enregistré : {SORTIE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
