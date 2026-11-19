"""
Graphique de la comparaison des découpages (sortie de src/comparer_chunking.py).

Trois petits graphiques côte à côte, même échelle 0-1 : document attendu dans le Top-K,
réponse dans le Top-K, MRR réponse. Pour chaque configuration, une barre « vecteurs seuls »
et une barre « hybride ».

Usage :
    python src/graphique_chunking.py      # -> docs/img/comparaison_chunking.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

SORTIE = config.ROOT / "docs" / "img" / "comparaison_chunking.png"

# palette de référence (skill dataviz) : emplacements 1 et 2, fond et encres neutres
SURFACE, TEXTE, TEXTE_SECONDAIRE = "#fcfcfb", "#0b0b0b", "#52514e"
GRILLE, AXE = "#e1e0d9", "#c3c2b7"
MODES = [("vecteurs", "Vecteurs seuls", "#2a78d6"), ("hybride", "Hybride BM25 + vecteurs", "#eb6834")]
METRIQUES = [("doc", "Document attendu dans le Top-{k}"),
             ("reponse", "Réponse dans le Top-{k}"),
             ("mrr_reponse", "MRR réponse")]


def main():
    resultats = json.loads((config.PROCESSED / "comparaison_chunking.json").read_text(encoding="utf-8"))
    k = config.TOP_K
    configs = [r["config"] for r in resultats]
    largeur = 0.34

    plt.rcParams.update({"font.size": 9, "text.color": TEXTE, "axes.labelcolor": TEXTE_SECONDAIRE,
                         "xtick.color": TEXTE_SECONDAIRE, "ytick.color": TEXTE_SECONDAIRE})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor=SURFACE)
    for ax, (cle, titre) in zip(axes, METRIQUES):
        ax.set_facecolor(SURFACE)
        for j, (mode, _, couleur) in enumerate(MODES):
            valeurs = [r[mode][cle] for r in resultats]
            # 2 px d'air entre les deux barres d'un groupe
            positions = [i + (j - 0.5) * (largeur + 0.02) for i in range(len(configs))]
            barres = ax.bar(positions, valeurs, width=largeur, color=couleur, zorder=3)
            for b, v in zip(barres, valeurs):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.5, color=TEXTE_SECONDAIRE)
        ax.set_title(titre.format(k=k), fontsize=10, color=TEXTE, loc="left")
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([c.replace(":", "\n", 1) for c in configs], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color=GRILLE, linewidth=0.8, zorder=0)
        ax.tick_params(length=0)
        for cote in ("top", "right", "left"):
            ax.spines[cote].set_visible(False)
        ax.spines["bottom"].set_color(AXE)

    poignees = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODES]
    fig.legend(poignees, [nom for _, nom, _ in MODES], loc="upper right", ncol=2, frameon=False, fontsize=9)
    n = len(resultats[0]["vecteurs"]["details"])
    fig.suptitle(f"Découpage des passages : recherche vectorielle seule ou hybride ({n} questions, Top-{k})",
                 x=0.01, ha="left", fontsize=11, color=TEXTE)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE, dpi=150, facecolor=SURFACE)
    print(f"Graphique : {SORTIE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
