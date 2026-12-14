"""Maps of the predicted dominant species for every 2022 stand, and of the wrong predictions.

Uses the spatial cross-validation predictions (scripts/train_transformer_2022.py
--cv-fold 0..4): every labelled stand is predicted by a Transformer that never
saw it, so the wrong predictions shown are honest errors, not in-sample fits.

Writes to analysis/metsaregister_2022/figures/:
  species_map_2022.png         every stand coloured by its predicted species
  species_errors_map_2022.png  the wrongly predicted stands only: left what the
                               model predicted, right what the register says
  ..._slide.png                the same without titles and notes, for slides
  species_errors_table.csv     wrong predictions by true and predicted species
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_map_2022 import DOTS, INK, PAPER, QUIET, centroids, load_predictions, TREESPECIES  # noqa: E402

OUT = Path("analysis/metsaregister_2022/figures")
# Fixed species order and colours (dataviz reference categorical palette, slots 1-6
# in order of how common the species is), the same on every map.
SPECIES = [("KS", "kask", "#257de0"), ("MA", "mänd", "#f47230"), ("KU", "kuusk", "#00b894"),
           ("LV", "hall lepp", "#f2a600"), ("HB", "haab", "#ee7fac"), ("LM", "must lepp", "#008a17")]
COLOUR = {code: col for code, _, col in SPECIES}


def legend(ax, counts=None, loc=(1.0, 0.05), title="Liik"):
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=col, markeredgewidth=0,
                      label=f"{name} ({code})" + (f": {counts.get(code, 0):,}".replace(",", " ") if counts is not None else ""))
               for code, name, col in SPECIES]
    leg = ax.legend(handles=handles, title=title, loc="lower left", bbox_to_anchor=loc, frameon=False,
                    fontsize=10, title_fontsize=11, labelcolor=INK)
    leg.get_title().set_color(INK)


def frame(ax, c):
    ax.set_facecolor(PAPER)
    ax.set_aspect("equal")
    ax.set_xlim(c.x.min() - 5000, c.x.max() + 5000)
    ax.set_ylim(c.y.min() - 5000, c.y.max() + 5000)
    ax.axis("off")


def dots(ax, d, column, size):
    # One scatter in random order: drawing species one after another would let the
    # last one cover the rest and look commoner than it is.
    s = d.sample(frac=1, random_state=42)
    ax.scatter(s.x, s.y, s=size, c=s[column].map(COLOUR), linewidths=0, rasterized=True, zorder=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stands", type=Path, default=TREESPECIES / "data/processed/Metsaregister_2022_valid_unique.gpkg")
    args = ap.parse_args()
    c = centroids(args.stands)
    p = load_predictions("cv", "all").merge(c, on="id")
    p["ok"] = p.pred == p.dominant
    n = f"{len(p):,}".replace(",", " ")
    acc = f"{p.ok.mean() * 100:.1f}".replace(".", ",")
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- 1. predicted species for every stand
    for plain in (False, True):
        fig, ax = plt.subplots(figsize=(12, 7.6), dpi=200)
        fig.patch.set_facecolor(PAPER)
        frame(ax, c)
        dots(ax, p, "pred", 0.35)
        legend(ax, None if plain else p.pred.value_counts().to_dict(), title="Ennustatud liik")
        if not plain:
            fig.text(0.04, 0.95, "Mudeli ennustatud peamine puuliik igal eraldisel", fontsize=17, fontweight="bold", color=INK)
            fig.text(0.04, 0.915, f"{n} eraldist. Ristvalideerimine: iga eraldist ennustas Transformer, mis seda "
                     f"treeningul ei näinud. Õige {acc} % eraldistest.", fontsize=11, color=QUIET)
            fig.text(0.04, 0.03, "Liik = suurima osakaaluga liik kuue põhiliigi seast. Allikas: masinoppe-projekt-p11, "
                     "scripts/species_map_2022.py", fontsize=9, color=QUIET)
        out = OUT / ("species_map_2022_slide.png" if plain else "species_map_2022.png")
        fig.savefig(out, facecolor=PAPER, bbox_inches="tight", pad_inches=0.1 if plain else 0.3)
        plt.close(fig)
        print("wrote", out)

    # ---- 2. wrong predictions: predicted (left) and register (right)
    w = p[~p.ok]
    table = pd.crosstab(w.dominant, w.pred).reindex(index=[s for s, _, _ in SPECIES], columns=[s for s, _, _ in SPECIES])
    table.index.name, table.columns.name = "register", "predicted"
    table.to_csv(OUT / "species_errors_table.csv")
    for plain in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), dpi=200)
        fig.patch.set_facecolor(PAPER)
        for ax, column, head in ((axes[0], "pred", "Mida mudel ennustas"), (axes[1], "dominant", "Mis on registris")):
            frame(ax, c)
            ax.scatter(c.x, c.y, s=0.08, c=DOTS, linewidths=0, rasterized=True, zorder=1)
            dots(ax, w, column, 0.5)
            ax.set_title(head, fontsize=14, fontweight="bold", color=INK, loc="left")
        legend(axes[1], None, loc=(1.0, 0.05))
        if not plain:
            wn = f"{len(w):,}".replace(",", " ")
            share = f"{len(w) / len(p) * 100:.1f}".replace(".", ",")
            top = w.groupby(["dominant", "pred"]).size().sort_values(ascending=False).head(3)
            name = {code: nm for code, nm, _ in SPECIES}
            tops = ", ".join(f"{name[a]} → {name[b]} {v:,}".replace(",", " ") for (a, b), v in top.items())
            fig.text(0.03, 1.0, f"Valeennustused: {wn} eraldist ({share} %)", fontsize=17, fontweight="bold", color=INK)
            ks = f"{(w.dominant == 'KS').mean() * 100:.0f}"
            fig.text(0.03, 0.955, f"{ks} % vigadest on registris kase-eraldised. Sagedasemad (registris → ennustus): {tops}. "
                     "Hallid täpid: kõik eraldised.", fontsize=11, color=QUIET)
            fig.text(0.03, 0.02, "Ristvalideerimine, iga eraldist ennustas Transformer, mis seda treeningul ei näinud. "
                     "Allikas: masinoppe-projekt-p11, scripts/species_map_2022.py", fontsize=9, color=QUIET)
        out = OUT / ("species_errors_map_2022_slide.png" if plain else "species_errors_map_2022.png")
        fig.savefig(out, facecolor=PAPER, bbox_inches="tight", pad_inches=0.1 if plain else 0.3)
        plt.close(fig)
        print("wrote", out)
    print(table.to_string())


if __name__ == "__main__":
    main()
