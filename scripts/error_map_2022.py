"""Map of where the final 2022 model is right and wrong, on a 10 km grid.

Each 10 km square with at least --min-stands stands is coloured by the final
model's accuracy there (dominant species, six classes), relative to the overall
accuracy. By default it uses the validation and test stands: the final model's
Transformers were trained on the training stands only, so both are unseen, and
together they cover twice as many squares as the test split alone (the split
is by 5 km blocks). --split test uses the test stands only. Colours: blue = better than average, red = worse, grey = about
average. All 2022 stands are drawn underneath as light grey dots, so the
outline of Estonia's forest shows where squares are missing.

Inputs: outputs/metsaregister_2022/cls6_ensemble_predictions.parquet (from
scripts/evaluate_2022_models.py --classes 6) and the stand polygons
(TreeSpecies Metsaregister_2022_valid_unique.gpkg; their centroids are cached
in outputs/metsaregister_2022/stand_centroids.parquet).

Writes analysis/metsaregister_2022/figures/accuracy_map_2022.png and
accuracy_map_cells.csv (one row per square: accuracy, stands, centre).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyogrio  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

TREESPECIES = Path(r"C:\Users\ADMIN\Documents\GitHub\TreeSpecies")
PRED = Path("outputs/metsaregister_2022/cls6_ensemble_predictions.parquet")
CACHE = Path("outputs/metsaregister_2022/stand_centroids.parquet")
OUT = Path("analysis/metsaregister_2022/figures")

# Diverging blue <-> red around the overall accuracy, neutral grey in the middle
# (dataviz reference palette: blue ramp steps, red series colour and tints).
COLOURS = ["#a4262c", "#ec4647", "#f5b0ad", "#dcdcd5", "#9dc8f7", "#338ced", "#1757ac"]
PAPER, INK, QUIET, DOTS = "#F6F5EF", "#14261F", "#4A5A52", "#d9d8d0"


def centroids(stands: Path) -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    g = pyogrio.read_dataframe(stands, columns=["id"])
    pts = g.geometry.representative_point()
    c = pd.DataFrame({"id": pd.to_numeric(g["id"]).astype(np.int64), "x": pts.x.to_numpy(), "y": pts.y.to_numpy()})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    c.to_parquet(CACHE, index=False)
    return c


SP6 = ["HB", "KS", "KU", "LM", "LV", "MA"]
CV = Path("outputs/metsaregister_2022/cv")


def load_predictions(source: str, split: str) -> pd.DataFrame:
    """id, subregion, dominant, pred for the stands the map scores.

    final: the final model (six-Transformer average) on its unseen stands
    (validation + test, or test only). cv: spatial cross-validation
    (scripts/train_transformer_2022.py --cv-fold 0..4), one Transformer per
    fold; every labelled stand is predicted by the fold model that never saw it.
    """
    if source == "final":
        p = pd.read_parquet(PRED)
        splits = ["val", "test"] if split == "val+test" else ["test"]
        p = p[p.dataset_split.isin(splits)]
        return p.rename(columns={"ensemble_pred": "pred"})[["id", "subregion", "dominant", "pred"]]
    files = sorted(CV.glob("fold*_predictions.parquet"))
    if not files:
        raise SystemExit(f"no cross-validation predictions in {CV}")
    d = pd.concat([pd.read_parquet(f) for f in files])
    d = d[d.dataset_split == "test"]
    if d.id.duplicated().any():
        raise SystemExit("a stand is predicted by more than one fold")
    d["pred"] = np.array(SP6)[d[[f"tf_prob_{s}" for s in SP6]].to_numpy().argmax(1)]
    lab = pd.read_parquet("data/intermediate/metsaregister_2022_labels.parquet",
                          columns=["id", "subregion", "dominant6"]).rename(columns={"dominant6": "dominant"})
    return d[["id", "pred"]].merge(lab, on="id")[["id", "subregion", "dominant", "pred"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stands", type=Path, default=TREESPECIES / "data/processed/Metsaregister_2022_valid_unique.gpkg")
    ap.add_argument("--cell-km", type=float, default=10)
    ap.add_argument("--min-stands", type=int, default=50)
    ap.add_argument("--split", choices=("val+test", "test"), default="val+test")
    ap.add_argument("--source", choices=("final", "cv"), default="final",
                    help="final: the final model on its unseen stands; cv: spatial cross-validation, all stands "
                         "(outputs get the suffix _cv).")
    ap.add_argument("--plain", action="store_true",
                    help="Map and legend only, no title or notes (for a slide): accuracy_map_2022_slide.png.")
    args = ap.parse_args()

    c = centroids(args.stands)
    sfx = "_cv" if args.source == "cv" else ""
    p = load_predictions(args.source, args.split).merge(c, on="id", how="inner")
    p["ok"] = p.pred == p.dominant
    overall = p.ok.mean() * 100
    size = args.cell_km * 1000
    p["cx"] = (np.floor(p.x / size) + 0.5) * size
    p["cy"] = (np.floor(p.y / size) + 0.5) * size
    cells = p.groupby(["cx", "cy"]).agg(stands=("ok", "size"), accuracy=("ok", "mean")).reset_index()
    cells["accuracy"] *= 100
    shown = cells[cells.stands >= args.min_stands].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    shown.round(2).to_csv(OUT / f"accuracy_map_cells{sfx}.csv", index=False)

    # Bins: a neutral band of +-2.5 points around the overall accuracy, then
    # 5-point steps outwards (3 per side).
    edges = overall + np.array([-12.5, -7.5, -2.5, 2.5, 7.5, 12.5])
    bounds = np.concatenate([[0], edges, [100]])
    cmap, norm = ListedColormap(COLOURS), BoundaryNorm(bounds, len(COLOURS))

    fig, ax = plt.subplots(figsize=(12, 7.6), dpi=200)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.scatter(c.x, c.y, s=0.15, c=DOTS, linewidths=0, rasterized=True, zorder=1)
    for (x, y, a) in shown[["cx", "cy", "accuracy"]].itertuples(index=False):
        ax.add_patch(plt.Rectangle((x - size / 2, y - size / 2), size, size, facecolor=cmap(norm(a)),
                                   edgecolor=PAPER, linewidth=0.6, zorder=2))
    ax.set_aspect("equal")
    ax.set_xlim(c.x.min() - 5000, c.x.max() + 5000)
    ax.set_ylim(c.y.min() - 5000, c.y.max() + 5000)
    ax.axis("off")

    worse, better = (shown.accuracy < edges[2]).sum(), (shown.accuracy > edges[3]).sum()
    sub = p.groupby("subregion").ok.mean() * 100
    # Subregion1 = the islands (Saaremaa, Hiiumaa, Muhu): every stand lies west of x = 465 000.
    west, rest = sub.get("Subregion1", np.nan), sub.drop("Subregion1", errors="ignore")
    pct = lambda v: f"{v:.0f}"
    if args.plain:
        out = OUT / f"accuracy_map_2022{sfx}_slide.png"
        fig.savefig(out, facecolor=PAPER, bbox_inches="tight", pad_inches=0.1)
        print(f"wrote {out}")
        return
    fig.text(0.04, 0.95, f"Saartel on mudel täpseim ({pct(west)} %), mandri alampiirkondades {pct(rest.min())}–{pct(rest.max())} %",
             fontsize=17, fontweight="bold", color=INK)
    what = "valideerimis- ja testieraldised" if args.split == "val+test" else "testieraldised"
    n = f"{len(p):,}".replace(",", " ")
    avg = f"{overall:.1f}".replace(".", ",")
    if args.source == "cv":
        line = (f"Peamise liigi täpsus 10 km ruutude kaupa, kõik {n} eraldist. Ristvalideerimine: iga eraldist ennustas "
                f"Transformer, mis seda treeningul ei näinud; keskmine {avg} %.")
    else:
        line = (f"Peamise liigi täpsus 10 km ruutude kaupa. Lõplik mudel, {what}, mida mudel treeningul ei "
                f"näinud ({n}); keskmine {avg} %. Ruudud, kus vähemalt {args.min_stands} eraldist.")
    fig.text(0.04, 0.915, line, fontsize=11, color=QUIET)
    labels = [f"alla {edges[0]:.0f} %", f"{edges[0]:.0f}–{edges[1]:.0f} %", f"{edges[1]:.0f}–{edges[2]:.0f} %",
              f"{edges[2]:.0f}–{edges[3]:.0f} % (keskmine)", f"{edges[3]:.0f}–{edges[4]:.0f} %",
              f"{edges[4]:.0f}–{edges[5]:.0f} %", f"üle {edges[5]:.0f} %"]
    handles = [Patch(facecolor=col, edgecolor="none", label=lab) for col, lab in zip(COLOURS, labels)]
    leg = ax.legend(handles=handles[::-1], title="Täpsus ruudus", loc="lower left", bbox_to_anchor=(1.0, 0.05),
                    frameon=False, fontsize=10, title_fontsize=11, labelcolor=INK)
    leg.get_title().set_color(INK)
    med = int(shown.stands.median())
    noise = 100 * np.sqrt(overall / 100 * (1 - overall / 100) / med)
    fig.text(0.04, 0.045, f"Ruudus on keskmiselt {med} eraldist, seega juhuslik kõikumine on umbes ±{noise:.0f} p; "
             f"tegelik kõikumine ruutude vahel on ±{shown.accuracy.std():.0f} p.".replace(".", ",", 0),
             fontsize=9, color=QUIET)
    fig.text(0.04, 0.025, f"Hallid täpid: kõik 703 502 eraldist. {len(shown)} ruutu, neist alla keskmise {worse} ja üle "
             f"keskmise {better}. Allikas: masinoppe-projekt-p11, scripts/error_map_2022.py", fontsize=9, color=QUIET)
    out = OUT / f"accuracy_map_2022{sfx}.png"
    fig.savefig(out, facecolor=PAPER, bbox_inches="tight", pad_inches=0.3)
    print(f"wrote {out}: {len(shown)} squares of {len(cells)}, overall {overall:.2f} %")
    print(shown.accuracy.describe().round(1).to_string())


if __name__ == "__main__":
    main()
