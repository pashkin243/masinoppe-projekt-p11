"""Temporal Transformer on all Metsaregister 2022 stands.

Same idea as scripts/train_temporal_attention_engineered.py (attention over
the observed 10-day windows, mean+max pooling, stand features appended
before the classifier), scaled to the 2022 data and trained on the shared
labels and split:

* sequence: the 32 Sentinel-2 measurements (band and index means and
  medians) per 10-day window, standardised with training statistics; missing
  windows are masked out of attention;
* stand features: every non-window column of the v2 feature table
  (canopy height, elevation, soil, seasonal and signature features),
  median-imputed and standardised with training statistics;
* two heads: dominant species (cross-entropy, class weights 1/sqrt(freq)) and
  species composition (soft cross-entropy against the true shares).

Training uses the train split only; the epoch with the best validation
accuracy is kept. The test split is predicted but not scored here (that is
done once in scripts/evaluate_2022_models.py).

Writes outputs/metsaregister_2022/tf_predictions.parquet (val + test
probabilities and composition) and analysis/metsaregister_2022/best_models/tf_run.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

SPECIES_7 = ["HB", "KS", "KU", "LM", "LV", "MA", "MUU"]
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "NDVI", "NDRE", "NDMI", "NBR", "EVI", "CIRE"]
SEQ_COLS = [f"{b}_{s}" for b in BANDS for s in ("mean", "median")]


def windows(year=2025):
    from datetime import date, timedelta
    s, e, out = date(year, 1, 1), date(year, 12, 31), []
    while s < e:
        out.append(s.isoformat())
        s = min(s + timedelta(days=10), e)
    return out


WINDOWS = windows()


STATIC_GROUPS = ("height", "elevation", "soil", "derived")


def static_group(col):
    """Which data source a stand-level column comes from (for ablations)."""
    if col.startswith(("height_", "canopy_")):
        return "height"
    if col.startswith("elevation_"):
        return "elevation"
    if col.startswith("soil_") or col in ("sand1", "silt1", "clay1", "soc1"):
        return "soil"
    return "derived"  # seasonal means, signatures and season statistics from Sentinel-2


def cv_folds(ids, centroids, k, seed=42):
    """Fold per stand: 5 km blocks of the stand centroid, blocks shuffled into k folds."""
    c = pd.read_parquet(centroids).set_index("id").reindex(ids)
    if c.x.isna().any():
        raise ValueError(f"{int(c.x.isna().sum())} stands have no centroid in {centroids}")
    block = (np.floor(c.x / 5000).astype(np.int64) * 100_000 + np.floor(c.y / 5000).astype(np.int64)).to_numpy()
    uniq = np.unique(block)
    order = np.random.default_rng(seed).permutation(len(uniq))
    return (order % k)[np.searchsorted(uniq, block)]


def load_sequences(parquet, ids):
    pos_index = pd.Index(ids)
    win_index = {w: i for i, w in enumerate(WINDOWS)}
    arr = np.full((len(ids), len(WINDOWS), len(SEQ_COLS)), np.nan, dtype=np.float32)
    for batch in pq.ParquetFile(parquet).iter_batches(columns=["id", "date_from"] + SEQ_COLS, batch_size=1_000_000):
        f = batch.to_pandas()
        pos = pos_index.get_indexer(pd.to_numeric(f["id"]).astype(np.int64))
        win = f["date_from"].astype(str).str[:10].map(win_index)
        keep = (pos >= 0) & win.notna().to_numpy()
        v = f.loc[keep, SEQ_COLS].to_numpy(np.float32, copy=True)
        v[~np.isfinite(v)] = np.nan
        arr[pos[keep], win[keep].to_numpy(int)] = v
    return arr


class TemporalTransformer(nn.Module):
    def __init__(self, n_seq, n_static, n_classes, n_comp, n_windows, width=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(n_seq, width)
        pos = torch.arange(n_windows, dtype=torch.float32).unsqueeze(1)
        freq = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
        enc = torch.zeros(n_windows, width)
        enc[:, 0::2], enc[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
        self.register_buffer("position", enc.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.static = nn.Sequential(nn.Linear(n_static, width * 2), nn.GELU(), nn.Dropout(dropout))
        self.trunk = nn.Sequential(nn.Linear(width * 4, width * 2), nn.GELU(), nn.Dropout(dropout))
        self.cls = nn.Linear(width * 2, n_classes)
        self.comp = nn.Linear(width * 2, n_comp)

    def forward(self, seq, observed, static):
        tokens = self.proj(seq) + self.position
        enc = self.encoder(tokens, src_key_padding_mask=~observed)
        m = observed.unsqueeze(-1)
        mean = (enc * m).sum(1) / m.sum(1).clamp(min=1)
        mx = enc.masked_fill(~m, -1e4).amax(1)
        h = self.trunk(torch.cat([mean, mx, self.static(static)], 1))
        return self.cls(h), self.comp(h)


class _PooledFusion(nn.Module):
    """Shared head for the recurrent and convolutional encoders: masked mean and
    max over the observed windows, stand features appended, two outputs (as in
    TemporalTransformer)."""

    def _head(self, enc_dim, n_static, n_classes, n_comp, width, dropout):
        self.static = nn.Sequential(nn.Linear(n_static, width * 2), nn.GELU(), nn.Dropout(dropout))
        self.trunk = nn.Sequential(nn.Linear(enc_dim * 2 + width * 2, width * 2), nn.GELU(), nn.Dropout(dropout))
        self.cls = nn.Linear(width * 2, n_classes)
        self.comp = nn.Linear(width * 2, n_comp)

    def _finish(self, enc, observed, static):
        m = observed.unsqueeze(-1)
        mean = (enc * m).sum(1) / m.sum(1).clamp(min=1)
        mx = enc.masked_fill(~m, -1e4).amax(1)
        h = self.trunk(torch.cat([mean, mx, self.static(static)], 1))
        return self.cls(h), self.comp(h)


class TemporalGRU(_PooledFusion):
    """Bidirectional GRU over all windows; a missing window is zeros plus a 0/1 observed flag."""

    def __init__(self, n_seq, n_static, n_classes, n_comp, n_windows, width=64, layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(n_seq + 1, width, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self._head(width * 2, n_static, n_classes, n_comp, width, dropout)

    def forward(self, seq, observed, static):
        x = torch.cat([seq * observed.unsqueeze(-1), observed.unsqueeze(-1).to(seq.dtype)], -1)
        enc, _ = self.gru(x)
        return self._finish(enc, observed, static)


class TemporalCNN(_PooledFusion):
    """TempCNN-style 1D convolutions over the windows (kernel 5, batch norm), same inputs as the GRU."""

    def __init__(self, n_seq, n_static, n_classes, n_comp, n_windows, width=64, layers=3, dropout=0.1):
        super().__init__()
        blocks, c = [], n_seq + 1
        for _ in range(layers):
            blocks += [nn.Conv1d(c, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            c = width
        self.conv = nn.Sequential(*blocks)
        self._head(width, n_static, n_classes, n_comp, width, dropout)

    def forward(self, seq, observed, static):
        x = torch.cat([seq * observed.unsqueeze(-1), observed.unsqueeze(-1).to(seq.dtype)], -1)
        enc = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self._finish(enc, observed, static)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sentinel2", type=Path, default=Path("data/intermediate/metsaregister_2022_sentinel2_split.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/intermediate/metsaregister_2022_labels.parquet"))
    ap.add_argument("--features", type=Path, default=Path("data/processed/metsaregister_2022_features_v2.parquet"))
    ap.add_argument("--out-predictions", type=Path, default=None,
                    help="default outputs/metsaregister_2022/<tf|tf6>_predictions.parquet")
    ap.add_argument("--out-run", type=Path, default=None,
                    help="default analysis/metsaregister_2022/best_models/<tf|tf6>_run.json")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default outputs/metsaregister_2022/<tf|tf6>_model.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--comp-weight", type=float, default=1.0,
                    help="Weight of the composition loss (0: dominant species only; composition head untrained).")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--arch", choices=("transformer", "gru", "tempcnn"), default="transformer",
                    help="Temporal encoder. gru and tempcnn use --width and --layers the same way.")
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N stands (smoke test).")
    ap.add_argument("--static", default="all",
                    help="Stand-level inputs: 'all', 'none', or a comma list of " + ", ".join(STATIC_GROUPS) +
                         " (height = canopy height, elevation = terrain, soil = soil map, derived = seasonal and "
                         "signature features computed from Sentinel-2).")
    ap.add_argument("--cv-fold", type=int, default=None,
                    help="Spatial cross-validation: predict fold K (all its labelled stands), train on the other "
                         "folds; the other folds' validation stands pick the epoch. Folds are 5 km blocks "
                         "(as in the shared split), assigned at random with seed 42.")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--centroids", type=Path, default=Path("outputs/metsaregister_2022/stand_centroids.parquet"),
                    help="Stand centroids for --cv-fold (written by scripts/error_map_2022.py).")
    ap.add_argument("--train-fraction", type=float, default=1.0,
                    help="Train on this random share of the training stands (learning curve); val and test unchanged.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--classes", type=int, choices=(6, 7, 10), default=7,
                    help="6: no MUU class (label = largest of the six main species, pure-MUU stands left out). "
                         "10: the six main species plus RE, SA, TA, VA (label = largest of these ten).")
    args = ap.parse_args()
    tag = {6: "tf6", 7: "tf", 10: "tf10"}[args.classes]
    args.out_predictions = args.out_predictions or Path(f"outputs/metsaregister_2022/{tag}_predictions.parquet")
    args.out_run = args.out_run or Path(f"analysis/metsaregister_2022/best_models/{tag}_run.json")
    args.checkpoint = args.checkpoint or Path(f"outputs/metsaregister_2022/{tag}_model.pt")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

    lab = pd.read_parquet(args.labels)
    target = {6: "dominant6", 7: "dominant", 10: "dominant10"}[args.classes]
    classes = {6: SPECIES_7[:6], 7: SPECIES_7, 10: SPECIES_7[:6] + ["RE", "SA", "TA", "VA"]}[args.classes]
    lab = lab[lab["has_label"] & lab[target].notna()].reset_index(drop=True)
    if args.limit:
        lab = lab.sample(n=args.limit, random_state=args.seed).reset_index(drop=True)
    ids = lab["id"].to_numpy(np.int64)
    split = lab["dataset_split"].to_numpy()
    y = lab[target].map({s: i for i, s in enumerate(classes)}).to_numpy(np.int64)
    shares = lab[SPECIES_7].to_numpy(np.float32) / 100.0
    tr, va, te = split == "train", split == "val", split == "test"
    if args.cv_fold is not None:
        fold = cv_folds(ids, args.centroids, args.cv_folds)
        out_fold = fold == args.cv_fold
        tr, va, te = ~out_fold & (split != "val"), ~out_fold & (split == "val"), out_fold
        log(f"cross-validation fold {args.cv_fold}/{args.cv_folds}: predicting {te.sum():,} stands")
    log(f"stands: train {tr.sum():,} val {va.sum():,} test {te.sum():,}")

    seq = load_sequences(args.sentinel2, ids)
    observed = np.isfinite(seq).all(2)
    keep = observed.any(1)
    log(f"sequences {seq.shape}; stands without any window: {int((~keep).sum())}")
    mu = np.nanmean(seq[tr], axis=(0, 1))
    sd = np.nanstd(seq[tr], axis=(0, 1)) + 1e-6
    seq = np.nan_to_num((seq - mu) / sd, nan=0.0).clip(-6, 6).astype(np.float16)

    feat = pd.read_parquet(args.features)
    feat["id"] = feat["id"].astype(np.int64)
    static_cols = [c for c in feat.columns if c != "id" and not c[-10:].replace("_", "").isdigit()]
    groups = set(STATIC_GROUPS) if args.static == "all" else set() if args.static == "none" else set(args.static.split(","))
    if groups - set(STATIC_GROUPS):
        ap.error(f"unknown --static group(s): {sorted(groups - set(STATIC_GROUPS))}")
    static_cols = [c for c in static_cols if static_group(c) in groups]
    S = feat.set_index("id")[static_cols].reindex(ids).to_numpy(np.float32)
    del feat
    if not static_cols:  # sequence only: one constant column keeps the model unchanged
        S = np.zeros((len(ids), 1), dtype=np.float32)
    med = np.nanmedian(S[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0)
    S = np.where(np.isfinite(S), S, med)
    smu, ssd = S[tr].mean(0), S[tr].std(0) + 1e-6
    S = ((S - smu) / ssd).clip(-6, 6).astype(np.float32)
    log(f"static features: {len(static_cols)}")

    def to_dev(mask):
        return (torch.from_numpy(seq[mask]).to(dev), torch.from_numpy(observed[mask]).to(dev),
                torch.from_numpy(S[mask]).to(dev), torch.from_numpy(y[mask]).to(dev),
                torch.from_numpy(shares[mask]).to(dev))

    trm = tr & keep
    if args.train_fraction < 1:
        pick = np.random.default_rng(args.seed).random(len(trm)) < args.train_fraction
        trm &= pick
    data_tr = to_dev(trm)
    data = {"val": to_dev(va), "test": to_dev(te)}
    # Stands with no window at all still need a valid attention mask.
    for d in [data_tr, *data.values()]:
        d[1][~d[1].any(1), 0] = True
    log(f"tensors on {dev}")

    nc = len(classes)
    freq = np.bincount(y[tr], minlength=nc).astype(np.float64)
    w = 1 / np.sqrt(freq)
    w = torch.tensor(w / (w * freq).sum() * freq.sum(), dtype=torch.float32, device=dev)
    if args.arch == "transformer":
        model = TemporalTransformer(len(SEQ_COLS), S.shape[1], nc, 7, len(WINDOWS), args.width, args.heads,
                                    args.layers, args.dropout).to(dev)
    else:
        cls = TemporalGRU if args.arch == "gru" else TemporalCNN
        model = cls(len(SEQ_COLS), S.shape[1], nc, 7, len(WINDOWS), args.width, args.layers, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * math.ceil(int(trm.sum()) / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    ce = nn.CrossEntropyLoss(weight=w)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    log(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    def run_predict(d):
        model.eval()
        probs, comps = [], []
        with torch.inference_mode(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
            for i in range(0, len(d[0]), 8192):
                lo, co = model(d[0][i:i + 8192].float(), d[1][i:i + 8192], d[2][i:i + 8192])
                probs.append(torch.softmax(lo.float(), 1).cpu())
                comps.append(torch.softmax(co.float(), 1).cpu())
        return torch.cat(probs).numpy(), torch.cat(comps).numpy()

    best, best_epoch, stale, history = -1.0, 0, 0, []
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    n = len(data_tr[0])
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen).to(dev)
        total = 0.0
        for b in order.split(args.batch_size):
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                lo, co = model(data_tr[0][b].float(), data_tr[1][b], data_tr[2][b])
                loss = ce(lo.float(), data_tr[3][b])
                loss = loss - args.comp_weight * (data_tr[4][b] * torch.log_softmax(co.float(), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(b)
        p, c = run_predict(data["val"])
        yv = y[va]
        acc = accuracy_score(yv, p.argmax(1))
        mf1 = f1_score(yv, p.argmax(1), average="macro", labels=range(nc), zero_division=0)
        comp_err = (np.abs(c * 100 - shares[va] * 100).sum(1) / 2).mean()
        history.append(dict(epoch=epoch, train_loss=total / n, val_accuracy=acc, val_macro_f1=mf1,
                            val_composition_error_pp=comp_err))
        log(f"epoch {epoch:2d} loss {total / n:.4f} | val acc {acc:.4f} macro F1 {mf1:.4f} comp err {comp_err:.2f} pp")
        if acc > best + 1e-4:
            best, best_epoch, stale = acc, epoch, 0
            torch.save(model.state_dict(), args.checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(torch.load(args.checkpoint, map_location=dev))
    rows = []
    for name, mask in (("val", va), ("test", te)):
        p, c = run_predict(data[name])
        part = pd.DataFrame({"id": ids[mask], "dataset_split": name})
        for i, s in enumerate(classes):
            part[f"tf_prob_{s}"] = p[:, i]
        for i, s in enumerate(SPECIES_7):
            part[f"tf_comp_{s}"] = c[:, i] * 100
        part["tf_pred"] = np.array(classes)[p.argmax(1)]
        rows.append(part)
    pd.concat(rows).to_parquet(args.out_predictions, index=False)
    info = dict(model={"transformer": "TemporalTransformer", "gru": "TemporalGRU", "tempcnn": "TemporalCNN"}[args.arch], classes=classes, target=target, best_epoch=best_epoch, best_val_accuracy=best,
                history=history, static_features=len(static_cols), static_groups=sorted(groups),
                train_fraction=args.train_fraction, sequence_features=SEQ_COLS,
                stands=dict(train=int(trm.sum()), val=int(va.sum()), test=int(te.sum())),
                params=vars(args) | {"device": str(dev)}, training_seconds=round(time.time() - t0))
    args.out_run.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    log(f"best epoch {best_epoch}, val accuracy {best:.4f}; wrote {args.out_predictions}")


if __name__ == "__main__":
    main()
