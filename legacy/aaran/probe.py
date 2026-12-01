"""Linear probe over SubCell embeddings for SIGNAL/NOISE classification.

A small, fast logistic-regression head on the (frozen) SubCell embeddings.  It is
trained on VLM-derived SIGNAL/NOISE labels but is otherwise **independent of the
VLM at inference** — the goal is a cheap classifier that scores every cell so the
VLM only has to confirm the uncertain ones later (a separate cascade, not built
here).

This module deliberately covers ONLY the probe: assemble a labelled table, split
it **50 % train / 25 % test / 25 % validation** (stratified, per the requested
protocol), fit, and report held-out metrics.  The VLM-confirmation cascade and
the per-cell scoring of a full run are separate concerns.

Design notes
------------
* The probe is just a hyperplane over SubCell vectors, so it is only valid for the
  **same** embedder (checkpoint + crop convention).  ``embedder_id`` is stored with
  the model and asserted on load, exactly like the reference bank.
* Retraining is seconds, so "improve later" = append new labels to the persistent
  ``probe_labels.parquet`` and refit — no incremental/online state to maintain.

Usage::

    micromamba run -n gemma python -m aaran.probe train \
        --out-dir aaran/out_smoke --probe aaran/probe/probe_v1.joblib
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

LABELS_FILE = "probe_labels.parquet"
POS_LABEL = "NOISE"          # the probe predicts P(NOISE) — the useful "drop" class
SPLIT_SEED = 0


# ─── Label assembly ──────────────────────────────────────────────────────────

def _emb_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("emb_")]


def build_label_table(out_dir: Path) -> pd.DataFrame:
    """Join the run's VLM centroid calls to their SubCell embeddings.

    Returns one row per VLM-judged medoid: channel | crop_path | label | emb_*.
    RAG exemplars (auto-labelled SIGNAL, never actually judged) are dropped.
    """
    from .vlm import CALLS_FILE
    from .knn import CENTROIDS_FILE
    from .embed import EMB_FILE

    calls = pd.read_parquet(out_dir / CALLS_FILE)
    centroids = pd.read_parquet(out_dir / CENTROIDS_FILE)
    emb = pd.read_parquet(out_dir / EMB_FILE)

    if "rag_exemplar" in calls.columns:
        calls = calls[~calls["rag_exemplar"].fillna(False)]

    df = calls.merge(centroids[["channel", "centroid_id", "crop_path"]],
                     on=["channel", "centroid_id"], how="left")
    ecols = _emb_cols(emb)
    df = df.merge(emb[["crop_path"] + ecols], on="crop_path", how="left")
    df = df.dropna(subset=ecols)
    df = df[df["call"].isin(["SIGNAL", "NOISE"])].reset_index(drop=True)
    return df[["channel", "crop_path", "call"] + ecols]


def _xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ecols = _emb_cols(df)
    X = df[ecols].to_numpy(np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)   # L2-normalise
    if "call" in df.columns:
        y = (df["call"].to_numpy() == POS_LABEL).astype(int)
    else:
        y = np.zeros(len(df), dtype=int)
    return X, y


# ─── Split (50 / 25 / 25, stratified) ────────────────────────────────────────

def split_50_25_25(df: pd.DataFrame, seed: int = SPLIT_SEED
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 50 % train / 25 % test / 25 % validation split.

    Stratifies on (channel, label) so every channel and both classes are present
    in each split.  Groups too small to split fall back to the training set.
    """
    from sklearn.model_selection import train_test_split

    strat = df["channel"].astype(str) + "|" + df["call"].astype(str)
    vc = strat.value_counts()
    # Groups with <4 members can't be 3-way stratified; keep them in train only.
    small = strat.isin(vc[vc < 4].index)
    df_small, df_big = df[small], df[~small]

    strat_big = (df_big["channel"].astype(str) + "|" + df_big["call"].astype(str))
    train, tmp = train_test_split(
        df_big, test_size=0.5, random_state=seed, stratify=strat_big)
    strat_tmp = (tmp["channel"].astype(str) + "|" + tmp["call"].astype(str))
    test, val = train_test_split(
        tmp, test_size=0.5, random_state=seed, stratify=strat_tmp)

    train = pd.concat([train, df_small], ignore_index=True)
    return (train.reset_index(drop=True),
            test.reset_index(drop=True),
            val.reset_index(drop=True))


# ─── Train + evaluate ────────────────────────────────────────────────────────

@dataclass
class ProbeResult:
    model: object
    embedder_id: str
    metrics: dict


def _evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import (balanced_accuracy_score, roc_auc_score,
                                 precision_score, recall_score, f1_score)

    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    out = {
        "n": int(len(y)),
        "pos_rate": round(float(y.mean()), 3),
        "balanced_acc": round(float(balanced_accuracy_score(y, pred)), 3),
        "precision_noise": round(float(precision_score(y, pred, zero_division=0)), 3),
        "recall_noise": round(float(recall_score(y, pred, zero_division=0)), 3),
        "f1_noise": round(float(f1_score(y, pred, zero_division=0)), 3),
    }
    if len(np.unique(y)) > 1:
        out["auc"] = round(float(roc_auc_score(y, prob)), 3)
    return out


def train_probe(df: pd.DataFrame, config: Config, seed: int = SPLIT_SEED
               ) -> tuple[ProbeResult, dict]:
    """Fit the linear probe on the 50 % train split; report test + val metrics."""
    from sklearn.linear_model import LogisticRegression
    from .reference_bank import _backend_id

    train, test, val = split_50_25_25(df, seed=seed)
    Xtr, ytr = _xy(train)
    Xte, yte = _xy(test)
    Xva, yva = _xy(val)

    model = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
    model.fit(Xtr, ytr)

    metrics = {
        "train": _evaluate(model, Xtr, ytr),
        "test": _evaluate(model, Xte, yte),
        "val": _evaluate(model, Xva, yva),
    }
    splits = {"train": len(train), "test": len(test), "val": len(val)}
    result = ProbeResult(model=model, embedder_id=_backend_id_for_probe(config),
                         metrics=metrics)
    return result, splits


def _backend_id_for_probe(config: Config) -> str:
    """Embedder identity for the probe (SubCell only — the probe head lives on it)."""
    ckpt = config.subcell_checkpoint or config.subcell_hf_model
    return f"subcell::{Path(str(ckpt)).name}::{config.image_size}"


# ─── Persist ─────────────────────────────────────────────────────────────────

def save_probe(result: ProbeResult, path: Path) -> None:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result.model, "embedder_id": result.embedder_id,
                 "pos_label": POS_LABEL}, path)
    Path(str(path) + ".metrics.json").write_text(json.dumps(result.metrics, indent=2))
    print(f"[probe] saved -> {path}")


def load_probe(path: Path, config: Config):
    import joblib

    obj = joblib.load(path)
    want = _backend_id_for_probe(config)
    if obj.get("embedder_id") != want:
        raise ValueError(
            f"probe embedder mismatch: probe='{obj.get('embedder_id')}' vs "
            f"config='{want}'. Retrain the probe or fix the embedder.")
    return obj["model"]


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _print_metrics(metrics: dict, splits: dict) -> None:
    print(f"[probe] split sizes: train={splits['train']} "
          f"test={splits['test']} val={splits['val']}")
    cols = ["n", "pos_rate", "balanced_acc", "auc", "precision_noise",
            "recall_noise", "f1_noise"]
    hdr = "  {:6s}" + "".join(f"  {c:>13s}" for c in cols)
    print(hdr.format("split"))
    for name in ("train", "test", "val"):
        m = metrics[name]
        row = "  {:6s}".format(name) + "".join(
            f"  {str(m.get(c, '-')):>13s}" for c in cols)
        print(row)


def _main() -> None:
    p = argparse.ArgumentParser(description="aaran linear probe (SubCell → SIGNAL/NOISE)")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train + evaluate a linear probe (50/25/25)")
    t.add_argument("--dt-dir", default="aaran/dt")
    t.add_argument("--out-dir", default="aaran/out_smoke",
                   help="run dir with centroid_calls + centroids + embeddings")
    t.add_argument("--probe", default="aaran/probe/probe_v1.joblib")
    t.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = p.parse_args()

    if args.cmd == "train":
        cfg = Config(dt_dir=Path(args.dt_dir), out_dir=Path(args.out_dir))
        df = build_label_table(Path(args.out_dir))
        # persist the label pool so future runs can append + refit
        labels_path = Path(args.out_dir) / LABELS_FILE
        df.to_parquet(labels_path, index=False)
        print(f"[probe] {len(df)} labelled medoids "
              f"({100 * (df['call'] == POS_LABEL).mean():.0f}% {POS_LABEL}) "
              f"-> {labels_path}")
        result, splits = train_probe(df, cfg, seed=args.seed)
        _print_metrics(result.metrics, splits)
        save_probe(result, Path(args.probe))


if __name__ == "__main__":
    _main()
