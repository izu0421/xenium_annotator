import os
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from aaran.probe import _xy, split_50_25_25, _evaluate, _backend_id_for_probe, POS_LABEL, SPLIT_SEED
from aaran.config import Config

def train_full_probe():
    # 1. Define paths
    GT_PATH = "aaran/dt/protein_ground_truth.parquet"
    EMB_PATH = "aaran/out/embeddings.parquet"
    PROBE_PATH = "aaran/probe/probe_v1_rna.joblib"
    METRICS_PATH = "aaran/probe/probe_v1_rna.joblib.metrics.json"

    print("Loading Ground Truth labels...")
    df_gt = pd.read_parquet(GT_PATH)
    print(f"GT columns: {df_gt.columns.tolist()}")

    print("Loading Embeddings (24GB, this might take a moment)...")
    df_emb = pd.read_parquet(EMB_PATH)
    print(f"Embeddings loaded: {len(df_emb):,} rows")

    # 2. Join
    print("Joining labels and embeddings...")
    # Ground truth has (cell_id, channel, call)
    # Embeddings has (cell_id, channel, embedding)
    df = pd.merge(df_gt, df_emb, on=["cell_id", "channel"], how="inner")
    print(f"Joined pool size: {len(df):,}")

    # 3. Sample for training (e.g. max 10k per channel-call combination)
    print("Sampling for training...")
    MAX_PER_GROUP = 10000
    df_sampled = df.groupby(["channel", "gt_label"], observed=True).apply(
        lambda x: x.sample(min(len(x), MAX_PER_GROUP), random_state=SPLIT_SEED)
    ).reset_index(drop=True)
    
    # Rename for compatibility with aaran.probe utilities which expect 'call'
    df_sampled = df_sampled.rename(columns={'gt_label': 'call'})
    
    print(f"Training pool: {len(df_sampled):,}")
    print(df_sampled.groupby(["channel", "call"], observed=True).size().unstack(fill_value=0))

    # 4. Train
    train, test, val = split_50_25_25(df_sampled, seed=SPLIT_SEED)
    Xtr, ytr = _xy(train)
    Xte, yte = _xy(test)
    Xva, yva = _xy(val)

    print(f"Fitting LogisticRegression on {len(Xtr)} rows...")
    model = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
    model.fit(Xtr, ytr)

    # 5. Evaluate
    metrics = {
        "train": _evaluate(model, Xtr, ytr),
        "test": _evaluate(model, Xte, yte),
        "val": _evaluate(model, Xva, yva),
        "channels": sorted(df_sampled['channel'].unique().tolist())
    }

    # 6. Save
    config = Config(dt_dir="aaran/dt", out_dir="aaran/out")
    payload = {
        "model": model,
        "embedder_id": _backend_id_for_probe(config),
        "pos_label": POS_LABEL,
        "source": "Full Slide RNA Ground Truth (v2)",
        "channels": metrics["channels"]
    }
    
    joblib.dump(payload, PROBE_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"DONE. New probe saved to {PROBE_PATH}")
    print(f"Test AUC: {metrics['test']['auc']:.4f}")

if __name__ == "__main__":
    train_full_probe()
