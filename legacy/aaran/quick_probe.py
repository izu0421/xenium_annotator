"""Apply the trained Linear Probe to the entire dataset (all cell embeddings).

This gives an immediate look at the whole slide's denoising status without
waiting for the VLM/kNN pipeline.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from aaran.config import Config
from aaran.probe import load_probe, _xy

def main():
    cfg = Config()
    emb_path = cfg.out("embeddings.parquet")
    probe_path = Path("aaran/probe/probe_v1_rna.joblib")
    out_path = cfg.out("probe_results_full.parquet")

    if not emb_path.exists():
        print(f"Error: {emb_path} not found.")
        return
    if not probe_path.exists():
        print(f"Error: {probe_path} not found.")
        return

    print(f"Loading embeddings from {emb_path}...")
    emb_df = pd.read_parquet(emb_path)
    
    print(f"Loading probe from {probe_path}...")
    model = load_probe(probe_path, cfg)
    
    print("Normalising and predicting (this may take a minute for 10M rows)...")
    X, _ = _xy(emb_df)
    
    # p_noise is index 1
    p_noise = model.predict_proba(X)[:, 1]
    
    # Build results
    results = emb_df[["cell_id", "channel"]].copy()
    results["p_noise"] = p_noise
    results["prediction"] = np.where(p_noise > 0.5, "NOISE", "SIGNAL")
    
    print(f"Saving {len(results)} predictions to {out_path}...")
    results.to_parquet(out_path, index=False)
    
    # Summary
    print("\nSummary per channel:")
    print(results.groupby(["channel", "prediction"]).size().unstack(fill_value=0))

if __name__ == "__main__":
    main()
