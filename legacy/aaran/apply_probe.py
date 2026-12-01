import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from tqdm import tqdm

def apply():
    probe_path = Path("aaran/probe/probe_v1_rna.joblib")
    emb_path = Path("aaran/out/embeddings.parquet")
    out_path = Path("aaran/out/probe_results_full.parquet")
    
    print(f"Loading probe: {probe_path}")
    data = joblib.load(probe_path)
    model = data["model"]
    
    print(f"Loading embeddings: {emb_path}")
    df = pd.read_parquet(emb_path)
    print(f"Total rows to score: {len(df):,}")
    
    ecols = [c for c in df.columns if c.startswith("emb_")]
    X = df[ecols].to_numpy(np.float32)
    
    # L2 normalize as expected by the probe logic
    print("Normalizing...")
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    
    print("Scoring...")
    # p_noise is index 1
    p_noise = model.predict_proba(X)[:, 1]
    
    res = df[["cell_id", "channel"]].copy()
    res["p_noise"] = p_noise
    res["prediction"] = "SIGNAL"
    res.loc[p_noise >= 0.5, "prediction"] = "NOISE"
    
    print(f"Saving to {out_path}")
    res.to_parquet(out_path, index=False)
    
    print("Denoising summary:")
    print(res["prediction"].value_counts())
    print("\nChannel-wise SIGNAL fraction:")
    print(res.groupby("channel")["prediction"].apply(lambda x: (x == "SIGNAL").mean()).sort_values())

if __name__ == "__main__":
    apply()
