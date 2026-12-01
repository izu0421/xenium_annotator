"""Steps 1–2 — per-protein GMM background pre-filter.

For each protein:
  1. Fit a Gaussian Mixture Model (1..K components, best BIC) on the per-cell
     intensity distribution (log1p counts by default).
  2. Ask Gemma which fitted component is *strictly background*, given a summary
     of the components (means, weights, std) plus a rendered histogram.
  3. Background threshold = the point above the background component(s) where a
     cell is more likely to belong to a non-background component.

Cells below the threshold are first-pass **NOISE**; cells above are
**POTENTIAL_SIGNAL** and proceed to the image stage.

Outputs:
  * ``gmm_thresholds.csv`` — one row per protein (threshold, bg component info)
  * ``gmm_calls.parquet``  — long table: cell_id | channel | value | first_call
  * ``gmm_hist/<channel>.png`` — histogram + GMM fit (shown to Gemma)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

from .config import Config
from .data import load_protein_counts

THRESH_FILE = "gmm_thresholds.csv"
CALLS_FILE = "gmm_calls.parquet"
HIST_DIR = "gmm_hist"


# ─── GMM fitting ─────────────────────────────────────────────────────────────

def _fit_gmm(values: np.ndarray, max_components: int, seed: int = 0) -> GaussianMixture:
    """Fit 1..max_components GMMs and return the best by BIC."""
    x = values.reshape(-1, 1)
    best, best_bic = None, np.inf
    for k in range(1, max_components + 1):
        gm = GaussianMixture(n_components=k, covariance_type="full",
                             random_state=seed, n_init=2)
        gm.fit(x)
        bic = gm.bic(x)
        if bic < best_bic:
            best, best_bic = gm, bic
    return best


def _component_summary(gm: GaussianMixture) -> list[dict]:
    """Return per-component {idx, weight, mean, std}, sorted by mean ascending."""
    means = gm.means_.ravel()
    stds = np.sqrt(gm.covariances_.ravel())
    weights = gm.weights_.ravel()
    order = np.argsort(means)
    return [
        {
            "idx": int(i),
            "weight": float(weights[i]),
            "mean": float(means[i]),
            "std": float(stds[i]),
        }
        for i in order
    ]


def _render_hist(values: np.ndarray, gm: GaussianMixture, path: Path,
                 channel: str, log1p: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.2))
    n_bins = 80
    counts_hist, edges = np.histogram(values, bins=n_bins)
    bin_w = edges[1] - edges[0]
    ax.hist(values, bins=edges, color="#bbb", alpha=0.7)
    xs = np.linspace(values.min(), values.max(), 400).reshape(-1, 1)
    means = gm.means_.ravel()
    stds = np.sqrt(gm.covariances_.ravel())
    weights = gm.weights_.ravel()
    # scale each component PDF to the count axis: density * N * bin_width
    scale = len(values) * bin_w
    for i in np.argsort(means):
        comp = scale * weights[i] * (
            np.exp(-0.5 * ((xs.ravel() - means[i]) / stds[i]) ** 2)
            / (stds[i] * np.sqrt(2 * np.pi))
        )
        ax.plot(xs.ravel(), comp, lw=2, label=f"comp {i}: μ={means[i]:.2f} w={weights[i]:.2f}")
    ax.set_title(f"{channel} — {'log1p ' if log1p else ''}intensity GMM")
    ax.set_xlabel("log1p(intensity)" if log1p else "intensity")
    ax.set_ylabel("cell count")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ─── Background-peak decision ────────────────────────────────────────────────

def _bg_components_heuristic(summary: list[dict]) -> list[int]:
    """Fallback: lowest-mean component is background."""
    return [summary[0]["idx"]]


def _threshold_from_bg(gm: GaussianMixture, bg_idx: list[int],
                       values: np.ndarray, keep_prob: float = 0.95) -> float:
    """Lenient background threshold for the coarse pre-filter.

    Returns the intensity (in the fitted space) above which cells are kept as
    POTENTIAL_SIGNAL.  A cell is dropped only when the posterior probability of
    belonging to the background component(s) is at least ``keep_prob`` — i.e. we
    only filter cells we are highly confident are background, leaving the real
    SIGNAL/NOISE decision to the downstream VLM.

    ``keep_prob=0.5`` reproduces the old behaviour (cut at the background/
    foreground crossover).
    """
    bg_set = set(bg_idx)
    n_comp = gm.n_components
    fg = [c for c in range(n_comp) if c not in bg_set]
    if not fg:                       # everything is background
        return float(values.max() + 1.0)

    grid = np.linspace(values.min(), values.max(), 2000).reshape(-1, 1)
    # responsibilities: [grid, n_comp]
    resp = gm.predict_proba(grid)
    bg_p = resp[:, list(bg_set)].sum(axis=1)
    # keep cells once P(background) drops below keep_prob
    below = np.where(bg_p < keep_prob)[0]
    if len(below) == 0:
        return float(values.max() + 1.0)
    return float(grid[below[0], 0])


# ─── Main entry ──────────────────────────────────────────────────────────────

def run_gmm_prefilter(config: Config, bg_decider=None) -> pd.DataFrame:
    """Fit GMMs, decide background, threshold, and build the first-pass matrix.

    ``bg_decider`` is an optional callable
    ``(channel, summary, hist_path) -> list[int]`` returning the indices of
    background components.  When ``None`` (default) the lowest-mean component is
    used.  ``aaran.gmm_agent.gemma_bg_decider`` plugs Gemma in here.

    Returns the ``gmm_calls`` DataFrame and writes outputs to ``out_dir``.
    """
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_dir = out_dir / HIST_DIR
    hist_dir.mkdir(parents=True, exist_ok=True)

    calls_path = config.out(CALLS_FILE)
    if calls_path.exists():
        print(f"[gmm] {calls_path} exists — loading cached calls.")
        return pd.read_parquet(calls_path)

    cell_ids, protein_names, counts = load_protein_counts(config)
    counts = counts.toarray().astype(np.float32)   # [n_cells, n_proteins]

    channels = config.channels or protein_names
    channels = [c for c in protein_names if c in channels] if config.channels else protein_names

    if config.max_cells > 0 and config.max_cells < len(cell_ids):
        # Randomly sample cells — taking the first N grabs a contiguous slide
        # region that misses whole cell types (e.g. CD20+ follicles).
        rng = np.random.default_rng(config.subset_seed)
        sel = np.sort(rng.choice(len(cell_ids), size=config.max_cells, replace=False))
        counts = counts[sel]
        cell_ids = cell_ids[sel]

    if bg_decider is None:
        bg_decider = lambda ch, summ, hp: _bg_components_heuristic(summ)

    thresh_rows: list[dict] = []
    call_frames: list[pd.DataFrame] = []

    for ci, marker in enumerate(tqdm(protein_names, desc="[gmm]")):
        if marker not in channels:
            continue
        raw = counts[:, ci]
        vals = np.log1p(raw) if config.gmm_log1p else raw.astype(np.float32)

        nz = vals[raw > 0]
        if len(nz) < config.gmm_min_cells:
            # too sparse — call everything with a count SIGNAL, rest NOISE
            thr = 0.0
            bg_idx: list[int] = []
            summary: list[dict] = []
        else:
            gm = _fit_gmm(nz, config.gmm_max_components, seed=0)
            summary = _component_summary(gm)
            hist_path = hist_dir / f"{marker}.png"
            _render_hist(nz, gm, hist_path, marker, config.gmm_log1p)
            bg_idx = bg_decider(marker, summary, hist_path)
            thr = _threshold_from_bg(gm, bg_idx, nz,
                                     keep_prob=config.gmm_bg_keep_prob)

        first_call = np.where(vals > thr, "POTENTIAL_SIGNAL", "NOISE")
        call_frames.append(pd.DataFrame({
            "cell_id": cell_ids,
            "channel": marker,
            "value": raw,
            "first_call": first_call,
        }))
        n_pot = int((first_call == "POTENTIAL_SIGNAL").sum())
        thresh_rows.append({
            "channel": marker,
            "threshold": thr,
            "log1p": config.gmm_log1p,
            "bg_components": json.dumps(bg_idx),
            "components": json.dumps(summary),
            "n_potential_signal": n_pot,
            "n_total": len(cell_ids),
        })

    calls = pd.concat(call_frames, ignore_index=True)
    calls.to_parquet(calls_path, index=False)
    pd.DataFrame(thresh_rows).to_csv(config.out(THRESH_FILE), index=False)
    print(f"[gmm] {len(thresh_rows)} channels  ->  {calls_path}")
    return calls
