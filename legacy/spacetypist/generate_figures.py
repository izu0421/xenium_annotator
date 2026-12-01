#!/usr/bin/env python
"""
Generate a self-contained HTML report for a spacetypist run.

Usage:
    python -m spacetypist.generate_figures \\
        --out-dir spacetypist_out/smoke_test \\
        [--root /home/yzy21/yy]          # root for resolving image paths (default: cwd)
        [--output report.html]           # output filename inside out-dir (default: report.html)
"""

import argparse
import base64
import json
import textwrap
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_u8(path: Path) -> np.ndarray:
    """Load a uint16 TIF as a uint8 2-D numpy array."""
    arr = tifffile.imread(str(path)).astype(float)
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    return (arr * 255).astype(np.uint8)


def _load_f32(path: Path) -> np.ndarray:
    """Load a uint16 TIF, return float32 2-D array normalised to [0, 1]."""
    arr = tifffile.imread(str(path)).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-8)


def _make_false_color(protein_path: Path, dapi_path: Path | None,
                     tile_size: int = 224) -> np.ndarray:
    """Return (tile_size, tile_size, 3) uint8 RGB: protein=green, DAPI=blue,
    with a 3×3 white grid overlay to match what the VLM receives.
    """
    def _resize(a: np.ndarray) -> np.ndarray:
        return np.array(
            Image.fromarray((a * 255).astype(np.uint8), mode="L").resize(
                (tile_size, tile_size), Image.BILINEAR
            ), dtype=np.uint8
        )
    prot = _resize(_load_f32(protein_path))
    if dapi_path and dapi_path.exists():
        dapi = _resize(_load_f32(dapi_path))
    else:
        dapi = np.zeros_like(prot)
    rgb = np.stack([np.zeros_like(prot), prot, dapi], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    t = tile_size
    dash, gap = 4, 4
    for pos in (t // 3, 2 * t // 3):
        for start in range(0, t, dash + gap):
            end = min(start + dash, t)
            draw.line([(start, pos), (end, pos)], fill=(255, 255, 255), width=1)
            draw.line([(pos, start), (pos, end)], fill=(255, 255, 255), width=1)
    return np.array(img)


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return data


# ---------------------------------------------------------------------------
# Figure 1 – UMAP scatter (clusters + signal/noise)
# ---------------------------------------------------------------------------

def _fig_umap(channel_results: pd.DataFrame, channel: str) -> str:
    df = channel_results.copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(f"UMAP — {channel}", fontsize=13, y=1.01)

    x, y = df["umap_x"].values, df["umap_y"].values
    cluster_ids = df["cluster_id"].values

    # -- left: colored by cluster --
    n_clusters = int(cluster_ids.max()) + 1
    cmap = matplotlib.colormaps["tab20"].resampled(max(n_clusters, 2))
    sc = axes[0].scatter(x, y, c=cluster_ids, cmap=cmap,
                         vmin=0, vmax=max(n_clusters - 1, 1),
                         s=5, alpha=0.65, linewidths=0)
    axes[0].set_title("Clusters")
    axes[0].set_xlabel("UMAP 1"); axes[0].set_ylabel("UMAP 2")
    plt.colorbar(sc, ax=axes[0], label="cluster id", fraction=0.046, pad=0.04)

    # -- right: colored by call --
    palette = {"SIGNAL": "#2ca02c", "NOISE": "#d62728"}
    colors = df["call"].map(palette).fillna("#aaaaaa").values
    axes[1].scatter(x, y, c=colors, s=5, alpha=0.65, linewidths=0)
    axes[1].set_title("SIGNAL / NOISE")
    axes[1].set_xlabel("UMAP 1"); axes[1].set_ylabel("UMAP 2")
    legend = [mpatches.Patch(color=v, label=k) for k, v in palette.items()]
    axes[1].legend(handles=legend, markerscale=2, fontsize=9)

    fig.tight_layout()
    return _fig_to_b64(fig)


# ---------------------------------------------------------------------------
# Figure 2 – representative image panel
# ---------------------------------------------------------------------------

def _fig_panel(ch_reps: pd.DataFrame, ch_calls: pd.DataFrame,
               channel: str, root: Path,
               master_sheet: Path | None = None) -> str:
    """One row per cluster: annotation + the false-colour 3×3 grid sent to the VLM."""
    # Build cell_id → dapi_path lookup if master_sheet is available
    dapi_map: dict[str, Path] = {}
    if master_sheet and master_sheet.exists():
        ms = pd.read_csv(master_sheet, usecols=["cell_id", "dapi_image"])
        dataset_root = master_sheet.parent
        for _, mr in ms.iterrows():
            raw = mr.get("dapi_image", "")
            if raw and not pd.isna(raw):
                p = Path(str(raw))
                if not p.is_absolute():
                    p = dataset_root / p
                dapi_map[str(mr["cell_id"])] = p

    calls_idx = ch_calls.set_index("cluster_id")
    rows = ch_reps.sort_values("cluster_id").reset_index(drop=True)
    n_rows = len(rows)

    tile = 112   # px per tile in the figure; grid = 3×tile
    ann_w = 3.0
    cell_w = (3 * tile) / 72   # inches (72 dpi baseline)
    cell_h = cell_w
    fig_w = ann_w + cell_w
    fig_h = n_rows * cell_h + 0.6

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle(f"Representative grids — {channel}  (green=protein, blue=DAPI)",
                 fontsize=10, y=1.0)

    gs = fig.add_gridspec(n_rows, 2,
                          width_ratios=[ann_w / cell_w, 1],
                          hspace=0.08, wspace=0.04,
                          left=0.01, right=0.99, top=0.96, bottom=0.01)

    palette = {"SIGNAL": "#2ca02c", "NOISE": "#d62728"}

    for ri, row in rows.iterrows():
        cid = int(row["cluster_id"])
        n_cells = int(row["n_cells"])
        rep_paths = json.loads(row["rep_paths"])

        call_row = calls_idx.loc[cid] if cid in calls_idx.index else None
        call = call_row["call"] if call_row is not None else "?"
        reason = str(call_row["reasoning"]) if call_row is not None else ""
        color = palette.get(call, "#888888")

        # Annotation cell
        ax_ann = fig.add_subplot(gs[ri, 0])
        ax_ann.axis("off")
        reason_short = textwrap.fill(reason[:120] + ("…" if len(reason) > 120 else ""), 32)
        ann_text = f"Cluster {cid}  ({n_cells} cells)\n{call}\n\n{reason_short}"
        ax_ann.text(0.04, 0.5, ann_text, transform=ax_ann.transAxes,
                    fontsize=6.5, va="center", ha="left", color=color,
                    fontweight="bold" if call in palette else "normal",
                    linespacing=1.4)

        # False-colour image with 3×3 grid overlay (same as sent to VLM)
        ax_img = fig.add_subplot(gs[ri, 1])
        ax_img.axis("off")
        if rep_paths:
            full = root / rep_paths[0] if not Path(rep_paths[0]).is_absolute() else Path(rep_paths[0])
            if full.exists():
                cell_id = full.stem
                dapi_path = dapi_map.get(cell_id)
                try:
                    img_arr = _make_false_color(full, dapi_path, tile_size=tile)
                    ax_img.imshow(img_arr, aspect="equal", interpolation="nearest")
                except Exception:
                    pass

    return _fig_to_b64(fig)


# ---------------------------------------------------------------------------
# Summary table (channel × stats)
# ---------------------------------------------------------------------------

def _summary_html(results_df: pd.DataFrame) -> str:
    rows = []
    for ch, sub in results_df.groupby("channel"):
        n = len(sub)
        ns = (sub["call"] == "SIGNAL").sum()
        nn = (sub["call"] == "NOISE").sum()
        rows.append({"Channel": ch, "Cells": n,
                     "SIGNAL": ns, "SIGNAL%": f"{ns/n:.1%}",
                     "NOISE": nn, "NOISE%": f"{nn/n:.1%}"})
    df = pd.DataFrame(rows)
    return df.to_html(index=False, border=0,
                      classes="summary-table", justify="left")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _smoke_compare_html(cmp_df: pd.DataFrame, root: Path,
                        master_sheet: Path | None) -> str:
    """Render the Gemma-vs-Claude comparison table with representative images."""
    dapi_map: dict[str, Path] = {}
    if master_sheet and master_sheet.exists():
        ms = pd.read_csv(master_sheet, usecols=["cell_id", "dapi_image"])
        dataset_root = master_sheet.parent
        for _, mr in ms.iterrows():
            raw = mr.get("dapi_image", "")
            if raw and not pd.isna(raw):
                p = Path(str(raw))
                if not p.is_absolute():
                    p = dataset_root / p
                dapi_map[str(mr["cell_id"])] = p

    reps_df_path = master_sheet.parent.parent if master_sheet else None

    rows_html = []
    for _, row in cmp_df.iterrows():
        channel    = row["channel"]
        cluster_id = row["cluster_id"]
        n_cells    = row["n_cells"]
        genes      = row.get("genes", "")

        g_call = str(row.get("gemma_call", "?"))
        g_desc = str(row.get("gemma_description", ""))
        g_reas = str(row.get("gemma_reasoning", ""))
        c_call = str(row.get("claude_call", "?"))
        c_desc = str(row.get("claude_description", ""))
        c_reas = str(row.get("claude_reasoning", ""))

        palette = {"SIGNAL": "#2ca02c", "NOISE": "#d62728", "ERROR": "#888"}
        g_col = palette.get(g_call, "#888")
        c_col = palette.get(c_call, "#888")

        # Try to find the representative image from the reps parquet
        img_html = ""
        reps_path = (master_sheet.parent.parent / "spacetypist_out/smoke/representatives.parquet"
                     if master_sheet else None)
        # Walk up from master_sheet to find the smoke out dir
        smoke_reps = None
        if master_sheet:
            for candidate in master_sheet.parents:
                p = candidate / "spacetypist_out/smoke/representatives.parquet"
                if p.exists():
                    smoke_reps = p
                    break
                p = candidate / "smoke/representatives.parquet"
                if p.exists():
                    smoke_reps = p
                    break
        if smoke_reps and smoke_reps.exists():
            try:
                rdf = pd.read_parquet(smoke_reps)
                match = rdf[(rdf["channel"] == channel) & (rdf["cluster_id"] == cluster_id)]
                if not match.empty:
                    rep_paths = json.loads(match.iloc[0]["rep_paths"])
                    if rep_paths:
                        full = (root / rep_paths[0] if not Path(rep_paths[0]).is_absolute()
                                else Path(rep_paths[0]))
                        if full.exists():
                            cell_id = full.stem
                            dapi_p = dapi_map.get(cell_id)
                            img_arr = _make_false_color(full, dapi_p, tile_size=224)
                            buf = BytesIO()
                            Image.fromarray(img_arr).save(buf, format="PNG")
                            b64 = base64.b64encode(buf.getvalue()).decode()
                            img_html = (f'<img src="data:image/png;base64,{b64}" '
                                        f'style="width:224px;border:1px solid #ccc;'
                                        f'border-radius:4px;vertical-align:top">')
            except Exception:
                pass

        rows_html.append(f"""
<tr>
  <td style="vertical-align:top;padding:8px;border-bottom:1px solid #eee">
    {img_html}
  </td>
  <td style="vertical-align:top;padding:8px;border-bottom:1px solid #eee">
    <b>{channel}</b> cluster&nbsp;{cluster_id} &nbsp;({n_cells}&nbsp;cells)<br>
    <small style="color:#666">genes: {genes}</small>
  </td>
  <td style="vertical-align:top;padding:8px;border-bottom:1px solid #eee">
    <span style="color:{g_col};font-weight:bold">Gemma: {g_call}</span><br>
    <small><i>{g_desc}</i></small><br>
    <small>{g_reas}</small>
  </td>
  <td style="vertical-align:top;padding:8px;border-bottom:1px solid #eee">
    <span style="color:{c_col};font-weight:bold">Claude: {c_call}</span><br>
    <small><i>{c_desc}</i></small><br>
    <small>{c_reas}</small>
  </td>
</tr>""")

    agree = (cmp_df.get("gemma_call", pd.Series()) == cmp_df.get("claude_call", pd.Series())).sum()
    total = len(cmp_df)

    return f"""
<section id="smoke-compare">
  <h2>Gemma vs Claude — cluster comparison</h2>
  <p>Agreement: <b>{agree}/{total}</b> clusters &nbsp;
     ({f"{agree/total:.0%}" if total else "—"})
  </p>
  <table style="border-collapse:collapse;width:100%;font-size:0.88em">
    <thead>
      <tr style="background:#f0f0f0">
        <th style="padding:8px;text-align:left">Image</th>
        <th style="padding:8px;text-align:left">Cluster</th>
        <th style="padding:8px;text-align:left">Gemma</th>
        <th style="padding:8px;text-align:left">Claude</th>
      </tr>
    </thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</section>
<hr>
"""


def generate(out_dir: Path, root: Path, output_name: str = "report.html") -> None:
    results_path = out_dir / "results.parquet"
    reps_path    = out_dir / "representatives.parquet"
    if not reps_path.exists():
        candidates = sorted(out_dir.glob("representatives_res*.parquet"))
        if candidates:
            reps_path = candidates[-1]
    calls_path   = out_dir / "cluster_calls.parquet"
    cmp_path     = out_dir / "smoke_compare.parquet"

    has_results = results_path.exists() and calls_path.exists()
    has_smoke   = cmp_path.exists()

    if not has_results and not has_smoke:
        raise FileNotFoundError(
            f"No report data found in {out_dir}. "
            "Expected results.parquet or smoke_compare.parquet."
        )

    master_sheet = out_dir.parent / "space_agent/dt_out/dl_dataset/master_sheet.csv"
    if not master_sheet.exists():
        candidates = list(root.rglob("master_sheet.csv"))
        master_sheet = candidates[0] if candidates else None

    sections_html: list[str] = []
    nav_items: list[str] = []
    summary_tbl = ""

    # ── Per-model UMAP + panel sections (full / single-model run) ──────────
    if has_results:
        results_df = pd.read_parquet(results_path)
        reps_df    = pd.read_parquet(reps_path)
        calls_df   = pd.read_parquet(calls_path)

        channels = sorted(results_df["channel"].unique())
        print(f"[report] {len(channels)} channel(s): {', '.join(channels)}")

        for ch in channels:
            print(f"[report]   → {ch} ...", end=" ", flush=True)
            ch_res   = results_df[results_df["channel"] == ch]
            ch_reps  = reps_df[reps_df["channel"] == ch]
            ch_calls = calls_df[calls_df["channel"] == ch]

            n  = len(ch_res)
            ns = (ch_res["call"] == "SIGNAL").sum()
            nn = (ch_res["call"] == "NOISE").sum()

            umap_b64  = _fig_umap(ch_res, ch)
            panel_b64 = _fig_panel(ch_reps, ch_calls, ch, root, master_sheet)
            print("done")

            nav_items.append(f'<a href="#ch-{ch}">{ch}</a>')
            sections_html.append(f"""
<section id="ch-{ch}">
  <h2>{ch}</h2>
  <p>
    <b>{n}</b> cells &nbsp;|&nbsp;
    <span class="sig"><b>SIGNAL: {ns} ({ns/n:.1%})</b></span> &nbsp;|&nbsp;
    <span class="noi"><b>NOISE: {nn} ({nn/n:.1%})</b></span>
  </p>
  <h3>UMAP</h3>
  <img src="data:image/png;base64,{umap_b64}" class="fig">
  <h3>Representative images per cluster</h3>
  <img src="data:image/png;base64,{panel_b64}" class="fig">
</section>
<hr>
""")
        summary_tbl = f"<h2>Summary</h2>{_summary_html(results_df)}"

    # ── Smoke comparison section ────────────────────────────────────────────
    if has_smoke:
        print("[report] rendering Gemma vs Claude smoke comparison ...")
        cmp_df = pd.read_parquet(cmp_path)
        nav_items.append('<a href="#smoke-compare">Gemma vs Claude</a>')
        sections_html.append(_smoke_compare_html(cmp_df, root, master_sheet))
        print("[report] done")

    nav = " &nbsp;·&nbsp; ".join(nav_items)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Spacetypist — {out_dir.name}</title>
  <style>
    body   {{ font-family: -apple-system, Arial, sans-serif; max-width: 1400px;
              margin: 0 auto; padding: 24px; color: #222; }}
    h1     {{ border-bottom: 3px solid #4a90e2; padding-bottom: 6px; }}
    h2     {{ color: #333; margin-top: 36px; }}
    h3     {{ color: #555; margin-bottom: 4px; }}
    .nav   {{ background: #f4f6f9; padding: 10px 16px; border-radius: 6px;
              font-size: 0.9em; }}
    .fig   {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px;
              margin: 6px 0; }}
    .sig   {{ color: #2ca02c; }}
    .noi   {{ color: #d62728; }}
    .summary-table {{ border-collapse: collapse; font-size: 0.9em; margin: 12px 0; }}
    .summary-table th, .summary-table td {{
      border: 1px solid #ccc; padding: 5px 12px; }}
    .summary-table th {{ background: #f0f0f0; }}
    hr     {{ border: none; border-top: 1px solid #eee; margin: 32px 0; }}
  </style>
</head>
<body>
  <h1>Spacetypist report &mdash; <code>{out_dir.name}</code></h1>
  <p class="nav">{nav}</p>

  {summary_tbl}

  {''.join(sections_html)}
</body>
</html>"""

    out_path = out_dir / output_name
    out_path.write_text(html, encoding="utf-8")
    print(f"[report] saved → {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate an HTML figure report for a spacetypist run."
    )
    p.add_argument("--out-dir", required=True, type=Path,
                   help="Directory containing *.parquet output files")
    p.add_argument("--root", type=Path, default=None,
                   help="Workspace root for resolving image paths "
                        "(default: current working directory)")
    p.add_argument("--output", default="report.html",
                   help="Output filename inside --out-dir (default: report.html)")
    args = p.parse_args()

    root = args.root if args.root is not None else Path.cwd()
    generate(out_dir=args.out_dir, root=root, output_name=args.output)


if __name__ == "__main__":
    main()
