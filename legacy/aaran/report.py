"""Build a self-contained HTML report summarising an aaran run.

Pulls together everything produced by the pipeline:
  * per-channel GMM histograms + fitted components (``gmm_hist/<ch>.png``)
  * the background threshold table (``gmm_thresholds.csv``)
  * before/after background-subtraction intensity distributions
  * representative cell crops (false-colour) with their SIGNAL/NOISE call,
    the VLM description and reasoning.

Everything (images included) is embedded as base64 so the resulting
``report.html`` is a single portable file.

Usage:
    cd /home/yzy21/yy
    micromamba run -n gemma python -m aaran.report --out-dir aaran/out_smoke
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .gmm import THRESH_FILE, CALLS_FILE as GMM_CALLS, HIST_DIR
from .vlm import CALLS_FILE as VLM_CALLS, _make_false_color

REPORT_FILE = "report.html"

# how many representative crops to show per (channel, call)
N_REPR = 6
TILE = 160


# ─── helpers ─────────────────────────────────────────────────────────────────

def _png_b64(path: Path) -> str | None:
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode()


def _pil_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _before_after_png(values: np.ndarray, threshold: float, log1p: bool,
                      channel: str) -> str:
    """Render before/after background-subtraction intensity histograms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vals = np.log1p(values) if log1p else values.astype(np.float32)
    nz = vals[values > 0]
    keep = vals > threshold
    xlabel = "log1p(intensity)" if log1p else "intensity"

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharex=True, sharey=True)
    rng = (float(nz.min()) if len(nz) else 0.0, float(vals.max()) + 1e-6)

    axes[0].hist(nz, bins=80, range=rng, color="#888", alpha=0.85)
    axes[0].set_title(f"{channel} — before (all non-zero cells)")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("cells")

    axes[1].hist(vals[keep & (values > 0)], bins=80, range=rng,
                 color="#d62728", alpha=0.85)
    axes[1].set_title(f"{channel} — after (above threshold)")
    axes[1].set_xlabel(xlabel)

    for ax in axes:
        ax.axvline(threshold, color="k", ls="--", lw=1.2,
                   label=f"thr={threshold:.2f}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=95)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _representative_crops(channel: str, call: str, centroids: pd.DataFrame,
                          centroid_calls: pd.DataFrame, n: int) -> list[dict]:
    """Pick up to ``n`` centroid crops for a (channel, call), largest first."""
    cc = centroid_calls[(centroid_calls.channel == channel) &
                        (centroid_calls.call == call)]
    if cc.empty:
        return []
    merged = cc.merge(
        centroids[["channel", "centroid_id", "centroid_cell", "crop_path", "n_members"]],
        on=["channel", "centroid_id"], how="left")
    merged = merged.sort_values("n_members", ascending=False).head(n)
    out = []
    for r in merged.itertuples(index=False):
        p = Path(r.crop_path)
        if not p.exists():
            continue
        try:
            img = _make_false_color(str(p), TILE)
        except Exception:
            continue
        gene = getattr(r, "gene", None)
        gene_frac = getattr(r, "gene_frac_pos", None)
        gene_med = getattr(r, "gene_count_medoid", None)
        gene_txt = ""
        if gene and not (isinstance(gene, float) and pd.isna(gene)):
            frac_s = "n/a" if gene_frac is None or pd.isna(gene_frac) else f"{100*float(gene_frac):.0f}%"
            med_s = "n/a" if gene_med is None or pd.isna(gene_med) else f"{int(gene_med)}"
            gene_txt = f"RNA {gene}: cell {med_s}, nbhd {frac_s}+"
        out.append({
            "b64": _pil_b64(img),
            "cell_id": str(getattr(r, "centroid_cell", "") or ""),
            "n_members": int(r.n_members) if pd.notna(r.n_members) else 0,
            "description": str(getattr(r, "description", "") or ""),
            "reasoning": str(getattr(r, "reasoning", "") or ""),
            "gene_txt": gene_txt,
        })
    return out


# ─── HTML rendering ──────────────────────────────────────────────────────────

_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
     margin:0;padding:0 40px 60px;color:#1a1a1a;background:#fafafa;line-height:1.5}
h1{margin-top:32px}h2{margin-top:44px;border-bottom:2px solid #ddd;padding-bottom:6px}
h3{margin-top:28px;color:#444}
.meta{color:#666;font-size:14px}
table{border-collapse:collapse;margin:14px 0;font-size:14px;background:#fff}
th,td{border:1px solid #ddd;padding:6px 11px;text-align:right}
th{background:#f0f0f0;text-align:center}td.l,th.l{text-align:left}
.sig{color:#d62728;font-weight:600}.noise{color:#888}
img.plot{max-width:100%;border:1px solid #eee;background:#fff;border-radius:4px}
.grid{display:flex;flex-wrap:wrap;gap:14px;margin:10px 0}
.card{width:190px;background:#fff;border:1px solid #e2e2e2;border-radius:6px;
      padding:8px;font-size:12px;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.card img{width:100%;border-radius:4px;background:#000}
.card .tag{display:inline-block;padding:1px 8px;border-radius:10px;font-weight:600;
           font-size:11px;margin:4px 0}
.tag.SIGNAL{background:#fde2e2;color:#d62728}.tag.NOISE{background:#eee;color:#666}
.card .desc{color:#333;margin:3px 0}.card .rea{color:#777;font-style:italic}
.card .gene{color:#1a7f37;font-weight:600;font-size:11px;margin:2px 0}
.card .cid{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:10px;
           color:#999;margin:2px 0}
.note{background:#fff8e1;border-left:4px solid #f5c518;padding:8px 14px;
      margin:12px 0;font-size:14px}
.section{background:#fff;border:1px solid #e8e8e8;border-radius:8px;
         padding:18px 22px;margin:18px 0}
"""


def _summary_table(thr: pd.DataFrame, results: pd.DataFrame) -> str:
    rows = []
    for _, t in thr.iterrows():
        ch = t["channel"]
        r = results[results.channel == ch]
        n_sig = int((r["call"] == "SIGNAL").sum())
        n_noise = int((r["call"] == "NOISE").sum())
        n_total = int(t["n_total"])
        pct = 100.0 * n_sig / n_total if n_total else 0.0
        sparse = " ⚠️ sparse" if not json.loads(t["components"] or "[]") else ""
        rows.append(
            f"<tr><td class=l>{html.escape(str(ch))}{sparse}</td>"
            f"<td>{n_total:,}</td><td>{int(t['n_potential_signal']):,}</td>"
            f"<td>{t['threshold']:.3f}</td>"
            f"<td class=sig>{n_sig:,}</td><td class=noise>{n_noise:,}</td>"
            f"<td>{pct:.1f}%</td></tr>")
    return (
        "<table><tr><th class=l>channel</th><th>cells</th>"
        "<th>potential signal<br>(post-GMM)</th><th>threshold<br>(log1p)</th>"
        "<th>SIGNAL<br>(final)</th><th>NOISE<br>(final)</th><th>% signal</th></tr>"
        + "".join(rows) + "</table>")


def _crop_grid(crops: list[dict], call: str) -> str:
    if not crops:
        return "<p class=meta><em>no representative cells</em></p>"
    cards = []
    for c in crops:
        desc = html.escape(c["description"])
        rea = html.escape(c["reasoning"])
        gene_html = ""
        if c.get("gene_txt"):
            gene_html = f'<div class=gene>{html.escape(c["gene_txt"])}</div>'
        cid_html = ""
        if c.get("cell_id"):
            cid_html = f'<div class=cid>{html.escape(c["cell_id"])}</div>'
        cards.append(
            f'<div class=card><img src="data:image/png;base64,{c["b64"]}">'
            f'<div><span class="tag {call}">{call}</span> '
            f'<span class=meta>{c["n_members"]} cells</span></div>'
            f'{cid_html}'
            f'{gene_html}'
            f'<div class=desc>{desc}</div>'
            f'<div class=rea>{rea}</div></div>')
    return f'<div class=grid>{"".join(cards)}</div>'


def build_report(config: Config) -> Path:
    out = config.out_dir
    thr = pd.read_csv(config.out(THRESH_FILE))
    gmm_calls = pd.read_parquet(config.out(GMM_CALLS))
    results = pd.read_parquet(config.out("results.parquet"))
    centroids = pd.read_parquet(config.out("centroids.parquet"))
    centroid_calls = pd.read_parquet(config.out(VLM_CALLS))
    try:
        neighbors = pd.read_parquet(config.out("neighbors.parquet"))
    except Exception:
        neighbors = None

    channels = list(thr["channel"])
    n_cells = int(thr["n_total"].iloc[0]) if len(thr) else 0
    n_sig = int((results["call"] == "SIGNAL").sum())
    n_noise = int((results["call"] == "NOISE").sum())

    parts: list[str] = []
    parts.append(f"<!doctype html><meta charset=utf-8><style>{_CSS}</style>")
    parts.append("<h1>aaran — protein denoising report</h1>")
    parts.append(
        f"<p class=meta>Output: <code>{html.escape(str(out))}</code> &middot; "
        f"{len(channels)} channel(s) &middot; {n_cells:,} cells/channel &middot; "
        f"<span class=sig>{n_sig:,} SIGNAL</span> / "
        f"<span class=noise>{n_noise:,} NOISE</span> total cell-channels</p>")

    parts.append("<h2>1. Summary</h2>")
    parts.append(_summary_table(thr, results))

    # pipeline-level call source breakdown
    src = results.groupby(["call", "source"]).size().unstack(fill_value=0)
    parts.append("<p class=meta>Call provenance — how each final label was decided:</p>")
    src_rows = "".join(
        f"<tr><td class=l>{html.escape(str(idx))}</td>"
        + "".join(f"<td>{int(src.loc[idx, c]):,}</td>" for c in src.columns)
        + "</tr>" for idx in src.index)
    parts.append("<table><tr><th class=l>call</th>"
                 + "".join(f"<th>{html.escape(str(c))}</th>" for c in src.columns)
                 + f"</tr>{src_rows}</table>")

    # per-channel detail
    parts.append("<h2>2. Per-channel detail</h2>")
    for ch in channels:
        t = thr[thr.channel == ch].iloc[0]
        comps = json.loads(t["components"] or "[]")
        log1p = bool(t["log1p"])
        parts.append(f'<div class=section><h3>{html.escape(str(ch))}</h3>')

        if not comps:
            parts.append(
                '<div class=note><strong>Sparse channel.</strong> Fewer than the '
                'minimum non-zero cells were present in this subset, so no GMM was '
                'fit — the channel fell back to threshold = 0 and every cell was '
                'flagged for image review.</div>')

        # GMM histogram
        hist_b64 = _png_b64(out / HIST_DIR / f"{ch}.png")
        if hist_b64:
            parts.append("<h4>GMM fit</h4>")
            parts.append(f'<img class=plot src="data:image/png;base64,{hist_b64}">')

        # component table
        if comps:
            crows = "".join(
                f"<tr><td>{c['idx']}</td><td>{c['mean']:.3f}</td>"
                f"<td>{c['std']:.3f}</td><td>{c['weight']:.3f}</td></tr>"
                for c in comps)
            bg = set(json.loads(t["bg_components"] or "[]"))
            parts.append(
                "<p class=meta>Fitted components (background = "
                f"{sorted(bg) if bg else 'none'}):</p>"
                "<table><tr><th>idx</th><th>mean</th><th>std</th><th>weight</th></tr>"
                f"{crows}</table>")

        # before/after background subtraction
        vals = gmm_calls[gmm_calls.channel == ch]["value"].to_numpy()
        if (vals > 0).any():
            ba = _before_after_png(vals, float(t["threshold"]), log1p, str(ch))
            parts.append("<h4>Background subtraction (before vs after threshold)</h4>")
            parts.append(f'<img class=plot src="data:image/png;base64,{ba}">')

        # representative crops
        parts.append("<h4>Representative cells &amp; calls</h4>")
        for call in ("SIGNAL", "NOISE"):
            crops = _representative_crops(ch, call, centroids, centroid_calls, N_REPR)
            parts.append(f"<p class=meta><strong>{call}</strong> "
                         "(green = protein, blue = DAPI):</p>")
            parts.append(_crop_grid(crops, call))

        parts.append("</div>")

    # ── kNN neighbourhoods + SubCell embedding UMAP ──
    parts.append("<h2>3. kNN neighbourhoods &amp; embedding UMAP</h2>")
    n_centroids = len(centroids)
    n_imaged = int(centroids["n_members"].sum()) if "n_members" in centroids else 0
    parts.append(
        f"<p class=meta>Each imaged cell is embedded with SubCell, then per channel "
        f"a k={config.knn_k} graph groups cells into neighbourhoods (greedy cover). "
        f"The VLM is queried once on each neighbourhood's medoid "
        f"(<strong>{n_centroids:,}</strong> VLM calls covering "
        f"<strong>{n_imaged:,}</strong> imaged cell-channels) and the call is "
        f"propagated to every member. The UMAP below shows those embeddings coloured "
        f"by the final SIGNAL/NOISE call.</p>")

    # neighbourhood-size table per channel
    if neighbors is not None:
        nb_rows = []
        for ch in channels:
            cc = centroids[centroids.channel == ch]
            if cc.empty:
                continue
            nb_rows.append(
                f"<tr><td class=l>{html.escape(str(ch))}</td>"
                f"<td>{int(cc['n_members'].sum()):,}</td><td>{len(cc):,}</td>"
                f"<td>{cc['n_members'].mean():.1f}</td><td>{int(cc['n_members'].max())}</td></tr>")
        parts.append(
            "<table><tr><th class=l>channel</th><th>imaged cells</th>"
            "<th>neighbourhoods<br>(VLM calls)</th><th>mean size</th><th>max size</th></tr>"
            + "".join(nb_rows) + "</table>")

    umap_all = _png_b64(out / "umap_all.png")
    if umap_all:
        parts.append('<img class=plot src="data:image/png;base64,'
                     f'{umap_all}" style="max-width:560px">')
    per_ch_umaps = [(ch, _png_b64(out / f"umap_{ch}.png")) for ch in channels]
    per_ch_umaps = [(ch, b) for ch, b in per_ch_umaps if b]
    if per_ch_umaps:
        parts.append("<h4>Per-channel UMAP</h4><div class=grid>")
        for ch, b64 in per_ch_umaps:
            parts.append(
                f'<div class=card style="width:300px"><img src="data:image/png;base64,{b64}">'
                f'<div class=meta style="text-align:center">{html.escape(str(ch))}</div></div>')
        parts.append("</div>")

    # ── protein-clustering comparison (baseline vs denoised) ──
    cmp_umap = _png_b64(out / "compare_umap.png")
    if cmp_umap:
        parts.append("<h2>4. Protein clustering — before vs after denoising</h2>")
        parts.append(
            "<p class=meta>Clustering the per-cell protein matrix before and after "
            "aaran denoising. <strong>Baseline</strong>: raw counts, normalize + "
            "log1p, PCA &rarr; kNN &rarr; UMAP &rarr; Leiden. <strong>Denoised</strong>: "
            "the GMM background is subtracted from every count and NOISE cell-channels "
            "are zeroed, then the same pipeline. Cleaner separation after denoising "
            "indicates background was masking real cell-type structure.</p>")
        parts.append(f'<img class=plot src="data:image/png;base64,{cmp_umap}">')
        cmp_markers = _png_b64(out / "compare_signal_markers.png")
        if cmp_markers:
            parts.append(f'<img class=plot src="data:image/png;base64,{cmp_markers}">')
        cmp_rate = _png_b64(out / "compare_signal_rate.png")
        if cmp_rate:
            parts.append("<h4>SIGNAL rate per cluster &times; channel</h4>")
            parts.append('<img class=plot src="data:image/png;base64,'
                         f'{cmp_rate}" style="max-width:760px">')

    report_path = config.out(REPORT_FILE)
    report_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"[report] wrote {report_path}")
    return report_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build an aaran HTML report")
    p.add_argument("--out-dir", default="aaran/out")
    p.add_argument("--dt-dir", default="aaran/dt")
    args = p.parse_args()
    cfg = Config(dt_dir=Path(args.dt_dir), out_dir=Path(args.out_dir),
                 crop_dir=Path(args.out_dir) / "crops")
    build_report(cfg)


if __name__ == "__main__":
    main()
