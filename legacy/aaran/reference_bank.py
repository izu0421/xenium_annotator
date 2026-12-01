"""Portable reference-bank RAG for the SIGNAL/NOISE VLM call (Step 4c).

The *static* RAG in ``vlm.py`` picks per-channel SIGNAL exemplars from **this**
dataset's matched RNA, so it only works where transcripts exist.  This module
turns that RNA ground truth into a **shippable, dataset-independent** asset:

  build (needs RNA, offline)
      per channel, select confirmed
        * SIGNAL  — protein & RNA agree high (high gene_frac_pos + intensity)
        * NOISE   — bright protein but RNA-negative ("looks stained, isn't real")
      embed each with the chosen backend, save vectors + thumbnails + manifest.

  inference (no RNA needed)
      embed the query medoid crop with the SAME backend, cosine-retrieve the
      nearest SIGNAL and NOISE thumbnails for that channel, and hand them to the
      VLM as labelled few-shot references (``vlm._build_bank_blocks``).

Roles are kept distinct: the embedding is only the *retriever* (it decides which
exemplars are relevant); the VLM always consumes the retrieved **images**, never
the vectors.

Bank layout (all under ``config.bank_path``'s parent)::

    reference_bank/
      bank_v1.npz            emb[N,D] f16 | channel[N] | label[N] | thumb_rel[N]
                             | gene_frac_pos[N] | intensity[N] | source_cell[N]
      bank_v1.manifest.json  embedder id, checkpoint hash, pixel_size, counts, …
      thumbs/<channel>/<label>_<i>.png

Usage::

    # build from a completed run that has embeddings + gene evidence
    micromamba run -n gemma python -m aaran.reference_bank build \
        --out-dir aaran/out_smoke --bank aaran/reference_bank/bank_v1.npz \
        --bank-embedder subcell
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

MANIFEST_SUFFIX = ".manifest.json"
THUMB_DIRNAME = "thumbs"


# ─── Embedding backends ──────────────────────────────────────────────────────
# A backend maps a list of crop paths -> [N, D] L2-normalised float32 vectors.
# The build and the query MUST use the same backend, so its identity is recorded
# in the manifest and asserted at load.

def _backend_id(config: Config) -> str:
    """Stable identity string for the embedder, stored in the manifest."""
    if config.bank_embedder == "subcell":
        ckpt = config.subcell_checkpoint or config.subcell_hf_model
        return f"subcell::{Path(str(ckpt)).name}::{config.image_size}"
    if config.bank_embedder == "gemma":
        return f"gemma::{config.vlm_model}"
    raise ValueError(f"unknown bank_embedder: {config.bank_embedder!r}")


def embed_crops_for_bank(crop_paths: list[str], config: Config) -> np.ndarray:
    """Embed crops with the configured backend -> [N, D] L2-normalised float32."""
    if config.bank_embedder == "subcell":
        vecs = _embed_subcell(crop_paths, config)
    elif config.bank_embedder == "gemma":
        vecs = _embed_gemma(crop_paths, config)
    else:
        raise ValueError(f"unknown bank_embedder: {config.bank_embedder!r}")
    return _l2norm(vecs)


def _embed_subcell(crop_paths: list[str], config: Config) -> np.ndarray:
    """Reuse the fast 2-channel SubCell encoder from embed.py."""
    import torch

    from .embed import SubCellEmbedder, _compose_2channel, _compose_rgb

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SubCellEmbedder(config, device=device)
    out: list[np.ndarray] = []
    batch, idx_kept = [], []
    valid = np.zeros(len(crop_paths), dtype=bool)

    def flush():
        if batch:
            embs = embedder.embed_batch(batch)
            out.append(embs)
            batch.clear()

    for i, p in enumerate(crop_paths):
        img = (_compose_2channel(p, config.image_size) if embedder.n_channels == 2
               else _compose_rgb(p, config.image_size))
        if img is None:
            continue
        valid[i] = True
        batch.append(img)
        idx_kept.append(i)
        if len(batch) >= config.embed_batch_size:
            flush()
    flush()
    stacked = np.concatenate(out, axis=0) if out else np.zeros((0, 1), np.float32)
    # Re-expand to align with input order; missing crops get zero vectors.
    if stacked.shape[0] == 0:
        raise RuntimeError("no crops could be embedded for the bank")
    dim = stacked.shape[1]
    full = np.zeros((len(crop_paths), dim), dtype=np.float32)
    full[np.array(idx_kept)] = stacked
    return full


def _embed_gemma(crop_paths: list[str], config: Config) -> np.ndarray:
    """Mean-pool Gemma vision-encoder tokens -> one vector per crop.

    Uses the SAME false-colour rendering shown to the judge VLM so the retrieval
    space matches what Gemma "sees".  This is heavier than SubCell (a vision
    forward per crop) but only ever runs on the bank + query medoids, never on
    all cells.
    """
    import torch

    from .vlm import _load_vlm, _make_false_color
    from . import vlm as _vlmmod

    _load_vlm(config)
    model, processor = _vlmmod._model, _vlmmod._processor
    device = next(model.parameters()).device
    vecs: list[np.ndarray] = []
    for p in crop_paths:
        img = _make_false_color(p, config.vlm_tile_size)
        inputs = processor(images=[img], text=["<image>"], return_tensors="pt").to(device)
        with torch.no_grad():
            feats = _gemma_image_features(model, inputs)
        vecs.append(feats.float().mean(axis=0).cpu().numpy())
    return np.stack(vecs, axis=0).astype(np.float32)


def _gemma_image_features(model, inputs):
    """Return [num_image_tokens, hidden] features for a single-image input.

    Tries the standard multimodal ``get_image_features`` API and falls back to a
    vision-tower forward, so it survives minor transformers/model differences.
    """
    import torch

    pv = inputs.get("pixel_values")
    if pv is None:
        raise RuntimeError("processor produced no pixel_values for the crop")
    with torch.no_grad():
        if hasattr(model, "get_image_features"):
            feats = model.get_image_features(pixel_values=pv)
            if isinstance(feats, (list, tuple)):
                feats = feats[0]
            return feats.reshape(-1, feats.shape[-1])
        tower = getattr(model, "vision_tower", None) or getattr(
            getattr(model, "model", model), "vision_tower", None)
        if tower is None:
            raise RuntimeError("cannot locate a vision tower on the Gemma model")
        out = tower(pv).last_hidden_state
        return out.reshape(-1, out.shape[-1])


def _l2norm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.clip(n, 1e-8, None)


# ─── Build ───────────────────────────────────────────────────────────────────

def _load_run_tables(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the completed run's centroid calls (with gene evidence) + embeddings."""
    from .vlm import CALLS_FILE
    from .embed import EMB_FILE
    from .knn import CENTROIDS_FILE  # type: ignore

    centroids = pd.read_parquet(out_dir / CENTROIDS_FILE)
    emb = pd.read_parquet(out_dir / EMB_FILE)
    # centroids carry the per-neighbourhood gene evidence attached in pipeline.py
    # via _attach_gene_evidence; if it was written to centroid_calls instead, merge.
    calls_path = out_dir / CALLS_FILE
    if "gene_frac_pos" not in centroids.columns and calls_path.exists():
        calls = pd.read_parquet(calls_path)
        keep = [c for c in ("channel", "centroid_id", "gene", "gene_frac_pos",
                            "gene_count_medoid", "gene_mean") if c in calls.columns]
        centroids = centroids.merge(calls[keep], on=["channel", "centroid_id"],
                                    how="left")
    return centroids, emb


def _medoid_intensity(crop_path: str) -> float:
    """Mean protein intensity inside the polygon of a crop (for NOISE ranking)."""
    import tifffile

    try:
        arr = tifffile.imread(str(crop_path)).astype(np.float32)
        if arr.ndim < 3 or arr.shape[0] < 3:
            return float(arr.reshape(-1).mean())
        prot, boundary = arr[1], arr[2]
        inside = prot[boundary > 0]
        return float(inside.mean()) if inside.size else float(prot.mean())
    except Exception:  # noqa: BLE001
        return float("nan")


def _select_exemplars(centroids: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Per channel, choose confirmed SIGNAL + contrastive NOISE exemplar rows."""
    if "gene_frac_pos" not in centroids.columns:
        raise RuntimeError(
            "centroids have no 'gene_frac_pos' — the bank build needs a run with "
            "matched-RNA evidence (a panel gene per channel).")

    rows: list[pd.DataFrame] = []
    for ch, grp in centroids.groupby("channel"):
        grp = grp.copy()
        grp["intensity"] = [_medoid_intensity(p) for p in grp["crop_path"]]

        # SIGNAL: RNA-positive neighbourhoods, largest + brightest first.
        sig = grp[grp["gene_count_medoid"].fillna(0) >= config.rag_min_gene_count]
        sig = sig.sort_values(["gene_frac_pos", "n_members", "intensity"],
                              ascending=False).head(config.bank_build_n_signal)
        sig = sig.assign(label="SIGNAL")

        # NOISE: bright protein but RNA-negative (the informative negatives).
        thr = grp["intensity"].quantile(config.bank_noise_min_intensity_q)
        noise = grp[(grp["gene_frac_pos"].fillna(0) <= config.bank_noise_max_gene_frac)
                    & (grp["intensity"] >= thr)]
        noise = noise.sort_values("intensity", ascending=False).head(
            config.bank_build_n_noise)
        noise = noise.assign(label="NOISE")

        rows.append(sig)
        rows.append(noise)

    out = pd.concat(rows, ignore_index=True)
    out = out[out["crop_path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    return out


def build_bank(config: Config, out_dir: Path | None = None) -> Path:
    """Build the reference bank from a completed run and write it to disk."""
    out_dir = Path(out_dir or config.out_dir)
    bank_path = Path(config.bank_path)
    bank_dir = bank_path.parent
    thumb_dir = bank_dir / THUMB_DIRNAME
    thumb_dir.mkdir(parents=True, exist_ok=True)

    centroids, emb = _load_run_tables(out_dir)
    ex = _select_exemplars(centroids, config)
    if ex.empty:
        raise RuntimeError("no exemplars selected — check RNA evidence / thresholds")

    # Embed the chosen crops with the configured backend.
    vecs = embed_crops_for_bank(ex["crop_path"].tolist(), config)

    # Render + save thumbnails (what the VLM will actually be shown).
    from .vlm import _make_false_color

    thumb_rel: list[str] = []
    counts: dict[str, int] = {}
    for i, r in enumerate(ex.itertuples(index=False)):
        key = f"{r.channel}/{r.label.lower()}_{counts.get((r.channel, r.label), 0):03d}.png"
        counts[(r.channel, r.label)] = counts.get((r.channel, r.label), 0) + 1
        dst = thumb_dir / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        _make_false_color(r.crop_path, config.vlm_tile_size).save(dst)
        thumb_rel.append(f"{THUMB_DIRNAME}/{key}")

    np.savez_compressed(
        bank_path,
        emb=vecs.astype(np.float16),
        channel=ex["channel"].to_numpy().astype(str),
        label=ex["label"].to_numpy().astype(str),
        thumb_rel=np.array(thumb_rel, dtype=object),
        gene_frac_pos=ex["gene_frac_pos"].to_numpy(dtype=np.float32),
        intensity=ex["intensity"].to_numpy(dtype=np.float32),
        source_cell=ex.get("centroid_cell", pd.Series([""] * len(ex))).to_numpy().astype(str),
    )

    manifest = {
        "bank_version": bank_path.stem,
        "embedder_id": _backend_id(config),
        "bank_embedder": config.bank_embedder,
        "vlm_model": config.vlm_model,
        "subcell_checkpoint": str(config.subcell_checkpoint or ""),
        "subcell_checkpoint_sha1": _file_sha1(config.subcell_checkpoint),
        "image_size": config.image_size,
        "vlm_tile_size": config.vlm_tile_size,
        "pixel_size_um": _safe_pixel_size(config),
        "embedding_dim": int(vecs.shape[1]),
        "n_exemplars": int(len(ex)),
        "per_channel": {
            ch: {lbl: int(((ex["channel"] == ch) & (ex["label"] == lbl)).sum())
                 for lbl in ("SIGNAL", "NOISE")}
            for ch in sorted(ex["channel"].unique())
        },
        "built_from": str(out_dir),
    }
    Path(str(bank_path) + MANIFEST_SUFFIX).write_text(json.dumps(manifest, indent=2))

    print(f"[bank] wrote {len(ex)} exemplars ({config.bank_embedder} "
          f"D={vecs.shape[1]}) -> {bank_path}")
    for ch, d in manifest["per_channel"].items():
        print(f"  {ch:12s}: SIGNAL={d['SIGNAL']:3d}  NOISE={d['NOISE']:3d}")
    return bank_path


def _file_sha1(path) -> str:
    if not path:
        return ""
    p = Path(str(path))
    if not p.exists():
        return ""
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_pixel_size(config: Config) -> float | None:
    try:
        from .data import _pixel_size_um
        return _pixel_size_um(config)
    except Exception:  # noqa: BLE001
        return None


# ─── Load + retrieve ─────────────────────────────────────────────────────────

@dataclass
class ReferenceBank:
    emb: np.ndarray            # [N, D] float32, L2-normalised
    channel: np.ndarray        # [N] str
    label: np.ndarray          # [N] str ("SIGNAL"/"NOISE")
    thumb_path: np.ndarray     # [N] absolute paths (str)
    manifest: dict
    _by_channel: dict

    @property
    def embedder_id(self) -> str:
        return self.manifest.get("embedder_id", "")

    def retrieve(self, query_vec: np.ndarray, channel: str,
                 k_signal: int, k_noise: int,
                 exclude_self_sim: float = 0.9999) -> list[dict]:
        """Cosine-nearest SIGNAL + NOISE exemplars for one channel.

        Returns a list of ``{"label", "thumb_path", "score"}`` dicts.  Matches
        with cosine >= ``exclude_self_sim`` are dropped so a query that is itself
        a bank exemplar (e.g. when benchmarking on the build dataset) does not
        retrieve itself; set to >1 to disable.
        """
        idx = self._by_channel.get(channel)
        if idx is None:
            return []
        q = query_vec.astype(np.float32)
        q = q / max(np.linalg.norm(q), 1e-8)
        sims = self.emb[idx] @ q                        # cosine (both normalised)
        picks: list[dict] = []
        for lbl, k in (("SIGNAL", k_signal), ("NOISE", k_noise)):
            mask = (self.label[idx] == lbl) & (sims < exclude_self_sim)
            if not mask.any() or k <= 0:
                continue
            sub = np.array(idx)[mask]
            order = np.argsort(-sims[mask])[:k]
            for j in sub[order]:
                picks.append({"label": lbl, "thumb_path": str(self.thumb_path[j]),
                              "score": float(self.emb[j] @ q)})
        return picks


def load_bank(config: Config) -> ReferenceBank:
    """Load the bank and assert its embedder matches the configured one."""
    bank_path = Path(config.bank_path)
    if not bank_path.exists():
        raise FileNotFoundError(
            f"reference bank not found: {bank_path}. Build it with "
            f"`python -m aaran.reference_bank build`.")
    data = np.load(bank_path, allow_pickle=True)
    manifest_path = Path(str(bank_path) + MANIFEST_SUFFIX)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    # Portability guard: the query embedder MUST match the bank's.
    want = _backend_id(config)
    have = manifest.get("embedder_id", want)
    if have != want:
        raise ValueError(
            f"bank embedder mismatch: bank was built with '{have}' but the current "
            f"config would query with '{want}'. Set config.bank_embedder to match, "
            f"or rebuild the bank.")

    bank_dir = bank_path.parent
    thumb_abs = np.array([str((bank_dir / t)) for t in data["thumb_rel"]], dtype=object)
    emb = _l2norm(data["emb"].astype(np.float32))
    channel = data["channel"].astype(str)
    by_channel: dict = {}
    for i, ch in enumerate(channel):
        by_channel.setdefault(ch, []).append(i)
    return ReferenceBank(
        emb=emb, channel=channel, label=data["label"].astype(str),
        thumb_path=thumb_abs, manifest=manifest, _by_channel=by_channel)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _main() -> None:
    p = argparse.ArgumentParser(description="aaran reference-bank RAG")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build a reference bank from a completed run")
    b.add_argument("--dt-dir", default="aaran/dt")
    b.add_argument("--out-dir", default="aaran/out_smoke",
                   help="run dir with embeddings.parquet + centroids.parquet")
    b.add_argument("--bank", default="aaran/reference_bank/bank_v1.npz")
    b.add_argument("--bank-embedder", default="subcell", choices=["subcell", "gemma"])
    b.add_argument("--n-signal", type=int, default=20)
    b.add_argument("--n-noise", type=int, default=20)

    args = p.parse_args()
    if args.cmd == "build":
        cfg = Config(
            dt_dir=Path(args.dt_dir),
            out_dir=Path(args.out_dir),
            bank_path=Path(args.bank),
            bank_embedder=args.bank_embedder,
            bank_build_n_signal=args.n_signal,
            bank_build_n_noise=args.n_noise,
        )
        build_bank(cfg)


if __name__ == "__main__":
    _main()
