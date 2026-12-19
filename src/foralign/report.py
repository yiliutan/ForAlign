"""Export machine-readable alignment results and an offline point cloud preview."""

import csv
import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import numpy as np

from .fine import FineResult
from .geometry import transform_points
from .io import save_ply
from .pipeline import Registration


def _sample(points: np.ndarray, limit: int = 30000) -> np.ndarray:
    if len(points) <= limit:
        return points
    rng = np.random.default_rng(7)
    return points[rng.choice(len(points), limit, replace=False)]


def _write_pairs(path: Path, run: Registration) -> np.ndarray:
    i, j = run.coarse.pairs.T
    dls = run.dls.bases[i]
    tls = run.tls.bases[j]
    errors = np.linalg.norm(transform_points(dls, run.matrix) - tls, axis=1)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "dls_index",
                "tls_index",
                "dls_x",
                "dls_y",
                "dls_z",
                "tls_x",
                "tls_y",
                "tls_z",
                "dls_score",
                "tls_score",
                "final_distance_m",
            ]
        )
        for n, (a, b) in enumerate(run.coarse.pairs):
            writer.writerow(
                [a, b, *dls[n], *tls[n], run.dls.scores[a], run.tls.scores[b], errors[n]]
            )
    return errors


def _write_preview(path: Path, dls: np.ndarray, tls: np.ndarray, summary: dict) -> None:
    # Only numbers and known keys enter this self-contained document. Never embed paths.
    template = files("foralign").joinpath("preview.html").read_text(encoding="utf-8")
    data = dict(summary, dls=_sample(dls).round(5).tolist(), tls=_sample(tls).round(5).tolist())
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    path.write_text(template.replace("__FORALIGN_DATA__", payload), encoding="utf-8")


def export(
    folder: Path,
    dls: np.ndarray,
    tls: np.ndarray,
    result: Registration | FineResult,
    options: dict,
    *,
    truth: np.ndarray | None = None,
    preview: bool = True,
    ply: bool = False,
) -> dict:
    """Save the total pose and full-resolution aligned DLS XYZ, never in-place."""
    matrix = result.matrix
    aligned = transform_points(dls, matrix)
    np.save(folder / "aligned.npy", aligned)
    if ply:
        save_ply(folder / "aligned.ply", aligned)
    np.savetxt(folder / "transform.txt", matrix, fmt="%.17g")
    stats = {
        "source": "DLS",
        "target": "TLS",
        "unit": "m",
        "dls_count": len(dls),
        "tls_count": len(tls),
        "matrix": matrix.tolist(),
    }
    if isinstance(result, Registration):
        coarse = result.coarse
        np.savetxt(folder / "coarse.txt", coarse.matrix, fmt="%.17g")
        errors = _write_pairs(folder / "matches.csv", result)
        stats["coarse"] = {
            "matrix": coarse.matrix.tolist(),
            "pairs": len(coarse.pairs),
            "tree_rmse_m": coarse.rmse,
            "triangles": coarse.candidate_count,
            "selected": coarse.selected_count,
            "final_tree_rmse_m": float(np.sqrt(np.mean(errors**2))),
            "scans": {
                name: {
                    "slice_points": r.slice_count,
                    "clusters": r.cluster_count,
                    "kept": len(r.bases),
                }
                for name, r in (("dls", result.dls), ("tls", result.tls))
            },
        }
        fine = result.fine
    else:
        fine = result
    if fine is not None:
        stats["fine"] = {
            "converged": bool(fine.converged),
            "history": [asdict(i) for i in fine.history],
        }
    if truth is not None:
        errors = aligned - transform_points(dls, truth)
        stats["demo"] = {"pose_rmse_m": float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))}
    if preview:
        _write_preview(folder / "preview.html", dls, tls, stats)
    stats["settings"] = {k: asdict(v) if v is not None else None for k, v in options.items()}
    (folder / "summary.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return stats
