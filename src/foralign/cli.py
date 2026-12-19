"""Console entry point for reproducible file-based runs."""

import argparse
import sys
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .config import read_config
from .demo import write_demo
from .fine import FineConfig, refine
from .io import load_points
from .pipeline import register
from .report import export


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foralign", description="Register drone (DLS) to terrestrial (TLS) forest scans."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the built-in synthetic forest example.")
    run = commands.add_parser("register", help="Register four ground and off-ground files.")
    run.add_argument("config", type=Path, help="Plot TOML. Paths are relative to this file.")
    detail = commands.add_parser("refine", help="Refine two nearly aligned point clouds.")
    for sub in (demo, run, detail):
        sub.add_argument("--out", required=True, type=Path, help="New output directory.")
        sub.add_argument(
            "--ply",
            action="store_true",
            help="Also write full-resolution aligned XYZ as a binary PLY file.",
        )
        sub.add_argument("--no-preview", action="store_true", help="Skip the HTML preview.")
    for sub in (demo, run):
        sub.add_argument(
            "--refine",
            action="store_true",
            help="Also run point-to-mesh ICP (requires Open3D).",
        )
    detail.add_argument("--dls", type=Path, required=True, help="Moving scan.")
    detail.add_argument("--tls", type=Path, required=True, help="Reference scan.")
    detail.add_argument(
        "--initial", type=Path, help="DLS-to-TLS 4x4 matrix as plain text (default: identity)."
    )
    for field in fields(FineConfig):
        detail.add_argument(
            "--" + field.name.replace("_", "-"),
            default=field.default,
            type=int if field.name in {"max_depth", "max_iterations"} else float,
            help=f"Default: {field.default}. Distances in metres.",
        )
    return parser


def _execute(args: argparse.Namespace, out: Path) -> dict:
    truth = None
    if args.command == "refine":
        dls, tls = load_points(args.dls), load_points(args.tls)
        initial = np.loadtxt(args.initial) if args.initial else np.eye(4)
        settings = FineConfig(**{f.name: getattr(args, f.name) for f in fields(FineConfig)})
        result = refine(dls, tls, initial, settings)
        options = {"fine": settings}
        np.savetxt(out / "initial.txt", initial, fmt="%.17g")
    else:
        if args.command == "demo":
            config = write_demo(out / "input")
            truth = np.loadtxt(config.parent / "truth.txt")
        else:
            config = args.config
        paths, options = read_config(config, refine=args.refine)
        arrays = {name: load_points(path) for name, path in paths.items()}
        dls, tls = arrays["dls_offground"], arrays["tls_offground"]
        result = register(**arrays, **options)
    return export(
        out, dls, tls, result, options, truth=truth, preview=not args.no_preview, ply=args.ply
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    dest = args.out
    try:
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Output already exists: {dest}. Choose a new --out path.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Publish a completed directory, keeping failed runs away from source scans.
        with TemporaryDirectory(dir=dest.parent, prefix=".foralign-") as tmp:
            staging = Path(tmp) / "results"
            staging.mkdir()
            stats = _execute(args, staging)
            staging.rename(dest)
    except (OSError, ValueError, ImportError, RuntimeError, np.linalg.LinAlgError) as exc:
        print(f"foralign: {exc}", file=sys.stderr)
        return 1

    print(
        f"DLS -> TLS  |  {stats['dls_count']:,} source points  |  {stats['tls_count']:,} reference points"
    )
    if "coarse" in stats:
        match = stats["coarse"]
        print(
            f"Coarse: {match['pairs']} matched stems, tree-base RMSE {match['tree_rmse_m']:.5f} m"
        )
    if "fine" in stats:
        last = stats["fine"]["history"][-1]
        print(f"Fine: step {last['iteration']}, plane MAE {last['plane_mae']:.5f} m")
    if "demo" in stats:
        print(f"Synthetic pose RMSE: {stats['demo']['pose_rmse_m']:.5f} m")
    print(f"Matrix: {dest / 'transform.txt'}")
    if not args.no_preview:
        print(f"Preview: {dest / 'preview.html'}")
    if "fine" in stats and not stats["fine"]["converged"]:
        print(
            "Warning: ICP reached its iteration limit. Last estimate saved for inspection.",
            file=sys.stderr,
        )
        return 2
    return 0
