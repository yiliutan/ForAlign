"""File adapters. All algorithms operate on XYZ arrays in metres."""

from pathlib import Path

import numpy as np

from .geometry import Points, as_points


def load_points(path: str | Path) -> Points:
    """Read XYZ only. PCD/PLY require Open3D. Text files must not have a header."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Point cloud not found: {path}")
    ext = path.suffix.lower()
    if ext == ".npy":
        points = np.load(path, allow_pickle=False)
    elif ext in {".txt", ".xyz", ".csv"}:
        points = np.loadtxt(path, ndmin=2, delimiter="," if ext == ".csv" else None)
    elif ext in {".pcd", ".ply"}:
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ImportError("PCD/PLY support needs Open3D. Install foralign[full].") from exc
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points).copy()
    else:
        raise ValueError(f"Unsupported file {path}. Use .npy, .xyz, .txt, .csv, .pcd or .ply.")
    return as_points(points, str(path))


def save_ply(path: Path, xyz: Points) -> None:
    """Write XYZ-only binary PLY, preserving double precision for map coordinates."""
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property double x\nproperty double y\nproperty double z\nend_header\n"
    )
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        xyz.astype("<f8", copy=False).tofile(file)
