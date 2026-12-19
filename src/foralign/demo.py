"""A deterministic, redistributable smoke test with a known DLS-to-TLS pose."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform_points

# Irregular spacing avoids the repeated triangles of an artificial square lattice.
_BASES = np.array(
    [
        [2.1, 3.0],
        [7.8, 3.3],
        [11.1, 1.9],
        [17.9, 2.6],
        [23.0, 1.5],
        [3.4, 7.8],
        [8.7, 8.0],
        [14.0, 7.0],
        [18.2, 9.1],
        [24.4, 6.0],
        [2.5, 12.1],
        [6.5, 14.2],
        [12.6, 11.8],
        [17.0, 15.9],
        [22.5, 13.7],
        [4.0, 18.8],
        [10.3, 17.1],
        [13.9, 19.8],
        [22.1, 18.9],
    ]
)


def _ground(x, y):
    return 0.03 * x + 0.015 * y + 0.18 * np.sin(x / 5.0)


def _tree(rng: np.random.Generator, x: float, y: float) -> np.ndarray:
    height = rng.uniform(13, 19)
    radius = rng.uniform(0.10, 0.20)
    # Dense stem samples near both height bands make a compact example possible.
    stem_z = np.concatenate(
        [
            rng.uniform(0.15, height, 1050),
            rng.uniform(4.35, 5.15, 310),
            rng.uniform(7.35, 8.65, 330),
        ]
    )
    crown_z = rng.uniform(9.0, height, 1650)
    z = np.concatenate([stem_z, crown_z])
    angle = rng.uniform(0, 2 * np.pi, len(z))
    relative = (height - crown_z) / (height - 9.0)
    branches = 0.72 + 0.28 * np.cos(6 * crown_z)
    radial = np.concatenate(
        [
            radius * (1 - 0.6 * stem_z / height),
            2.1 * relative**0.63 * branches * np.sqrt(rng.random(len(crown_z))),
        ]
    )
    return np.column_stack(
        [x + radial * np.cos(angle), y + radial * np.sin(angle), z + _ground(x, y)]
    )


def generate(seed: int = 42) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Sample two views of a toy forest. This is not a sensor simulation."""
    rng = np.random.default_rng(seed)
    x, y = np.mgrid[-2:29:0.45, -2:24:0.45].reshape(2, -1)
    ground = np.column_stack([x, y, _ground(x, y)])
    forest = np.vstack([_tree(rng, *xy) for xy in _BASES])

    def sample(fraction):
        xyz = forest[rng.random(len(forest)) < fraction]
        return xyz + rng.normal(0, 0.004, size=xyz.shape)

    crown = forest[:, 2] > 10
    tls = sample(np.where(crown, 0.49, 0.90))
    dls = sample(np.where(crown, 0.92, 0.54))
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("z", 13, degrees=True).as_matrix()
    truth[:3, 3] = [3.75, -2.6, 0.64]
    inverse = np.linalg.inv(truth)
    return {
        "tls_ground": ground,
        "tls_offground": tls,
        "dls_ground": transform_points(ground, inverse),
        "dls_offground": transform_points(dls, inverse),
    }, truth


def write_demo(folder: Path) -> Path:
    """Create four scan files, a reference matrix and an editable configuration."""
    folder.mkdir(parents=True, exist_ok=False)
    data, truth = generate()
    for name, array in data.items():
        np.save(folder / f"{name}.npy", array)
    np.savetxt(folder / "truth.txt", truth, fmt="%.17g")
    path = folder / "plot.toml"
    sections = []
    for scan in ("dls", "tls"):
        sections.append(f'''[{scan}]
ground = "{scan}_ground.npy"
offground = "{scan}_offground.npy"
min_cluster_size = 40
min_samples = 32
keep_fraction = 1.0
''')
    sections.append("""[matching]
neighbors = 5
distance_threshold = 0.20
angle_threshold_deg = 5.0

[fine]
alpha = 0.22
downsample = 0.09
max_correspondence = 0.04
tolerance = 0.01
max_iterations = 6
""")
    path.write_text("\n".join(sections), encoding="utf-8")
    return path
