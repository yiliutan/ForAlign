"""End-to-end compressed PCD -> registration -> binary PLY on five synthetic plots."""

import json

import numpy as np
import pytest

from foralign import load_points, transform_points
from foralign.cli import main
from foralign.demo import generate, write_demo


@pytest.mark.parametrize("seed", [0, 5, 42, 91, 131])
def test_compressed_pcd_pipeline(tmp_path, seed):
    o3d = pytest.importorskip("open3d")
    folder = tmp_path / "input"
    config = write_demo(folder)
    clouds, truth = generate(seed)
    for name, points in clouds.items():
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        assert o3d.io.write_point_cloud(str(folder / f"{name}.pcd"), cloud, compressed=True)
    config.write_text(config.read_text().replace(".npy", ".pcd"))
    out = tmp_path / "registered"
    status = main(
        ["register", str(config), "--out", str(out), "--refine", "--no-preview", "--ply"]
    )
    assert status == 0
    data = json.loads((out / "summary.json").read_text())
    assert data["coarse"]["pairs"] == 19
    assert data["fine"]["converged"]
    # Compare poses on the same source points, not two independently sampled scans.
    dls = clouds["dls_offground"]
    error = transform_points(dls, data["matrix"]) - transform_points(dls, truth)
    pose_rmse = np.sqrt(np.mean(np.sum(error**2, axis=1)))
    assert pose_rmse < 0.01
    np.testing.assert_array_equal(
        np.load(out / "aligned.npy"), load_points(out / "aligned.ply")
    )
