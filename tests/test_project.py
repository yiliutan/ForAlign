"""Public API, CLI and export tests using only small generated inputs."""

import csv
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from foralign import fit_rigid, load_points, transform_points
from foralign.cli import main
from foralign.config import read_config
from foralign.demo import write_demo
from foralign.geometry import as_points, validate_transform


def test_rigid_3d_fit_and_inverse():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(20, 3))
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec([1, -0.15, 0.25]).as_matrix()
    t[:3, 3] = [-3, 2, 35]
    target = x @ t[:3, :3].T + t[:3, 3]
    recovered = fit_rigid(x, target)
    np.testing.assert_allclose(t, recovered, atol=1e-12)
    np.testing.assert_allclose(
        transform_points(target, np.linalg.inv(recovered)), x, atol=1e-12
    )
    with pytest.raises(ValueError, match="collinear"):
        fit_rigid(np.zeros((4, 3)), np.ones((4, 3)))


@pytest.mark.parametrize("x", [[], np.eye(4), [[1, 2, np.nan]], [["1", "2", "3"]]])
def test_input_validation(x):
    with pytest.raises(ValueError):
        as_points(x)


@pytest.mark.parametrize("bad", [np.diag([-1, 1, 1, 1]), np.eye(3), np.eye(4) * 2])
def test_matrix_validation(bad):
    with pytest.raises(ValueError):
        validate_transform(bad)


@pytest.mark.parametrize("ext", [".xyz", ".csv", ".txt"])
def test_text_input(tmp_path, ext):
    path = tmp_path / ("scan" + ext)
    np.savetxt(path, np.eye(3), delimiter="," if ext == ".csv" else " ")
    np.testing.assert_array_equal(load_points(path), np.eye(3))


def test_legacy_pcd(tmp_path):
    pytest.importorskip("open3d")
    scan = tmp_path / "cloud.pcd"
    scan.write_text(
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\n"
        "HEIGHT 1\nPOINTS 2\nDATA ascii\n1 2 3\n4 5 6\n",
        encoding="ascii",
    )
    np.testing.assert_array_equal(load_points(scan), [[1, 2, 3], [4, 5, 6]])


def test_plot_configuration_relative_paths(tmp_path):
    config = write_demo(tmp_path / "new plot")
    paths, settings = read_config(config, refine=False)
    assert all(path.exists() for path in paths.values())
    assert settings["fine"] is None
    assert settings["dls_config"].height_min == 7.5
    assert settings["tls_config"].height_max == 5
    config.write_text(config.read_text() + "\nvoexl_size = 0.3\n")
    with pytest.raises(ValueError, match="voexl_size"):
        read_config(config, refine=True)


def test_demo_then_register(tmp_path):
    first = tmp_path / "demo"
    result = tmp_path / "registration"
    assert main(["demo", "--out", str(first)]) == 0
    assert (
        main(
            [
                "register",
                str(first / "input/plot.toml"),
                "--out",
                str(result),
                "--no-preview",
                "--ply",
            ]
        )
        == 0
    )
    summary = json.loads((first / "summary.json").read_text())
    assert summary["demo"]["pose_rmse_m"] < 0.02
    assert summary["coarse"]["pairs"] == 19
    assert (first / "preview.html").exists() and not (result / "preview.html").exists()
    assert "__FORALIGN_DATA__" not in (first / "preview.html").read_text(encoding="utf-8")
    assert "demo" not in json.loads((result / "summary.json").read_text())
    np.testing.assert_allclose(
        np.loadtxt(first / "transform.txt"), np.loadtxt(result / "transform.txt")
    )
    with (result / "matches.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 19
    dls = load_points(first / "input/dls_offground.npy")
    aligned = transform_points(dls, np.loadtxt(result / "transform.txt"))
    np.testing.assert_allclose(aligned, np.load(result / "aligned.npy"))
    raw = (result / "aligned.ply").read_bytes().split(b"end_header\n", 1)[1]
    np.testing.assert_array_equal(np.frombuffer(raw, dtype="<f8").reshape(-1, 3), aligned)


def test_failed_run_leaves_no_output(tmp_path, capsys):
    dest = tmp_path / "run"
    assert main(["register", str(tmp_path / "missing.toml"), "--out", str(dest)]) == 1
    assert not dest.exists()
    dest.mkdir()
    marker = dest / "keep"
    marker.write_text("unchanged")
    assert main(["demo", "--out", str(dest)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert marker.read_text() == "unchanged"


def test_full_demo_and_independent_refinement(tmp_path):
    pytest.importorskip("open3d")
    first, second = tmp_path / "demo", tmp_path / "rerun"
    assert main(["demo", "--out", str(first), "--refine", "--no-preview", "--ply"]) == 0
    summary = json.loads((first / "summary.json").read_text())
    assert summary["fine"]["converged"]
    assert summary["demo"]["pose_rmse_m"] < 0.01
    np.testing.assert_allclose(
        load_points(first / "aligned.ply"), np.load(first / "aligned.npy")
    )
    args = [
        "refine",
        "--out",
        str(second),
        "--dls",
        str(first / "input/dls_offground.npy"),
        "--tls",
        str(first / "input/tls_offground.npy"),
        "--initial",
        str(first / "coarse.txt"),
        "--alpha",
        "0.22",
        "--downsample",
        "0.09",
        "--max-correspondence",
        "0.04",
        "--max-iterations",
        "1",
        "--tolerance",
        "0.00001",
        "--no-preview",
    ]
    assert main(args) == 2
    assert not json.loads((second / "summary.json").read_text())["fine"]["converged"]
    np.testing.assert_allclose(
        np.loadtxt(first / "transform.txt"), np.loadtxt(second / "transform.txt"), atol=1e-6
    )
