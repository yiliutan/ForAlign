# ForAlign

**Forest point cloud registration for terrestrial and drone laser scans**

Align a drone laser scan (DLS) to a terrestrial laser scan (TLS). ForAlign estimates an initial rigid transformation from tree locations, then optionally refines the alignment against a surface built from TLS points.

> Yiliu Tan, Xin Xu, Hangkai You, Yupan Zhang, Di Wang, Yuichi Onda, Takashi Gomi, Xinwei Wang, Min Chen (2025). Automated registration of forest point clouds from terrestrial and drone platforms using structural features.
> *ISPRS Journal of Photogrammetry and Remote Sensing*, **223**, 28–45. [DOI: 10.1016/j.isprsjprs.2025.02.023](https://doi.org/10.1016/j.isprsjprs.2025.02.023)

[中文使用指南](docs/guide-zh.md) · [Walkthrough](examples/walkthrough.ipynb) · [Configuration](examples/plot.toml) · [Method figure](image/foralign.png) · [Implementation notes](docs/migration.md) · [Synthetic checks](docs/validation.md)

![Before and after registration of the built-in synthetic forest. TLS in teal, DLS in orange.](docs/preview.png)

*The offline report compares the same two scans from a shared viewpoint. This example uses synthetic data with a known transform.*

This Python package implements both registration stages and restores the stem scoring function from the [original notebook](https://github.com/yiliutan/ForAlign/blob/ed071640afb3b7d80a57b9d687e5cc395adcda1d/ForestAlign_corase.ipynb). See the [implementation notes](docs/migration.md) for differences from the archived notebooks and the published method. The package has been tested on synthetic scans. Evaluation on the paper’s field plots is still pending.

## Quick start

Use Python 3.10–3.12 in a fresh virtual environment. From the project root, install the package and run a synthetic plot with 19 trees.

```bash
python -m pip install -e .
foralign demo --out runs/demo
```

Open **runs/demo/preview.html** locally. Try **Compare**, switch to **Top**, and toggle one scan at a time. Re-run the example with Open3D for point-to-mesh refinement and a CloudCompare-compatible output.

```bash
python -m pip install -e ".[full]"
foralign demo --refine --ply --out runs/demo-full
```

The demo generates its own data. For a short Python example, run `python examples/quickstart.py`. To work in Jupyter, install `python -m pip install -e ".[notebook]"` and select that environment as the kernel. You can always replace `foralign` with `python -m foralign`.

## Register a plot

1. Prepare ground and off-ground points separately for each platform. Use XYZ in metres, Z up, with overlapping scans at the same scale. A different yaw and translation are fine. The method assumes approximately level scans.
2. Edit the four paths in [examples/plot.toml](examples/plot.toml). Relative paths start at the configuration file's directory. Choose height bands that capture stems in both scans. A useful first check is to inspect the number of clusters retained in each scan.
3. Run the coarse stage first. Check the overlay and tree pairs before enabling refinement.

```bash
foralign register examples/plot.toml --out runs/plot-coarse
foralign register examples/plot.toml --refine --ply --out runs/plot-full
```

Use a **new** output directory for each run. The four inputs can be N×3 NumPy arrays (`.npy`), headerless XYZ text (`.xyz`, `.txt`), or three-column CSV. Open3D adds PCD and PLY support. The package reads XYZ only. Keep original files if you need intensity, colour, normals or acquisition metadata.

### Select reliable stems

ForAlign ranks stem candidates separately in each scan. It divides each feature by its maximum across the scan's non-noise clusters, then scores linearity (40%), relative point count (10%) and vertical alignment (50%). In the TOML file, the order follows the feature columns, `weights = [0.1, 0.4, 0.5]` for count, linearity and alignment. The [scoring example](docs/migration.md#stem-scoring) shows how to reuse the original dictionary interface.

### Refine an existing pose

Use the untransformed moving cloud with the coarse matrix. For a cloud that is already in the TLS frame, omit `--initial`.

```bash
foralign refine --dls data/dls_offground.pcd --tls data/tls_offground.pcd --initial runs/plot-coarse/transform.txt --out runs/plot-refined --ply
```

The standalone command uses its own options. Run `foralign refine --help` to change them. Start with a crop. Fine alignment builds a 3D Delaunay triangulation of the TLS points, which can consume substantial memory. Set `--downsample` in metres if needed. The final pose is applied to the original full-resolution DLS points.

## Use the matrix

The output maps **DLS → TLS**. In NumPy, row-wise points follow `xyz @ T[:3, :3].T + T[:3, 3]`. To transform another DLS file from the same coordinate frame, use the saved matrix once.

```python
import numpy as np
from foralign import load_points, transform_points

T = np.loadtxt("runs/demo/transform.txt")
ground = load_points("runs/demo/input/dls_ground.npy")
aligned_ground = transform_points(ground, T)
```

| Output | Meaning |
| --- | --- |
| `transform.txt` | Final 4×4 pose, including any initial transformation |
| `aligned.npy` | Transformed DLS off-ground XYZ, or the supplied DLS points for standalone refinement |
| `summary.json` | Effective parameters, point counts, fit diagnostics and convergence status |
| `matches.csv`, `coarse.txt` | Original base coordinates, scores, residuals and the initial pose for coarse or two-stage runs |
| `initial.txt` | Starting pose for standalone refinement |
| `preview.html` | Offline, interactive overlay with up to 30,000 points per scan. Use `--no-preview` to omit it |
| `aligned.ply` | Optional binary XYZ export with `--ply` |

The preview contains sampled coordinates. Check data sharing restrictions before distributing it. A small fit residual alone does not establish registration accuracy. Inspect matches in repeated planting patterns and evaluate on independent control points where available. If ICP reaches its iteration limit, the CLI saves the last estimate, marks it unconverged and exits with code 2.

## Data and development

The original project provides access to two real-world Japanese plantation datasets and three synthetic datasets through the authors' [data request form](https://docs.google.com/forms/d/e/1FAIpQLSeCLMzWzCvZ4l-i3MPGoaAbRbye_4djHRF8Xr-QXa2coF7WCQ/viewform?usp=dialog). These datasets are separate from the generated example.

```bash
python -m pip install -e ".[dev,full]"
python -m pytest -q
ruff check src tests examples
ruff format --check src tests examples
```

The core tests also run with only the `dev` extra. Tests that use Open3D are skipped when it is unavailable.

[Apache License 2.0](LICENSE) · [Machine-readable citation](CITATION.cff)
