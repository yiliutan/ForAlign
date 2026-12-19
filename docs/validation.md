# Local validation

These checks use generated coordinates only. The test plot contains 19 stems with irregular spacing. Each seed resamples tree dimensions and two noisy views while preserving the same stem positions and known rigid transform. The sampling deliberately includes extra points in both stem bands. The test does not mimic all occlusion, terrain and acquisition conditions encountered in a survey.

## Reproduce

```bash
python -m pip install -e ".[full,dev]"
python -m pytest -q
python -m foralign demo --refine --ply --out runs/check
```

Full test run on Linux x86-64 with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, hdbscan 0.8.44 and the Open3D CPU 0.19.0 build. The core package and its console script were also installed in a separate environment without Open3D. The example notebook was validated and run in cell order using an in-process IPython shell.

## Compressed PCD tests

The table shows pose RMSE in millimetres for the five generated pairs used by `tests/test_pcd_pipeline.py`. Each scan pair was written to four compressed PCD files, read through Open3D and registered using the demo settings. The test checks whether 19 pairs were recovered, whether fine alignment converged, whether the final pose RMSE is below 1 cm and whether the exported PLY and NumPy arrays agree.

| Seed | Matches | Coarse pose RMSE (mm) | Refined pose RMSE (mm) |
| ---: | ---: | ---: | ---: |
| 0 | 19 | 8.15 | 2.43 |
| 5 | 19 | 3.10 | 1.12 |
| 42 | 19 | 7.98 | 2.46 |
| 91 | 19 | 10.05 | 3.09 |
| 131 | 19 | 2.53 | 0.78 |

For each DLS point, apply both the estimated matrix and the known matrix to the same XYZ coordinates. Take the root mean square of the Euclidean differences over all DLS off-ground points. This metric evaluates the recovered pose on the synthetic geometry. It does not measure alignment accuracy on field data. Point rounding, numerical libraries and solvers can produce small differences across platforms.

## Stem scoring regression

The dictionary interface and the array computation were checked against the [original function, cell `63828f86`](https://github.com/yiliutan/ForAlign/blob/ed071640afb3b7d80a57b9d687e5cc395adcda1d/ForestAlign_corase.ipynb) on 140 inputs comprising 9,620 clusters. Both produced identical scores for default and custom weights on those nondegenerate inputs. The zero-maximum safeguard is tested separately. Run `python -m pytest -q tests/test_score.py tests/test_stems.py` for the packaged regression checks.

The demo retains all candidates so that the graph and refinement tests use the entire synthetic plot. Scoring and partial retention are tested separately. Reproduce the field preprocessing and evaluate on independent check points before comparing the package with the published results. See the [implementation differences](migration.md).
