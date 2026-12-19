# From the two notebooks to the package

The reference snapshot is [6c3afde](https://github.com/yiliutan/ForAlign/tree/6c3afdecada0c8eeb7ccc0abbbe5d498de059c79). The two notebooks under `legacy/` are byte-for-byte copies. New implementations live in `src/foralign/`. The package does not execute cells, load global state or require an interactive viewer.

## Algorithm and implementation changes

| Step | Original notebook | Current implementation |
| --- | --- | --- |
| Height above ground | Terrain generation returned a tuple and downstream functions expected a dictionary. Gaussian smoothing could spread NaN near the boundary. | `terrain.py` stores a single grid representation. Mean Z handles duplicate XY points. Linear interpolation and masked Gaussian smoothing preserve support. Nearest-node sampling rejects unsupported cells. |
| Stem selection | The coarse notebook calls `calculate_weighted_score` without defining it. | The [earlier implementation](https://github.com/yiliutan/ForAlign/blob/ed071640afb3b7d80a57b9d687e5cc395adcda1d/ForestAlign_corase.ipynb) supplies the three normalization rules and weights. See [Stem scoring](#stem-scoring). |
| Graph vertices | A flat array of points was passed to a function expecting a list of clusters. | Each selected cluster yields one XY centroid, with Z from its own ground surface. Retain at least four candidates if available, even on small plots. |
| Triangle search | Pair records alternated between tuples and dictionaries. Matching depended on neighbor rank, and angles from unrelated neighbor pairs could reject a candidate. | `matching.py` enumerates mutual nearest-neighbor triangles. Test all orientation-preserving assignments against three side lengths and three angles using a scaled spatial index. |
| Assignment | Binary variables with PuLP, followed by references to undefined matched indices. | A sparse SciPy MILP chooses complete triangles. Each DLS and TLS base can occur in only one pair. A bounded secondary penalty breaks ties by geometric discrepancy. Selected pairs feed a proper rigid SVD fit. |
| Consistency | Local triangles could disagree about a single global transform. | If a 3D base residual exceeds the distance tolerance, try up to 128 triangle seeds and require a strict majority of complete triangles to support one pose. A refit that still violates tolerance fails. Symmetric plots can still yield plausible but incorrect fits. |
| Voxel filtering | Separate grid origins, several hidden globals, repeated sorting, and an unbounded retry if no voxel was accepted. | `voxels.py` groups both scans on a common origin. Recompute the adaptive mask at each iteration. Accept cells whose centroid distance is at most one quarter of the voxel diagonal. Only shared, rejected cells are subdivided. |
| Point-to-mesh ICP | Open3D alpha shape, global scene and normals, per-point queries, normal equations, only the last update returned. | `fine.py` extracts boundary triangles of the SciPy Delaunay tetrahedra passing the alpha radius test. Open3D finds the nearest triangle in batches. A centered least-squares solve and rotation vector handle zero rotation. Every pose update is accumulated. |
| Error reporting | Mean absolute normal distance was labelled RMSE. | Report the post-update mean absolute residual against the fixed tangent planes of that step. A hard iteration cap and an explicit convergence flag separate convergence from timeout. |

These changes can affect numerical results. In particular, the paper describes differential entropy in the fine alignment stage. The package uses the notebook's voxel filtering approach. The scoring function below is specific to coarse alignment.

## Stem scoring

The source is [commit `ed07164`, cell `63828f86`](https://github.com/yiliutan/ForAlign/blob/ed071640afb3b7d80a57b9d687e5cc395adcda1d/ForestAlign_corase.ipynb). The spelling `ForestAlign_corase.ipynb` is the historical filename. The current implementation uses the same computation in both the dictionary API and the registration pipeline.

For each scan independently, exclude noise and compute one row per cluster. Let `C` be the fraction of all non-noise points belonging to that cluster, `L` the variance fraction explained by its first principal component, and `V` the absolute Z component of the associated unit vector. Each maximum is taken across all candidates in the scan before ranking.

```text
score = 0.4 * (L / max(L)) + 0.1 * (C / max(C)) + 0.5 * (V / max(V))
```

A feature with a maximum of zero contributes zero. This guard avoids division by zero in degenerate scenes. Custom weights retain their scale. The archived API accepts weights in the order linearity, count, alignment and updates the original dictionary in place.

```python
from foralign import calculate_weighted_score

clusters = {
    11: dict(normalized_count=0.25, linearity=0.8, vertical_alignment=0.45),
    5: dict(normalized_count=0.50, linearity=0.4, vertical_alignment=0.0),
    91: dict(normalized_count=0.25, linearity=0.6, vertical_alignment=0.9),
}
calculate_weighted_score(clusters)
print([round(row["score"], 2) for row in clusters.values()])  # [0.7, 0.3, 0.85]
```

The package configuration follows the array column order `[count, linearity, alignment]`. Use `[0.1, 0.4, 0.5]` in both sections of the TOML file, or omit the keys for the defaults. Replace any explicit `[1, 1, 1]` values from the first development build if you want the historical weights.

## Check a new plot

- Verify metre units and vertical axes before running the graph stage. Both scans should already be approximately level. The method estimates a rigid pose, with no scale adjustment or coordinate system conversion.
- Examine `summary.json` and `matches.csv`. A base means the terrain directly below the stem slice centroid. Leaning stems can shift the XY centroid between different bands. On regularly planted plots, review ambiguous matches and hold out independent control points.
- The default height bands, point counts and 20% retention come from the original code. Select locally appropriate bands. Sparse DLS may need smaller `min_samples` or higher `keep_fraction`. Three non-collinear bases are the geometric minimum. Use substantially more where possible.
- Ground interpolation has a 10 million cell safety limit. The assignment stage rejects more than 100,000 candidate triangle pairs. For very large clouds, crop the overlap, tune voxel spacing and measure memory on one plot first.
- For fine registration, choose a mesh radius that permits connected faces at your density. If confident voxels contain sparse or missing TLS surfaces, consider `max_correspondence` to reject distant triangles. A very restrictive cap leaves too few observations. A very wide cap can attract points to unrelated surfaces.
- `downsample` is a voxel side length in metres and affects only refinement. The exported DLS point array always retains the source row order and resolution. In a two-stage run the ground points are excluded from the refinement scan.

## Interpret the numbers

- **Tree-base RMSE** is the square root of the mean squared Euclidean distance between matched 3D bases. The fit uses those same pairs. Both the coarse and final values appear in the JSON.
- **Plane MAE** is the mean absolute distance of updated points from the corresponding TLS tangent planes, in metres. The set of points can vary by iteration. Convergence means the configured tolerance was met.
- **Synthetic pose RMSE** compares the predicted and known transforms applied to exactly the same DLS points. It is available only in the generated example. It can decrease even if the fitted tree-base residual increases slightly after ICP.

A successful demo establishes that the pipeline works on the supplied geometry. For field evaluation, report independent registration error, plots used, scan characteristics and the effective parameters. Keep the raw acquisitions unchanged.
