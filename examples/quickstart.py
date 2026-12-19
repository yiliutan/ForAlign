"""Run after installing ForAlign. No plot files, GPU or downloads required."""

import numpy as np

from foralign import MatchConfig, StemConfig, register, transform_points
from foralign.demo import generate


def main() -> None:
    scans, truth = generate()
    # Keep all stems in this small, clean example.
    options = {"min_cluster_size": 40, "min_samples": 32, "keep_fraction": 1.0}
    result = register(
        **scans,
        dls_config=StemConfig(height_min=7.5, height_max=8.5, **options),
        tls_config=StemConfig(height_min=4.5, height_max=5.0, **options),
        matching=MatchConfig(neighbors=5, distance_threshold=0.2, angle_threshold_deg=5),
    )
    print("DLS to TLS:\n", result.matrix)
    print("Matched bases:", len(result.coarse.pairs))
    dls = scans["dls_offground"]
    errors = transform_points(dls, result.matrix) - transform_points(dls, truth)
    rmse = np.sqrt(np.mean(np.sum(errors**2, axis=1)))
    print(f"Synthetic pose RMSE: {rmse:.5f} m")


if __name__ == "__main__":
    main()
