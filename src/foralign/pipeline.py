"""Run both stages with an explicit source (DLS) and reference (TLS)."""

from dataclasses import dataclass

import numpy as np

from .fine import FineConfig, FineResult, refine
from .matching import MatchConfig, MatchResult, match_trees
from .stems import StemConfig, StemResult, extract_stems

DLS_DEFAULT = StemConfig(height_min=7.5, height_max=8.5)
TLS_DEFAULT = StemConfig()
MATCH_DEFAULT = MatchConfig()


@dataclass(frozen=True)
class Registration:
    """Inspect retained tree bases, coarse correspondences and optional ICP history."""

    dls: StemResult
    tls: StemResult
    coarse: MatchResult
    fine: FineResult | None

    @property
    def matrix(self) -> np.ndarray:
        """Total transform mapping the original drone scan into the TLS frame."""
        return self.fine.matrix if self.fine is not None else self.coarse.matrix


def register(
    *,
    dls_ground: np.ndarray,
    dls_offground: np.ndarray,
    tls_ground: np.ndarray,
    tls_offground: np.ndarray,
    dls_config: StemConfig = DLS_DEFAULT,
    tls_config: StemConfig = TLS_DEFAULT,
    matching: MatchConfig = MATCH_DEFAULT,
    fine: FineConfig | None = None,
) -> Registration:
    """Estimate a DLS-to-TLS matrix in metres. Pass a FineConfig to enable ICP.

    Ground samples are used for terrain estimation only. ICP aligns the original
    off-ground arrays, initialized with the coarse transform.
    """
    dls = extract_stems(dls_ground, dls_offground, dls_config)
    tls = extract_stems(tls_ground, tls_offground, tls_config)
    coarse = match_trees(dls.bases, tls.bases, matching)
    detail = None
    if fine is not None:
        detail = refine(dls_offground, tls_offground, initial=coarse.matrix, config=fine)
    return Registration(dls, tls, coarse, detail)
