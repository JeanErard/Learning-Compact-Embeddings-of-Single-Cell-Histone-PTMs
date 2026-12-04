"""Load the single-cell CUT&Tag count matrices as AnnData objects."""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from config import DATA_DIR, MARKS


def load_data(root=DATA_DIR, marks=MARKS):
    """Return {mark: AnnData}, one object per histone mark.

    X   : read counts, cells x 500 bp bins (sparse CSR)
    obs : cell metadata (metadata.csv: cell_type, sample, ...), indexed by cell_id
    var : bin coordinates (chrom, start, end)
    uns["name"] : the mark
    """
    root = Path(root)
    meta = pd.read_csv(root / "metadata.csv")
    meta.index = meta["cell_id"].astype(str)

    adatas = {}
    for mark in marks:
        counts = sparse.load_npz(root / mark / "counts.npz").tocsr()
        bins = np.load(root / mark / "bins.npz")
        var = pd.DataFrame({
            "chrom": bins["chrom_levels"][bins["chrom_codes"]],
            "start": bins["start"],
            "end": bins["end"],
        })
        adata = ad.AnnData(X=counts, obs=meta.copy(), var=var)
        adata.uns["name"] = mark
        adatas[mark] = adata
    return adatas
