"""Load the single-cell CUT&Tag count matrices as AnnData objects."""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from config import DATA_DIR, MARKS


def load_data(root=DATA_DIR, marks=MARKS):
    """
    Return {mark: AnnData}, one object per histone mark, and store the information in the following format :
    X : read counts, cells x 500 bp bins (sparse CSR)
    obs : cell metadata (metadata.csv: cell_type, sample, ...), indexed by cell_id
    var : bin coordinates (chrom, start, end)
    uns["name"] : the mark.

    The rows of the count matrices are in the order of cells.txt; the function
    checks that metadata.csv lists the cells in the same order.

    Parameters
    ----------
    root : str or Path, optional
        Root directory of the dataset. Default is DATA_DIR.
    marks : tuple of str, optional
        Histone marks to load. Default is MARKS.

    Returns
    -------
    dict of AnnData
        A dictionary with histone marks as keys and AnnData objects as values.
    """
    root = Path(root)
    # load metadata (same for all marks)
    meta = pd.read_csv(root / "metadata.csv")
    meta.index = meta["cell_id"].astype(str)

    # the matrices follow the row order of cells.txt: metadata must match it
    cells = (root / "cells.txt").read_text().split()
    if list(meta.index) != cells:
        raise ValueError("metadata.csv and cells.txt do not list the cells in the same order")

    adatas = {}
    # load the data for each mark (different counts matrices)
    for mark in marks:
        counts = sparse.load_npz(root / mark / "counts.npz").tocsr()
        if counts.shape[0] != len(cells):
            raise ValueError(f"{mark}: {counts.shape[0]} rows in counts.npz, {len(cells)} cells in cells.txt")
        bins = np.load(root / mark / "bins.npz")
        var = pd.DataFrame({
            "chrom": bins["chrom_levels"][bins["chrom_codes"]],
            "start": bins["start"],
            "end": bins["end"],
        })
        var.index = var.index.astype(str)  # AnnData expects string names (avoids ImplicitModificationWarning)
        # Store the information in an AnnData object
        adata = ad.AnnData(X=counts, obs=meta.copy(), var=var)
        adata.uns["name"] = mark
        adatas[mark] = adata
    return adatas
