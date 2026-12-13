"""Preprocessing shared by every embedding: merge bins, then filter rare bins."""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from config import BIN_FACTOR, MIN_CELLS


def prevalence_filtering(adata, min_cells=MIN_CELLS, verbose=True):
    """
    Keep the bins that are non-zero in at least `min_cells` cells.

    Parameters
    ----------
    adata : AnnData
        The AnnData object to filter.
    min_cells : int, optional
        Minimum number of cells in which a bin must be non-zero to be kept. Default is MIN_CELLS.
    verbose : bool, optional
        If True, prints the number of bins kept after filtering. Default is True.

    Returns
    -------
    AnnData object
        A new AnnData object containing only the bins that meet the prevalence criteria.
    """
    # number of cells in which each bin is non-zero
    non_zero = adata.X.getnnz(axis=0)
    # keep bins with at least `min_cells` non-zero entries
    keep = np.asarray(non_zero) >= min_cells
    if verbose:
        print(f"Prevalence filtering (>= {min_cells} cells): {keep.sum()} bins kept out of {len(keep)}")
    return adata[:, keep].copy()


def _check_sorted_bins(chrom, start):
    """Raise a ValueError unless the bins are grouped by chromosome and sorted by start within each one.

    increase_bin_size merges consecutive bins, so it relies on this order.
    """
    same_chrom = chrom[1:] == chrom[:-1]
    if np.any(same_chrom & (start[1:] <= start[:-1])):
        raise ValueError("Bins must be sorted by start position within each chromosome.")
    # a chromosome must appear as a single contiguous block
    blocks = chrom[np.concatenate(([True], ~same_chrom))]
    if len(blocks) != len(np.unique(blocks)):
        raise ValueError("Bins of the same chromosome must be contiguous.")


def increase_bin_size(adata, factor, size=None):
    """
    Merge consecutive bins of the same chromosome into bins `factor` times larger.
    The counts of the merged bins are summed. A new bin starts at the first
    (non-empty) original bin it contains, so the new bins are not aligned on a
    fixed genome-wide grid.

    Parameters
    ----------
    adata : AnnData
        The AnnData object to increase bin size for. Its bins (var: chrom, start,
        end) must be grouped by chromosome and sorted by start (checked).
    factor : int
        The factor by which to increase the bin size. If 1, no merging is done.
    size : int, optional
        The original bin width. If None, the median width of the bins is used.

    Returns
    -------
    AnnData object
        A new AnnData object with increased bin size. The `obs` is kept from the original AnnData object.
    """
    # no merging if factor is 1
    if factor == 1:
        return adata.copy()

    chrom = np.asarray(adata.var["chrom"])
    start = np.asarray(adata.var["start"], dtype=np.int64)
    end = np.asarray(adata.var["end"], dtype=np.int64)
    n = len(start)
    _check_sorted_bins(chrom, start)

    if size is None:
        size = int(np.median(end - start))
    width = size * factor  # width of the new bins

    l_chrom, l_start, l_end = chrom.tolist(), start.tolist(), end.tolist()

    group = [0] * n  # index of the new bin each original bin is merged into
    new_start = [l_start[0]]
    new_end = [l_end[0]]
    new_chrom = [l_chrom[0]]
    g = 0

    for i in range(1, n):
        # same chromosome and starts inside the current new bin -> same group
        if l_chrom[i] == new_chrom[-1] and l_start[i] < new_start[-1] + width:
            new_end[-1] = l_end[i]
        else:
            g += 1
            new_start.append(l_start[i])
            new_end.append(l_end[i])
            new_chrom.append(l_chrom[i])
        group[i] = g

    new_chrom = np.asarray(new_chrom)
    new_start = np.asarray(new_start, dtype=np.int64)
    # a new bin always spans the full width, even if its last original bins are missing
    new_end = np.maximum(np.asarray(new_end, dtype=np.int64), new_start + width)
    group = np.asarray(group, dtype=np.int64)

    # (n_bins x n_new_bins) indicator matrix: X @ M sums the bins of each group
    X = sparse.csr_matrix(adata.X)
    M = sparse.csr_matrix((np.ones(n, dtype=adata.X.dtype), (np.arange(n), group)), shape=(n, g + 1))
    new_X = (X @ M).tocsr()
    var = pd.DataFrame({"chrom": new_chrom, "start": new_start, "end": new_end})
    var.index = var.index.astype(str)  # AnnData expects string names (avoids ImplicitModificationWarning)
    out = ad.AnnData(X=new_X, obs=adata.obs.copy(), var=var)
    if "name" in adata.uns:
        out.uns["name"] = adata.uns["name"]
    out.uns["bin_factor"] = int(factor)
    return out


def preprocess(adata, bin_factor=BIN_FACTOR, min_cells=MIN_CELLS):
    """
    Merge bins (`bin_factor`, None or 1 = no merging), then prevalence filtering
    (`min_cells`, None = no filtering).

    Parameters
    ----------
    adata : AnnData
        The AnnData object to preprocess.
    bin_factor : int, optional
        The factor by which to increase the bin size. If None or 1, no merging is done. Default is BIN_FACTOR.
    min_cells : int, optional
        Minimum number of cells in which a bin must be non-zero to be kept. If None, no filtering. Default is MIN_CELLS.

    Returns
    -------
    AnnData object
        A new AnnData whose X holds the raw read counts of the kept bins: this is
        the common input of every embedding (LSI, spectral, VAEs). The `obs` is
        kept from the original AnnData object, and uns['preprocessing'] holds the
        parameters used.
    """
    data = increase_bin_size(adata, bin_factor) if bin_factor and bin_factor > 1 else adata
    if min_cells is not None:
        data = prevalence_filtering(data, min_cells=min_cells, verbose=False)
    # if no preprocessing is done, return a copy of the original AnnData to avoid modifying it in place
    if data is adata:
        data = adata.copy()
    # store the preprocessing parameters in the AnnData object
    data.uns["preprocessing"] = {"bin_factor": bin_factor or 1, "min_cells": min_cells}
    return data
