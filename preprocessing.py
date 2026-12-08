"""Preprocessing shared by every embedding: merge bins, then filter rare bins."""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from config import BIN_FACTOR, MIN_CELLS


def prevalence_filtering(anndata, min_cells=MIN_CELLS, min_frac=None, verbose=True) :
    """
    Keep the bins that are non-zero in at least `min_cells` cells. The threshold 
    can instead be given as a fraction of the cells (`min_frac`).
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object to filter.
    min_cells : int, optional
        Minimum number of cells in which a bin must be non-zero to be kept. Default is MIN_CELLS.
    min_frac : float, optional
        Minimum fraction of cells in which a bin must be non-zero to be kept. If provided, it overrides `min_cells`.
    verbose : bool, optional
        If True, prints the number of bins kept after filtering. Default is True.
    
    Returns
    -------
    AnnData object
        A new AnnData object containing only the bins that meet the prevalence criteria.
    """
    if (min_cells is None) and (min_frac is None) :
        min_cells = 0
    if min_frac is not None :
        min_cells = int(np.ceil(min_frac * anndata.n_obs))
    #list of bins that are non-zero in each cell
    non_zero = anndata.X.getnnz(axis=0)
    #keep bins with at least `min_cells` non-zero entries
    keep = np.asarray(non_zero) >= min_cells
    if verbose :
        print(f'Prevalence filtering (>= {min_cells} cells): {keep.sum()} bins kept out of {len(keep)}')
    return anndata[:, keep].copy()


def increase_bin_size(anndata, factor, size=None) :
    """
    Merge consecutive bins of the same chromosome into bins `factor` times larger.
    The counts of the merged bins are summed. 
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object to increase bin size for.
    factor : int
        The factor by which to increase the bin size. If 1, no merging is done
    size : int, optional
        The original bin width. If None, the median width of the bins is used.
        
    Returns
    -------
    AnnData object
        A new AnnData object with increased bin size. The `obs` is kept from the original AnnData object.
    """
    # no merging if factor is 1
    if factor == 1 :
        return anndata.copy()

    chrom = np.asarray(anndata.var['chrom'])
    start = np.asarray(anndata.var['start'], dtype=np.int64)
    end = np.asarray(anndata.var['end'], dtype=np.int64)
    n = len(start)

    if size is None :
        size = int(np.median(end-start))
    width = size * factor #width of the new bins

    l_chrom, l_start, l_end, = chrom.tolist(), start.tolist(), end.tolist()

    group = [0] * n #index of the new bin each original bin is merged into
    new_start = [l_start[0]]
    new_end = [l_end[0]]
    new_chrom = [l_chrom[0]]
    g = 0

    for i in range(1, n) :
        #same chromosome and starts inside the current new bin -> same group
        if l_chrom[i] == new_chrom[-1] and l_start[i] < new_start[-1] + width :
            new_end[-1] = l_end[i]
        else :
            g += 1
            new_start.append(l_start[i])
            new_end.append(l_end[i])
            new_chrom.append(l_chrom[i])
        group[i] = g

    new_chrom = np.asarray(new_chrom)
    new_start = np.asarray(new_start, dtype=np.int64)
    #a new bin always spans the full width, even if its last original bins are missing
    new_end = np.maximum(np.asarray(new_end, dtype=np.int64), new_start + width)
    group = np.asarray(group, dtype=np.int64)

    #(n_bins x n_new_bins) indicator matrix: X @ M sums the bins of each group
    X = sparse.csr_matrix(anndata.X)
    M = sparse.csr_matrix(
        (np.ones(n, dtype=anndata.X.dtype), (np.arange(n), group)),
        shape=(n, g + 1)
    )
    new_X = (X @ M).tocsr()
    out = ad.AnnData(X=new_X, obs=anndata.obs.copy(), var=pd.DataFrame({'chrom': new_chrom, 'start': new_start, 'end': new_end}))
    if 'name' in anndata.uns :
        out.uns['name'] = anndata.uns['name']
    out.uns['bin_factor'] = int(factor)
    return out


def preprocess(anndata, bin_factor=BIN_FACTOR, min_cells=MIN_CELLS, min_frac=None) :
    """
    Merge bins (`bin_factor`, None or 1 = no merging), then prevalence filtering.

    Parameters
    ----------
    anndata : AnnData
        The AnnData object to preprocess.
    bin_factor : int, optional
        The factor by which to increase the bin size. If 1, no merging is done. Default is BIN_FACTOR.
    min_cells : int, optional
        Minimum number of cells in which a bin must be non-zero to be kept. Default is MIN_CELLS.
    min_frac : float, optional
        Minimum fraction of cells in which a bin must be non-zero to be kept. If provided, it overrides `min_cells`.
                
    Returns
    -------
    AnnData object
        A new AnnData object with preprocessed data. The `obs` is kept from the original AnnData object. The `uns` dictionary contains the preprocessing parameters used.

    Returns a new AnnData whose X holds the raw read counts of the kept bins:
    this is the common input of every embedding (LSI, spectral, VAEs).
    """
    data = increase_bin_size(anndata, bin_factor) if bin_factor and bin_factor > 1 else anndata
    if min_cells is not None or min_frac is not None :
        data = prevalence_filtering(data, min_cells=min_cells, min_frac=min_frac, verbose=False)
    #if no preprocessing is done, return a copy of the original AnnData to avoid modifying it in place
    if data is anndata :
        data = anndata.copy()
    #store the preprocessing parameters in the AnnData object
    data.uns['preprocessing'] = {'bin_factor' : bin_factor or 1, 'min_cells' : min_cells, 'min_frac' : min_frac}
    return data
