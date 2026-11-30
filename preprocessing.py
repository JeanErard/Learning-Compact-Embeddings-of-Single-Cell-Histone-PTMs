import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad

def prevalence_filtering(anndata, min_cells=50, min_frac=None, verbose=True) :
    """Keep bins that have at least 'min_cells' non-null values (can also be determine by the fraction of total cells ('min_frac'))"""
    if (min_cells is None) and (min_frac is None) :
        min_cells = 0
    if min_frac is not None :
        min_cells = int(np.ceil(min_frac * anndata.n_obs))
    #calculate which column to keep 
    X = anndata.X
    non_zero = X.getnnz(axis=0)
    keep = np.asarray(non_zero) >= min_cells
    if verbose :
        crit = (f' >= {min_cells} cells' if min_frac is None else f'>= {min_frac:.2%} of cells')
        print(f'Prevalence filtering {crit} : {keep.sum()} bins were kept on total {len(keep)} bins')
    return anndata[:, keep].copy()


def increase_bin_size(anndata, factor, size=None) :
    """Fuse consecutive bins together to obtain 'factor' larger bins"""
    
    #same size
    if factor == 1 :
        return anndata.copy()
    
    
    chrom = np.asarray(anndata.var['chrom'])
    start = np.asarray(anndata.var['start'], dtype=np.int64)
    end = np.asarray(anndata.var['end'], dtype=np.int64)
    n = len(start)
    
    #find size of bins
    if size is None :
        size = int(np.median(end-start))
        
    width = size * factor #max size of the new bins
    
    #convert to list
    l_chrom, l_start, l_end, = chrom.tolist(), start.tolist(), end.tolist()
    
    
    group = [0] * n #where each bin belongs to a group of bins that will be merged together
    new_start = [l_start[0]]
    new_end = [l_end[0]]
    new_chrom = [l_chrom[0]]
    g = 0 #counter for the group number
    
    for i in range(1, n) :
        if l_chrom[i] == new_chrom[-1] and l_start[i] < new_start[-1] + width : #if the bin is on the same chromosome and its start is smaller than the max size of the new bin, it belongs to the same group
            new_end[-1] = l_end[i]
        else :
            g += 1 #a new group is created
            new_start.append(l_start[i])
            new_end.append(l_end[i])
            new_chrom.append(l_chrom[i])
        group[i] = g
    
    new_chrom = np.asarray(new_chrom)
    new_start = np.asarray(new_start, dtype=np.int64)
    new_end = np.maximum(np.asarray(new_end, dtype=np.int64), new_start + width) #if the last bin of a group is smaller than the width, we extend it to the width (like adding empty bins)
    group = np.asarray(group, dtype=np.int64)
    
    X = sparse.csr_matrix(anndata.X)
    M = sparse.csr_matrix( #matrix that has only one non-zero value per row, which is the group number of the bin, and it will be used to sum the bins in a group together
        (np.ones(n, dtype=anndata.X.dtype), (np.arange(n), group)),
        shape=(n, g + 1)
    )
    new_X = (X @ M).tocsr() #all the bins in a group are summed together to form a new bin
    out = ad.AnnData(X=new_X, obs=anndata.obs.copy(), var=pd.DataFrame({'chrom': new_chrom, 'start': new_start, 'end': new_end}))
    if 'name' in anndata.uns :
        out.uns['name'] = anndata.uns['name']
    out.uns['bin_factor'] = int(factor)
    return out