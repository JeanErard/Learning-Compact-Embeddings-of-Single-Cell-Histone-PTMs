from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad

MARKS = ('H3K27ac', 'H3K27me3')

def load_data_in_AnnData(root='Data') :
    """load data of the different marks in AnnData format"""
    root = Path(root)
    
    #metadata
    meta = pd.read_csv(root / "metadata.csv")
    meta.index = meta['cell_id'].astype(str)
    data_marks = {}
    for mark in MARKS :
        data = sparse.load_npz(root / mark / "counts.npz").tocsr()
        bins = np.load(root / mark / "bins.npz")
        chrom = bins["chrom_levels"][bins["chrom_codes"]]
        start, end = bins["start"], bins["end"]
        var=pd.DataFrame({'chrom': chrom, 'start': start, 'end': end})
        
        anndata = ad.AnnData(X=data, obs=meta.copy() ,var=var)
        anndata.uns['name'] = mark
    
        data_marks[mark] = anndata

    return data_marks['H3K27ac'], data_marks['H3K27me3']

