import warnings
warnings.filterwarnings('ignore', category=FutureWarning, message='.*__version__.*')

import numpy as np
import muon
from preprocessing import increase_bin_size, prevalence_filtering

def remove_comp_corr_with_depth(anndata, threshold = 0.75) :
    """remove components highly correlated (absolute value) to the 'depth' of the data"""
    depth = np.asarray(anndata.X.sum(axis=1)).flatten()
    lsi = anndata.obsm['X_lsi']
    corr = np.array([abs(np.corrcoef(lsi[:, i], depth)[0, 1]) for i in range(lsi.shape[1])])
    corr = np.nan_to_num(corr)   
    keep = np.where(corr <= threshold)[0]
    anndata.obsm['X_lsi'] = lsi[:,keep]
    anndata.uns['lsi_info'] = dict(kept=keep.tolist(), depth_corr=corr.tolist(), depth_thr=threshold)
    
def LSI(anndata, n_components=50, scale_embeddings=False, threshold=0.75, keep_tfidf=True) :
    """Compute TF-IDF then SVD for dimensionality reduction, and store the result in obsm['X_lsi]"""
    #TF-IDF transformation
    muon.atac.pp.tfidf(anndata, to_layer='tfidf')
    
    #switch X and layers['tfidf'] 
    counts = anndata.X
    anndata.X = anndata.layers['tfidf'] #we set the tf-idf transformed data as the main data of the anndata object, so that it can be used for the SVD decomposition
    #SVD decomposition
    try:
        muon.atac.tl.lsi(anndata, n_comps=n_components, scale_embeddings=scale_embeddings)
        
    finally:
        anndata.X = counts
        if not keep_tfidf :
            del anndata.layers['tfidf']
    remove_comp_corr_with_depth(anndata, threshold=threshold)
    
    
def dim_red_pipeline(anndata, bin_factor=None, min_cells=50, min_frac=None, method=LSI, parameters=None) :
    """Pipeline of dimensionality reduction with fusion of bins (optional) + prevalence filter (optional) + method of reduction"""
    data = increase_bin_size(anndata, bin_factor) if bin_factor else anndata
    if min_cells is not None or min_frac is not None :
        data = prevalence_filtering(data, min_cells=None if min_frac is not None else min_cells, min_frac=min_frac, verbose=False)
    
    if data is anndata :
        data = anndata.copy()
    
    method(data, **parameters)    
    data.uns['preprocessing'] = {'bin_factor' : bin_factor or 1, 'min_cells' : None if min_cells is None else min_cells, 'min_frac' : None if min_frac is None else min_frac, 'method' : method.__name__, 'parameters' : parameters}
    return data