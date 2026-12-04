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
    
def spectral_embedding(anndata, n_components=30, random_state=42, verbose=True):
    """
    Compute spectral embedding using SnapATAC2 and store
    the result directly in the AnnData object.

    Parameters
    ----------
    anndata : AnnData
        Preprocessed count matrix (cells x genomic bins).
    n_components : int
        Number of spectral embedding dimensions.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    AnnData
        AnnData with spectral embedding in obsm["X_spectral"].
    """
    
    import snapatac2 as snap  # imported here: snapatac2 has no Windows build

    # Convert sparse matrix to CSR format with float64 values
    anndata.X = anndata.X.tocsr().astype(np.float64)

    # Clean sparse matrix
    anndata.X.eliminate_zeros()
    anndata.X.sort_indices()
    
    snap.tl.spectral(
        anndata,
        n_comps=n_components,
        features=None,
        random_state=random_state,
        sample_size=None,
        distance_metric="cosine",
        weighted_by_sd=True,
        feature_weights=None,
        inplace=True
    )

    if verbose :
        print(
            f"Spectral embedding shape: "
            f"{anndata.obsm['X_spectral'].shape}"
        )
    
    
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