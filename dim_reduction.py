"""Linear and spectral dimensionality reduction: LSI (TF-IDF + SVD) and snapatac2 spectral embedding."""
import warnings
warnings.filterwarnings('ignore', category=FutureWarning, message='.*__version__.*')

import numpy as np
import muon
from scipy.sparse.linalg import svds
from sklearn.utils.extmath import svd_flip

from config import DEPTH_CORR_THRESHOLD, N_LSI, N_SPECTRAL, SEED
from preprocessing import preprocess

def remove_comp_corr_with_depth(anndata, threshold=DEPTH_CORR_THRESHOLD) :
    """
    Remove the LSI components whose |correlation| with the sequencing depth exceeds `threshold`.
    The depth is the total read count of each cell. Kept indices and all correlations are stored in uns['lsi_info'].
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the LSI embeddings.
    threshold : float, optional
        The correlation threshold above which components are removed. Default is DEPTH_CORR_THRESHOLD.
        
    Returns
    -------
    None. The filtered LSI embeddings are stored in obsm['X_lsi'] (replacing the original embeddings) 
    and the information about kept components is stored in uns['lsi_info'].
    """
    depth = np.asarray(anndata.X.sum(axis=1)).flatten()
    lsi = anndata.obsm['X_lsi']
    corr = np.array([abs(np.corrcoef(lsi[:, i], depth)[0, 1]) for i in range(lsi.shape[1])])
    corr = np.nan_to_num(corr)   
    keep = np.where(corr <= threshold)[0]
    anndata.obsm['X_lsi'] = lsi[:,keep]
    anndata.uns['lsi_info'] = dict(kept=keep.tolist(), depth_corr=corr.tolist(), depth_thr=threshold)
    
def LSI(anndata, n_components=N_LSI, scale_embeddings=False, threshold=DEPTH_CORR_THRESHOLD,
        keep_tfidf=True, random_state=SEED) :
    """
    TF-IDF (muon) then truncated SVD; stores the cell embedding in obsm['X_lsi'].
    The SVD reproduces muon.atac.tl.lsi (cell embedding = left singular vectors U,
    components sorted by decreasing singular value), with two additions for
    reproducibility: the ARPACK solver is seeded (random_state) and the sign of
    each component is fixed (svd_flip), so two runs give exactly the same
    embedding. Components correlated with the sequencing depth are then removed
    (remove_comp_corr_with_depth).
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object for which to compute LSI.
    n_components : int, optional
        Number of LSI components to compute. Default is N_LSI.
    scale_embeddings : bool, optional
        If True, the LSI embeddings are standardized (zero mean, unit variance) before storing in obsm['X_lsi']. Default is False.
    threshold : float, optional
            The correlation threshold above which components are removed. Default is DEPTH_CORR_THRESHOLD.
    keep_tfidf : bool, optional
        If True, the TF-IDF transformed matrix is kept in layers['tfidf']. Default is True.
    random_state : int, optional
        Random seed for reproducibility. Default is SEED.
        
    Returns
    -------
    None. The LSI embeddings are stored in obsm['X_lsi'], svd information in uns['lsi'] and varm['LSI'], 
    the kept components and their correlation with depth in uns['lsi_info'], and optionally the TF-IDF matrix in layers['tfidf'].
    """
    #TF-IDF transformation, stored in layers['tfidf'] (X keeps the raw counts)
    muon.atac.pp.tfidf(anndata, to_layer='tfidf')
    tfidf = anndata.layers['tfidf']

    #truncated SVD, seeded
    n_components = min(n_components, anndata.n_vars - 1)
    U, s, Vt = svds(tfidf, k=n_components, rng=random_state)
    order = np.argsort(s)[::-1] #descending singular values
    U, s, Vt = U[:, order], s[order], Vt[order]
    U, Vt = svd_flip(U, Vt) #deterministic sign of each component

    #standardize the embeddings if requested
    if scale_embeddings :
        U = (U - U.mean(axis=0)) / U.std(axis=0)

    #store the embeddings and SVD information in the AnnData object
    anndata.obsm['X_lsi'] = U
    anndata.uns['lsi'] = {'stdev' : s / np.sqrt(anndata.n_obs - 1)}
    anndata.varm['LSI'] = Vt.T
    if not keep_tfidf :
        del anndata.layers['tfidf']
    #remove components correlated with sequencing depth
    remove_comp_corr_with_depth(anndata, threshold=threshold)
    
def spectral_embedding(anndata, n_components=N_SPECTRAL, random_state=SEED, verbose=True):
    """
    Compute spectral embedding using SnapATAC2 and store
    the result directly in the AnnData object.

    The first eigenvector of the normalized graph Laplacian is trivial
    (eigenvalue 1): it only encodes the degree of each cell in the similarity
    graph, i.e. mostly its sequencing depth (|r| ~ 0.88 here). It is removed,
    like the depth component of the LSI.

    Parameters
    ----------
    anndata : AnnData
        Preprocessed count matrix (cells x genomic bins).
    n_components : int, optional
        Number of non-trivial spectral dimensions. snapatac2 may return slightly
        fewer: it drops the (numerically) negative eigenvalues. Default is N_SPECTRAL.
    verbose : bool, optional
        If True, prints the shape of the embedding. Default is True.
    random_state : int, optional
        Random seed for reproducibility. Default is SEED.

    Returns
    -------
    None. The embedding is stored in obsm["X_spectral"] and its eigenvalues in
    uns["spectral_eigenvalue"].
    """

    import snapatac2 as snap  # imported here: snapatac2 has no Windows build

    # Convert sparse matrix to CSR format with float64 values
    anndata.X = anndata.X.tocsr().astype(np.float64)

    # Clean sparse matrix
    anndata.X.eliminate_zeros()
    anndata.X.sort_indices()

    #compute the spectral embedding
    snap.tl.spectral(
        anndata,
        n_comps=n_components + 1, # + 1 for the trivial eigenvector removed below
        features=None,
        random_state=random_state,
        sample_size=None,
        distance_metric="cosine",
        weighted_by_sd=True,
        feature_weights=None,
        inplace=True
    )

    # Remove the trivial eigenvector (eigenvalue 1, sorted first by snapatac2)
    eigenvalues = np.asarray(anndata.uns['spectral_eigenvalue'])
    if np.isclose(eigenvalues[0], 1.0, atol=1e-3) :
        anndata.obsm['X_spectral'] = anndata.obsm['X_spectral'][:, 1:]
        anndata.uns['spectral_eigenvalue'] = eigenvalues[1:]

    if verbose :
        print(
            f"Spectral embedding shape: "
            f"{anndata.obsm['X_spectral'].shape}"
        )
    
    
def dim_red_pipeline(anndata, bin_factor=None, min_cells=50, min_frac=None, method=LSI, parameters=None) :
    """
    Preprocessing (bin merging + prevalence filtering, see preprocessing.preprocess)
    then one reduction `method` (LSI or spectral_embedding) called with `parameters`.

    Parameters
    ----------
    anndata : AnnData
        The AnnData object to preprocess and reduce dimensions for.
    bin_factor : int, optional
        The factor by which to increase the bin size. If 1, no merging is done. Default is None.
    min_cells : int, optional
        Minimum number of cells in which a bin must be non-zero to be kept. Default is 50.
    min_frac : float, optional
        Minimum fraction of cells in which a bin must be non-zero to be kept. If provided, it overrides `min_cells`.
    method : function, optional
        The dimensionality reduction method to apply (LSI or spectral_embedding). Default is LSI
    parameters : dict, optional
        Additional parameters to pass to the `method`, for example, {'n_components':10}. Default is None.
    
    Returns
    -------
    AnnData object
        A new AnnData object with preprocessed data and reduced dimensions. The `obs` is kept from the original AnnData object.
        The `uns` dictionary contains the preprocessing parameters used and the method applied.
    """
    parameters = parameters or {}
    data = preprocess(anndata, bin_factor=bin_factor, min_cells=min_cells, min_frac=min_frac)
    method(data, **parameters)
    data.uns['preprocessing'].update({'method' : method.__name__, 'parameters' : parameters})
    return data