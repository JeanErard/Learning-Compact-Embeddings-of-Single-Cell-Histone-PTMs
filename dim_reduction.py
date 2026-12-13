"""Linear and spectral dimensionality reduction: LSI (TF-IDF + SVD) and snapatac2 spectral embedding."""
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, message=".*__version__.*")

import muon
import numpy as np
from scipy.sparse.linalg import svds
from sklearn.utils.extmath import svd_flip

from config import DEPTH_CORR_THRESHOLD, N_LSI, N_SPECTRAL, SEED


def remove_comp_corr_with_depth(adata, threshold=DEPTH_CORR_THRESHOLD):
    """
    Remove the LSI components whose |correlation| with the sequencing depth exceeds `threshold`.
    The depth is the total read count of each cell. Kept indices and all correlations are stored in uns['lsi_info'].

    Parameters
    ----------
    adata : AnnData
        The AnnData object containing the LSI embeddings.
    threshold : float, optional
        The correlation threshold above which components are removed. Default is DEPTH_CORR_THRESHOLD.

    Returns
    -------
    None. The filtered LSI embeddings are stored in obsm['X_lsi'] (replacing the original embeddings),
    varm['LSI'] and uns['lsi']['stdev'] are restricted to the same kept components, and the information
    about kept components is stored in uns['lsi_info'].
    """
    depth = np.asarray(adata.X.sum(axis=1)).flatten()
    lsi = adata.obsm["X_lsi"]
    corr = np.array([abs(np.corrcoef(lsi[:, i], depth)[0, 1]) for i in range(lsi.shape[1])])
    corr = np.nan_to_num(corr)
    keep = np.where(corr <= threshold)[0]
    adata.obsm["X_lsi"] = lsi[:, keep]
    # keep the loadings and singular values consistent with the kept components
    adata.varm["LSI"] = adata.varm["LSI"][:, keep]
    adata.uns["lsi"]["stdev"] = adata.uns["lsi"]["stdev"][keep]
    adata.uns["lsi_info"] = dict(kept=keep.tolist(), depth_corr=corr.tolist(), depth_thr=threshold)


def LSI(adata, n_components=N_LSI, threshold=DEPTH_CORR_THRESHOLD, keep_tfidf=True, random_state=SEED):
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
    adata : AnnData
        The AnnData object for which to compute LSI (raw counts in X).
    n_components : int, optional
        Number of LSI components to compute. Default is N_LSI.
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
    # TF-IDF transformation, stored in layers['tfidf'] (X keeps the raw counts)
    muon.atac.pp.tfidf(adata, to_layer="tfidf")
    tfidf = adata.layers["tfidf"]

    # truncated SVD, seeded
    n_components = min(n_components, adata.n_vars - 1)
    U, s, Vt = svds(tfidf, k=n_components, rng=random_state)
    order = np.argsort(s)[::-1]  # descending singular values
    U, s, Vt = U[:, order], s[order], Vt[order]
    U, Vt = svd_flip(U, Vt)  # deterministic sign of each component

    # store the embeddings and SVD information in the AnnData object
    adata.obsm["X_lsi"] = U
    adata.uns["lsi"] = {"stdev": s / np.sqrt(adata.n_obs - 1)}
    adata.varm["LSI"] = Vt.T
    if not keep_tfidf:
        del adata.layers["tfidf"]
    # remove components correlated with sequencing depth
    remove_comp_corr_with_depth(adata, threshold=threshold)


def spectral_embedding(adata, n_components=N_SPECTRAL, random_state=SEED, verbose=True):
    """
    Compute spectral embedding using SnapATAC2 and store
    the result directly in the AnnData object.

    The first eigenvector of the normalized graph Laplacian is trivial
    (eigenvalue 1): it only encodes the degree of each cell in the similarity
    graph, i.e. mostly its sequencing depth (|r| ~ 0.88 here). It is removed,
    like the depth component of the LSI.

    Note: X is converted in place to float64 CSR (see embeddings.add_spectral,
    which works on a copy).

    Parameters
    ----------
    adata : AnnData
        Preprocessed count matrix (cells x genomic bins).
    n_components : int, optional
        Number of non-trivial spectral dimensions. snapatac2 may return slightly
        fewer: it drops the (numerically) negative eigenvalues. Default is N_SPECTRAL.
    random_state : int, optional
        Random seed for reproducibility. Default is SEED.
    verbose : bool, optional
        If True, prints the shape of the embedding. Default is True.

    Returns
    -------
    None. The embedding is stored in obsm["X_spectral"] and its eigenvalues in
    uns["spectral_eigenvalue"].
    """
    import snapatac2 as snap  # imported here: snapatac2 has no Windows build

    # Convert sparse matrix to CSR format with float64 values
    adata.X = adata.X.tocsr().astype(np.float64)

    # Clean sparse matrix
    adata.X.eliminate_zeros()
    adata.X.sort_indices()

    # compute the spectral embedding
    snap.tl.spectral(
        adata,
        n_comps=n_components + 1,  # + 1 for the trivial eigenvector removed below
        features=None,
        random_state=random_state,
        sample_size=None,
        distance_metric="cosine",
        weighted_by_sd=True,
        feature_weights=None,
        inplace=True,
    )

    # Remove the trivial eigenvector (eigenvalue 1, sorted first by snapatac2)
    eigenvalues = np.asarray(adata.uns["spectral_eigenvalue"])
    if np.isclose(eigenvalues[0], 1.0, atol=1e-3):
        adata.obsm["X_spectral"] = adata.obsm["X_spectral"][:, 1:]
        adata.uns["spectral_eigenvalue"] = eigenvalues[1:]

    if verbose:
        print(f"Spectral embedding shape: {adata.obsm['X_spectral'].shape}")
