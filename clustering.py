"""Unsupervised clustering of an embedding (KMeans, Leiden) and UMAP visualisation."""
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import KMeans

from config import LABEL_KEY, SEED


def compute_neighbors(anndata, rep='X_lsi', n_neighbors=15, metric='euclidean', seed=SEED, key=None) :
    """
    kNN graph of obsm[rep] (scanpy), stored under uns[key].
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding to compute neighbors graph for.
    rep : string, optional
        The key of the embedding in obsm to use for computing the neighbors graph. Default is 'X_lsi'.
    n_neighbors : int, optional
        The number of neighbors to use for constructing the kNN graph. Default is 15.
    metric : string, optional
        The distance metric to use for computing the kNN graph. Default is 'euclidean'.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    key : string, optional
        The key under which to store the neighbors graph in adata.uns. If None, defaults to 'nn_' + rep.
            
    Returns
    -------
    string
        The key of the stored neighbors graph (adata.uns[key]).
    """
    key = key or f'nn_{rep}'
    sc.pp.neighbors(anndata, use_rep=rep, n_neighbors=n_neighbors, metric=metric, key_added=key, random_state=seed)
    return key


def run_kmeans(anndata, rep='X_lsi', k=None, key='kmeans', seed=SEED, label_key=LABEL_KEY, n_init=20) :
    """
    KMeans on obsm[rep] with k clusters (default: number of annotated types); labels in obs[key].
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding to compute KMeans for.
    rep : string, optional
        The key of the embedding in obsm to use for computing the KMeans clustering. Default is 'X_lsi'.
    k : int, optional
        The number of clusters to use for KMeans. If None, defaults to the number of unique values in obs[label_key].
    key : string, optional
        The key under which to store the KMeans labels in adata.obs. Default is 'kmeans'.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    label_key : string, optional
        The key in adata.obs to use for dtermining the default number of clusters (if k is None). Default is LABEL_KEY.
    n_init : int, optional
        Number of time the KMeans algorithm will be run with different centroid seeds to avoid local minima. Default is 20.

    Returns
    -------
    string
        The key of the stored KMeans labels (adata.obs[key]).
    """
    if k is None :
        k = anndata.obs[label_key].nunique()
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(anndata.obsm[rep])
    anndata.obs[key] = pd.Categorical(km.labels_.astype(str))
    return key


def run_leiden(anndata, neighbors_key, resolution=1.0, key='leiden', seed=SEED) :
    """
    Leiden clustering of the kNN graph `neighbors_key`; labels in obs[key].
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding to compute Leiden for.
    neighbors_key : string
        The key of the kNN graph in adata.uns to use for computing the Leiden clustering.
    resolution : float, optional
        The resolution parameter for the Leiden algorithm. Higher values lead to more clusters. Default is 1.0.
    key : string, optional
        The key under which to store the Leiden labels in adata.obs. Default is 'leiden'.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    
    Returns
    -------
    string
        The key of the stored Leiden labels (adata.obs[key]).
    """
    sc.tl.leiden(anndata, resolution=resolution, key_added=key, neighbors_key=neighbors_key, flavor='igraph', n_iterations=2, directed=False, random_state=seed)
    return key


def leiden_match_k(anndata, k, neighbors_key, seed=SEED, min_res=0.05, max_res=2, max_iter=15) :
    """
    Bisection on the Leiden resolution so that the number of clusters equals k (number of cell types studied).

    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding to compute the best resolution for Leiden clustering.
    k : int
        The target number of clusters to match with the Leiden clustering.
    neighbors_key : string
        The key of the kNN graph in adata.uns to use for computing the Leiden clustering.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    min_res : float, optional
        The minimum resolution value to consider for the bisection search. Default is 0.05.
    max_res : float, optional
        The maximum resolution value to consider for the bisection search. Default is 2.
    max_iter : int, optional
        The maximum number of iterations for the bisection search. Default is 15. 

    Returns
    -------
    float
        The resolution value whose number of clusters is closest to k.
    """
    best_res, best_gap = None, np.inf
    for _ in range(max_iter) :
        mid_value = (min_res + max_res) / 2
        run_leiden(anndata, neighbors_key, resolution=mid_value, key='leiden_test_res', seed=seed)
        n_clust = anndata.obs['leiden_test_res'].nunique()
        if abs(n_clust - k) < best_gap :
            best_res, best_gap = mid_value, abs(n_clust - k)
        if n_clust == k :
            break
        #too few clusters -> increase the resolution, too many -> decrease it
        min_res, max_res = (mid_value, max_res) if n_clust < k else (min_res, mid_value)
    del anndata.obs['leiden_test_res']
    return best_res


def cluster(anndata, rep='X_lsi', k=None, kmeans=True, leiden=True, n_neighbors=15, metric='euclidean', resolution=1.0, match_k=False, seed=SEED, prefix=None, label_key=LABEL_KEY) :
    """
    KMeans and/or Leiden on obsm[rep]; labels in obs[prefix + 'kmeans'] / obs[prefix + 'leiden'].
    k defaults to the number of annotated types (obs[label_key]). With
    match_k=True, the Leiden resolution is tuned so that Leiden also finds k
    clusters (leiden_match_k), which makes KMeans and Leiden comparable.
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding to compute the desired clustering method (KMeans and/or Leiden).
    rep : string, optional
        The key of the embedding in obsm to use for computing the clustering. Default is 'X_lsi'.
    k : int, optional
        The desirednumber of clusters. If None, defaults to the number of unique values in obs[label_key].
    kmeans : bool, optional
        If True, KMeans clustering is performed. Default is True.
    leiden : bool, optional
        If True, Leiden clustering is performed. Default is True.
    n_neighbors : int, optional
        The number of neighbors to use for constructing the kNN graph (for Leiden and UMAP). Default is 15.
    metric : string, optional
        The distance metric to use for computing the kNN graph (for Leiden and UMAP). Default is 'euclidean'.
    resolution : float, optional
        The resolution parameter for the Leiden algorithm. Higher values lead to more clusters. Default is 1.0.
    match_k : bool, optional
        If True, the Leiden resolution is tuned (bisection search) so that the number of clusters equals k. Default is False.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
    prefix : string, optional
        Prefix for the keys of the stored labels in adata.obs. If None, defaults to rep + '_'.
    label_key : string, optional
        The key in adata.obs to asses the number of clusters (if k is None), corresponding to cell types. Default is LABEL_KEY.
    
    Returns
    -------
    dict
        A dictionary containing the keys for the clustering results ('kmeans', 'leiden', 'nn_key', 'resolution').
    """
    if k is None :
        k = anndata.obs[label_key].nunique()
    if prefix is None :
        prefix = f'{rep}_'
    out_keys = {}
    if kmeans :
        out_keys['kmeans'] = run_kmeans(anndata, rep=rep, k=k, key=prefix + 'kmeans', seed=seed, label_key=label_key)
    if leiden :
        nn_key = compute_neighbors(anndata, rep=rep, n_neighbors=n_neighbors, metric=metric, seed=seed)
        if match_k :
            resolution = leiden_match_k(anndata, k, nn_key, seed=seed)
        out_keys['leiden'] = run_leiden(anndata, nn_key, resolution=resolution, key=prefix + 'leiden', seed=seed)
        out_keys['nn_key'] = nn_key
        out_keys['resolution'] = float(resolution)
    return out_keys


def compute_umap(anndata, rep='X_lsi', neighbors_key=None, seed=SEED) :
    """
    UMAP of obsm[rep] from its kNN graph (computed if missing).
    
    Parameters
    ----------
    anndata : AnnData
        The AnnData object containing the embedding (and clustering labels) to compute UMAP for.
    rep : string, optional
        The key of the embedding in obsm to use for computing the kNN graph if missing. Default is 'X_lsi'.
    neighbors_key : string
        The key of the kNN graph in adata.uns to use for computing the UMAP.
    seed : int, optional
        Random seed for reproducibility. Default is SEED.
        
    Returns
    -------
    numpy.ndarray
        The (n_cells, 2) array of UMAP coordinates.
        The coordinates are also stored in obsm[f'X_umap_{rep}'].
    """
    nn_key = neighbors_key or f'nn_{rep}'
    if nn_key not in anndata.uns :
        compute_neighbors(anndata, rep=rep, seed=seed, key=nn_key)
    sc.tl.umap(anndata, neighbors_key=nn_key, random_state=seed)
    anndata.obsm[f'X_umap_{rep}'] = anndata.obsm['X_umap']
    return anndata.obsm[f'X_umap_{rep}']
