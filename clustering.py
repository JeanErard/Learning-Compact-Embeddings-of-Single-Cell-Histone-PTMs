"""Unsupervised clustering of an embedding (KMeans, Leiden) and UMAP visualisation."""
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import KMeans

from config import LABEL_KEY, SEED


def compute_neighbors(anndata, rep='X_lsi', n_neighbors=15, metric='euclidean', seed=SEED, key=None) :
    """kNN graph of obsm[rep] (scanpy), stored under uns[key]; returns key (default f'nn_{rep}')."""
    key = key or f'nn_{rep}'
    sc.pp.neighbors(anndata, use_rep=rep, n_neighbors=n_neighbors, metric=metric, key_added=key, random_state=seed)
    return key


def run_kmeans(anndata, rep='X_lsi', k=None, key='kmeans', seed=SEED, label_key=LABEL_KEY, n_init=20) :
    """KMeans on obsm[rep] with k clusters (default: number of annotated types); labels in obs[key]."""
    if k is None :
        k = anndata.obs[label_key].nunique()
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(anndata.obsm[rep])
    anndata.obs[key] = pd.Categorical(km.labels_.astype(str))
    return key


def run_leiden(anndata, neighbors_key, resolution=1.0, key='leiden', seed=SEED) :
    """Leiden clustering of the kNN graph `neighbors_key`; labels in obs[key]."""
    sc.tl.leiden(anndata, resolution=resolution, key_added=key, neighbors_key=neighbors_key, flavor='igraph', n_iterations=2, directed=False, random_state=seed)
    return key


def leiden_match_k(anndata, k, neighbors_key, seed=SEED, min_res=0.05, max_res=2, max_iter=15) :
    """Bisection on the Leiden resolution so that the number of clusters equals k.

    Returns the resolution whose number of clusters is closest to k.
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
    """KMeans and/or Leiden on obsm[rep]; labels in obs[prefix + 'kmeans'] / obs[prefix + 'leiden'].

    k defaults to the number of annotated types (obs[label_key]). With
    match_k=True, the Leiden resolution is tuned so that Leiden also finds k
    clusters (leiden_match_k), which makes KMeans and Leiden comparable.
    Returns {'kmeans': key, 'leiden': key, 'nn_key': kNN graph key, 'resolution': float}.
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
    """UMAP of obsm[rep] from its kNN graph (computed if missing); returns the (n_cells, 2) array.

    The coordinates are also stored in obsm[f'X_umap_{rep}'].
    """
    nn_key = neighbors_key or f'nn_{rep}'
    if nn_key not in anndata.uns :
        compute_neighbors(anndata, rep=rep, seed=seed, key=nn_key)
    sc.tl.umap(anndata, neighbors_key=nn_key, random_state=seed)
    anndata.obsm[f'X_umap_{rep}'] = anndata.obsm['X_umap']
    return anndata.obsm[f'X_umap_{rep}']
