import numpy as np
import pandas as pd
from clustering import cluster
from dim_reduction import LSI
from metrics import embedding_quality, clust_score
from preprocessing import increase_bin_size, prevalence_filtering
from labels import group_cell_types
import matplotlib.pyplot as plt
from clustering import umap_visualisation

CLUST_ALGO = ('kmeans', 'leiden')

def as_list(x) :
    if x is None:
        return[None]
    return list(x) if isinstance(x, (list, tuple, np.ndarray)) else [x]

def table_quantify(anndatas, filt_prev=None, inc_bin=None, embedding=None, params=None, rep_keys=None, n_neighbors=15, metric='euclidean', resolution=1.0, match_k=True, seed=0, true_key='cell_type', verbose=True, out_path=None) :
    """Complete table to evaluate the power of embedding (with variable dataset, inc_bin, filt_prev, methods)"""
    embedding = embedding or {'LSI' : LSI}
    params = params or {}
    rep_keys = rep_keys or {}
    if not isinstance(anndatas, dict):
        anndatas = {a.uns.get('name', f'ad{i}') : a for i,a in enumerate(anndatas)}
    
    rows = []
    for name, data in anndatas.items() :
        if true_key == 'cell_type_grouped' :
            group_cell_types(data)
        for inc_b in as_list(inc_bin) :
            binned_data = increase_bin_size(data, inc_b) if inc_b else data
            for filt_p in as_list(filt_prev) :
                filt_data = prevalence_filtering(binned_data, min_cells=filt_p, verbose=False) if filt_p else binned_data
                
                #compute for each desired embedding method 
                for method, func in embedding.items() :
                    x = filt_data.copy() #each method start from clean data
                    param = params.get(method, {})
                    func(x, **param)
                    rep = rep_keys.get(method, 'X_lsi' if method.startswith('LSI') else f'X_{method.split("_", 1)[0].lower()}')
                    res = cluster(x, rep=rep, n_neighbors=n_neighbors, metric=metric, resolution=resolution, match_k=match_k, seed=seed, true_key=true_key)
                    
                    row = {'dataset' : name, 'inc_bin' : inc_b, 'filt_prev' : filt_p, 'method' : method, 'n_cells' : x.n_obs, 'n_features' : x.n_vars, 'n_types' : x.obs[true_key].nunique(), 'leiden_res' : res['resolution'], 'seed' : seed, **{f'p_{name_par}': value_par for name_par,value_par in param.items()}, **embedding_quality(x, rep, true_key)}

                    for algo in CLUST_ALGO :
                        scores = clust_score(x, res[algo], rep, true_key)
                        row.update({f'{name_score}_{algo}' : value_score for name_score,value_score in scores.items()})
                    rows.append(row)
    #store all the result in a DataFrame
    df_result = pd.DataFrame(rows)
    if out_path :
        df_result.to_csv(out_path, index=False)
    return df_result

def format_table(df, index=('dataset', 'filt_prev', 'inc_bin', 'method')) :
    """More readable table, by masqued repetitive value"""
    d = df.copy()
    d['filt_prev'] = d['filt_prev'].map(lambda x: 'none' if pd.isna(x) else f'{int(x)}')
    d['inc_bin'] = d['inc_bin'].map(lambda x: 'none' if pd.isna(x) else f'{int(x)}')
    return d.set_index(list(index))

def optim_LSI(anndatas, n_comp_list, filt_prev=None, inc_bin=None, seeds=0, true_key='cell_type') :
    """Find optim parameters (n_components) for LSI embedding (also possible to optim preprocessing)"""
    if not isinstance(anndatas, dict):
        anndatas = {a.uns.get('name', f'ad{i}') : a for i,a in enumerate(anndatas)}
    
    rows, n_max = [], max(n_comp_list)
    for name, d in anndatas.items() :
        data = d.copy()
        if true_key == 'cell_type_grouped' :
            group_cell_types(data)
        for inc_b in as_list(inc_bin) :
            binned_data = increase_bin_size(data, inc_b) if inc_b else data
            for filt_p in as_list(filt_prev) :
                filt_data = prevalence_filtering(binned_data, min_cells=filt_p, verbose=False) if filt_p else binned_data.copy()
                LSI(filt_data, n_components=n_max)
                latent = filt_data.obsm['X_lsi']

                for n_comp in n_comp_list :
                    filt_data.obsm['X_lsi_n'] = latent[:,:n_comp]
                    for seed in seeds :
                        res = cluster(filt_data, rep='X_lsi_n', match_k=True, seed=seed, true_key=true_key)
                        row = {'dataset' : name, 'inc_bin' : inc_b, 'filt_prev' : filt_p, 'n_components' : n_comp, 'seed' : seed, 'n_features' : filt_data.n_vars,  **embedding_quality(filt_data, 'X_lsi_n', true_key)}
                        
                        for algo in CLUST_ALGO :
                            scores = clust_score(filt_data, res[algo], 'X_lsi_n', true_key)
                            row.update({f'{name_score}_{algo}' : value_score for name_score,value_score in scores.items()})
                        rows.append(row)
    return pd.DataFrame(rows)

SCORES = ('ASW_types', 'ARI_kmeans', 'NMI_kmeans', 'ASW_kmeans', 'ARI_leiden', 'NMI_leiden', 'ASW_leiden')

def plot_best_umaps(df, anndatas, embedding, rep_keys=None, true_key='cell_type', show_leiden=True, show_kmeans=True) :
    """Plot (umap) of the best combination (one per method per dataset)"""
    rep_keys = rep_keys or {}
    colors = [true_key] + (['kmeans'] if show_kmeans else []) + (['leiden'] if show_leiden else [])
    
    param = {}
    for data, sub in df.groupby('dataset', sort=False) :
        
        for i, (_,infos) in enumerate(sub.iterrows()) :
            method, inc_b, filt_p = infos['method'], infos['inc_bin'], infos['filt_prev']
            m = (df['dataset'] == data) & (df['method'] == method) & (df['filt_prev'] == filt_p) & (df['inc_bin'] == inc_b)
            row = df[m].iloc[0] #if multiple seeds
            seed = int(row['seed'])
            param_method = {}
            for col, v in row.items() :
                if col.startwith('p_') :
                    param_method[col[2:]] = int(v)
            
            if (method, inc_b, filt_p) not in param :
                anndata = anndata[data]
                anndata = increase_bin_size(anndata, inc_b)
                param[(data, inc_b, filt_p)] = prevalence_filtering(anndata, min_cells=filt_p, verbose=False)
                
            a = param[(data, inc_b, filt_p)].copy()
            
            embedding[method](a, **param_method)
            rep = rep_keys.get(method, f'X_{method.lower()}')
            keys = cluster(a, rep=rep, resolution=float(['leiden_resolution']), match_k=False, seed=seed, true_key=true_key)
            print(f'{data} | {method} | bin={inc_b} prev={filt_p}')
            umap_visualisation(a, colors, rep=rep, neighbors_key=keys['nn_key'], seed=seed)
            
            