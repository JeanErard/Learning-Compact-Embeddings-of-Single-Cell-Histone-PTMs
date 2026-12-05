"""Project-wide settings, gathered in one place so that every result can be
reproduced and every choice is documented (they are cited in the report).

Changing BIN_FACTOR or MIN_CELLS changes the bins: the saved VAEs in
scvi_models/ then no longer match the data and must be retrained.
"""
from pathlib import Path

# ===== Paths (relative to the project root, wherever the code is run from) =====
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"            # metadata.csv, cells.txt, <mark>/counts.npz, <mark>/bins.npz
MODELS_DIR = ROOT / "scvi_models"   # trained VAEs, scvi_models/<mark>/X_<model>/model.pt
RESULTS_DIR = ROOT / "results"      # CSV tables (all scores)
FIGURES_DIR = ROOT / "figures"      # PNG figures of the report

# Output folders are created up front, so that no notebook fails on a fresh clone
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# ===== Data =====
MARKS = ("H3K27ac", "H3K27me3")     # the two histone marks, always analysed separately

# ===== Randomness =====
# One seed for everything: SVD of the LSI, spectral eigensolver, VAE
# initialisation and train/validation split, cross-validation folds,
# classifiers, KMeans, Leiden and UMAP.
SEED = 0

# ===== Labels =====
# 18 classes: the rare neuron subtypes EXC1-4 and INH1-4 are merged into EXC
# and INH (see labels.py). Used for classification and clustering scores.
LABEL_KEY = "cell_type_grouped"

# ===== Preprocessing (shared by every embedding) =====
# 500 bp bins are summed by groups of BIN_FACTOR consecutive bins (50 kb):
# at 500 bp the matrix is extremely sparse; larger bins pool the reads of a
# whole regulatory domain. Bins non-zero in fewer than MIN_CELLS cells (~1 % of
# the 4 805 cells) carry almost no information and are removed.
# Both values come from the exploration in data_and_preprocessing.ipynb (grid
# over bin factor, prevalence threshold and number of LSI components).
BIN_FACTOR = 100
MIN_CELLS = 50

# ===== Embedding sizes =====
# LSI: N_LSI SVD components are computed, then the components whose absolute
# correlation with the sequencing depth exceeds DEPTH_CORR_THRESHOLD are removed
# (in practice only the first one, |r| ~ 0.93), leaving 49 dimensions.
N_LSI = 50
DEPTH_CORR_THRESHOLD = 0.75

# Spectral embedding (snapatac2): N_SPECTRAL non-trivial eigenvectors; the
# trivial first eigenvector (eigenvalue 1, it only encodes the cell degree,
# i.e. the depth) is removed.
N_SPECTRAL = 50

# VAEs (PeakVI, PoissonVI): size of the latent space. Smaller than the LSI on
# purpose (a compact embedding); LSI and spectral are also evaluated cut to
# N_LATENT dimensions for a comparison at equal size.
N_LATENT = 20

# ===== Supervised evaluation (nested cross-validation) =====
N_FOLDS = 5        # outer folds: test score, identical for every embedding
N_INNER_FOLDS = 3  # inner folds: hyperparameter search on the training part only
