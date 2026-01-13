import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# Chargement des fichiers
DATA = "/mnt/d/M2/projet_long/data/"

table = sparse.load_npz(DATA + "fusion_table_finale.npz").tocsr()
cells = pd.read_csv(DATA + "fusion_table_finale.cells.csv.gz")

# Normalisation
table_norm = normalize(table, norm="l1", axis=0) * 1e4
table_log = table_norm.copy()
table_log.data = np.log1p(table_log.data)

# ACP
pca = PCA(n_components=30, random_state=0)
table_pca = pca.fit_transform(table_log.T)   # transpose: (cells, genes)

## Plot PC1-PC2
cells_pca = cells.copy()
cells_pca["PC1"] = table_pca[:, 0]
cells_pca["PC2"] = table_pca[:, 1]

plt.figure(figsize=(8, 6))
for d in sorted(cells_pca["dataset"].unique()):
    mask = cells_pca["dataset"] == d
    plt.scatter(
        cells_pca.loc[mask, "PC1"],
        cells_pca.loc[mask, "PC2"],
        s=4,
        alpha=0.5,
        label=d
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA of embryonic cells")
plt.legend(markerscale=3, fontsize=8)
plt.tight_layout()
plt.show()

print(cells_pca["dataset"].value_counts())

# t-SNE
## Sous-échantillonage
np.random.seed(0)
N_E8  = 1000

idx_e8  = cells[cells["dataset"] == "E8_P0_run29"].sample(n=N_E8, random_state=0).index
idx_e35 = cells[cells["dataset"] == "E3.5_E6.75"].index
idx_e0  = cells[cells["dataset"] == "E0_E2.5"].index

idx = np.concatenate([idx_e8, idx_e35, idx_e0])

table_pca_sub = table_pca[idx]
cells_sub = cells.loc[idx].copy()

print("Cells utilisés pour t-SNE:")
print(cells_sub["dataset"].value_counts())

## t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    learning_rate="auto",
    random_state=0
)

X_tsne = tsne.fit_transform(table_pca_sub)

## Plot
plt.figure(figsize=(9, 7))

for d in sorted(cells_sub["dataset"].unique()):
    mask = cells_sub["dataset"] == d
    plt.scatter(
        X_tsne[mask, 0],
        X_tsne[mask, 1],
        s=8,
        alpha=0.7,
        label=d
    )

plt.title("t-SNE of embryonic cells")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(markerscale=2, fontsize=9)
plt.tight_layout()
plt.show()

## t-SNE avec E0 = 17, E3.5 = 50, E8 = 300
idx_e35 = cells[cells["dataset"]=="E3.5_E6.75"].sample(n=50, random_state=0).index
idx_e8  = cells[cells["dataset"]=="E8_P0_run29"].sample(n=300, random_state=0).index

idx = np.concatenate([idx_e0, idx_e35, idx_e8])

table_pca_sub = table_pca[idx]
cells_sub = cells.loc[idx].copy()

tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    learning_rate="auto",
    random_state=0
)
X_tsne = tsne.fit_transform(table_pca_sub)

plt.figure(figsize=(8, 7))
for d in sorted(cells_sub["dataset"].unique()):
    m = cells_sub["dataset"] == d
    plt.scatter(
        X_tsne[m, 0], X_tsne[m, 1],
        s=20 if d != "E0_E2.5" else 50,  # E0 plus visible
        alpha=0.7,
        label=d
    )

plt.title("t-SNE of embryonic cells (E0=17, E3.5=50, E8=300)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend()
plt.tight_layout()
plt.show()

# t-SNE par day
keep = cells_sub["day"].notna().values
cells_sub = cells_sub.loc[keep].copy()
X_tsne = X_tsne[keep, :]

cells_sub["day"] = cells_sub["day"].astype(str)

plt.figure(figsize=(9, 7))
order_days = [
    "E0", "E1", "E1.5", "E2", "E2.5",
    "E3.5", "E4.5", "E5.5", "E6.5", "E6.75",
    "E8.5", "E8.75", "E9.0", "E9.25"
]

DAY_COLORS = {
    "E0": "#96050a",
    "E1": "#be5050",
    "E1.5": "#c94f8a",
    "E2.5": "#fb7edc",
    "E3.5": "#4a0e87",
    "E4.5": "#9627b2",
    "E5.5": "#b37dd3",
    "E6.5": "#d6b0fc",
    "E6.75": "#4796db",
    "E8.5": "#528a12",
    "E8.75": "#4cdc51",
    "E9.0": "#c7ea5e",
    "E9.25": "#e8f000"
}

days_present = list(cells_sub["day"].unique())
days_plot = [d for d in order_days if d in days_present] + sorted([d for d in days_present if d not in order_days])

for d in days_plot:
    m = cells_sub["day"] == d
    plt.scatter(
        X_tsne[m, 0],
        X_tsne[m, 1],
        s=10,
        color=DAY_COLORS.get(d, "grey"),
        label=d
    )

plt.title("t-SNE of embryonic cells colored by embryonic stage")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(markerscale=2, fontsize=8, ncol=2)
plt.tight_layout()
plt.show()