import os
import pandas as pd
import numpy as np
from scipy import sparse

# Chemin
DATA_CLEAN = "/mnt/d/M2/projet_long/data/Clean_data/"
OUT_DIR = "/mnt/d/M2/projet_long/data/"

# Exploration et nettoyages des tables via le script "exploration_donnees.py"
# Chargement des datas
df_e0 = pd.read_csv(DATA_CLEAN + "tableE0_E2.5_clean.tsv.gz", sep = "\t", index_col = 0)
df_e3_5 = pd.read_csv(DATA_CLEAN + "tableE3.5_E6.75_clean.tsv.gz", sep = "\t", index_col = 0)

mtx_e8 = sparse.load_npz(DATA_CLEAN + "tableE8_run29_clean.X.npz").tocsr()
cells_e8 = pd.read_csv(DATA_CLEAN + "tableE8_run29_clean.cells.csv.gz")
genes_e8_df = pd.read_csv(DATA_CLEAN + "tableE8_run29_clean.genes.csv.gz")

print("Loaded:")
print("E0 :", df_e0.shape)
print("E35:", df_e3_5.shape)
print("E8 :", mtx_e8.shape, "| cells:", cells_e8.shape, "| genes:", genes_e8_df.shape)

# Fusion et normalisation
## Vérification format de la colonne gene_symbol
print("E0 gene_symbol :")
print(df_e0.index[:10].tolist())

print("\nE3.5 gene_symbol :")
print(df_e3_5.index[:10].tolist())

print("\nE8 gene_symbol :")
print(genes_e8_df["gene_symbol"].head(10).tolist())

## Fusion des tables
### Listes des gènes
genes_e0 = pd.Index(df_e0.index.astype(str))
genes_e35 = pd.Index(df_e3_5.index.astype(str))
genes_e8 = pd.Index(genes_e8_df["gene_symbol"].astype(str))

### Intersection
common = sorted(list(set(genes_e0) & set(genes_e35) & set(genes_e8)))
print("Nb gènes communs:", len(common))
if len(common) == 0:
    raise RuntimeError("Intersection vide : aucun gène commun.")

### Alignement des lignes
idx_e0 = genes_e0.get_indexer(common)
idx_e35 = genes_e35.get_indexer(common)
idx_e8 = genes_e8.get_indexer(common)

matrix_e0 = sparse.csr_matrix(df_e0.values)[idx_e0, :]
matrix_e35 = sparse.csr_matrix(df_e3_5.values)[idx_e35, :]
matrix_e8_aligned = mtx_e8.tocsr()[idx_e8, :]

print("Shapes alignées:")
print("E0 :", matrix_e0.shape)
print("E35:", matrix_e35.shape)
print("E8 :", matrix_e8_aligned.shape)

### Concaténation
matrice_final = sparse.hstack(
    [matrix_e0.tocsc(), matrix_e35.tocsc(), matrix_e8_aligned.tocsc()],
    format="csc"
)
print("Matrice finale:", matrice_final.shape)

### Métadonnées
cells_e0 = pd.read_csv(DATA_CLEAN + "tableE0_E2.5_clean.cells.csv.gz")
cells_e35 = pd.read_csv(DATA_CLEAN + "tableE3.5_E6.75_clean.cells.csv.gz")

cells_e8_out = cells_e8.copy()
if "dataset" not in cells_e8_out.columns:
    cells_e8_out["dataset"] = "E8_P0_run29"

assert list(cells_e0["cell_name"]) == list(df_e0.columns)
assert list(cells_e35["cell_name"]) == list(df_e3_5.columns)

cells_all = pd.concat([cells_e0, cells_e35, cells_e8_out], ignore_index=True)

gene_symbol_to_id = (
    genes_e8_df.set_index("gene_symbol")["gene_ID"]
)

genes_all = pd.DataFrame({
    "gene_symbol": common,
    "gene_ID": [gene_symbol_to_id.get(g, np.nan) for g in common]
})

assert matrice_final.shape[0] == genes_all.shape[0]
assert matrice_final.shape[1] == cells_all.shape[0]

# Sauvegarde

out_matrice = OUT_DIR + "fusion_table_finale.npz"
out_genes = OUT_DIR + "fusion_table_finale.genes.csv.gz"
out_cells = OUT_DIR + "fusion_table_finale.cells.csv.gz"

sparse.save_npz(out_matrice, matrice_final, compressed=True)
genes_all.to_csv(out_genes, index=False, compression="gzip")
cells_all.to_csv(out_cells, index=False, compression="gzip")

print("\nSAuvegarde fini :")
print(" -", out_matrice)
print(" -", out_genes)
print(" -", out_cells)