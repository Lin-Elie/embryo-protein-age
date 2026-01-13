import os
import gzip
import gc

import pandas as pd
from scipy.io import mmread
from scipy import sparse

DATA_DIR = "/mnt/d/M2/projet_long/data/e8_p0/"
OUT_DIR  = "/mnt/d/M2/projet_long/data/e8_p0/sous-tables/"
RUN_ID   = "run_29"

# Charger gene_annotation

gene_path = DATA_DIR + "GSE228590_gene_annotation.csv.gz"
gene_annot = pd.read_csv(gene_path)

gene_id_col   = "gene_ID"
gene_name_col = "gene_short_name"
gene_type_col = "gene_type"

gene_annot[gene_id_col] = gene_annot[gene_id_col].astype(str)
gene_annot[gene_name_col] = gene_annot[gene_name_col].astype(str)
gene_annot[gene_type_col] = gene_annot[gene_type_col].astype(str)

# Charger cell_annotation du run

cell_path = DATA_DIR + f"GSE228590_cell_annotation.{RUN_ID}.csv.gz"
cell_annot = pd.read_csv(cell_path)

cell_id_col = "cell_id"
day_col = "day"

cell_annot[cell_id_col] = cell_annot[cell_id_col].astype(str)
cell_annot[day_col] = cell_annot[day_col].astype(str)

# Charger la matrice mtx du run

mtx_path = DATA_DIR + f"GSE228590_gene_count.{RUN_ID}.mtx.gz"

with gzip.open(mtx_path, "rb") as f:
    mtx = mmread(f)

# conversion en CSR
mtx = mtx.tocsr()
mtx.sum_duplicates()

print("mtx shape:", mtx.shape)
print("gene_annot:", gene_annot.shape, "| cell_annot:", cell_annot.shape)

# Alignement anti-mismatch (trim simple)

n_genes = min(mtx.shape[0], len(gene_annot))
if mtx.shape[0] != len(gene_annot):
    print(f"mismatch genes: mtx={mtx.shape[0]} vs annot={len(gene_annot)} -> trim à {n_genes}")
mtx = mtx[:n_genes, :]
gene_annot = gene_annot.iloc[:n_genes].copy()

n_cells = min(mtx.shape[1], len(cell_annot))
if mtx.shape[1] != len(cell_annot):
    print(f"mismatch cells: mtx={mtx.shape[1]} vs annot={len(cell_annot)} -> trim à {n_cells}")
mtx = mtx[:, :n_cells]
cell_annot = cell_annot.iloc[:n_cells].copy()

print("after trim:", mtx.shape)

# Filtrer par protein_coding

gene_mask_pc = (gene_annot[gene_type_col].values == "protein_coding")
mtx_pc = mtx[gene_mask_pc, :]

print("protein_coding genes:", gene_mask_pc.sum())
print("mtx_pc shape:", mtx_pc.shape)

# Renommer gènes et cellules

gene_labels = gene_annot[gene_name_col].values + "_" + gene_annot[gene_id_col].values
gene_labels_pc = gene_labels[gene_mask_pc]

cell_names = cell_annot[day_col].values + "_" + cell_annot[cell_id_col].values
cell_names = cell_names + "_" + RUN_ID

# Sauvegarde

npz_out = OUT_DIR + f"{RUN_ID}.X_pc.npz"
sparse.save_npz(npz_out, mtx_pc, compressed=True)

cell_out = OUT_DIR + f"{RUN_ID}.cells.csv.gz"
cell_meta = cell_annot[[cell_id_col, day_col]].copy()
cell_meta["run_id"] = RUN_ID
cell_meta["cell_name"] = cell_names
cell_meta.to_csv(cell_out, index=False, compression="gzip")

genes_out = OUT_DIR + f"{RUN_ID}.genes_pc.csv.gz"
genes_pc = gene_annot.loc[gene_mask_pc, [gene_id_col, gene_name_col, gene_type_col]].copy()
genes_pc["gene_name"] = gene_labels_pc
genes_pc.to_csv(genes_out, index=False, compression="gzip")

print("\n saved:")
print(" -", npz_out)
print(" -", cell_out)
print(" -", genes_out)

# nettoyage RAM
del mtx, mtx_pc
gc.collect()