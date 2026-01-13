from scipy import sparse
import pandas as pd
import os
import numpy as np
import re

# Variables chemin
DATA = "/mnt/d/M2/projet_long/data/"
DATA_E8 = "/mnt/d/M2/projet_long/data/e8_p0/sous-tables/"
OUT_CLEAN = "/mnt/d/M2/projet_long/data/Clean_data/"

# Chargement des datas
df_e0 = pd.read_csv(DATA + "GSE44183_mouse_expression_mat.txt.gz", sep = "\t", index_col = 0)
df_e3_5 = pd.read_csv(DATA + "GSE100597_count_table_QC_filtered.txt.gz", sep = "\t", index_col = 0)

matrix_E8 = sparse.load_npz(DATA_E8 + "run_29.X_pc.npz")
cells_e8 = pd.read_csv(DATA_E8 + "run_29.cells.csv.gz")
genes_e8 = pd.read_csv(DATA_E8 + "run_29.genes_pc.csv.gz")

# Exploration des données
## Données E0 - E2.5
print("Exploration E0 - E2.5 début : \n", df_e0.head())
print("Exploration E0 - E2.5 fin: \n", df_e0.tail())
print("Dimensions de la table E0 - E2.5 : ", df_e0.shape)

## Données E3.5 - E6.5
print("Exploration E3.5 - E6.5 début : \n", df_e3_5.head())
print("Exploration E3.5 - E6.5 fin : \n", df_e3_5.head())
print("Dimensions de la table E3.5 - E6.5 : ", df_e3_5.shape)

## Données E8 - P0
print("E8: X shape =", matrix_E8.shape)
print("E8: cells =", cells_e8.shape)
print("E8: genes =", genes_e8.shape)
print("E8: days =", cells_e8["day"].value_counts().sort_index())
print("E8 genes head:\n", genes_e8.head())
print("E8 cells head:\n", cells_e8.head())
print(matrix_E8[:5, :5].toarray())

# Nettoyage des données
## Nettoyage E0
df_e0 = df_e0.loc[:, ~df_e0.columns.astype(str).str.contains("^Unnamed")].copy()
df_e0 = df_e0.fillna(0)
df_e0 = df_e0.apply(pd.to_numeric, errors="coerce").fillna(0)

### index = gene symbol, enlever espaces + doublons -> somme
df_e0.index = df_e0.index.astype(str).str.strip()
df_e0 = df_e0.groupby(df_e0.index, sort=False).sum()

### colonnes doublons -> somme
if df_e0.columns.duplicated().any():
    df_e0 = df_e0.groupby(df_e0.columns, axis=1, sort=False).sum()

### valeurs négatives -> 0
df_e0[df_e0 < 0] = 0

### enlever colonnes vides
df_e0 = df_e0.loc[:, df_e0.sum(axis=0) > 0]

print("Nom des colonnes de la table E0-E2.5 : ", df_e0.columns.tolist())

### Récupérer le stage embryonnaire
def extraction_stage_e0(cell_name):
    s = str(cell_name).strip()
    if s.startswith("m"):
        s = s[1:]
    mot = re.match(r"^(Oocyte|Pronucleus|\d+cell|Morula)", s)
    return mot.group(1) if mot else None

E0_STAGE_TO_DAY = {
    "Oocyte": "E0",
    "Pronucleus": "E0",
    "2cell": "E1",
    "4cell": "E1.5",
    "8cell": "E2",
    "Morula": "E2.5"
}

cells_e0 = pd.DataFrame({
    "cell_name": df_e0.columns.astype(str),
    "dataset": "E0_E2.5"
})

cells_e0["day"] = cells_e0["cell_name"].apply(extraction_stage_e0).map(E0_STAGE_TO_DAY)

### noms des colonnes uniques
df_e0.columns = ["E0__" + str(c) for c in df_e0.columns]
cells_e0["cell_name"] = "E0__" + cells_e0["cell_name"].astype(str)
print("E0 après nettoyage:", df_e0.head())

## Nettoyage E3.5 - E6.5
df_e3_5 = df_e3_5.fillna(0)
df_e3_5 = df_e3_5.apply(pd.to_numeric, errors="coerce").fillna(0)

### extraire gene_symbol depuis "Sox17_1_4490928" -> "Sox17"
gene_symbol = df_e3_5.index.to_series().astype(str).str.split("_").str[0].str.strip()
df_e3_5["gene_symbol"] = gene_symbol.values

### doublons symbol -> somme
df_e3_5 = df_e3_5.groupby("gene_symbol", sort=False).sum()

### colonnes doublons -> somme
if df_e3_5.columns.duplicated().any():
    df_e3_5 = df_e3_5.groupby(df_e3_5.columns, axis=1, sort=False).sum()

df_e3_5[df_e3_5 < 0] = 0
df_e3_5 = df_e3_5.loc[:, df_e3_5.sum(axis=0) > 0]

### Récupéré les stades embryonnaires

def extraction_stage_e3_5(cell_name: str):
    # cell_name exemple: "E3.5_P8_Cell2_embryo1_single"
    m = re.match(r"^(E\d+(?:\.\d+)?)", str(cell_name))
    return m.group(1) if m else None

cells_e3_5 = pd.DataFrame({
    "cell_name": df_e3_5.columns.astype(str),
    "dataset": "E3.5_E6.75"
})

cells_e3_5["day"] = cells_e3_5["cell_name"].apply(extraction_stage_e3_5)

### prefix colonnes
df_e3_5.columns = ["E35__" + str(c) for c in df_e3_5.columns]
cells_e3_5["cell_name"] = "E35__" + cells_e3_5["cell_name"].astype(str)

print("Dimension E3.5 nettoyé:", df_e3_5.shape)


## Nettoyage E8 (run_29) : doublons gene_short_name + cellules vides
matrix_E8 = matrix_E8.tocsr()

sym_e8 = genes_e8["gene_short_name"].astype(str).str.strip()

genes_e8["gene_ID"] = genes_e8["gene_ID"].astype(str)

geneid_map = (
    genes_e8.assign(gene_symbol=sym_e8)
    .groupby("gene_symbol")["gene_ID"]
    .first()
)

codes, uniq = pd.factorize(sym_e8, sort=False)
G = sparse.csr_matrix(
    (np.ones_like(codes, dtype=np.int8), (codes, np.arange(len(codes)))),
    shape=(len(uniq), len(codes))
)

matrix_E8 = G @ matrix_E8  # rows = gene_symbol unique
genes_e8_clean = pd.DataFrame({
    "gene_symbol": uniq.astype(str),
    "gene_ID": geneid_map.loc[uniq].values
})

### enlever cellules vides
keep = np.array(matrix_E8.sum(axis=0)).ravel() > 0
matrix_E8 = matrix_E8[:, keep]
cells_e8 = cells_e8.iloc[keep].copy()

### prefix cell_name (important pour fusion)
cells_e8["cell_name"] = "E8__" + cells_e8["cell_name"].astype(str)

print("Dimension E8 (clean):", matrix_E8.shape)
print("E8 unique gene_symbol:", genes_e8_clean.shape[0])

# Sauvegarder les tables nettoyées
out_e0 = OUT_CLEAN + "tableE0_E2.5_clean.tsv.gz"
out_e0_cells = OUT_CLEAN + "tableE0_E2.5_clean.cells.csv.gz"
df_e0.to_csv(out_e0, sep="\t", compression="gzip")
cells_e0.to_csv(out_e0_cells, index=False, compression="gzip")
print("saved:", out_e0)
print("saved:", out_e0_cells)

out_e35 = OUT_CLEAN + "tableE3.5_E6.75_clean.tsv.gz"
out_e35_cells = OUT_CLEAN + "tableE3.5_E6.75_clean.cells.csv.gz"
df_e3_5.to_csv(out_e35, sep="\t", compression="gzip")
cells_e3_5.to_csv(out_e35_cells, index=False, compression="gzip")
print("saved:", out_e35)
print("saved:", out_e35_cells)

out_e8_X = OUT_CLEAN + "tableE8_run29_clean.X.npz"
out_e8_cells = OUT_CLEAN + "tableE8_run29_clean.cells.csv.gz"
out_e8_genes = OUT_CLEAN + "tableE8_run29_clean.genes.csv.gz"

sparse.save_npz(out_e8_X, matrix_E8, compressed=True)
cells_e8.to_csv(out_e8_cells, index=False, compression="gzip")
genes_e8_clean.to_csv(out_e8_genes, index=False, compression="gzip")
print("saved:", out_e8_X)
print("saved:", out_e8_cells)
print("saved:", out_e8_genes)