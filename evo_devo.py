import numpy as np
import pandas as pd
from scipy import sparse
import time
import json
import requests
import random
import matplotlib.pyplot as plt

# Chemins
DATA = "/mnt/d/M2/projet_long/data/"
X_PATH = DATA + "fusion_table_finale.npz"
CELLS_PATH = DATA + "fusion_table_finale.cells.csv.gz"
GENES_PATH = DATA + "fusion_table_finale.genes.csv.gz"

OUT_DIR = "/mnt/d/M2/projet_long/results/"

# Chargement des données

X = sparse.load_npz(X_PATH).tocsr()     # (genes, cells)
cells = pd.read_csv(CELLS_PATH)
genes = pd.read_csv(GENES_PATH)

print("Loaded:")
print("X:", X.shape)
print("cells:", cells.shape, "| cols:", cells.columns.tolist())
print("genes:", genes.shape, "| cols:", genes.columns.tolist())

cells["day"] = cells["day"].astype("string")
cells_day_ok = cells["day"].notna()

print("\nDays présents:", sorted(cells["day"].unique()))

# Définir les groupes
GROUPS = {
    "E0_E2.5" : ['E0', 'E1', 'E1.5', 'E2', 'E2.5'],
    "E3.5_E6.75" : ['E3.5', 'E4.5', 'E5.5', 'E6.5', 'E6.75'],
    "E8_P0" : ['E8.5', 'E8.75', 'E9.0', 'E9.25']
}

group_to_idx = {}
for gname, days in GROUPS.items():
    idx = cells.index[cells_day_ok & cells["day"].isin(days)].to_numpy()
    group_to_idx[gname] = idx
    print(f"{gname}: {len(idx)} cells")

# Score d'expresion des gènes/groupe
# mean_expr(g) = sum_counts(g, cells_of_group) / n_cells_group

gene_symbols = genes["gene_symbol"].astype(str).values
gene_ids = genes["gene_ID"].astype(str).values

TOP_GENES = 0.1 # top 10%

results = []

for gname, idx_cells in group_to_idx.items():
    if len(idx_cells) == 0:
        print(f"[WARN] groupe {gname} vide -> skip")
        continue

    Xg = X[:, idx_cells]  # (genes, n_cells_group)

    # somme par gène
    sums = np.array(Xg.sum(axis=1)).ravel()
    means = sums / float(len(idx_cells))

    # top genes
    k = max(1, int(TOP_GENES * len(means)))
    top_idx = np.argpartition(means, -k)[-k:]
    top_idx = top_idx[np.argsort(means[top_idx])[::-1]]  # tri décroissant

    top_df = pd.DataFrame({
        "group": gname,
        "gene_symbol": gene_symbols[top_idx],
        "gene_ID": gene_ids[top_idx],
        "mean_expression": means[top_idx],
    })

    # rang
    top_df["rank"] = np.arange(1, len(top_df) + 1)

    out_path = OUT_DIR + f"top_genes_{gname}_top{int(TOP_GENES*100)}pct.csv.gz"
    top_df.to_csv(out_path, index=False, compression="gzip")
    print(f"Saved: {out_path} | n={len(top_df)}")

    results.append(top_df)

if len(results) > 0:
    all_top = pd.concat(results, ignore_index=True)
    out_all = OUT_DIR + f"top_genes_ALL_top{int(TOP_GENES*100)}pct.csv.gz"
    all_top.to_csv(out_all, index=False, compression="gzip")
    print(f"\nSaved combined: {out_all} | shape={all_top.shape}")

print("\nDone.")

# Ensembl
SERVER = "https://rest.ensembl.org"
HEADERS = {"Accept": "application/json"}

def fetch_homologies_ensembl(gene_id: str, compara="vertebrates", max_retries=6):
    ext = f"/homology/id/mus_musculus/{gene_id}?compara={compara};type=orthologues"

    # backoff exponentiel avec jitter
    for attempt in range(max_retries):
        try:
            r = requests.get(SERVER + ext, headers=HEADERS, timeout=(10, 60))
            if r.status_code == 429:
                # rate limit -> attendre plus longtemps
                wait = (2 ** attempt) + random.random()
                time.sleep(wait)
                continue
            if not r.ok:
                return None, r.status_code
            return r.json(), 200

        except (requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError):
            wait = (2 ** attempt) + random.random()
            time.sleep(wait)

    return None, 0 

def age_proxy_from_homology_json(js):
    """
    Proxy simple:
      - nb d'espèces cibles (orthologues) trouvées
      - liste des espèces (optionnel)
    """
    if js is None:
        return 0, []

    # Structure typique: js["data"][0]["homologies"] ...
    try:
        homologies = js["data"][0].get("homologies", [])
    except Exception:
        return 0, []

    species = set()
    for h in homologies:
        tgt = h.get("target", {})
        sp = tgt.get("species")
        if sp and sp != "mus_musculus":
            species.add(sp)

    return len(species), sorted(species)

def annotate_top_genes(in_csv_gz: str, out_csv_gz: str, sleep_s=0.1, checkpoint_every=25):
    df = pd.read_csv(in_csv_gz)
    df["gene_ID"] = df["gene_ID"].astype(str)

    # reprise si relance
    if "ortholog_species_count" not in df.columns:
        df["ortholog_species_count"] = np.nan
    if "ortholog_species_example" not in df.columns:
        df["ortholog_species_example"] = ""

    for i in range(len(df)):
        if pd.notna(df.loc[i, "ortholog_species_count"]):
            continue  # déjà fait

        gid = df.loc[i, "gene_ID"]
        js, status = fetch_homologies_ensembl(gid, compara="vertebrates")
        n_species, sp_list = age_proxy_from_homology_json(js)

        df.loc[i, "ortholog_species_count"] = n_species
        df.loc[i, "ortholog_species_example"] = ",".join(sp_list[:20])

        time.sleep(sleep_s)

        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(df)} genes processed...")

        if (i + 1) % checkpoint_every == 0:
            df.to_csv(out_csv_gz, index=False, compression="gzip")
            print(f"checkpoint saved: {out_csv_gz} ({i+1}/{len(df)})")

    df.to_csv(out_csv_gz, index=False, compression="gzip")
    print("Saved:", out_csv_gz)


#annotate_top_genes(
#    "/mnt/d/M2/projet_long/results/top_genes_E0_E2.5_top10pct.csv.gz",
#    "/mnt/d/M2/projet_long/results/top_genes_E0_E2.5_top10pct_with_ageproxy.csv.gz"
#)

#annotate_top_genes(
#    "/mnt/d/M2/projet_long/results/top_genes_E3.5_E6.75_top10pct.csv.gz",
#    "/mnt/d/M2/projet_long/results/top_genes_E3.5_E6.75_top10pct_with_ageproxy.csv.gz"
#)

annotate_top_genes(
    "/mnt/d/M2/projet_long/results/top_genes_E8_P0_top10pct.csv.gz",
    "/mnt/d/M2/projet_long/results/top_genes_E8_P0_top10pct_with_ageproxy.csv.gz"
)

# Visualisation
FILES = {
    "E0_E2.5": "/mnt/d/M2/projet_long/results/top_genes_E0_E2.5_top10pct_with_ageproxy.csv.gz",
    "E3.5_E6.75": "/mnt/d/M2/projet_long/results/top_genes_E3.5_E6.75_top10pct_with_ageproxy.csv.gz",
    "E8_P0": "/mnt/d/M2/projet_long/results/top_genes_E8_P0_top10pct_with_ageproxy.csv.gz",
}

dfs = []
for g, path in FILES.items():
    df = pd.read_csv(path)
    df["group"] = g
    df["ortholog_species_count"] = pd.to_numeric(df["ortholog_species_count"], errors="coerce").fillna(0)
    dfs.append(df)

all_df = pd.concat(dfs, ignore_index=True)

print(all_df.groupby("group")["ortholog_species_count"].describe())

# Boxplot
plt.figure(figsize=(7,5))
groups = ["E0_E2.5", "E3.5_E6.75", "E8_P0"]
data = [all_df.loc[all_df["group"]==g, "ortholog_species_count"].values for g in groups]
plt.boxplot(data, labels=groups, showfliers=False)
plt.ylabel("Nombre d'espèces avec orthologues (proxy de conservation)")
plt.title("Conservation évolutive des gènes fortement exprimés (top 10%)")
plt.tight_layout()
plt.show()

# Histogrammes (distribution)
plt.figure(figsize=(8,5))
for g in groups:
    x = all_df.loc[all_df["group"]==g, "ortholog_species_count"].values
    plt.hist(
        x,
        bins=30,
        histtype="step",
        linewidth=2,
        label=g
    )

plt.xlabel("Nombre d'espèces avec orthologues")
plt.ylabel("Nombre de gènes")
plt.title("Distribution du proxy de conservation (top 10%)")
plt.legend()
plt.tight_layout()
plt.show()

# Proportion de gènes très conservés (ex: >= 50 espèces)
threshold = 50
prop = all_df.assign(high=all_df["ortholog_species_count"] >= threshold)\
            .groupby("group")["high"].mean().sort_index()
print("\nProportion de gènes très conservés (>= %d espèces):" % threshold)
print(prop)
