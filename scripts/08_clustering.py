import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import json
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from ham10000.clustering import compare_all, kmeans_sweep
from ham10000.phase2 import N_IMAGE, one_image_per_lesion, phase2_data
from ham10000.pipeline import save_table
from ham10000 import plots_phase2 as P


def main(argv=None):
    """Phase 2, step 8: hierarchical, K-means, fuzzy c-means, SOM and DBSCAN on one image per training lesion, in two feature spaces."""
    args = add_common_args(argparse.ArgumentParser(description=main.__doc__)).parse_args(argv); cfg = config_from_args(args)
    d = phase2_data(cfg); keep = one_image_per_lesion(d["gtr"]); y, yte = d["ytr"][keep], d["yte"]; tables = []
    spaces = {f"Image features + age ({N_IMAGE + 1})": list(range(N_IMAGE + 1)), f"All features ({len(d['names'])})": list(range(len(d["names"])))}
    for i, (space, cols) in enumerate(spaces.items()):
        X, Xte = d["Xtr"][keep][:, cols].astype(float), d["Xte"][:, cols].astype(float); print(f"\n{space}: {len(X)} lesions", flush=True)
        kw = dict(som_grid=(5, 5), som_epochs=10) if cfg.fast else {}
        tab, det = compare_all(X, y, Xte, yte, **kw); tab.insert(0, "Features", space); tables.append(tab); print(tab.round(3).to_string(), flush=True)
        if i: continue                                                       # figures only for the first (main) space
        sweep = kmeans_sweep(X); save_table(sweep.round(4), cfg.results_dir / "p2_kmeans_sweep.csv"); save_table(det["db_sweep"].round(4), cfg.results_dir / "p2_dbscan_sweep.csv")
        print(sweep.round(3).to_string()); print(det["db_sweep"].round(3).to_string())
        labels = {k: det[k] for k in ["Agglomerative (Ward)", "K-means", "Fuzzy c-means", "SOM", "DBSCAN"]}; Z2 = PCA(2, random_state=42).fit_transform(X); F = cfg.figures_dir
        P.k_selection_figure(sweep, det["db_sweep"], det["kdist"], det["eps"], F / "p2_cluster_selection.png"); P.dendrogram_figure(det["ward_Z"], 7, F / "p2_dendrogram.png")
        P.cluster_scatter_figure(Z2, y, labels, F / "p2_clusters_before_after.png"); P.composition_figure(y, labels, F / "p2_cluster_composition.png")
        P.som_figure(det["som"], det["som_bmu"], y, det["som_unit_cluster"], F / "p2_som.png")
    save_table(pd.concat(tables).round(4), cfg.results_dir / "p2_clustering.csv")


if __name__ == "__main__":
    main()
