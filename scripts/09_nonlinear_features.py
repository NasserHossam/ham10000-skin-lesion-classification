import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import numpy as np
from ham10000.phase2 import phase2_data
from ham10000.pipeline import save_table
from ham10000.plots_phase2 import embedding_figure
from ham10000.reduction import nonlinear_reduction


def main(argv=None):
    """Phase 2, step 9: Kernel PCA, SNE, t-SNE, UMAP, metric and non-metric MDS, Isomap and LLE on the 47 interpretable features."""
    args = add_common_args(argparse.ArgumentParser(description=main.__doc__)).parse_args(argv); cfg = config_from_args(args); d = phase2_data(cfg)
    tab, emb, yvis = nonlinear_reduction(d["Xtr"], d["Xte"], d["ytr"], d["yte"], fit_n=cfg.nl_fit_n, vis_n=cfg.nl_vis_n, knn=True)
    save_table(tab, cfg.results_dir / "p2_nonlinear_features.csv"); print(tab.to_string()); np.savez_compressed(cfg.processed_dir / "p2_embeddings.npz", y=yvis, **emb)
    embedding_figure(emb, yvis, dict(zip(tab["Method"], tab["Trustworthiness"])), cfg.figures_dir / "p2_nonlinear_features.png")


if __name__ == "__main__":
    main()
