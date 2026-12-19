#!/usr/bin/env python
"""Figure 4 preparation: TICA of a fast-folding reference MD, with the generated ensembles projected onto it.

One protein per run. The reference MD (DESRES fast-folding trajectories) and the 500,000-structure generated
ensembles are far too large for this repository, so this script reduces them once to the compact file the figure
script reads:

    data/figure_data/all_atom_tempformer/fast_folding/<protein>.npz

holding the free-energy surfaces on a shared tIC1/tIC2 grid (MD at its simulation temperature, Tempformer at that
temperature and at 413 K), the projected AlphaFold template, and the Jensen-Shannon divergence of each generated
distribution from the MD one.

Method (unchanged from the analysis the figure reports):
  features   Ca-Ca distances with |i - j| >= 2, every 20th MD frame;
  TICA       StandardScaler -> PCA(100) -> TICA at a 20 ns lag (frame spacing = total MD time / frames);
  projection generated Ca coordinates projected on the MD tICs;
  JSD        18 bins per axis over the MD range (5% padding) and one overflow bin for generated structures
             outside it, base 2 (Jensen-Shannon divergence, not distance);
  surfaces   -k_B T ln P on a 60-bin grid over the MD range (5% padding), Gaussian-smoothed by 1.2 bins, with the
             minimum set to 0 and empty bins left empty.

Inputs (paths as they are on the machine the paper's runs used; override on the command line):
  --md-npy    case_study/fast_folding_proteins/<protein>_ca_coords.npy   Ca coordinates (A), no time axis
  --ref-pdb   case_study/fast_folding_proteins/alphafold_structures/<protein>_unrelaxed_rank_001_*.pdb
  --gen-root  all_atom_tempformer/fast_folding/tempformer1000_af_epoch175_min/<protein>/<protein>.<T>.{top.pdb,traj.dcd}

  python prepare_fast_folding_tica.py BBA
  python prepare_fast_folding_tica.py Protein_G --out-dir ../data/figure_data/all_atom_tempformer/fast_folding
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
from mdtraj.formats import DCDTrajectoryFile
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

K_B = 0.0019872041                                   # kcal/(mol K)
REPO = Path(__file__).resolve().parents[1]
DATASET = REPO.parent / "temp_sim_dataset"           # the sibling data folder of the paper's runs
FF = DATASET / "case_study/fast_folding_proteins"
GEN = DATASET / "all_atom_tempformer/fast_folding/tempformer1000_af_epoch175_min"

# protein: (Ca coordinate npy, MD temperature (K), aggregate MD time (us) of that npy)
PROTEINS = {
    "Chignolin":        ("chignolin_ca_coords.npy",   340,  106),
    "Trp-cage":         ("trpcage_ca_coords.npy",     290,  208),
    "BBA":              ("bba_ca_coords.npy",         325,  325),
    "WW-Domain":        ("wwdomain_ca_coords.npy",    360, 1137),
    "Villin":           ("villin_ca_coords.npy",      360,  125),
    "NTL9":             ("ntl9_ca_coords.npy",        355, 2936),
    "BBL":              ("bbl_ca_coords.npy",         298,  429),
    "Protein_B":        ("proteinb_ca_coords.npy",    340,  104),
    "Homeodomain":      ("homeodomain_ca_coords.npy", 360,  327),
    "Protein_G":        ("proteing_ca_coords.npy",    350, 1155),
    "a3D":              ("a3d_ca_coords.npy",         370,  707),
    "Lambda-repressor": ("lambda_ca_coords.npy",      350,  643),
}


def load_md_ca(npy, stride):
    """(frames, residues, 3) Ca coordinates, every stride-th frame, and the frame count of the whole file.

    Villin's file is stored as (residues, xyz, frames); every other one as (frames, residues, xyz).
    """
    arr = np.load(npy, mmap_mode="r")
    frames_first = arr.shape[-1] == 3
    xyz = arr[::stride] if frames_first else np.moveaxis(arr, -1, 0)[::stride]
    return np.asarray(xyz, dtype=np.float32), (arr.shape[0] if frames_first else arr.shape[-1])


def read_ca_from_pdb(pdb):
    """(Ca atom indices among the ATOM records, Ca coordinates) of a PDB file."""
    idx, xyz = [], []
    with open(pdb) as f:
        k = -1
        for line in f:
            if not line.startswith("ATOM"):
                continue
            k += 1
            if line[12:16].strip() == "CA":
                idx.append(k)
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not idx:
        raise RuntimeError(f"no CA atoms in {pdb}")
    return np.asarray(idx, np.int32), np.asarray(xyz, np.float32)


def ca_pairs(n_ca, min_seq_sep=2):
    return [(i, j) for i in range(n_ca) for j in range(i + min_seq_sep, n_ca)]


def distance_features(xyz, pairs):
    """(frames, pairs) Ca-Ca distances of the frames xyz (frames, residues, 3)."""
    X = np.empty((xyz.shape[0], len(pairs)), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        X[:, k] = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1)
    return X


def fit_tica(X, lag, n_pca=100, n_tics=2, reg=1e-6):
    """StandardScaler -> PCA -> TICA at a lag in frames; returns the transforms, eigenvalues and MD projection."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=min(n_pca, Xs.shape[0] - 1, Xs.shape[1]), random_state=0)
    Y = pca.fit_transform(Xs)
    Y -= Y.mean(axis=0, keepdims=True)
    X0, Xt = Y[:-lag], Y[lag:]
    C00 = X0.T @ X0 / (len(X0) - 1)
    Ctt = Xt.T @ Xt / (len(Xt) - 1)
    C0t = X0.T @ Xt / (len(X0) - 1)
    evals, evecs = eigh(0.5 * (C0t + C0t.T), 0.5 * (C00 + Ctt) + reg * np.eye(C00.shape[0]))
    order = np.argsort(evals)[::-1][:n_tics]
    return scaler, pca, evecs[:, order], evals[order], Y @ evecs[:, order]


def project(X, scaler, pca, vecs):
    return pca.transform(scaler.transform(X)) @ vecs


def project_dcd(top, dcd, pairs, scaler, pca, vecs, chunk=50000):
    """tIC projection of every frame of a generated DCD, read chunk frames at a time (Ca atoms only)."""
    ca, _ = read_ca_from_pdb(top)
    out = []
    with DCDTrajectoryFile(str(dcd)) as f:
        while True:
            xyz, _, _ = f.read(n_frames=chunk, atom_indices=ca)
            if len(xyz) == 0:
                break
            out.append(project(distance_features(xyz, pairs), scaler, pca, vecs).astype(np.float32))
    return np.concatenate(out)


def md_grid_histogram(md_Y, Y, bins=18, padding=0.05, eps=1e-12):
    """Normalised histogram of Y on a bins x bins grid over the MD range, plus one overflow bin, and the fraction
    of Y outside the grid.

    The grid is fixed by the MD, not by the union of both clouds: on a union grid a handful of far-out generated
    structures (Trp-cage at 450 K reaches |tIC| ~ 57 against an MD range of +-2.8) widen every bin until the MD
    occupies one or two of them and the divergence collapses towards zero. With the MD grid, off-manifold
    structures land in the overflow bin and count against the model. 18 bins per axis is coarse on purpose: on a
    fine grid the sparse tail of either sample becomes divergence of its own.
    """
    lo, hi = md_Y.min(0), md_Y.max(0)
    pad = padding * np.maximum(hi - lo, 1e-6)
    edges = [np.linspace(lo[k] - pad[k], hi[k] + pad[k], bins + 1) for k in (0, 1)]
    inside = np.ones(len(Y), bool)
    for k in (0, 1):
        inside &= (Y[:, k] >= edges[k][0]) & (Y[:, k] <= edges[k][-1])
    H = np.histogram2d(Y[inside, 0], Y[inside, 1], bins=edges)[0]
    v = np.append(H.ravel(), (~inside).sum()).astype(float)
    v = v / v.sum() + eps
    return v / v.sum(), float(1 - inside.mean())


def js_divergence_2d(md_Y, gen_Y, bins=18, padding=0.05, eps=1e-12):
    """Jensen-Shannon divergence (base 2, in [0, 1]) of the generated from the MD distribution in tIC1/tIC2."""
    P, _ = md_grid_histogram(md_Y, md_Y, bins, padding, eps)
    Q, out = md_grid_histogram(md_Y, gen_Y, bins, padding, eps)
    return float(jensenshannon(P, Q, base=2) ** 2), out


def js_divergence_union(md_Y, gen_Y, bins=18, padding=0.05, eps=1e-12):
    """The same divergence on a grid spanning the union of both clouds; kept for the record, not plotted."""
    lo = np.minimum(md_Y.min(0), gen_Y.min(0))
    hi = np.maximum(md_Y.max(0), gen_Y.max(0))
    pad = padding * np.maximum(hi - lo, 1e-6)
    edges = [np.linspace(lo[k] - pad[k], hi[k] + pad[k], bins + 1) for k in (0, 1)]
    P = np.histogram2d(md_Y[:, 0], md_Y[:, 1], bins=edges)[0].ravel()
    Q = np.histogram2d(gen_Y[:, 0], gen_Y[:, 1], bins=edges)[0].ravel()
    P = P / P.sum() + eps
    Q = Q / Q.sum() + eps
    return float(jensenshannon(P / P.sum(), Q / Q.sum(), base=2) ** 2)


def free_energy(Y, edges, temperature, smooth_sigma=1.2):
    """-k_B T ln P on fixed edges (kcal/mol), minimum 0, NaN where no sample falls."""
    H = np.histogram2d(Y[:, 0], Y[:, 1], bins=edges)[0]
    H = gaussian_filter(H.T, sigma=smooth_sigma) if smooth_sigma > 0 else H.T
    with np.errstate(divide="ignore"):
        G = -K_B * temperature * np.log(H / H.sum())
    G[~np.isfinite(G)] = np.nan
    return (G - np.nanmin(G)).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("protein", choices=list(PROTEINS))
    a("--md-npy", type=Path, help="default: case_study/fast_folding_proteins/<npy of the table>")
    a("--md-total-us", type=float, help="aggregate MD time of the npy; default: the table's value")
    a("--md-dt-ps", type=float, help="MD frame spacing; overrides --md-total-us")
    a("--gen-root", type=Path, default=GEN)
    a("--gen-temperature", type=float, default=413.0, help="second generated ensemble (the first is the MD one)")
    a("--ref-pdb", type=Path, help="default: alphafold_structures/<protein>_unrelaxed_rank_001_*.pdb")
    a("--stride", type=int, default=20, help="MD frames used: every stride-th")
    a("--lag-ns", type=float, default=20.0)
    a("--n-pca", type=int, default=100)
    a("--min-seq-sep", type=int, default=2)
    a("--bins", type=int, default=60, help="free-energy grid")
    a("--jsd-bins", type=int, default=18)
    a("--smooth-sigma", type=float, default=1.2, help="Gaussian smoothing of the free energy, in bins (0 = none)")
    a("--pad", type=float, default=0.05, help="grid padding, as a fraction of the MD tIC range")
    a("--chunk", type=int, default=50000, help="generated frames read at a time")
    a("--out-dir", type=Path, default=REPO / "data/figure_data/all_atom_tempformer/fast_folding")
    args = p.parse_args()

    npy, T_md, total_us = PROTEINS[args.protein]
    md_npy = args.md_npy or FF / npy
    total_us = args.md_total_us or total_us
    ref_pdb = args.ref_pdb or Path(sorted(glob.glob(str(FF / f"alphafold_structures/{args.protein}_unrelaxed_rank_001_*.pdb")))[0])
    t0 = time.time()

    xyz, n_total = load_md_ca(md_npy, args.stride)
    dt_ps = args.md_dt_ps or total_us * 1e6 / n_total
    lag = max(1, round(args.lag_ns * 1e3 / (dt_ps * args.stride)))
    lag_ns = lag * dt_ps * args.stride / 1e3
    pairs = ca_pairs(xyz.shape[1], args.min_seq_sep)
    md_X = distance_features(xyz, pairs)
    print(f"{args.protein}: MD {n_total} frames ({total_us} us, {dt_ps:.1f} ps apart), stride {args.stride} -> "
          f"{len(md_X)} frames, {len(pairs)} distances, lag {lag} frames = {lag_ns:.2f} ns", flush=True)
    scaler, pca, vecs, evals, md_Y = fit_tica(md_X, lag=lag, n_pca=args.n_pca)
    del md_X, xyz

    ref_Y = project(distance_features(read_ca_from_pdb(ref_pdb)[1][None], pairs), scaler, pca, vecs)[0]
    gen_Y, jsd, jsd_union = {}, {}, {}
    for T in (T_md, args.gen_temperature):
        d = args.gen_root / args.protein
        gen_Y[T] = project_dcd(d / f"{args.protein}.{T:g}.top.pdb", d / f"{args.protein}.{T:g}.traj.dcd",
                               pairs, scaler, pca, vecs, args.chunk)
        jsd[T], out = js_divergence_2d(md_Y, gen_Y[T], bins=args.jsd_bins)
        jsd_union[T] = js_divergence_union(md_Y, gen_Y[T], bins=args.jsd_bins)
        print(f"  {T:g} K: {len(gen_Y[T])} structures, JSD {jsd[T]:.3f} (union grid {jsd_union[T]:.3f}), "
              f"{out:.2%} outside the grid", flush=True)

    lo, hi = md_Y.min(0), md_Y.max(0)                                   # grid: the MD range, as the figure's axes
    pad = args.pad * (hi - lo)
    edges = [np.linspace(lo[k] - pad[k], hi[k] + pad[k], args.bins + 1) for k in (0, 1)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.protein}.npz"
    np.savez_compressed(
        out,
        edges_x=edges[0], edges_y=edges[1],
        G_md=free_energy(md_Y, edges, T_md, args.smooth_sigma),
        G_gen_md_T=free_energy(gen_Y[T_md], edges, T_md, args.smooth_sigma),
        G_gen_high_T=free_energy(gen_Y[args.gen_temperature], edges, T_md, args.smooth_sigma),
        ref_tic=ref_Y.astype(np.float32),
        T_md=np.float32(T_md), T_high=np.float32(args.gen_temperature),
        jsd_md_T=np.float32(jsd[T_md]), jsd_high_T=np.float32(jsd[args.gen_temperature]),
        jsd_union_md_T=np.float32(jsd_union[T_md]), jsd_union_high_T=np.float32(jsd_union[args.gen_temperature]),
        md_total_us=np.float32(total_us), md_frames_total=np.int64(n_total), md_frames_used=np.int64(len(md_Y)),
        n_gen=np.int64(len(gen_Y[T_md])), lag_ns=np.float32(lag_ns), tica_evals=evals.astype(np.float32),
        settings=json.dumps({"stride": args.stride, "min_seq_sep": args.min_seq_sep, "n_pca": args.n_pca,
                             "bins": args.bins, "jsd_bins": args.jsd_bins, "smooth_sigma": args.smooth_sigma,
                             "pad": args.pad, "md_npy": str(md_npy), "ref_pdb": str(ref_pdb),
                             "gen_root": str(args.gen_root)}),
    )
    print(f"Saved {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
