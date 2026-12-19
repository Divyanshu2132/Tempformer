#!/usr/bin/env python
"""Figure 2 preparation: reduce the mdCATH trajectories of one test domain to the reference arrays the figure needs.

The mdCATH file of the example domain is 604 MB (1jj2J00, five replicas at each of the five temperatures), too
large for this repository, and the figure uses only three quantities from it. This script writes

    data/figure_data/all_atom_tempformer/mdcath_test250_1000samples/reference/<domain>_md_reference.npz

holding, for the temperatures the figure draws:
  rmsf_<T>     per-residue Ca RMSF, the mean over the replicas of mdCATH's stored profiles (nm);
  ca_<T>       Ca coordinates of every frame of every replica (nm), for the principal components;
  phi_<T>, psi_<T>   backbone dihedrals of residues 1..L-2 of every frame (rad), pooled over the replicas;
  init_ca      Ca coordinates of the structure the simulations started from (nm), the figure's reference frame.

The mdCATH file itself comes from https://github.com/compsciencelab/mdCATH (mdcath_dataset_<domain>.h5).

  python prepare_mdcath_reference.py --h5 /path/to/mdcath_dataset_1jj2J00.h5
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO.parent / "temp_sim_dataset"


def dihedral(p0, p1, p2, p3):
    """Dihedral angles (rad) of the points p0-p3, arrays (..., 3)."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1))


def phi_psi(xyz, n, ca, c):
    """phi and psi (rad) of residues 1..L-2 for frames xyz (frames, atoms, 3), backbone atom indices n, ca, c."""
    N, CA, C = xyz[:, n], xyz[:, ca], xyz[:, c]
    phi = dihedral(C[:, :-2], N[:, 1:-1], CA[:, 1:-1], C[:, 1:-1])
    psi = dihedral(N[:, 1:-1], CA[:, 1:-1], C[:, 1:-1], N[:, 2:])
    return phi.astype(np.float32), psi.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--domain", default="1jj2J00")
    a("--h5", type=Path, help="default: all_atom_tempformer/mdcath_test250_1000samples/data/mdcath_dataset_<domain>.h5")
    a("--rmsf-temperatures", nargs="+", default=["320", "348", "450"])
    a("--coordinate-temperatures", nargs="+", default=["320", "413"], help="for the PCA and dihedral panels")
    a("--out-dir", type=Path,
      default=REPO / "data/figure_data/all_atom_tempformer/mdcath_test250_1000samples/reference")
    args = p.parse_args()

    h5 = args.h5 or DATASET / f"all_atom_tempformer/mdcath_test250_1000samples/data/mdcath_dataset_{args.domain}.h5"
    out = {}
    with h5py.File(h5, "r") as f:
        g = f[args.domain]
        pdb = g["pdbProteinAtoms"][()]
        atoms = [l for l in (pdb.decode() if isinstance(pdb, bytes) else str(pdb)).splitlines() if l.startswith("ATOM")]
        ca_idx = [k for k, l in enumerate(atoms) if l[12:16].strip() == "CA"]
        bb = [[k for k, l in enumerate(atoms) if l[12:16].strip() == a_] for a_ in ("N", "CA", "C")]
        out["init_ca"] = 0.1 * np.array([[float(atoms[k][30:38]), float(atoms[k][38:46]), float(atoms[k][46:54])]
                                         for k in ca_idx], dtype=np.float32)          # A -> nm
        for T in args.rmsf_temperatures:
            out[f"rmsf_{T}"] = np.mean([g[T][r]["rmsf"][:] for r in g[T]], axis=0).astype(np.float32)
        for T in args.coordinate_temperatures:
            xyz = np.concatenate([g[T][r]["coords"][:] for r in g[T]])                 # (frames, atoms, 3), A
            out[f"ca_{T}"] = (0.1 * xyz[:, ca_idx]).astype(np.float32)                 # A -> nm
            out[f"phi_{T}"], out[f"psi_{T}"] = phi_psi(xyz, *bb)
            print(f"{T} K: {len(xyz)} frames, {len(ca_idx)} residues", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.domain}_md_reference.npz"
    np.savez_compressed(path, source=str(h5), domain=args.domain,
                        rmsf_temperatures=np.array(args.rmsf_temperatures),
                        coordinate_temperatures=np.array(args.coordinate_temperatures), **out)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
