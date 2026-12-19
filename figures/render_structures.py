#!/usr/bin/env python
"""The structure renders of Figures 2F, 3D and 5E, drawn in PyMOL from the ensembles in data/figure_data/.

PyMOL is not a dependency of the rest of this repository; it lives in its own environment:

    conda create -n pymol -c conda-forge pymol-open-source
    python render_structures.py figure2 figure3 figure5 --pymol ~/miniconda3/envs/pymol/bin/pymol

Each target writes one PNG per panel slot into data/figure_data/structures/, which the figure scripts pick up
without further arguments:

  figure2  <domain>, generated backbones overlaid at 320, 348, 379 and 413 K, one colour per temperature,
           a 2 x 2 montage (panel F);
  figure3  <domain>, generated structures at the five training temperatures, a 1 x 5 montage (panel D);
  figure5  the three wild-type / mutant pairs, superposed, with the mutated residue in red (panel E).

Every structure of one target is rendered from the same view, so the panels of a montage are comparable.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np

from figure_utils import DATA_ROOT, save

PYMOL = "pymol"
STRUCTURES = "structures"                       # output folder under the figure data

FIGURE2 = {"domain": "1jj2J00", "ensemble": "tempformer1000_af_epoch175_min", "n": 20,
           "temperatures": {"320": "cyan", "348": "magenta", "379": "orange", "413": "green"},
           "subdir": "all_atom_tempformer/mdcath_test250_1000samples", "layout": (2, 2), "style": "cartoon"}
FIGURE3 = {"domain": "1r6bX03", "ensemble": "tempformer1000_af_epoch175_min", "n": 12,
           "temperatures": {"320": "tv_blue", "348": "tv_orange", "379": "tv_green", "413": "tv_red",
                            "450": "purple"},
           "subdir": "all_atom_tempformer/mdcath_test250", "layout": (1, 5), "style": "cartoon"}
# (wild type, second structure, mutated residue, ensembles, temperature): the lowest temperature each pair was
# generated at, so the panel shows the folded state
FIGURE5_PAIRS = [("1CN7", "1H7M", None, "all_atom_tempformer/melting/melting_1000_af", "420"),
                 ("2JWS", "2JWS_I24D", 24, "all_atom_tempformer/melting/point_mutation", "280"),
                 ("HHH_rd1", "HHH_rd1_I7P", 7, "all_atom_tempformer/melting/point_mutation", "280")]
FIGURE5_COLORS = ("magenta", "forest")          # wild type, second structure
ENSEMBLE = "tempformer1000_af_epoch175_min"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("targets", nargs="+", choices=["figure2", "figure3", "figure5"])
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--pymol", default=PYMOL, help="PyMOL executable (its own environment)")
    p.add_argument("--width", type=int, default=1100, help="pixels per rendered structure")
    return p.parse_args()


def run_pymol(pymol, commands, workdir):
    script = Path(workdir) / "render.pml"
    script.write_text("\n".join(commands) + "\n")
    subprocess.run([pymol, "-cq", str(script)], check=True, capture_output=True)


def header(width):
    return ["bg_color white", "set ray_opaque_background, 0", "set ray_shadows, 0", "set specular, 0.15",
            "set antialias, 1", "set cartoon_loop_radius, 0.25", "set ribbon_width, 2.5",
            f"set ray_trace_mode, 0", f"viewport {width}, {width}"]


def write_models(traj, paths, frames):
    for p, f in zip(paths, frames):
        traj[f].save_pdb(str(p))


def spread_frames(n_frames, n):
    """n frames spread evenly over the ensemble."""
    return np.linspace(0, n_frames - 1, min(n, n_frames)).round().astype(int)


def medoid(traj, n=25):
    """The frame of n frames spread over the ensemble whose Ca RMSD to the others is smallest."""
    sub = traj[spread_frames(traj.n_frames, n)].atom_slice(traj.topology.select("name CA"))
    D = np.stack([md.rmsd(sub, sub, i) for i in range(sub.n_frames)])
    return int(spread_frames(traj.n_frames, n)[D.sum(1).argmin()])


def crop_transparent(path, margin=12):
    """Trim the empty border PyMOL leaves around a render, so the structure fills its panel."""
    im = plt.imread(path)
    used = im[..., 3] > 0
    (y0, y1), (x0, x1) = [np.where(used.any(axis))[0][[0, -1]] for axis in (1, 0)]
    plt.imsave(path, im[max(y0 - margin, 0):y1 + margin, max(x0 - margin, 0):x1 + margin])


def montage(pngs, labels, layout, out, panel_in=3.2):
    """Lay the renders out in a grid with a label under each, cropped to what the renders use."""
    imgs = [plt.imread(p) for p in pngs]
    alpha = np.any([im[..., 3] > 0 for im in imgs], axis=0)
    (y0, y1), (x0, x1) = [np.where(alpha.any(axis))[0][[0, -1]] for axis in (1, 0)]
    imgs = [im[max(y0 - 15, 0):y1 + 15, max(x0 - 15, 0):x1 + 15] for im in imgs]
    rows, cols = layout
    h = panel_in * imgs[0].shape[0] / imgs[0].shape[1]
    fig, axes = plt.subplots(rows, cols, figsize=(panel_in * cols, (h + 0.42) * rows))
    for ax, im, label in zip(np.atleast_1d(axes).ravel(), imgs, labels):
        ax.imshow(im)
        ax.set_title(label, y=-0.13, fontsize=17)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(imgs):]:
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02, hspace=0.22, left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, out, dpi=200, transparent=True)
    plt.close(fig)


def ensemble_render(args, spec, out_name):
    """Figures 2F and 3D: one render per temperature, all from the same view, then a montage."""
    root = args.data_root
    gen = root / spec["subdir"] / spec["ensemble"] / spec["domain"]
    out_dir = root / STRUCTURES
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pngs, objects = [], {}
        for T in spec["temperatures"]:
            traj = md.load_dcd(str(gen / f"{spec['domain']}.{T}.traj.dcd"),
                               top=str(gen / f"{spec['domain']}.{T}.top.pdb"))
            frames = spread_frames(traj.n_frames, spec["n"])
            traj.superpose(traj, 0, atom_indices=traj.topology.select("name CA"))
            objects[T] = [tmp / f"T{T}_{j:02d}.pdb" for j in range(len(frames))]
            write_models(traj, objects[T], frames)
            pngs.append(tmp / f"{spec['domain']}_{T}.png")
        cmds = header(args.width)
        cmds += [f"load {p}, {p.stem}" for T in objects for p in objects[T]]   # a view that fits every temperature
        cmds += ["orient all", "zoom all, 2", "view figure, store", "delete all"]
        for T, color in spec["temperatures"].items():
            cmds += [f"load {p}, {p.stem}" for p in objects[T]]
            if spec["style"] == "cartoon":
                cmds += [f"dss {p.stem}" for p in objects[T]]
            cmds += ["hide everything", f"show {spec['style']}", f"color {color}",
                     "view figure, recall, animate=0",
                     f"png {tmp / (spec['domain'] + '_' + T + '.png')}, width={args.width}, "
                     f"height={args.width}, dpi=300, ray=1", "delete all"]
        print(f"rendering {len(spec['temperatures'])} structures of {spec['domain']} with PyMOL...", flush=True)
        run_pymol(args.pymol, cmds, tmp)
        montage(pngs, [f"{T} K" for T in spec["temperatures"]], spec["layout"], out_dir / out_name)


def pair_render(args):
    """Figure 5E: the three pairs, each superposed on the wild type, the mutated residue in red."""
    root = args.data_root
    out_dir = root / STRUCTURES
    out_dir.mkdir(parents=True, exist_ok=True)
    for wt, other, site, subdir, T in FIGURE5_PAIRS:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paths, ref = {}, None
            for name in (wt, other):
                d = root / subdir / ENSEMBLE / name
                traj = md.load_dcd(str(d / f"{name}.{T}.traj.dcd"), top=str(d / f"{name}.{T}.top.pdb"))
                frame = traj[medoid(traj)]                 # a representative conformation, not an arbitrary one
                if ref is None:
                    ref = frame
                else:                                   # superpose on the wild type over the shared residues
                    n = min(frame.topology.n_residues, ref.topology.n_residues)
                    sel = lambda t: t.topology.select(f"name CA and resid 0 to {n - 1}")   # noqa: E731
                    frame.superpose(ref, 0, atom_indices=sel(frame), ref_atom_indices=sel(ref))
                paths[name] = tmp / f"{name}.pdb"
                frame.save_pdb(str(paths[name]))
            cmds = header(args.width)
            cmds += [f"load {paths[n]}, {n}" for n in (wt, other)]
            cmds += [f"dss {n}" for n in (wt, other)]
            cmds += ["hide everything", "show cartoon"]
            cmds += [f"color {c}, {n}" for n, c in zip((wt, other), FIGURE5_COLORS)]
            if site:
                cmds += [f"color red, resi {site}", f"show sticks, resi {site} and not hydro"]
            cmds += ["orient all", "zoom all, 2",
                     f"png {out_dir / f'figure5_{wt}_{other}.png'}, width={args.width}, height={args.width}, "
                     "dpi=300, ray=1"]
            print(f"rendering {wt} / {other} with PyMOL...", flush=True)
            run_pymol(args.pymol, cmds, tmp)
            crop_transparent(out_dir / f"figure5_{wt}_{other}.png")
            print(f"Saved {out_dir / f'figure5_{wt}_{other}.png'}")


def main():
    args = parse_args()
    if "figure2" in args.targets:
        ensemble_render(args, FIGURE2, f"figure2_{FIGURE2['domain']}.png")
    if "figure3" in args.targets:
        ensemble_render(args, FIGURE3, f"figure3_{FIGURE3['domain']}.png")
    if "figure5" in args.targets:
        pair_render(args)


if __name__ == "__main__":
    main()
