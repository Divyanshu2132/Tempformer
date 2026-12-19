# Figures

The scripts that draw the paper's figures, each from the processed results and example ensembles in
[`../data/figure_data/`](../data/figure_data), which this repository ships. Nothing else is needed: no model
weights, no training data, no cluster paths.

```bash
cd figures
python figure2_rmsf_ensembles.py          # -> output/figure2_rmsf_ensembles.pdf
python figure3_helix_contacts.py
python figure4_fast_folding_tica.py
python figure5_melting_mutations.py
python figure6_nmr_ensembles.py
```

[`figures.ipynb`](figures.ipynb) shows all five in one notebook; it calls the same `build()` functions, so the
notebook and the command line draw the same figure. Every script takes `--data-root` and `--out`.

| Figure | Script | What it draws | Data it reads |
|---|---|---|---|
| 2 | `figure2_rmsf_ensembles.py` | RMSF agreement over the 250 test domains, and one domain in detail: RMSF, principal components, backbone dihedrals, deviation from the start | `mdcath_test250/rmsf_spearman.csv`; the 1,000-structure ensembles and the reduced mdCATH reference of `1jj2J00` |
| 3 | `figure3_helix_contacts.py` | Helix profiles and contact maps of one domain at five temperatures, and the helix error over the test set | `mdcath_test250/alpha_helix_mae.csv`; the ensembles of `1r6bX03`; `filtered_train_data/mdcath_snapshots_1r6bX03.h5` |
| 4 | `figure4_fast_folding_tica.py` | Free-energy surfaces of twelve fast folders on their two slowest components, MD against generated | `all_atom_tempformer/fast_folding/<protein>.npz` |
| 5 | `figure5_melting_mutations.py` | Melting temperatures against experiment, two melting curves, the stability correlations of 267 mutants, two mutant pairs | `melting/tm_ss_tempformer1000_vs_asamt.csv`; the melting and point-mutation ensembles; `point_mutation/stability_correlation/` |
| 6 | `figure6_nmr_ensembles.py` | Diversity and RMSF error over 77 NMR benchmark proteins, and one protein in detail | `NMR_benchmark/nmr_benchmark_per_protein.csv`; the five methods' ensembles of `2KCA` and its NMR models |

Figure 1 is the pipeline drawing, [`../assets/pipeline.png`](../assets/pipeline.png).

## Preparing the data

Two inputs are far too large to ship, so they were reduced once, and the figures read the reduction. Both scripts
need the dataset folder the paper's runs used; pass the paths if yours differ.

```bash
# Figure 2's MD reference: the 604 MB mdCATH file of the example domain -> 9 MB of profiles, coordinates and dihedrals
python prepare_mdcath_reference.py --h5 /path/to/mdcath_dataset_1jj2J00.h5

# Figure 4: the DESRES trajectories (up to 15 GB each) and the 500,000-structure ensembles -> one 35 kB file per protein
python prepare_fast_folding_tica.py BBA        # one protein per run; twelve in all
```

`prepare_fast_folding_tica.py` is also the only written record of how the Figure 4 surfaces and divergences are
computed: Ca-distance features, StandardScaler → PCA(100) → TICA at a 20 ns lag on every 20th MD frame, the
generated ensembles projected onto the MD components, and the Jensen-Shannon divergence on an 18-bin grid over
the MD range with one overflow bin for structures outside it.

## Structure renders

Panels 2F, 3D and 5E are PyMOL renders of the ensembles. PyMOL is not a dependency of anything else here, so it
lives in its own environment:

```bash
conda create -n pymol -c conda-forge pymol-open-source
python render_structures.py figure2 figure3 figure5 --pymol ~/miniconda3/envs/pymol/bin/pymol
```

The renders land in `../data/figure_data/structures/` and the figure scripts pick them up from there without
further arguments; `--structures` overrides them. Figure 6 renders its own cartoons the same way, inside
`figure6_nmr_ensembles.py`, and the repository ships those renders (`--rerender` makes them again).

## Note on file times

`evaluation/evaluate_nmr_benchmark.py` treats an ensemble as finished only when its `top.pdb` is no older than
its `traj.dcd`, and git does not keep file times. The figure scripts do not use that check, but if you call the
evaluation scripts directly on a fresh clone, run:

```bash
find ../data/figure_data -name '*.top.pdb' -exec touch {} +
```
