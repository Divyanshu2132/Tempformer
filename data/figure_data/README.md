# Figure data

Processed results and the example ensembles the paper figures are drawn from. The scripts in
[`../../figures/`](../../figures) read this folder and nothing else; folder names follow the dataset the runs
used (`temp_sim_dataset/`), so the same code runs on either root.

Figure numbers below are the paper's. Figure 1 is the pipeline drawing, not data.

| Figure | Files |
|---|---|
| 2 — RMSF and conformational spread, example 1jj2J00 | `all_atom_tempformer/mdcath_test250/rmsf_spearman.csv`: RMSF Spearman ρ per test domain, method and temperature; `all_atom_tempformer/mdcath_test250_1000samples/tempformer1000_af_epoch175_min/1jj2J00/`: 1,000-structure ensembles, 320–450 K; `all_atom_tempformer/mdcath_test250_1000samples/reference/1jj2J00_md_reference.npz`: the mdCATH RMSF profiles, Cα coordinates and backbone dihedrals the panels compare against, reduced from the 604 MB mdCATH file by `figures/prepare_mdcath_reference.py` |
| 3 — helix profiles and contact maps, example 1r6bX03 | `all_atom_tempformer/mdcath_test250/alpha_helix_mae.csv`: helix-profile MAE per test domain, method and temperature; `all_atom_tempformer/mdcath_test250/tempformer1000_af_epoch175_min/1r6bX03/`: ensembles, 320–450 K; `filtered_train_data/mdcath_snapshots_1r6bX03.h5`: the mdCATH reference (DSSP of every frame, coordinates of the stored snapshots) |
| 4 — fast folders on their slowest components | `all_atom_tempformer/fast_folding/<protein>.npz`, twelve files: the free-energy surfaces on the MD tICs (MD, generated at the MD temperature, generated at 413 K), the projected AlphaFold template, and the Jensen–Shannon divergences, written by `figures/prepare_fast_folding_tica.py` from the reference trajectories and the 500,000-structure ensembles |
| 5 — melting and point mutations | `all_atom_tempformer/melting/tm_ss_tempformer1000_vs_asamt.csv`: native SS against T, and the apparent Tm (the 0.5 crossing) per protein for Tempformer and aSAMt; `all_atom_tempformer/melting/melting_1000_af/…/{1CN7,1H7M}/`: 420 K ensembles; `all_atom_tempformer/melting/point_mutation/…/{2JWS,2JWS_I24D,HHH_rd1,HHH_rd1_I7P}/`: ensembles, 280–500 K; `case_study/point_mutation/alphafold_structures/`: their ColabFold rank_001 models; `all_atom_tempformer/point_mutation/stability_correlation/`: `evaluation.evaluate_point_mutation` summaries, 320–450 K |
| 6 — NMR ensembles, example 2KCA | `all_atom_tempformer/NMR_benchmark/nmr_benchmark_per_protein.csv`: per-protein rows of `evaluation.evaluate_nmr_benchmark`; `03_NMR_ensemble_benchmark/{fasta,native_ensembles}/`: sequence and NMR models; `all_atom_tempformer/NMR_benchmark/<method>/2KCA/`: the five methods' ensembles; `all_atom_tempformer/NMR_benchmark/figure_2KCA/`: the PyMOL renders and sessions (present, so PyMOL is not run again) |
| 2F, 3D, 5E — structure renders | `structures/`: the PyMOL renders of those panels, made from the ensembles above by `figures/render_structures.py`; the figure scripts pick them up automatically |

Also here: `all_atom_tempformer/EI_full_9d750/`, Tempformer ensembles of full-length Enzyme I at 320 and 379 K.

## Not included

- The full mdCATH trajectories of 1jj2J00 (`mdcath_dataset_1jj2J00.h5`, 604 MB, from
  [mdCATH](https://github.com/compsciencelab/mdCATH)); the reduction above stands in for them.
- The DESRES fast-folding trajectories and the 500,000-structure ensembles behind Figure 4 (tens of GB); the
  twelve `.npz` files stand in for them.
- Model weights, embeddings, training data and the other benchmark sets.

## File times

`evaluation/evaluate_nmr_benchmark.py` treats an ensemble as finished only when its `top.pdb` is no older than
its `traj.dcd`, and git does not keep file times. The figure scripts do not use that check; if you call the
evaluation scripts directly on a fresh clone, run:

```bash
find data/figure_data -name '*.top.pdb' -exec touch {} +
```
