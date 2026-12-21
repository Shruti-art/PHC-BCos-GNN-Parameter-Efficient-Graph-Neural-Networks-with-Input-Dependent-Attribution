# PHC-BCos-GNN

Code for every table and figure of the main paper and the supplementary material.

## Run

```bash
pip install -r requirements.txt
bash reproduce.sh            # train, explain, build all tables and figures, check them against the paper
bash reproduce.sh tables     # only build the tables and figures from results already in experiments/
```

One part only: `LEVEL=node_level SIZE=large bash reproduce.sh`.  Parallel runs: `JOBS=4 GPUS="0 1 2 3" bash reproduce.sh`.
`tables/check_paper_tables.py` recomputes every number of the paper tables from the results and prints any difference.

## Layout

All code, job lists and configuration files are in `code/`; the paths below are relative to `code/`.
`reproduce.sh` sets `PHC_ROOT` to `code/` and runs everything from there; run outputs go to `code/experiments/` and `code/outputs/`.

| Folder | Contents |
|---|---|
| `jobs/node_level/small`, `jobs/node_level/large` | run commands for Cora, CiteSeer, PubMed, Cornell, Texas / Flickr, ogbn-arxiv (33 / 3482 jobs) |
| `jobs/link_level/small`, `jobs/link_level/large` | run commands for PubMed, Roman-empire, Amazon-ratings / ogbl-collab, ogbl-ddi (21 / 3582 jobs) |
| `jobs/graph_level/small`, `jobs/graph_level/large` | run commands for MUTAG, PROTEINS / ogbg-molhiv (351 / 530 jobs) |
| `jobs/30_summaries.sh` | builds every table and figure from the run results |
| `small_benchmarks/`, `experiments/orig_code/`, `link/` | models and training for the small datasets |
| `step68_ogbn_arxiv.py`, `step88_flickr.py`, `step69_ogbl_collab.py`, `step87_ogbl_ddi.py`, `additional-eval/` | models and training for the large datasets |
| `frozen_full.py`, `frozen36.py`, `phc_eval/` | exact split (feature contributions and offset), edge scores, explainers, metrics |
| `step1*.py`, `step8*.py`, `step9*.py`, `experiments/*/scripts/` | fidelity, stability, robustness, cost and sweep runs |
| `tables/` | table builders and the check against the paper |

Job file names start with the stage: 09-13 training, 20-24 explanation and evaluation, 25-26 figures.
`09_train_small_models.txt` trains the small-dataset models in the folders the fidelity scripts read them from
(`small_benchmarks/`, `additional-eval/link-level/`).
The alignment scores written by the training scripts are not used in the paper; all fidelity values come from `step110_*.py`.
Each job line is `name|command`, run from `code/` by `run_jobs.py`.

## Tables and figures

| Paper item | Built by (jobs/30_summaries.sh) |
|---|---|
| Table I | `python3 step108b_frozen_summary.py` |
| Tables S4, S9 | `python3 step110b_compare.py` |
| Tables S4, S9 | `cd experiments && python3 ../tables/make_t36_fid_new.py` |
| Table II (Flickr, ogbl-ddi, ogbl-collab) | `python3 step97b_summary.py --dataset ddi` |
| Table II | `python3 step97b_summary.py --dataset flickr` |
| Table II | `python3 step97b_summary.py --dataset collab` |
| Table II (ogbn-arxiv) | `python3 step104b_arxiv_stab_tables.py` |
| Table II (ogbg-molhiv) | `python3 step90b_combined.py` |
| Table II (ogbg-molhiv, 10 seeds) | `python3 step107c_molhiv_stab10_tables.py` |
| Table S10 | `python3 step66_ogbg_nobudget.py --stage report` |
| Table II (MUTAG, 10 seeds) | `python3 step100f_mutag10_tables.py` |
| Table II (Fid columns) | `cd experiments && python3 ../tables/make_stability_fid_orig_rm.py` |
| Table S5 | `python3 step80_two_ds.py --summarize` |
| Table IV (PROTEINS) | `python3 step101b_cost_fid_table.py` |
| Table IV | `python3 step102b_cost_tables.py --dataset molhiv` |
| Table IV | `python3 step102b_cost_tables.py --dataset PROTEINS` |
| Table IV | `python3 experiments/cost_large_eq/scripts/a_extra_cols.py` |
| Tables III, S7, S8 | `python3 experiments/diag_large_runs/scripts/summary.py` |
| Table S8 (links, IG) | `python3 experiments/gpu_extra/scripts/summary_extra.py` |
| Table S6 (nodes) | `python3 experiments/cost_large_eq_gpu/scripts/summary_gpu.py` |
| Table S6 (links) | `python3 experiments/cost_link/scripts/summary.py` |
| Fig. 3 | `python3 experiments/b_sweep_plot/scripts/summary_plots.py` |
| Fig. S2 | `python3 experiments/b_sweep_plot2/scripts/summary_plots.py` |
| Fig. S1 data | `python3 experiments/n_sweep_plot/scripts/summary_plots_n.py` |
| Fig. 2 data | `python3 experiments/n_sweep_molhiv/scripts/summary_plots_mol.py` |
| Figs. 2, S1 | `python3 experiments/n_sweep_params/scripts/params_from_ckpt_v3.py` |
| Fig. S1 | `python3 experiments/n_sweep_params/scripts/figS1_regen.py` |
| Fig. S3 | `python3 experiments/plot_fid_sparsity.py` |
| Fig. S4 | `python3 experiments/fig7_large/scripts/fig7_plot.py --scores experiments/fig7_large/scores --out outputs/fig7` |

Third-party explainers (IDEA, GraphSHAP-IQ) are fetched by `setup_third_party.sh`; commits used: `third_party_commits.txt`.
