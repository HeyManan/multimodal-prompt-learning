Base: github.com/muzairkhattak/multimodal-prompt-learning @ 69bce21ae8eda80ad6187534b2dce09cf6c59e17

Dependency: github.com/KaiyangZhou/Dassl.pytorch @ c61a1b570ac6333bd50fb5ae06aea59002fb20bb

| Component | Origin | What I changed |
| --- | --- | --- |
| Training loop and trainers (MaPLe, IVLP, CoCoOp) | Base repo @ 69bce21 | Unmodified |
| `trainers/zsclip.py` | Base repo @ 69bce21 | Seven added `CUSTOM_TEMPLATES` entries, `"a photo of a {}."`: one per DomainNet style and one for the smoke class |
| `train.py` | Base repo @ 69bce21 | One added line: `import datasets.domainnet_b2n`, which registers the DomainNet classes |
| `.gitignore` | New | Keeps outputs, logs, datasets and checkpoints out of git |
| `CLAUDE.md` | New | Instructions for the coding assistant used in this project |
| `tools/data/common.sh` | New | Download, checksum and image count helpers shared by the download scripts |
| `tools/data/download_domainnet.sh` | New | Downloads the 6 DomainNet styles and the cleaned train/test lists, prints image counts |
| `tools/data/download_eurosat_dtd.sh` | New | Downloads EuroSAT and DTD into the `docs/DATASETS.md` layout; EuroSAT comes from the authors' Zenodo record because the documented host timed out |
| `tools/check_env.py` | New | Prints torch and CUDA versions, runs CLIP ViT-B/16 once on the GPU, loaded through `utils/clip_model.py` |
| `slurm/test_env.sbatch` | New | One GPU, 10 minute GAIVI job that runs the environment check |
| `requirements.txt` | Base repo @ 69bce21 | Replaced its 3 lines with every pip-installed version in `environment_freeze.txt`, plus `wheel`, which `tb-nightly` requires. Later added pyarrow, matplotlib and pytest, and their dependencies, for the style distance and the analysis |
| `environment_freeze.txt` | New | `conda list` export of the environment on GAIVI. It also lists huggingface_hub and its CLI packages (hf-xet, fsspec, inquirerpy, pfzy, prompt_toolkit). These are installed in that environment, but no project code uses them, so they are not in `requirements.txt` |
| `CONTRIBUTIONS.md` | New | This table |
| `docs/ORIGINAL_README.md` | Base repo @ 69bce21 | The base repo's README, moved here unchanged |
| `README.md` | New | Project summary, pinned commits, GAIVI setup, smoke test and how to reproduce the results. The base repo's README is kept at `docs/ORIGINAL_README.md` |
| `tools/data/write_domainnet_notes.py` | New | Generates `data/README.md` from the DomainNet lists |
| `utils/__init__.py` | New | Makes `utils` importable; empty |
| `utils/domainnet.py` | New | DomainNet folder name, styles, the fixed 0-172 / 173-344 split, the class name rule and list reading |
| `tools/data/prepare_domainnet_splits.py` | New | Writes everything in `splits/domainnet/` from the official lists |
| `datasets/domainnet_b2n.py` | New | One registered dataset class per style, plus a smoke-only class with 5 test images per class. Reads only `splits/domainnet/`, applies the fixed class split, and takes class names and the class count from the fixed list, not from train data |
| `configs/datasets/domainnet_b2n_*.yaml` | New | One dataset config per style, plus one for the smoke class |
| `tools/data/check_domainnet_splits.py` | New | Checks the split files against the audit and the official lists, and the dataset classes built from them |
| `splits/domainnet/` | New | Generated: class list, per-class audit, 16-shot train and val files for seeds 1-3, and a fixed test subset per style |
| `data/README.md` | New | Generated notes: cleaned-list choice, fixed base/new split, classes missing from painting, classes with fewer than 16 training images |
| `utils/methods.py` | New | Method registry: trainer, config file, final epoch and Slurm time limit for each method, plus the shot count and seeds |
| `configs/trainers/MaPLe/*_depth12.yaml`, `*_depth1.yaml`, `configs/trainers/IVLP/*_depth9.yaml` | New | Copies of the base repo's MaPLe and IVLP configs; only the prompt depth differs |
| `utils/paths.py` | New | Reads `$DATA` and `$OUTPUT`, lists the DomainNet datasets, builds run, cache and split paths, checks split and cache files exist |
| `utils/logging_setup.py` | New | Logging setup shared by the scripts; re-enables logging after an import disables it |
| `utils/log_parsing.py` | New | Reads correct and total counts from Dassl's `log.txt`, because the log prints accuracy to 1 decimal |
| `utils/run_record.py` | New | Accuracy, harmonic mean, git commit, Slurm job id and writing `results.json` |
| `utils/paper_results.py` | New | The MaPLe paper's Table 3 targets for DTD and EuroSAT |
| `tools/prepare_fewshot_cache.py` | New | Builds the repo's few-shot cache for one dataset and its seeds in one process, then checks the image counts |
| `tools/run_base2new.py` | New | Runs one (method, dataset, seed) by calling `train.py`, without changing it, and writes `results.json`; zero-shot runs `--eval-only` on base and new with a fixed RNG seed; `--smoke` sends results to `$OUTPUT/smoke` for both |
| `tools/submit_runs.py` | New | Expands a group into runs, skips finished ones, and submits one Slurm array per time limit, one after another, so at most 2 jobs run at once |
| `tools/analysis/collect_results.py` | New | Gathers every `results.json` into `results/runs.csv` |
| `tools/analysis/reproduction_table.py` | New | Writes the CSV and Markdown table comparing our results with the paper |
| `utils/results_table.py` | New | Reads `results/runs.csv`, checks for duplicate runs and unequal test sets, sample SD, number formatting and the CSV and Markdown writers, shared by the table scripts |
| `slurm/activate_env.sh` | New | Repository-root check and conda activation, with the rules from `slurm/test_env.sbatch` |
| `slurm/run_one.sbatch` | New | One GPU GAIVI job for one run; also runs as an array from a task file |
| `slurm/submit.sh` | New | Activates the environment and calls `tools/submit_runs.py` |
| `scripts/smoke_test.sh` | New | 10 minute end-to-end test: MaPLe on DTD, seed 1, 1 epoch |
| `scripts/smoke_test_domainnet.sh` | New | 10 minute end-to-end test on the small DomainNet real subset: MaPLe, seed 1, 1 epoch, then ZeroshotCLIP on base and new |
| `utils/distance_measures.py` | New | Frechet distance in float64, with the pytorch-fid sqrtm fallback and a 1e-3 limit on the imaginary part, and the nearest-neighbor cosine distance |
| `tests/test_fd.py` | New | pytest checks of the Frechet distance: zero for identical sets, symmetry, the closed form for diagonal Gaussians, and non-negativity |
| `utils/clip_model.py` | New | Loads frozen CLIP ViT-B/16 through the trainers' `load_clip_to_cpu`, shared by the environment check and the feature extraction |
| `utils/style_distance.py` | New | Settings of the style distance to ImageNet (sample sizes, sample seeds, smoke settings, near/far size), its file locations, and the readers of `results/distance/`, including the secondary NN split |
| `utils/distance_samples.py` | New | Draws the random DomainNet train images and the per-class ImageNet validation rows, and reads ImageNet images from the parquet files one file at a time |
| `tools/distance/extract_features.py` | New | CLIP image features with the trainers' test transform, L2-normalized in float64 and cached in `$OUTPUT/distance/features/`; checks that every method's test input settings match |
| `tools/distance/compute_distances.py` | New | FD and nearest-neighbor distance per style and sample seed; writes `results/distance/fd.csv` and `near_far.json` with the near/far groups and the NN ranking as a robustness check |
| `slurm/style_distance.sbatch` | New | One GPU GAIVI job that runs the feature extraction and the distances; `--smoke` scores 1000 images of one style |
| `utils/domainnet_gaps.py` | New | Selects the DomainNet runs and checks that each is present once, defines the paired HM gaps G1-G6, and checks G2 = G6 + G5 + G1 |
| `tools/analysis/domainnet_tables.py` | New | DomainNet average table (per seed, base and new averaged over the styles, then HM) and per-style table ordered by FD |
| `tools/analysis/domainnet_gap_tables.py` | New | Per-style HM gaps per seed, and the far minus near trend per gap with the 2 SD decision rule and a descriptive Spearman correlation; two secondary trend tables use the nearest-neighbor split with Spearman ρ against NN distance, and the FD split without quickdraw |
| `tools/analysis/domainnet_figures.py` | New | Gap vs FD figures for G1 and G2, one marker shape per style (filled near, open far), with seed SD and FD sample SD as error bars, in PDF (without a creation date, so it regenerates identically) and PNG |
| `results/` | New | Generated by the scripts in `tools/analysis/` and `tools/distance/` from the run results; never edited by hand |

## AI tool declaration

I used Claude Code (Anthropic) to write most of the new code in this repository: the DomainNet split and dataset files, the run and Slurm scripts, the style-distance code and its tests, and the analysis and figure scripts. I gave it the task for each session, reviewed its plans before it wrote code, and answered its design questions. I ran every job on GAIVI myself, checked the outputs, and reran the analysis on the cluster to confirm the tables. I also used Claude (Anthropic) to discuss the paper, refine the research question and experiment design, explain concepts, and review the code and slides. The research question, the choice of methods and ablations, the decision rule, and the interpretation of the results were decided by me, and all reported numbers come from the code in this repository.
