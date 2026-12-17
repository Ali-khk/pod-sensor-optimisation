# Python Code Package — POD Surrogate for STILFOLD Forming Process

This package contains all Python scripts used to produce the results in the paper "Sparse-sensor proper orthogonal decomposition reduced-order model for a novel dieless sheet metal forming process" (Kheirandish, Jonsson and Ghane, 2026).

## Overview

The pipeline has five stages, organised into numbered subfolders. Stages are run in order; each later stage depends on outputs of earlier ones.

```
01_data_extraction/      # Read FEM .d3plot files into compact .npz archives
02_pod_pipeline/         # Build the POD basis and validate reconstruction
03_sensitivity_analysis/ # Find the breakeven sensor accuracy threshold σ*
04_trajectory_models/    # Train and compare MLP / LSTM / 1D-CNN predictors
05_paper_figures/        # Generate all figures and result tables for the paper
```

## Software requirements

- Python 3.11
- NumPy 1.26
- SciPy 1.13
- scikit-learn 1.4
- PyTorch 2.2 (CPU is sufficient; GPU works too)
- ANSYS DPF 2024 R1 (only for the data-extraction stage)
- Matplotlib 3.8
- Pillow (for animation GIFs)

Install everything with:

```bash
pip install numpy scipy scikit-learn torch matplotlib pillow ansys-dpf-core
```

## How the pipeline runs

The dataset starts as a folder of LS-DYNA `.d3plot` files (one per simulation case, 130 cases total) and ends with the paper figures and JSON result tables.

```
LS-DYNA .d3plot files
        |
        | extract_full_sheet_to_npz.py  (Stage 1)
        v
case_<id>.npz files (one per case)
        |
        | build_pod_basis.py            (Stage 2)
        v
POD basis (mean field + modes + singular values)
        |
        |---> validate_pod_edges_oracle.py  -- POD reconstruction accuracy
        |---> validate_pod_edges_plus_trajectory.py
        |
        | trajectory_noise_sensitivity.py   (Stage 3)
        v
Breakeven threshold σ* = 0.64 mm
        |
        | trajectory_model_comparison.py    (Stage 4)
        v
MLP / LSTM / 1D-CNN comparison with bias-variance decomposition
        |
        | final_paper_results.py            (Stage 5)
        v
All paper figures (fig01–fig06), JSON tables, and GIF animations
```

---

## Stage 1: Data extraction

**Folder:** `01_data_extraction/`

This stage reads LS-DYNA result files and produces a compact `.npz` archive per simulation, containing the initial nodal coordinates, the displacement field at all time steps, the cone rotation angles, and the node IDs.

| Script | Purpose |
|---|---|
| `extract_full_sheet_to_npz.py` | The version used to generate the final dataset. Uses ANSYS DPF to read the d3plot, extracts sheet nodes by node-ID range (4211–12160), computes cone angles by signed-angle projection, and saves one `case_<id>.npz` per simulation. **This is the one to run.** |
| `extract_d3plot_to_npz.py` | An earlier version that used the `lasso-python` library instead of DPF. Kept for reference but superseded by the DPF version. |

**Output:** A folder of `case_<id>.npz` files. Each archive contains:
- `X0` — initial coordinates, shape (7950, 3)
- `U` — displacement field, shape (21, 7950, 3) for 21 time steps
- `time` — time-step array, shape (21,)
- `angles` — cone angles, shape (21, 2) for left and right
- `node_ids` — node IDs from the FEM mesh
- `case_id` — integer case identifier

---

## Stage 2: POD pipeline

**Folder:** `02_pod_pipeline/`

This stage builds the POD basis from training snapshots and validates reconstruction quality.

| Script | Purpose |
|---|---|
| `build_pod_basis.py` | Loads all training `.npz` files, builds the snapshot matrix, computes the POD basis via the snapshot method (small Gram matrix eigendecomposition), and saves the basis with its singular values and cumulative energy. |
| `validate_pod_edges_oracle.py` | Reconstructs the held-out test cases using 73 boundary nodes as oracle sensors. Reports the headline result of 0.31 mm RMSE at R = 15. Produces the per-case error breakdown. |
| `validate_pod_edges_plus_trajectory.py` | Same as above but with 73 edges + 72 trajectory sensors, giving the oracle floor of 0.20 mm. Used as the upper bound for the sensitivity analysis. |

**Key result of this stage:** 0.31 mm mean RMSE on 26 held-out test cases, 99.6% energy in 3 modes, κ(Φ_s) = 6.4 at R = 15.

---

## Stage 3: Sensitivity analysis

**Folder:** `03_sensitivity_analysis/`

This stage measures how much sensor prediction error the POD reconstruction can tolerate before it degrades below the edges-only baseline.

| Script | Purpose |
|---|---|
| `trajectory_noise_sensitivity.py` | Injects Gaussian noise of varying scale σ into the trajectory sensor values, holding edge sensors at their oracle values. Sweeps σ from 10⁻⁵ to 10⁻² m with 8 noise realisations per level. Computes the breakeven threshold σ* by log-linear interpolation. |

**Key result of this stage:** Breakeven threshold σ* = 0.64 mm. Any upstream learned predictor must achieve RMSE below this threshold for the augmented pipeline to beat the edges-only baseline.

---

## Stage 4: Trajectory prediction models

**Folder:** `04_trajectory_models/`

This stage trains learned models to predict the trajectory-node displacements from cone-angle inputs and tests whether any of them can meet the σ* = 0.64 mm threshold.

| Script | Purpose |
|---|---|
| `train_trajectory_mlp_and_validate.py` | Trains a feed-forward MLP to predict 72 trajectory-node displacements from cone-angle features. Early exploration that identified the input-information bottleneck. |
| `trajectory_with_final_oracle.py` | Diagnostic experiment: adds the final-position oracle as an input feature to test whether the model can use additional information. Showed that even with the oracle, the time-evolution prediction is non-trivial. |
| `train_edge_lstm_and_eval_pod.py` | Trains an LSTM with prev-position input on the edge-node prediction task. Evaluates in both teacher-forced and autoregressive modes. Showed the exposure bias problem: TF 6 mm, AR 41 mm. |
| `train_edge_lstm_scheduled_sampling.py` | Adds scheduled sampling to the LSTM training to address exposure bias. Confirmed that the bottleneck is not exposure bias but rather the input information itself. |
| `train_edge_lstm_no_prev.py` | Variant of the LSTM without the prev-position input feature, so that teacher-forced and autoregressive evaluation are identical. Confirmed the same plateau at 30+ mm RMSE. |
| `trajectory_model_comparison.py` | **The main script for the paper's Section 5.2.** Trains MLP / LSTM / 1D-CNN with multiple seeds on the same trajectory-prediction task, applies the bias-variance decomposition, ranks them by end-to-end POD reconstruction RMSE, and produces the comparison figure. |
| `physics_guided_trajectory_and_animation.py` | Early exploration that combined a learned model with the physics-derived kinematic relation s = |θ_L|/k. Provides the calibration of k = 372 deg/m used in the paper. |

**Key result of this stage:** All three architectures plateau at 22–33 mm RMSE, more than 30× above σ*. Bias-variance analysis shows that bias² accounts for over 97% of MSE in every architecture. Direct dataset check confirms that 37 cases with cone angles within ±2° span 245 mm in trajectory outcomes.

---

## Stage 5: Paper figures and tables

**Folder:** `05_paper_figures/`

This stage runs the full pipeline end-to-end and produces all figures and tables used in the paper.

| Script | Purpose |
|---|---|
| `final_paper_results.py` | The reproducible all-in-one script. Builds the POD basis, performs the rank sweep, generates per-node error maps, runs the noise sensitivity sweep, produces the per-case test breakdown, and saves all six paper figures (fig01–fig06), the result-summary JSON (`table01_results_summary.json`), and the GIF animations for best/median/worst test cases. |

**Outputs:**
- `fig01_singular_value_decay.png` — POD spectrum (Figure 4 in paper)
- `fig02_rmse_vs_R.png` — RMSE and conditioning vs basis rank (Figure 5)
- `fig03_per_node_error_map.png` — spatial distribution of residual error (Figure 7)
- `fig04_noise_sensitivity.png` — noise sensitivity curve and σ* (Figure 8)
- `fig05_input_ambiguity.png` — input-information completeness diagnostic (Figure 10)
- `fig06_per_case_rmse.png` — per-case test set results (Figure 6)
- `table01_results_summary.json` — all numerical results in machine-readable form
- `gifs/case_<id>_<label>.gif` — best/median/worst case animations

---

## Configuration

Each script has a config block at the top with all hyperparameters and paths. Common parameters used throughout the paper:

```python
CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))  # Output of Stage 1
RANDOM_SEED = 42
TEST_FRACTION = 0.20
VAL_FRACTION = 0.10
R_HEADLINE = 15
LAMBDA_RIDGE = 1e-8
```

The 73 edge node IDs are hardcoded in each script that needs them (see `EDGE_NODE_IDS` list). They are kept in the fixed order used for snapshot stacking.

---

## How to reproduce the paper results from scratch

1. Run Stage 1 (`extract_full_sheet_to_npz.py`) on the LS-DYNA `.d3plot` files to produce `case_<id>.npz` archives.
2. Set the environment variable `POD_DATA_DIR` to the folder of `.npz` files (default: `data/npz_cases_full`).
3. Run `final_paper_results.py`. This produces every figure and number used in Sections 4 and most of Section 5 of the paper.
4. Run `trajectory_model_comparison.py` (Stage 4). This produces the model-comparison figure and table for Section 5.2 and Section 5.3.

Total runtime: about 15 minutes on a CPU (most of the time is the model-comparison training).

---

## Notes for the supervisor

A few things worth knowing about the development process:

- The pipeline went through several iterations before settling on the structure above. Earlier attempts at trajectory prediction (the MLP, the LSTM with prev-position input, the scheduled-sampling LSTM, the no-prev LSTM) are kept in the package because they document how the input-information bottleneck was identified. They are not all needed to reproduce the paper, but they show the diagnostic reasoning behind the bias-variance analysis in Section 5.
- The headline POD result (0.31 mm RMSE) was reproduced consistently across all runs and is robust to changes in random seed, train-test split fraction, and minor changes in the edge-node selection.
- The breakeven threshold of σ* = 0.64 mm is specific to the chosen sensor set and POD basis. If the sensor set changes, this threshold must be recomputed.
- All numbers reported in the paper match the JSON output of `final_paper_results.py` (`table01_results_summary.json`) and the JSON output of `trajectory_model_comparison.py` (`comparison_summary.json`).
- The work was carried out with the assistance of Claude (Anthropic) for drafting and code generation. All technical content, design decisions, results, and conclusions are the authors' own and have been verified by the authors.
