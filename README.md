# POD-based full-field reconstruction and sensor optimisation for dieless sheet metal forming

Code for building a Proper Orthogonal Decomposition (POD) reduced-order model of a dieless sheet metal
forming process (two rotating cones and a crease wheel), reconstructing the full displacement field of the
sheet from a few sensor nodes (gappy POD), and optimising the number and placement of these sensor nodes.

The FE dataset has 130 LS-DYNA simulations with 7,950 sheet nodes and 21 time steps each.

## Repository layout

| Folder | Content |
|---|---|
| `pod_reconstruction/` | Data extraction from LS-DYNA, POD basis, gappy-POD reconstruction from sparse nodes, noise sensitivity, sparse-node predictors and paper figures. See `pod_reconstruction/README.md`. |
| `sensor_optimisation/` | Sensor number and placement as a design optimisation problem: QDEIM, greedy forward selection and a genetic algorithm, joint choice of sensors and POD modes (Pareto front), noise robustness and end-to-end validation with a Random Forest. |

## Method in short

1. **POD basis.** Snapshots of the displacement field (3N values per time step) from the training cases,
   mean removed, method of snapshots: `u ≈ ū + Φ_R a`.
2. **Gappy POD.** From the displacements `u_s` at k sensor nodes:
   `â = (Φ_sᵀ Φ_s + λI)⁻¹ Φ_sᵀ (u_s − ū_s)`, `û = ū + Φ_R â`, with λ = 1e-8.
3. **Sensor optimisation.** `min |S|` subject to `J_CV(S, R) ≤ ε`, where `J_CV` is the five-fold
   cross-validated reconstruction RMSE on the design cases and `ε` the accuracy of the manual 177-node set.
   Solved with the ε-constraint approach for k ∈ {6 … 40} and R ∈ {10, 15, 20, 30}.
4. **Evaluation.** 26 test cases that are never used for any choice; condition number κ(Φ_s), sensor noise,
   and an end-to-end test where a Random Forest predicts the sensor values from the forming inputs.

## Running the sensor optimisation

```bash
pip install -r requirements.txt
export POD_DATA_DIR=/path/to/npz_cases_full      # Windows PowerShell: $env:POD_DATA_DIR="C:\path\to\npz_cases_full"
cd sensor_optimisation
python s01_baseline.py        # manual reference sets (73 edge nodes, 177 edge + trajectory nodes)
python s02_greedy_qdeim.py    # QDEIM and greedy selection
python s03_ga.py              # genetic algorithm (parallel, about 150 s per run and core)
python s04_evaluate.py        # test-set evaluation, noise study, final sensor sets
python s05_end_to_end.py      # Random Forest -> gappy POD
python s06_figures.py         # figures
python s07_framework_fig.py   # framework schematic
```

Results are written to `results/` and figures to `figures/` in the repository root (both ignored by git).

Each `case_<id>.npz` file contains `X0` (7950×3 initial coordinates), `U` (21×7950×3 displacements, m),
`time` (21), `angles` (21×2 cone angles) and `node_ids`.

## Data

The FE simulation data belong to an industrial project and are not included. The code runs on any set of
`.npz` files with the structure above.

## Related publications

- A. Kheirandish, M. Jonsson, M. Tarkian. Time-dependent surrogate modeling for metal sheet deformation using
  random forests for a dieless sheet metal forming process. *Production Engineering* 20, 37 (2026).
  https://doi.org/10.1007/s11740-026-01426-6
- A. Kheirandish, M. Jonsson, M. Tarkian. Spatio-temporal graph neural network surrogate modeling for
  predicting sheet metal deformation in a novel forming process. *IOP Conf. Ser.: Mater. Sci. Eng.* 1342,
  012058 (2026).
- A. Kheirandish, M. Jonsson, E. Ghane. Sparse-sensor proper orthogonal decomposition reduced-order model for
  a novel dieless sheet metal forming process (2026).
- Optimization of sparse sensor number and placement for POD-based full-field reconstruction in dieless sheet
  metal forming. Submitted to SPS 2027.
