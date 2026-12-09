# Experiment entry points

Run all commands from the repository root. The configuration files
`1D/src/config.py` and `2D/src/config.py` define defaults. The historical artifacts
may use overrides: consult `PROVENANCE.md` and the per-run metadata before
attempting an exact historical rerun. In particular, the documented historical
2D learning rate differs from the current default.

| Problem | Training | Evaluation |
|---|---|---|
| Singular power, 1D | `1D/scripts/train_singular.py` | `1D/scripts/eval_singular.py` |
| Transmission Helmholtz, 1D | `1D/scripts/train_helmholtz.py` | `1D/scripts/eval_helmholtz.py` |
| Arctangent layer, 2D | `2D/scripts/train_arctan.py` | `2D/scripts/eval_arctan.py` |
| Conforming L-shape, 2D | `2D/scripts/train_lshape.py` | `2D/scripts/lshape_phase_e_eval.py` |
| Advection–diffusion, 2D | `2D/scripts/train_advdiff.py` | `2D/scripts/eval_advdiff.py` |
| Advection–diffusion–reaction, 1D | `1D/scripts/train_adr.py` | Included in the training driver |

The Experiment 6 driver accepts `--p 2 --seed 0` and an optional `--smoke`.
For the original five families, each training entry accepts `--protocol val --p 2 --seed 0`; use degree 2 or 3 and
seeds 0 through 3 for the research protocol. Inspect `--help` for checkpoint,
output, mesh-level and optional solver arguments. These are full runs, not smoke
checks. No convergence rates or historical training results were re-established
by repository preparation.

Example of a reduced evaluation using a retained checkpoint:

```bash
python 1D/scripts/eval_helmholtz.py --p 2 --seed 0 \
  --checkpoint data_results/helmholtz/p2/checkpoints/p2_seed0/checkpoint_final.npz \
  --test-cs data_results/helmholtz/p2/test_cs_p2_seed0.npy \
  --N-levels 32 --max-cs 1 --output-dir outputs/helmholtz_smoke
```

The revised L-shape runs use [the phase E job script](slurm_v3/lshape_phase_e.sbatch),
the independent [hp-FEM reference](references_v3/lshape_energy_ngsolve.csv)
and [the V1 policy](data_results_v3/lshape/v1_policy.csv). The legacy
`references/reference_lshape.pkl` has a known Dirichlet boundary defect.
Use the independent energy reference to reproduce the revised tables.

The preserved Slurm scripts are optional templates: activate the desired Python
environment, create the log directory before submission, and supply your own
account/partition to `sbatch`. They retain historical numerical flags and resource
requests. Slurm submission was not tested.

Additional implementations include nonparametric comparisons
(`scripts/compare_nonparametric_1d.py`, `scripts/compare_nonparametric_2d.py`)
and the arctan FDM solver (`--solver fdm`). These variants are not
interchangeable with the five historical table pipelines. The Helmholtz
contrast-extrapolation and loss-denominator side studies are archived in
`archive/helmholtz_side_studies/` (their data stay in `data_results/`).

## Revision v3: per-instance comparison and computational cost (Experiment 1)

The per-instance comparison of Section 5.1 runs Algorithm 1 on both objectives with
`1D/scripts/loss_ablation_1d.py --part alg1 --adam-eps 1e-20` (template
`slurm_v2/alg1_1d.sbatch` with `ADAM_EPS=1e-20`). The Ritz energy uses an accurate
load vector, checked by `1D/tests/test_ritz_energy_precision.py`. The results are in
`data_results_v2/icelake/loss_ablation_v3/`; the prescribed-accuracy timings of
Table 6 and their provenance are in `data_results_v2/icelake/prescribed_accuracy_eps20/`.

The cost scaling of Section 5.7 times one online prediction, one iteration of
Algorithm 1 and one training step per sample for N = 2, ..., 4096:

```bash
python 1D/scripts/cost_scaling_1d.py --degrees 2 --out data_results_v2/icelake/cost_scaling/cost_scaling_1d_p2.csv
python 1D/scripts/cost_scaling_fig.py --csv data_results_v2/icelake/cost_scaling/cost_scaling_1d_p2.csv \
  data_results_v2/icelake/cost_scaling/cost_scaling_1d_p3.csv --out-dir figures/cost_scaling
```

`slurm_v2/cost_scaling_1d.sbatch` runs one array task per degree with the
environment of the Table 6 timings. The stored CSVs come from Hyperion job 8570387
(Intel Xeon Platinum 8362, four cores).

Sign convention: the code maps the saturated network output `q` to element sizes
through `h_min + scale * softmax(q)` (`1D/src/nonparametric/knots.py`), so larger
outputs give larger elements. The revised paper calls the network output a
mesh-density field and writes Eq. (27) with `softmax(-q)`, so that larger values
give smaller elements. The two conventions differ only by the sign of the last
network layer and give identical meshes.
