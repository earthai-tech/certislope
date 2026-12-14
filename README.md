# CertiSlope

**Certified chance-constrained design of open-pit slopes: rigorous limit-analysis bounds on random groundwater scenarios**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data DOI](https://img.shields.io/badge/data-10.5281%2Fzenodo.25116109-1f6feb.svg)](https://doi.org/10.5281/zenodo.25116109)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.11-3776ab.svg)](#installation)

---

## Why this exists

Probabilistic slope design asks a simple question: which combination of
wall angle, drains and pumping keeps the probability of failure below
an admissible value, at the lowest cost? Answering it means computing a
factor of safety for every design under hundreds of scenarios of ground
properties, rainfall and groundwater level. Each of those factors comes
from a finite-element model, and its discretization error can be as
large as the effects being studied. Yet most probabilistic analyses
treat every computed factor as exact.

This code takes a different route. Finite-element limit analysis gives a
**rigorous lower bound** on the factor of safety. When that bound
already reaches the required value, the design–scenario pair is
**certified safe**, whatever the mesh. Counting the pairs that are not
certified gives each design an upper bound on its failure probability,
and a Clopper–Pearson limit turns it into a statement about the
scenario distribution. Numerical error can therefore delay the
acceptance of a design, but it can never cause it.

Only uncertified pairs are refined on finer meshes, and scenarios are
evaluated in blocks so that designs with a settled verdict stop
receiving simulations. The repository applies the procedure to a 60 m
saprolite pit wall in a tropical weathering profile: 24 designs, 128
scenarios, transient unsaturated groundwater flow, a seasonal water
table, design storms, horizontal drains and a head-limited well.

<p align="center">
  <img src="docs/workflow.png" width="560"
       alt="Certified design workflow: design space, groundwater state,
            certified lower bounds and design verdicts against cost">
</p>
<p align="center"><em>The certified workflow on the benchmark: design
space, one computed groundwater state, lower bounds of one design over
128 scenarios, and the risk bound of all 24 designs against cost.</em></p>

## Highlights

- **Transient groundwater model.** A 2-D mixed-form Richards finite-element
  solver with van Genuchten–Mualem soils, an atmospheric
  infiltration/seepage boundary, a pressure-activated drain sink and a
  head-limited well that cannot pump from a dry screen.
- **Random ground.** Anisotropic Matérn random fields of conductivity,
  cohesion and friction angle per horizon, by truncated Karhunen–Loève
  expansion (95 % of the variance), averaged over each element.
- **Rigorous stability bounds.** Lower- and upper-bound finite-element
  limit analysis with Mohr–Coulomb and zero-tension second-order cones,
  solved with [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs);
  the strength-reduction factor is bracketed by a false-position search.
- **Certified decisions.** Pair classification from the lower bound,
  Clopper–Pearson acceptance of each design, least-cost selection.
- **Cheap certification.** Refinement only where it can change a
  verdict, and block-wise scenario evaluation with early withdrawal.
- **Comparison with practice.** Simplified Bishop analysis on the same
  groundwater fields.
- **Traceable.** Every Slurm script and task list that produced the
  results, with file hashes and a run ledger.

## Repository layout

<details>
<summary><b>Show the folder tree</b></summary>

```
certislope/
├── pipeline/                 the study code, as run on the cluster
│   ├── pit_model.py          geometry, materials, meshes
│   ├── pit_population_v2.py  scenario generator (KL fields, storms)
│   ├── gen_population_main.py  the 128-scenario population
│   ├── pit_hydraulics_v3.py  Richards finite-element solver
│   ├── pit_devices_v3.py     drain and well terms
│   ├── pit_fela.py           lower/upper-bound limit analysis
│   ├── run_pit_case_v3.py    one design–scenario pair
│   ├── make_tasks_v3.py      block design of the scenario evaluation
│   ├── collect_v3.py         collection of case results
│   ├── refine_v3.py          refinement of uncertified pairs
│   ├── hpc/  lists/          Slurm scripts and submitted task lists
│   ├── fix_d00s000/ fix_nan/ fix_strict/
│   │                         code versions of the corrective reruns;
│   │                         fix_strict/lb_cert.py = final certification
│   ├── bishop/               simplified Bishop on the stored fields
│   ├── heave_maps/           pit-floor uplift ratio maps
│   └── paper_stats/          statistics from the stored case results
├── verification/
│   ├── mms_pit_solver.py     manufactured-solution test of the solver
│   └── gl_mesh_study.py      Griffiths–Lane slope, mesh study of bounds
├── figures/                  plotting scripts (PDF, SVG, EPS, PNG)
│   ├── paths.py              where the data are read (DATA_DIR)
│   └── stats/                summary statistics quoted in the text
├── docs/                     workflow figure, note on edited paths
├── requirements.txt  environment.yml
└── LICENSE  CITATION.cff
```

The files in `pipeline/` are kept byte-identical to the files that ran,
so their SHA-256 matches the run ledger. The only exceptions are the
job scripts in which cluster paths were replaced by placeholders such
as `<PYTHON_ENV>` and `<DEPS_DIR>`. They are listed in
[`docs/SCRUBBED_FILES.txt`](docs/SCRUBBED_FILES.txt).

</details>

## Installation

Python 3.9 or later. With pip:

```bash
git clone https://github.com/earthai-tech/certislope.git
cd certislope
python -m pip install -r requirements.txt
```

<details>
<summary><b>Install with conda instead</b></summary>

```bash
conda env create -f environment.yml
conda activate certislope
```

</details>

## Getting the data

The data live in the Zenodo record
[10.5281/zenodo.25116109](https://doi.org/10.5281/zenodo.25116109).
It holds the scenario population, the result of every design–scenario
pair, the certification tables, the Bishop comparison, the verification
results, the run ledger and the data behind every figure. Download and
unpack it into `data/` at the repository root, or anywhere else and
set `DATA_DIR` (default `./data`).

<details>
<summary><b>Expected folder structure and <code>DATA_DIR</code></b></summary>

```
certislope/
└── data/
    ├── data/       population, case results, certification, ...
    ├── figures/    plotting data
    └── RUNS_v3.md  run ledger with job ids and hashes
```

To keep the data elsewhere:

```bash
export DATA_DIR=/path/to/unpacked/zenodo/record   # PowerShell: $env:DATA_DIR = "..."
```


</details>

## Quick start (laptop)

After installing and unpacking the data into `data/` (sections above),
one figure takes two commands:

```bash
cd certislope/figures
python fig02_lbcert_designs.py    # writes PDF, SVG, EPS and PNG
```

<details>
<summary><b>Redraw the figures (seconds each)</b></summary>

```bash
cd figures
python fig01_certified_workflow.py   # certified workflow
python fig02_lbcert_designs.py       # design verdicts
python fig_bishop.py                 # Bishop vs certified bounds
```

</details>


<details>
<summary><b>Recompute the certification (about a minute)</b></summary>

From the stored case results. The output is identical to `data/data/lbcert_20261212/`:

```bash
D=${DATA_DIR:-$PWD/data}/data
cd pipeline/fix_strict
python lb_cert.py --main $D/cases_main \
  --extra $D/cases_refined $D/cases_audit_strict_refined \
          $D/cases_audit_strict_coarse \
  --out lbcert_out
```

</details>


<details>
<summary><b>Run one design–scenario pair from scratch</b></summary>

This takes minutes to a
few hours on one core with 8 GB, and is shown for design 1 (25°, well,
no drain) and scenario 0:

```bash
cd pipeline/fix_strict
cp ${DATA_DIR:-../../data}/data/population/population_main.npz .
python run_pit_case_v3.py --population population_main.npz \
  --design 1 --scenario 0 --h-surface 2 --grading .5 --h-max 12 \
  --tol .02 --max-adapt 0 --spinup-years 30 --psi 0 --out results/main
```

The population can also be rebuilt from its seeds:
`python pipeline/gen_population_main.py popmain`.

</details>

## Full reproduction (Slurm cluster)

<details>
<summary><b>Show the cluster workflow</b></summary>

The study ran as single-core Slurm array jobs, one design–scenario pair
per task:

```bash
cd pipeline
sbatch --array=0-767%96 --export=ALL,LIST=lists/main_block1.txt hpc/main_v3.sbatch
```

The later blocks, the refinement runs (`hpc/refine_v3.sbatch`), the
corrective reruns (`fix_nan/`, `fix_strict/`) and the Bishop comparison
(`bishop/bishop_v3.sbatch`) follow in the order, with the exact
commands, given in the run ledger `RUNS_v3.md` of the Zenodo record.
Replace `<PYTHON_ENV>` and `<DEPS_DIR>` in the job scripts by your
Python environment and an optional extra site directory. The main
study used about 4300 core-hours.

</details>

## Results to scripts

<details>
<summary><b>Which script produces which result</b></summary>

| Result | Script | Data (`$DATA_DIR/...`) |
|---|---|---|
| Certified workflow figure | `figures/fig01_certified_workflow.py` | `figures/data_lbcert_20261212/` |
| Solver verification figure | `figures/fig_verification.py` | `figures/data_paper_stats/` |
| Groundwater response figure | `figures/fig_hydraulics.py` | `figures/data_paper_stats/` |
| Design-verdict figure | `figures/fig02_lbcert_designs.py` | `figures/data_lbcert_20261212/` |
| Pit-floor heave figure | `figures/fig03_heave_scenarios.py` | `figures/data_heave_maps/` |
| Bishop comparison figure | `figures/fig_bishop.py` | `figures/data_bishop_20261212/` |
| Design table: accepted designs, risk bounds, cost | `pipeline/fix_strict/lb_cert.py` | `data/cases_*` |
| Statistics in the text | `figures/stats/*.py`, `pipeline/paper_stats/` | `figures/data_paper_stats/` |
| Verification (manufactured solution, mesh study) | `verification/*.py` | `data/verification/` |

</details>

## Software

<details>
<summary><b>Versions used for the published results</b></summary>

The cluster runs used Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1,
Clarabel 0.11.1, Shapely 2.1.2, triangle 20250106 (mesh generation),
pandas 3.1.1 and Matplotlib 3.10.9. The
figures and the local verification used Python 3.9.13, NumPy 1.26.4,
SciPy 1.10.0, pandas 2.1.3, Matplotlib 3.5.3 and Clarabel 0.11.1.

</details>

## Citation

The article describing the method is in preparation. Until it appears,
please cite the code and data record
([10.5281/zenodo.25116109](https://doi.org/10.5281/zenodo.25116109)).

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@misc{kouadio2026certified,
  author    = {Kouadio, Kouao Laurent and Koffi, Berenger and
               N'Dri, Koffi Alexis and Okaingni, Jean-Claude and
               Gnoleba, Serge Pac{\^o}me D{\'e}guine},
  title     = {{CertiSlope} data: certified chance-constrained design
               of open-pit slopes with rigorous limit-analysis bounds},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0},
  doi       = {10.5281/zenodo.25116109},
  url       = {https://doi.org/10.5281/zenodo.25116109}
}
```

</details>

GitHub also reads [`CITATION.cff`](CITATION.cff) ("Cite this repository").

## Authors

- Kouao Laurent Kouadio, [ORCID 0000-0001-7259-7254](https://orcid.org/0000-0001-7259-7254)
- Berenger Koffi, [ORCID 0000-0002-4835-2975](https://orcid.org/0000-0002-4835-2975)
- Koffi Alexis N'Dri
- Jean-Claude Okaingni
- Serge Pacôme Déguine Gnoleba

Institut National Polytechnique Félix Houphouët-Boigny (INP-HB),
Yamoussoukro, and Direction Régionale des Mines et de la Géologie de
Yamoussoukro, Côte d'Ivoire.

## Acknowledgements

All simulations ran on the national supercomputer of the Centre
National de Calcul de Côte d'Ivoire (CNCCI).

## License and contact

The code is released under the [MIT licence](LICENSE). The data in the
Zenodo record are under CC BY 4.0.

Questions, bug reports and suggestions are welcome through
[GitHub issues](https://github.com/earthai-tech/certislope/issues).
