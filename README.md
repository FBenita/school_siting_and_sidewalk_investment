# Coordinating school siting and sidewalk investment for walking access in four Mexican metropolitan areas

Code for the paper of the same title by Francisco Benita (Tecnológico de Monterrey), submitted to *Computers, Environment and Urban Systems*.

The study asks how many children aged 6 to 11 can be brought within a 15-minute walk of a public primary school when a city builds new schools, new sidewalk, or both under one budget. It covers four metropolitan areas: Zacatecas-Guadalupe, Oaxaca, Mérida and Monterrey. Walking routes count only along streets with a sidewalk, as recorded by the 2020 census street audit, or along streets the audit did not cover. The joint plan is compared with independent, sequential and single-budget plans. The code also measures who gains by urban marginalisation, the cost of an equity floor for the most marginalised children, and how robust the plans are to errors in the sidewalk audit.

This repository holds the code. Inputs, intermediate files and results are in the Zenodo deposit: [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX).

## Repository layout

```
notebooks/   Google Colab notebooks that build the data (01 to 06, 06b) and the maps (11)
scripts/     Python scripts run on a local computer (07 to 10, 12, 13) and common.py
data/        README.md: data sources, licences and the folder layout the code expects
RESULTS.md   where each result referred to in the paper can be found
```

## Data

`data/README.md` lists every source with its URL and licence, and the folder layout. In brief:

- Public sources, downloaded from INEGI, CONAPO and OpenStreetMap (links only): census blocks and population 2020, Marco Geoestadístico 2020, the census street audit (Características del Entorno Urbano 2020), the business directory DENUE (November 2020), the Mexican elevation continuum CEM 4.0, and the urban marginalisation index 2020.
- Derived inputs that cannot be downloaded again in the same form, on Zenodo: the walking networks, the metropolitan boundaries, the elevation clips, the school sites, and the street audit matched to the networks.
- Intermediate files and results, on Zenodo, so that every number can be checked without running the code: `Data/access`, `Data/instances`, `Data/validation`, `Results/plans`, `Results/tables`, `Results/figures` and `Results/reports`.

## Requirements

The notebooks run in Google Colab and install what they need in their first cell (OSMnx, pyogrio, rasterio, xlrd and, in notebook 01, osmium-tool).

The scripts need Python 3.11 and the packages in `requirements.txt`. Scripts 07, 10 and 12 solve mixed-integer programmes with Gurobi and need a licence without size limit; a free academic licence works. Script 07 checks the licence before it starts. Scripts 08, 09 and 13 need no solver. Every report records the versions of Python and of the main packages used.

## Paths

The notebooks and the scripts use the same folder layout, with `Data/` and `Results/` under one root folder.

- Notebooks: the root is `BASE` in the second cell, a folder on Google Drive (`/content/drive/MyDrive/Mexico_walkable_access_optimization`).
- Scripts: the root is `ROOT` in `scripts/common.py`. Every script also accepts `--root "path/to/folder"`. Copy or sync the Drive folder to this root after the notebooks have run.

## Run order

Each step writes its outputs and one markdown report to `Results/reports/`. Run times are for the four metropolitan areas.

| Step | Where | What it does | Approximate run time |
| --- | --- | --- | --- |
| `01_pedestrian_network` | Colab | Walking networks from OpenStreetMap, clipped to each metropolitan area | (fill in) |
| `02_schools` | Colab | Public primary schools from DENUE (code 611122); establishments within 10 m merged into one site | a few minutes |
| `03_street_audit_transfer` | Colab | Census street audit attached to block sides and matched to network edges within 15 m | about 10 minutes once the block-side files exist |
| `04_baseline_access` | Colab | Walking times with slope, baseline coverage within 15 and 30 minutes, relation to marginalisation | (fill in) |
| `05_osm_validation` | Colab | Agreement between the audit and OpenStreetMap sidewalk mapping; disagreement rates | a few minutes |
| `06_instance` | Colab | Sidewalk gaps, candidate sites, routes and block groups of the optimisation problem | about 10 minutes |
| `06b_instance_counts` | Colab | Size of the instances before and after the reductions | under a minute |
| `07_joint_optimisation.py` | local, Gurobi | Joint, schools-alone and sidewalk-alone plans on the grid of budgets; checks; re-timing on the network | several hours |
| `08_who_gains.py` | local | Concentration of gains by marginalisation, with cluster bootstraps | a few minutes |
| `09_audit_robustness.py` | local | Coverage of the plans when the sidewalk audit is wrong at the rates found in notebook 05 | about 20 minutes |
| `10_equity_floor.py` | local, Gurobi | Cost of a floor on the share of the most marginalised children among those gained | several hours |
| `11_maps` | Colab | Location map and one window per metropolitan area | a few minutes |
| `12_coordination_checks.py` | local, Gurobi | Capacity ceiling, sequential planning, seats at existing schools, one budget, streets not audited | several hours |
| `13_figure_strict.py` | local | Joint minus independent selection with streets not audited walkable and not walkable | seconds |

Run the scripts from the `scripts` folder, for example `python 07_joint_optimisation.py`. Every script accepts `--only metro_oaxaca` (or any other area) to process some areas only. Scripts 10 and 12 load `07_joint_optimisation.py`, and 12 also loads `09_audit_robustness.py`, so all scripts must stay in the same folder.

## Notes on the computation

Every solve of scripts 07, 10 and 12 stops at a time limit of 600 seconds or at a relative gap of 0.01 per cent, whichever comes first. Script 10 gives Oaxaca 3,600 seconds. Each table reports the gap of every solve. A solve that stops at the time limit depends on the speed of the computer, so a rerun on another machine can return a different plan with a similar value; the reports also give the deterministic work units of Gurobi.

The root relaxation is solved by the dual simplex method, except in Oaxaca, where the dual simplex root does not finish within the time limit and the primal simplex method is used.

Scripts 07, 09, 10 and 12 save every solve or scenario under `Results/checkpoints/` as soon as it finishes, so a run that stops starts again where it stopped. Delete the checkpoint folder of an area to compute it again. Script 07 also skips an area whose report `Results/reports/07_<metro>.md` exists.

The random draws are seeded: notebook 04 with 20201, script 08 with 20260 and script 09 with 20261.

## Licences

Code: MIT (`LICENSE`). Data on Zenodo: see `DATA_LICENSE.md`. The walking networks are derived from OpenStreetMap, © OpenStreetMap contributors, and are available under the Open Database License.

## Citation

Benita, F. (2026). Coordinating school siting and sidewalk investment for walking access in four Mexican metropolitan areas. Submitted to *Computers, Environment and Urban Systems*.

Code and data: Benita, F. (2026). Replication materials. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX
