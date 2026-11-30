# Where to find each result

All files are in the Zenodo deposit, under `Results/`. Reports are markdown files in `Results/reports/`, one per step, named `report_<step>_<name>_<timestamp>.md`. Tables are parquet files in `Results/tables/`, one per area and table, named `<step>_<metro>_<table>.parquet`. Every report reprints its tables, so the parquet files are needed only to work with the numbers.

## Results the paper refers to the replication materials for

**Results at 30 minutes.** The joint plan at the three budget points with a 30-minute limit is in the report of script 07, section "Checks at the budget points", columns `joint_30_min`, `gap_pct_30_min` and `from_30_min` (table `07_<metro>_checks`). Its schools and gaps are in `Results/plans/07_<metro>_plans.parquet`, rows with `limit` 30. Baseline coverage within 30 minutes is in the report of notebook 04, sections "Share of children within a walking time" and "Why children are not covered". The size of the 30-minute instances is in the report of notebook 06.

**Joint solves over the whole grid of p and L.** The report of script 07, section "Grid of plans" (table `07_<metro>_grid`). One row per number of new schools p (0, 1, 2, 5, 10, 20) and kilometres of new sidewalk L (0, 1, 2, 5, 10, 20, 50), with the joint plan, its bound and gap, schools alone, sidewalk alone, their union, the interaction I and the gain of planning together C.

**Single-budget results.** Two versions. The best plan of the grid within r p + L at most B, for every cost ratio r and budget B, is in the report of script 07, section "One budget" (table `07_<metro>_budget`). The joint model solved directly with r p + L at most B as its only budget is in the report of script 12, section "One budget" (table `12_<metro>_one_budget`).

**Concentration intervals with AGEB clusters.** The report of script 08, section "Concentration of gains" (table `08_<metro>_concentration`). Columns ending in `_ageb` are 95 per cent intervals of the cluster bootstrap by AGEB, and columns ending in `_group` are those of the bootstrap by neighbourhood group. `p_diff_ageb` and `p_diff_group` are the p-values of the difference between the joint plan and the union.

## Other results, by step

| Step | Report section or table | Content |
| --- | --- | --- |
| 01 | `report_01_pedestrian_networks` | Network size, street classes and checks of the inputs |
| 02 | `report_02_schools` | Establishments, sites and comparison with census school locations |
| 03 | `report_03_network_audit` | Match of the street audit to the network and checks of the match distance |
| 04 | `report_04_baseline_access` | Baseline access by walker, coverage by marginalisation degree, concentration index and Moran's I |
| 05 | `report_05_osm_validation`; `Data/validation/audit_osm_disagreement.parquet` | Agreement with OpenStreetMap and disagreement rates used in step 09 |
| 06 | `report_06_instance` | Size of the instances and the children each lever could reach |
| 06b | `report_instance_counts` | Counts before and after the reductions |
| 07 | `07_<metro>_checks` | LP bound, all candidate sites, three route levels, 30 minutes, capacities of 552 and no limit, re-timed coverage |
| 07 | `07_<metro>_schools_two` | Schools alone with all candidate sites and with two per AGEB |
| 07 | `07_<metro>_social`, `07_<metro>_social_schools` | Children gained and new schools by marginalisation degree |
| 07 | `07_<metro>_block_gains`; `Results/plans/07_<metro>_plans.parquet` | Share gained by every block under every grid plan; schools and gaps of every plan |
| 08 | `08_<metro>_degree` | Children gained by marginalisation degree, joint plan against union, with AGEB-cluster intervals |
| 09 | `09_<metro>_summary`, `09_<metro>_scenarios` | Gains of the plans under simulated audit errors |
| 10 | `10_<metro>_floor`; `Results/plans/10_<metro>_plans.parquet` | Cost of the equity floor, most marginalised children reachable, and the plans |
| 11 | `Results/figures/fig_location.pdf`, `fig_example.pdf`; `report_11_maps` | Maps, with the sources and counts behind them |
| 12 | `12_<metro>_ceiling`, `_sequential`, `_new_routes`, `_blocks`, `_seats`, `_one_budget`, `_not_audited`, `_status_km` | Capacity ceiling, sequential planning, routes that depend on new sidewalk, blocks that gain or lose, seats at existing schools, one budget, streets not audited |
| 13 | `Results/figures/fig_strict.pdf`; `report_13_figure_strict` | Joint minus independent selection, reference and strict, with the values drawn |
