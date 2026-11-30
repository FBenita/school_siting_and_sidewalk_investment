# Data

The code reads and writes everything under one root folder with two subfolders, `Data/` and `Results/`. This page lists the public sources to download, the derived files published on Zenodo, and where each file goes. The licences are in `../DATA_LICENSE.md`.

## 1. Public sources (download from the publisher)

| File under `Data/` | Source | URL | Downloaded |
| --- | --- | --- | --- |
| `Census/ageb_mza_urbana_<state>_cpv2020_csv.zip`, states 19, 20, 31 and 32 | INEGI, Censo de Población y Vivienda 2020, Principales resultados por AGEB y manzana urbana | https://www.inegi.org.mx/programas/ccpv/2020/ (Datos abiertos) | YYYY-MM-DD |
| `CELU2020/Censo2020_CEU_eum_csv.zip` | INEGI, Censo de Población y Vivienda 2020, Características del Entorno Urbano (table `TR_VIALIDAD_EU_00.csv`) | https://www.inegi.org.mx/programas/ccpv/2020/ (Datos abiertos) | YYYY-MM-DD |
| `MGN/manzanas/2020_1_00_M.zip` | INEGI, Marco Geoestadístico 2020, manzanas | https://www.inegi.org.mx/temas/mg/default.html#Descargas | YYYY-MM-DD |
| `MGN/frentes/2020_1_00_FM.zip` | INEGI, Marco Geoestadístico 2020, frentes de manzana | https://www.inegi.org.mx/temas/mg/default.html#Descargas | YYYY-MM-DD |
| `MGN/servicios/2020_1_00_SIP.zip` and `2020_1_00_SIA.zip` | INEGI, Marco Geoestadístico 2020, servicios con información complementaria (points and areas) | https://www.inegi.org.mx/temas/mg/default.html#Descargas | YYYY-MM-DD |
| `MGN/<any>.zip` holding `*_ent.shp` (optional, maps only) | INEGI, Marco Geoestadístico 2020, áreas geoestadísticas estatales | https://www.inegi.org.mx/temas/mg/default.html#Descargas | YYYY-MM-DD |
| `DENUE/2020_11/denue_00_61_1120_csv.zip` and `denue_00_62_1120_csv.zip` | INEGI, DENUE, edition 11/2020, sectors 61 and 62 | https://www.inegi.org.mx/app/descarga/ (DENUE, historical editions) | YYYY-MM-DD |
| `CONAPO/IMU_2020.xls` (or `IMU_2020.zip`) | CONAPO, Índice de marginación urbana 2020, by AGEB (sheet `IMU_2020`) | https://www.gob.mx/conapo/documentos/indices-de-marginacion-2020-284372 | YYYY-MM-DD |
| `osm/mexico_walk.osm.pbf` | Built by notebook 01 from the Geofabrik extract of Mexico; the snapshot date is written to `mexico_walk.osm.pbf.source.txt` | https://download.geofabrik.de/north-america/mexico.html | see `source.txt` |

The elevation clips (`DEM/<metro>.tif`) come from INEGI, Continuo de Elevaciones Mexicano 4.0 (https://www.inegi.org.mx/app/geo2/elevacionesmex/). They are on Zenodo because the clipping is not part of the code.

If no state layer of the Marco Geoestadístico is found, notebook 11 downloads the states of Mexico from Natural Earth (https://www.naturalearthdata.com/) at run time.

## 2. Derived inputs 

These files are needed to rerun the notebooks from the start and cannot be downloaded again in the same form.

| Folder under `Data/` | Content | Written by |
| --- | --- | --- |
| `metro_areas/` | Boundary of each metropolitan area, one row per municipality. Source: [to be stated] | not built by the code |
| `DEM/` | Elevation clipped to each area | not built by the code |
| `pedestrian_networks_clean/` | Walking network of each area, layers `edges` and `nodes`, and the extraction log | notebook 01 |
| `destinations/` | Public primary school establishments and sites | notebook 02 |
| `block_sides/` | Block sides with the street audit | notebook 03 |
| `network_audit/` | Street audit matched to the network edges | notebook 03 |

The networks are fixed: notebook 01 keeps any network already present in its output folder, so every later step works on the published networks. A network built again from a newer OpenStreetMap extract will differ.

## 3. Intermediate files and results 

| Folder | Content | Written by |
| --- | --- | --- |
| `Data/access/` | Walking times by edge, access by block, school sites with their network node | notebook 04 |
| `Data/validation/` | Comparison with OpenStreetMap and disagreement rates | notebook 05 |
| `Data/instances/` | Instances of the optimisation problem at 15 and 30 minutes | notebook 06 |
| `Results/plans/` | Schools and gaps of every plan | scripts 07 and 10 |
| `Results/tables/` | Tables of every script, one parquet file per area and table | scripts 07 to 10, 12 |
| `Results/figures/` | Maps and figure, PDF and PNG | notebook 11, script 13 |
| `Results/reports/` | One markdown report per step | all steps |

`Results/checkpoints/` is not published. The scripts rebuild it as they run.

## 4. Folder layout

```
<root>/
  Data/
    Census/  CELU2020/  CONAPO/  DENUE/2020_11/  DEM/  metro_areas/  osm/
    MGN/manzanas/  MGN/frentes/  MGN/servicios/
    pedestrian_networks_clean/  destinations/  block_sides/  network_audit/
    access/  validation/  instances/
  Results/
    plans/  tables/  figures/  reports/  checkpoints/
```

The four areas are named `metro_zacatecas_guadalupe`, `metro_oaxaca`, `metro_merida` and `metro_monterrey` in every file name.
