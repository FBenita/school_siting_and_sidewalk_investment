# Licences of the data

This file covers the data published on Zenodo with this repository. The code is under the MIT licence (`LICENSE`).

## Files derived from OpenStreetMap: Open Database License 1.0

The walking networks are built from OpenStreetMap data, © OpenStreetMap contributors, and are available under the Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/. See https://www.openstreetmap.org/copyright.

The following files hold records of the network at the level of street edges or nodes, and are therefore released under the ODbL 1.0, with attribution "© OpenStreetMap contributors":

- `Data/pedestrian_networks_clean/<metro>_pedestrian.gpkg`
- `Data/network_audit/<metro>_edge_audit.parquet`, `<metro>_side_match.parquet` and `<metro>_sidewalk_by_distance.parquet`
- `Data/access/<metro>_edge_times.parquet`
- `Data/validation/<metro>_osm_sidewalk_comparison.parquet`
- `Data/instances/<metro>_T<limit>_gaps.parquet` and `<metro>_T<limit>_gap_edges.parquet`

Anyone who publicly uses an adapted version of these files must share it under the ODbL as well.

## Files derived from INEGI and CONAPO data

The census blocks, block sides, street audit, business directory and elevation data come from the Instituto Nacional de Estadística y Geografía (INEGI) and are used under the Términos de Libre Uso de la Información del INEGI (https://www.inegi.org.mx/inegi/terminos.html), which allow copies, adaptations and redistribution with credit to INEGI as the source. The urban marginalisation index comes from the Consejo Nacional de Población (CONAPO) and is published as open data of the Government of Mexico under the Términos de Libre Uso MX.

Files derived from these sources should credit them as follows:

- `Data/DEM/<metro>.tif`: INEGI, Continuo de Elevaciones Mexicano 4.0, clipped to each metropolitan area.
- `Data/block_sides/<metro>_block_sides.gpkg`: INEGI, Marco Geoestadístico 2020 (frentes de manzana) and Censo de Población y Vivienda 2020, Características del Entorno Urbano.
- `Data/destinations/<metro>_destinations.gpkg`: INEGI, Directorio Estadístico Nacional de Unidades Económicas (DENUE), November 2020.
- `Data/metro_areas/<metro>.gpkg`: [source of the metropolitan boundaries, to be stated].
- Block-level fields in `Data/access/<metro>_block_access.parquet` and `Data/instances/`: INEGI, Censo de Población y Vivienda 2020, and CONAPO, Índice de marginación urbana 2020.

## All other derived tables and results: CC BY 4.0

Tables, reports and figures that hold no edge-level OpenStreetMap records, including `Results/tables`, `Results/reports` and `Results/figures`, are released under the Creative Commons Attribution 4.0 International licence (https://creativecommons.org/licenses/by/4.0/). Please cite the Zenodo deposit and the paper (see `README.md`).
