# GEOPAM samples

These files are samples of the GEOPAM databases (Georeferenced Earth-Observation databases for PAttern Mining), built by
`benchmark/build_geopam.py`: the first 200 and the first 400 transactions of every record, without the items whose
support is below half of minSup (see `../../README.md`). For each sample, `_tr`, `_te`, `_ftr` and `_fte` are the
transactional, temporal, fuzzy transactional and fuzzy temporal databases, and `_neighbours` lists the neighbours of every
cell (80 km; 500 km for ENSO).

| Record | Source | DOI |
|---|---|---|
| Wildfire | MODIS MCD14ML active fires | 10.5281/zenodo.25590228 |
| NDVI | MODIS MOD13Q1/MYD13Q1 vegetation index (stress anomalies) | 10.5281/zenodo.25590700 |
| AOD | MODIS MOD04_L2/MYD04_L2 aerosol optical depth | 10.5281/zenodo.25591047 |
| Drought | CRU TS v4.10 precipitation (SPI-3); cells between 0° and 40° E and 35° and 70° N | 10.5281/zenodo.25592733 |
| GSMaP | JAXA GSMaP hourly rainfall over Japan | 10.5281/zenodo.25592954 |
| ENSO | NOAA ERSST v6 sea-surface temperature anomalies (warmSSTA) | 10.5281/zenodo.25595686 |

Licence: CC BY-NC 4.0, the licence of the processed files of the records. Cite the records by their DOIs. The ENSO
neighbourhood file was computed with the corrected neighbourhood program, which also finds the neighbours closer to a
pole; version 1.0 of the ENSO record lacks some of these pairs.
