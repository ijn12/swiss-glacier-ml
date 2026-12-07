# swiss-glacier-ml

Glacier outline segmentation on swisstopo historical orthophotos (1940s–2023), and
transient snowline mapping on Sentinel-2 (2017–present), for Swiss glaciers.

Status: data access layer done; no model yet.

## Objectives

**A. Outlines.** Train a segmentation model on recent orthophotos with Swiss Glacier
Inventory (SGI) labels, apply it to all available flight epochs, and derive per-glacier
area and front position time series.

- Evaluation on spatially held-out glaciers (generalisation across space) and on
  SGI1973 with 1970s imagery (generalisation across time, RGB → greyscale).
- Independent check of front retreat against GLAMOS in-situ length-change records.

**B. Snowline.** Classify snow / firn / ice on Sentinel-2 L2A for each scene in the
melt season, extract the transient snowline altitude, and compare the end-of-season
value with the GLAMOS equilibrium-line altitude (ELA) and annual mass balance.

## Data

| Source | Content | Access | Terms |
|---|---|---|---|
| swisstopo SWISSIMAGE Zeitreise | Orthophotos, 0.1–0.5 m, BW to 1999, RGB from 2000 | WMS `ch.swisstopo.swissimage-product`, `TIME=<year>` | Open government data, attribution "© swisstopo" |
| swisstopo metadata layer | Flight year, GSD and colour mode per map sheet | `api3.geo.admin.ch` identify, `ch.swisstopo.swissimage-product.metadata` | as above |
| GLAMOS SGI 1850/1931/1973/2010/2016 | Glacier outlines (LV95) | doi.glamos.ch | Scientific / non-commercial use with citation |
| GLAMOS tables | Length change (156 glaciers), mass balance and ELA (44), geodetic volume change | doi.glamos.ch | as above |
| Sentinel-2 L2A (phase B) | 10–20 m multispectral | Copernicus Data Space, Planetary Computer | Copernicus open licence |

GLAMOS and swisstopo data are downloaded at runtime and not redistributed here.

### Notes on the imagery

- The WMS time dimension is a *display year*: for year Y each map sheet shows its most
  recent flight at or before Y. A single display year can therefore combine several
  flight years (e.g. display year 2023 at Rhonegletscher: 33 sheets flown 2023,
  17 flown 2021). Acquisition years are resolved per pixel from the sheet footprints
  (`imagery.flightyear_raster`); epochs are selected per glacier by area share
  (`imagery.epochs`).
- At Rhonegletscher this yields 16 epochs with ≥ 95 % coverage between 1959 and 2023,
  at intervals of 1–16 years.
- Flight month is not part of the metadata. Seasonal snow cover varies strongly between
  epochs (see figure) and has to be handled as a quality flag or modelled explicitly.

### Notes on the labels

- SGI2016 outlines carry a per-glacier acquisition year (2013–2018) and are matched to
  the orthophoto epoch of the same flight year.
- The inventories differ in method and minimum mapped size (SGI2010: 944 km², SGI2016:
  961 km² total), so area differences between inventories are not purely glacier change.
- SGI1973 has no per-glacier date; the nearest epochs are typically 1-4 years apart.

![Rhonegletscher epochs](docs/figures/first_look_B43-03.png)

*Rhonegletscher (B43-03), six of 16 epochs, resampled to 2 m. Red: SGI outline where
the inventory year is within 4 years of the flight year. Imagery © swisstopo; outlines
GLAMOS SGI2010, SGI2016.*

## Layout

```
src/swiss_glacier_ml/
  config.py     paths, CRS (EPSG:2056), endpoints
  labels.py     SGI inventories and GLAMOS tables
  imagery.py    epoch metadata, per-pixel flight year, WMS orthophoto fetch
scripts/
  download_labels.py
  first_look.py   epochs + outlines for one glacier
docs/figures/
```

## Setup

```bash
uv sync
uv run python scripts/download_labels.py
uv run python scripts/first_look.py B43-03 --res 2
```

Requires Python 3.12. Training targets PyTorch on Apple Silicon (MPS).

## Citation of data

- GLAMOS (2020). Swiss Glacier Inventory 2016, release 2020. doi:10.18750/inventory.sgi2016.r2020
- Müller, F., Caflisch, T., Müller, G. (1976). Firn und Eis der Schweizer Alpen (Gletscherinventar). ETH Zürich. doi:10.18750/inventory.sgi1973.r1976
- Fischer, M., Huss, M., Barboux, C., Hoelzle, M. (2014). The new Swiss Glacier Inventory SGI2010: relevance of using high-resolution source data in areas dominated by very small glaciers. Arctic, Antarctic, and Alpine Research 46(4), 933–945. doi:10.18750/inventory.sgi2010.r2010
- Mannerfelt, E. S. et al. (2022). Halving of Swiss glacier volume since 1931 observed from terrestrial image photogrammetry. The Cryosphere 16, 3249–3268. doi:10.18750/inventory.sgi1931.r2022
- GLAMOS (2025). Swiss Glacier Length Change, release 2025. doi:10.18750/lengthchange.2025.r2025
- GLAMOS (2026). Swiss Glacier Mass Balance, release 2026. doi:10.18750/massbalance.2026.r2026
- Orthophotos: © swisstopo, SWISSIMAGE Zeitreise.

## License

Code: MIT. Data: see terms above.
