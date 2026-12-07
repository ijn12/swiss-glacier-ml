# swiss-glacier-ml

Glacier outline segmentation on swisstopo historical orthophotos (1940s–2023), and
transient snowline mapping on Sentinel-2 (2017–present), for Swiss glaciers.

Status: first model trained (preliminary results below); input ablation pending.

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

## Preliminary results (run `gray_dem`)

U-Net (ResNet-34 encoder, ImageNet init), inputs: greyscale orthophoto, elevation, slope;
1 m resolution, 512 px crops; 24 epochs, bf16 on Apple M5 Pro (~45 min).
Training data: 786 tiles of 2.048 km (3,118 km² valid), SGI2016 labels matched to the
orthophoto of the same flight year; spatial split by 10.24 km blocks (train/val/test
436/133/217 tiles).

Binary glacier (ice ∪ debris-covered ice), pixel metrics pooled over tiles, valid pixels only:

| Evaluation set | Tiles | Model IoU | Model P / R | Persistence IoU | Persistence P / R |
|---|---|---|---|---|---|
| SGI2016, spatial test blocks | 217 | 0.866 | 0.928 / 0.928 | – | – |
| SGI1973 (BW, flights 1971–75), test blocks | 293* | 0.753 | 0.857 / 0.861 | 0.658 | 0.972 / 0.671 |
| SGI1973, all blocks | 293 | 0.759 | 0.849 / 0.877 | 0.678 | 0.979 / 0.687 |
| SGI2010 (RGB, flights 2009–11), test blocks | 786* | 0.814 | 0.846 / 0.955 | 0.836 | 0.910 / 0.911 |
| SGI2010, all blocks | 786 | 0.862 | 0.887 / 0.969 | 0.855 | 0.938 / 0.907 |

\* tiles in the full set; the test-block subset is smaller. Persistence: SGI2016 mask used
as prediction for the earlier date.

Observations:
- 1973: the model exceeds persistence by 0.10 IoU, mainly through recall (0.86 vs 0.67),
  i.e. it recovers ice that is absent in 2016. Whether elevation/slope inputs (present-day
  surface) bias this is tested by the `gray` ablation.
- 2010: the model does not beat persistence on test blocks; recall is high (0.955) and
  precision lower (0.846). Between 2010 and 2016 the true change is small, so persistence
  is a strong baseline; false positives (candidate: seasonal snow) dominate. Not yet analysed.
- Debris-covered ice IoU on validation: 0.34.

Rhonegletscher time series (9 epochs with ≥ 90 % image coverage of the ROI):

![Rhonegletscher area](docs/figures/series_B43-03.png)

![Rhonegletscher outlines](docs/figures/outlines_B43-03.png)

Within the same ROI, model areas are within 0.3 km² of SGI2010 and SGI2016; 1977 is
0.6 km² below SGI1973. Epoch-to-epoch scatter is about ±0.5 km² (1986, 1993). Known
artefacts: straight outline segments where the ROI is not fully covered by the epoch
(areas are computed on covered pixels only, so they are biased low when coverage < 100 %).
Interactive version: `docs/anim/B43-03.html`.

## Next steps

1. Input ablation (`gray`, `rgb_dem`) and evaluation of all runs.
2. Error analysis for SGI2010 false positives (snow vs. ice; inventory differences).
3. Gap filling from adjacent epochs for incomplete coverage; area uncertainty per epoch.
4. Front position along SGI2016 centerlines vs. GLAMOS length change for all 156 monitored glaciers.
5. Phase B: Sentinel-2 snowline.

## Layout

```
src/swiss_glacier_ml/
  config.py      paths, CRS (EPSG:2056), endpoints
  labels.py      SGI inventories and GLAMOS tables
  imagery.py     epoch metadata, per-pixel flight year, WMS orthophoto fetch
  dem.py         swissALTI3D via STAC
  dataset.py     training/evaluation tiles
  split.py       spatial block split
  torchdata.py   memory-mapped tile cache, crops, augmentation
  model.py       U-Net, loss, sliding-window inference, metrics
  timeseries.py  per-glacier inference over all epochs
scripts/
  download_labels.py, build_dataset.py, build_eval_inventory.py, cache_tiles.py
  train.py, run_overnight.sh, evaluate.py
  predict_glacier.py, plot_series.py, first_look.py, qa_tiles.py
docs/figures/, docs/anim/
```

## Setup

```bash
uv sync
uv run python scripts/download_labels.py
uv run python scripts/build_dataset.py          # ~15 min, ~9 GB
uv run python scripts/build_eval_inventory.py 1973 --tol 2
uv run python scripts/build_eval_inventory.py 2010 --tol 1
uv run python scripts/cache_tiles.py             # ~25 GB uncompressed arrays
uv run python scripts/train.py --name gray_dem --channels gray,elev,slope
uv run python scripts/evaluate.py gray_dem
uv run python scripts/predict_glacier.py --run gray_dem B43-03
uv run python scripts/plot_series.py B43-03 --bg-res 6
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
