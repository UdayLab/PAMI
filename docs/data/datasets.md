# Benchmark datasets

Use `datasets.load()` to download a dataset once and get its local file path. The default kind is `transactional`. Use `temporal` for timestamped transactions.

```python
from PAMI import datasets

transactions = datasets.load("Mushroom")
timestamps = datasets.load("Kosarak", kind="temporal")
fuzzy_names = datasets.available(kind="fuzzyTransactional")
```

## Available datasets

A check mark means the loader provides that dataset and kind. Use the exact dataset name shown below.

| Dataset | transactional | temporal | utility | externalUtility | fuzzyTransactional | fuzzyTemporal | georeferencedTransactional | georeferencedTemporal | uncertain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Accidents` | ✓ | — | — | ✓ | — | — | — | — | — |
| `aerosolOpticalDepth` | — | — | — | — | — | — | ✓ | ✓ | — |
| `Air pollution Japan` | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| `BMS-POS` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `BMS-WebView-1` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `BMS-WebView-2` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `Chainstore` | ✓ | — | — | — | — | — | — | — | — |
| `Chess` | ✓ | ✓ | — | ✓ | — | — | — | — | ✓ |
| `Connect` | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| `FAA-accidents_merged` | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| `FAA-accidents_unmerged` | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| `Foodmart` | ✓ | — | — | — | — | — | — | — | — |
| `globalDrought` | — | — | — | — | — | — | ✓ | ✓ | — |
| `japan_minRain1` | ✓ | ✓ | — | — | ✓ | ✓ | ✓ | ✓ | — |
| `Kosarak` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `Kosarak-dedup-x10` | — | ✓ | — | — | — | — | — | — | — |
| `Kosarak-x10` | — | ✓ | — | — | — | — | — | — | — |
| `modisAOD` | ✓ | ✓ | — | — | — | — | — | — | — |
| `modisEVI` | ✓ | ✓ | — | — | ✓ | ✓ | — | — | — |
| `modisNDVI` | ✓ | ✓ | — | — | ✓ | ✓ | — | — | — |
| `modisWildfire` | ✓ | ✓ | — | — | ✓ | ✓ | — | — | — |
| `Mushroom` | ✓ | — | — | — | — | — | — | — | — |
| `pollution_15` | ✓ | ✓ | — | — | ✓ | ✓ | — | — | — |
| `PUMSB` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `PUMSB-STAR` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `Retail` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `Retail-x10` | — | ✓ | — | — | — | — | — | — | — |
| `soramame` | — | — | — | — | — | — | ✓ | ✓ | — |
| `T10I4D1000K` | — | — | — | ✓ | — | — | — | — | — |
| `T10I4D100K` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `T10I4D100K-x10` | — | ✓ | — | — | — | — | — | — | — |
| `T20I1000D1M` | — | ✓ | — | — | — | — | — | — | — |
| `T20I6D100K` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| `T40I10D100K` | ✓ | — | — | — | — | — | — | — | — |
| `vegetationIndex` | — | — | — | — | — | — | ✓ | ✓ | — |
| `WebDocs` | — | ✓ | — | — | — | — | — | — | — |
| `wildFire` | — | — | — | — | — | — | ✓ | ✓ | — |

!!! warning "Kosarak-x10 repeats items"

    270 of the 9.9 million lines of `Kosarak-x10` list an item more than once, so the algorithms refuse it ([rule 5](rules.md#rules-for-every-type)). Use `Kosarak-dedup-x10` instead.

## Sources

- Mushroom, T40I10D100K, and Accidents come from the [FIMI repository](https://fimi.uantwerpen.be/data/). Its Accidents entry covers traffic accidents and includes the source acknowledgment requirements.
- Foodmart and Chainstore use the frequent itemset mining files from the [SPMF collection](https://www.philippe-fournier-viger.com/spmf/index.php?link=datasets.php).
- All other entries come from the [University of Aizu dataset catalog](https://u-aizu.ac.jp/~udayrage/datasets.html).
