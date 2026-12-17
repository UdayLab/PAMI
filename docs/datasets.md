# Benchmark datasets

Use `datasets.load()` to download a dataset once and get its local file path. The default kind is `transactional`. Use `temporal` for timestamped transactions.

```python
from PAMI import datasets

transactions = datasets.load("Mushroom")
timestamps = datasets.load("Kosarak", kind="temporal")
fuzzy_names = datasets.available(kind="fuzzy")
```

## Available datasets

A check mark means the loader provides that dataset and kind. Use the exact dataset name shown below.

| Dataset | transactional | temporal | utility | fuzzy | spatiotemporal | uncertain |
| --- | --- | --- | --- | --- | --- | --- |
| `Accidents` | ✓ | — | — | — | — | — |
| `Air pollution Japan` | ✓ | ✓ | — | ✓ | ✓ | — |
| `BMS-POS` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `BMS-WebView-1` | ✓ | ✓ | ✓ | — | ✓ | — |
| `BMS-WebView-2` | ✓ | ✓ | ✓ | — | ✓ | — |
| `Chainstore` | ✓ | — | — | — | — | — |
| `Chess` | ✓ | — | — | — | — | — |
| `Connect` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `FAA-accidents_merged` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `FAA-accidents_unmerged` | ✓ | ✓ | — | ✓ | ✓ | — |
| `Foodmart` | ✓ | — | — | — | — | — |
| `Kosarak` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `Mushroom` | ✓ | — | — | — | — | — |
| `PUMSB` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `PUMSB-STAR` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `Retail` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `T10I4D100K` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `T20I6D100K` | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| `T40I10D100K` | ✓ | — | — | — | — | — |

## Sources

- Mushroom, T40I10D100K, and Accidents come from the [FIMI repository](https://fimi.uantwerpen.be/data/). Its Accidents entry covers traffic accidents and includes the source acknowledgment requirements.
- Foodmart and Chainstore use the frequent itemset mining files from the [SPMF collection](https://www.philippe-fournier-viger.com/spmf/index.php?link=datasets.php).
- All other entries come from the [University of Aizu dataset catalog](https://u-aizu.ac.jp/~udayrage/datasets.html).
