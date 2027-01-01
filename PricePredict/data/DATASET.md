# Housing Prices Dataset

[Local CSV](raw/dataset.csv) · [Project guide](../README.md)

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) · M Yasser H, Kaggle · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The file has no age, exact location or property ID. Each row describes a residential property with a recorded price. The included file is the unchanged Housing.csv under a local filename. The publisher does not establish currency, area units, valuation date or geographic scope.

| Property | Value |
|---|---|
| Records | 545 |
| Columns | 13 including target |
| Model inputs | All 12 source fields; five-input comparator retained |
| Predictors | 5 numeric field counts/area and 7 categorical amenity/furnishing fields |
| Target | `price` |
| Labels | Continuous price. No discrete target categories. |

| Field | Type | Meaning and units |
|---|---|---|
| price | integer | Recorded price in source units, target |
| area | integer | Property area in source units |
| bedrooms | integer | Bedroom count |
| bathrooms | integer | Bathroom count |
| stories | integer | Number of storeys |
| mainroad | text | Main road access, yes/no |
| guestroom | text | Guest room, yes/no |
| basement | text | Basement, yes/no |
| hotwaterheating | text | Hot water heating, yes/no |
| airconditioning | text | Air conditioning, yes/no |
| parking | integer | Parking spaces |
| prefarea | text | Preferred area flag, yes/no |
| furnishingstatus | text | furnished, semi-furnished or unfurnished |


## Coverage and quality

No blank cells. The original five-input baseline excludes amenities; all other learned models encode the seven categorical fields. A high price may reflect location or amenities not represented by the available inputs. The model can extrapolate to implausible values and cannot establish the market price of a particular home.

## Exploration

Inspect the area range and compare parking counts before deciding whether a large home is exceptional.

## Preprocessing ideas

Check units and investigate unusual area values before encoding amenities. Preserve the source file. Keep derived tables under `data/processed/` and document their units and transformations.

## Attribution

Credit M Yasser H, Kaggle for [Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset). The transformations for this copy are described above. Retain source and licence information with redistributed copies. A model estimate in source units, not a property valuation.

## Updated experiment

The unchanged source table is split by exact predictor groups before fitting. The delivered run uses 325 training, 112 validation and 108 test rows; see processed/split_manifest.csv. All 12 source predictors entered the main model. Regression remains the primary continuous task; an optional separate classification experiment bins prices using training-only terciles. See the project guide for real measured results.
