# Public historical data snapshots

These JSON files reproduce the historical source subsets embedded in the complete notebook. They are not refreshed automatically.

| File | Scope |
|---|---|
| national_yield.json | 256 national annual records for selected crops; FAO data processed by Our World in Data, with maize metadata also crediting USDA NASS |
| district.json | 1,632 Indian district/crop annual records from 2010–2017 |
| markets.json | 1,244 selected Nagpur district mandi observations in 2025 |
| disease.json | 136 feature vectors derived from real PlantVillage maize photos, split by the published image/leaf grouping (96 training, 40 test); no raw photos |
| weather.json | Open-Meteo recorded Nagpur example, retrieved 2026-12-29 UTC |
| sources.json | Publishers, original and redistribution URLs, licences and source-specific qualifications |
| manifest.json | Snapshot SHA-256 digests and counts verified by tests |

## Attribution and reuse

- National yield: Our World in Data (CC BY), original FAO data under FAO terms; original tonnes per hectare converted to kg/ha.
- District records: Directorate of Economics & Statistics, Ministry of Agriculture & Farmers Welfare; normalized redistribution referenced in sources.json; NDSAP public-sector data as documented by the redistribution.
- Market records: AGMARKNET, Ministry of Agriculture & Farmers Welfare; compilation and redistribution named in sources.json. Government Open Data License – India per the dataset card. The downloaded file did not encode the price denominator, so no implicit INR/kg conversion is made.
- PlantVillage/Mohanty et al. (2016): selected derived feature vectors under CC BY-SA 3.0. See [licence](https://creativecommons.org/licenses/by-sa/3.0/) and the dataset/source URLs in sources.json.
- Open-Meteo: recorded API snapshot, source and retrieval date in sources.json.
- FAO irrigation and rotation references, India's Soil Health Card guidance, official seasonal APY links and the Maharashtra Government crop calendar are listed in sources.json.

Respect each dataset's own attribution and reuse conditions. The original CropSuggest raw dataset retains its separate Apache-2.0 notice in the parent directory. A source listing is not a guarantee that the underlying dataset represents your farm, season or present market.
