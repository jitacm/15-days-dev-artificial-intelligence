# JSON prediction input

Start from request.json. Required: measurements (all seven original dataset fields). Optional fields may be null or omitted. A minimal request is:

```json
{
  "measurements": {
    "N": 85, "P": 45, "K": 40, "temperature": 24,
    "humidity": 80, "ph": 6.5, "rainfall": 205
  },
  "top_k": 3,
  "explain": true
}
```

Temperature is Celsius, humidity is percent and pH is dimensionless. Rainfall is mm but the original period is unknown; N/P/K are original dataset nutrient ratios with unspecified scale. Do not substitute unrelated lab units or daily weather. Out-of-range and unusual combinations can trigger review. Optional model outputs may independently report missing data, invalid data or review required.

## Additional request fields

- region: state, district, season. Maharashtra seasonal context is bundled; other locations may require sourced data.
- yield_crop: crop name (national data cover banana, cotton, maize and rice). District predictions need region.
- mandi: all six exact series keys State, District, Market, Commodity, Variety and Grade. The bundled source price unit is unknown; price_unit must not be guessed.
- coords: explicit latitude and longitude. Set refresh_weather to true for live data, otherwise only the exact example coordinates are eligible for recorded demo weather.
- irrigation_scenario: crop, stage (initial/development/mid/late), area_hectares, application_efficiency, effective_rain_fraction.
- manual_irrigation: ET0_mm, Kc, effective_rainfall_mm, application_efficiency, area_hectares.
- previous_crop: prior crop name.
- soil_health_card: source, crop, measurements keyed by lab parameter (each contains value, unit, status), optional fertilizer_advisory list (product, amount, unit).
- image_path: local photo, with image_crop set to maize to request the bundled maize experiment.
- faq: question and language (en, hi, mr).
- cost_scenarios: area_hectares, cost_inr_total, yield_kg_per_ha and price_inr_per_kg (each containing low, base, high). Fill using verified assumptions; this calculates scenarios, not a prediction interval.
- seasonal_apy_csv and seasonal_apy_source: official seasonal data file and its source description.
- data: optional user-supplied files (listed below). Paths are relative to the input JSON.
- farm_yield_request: measurements, region, season, crop.
- farm_market_request: market, crop.
- soil_test: optional lab readings for comparison with sourced, compatible local guidelines.

## Optional real-data inputs

The optional measured CSV models require a sibling file named e.g. `regional.csv.metadata.json` containing a meaningful source description and an explicit confirmation that the measurements and units are compatible:

```json
{"source": "documented measurement source", "measurement_compatible": true}
```

This is a schema example, not a substitute for verified provenance.

| data key | CSV schema or purpose |
|---|---|
| regional_csv | Seven predictors, farm_id, region, season, label |
| yield_csv | Seven predictors, farm_id, region, season, crop, yield_kg_per_ha |
| market_csv | date (YYYY-MM-DD), market, crop, price_inr_per_kg; at least 60 regularly spaced daily or weekly observations |
| disease_manifest_csv | image_path, label, plant_id; paths relative to manifest |
| guidelines_json | Sourced local soil and rotation guidelines; inspect src/advanced/agronomy.py for schema |
| knowledge_json | Additional sourced FAQ entries; inspect src/advanced/assistant.py for schema |

Farm model CSVs require at least 30 complete records from at least 5 distinct farms. The disease CSV requires at least 30 distinct images, 5 distinct plants, and 2 classes. Sufficient class coverage in grouped splits is also required. These are implementation minimums, not requirements for reliable field performance. Optional model training runs when the corresponding file is supplied. No synthetic sample CSV is presented as real training data.

## Output

prediction.example.json is an actual output from the bundled historical example; advanced_metrics.example.json is the actual training report from quick mode. Dates are historical, not live. Scores and model outputs should not be interpreted as confidence in actual farm outcomes. Missing optional inputs return explicit unavailable states, not fabricated predictions.
