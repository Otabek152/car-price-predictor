# Tashkent Used-Car Price Estimator

Course project for SOC4040 Artificial Intelligence (Fall 2026), Inha University in Tashkent.
Author: U2210105 Karimov Otabek

A machine learning app that estimates the asking price of a used car in Tashkent, in USD, from five inputs: car model, year, mileage, fuel type and transmission. It also shows a likely price range and compares the car with real listings.

## Results

Five models were trained on the same 80% of the data and scored on the same hidden 20%.

| Model | MAE (USD) | Median % error | R² |
|---|---|---|---|
| Linear regression from scratch (saved model) | $2,173 | 7.3% | 0.906 |
| Linear regression (Ridge) | $2,241 | 8.4% | 0.897 |
| Random forest (200 trees) | $2,509 | 10.2% | 0.918 |
| Decision tree (depth 8) | $4,539 | 17.7% | 0.798 |
| Baseline (always the mean price) | $11,866 | 62.8% | -0.106 |

MAE is the average error in dollars. Median % error is the typical error relative to the price. R² is the share of price variation explained (1 is perfect).

The from-scratch linear model has the lowest average and median error, so it is the model saved in `model.pkl`. Ridge is almost identical, which confirms that the from-scratch implementation is correct. The random forest has the highest R² (fewer very large misses) but a larger typical error.

## Files

| File | What it does |
|---|---|
| `cars_raw.csv` | Raw collected listings |
| `common.py` | Cleaning function `clean()` and the from-scratch linear regression class |
| `train.py` | Cleans the data, trains and compares five models, saves `results.csv` and `model.pkl` |
| `app.py` | Streamlit app that loads `model.pkl` (it does not retrain) |
| `requirements.txt` | Python packages needed |
| `model.pkl` | The saved best model, with its results table and error spread |
| `results.csv`, `clean.csv` | Outputs written by `train.py` |

## How to run

Open a terminal (cmd on Windows) inside the project folder, then:

```
py -m pip install -r requirements.txt
py train.py cars_raw.csv
py -m streamlit run app.py
```

Step 2 is only needed to rebuild `model.pkl`; the repository already contains it, so you can go straight to step 3. The app opens in the browser at http://localhost:8501. Use the same Python for all three commands (on macOS or Linux, use `python3` instead of `py`).

## Data

- About 1,000 public listings collected from avtoelon.uz and olx.uz with a browser script, checked against the totals shown on the sites.
- 6 brands (Chevrolet, BYD, Kia, Hyundai, Zeekr, LI) and 35+ models; years 1994 to 2026; prices about $1k to $135k.
- Columns: `brand_model`, `year`, `mileage_km`, `fuel`, `transmission`, `price_usd`, `source`, `date_collected`.
- These are asking prices, not final sale prices.

## Method

1. **Cleaning** (`clean()` in `common.py`): lowercase and strip text, convert numbers, drop missing values and duplicates, keep plausible values (year 1990 to 2026, price $1,000 to $300,000, mileage up to 1,000,000 km), and remove seller typos such as cars two or more years old with under 1,000 km.
2. **Features**: `age` (2026 minus year) and `mileage_km` as numbers; `brand_model`, `fuel` and `transmission` one-hot encoded (unknown categories ignored).
3. **Target**: the logarithm of the price, so errors behave like percentages.
4. **Split**: 80% train, 20% test, `random_state=42`.
5. **Models**: baseline (mean price), Ridge, linear regression from scratch, decision tree (depth 8), random forest (200 trees).
6. **From-scratch model**: numpy implementation of linear regression. It standardises features and learns the weights by gradient descent (learning rate 0.05, 3,000 epochs, L2 penalty 0.001).
7. **Final model**: the best model by MAE is refit on all data and saved to `model.pkl`. The price range shown in the app is about one standard deviation of the test errors.

## App

The Streamlit app has three tabs:

- **Estimate price**: choose brand, model, year, mileage, fuel and transmission; get an estimate, a likely range, warnings for unusual inputs, nearby real listings and a chart.
- **Compare cars**: compare up to three cars side by side.
- **About the model**: the results table, listings per brand and the limitations.

## Limitations

- Asking prices, not sale prices.
- Car condition (scratches, repairs, options) is not used, because those columns were empty.
- BYD has fewer and less balanced listings than the other brands.
- The data was collected in one period and will age as the market changes.

## Use of AI and earlier version

I used an AI assistant (Claude) to help write the code, the presentation and the report. I chose the topic, directed and checked the data collection, ran the training, tested the app and can explain how every part works.

An earlier version of this project used Chevrolet listings only. It was later extended to six brands, and the earlier version's files were replaced by the current ones.
