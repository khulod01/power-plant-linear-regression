# Predicting Power Plant Output from Temperature (Simple Linear Regression)

Machine Learning course, midterm project.

## Research question

A combined cycle power plant produces less electricity on hot days. Temperature is known in advance from weather forecasts.

**Can we predict the plant's hourly electrical output (PE) from the ambient temperature (AT) alone, using simple linear regression?**

## Data

- **Source:** UCI Machine Learning Repository, *Combined Cycle Power Plant* (Tüfekci, 2014).
- **File:** `data/Folds5x2_pp.xlsx`
- **Size:** 9,568 hourly readings collected over six years (2006–2011), with no missing values.
- **Used:** AT, the temperature in °C, as the input x; PE, the electrical output in MW, as the target y.

## Method

1. Load the data and keep AT and PE.
2. Split the data: 80% train (7,654 rows) and 20% test (1,914 rows), `random_state=42`.
3. Compute the least squares line **on the training data only**:
   - α₁ = Sxy / Sxx
   - α₀ = ȳ − α₁ · x̄
4. Predict the test data and measure R², RMSE and MAE.

**Why these formulas?** They come from minimizing the sum of squared errors J(α₀, α₁) = Σ(yᵢ − α₀ − α₁xᵢ)². Setting ∂J/∂α₀ = 0 and ∂J/∂α₁ = 0 gives exactly the two formulas above.

## Example by hand (first 5 hours)

| # | AT (x) | PE (y) |
|---|---|---|
| 1 | 14.96 | 463.26 |
| 2 | 25.18 | 444.37 |
| 3 | 5.11 | 488.56 |
| 4 | 20.86 | 446.48 |
| 5 | 10.82 | 473.90 |

- x̄ = 15.386, ȳ = 463.314
- Sxy = −585.43, Sxx = 252.51, Syy = 1391.69
- r = −585.43 / √(252.51 × 1391.69) = **−0.988**
- α₁ = −585.43 / 252.51 = **−2.318**
- α₀ = 463.314 − (−2.318)(15.386) = **498.98**
- Line: **PE = 498.98 − 2.318 · AT**
- On these 5 points: SSres = 34.43, R² = 1 − 34.43 / 1391.69 = 0.975, RMSE = 2.62, MAE = 2.07

Python applies the same formulas to all 7,654 training rows.

## Results (full data)

| | Value |
|---|---|
| Correlation r (train) | −0.948 |
| Fitted line | **PE = 497.15 − 2.177 · AT** |
| R² (test) | **0.90** |
| R² (train) | 0.90 |
| RMSE (test) | 5.38 MW |
| MAE (test) | 4.28 MW |

![results](results.png)

- Each +1 °C lowers output by about **2.2 MW**.
- Temperature alone explains about **90%** of the variation in output.
- The average error is about 4.3 MW, around 1% of a typical output of 454 MW.
- Train R² is about equal to test R², so the model does not overfit.

## Conclusion and future work

Yes: temperature alone predicts the plant's output well (test R² = 0.90). In future work, I would add the other weather variables (V, AP, RH) in a multiple linear regression.

## How to run

```bash
pip install -r requirements.txt
python midterm.py
```

The script prints the results and saves `results.png`.

## Reference

Tüfekci, P. (2014). *Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods.* International Journal of Electrical Power & Energy Systems, 60, 126–140.
