# Credit cycle early-warning model
# Credit cycle early-warning model

Can macroeconomic conditions today predict corporate credit stress 18 months ahead?

**Short answer:** bank lending standards lead credit deterioration by about six quarters — but no model tested here beats a naive persistence forecast out of sample.

## The question

Delinquency rates are lagging indicators. By the time they rise, the cause is a year or more in the past. This project tests which observable conditions move first, and whether they carry enough information to forecast.

Forward-looking credit loss estimation is an IFRS 9 / CECL requirement, so this is a miniature of work banks staff teams to do.

## Data

Six series from FRED, 1990 Q2 to 2026 Q3 — 146 quarters.

| Series | Code | Role |
|---|---|---|
| Delinquency rate, business loans | `DRBLACBS` | Target |
| Net % of banks tightening C&I standards | `DRTSCILM` | Predictor |
| Baa corporate spread | `BAA10Y` | Predictor |
| Yield curve slope (10y − 2y) | `T10Y2Y` | Predictor |
| Unemployment rate | `UNRATE` | Predictor |
| Industrial production | `INDPRO` | Predictor |

The credit spread was originally the ICE BofA high-yield OAS. FRED now carries only a rolling three-year window of that series after a licensing change, so the Baa spread was substituted — less sensitive to stress, but with 40 years of history. The substitution likely cost predictive power.

## Method

1. Collapse all series to quarterly averages, merge on date.
2. Correlate each predictor against delinquency at lags of 0–8 quarters to identify lead times.
3. Fit OLS at the identified horizon, implemented directly in numpy.
4. Test out of sample: fit on 1990–2015, forecast 2016–2026, compare against a naive persistence forecast.

## Results

**Only one indicator leads.** Lending standards correlate 0.60 with delinquency at a six-quarter lag, strengthening with distance. The other four peak at lag 0 — coincident indicators, describing the present rather than forecasting it.

![Lead-lag correlations](lead_lag.png)

**In-sample fit was misleading.** The five-variable regression gave R² = 0.68 with a strongly significant coefficient on lending standards (t = 8.7). But unemployment and the yield curve carried economically backwards signs — a symptom of multicollinearity.

**Out of sample, nothing beat persistence.**

| Specification | Predictors | RMSE |
|---|---|---|
| Levels, all five | 5 | 1.427 |
| Changes, all five | 5 | 1.151 |
| Changes, lending standards only | 1 | 0.592 |
| Naive (no change) | 0 | **0.329** |

![Out-of-sample forecasts](forecast_test.png)

Error falls monotonically as predictors are removed. That is the signature of overfitting on a small sample, not of signal.

The largest single error is in 2022 — six quarters after the 2020 credit tightening. The model forecast the delinquency wave that normally follows, and unprecedented fiscal support prevented it.

## Conclusion

Bank lending standards contain genuine early-warning information about corporate credit stress, with a lead time of roughly 18 months. That information was not sufficient to beat a naive persistence forecast at that horizon in this sample.

## Limitations

- 146 quarters covering four credit cycles is a thin sample for five parameters.
- The test period is both unusually calm and broken by COVID-era fiscal support.
- Persistence is a demanding benchmark for any slow-moving series.
- The forced substitution of the credit spread series likely weakened the model.

## Files

| File | Purpose |
|---|---|
| `get_data.py` | Downloads all six series from FRED |
| `build_dataset.py` | Collapses to quarterly and merges |
| `model.py` | Lead-lag analysis, regression, out-of-sample test, charts |
| `data/` | Raw downloads and the merged quarterly table |
