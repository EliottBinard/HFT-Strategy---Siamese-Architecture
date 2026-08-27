<h1 align="center">Siamese LOBSTER: Limit Order Book Forecasting and Market Making</h1>

<h3 align="center">Team Lecornus</h3>

<p align="center">
  Hadrien Kremer <code>hk3425</code><br>
  Yanis Kaafarani <code>yk3144</code><br>
  Maxime Geoffroy <code>mg4894</code><br>
  Eliott Binard <code>eab2294</code>
</p>

## Abstract

This project studies whether a deep learning model trained on limit order book
microstructure can produce an alpha signal that improves a market-making
strategy. We began from the Siamese CNN-LSTM architecture proposed for
limit-order-book prediction, adapted it to NASDAQ LOBSTER data, and evaluated
it first as a forecasting model and then as an input to an Avellaneda-Stoikov
market maker.

The final result is best understood as a signal-transfer experiment. The
standalone narrow-search model is not strong enough to be traded in isolation,
but when its prediction is injected into the reservation price of an
Avellaneda-Stoikov strategy, it improves the outcome on a difficult one-hour
NASDAQ backtest. On AMZN, GOOG, and AAPL from `2012-06-21 19:00` to
`20:00`, the baseline Avellaneda-Stoikov strategy lost `$412.39` on a
`$100,000` book. The same strategy with the Siamese alpha lost `$247.43`.
The model therefore reduced the loss by roughly `40.0%` and reduced maximum
drawdown by roughly `30.7%`, even though the strategy remained net negative
over the test period.

That is the central contribution of the project: we moved from a predictive
modeling exercise to a trading-system test, and the learned LOB signal carried
enough directional information to improve an established market-making
framework after fees.

## Research Question

The project began as a reproduction and adaptation of the Siamese CNN-LSTM
framework proposed in the reference paper. The initial objective was not to
invent a new trading strategy from scratch, but to understand whether the
paper's architectural idea--a shared ask/bid encoder applied to limit order
book data--could be implemented, validated, and transferred to our NASDAQ
LOBSTER sample.

That objective naturally led to a second question. Once the paper-inspired
model was running on NASDAQ data, could we make its predictions economically
meaningful rather than merely statistically acceptable? Much of the project
therefore became an effort to improve the model: changing horizons, studying
the event-time target, testing weighted losses, adding rank-based diagnostics,
and searching for a less flat signal.

The final question was whether the resulting signal could improve a trading
rule. We used the model's forecast as an alpha adjustment inside an
Avellaneda-Stoikov market maker, so the project progressed from paper
reproduction, to NASDAQ adaptation, to model refinement, and finally to
execution-level backtesting.

## Data

The project uses level-10 NASDAQ LOBSTER order book data from `2012-06-21`.
This is a deliberately modest dataset: it contains a single trading day from
2012, which is both limited in sample size and relatively old compared with
modern electronic markets. That matters for interpretation. The
Avellaneda-Stoikov framework is general, but the realized market microstructure
on which we trained and backtested is not a contemporary multi-year sample.
The midterm exploration covered five ticker-day samples:

| Ticker | Raw rows |
|---|---:|
| AAPL | 400,391 |
| AMZN | 269,748 |
| GOOG | 147,916 |
| INTC | 624,040 |
| MSFT | 668,765 |
| **Total** | **2,110,860** |

The final model and market-making backtest focused on AAPL, AMZN, and GOOG.
Those three assets provided enough depth and cross-sectional diversity while
keeping the experiments computationally manageable.

Because the available data was limited, we used nearly all of it to train,
validate, and test the forecasting model. We therefore did not have a separate,
untouched market period reserved only for the final trading backtest. The
backtest should consequently be read as an execution-level evaluation on the
model's held-out test period, not as a fully independent out-of-sample trading
study.

At each event, the feature input contains the top 10 ask levels and top 10 bid
levels. For raw LOB features, this gives 40 values:

```text
[ask1, ask_size1, ..., ask10, ask_size10,
 bid1, bid_size1, ..., bid10, bid_size10]
```

The prediction target is the average future mid-price movement over a horizon
of `h` future observations:

```text
y_t = (1 / h) * sum_{i=1}^{h} mid_{t+i} - mid_t
```

We eventually used `h = 50` and a 50-event lookback window. Earlier horizons
were too dominated by near-zero labels: approximately `83.5%` of `h = 10`
targets and `75.1%` of `h = 20` targets were close to zero. At `h = 50`, this
fell to about `61.7%`, which made the target less trivial and more relevant
for trading.

## Model

The model is a Siamese CNN-LSTM designed around the natural symmetry of the
limit order book. The ask side and bid side are passed through the same
encoder, so the model is forced to learn side-agnostic book dynamics rather
than unrelated representations for the two halves of the book.

The architecture is:

1. Split each input window into ask-side and bid-side tensors.
2. Pass both sides through a shared temporal CNN block with kernel sizes
   `1`, `3`, `5`, and `7`.
3. Pass the encoded sequences through a 3-layer LSTM.
4. Decode the representation difference `f(ask) - f(bid)`.
5. Output a bounded future price-change estimate in dollars.

This is implemented in `siamese_lobster/model.py`. We also implemented order
flow imbalance features in `siamese_lobster/features.py`, but the final
backtest uses the raw LOB model.

## Modeling Progression

The most important lesson from the first modeling phase was that low prediction
error is not sufficient for a trading signal. With highly concentrated
near-zero targets, a model can achieve a respectable MAE while producing almost
flat predictions. Such a model is statistically comfortable but economically
uninteresting.

We therefore changed the evaluation and training process in several ways:

1. **Longer forecast horizon.** We moved from `h = 10` to `h = 50` to make the
   target less dominated by microscopic price changes.
2. **Weighted losses.** We introduced weighted MAE, weighted Huber, and
   piecewise-weighted MAE so that larger future moves mattered more during
   training.
3. **Rank-based evaluation.** We added Spearman information coefficient (IC)
   because, for a trading signal, ranking future moves correctly can matter
   more than minimizing pointwise error.
4. **Price-move sampling.** We tested an intrinsic event clock that retains a
   row when the mid-price has moved by `0.1` basis points from the last retained
   event. For AAPL, AMZN, and GOOG, this retained `88,952` rows out of
   `818,055`, or about `10.87%` of events.
5. **Chronological validation discipline.** We preserved a chronological
   holdout and penalized instability across validation folds, because the
   first Bayesian run showed validation optimism that did not survive the test
   set.

The midterm presentation summarized this progression as a shift from "minimize
forecasting error" to "find a stable, non-flat, tradable signal."

### Main Model Evidence

| Model | Regime | Test MAE | Test ROS2 | Test Spearman IC | Prediction amplitude |
|---|---|---:|---:|---:|---:|
| Baseline | AAPL raw, `h=10` | 0.00662 | -0.0061 | +0.034 | 14% |
| Weighted Huber | AAPL/AMZN/GOOG raw, `h=50` | 0.02073 | +0.0073 | +0.129 | 20% |
| Bayes v1 | Price-move sampled, `h=50` | 0.08687 | -0.1402 | -0.0245 | 39% |
| Narrow search | Price-move sampled, `h=50` | 0.08326 | -0.0565 | +0.0168 | 31% |

The narrow-search model was selected not because it had spectacular standalone
forecasting metrics, but because it was less flat and had a weakly positive
out-of-sample rank signal after the Bayesian search overfit validation. That
made it a reasonable candidate for the execution-level question: can even a
weak alpha improve a disciplined market maker?

## Backtesting Framework

The folder `mm/` contains the backtesting extension added after the midterm.
It adapts the project from model validation to market-making evaluation.

The strategy is based on the Avellaneda-Stoikov framework. For each asset `i`,
the strategy computes a reservation price and quote spread from inventory,
volatility, and order-arrival assumptions. In our multi-asset implementation,
the inventory penalty uses a rolling covariance matrix across assets:

```text
reservation_i = mid_i - gamma * tau * (Sigma q)_i + alpha_i
spread_i      = gamma * Sigma_ii * tau + (2 / gamma) * log(1 + gamma / k_i)
bid_i         = reservation_i - spread_i / 2
ask_i         = reservation_i + spread_i / 2
```

The baseline backtest sets `alpha_i = 0`. The alpha backtest computes
`alpha_i` from the trained Siamese CNN-LSTM:

```text
alpha_i = c1 * model_output_i
```

A positive alpha shifts the reservation price upward, making the market maker
more willing to buy higher and sell higher. A negative alpha shifts quotes
downward. This is a natural way to inject the model into Avellaneda-Stoikov:
the neural network does not replace the market maker, but adjusts its fair
price estimate.

The tested configuration was:

| Parameter | Value |
|---|---:|
| Assets | AMZN, GOOG, AAPL |
| Period | `2012-06-21 19:00` to `20:00` |
| Book size | `$100,000` |
| Quote interval | `100 ms` |
| Order size | `$1,000` per quote |
| Max position | `$100,000` per asset |
| `gamma` | `100.0` |
| `k` | `500.0` |
| Horizon | `3,600 s` |
| Rolling covariance window | `300` updates |
| Minimum half-spread | `$0.01` |
| Maker fee | `1 bp` |
| Taker fee | `3 bp` |

The alpha run uses the checkpoint in `models/narrow_search_model/best_model.pt`
through `mm/mmbt/algorithms/signals/siam_cnn_signal.py`.

## Backtest Results

The backtest period was adverse for the market maker: all three assets traded
through a generally difficult hour, and the strategy paid substantial fees due
to high turnover. The relevant question is therefore not whether the model made
the strategy profitable on this short sample, but whether it improved the same
strategy under the same conditions.

There is one important caveat: because the dataset was small, the final
backtest uses the same held-out test regime that informed model selection and
diagnostics. This creates some overfitting risk. The result is still useful
because the comparison is controlled--the only difference is the presence of
the Siamese alpha--but it should not be interpreted as a clean unseen-period
performance estimate.

| Strategy | Alpha source | Return | Net PnL | Max drawdown | Sharpe | Reported trades/day |
|---|---|---:|---:|---:|---:|---:|
| Avellaneda-Stoikov | None | -0.4124% | -$412.39 | $482.67 | -147.84 | 62,112 |
| Avellaneda-Stoikov + alpha | Narrow-search Siamese CNN-LSTM | -0.2474% | -$247.43 | $334.40 | -130.67 | 58,344 |

The alpha-augmented strategy improved net PnL by `$164.96`, reduced the loss by
`40.0%`, and reduced maximum drawdown by `30.7%`. It also traded about `6.1%`
less, which suggests that the alpha did not merely add noise and turnover.

Per asset:

| Asset | A-S PnL | A-S + alpha PnL | Change |
|---|---:|---:|---:|
| AMZN | -$39.22 | +$12.82 | +$52.04 |
| GOOG | -$77.89 | -$93.60 | -$15.71 |
| AAPL | -$295.28 | -$166.65 | +$128.63 |
| **Total** | **-$412.39** | **-$247.43** | **+$164.96** |

The improvement was not uniform across assets. GOOG worsened slightly, while
AMZN turned positive and AAPL's loss was cut by more than `$128`. This is
consistent with the model being a noisy but useful signal rather than a robust
standalone predictor.

### Dashboards

Baseline Avellaneda-Stoikov without alpha:

![Avellaneda-Stoikov baseline dashboard](mm/results_backtest/as_nasdaq_20260510_134453/plots/dashboard.png)

Avellaneda-Stoikov with the narrow-search Siamese alpha:

![Avellaneda-Stoikov with Siamese alpha dashboard](mm/results_backtest/as_nasdaq_narrow_search_20260510_144338/plots/dashboard.png)

## Interpretation

The backtest is encouraging because it tests the model in the setting that
actually matters. A weak positive IC can be difficult to interpret in
isolation, especially when the target is noisy and the horizon is measured in
event time. But once the prediction is used to shift a market maker's
reservation price, we can evaluate whether it improves execution outcomes.

On this sample, it did. The alpha did not eliminate losses, and it did not
solve the fee and turnover problem, but it materially improved the same
Avellaneda-Stoikov strategy on the same assets and period. That is stronger
evidence than a validation metric alone: it shows that the model's directional
information survived the path from supervised learning to quoting behavior.

## How to Run

This repository should be submitted as a **modular Python framework**. The
core deliverable is not a web application, but a reproducible research and
backtesting codebase with separate modules for data processing, model training,
alpha inference, market-making simulation, metrics, and visualization.

On a fresh environment, install the core dependencies first:

```bash
python -m pip install -r requirements.txt
```

From the repository root, the two final backtests can then be run with:

```bash
python mm/as_baseline.py
python mm/as_siam.py
```

On the local project machine, the existing virtual environment can also be used
directly:

```powershell
.\.venv\Scripts\python.exe mm\as_baseline.py
.\.venv\Scripts\python.exe mm\as_siam.py
```

The first command runs the baseline Avellaneda-Stoikov strategy with no alpha.
The second command runs the same strategy with the narrow-search Siamese
CNN-LSTM alpha. Both scripts use the same three assets, test hour, fees, risk
parameters, order size, and book size. Re-running them creates timestamped
folders under `mm/results_backtest/` containing metrics, dashboards, order
logs, fills, and per-asset reports.

The saved runs discussed in this report are:

```text
mm/results_backtest/as_nasdaq_20260510_134453/
mm/results_backtest/as_nasdaq_narrow_search_20260510_144338/
```

New simulations can be created by changing the asset list, date range, fees,
Avellaneda-Stoikov parameters, or alpha model path in `mm/as_baseline.py` and
`mm/as_siam.py`. The backtester also includes an optimizer interface in
`mm/example_optimizer.py` for parameter sweeps and sensitivity analysis.

## Requirement Mapping

The project fits the **Modular Python framework** format from the assignment.
The main modules are `siamese_lobster/` for model reproduction and training,
`models/` for trained artifacts, and `mm/` for deployment-style backtesting.

Research presentation requirements:

| Requirement | Where it is addressed |
|---|---|
| Summary of original paper | `presentation_siamese_lobster_summary/Presentation Lecornus.pdf`, plus the Model section above |
| Reproduction results | Model evidence table and saved checkpoints in `models/` |
| Differences vs original | Data, clock, sampling, and limitation discussions in this README |
| Robustness checks | Horizon analysis, weighted losses, IC diagnostics, chronological validation, and model comparisons |
| Regime sensitivity | Per-asset results, raw-event vs price-move sampling, and baseline vs alpha backtest comparison |
| Risk diagnostics | Sharpe, Sortino, drawdown, turnover, trade count, per-asset PnL, and generated dashboards |

Deployed application requirements:

| Requirement | Where it is addressed |
|---|---|
| Clean data pipeline | `siamese_lobster/data.py`, `siamese_lobster/features.py`, and converted replay data under `mm/data/` |
| Backtest engine | `mm/mmbt/`, `mm/as_baseline.py`, and `mm/as_siam.py` |
| Transaction cost modeling | Maker and taker fees in each `AssetConfig`; saved metrics are net of fees |
| Performance dashboard | `plots/dashboard.png` in each saved backtest run |
| Risk metrics | `reports/metrics.json`, `reports/metrics.csv`, and `reports/summary.txt` in each run |
| Ability to run new simulations | The two run scripts and the optimizer scaffold in `mm/example_optimizer.py` |

System requirements:

| Requirement | How the repo demonstrates it |
|---|---|
| No lookahead bias | Model splits are chronological; backtest uses replayed order book data and only current book state for quotes |
| Realistic execution assumptions | Limit-order replay uses tick size, lot size, queue model, latency, maker/taker fees, fills, and cancellations |
| Reproducibility | Final scripts, saved parameters, metrics, dashboards, and checkpoints are included |
| Clear training vs testing separation | The model uses chronological train/validation/test splits; the README explicitly states the final backtest reuses the test regime because data was limited |
| Sensitivity analysis | Model variants, sampling regimes, per-asset behavior, baseline vs alpha comparison, and optimizer support show sensitivity to modeling and strategy choices |

## Repository Structure

```text
Data/
  Original LOBSTER order book and message data.

siamese_lobster/
  Core modeling package: data loading, feature construction, targets,
  Siamese CNN-LSTM model, losses, training, and tuning.

models/
  Saved checkpoints and model-search artifacts. The final alpha backtest uses
  models/narrow_search_model/best_model.pt.

notebooks/analysis/
  Exploratory analysis for data understanding, horizon choice, loss weighting,
  signal validation, and model diagnostics.

mm/
  Market-making backtester, Avellaneda-Stoikov strategy, Siamese alpha wrapper,
  baseline/alpha run scripts, converted NASDAQ replay data, and saved backtest
  results.

presentation_siamese_lobster_summary/
  Midterm presentation materials and final PDF.
  
modelvalidation.ipynb to try the models.
```

## Key Artifacts

| Artifact | Purpose |
|---|---|
| `presentation_siamese_lobster_summary/Presentation Lecornus.pdf` | Midterm presentation summarizing the modeling work before backtesting. |
| `requirements.txt` | Minimal dependency list for reproducing model and backtest runs. |
| `siamese_lobster/model.py` | Siamese CNN-LSTM architecture. |
| `siamese_lobster/features.py` | Raw LOB and OFI feature construction. |
| `siamese_lobster/tune.py` | Bayesian search and IC-based model selection logic. |
| `models/narrow_search_model/best_model.pt` | Checkpoint used as alpha in the final backtest. |
| `mm/as_baseline.py` | Reproducible no-alpha Avellaneda-Stoikov backtest script. |
| `mm/as_siam.py` | Reproducible Avellaneda-Stoikov plus Siamese alpha backtest script. |
| `mm/mmbt/algorithms/as_algo.py` | Multi-asset Avellaneda-Stoikov implementation. |
| `mm/mmbt/algorithms/signals/siam_cnn_signal.py` | Wrapper that turns the trained model into a reservation-price alpha. |
| `mm/results_backtest/as_nasdaq_20260510_134453/` | Baseline Avellaneda-Stoikov results. |
| `mm/results_backtest/as_nasdaq_narrow_search_20260510_144338/` | Avellaneda-Stoikov plus Siamese alpha results. |

## Limitations and Next Steps

The project should not be read as a profitability claim. The final backtest is
a one-hour, one-day experiment on three assets, and the strategy remains net
negative after costs. The result is instead evidence that the learned signal
can improve a market-making baseline under the constraints of the available
data.

The main limitations are:

1. **Limited and dated data.** The project uses one 2012 LOBSTER trading day.
   This is valuable for controlled experimentation, but it is not enough to
   represent modern market structure or multi-regime trading behavior.
2. **No independent backtest-only sample.** Because the data was scarce, we did
   not reserve a completely separate period for final trading evaluation. The
   backtest was run on the model's test regime, so the result has some
   data-reuse and overfitting risk.
3. **Limited test horizon.** The backtest should be repeated across more days,
   market regimes, and assets before drawing stronger conclusions.
4. **Weak standalone alpha.** The narrow-search model has only a small positive
   test Spearman IC. It is useful enough to improve this run, but not stable
   enough to trust without additional validation.
5. **High turnover and fee drag.** The strategy trades frequently, so small
   improvements in quote placement can still be overwhelmed by costs.
6. **Untuned alpha scaling.** The alpha coefficient `c1` was set to `1.0`.
   It should be tuned jointly with Avellaneda-Stoikov parameters, preferably
   with walk-forward validation.
7. **Clock mismatch.** The reference paper uses fixed-time LOB snapshots,
   while our data is event-time LOBSTER data. Price-move sampling helped, but
   it is still an intrinsic event clock rather than a fixed-time clock.

The most promising next steps are to tune the alpha scale and confidence
thresholds inside the backtester, add richer microstructure features such as
spread, depth imbalance, queue imbalance, realized volatility, and event
intensity, and evaluate the complete strategy on a larger multi-day sample.

## Conclusion

This project started as a replication and adaptation of a Siamese limit order
book forecasting model. The early modeling work showed why naive MAE
optimization can produce flat, untradable predictions. The later work shifted
toward rank signal, weighted losses, price-move sampling, and finally
execution-level validation.

The main empirical result is that the narrow-search Siamese CNN-LSTM alpha
improved an Avellaneda-Stoikov market maker on AMZN, GOOG, and AAPL. The
strategy still lost money over the hour, but it lost substantially less than
the same market maker without alpha. For this stage of the project, that is the
important result: the model's information was not only visible in diagnostics,
but also useful inside a trading rule.
