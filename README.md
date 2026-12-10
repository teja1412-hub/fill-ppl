# Fill Probability with a Probabilistic Programming Language in Racket
 
A small probabilistic programming language (PPL) embedded in Racket, with importance sampling and a Sequential Monte Carlo (SMC) engine implemented using delimited continuations. The PPL is used to infer the hidden order-flow activity rate of a NASDAQ stock from limit order book events, and to predict the probability that a limit order fills within T seconds.
 
CS6983 Probabilistic Programming, final project.
 
## Repository contents
 
| File | What it is |
|---|---|
| `ppl.rkt` | Everything: the language, both inference engines, the models, tests, experiments, and plots |
| `continuations-toy.rkt` | Small examples of `shift`/`reset` used while learning continuations |
| `data/` | LOBSTER data files and the SMC cache (not committed; see below) |
| `*.png` | Plots produced by `ppl.rkt` |
 
## Requirements
 
- **Racket 9.x** (full distribution from [racket-lang.org](https://racket-lang.org); it includes the `math` and `plot` libraries used here)
- About **1 GB of memory** for the real-data part
 
## Getting the data
 
The project uses LOBSTER's free sample day for **AAPL on June 21, 2012, level 1**. LOBSTER's own site no longer offers the samples directly, but they are mirrored on Hugging Face:
 
1. Go to [huggingface.co/datasets/y7pan/lobster-data](https://huggingface.co/datasets/y7pan/lobster-data) → **Files**.
2. Open the AAPL level-1 sample folder and download:
   - `AAPL_2012-06-21_34200000_57600000_message_1.csv`
   - `AAPL_2012-06-21_34200000_57600000_orderbook_1.csv`
3. Put both files in a `data/` folder next to `ppl.rkt`.
 
## Running
 
**In DrRacket:**
1. Open `ppl.rkt`.
2. Raise the memory limit: **Racket → Limit Memory… → 1024 MB** (the default 128 MB is not enough).
3. Click **Run**.
 
**From the command line:**
```
racket ppl.rkt
```
 
**Run time:** the first run takes about 10 minutes, because SMC runs over the full trading day (2,340 steps × 1,000 particles). Its results are saved to `data/smc-cache.rktd`, and later runs load them in seconds.
 
> If you change the execution counts, the drifting model, or its prior, **delete `data/smc-cache.rktd`** so SMC reruns.
 
All results are seeded (`(random-seed 42)`), so every run produces the same numbers.
 
## What the program does, in order
 
1. **Coin model** with importance sampling and SMC (sanity check against the exact answer 0.6)
2. **Constant-rate model** (Gamma prior, Poisson counts) with SMC, checked against the exact conjugate posterior
3. **Drifting-rate model on synthetic data:** tracking plot and 90% interval coverage
4. **ESS benchmark:** importance sampling vs. SMC as the data gets longer
5. **Real data:** reads the LOBSTER files, counts visible buy-side executions per 10-second bin, runs SMC over the trading day, and plots inferred activity
6. **Fill prediction:** for each new buy order joining the best bid, records the shares ahead and whether it filled within 10 seconds; compares predictors on the afternoon (morning used for baselines) with Brier scores and calibration plots
7. **Simulation-based prediction** with real execution sizes, and two cancellation adjustments (a naive one and one from order-level queue tracking)
 
## Expected results (seed 42)
 
| Check | Result |
|---|---|
| Coin: importance sampling / SMC / exact | 0.5965 / 0.5968 / 0.6 |
| Constant rate: SMC vs. exact posterior mean | 3.933 vs. 3.961 |
| Distinct particle values left (constant rate) | 52 of 2,000 |
| Drifting model: 90% interval coverage | 93.5% |
| Importance sampling ESS at 10 / 25 / 50 / 100 / 200 steps | 158 / 15 / 7.7 / 2.2 / 1.0 of 1,000 |
| SMC ESS over 200 steps | average 853, minimum 346 |
| Real data: messages / bins / variance-to-mean ratio | 118,497 / 2,340 / 21.4 |
| Orders joining the best bid (train / test) | 5,648 (2,449 / 3,199) |
| Fraction filled within 10 s | 30.6% |
| Measured fraction of shares ahead cancelled within 10 s | 8.5% |
 
**Brier scores on the afternoon (lower is better):**
 
| Predictor | Brier |
|---|---|
| Simple frequency (by queue size) | 0.240 |
| Constant (morning fill rate) | 0.246 |
| Fixed rate, simulation + measured cancellations | 0.481 |
| Full SMC, simulation | 0.493 |
| Full SMC, simulation + measured cancellations | 0.508 |
| Fixed rate, formula | 0.511 |
| Full SMC, formula | 0.518 |
| Plug-in SMC, formula | 0.524 |
| Full SMC, simulation + naive cancellations | 0.571 |
 
**Plots produced:** `drifting-tracking.png`, `aapl-activity.png`, `calibration.png`, `calibration-sim.png`, `calibration-qahead.png`
 
## What the results show
 
**The inference engine is correct.** Importance sampling and SMC both match the exact answer on the coin model, and SMC matches the exact conjugate posterior on the constant-rate model. The same model code runs unchanged under both engines.
 
**SMC's uncertainty is honest.** On synthetic data with a known drifting rate, SMC tracks every rise and fall, and its 90% intervals contain the true rate 93.5% of the time. It lags briefly after sharp changes, and its intervals widen at higher rates, where Poisson counts are noisier.
 
**SMC is necessary for long data.** Importance sampling's effective sample size collapses to 1 run out of 1,000 after 200 steps, while SMC never drops below 346 at any step, because resampling keeps effort on plausible particles.
 
**Static parameters degenerate.** When a value is sampled once and never changes (the constant-rate model), resampling can only copy or drop it, so only 52 of 2,000 distinct values survive. Time-varying states do not have this problem, since copies diverge on the next step. This is the motivation for resample-move.
 
**Real order flow is far from steady.** The variance of per-bin execution counts is 21 times their mean, where a fixed Poisson rate would give about 1. Run over the trading day, SMC recovers a known market pattern from raw counts alone: a busy open, a quiet midday, and a sharp rise into the close.
 
**A rate-only model does not predict fills well.** On 3,199 afternoon orders, simple baselines (constant and frequency by queue size) beat every model-based predictor. The calibration plots show why: the actual fill rate stays around 20–40% regardless of the model's prediction, and the model predicts too many fills overall.
 
**Cancellations ahead are not the main cause.** A naive estimate from all cancellations at the best bid saturates at 95%, because most of those are fleeting orders placed and cancelled within moments, not orders ahead in the queue. Measured properly by replaying the queue order by order, only 8.5% of shares ahead are cancelled within 10 seconds, and correcting for this does not improve predictions. Using real execution sizes in simulation helps slightly (Brier 0.518 → 0.493).
 
**The likely main cause is price movement.** The model counts every buy-side execution as if it reaches the order's price level. When the best bid moves away, executions happen at other prices and never reach the order. Modeling price movement is the clearest next step toward better fill predictions.
 
## Conclusion
 
The probabilistic programming side of the project works: a small embedded PPL with SMC implemented through continuations gives correct, well-calibrated inference, scales to a full trading day where importance sampling fails, and recovers real patterns in NASDAQ order flow.
 
The application side gives a clear negative result with a diagnosis: knowing how active the market is does not, by itself, tell you whether an order will fill within 10 seconds. At this horizon, fills depend mainly on queue dynamics that a rate-only model leaves out. Testing those dynamics one at a time ruled out cancellations ahead as the main cause and points to price movement away from the order's level. Because models and inference are separate in the PPL, a richer model that includes price movement can be written and run on the same engine without changing the inference code.
 
## Design notes
 
- **`sample` and `observe`:** `observe` calls a handler stored in a Racket parameter, which each inference engine installs with `parameterize`. The same model runs unchanged under importance sampling or SMC.
- **SMC with continuations:** the SMC handler uses `shift` to capture the rest of the model run at each `observe`, returning a `paused` struct (continuation, log weight, reported state). The engine resamples paused particles and resumes them by calling their continuations; resuming one continuation twice copies a particle.
- **Optional state in `observe`:** models may pass their current hidden value as a third argument so the engine can report what the particles believe at each step (used for plots, coverage, and fill prediction).
- **Log weights** with log-sum-exp normalization avoid underflow; multinomial resampling uses `discrete-dist`.
- **No look-ahead in fill prediction:** an order arriving in bin *b* is predicted from the particles after bin *b* − 1, and the real-data prior is set from morning data only.
 
## Limitations and future work
 
- The fill model counts all visible buy-side executions, so it predicts too many fills when the price moves away from the order's level; modeling price movement is the main next step.
- Cancellations ahead are a fixed estimate, not inferred inside the PPL; orders resting before 9:30 have no IDs and are not tracked.
- One stock and one day of data.
- Not yet implemented: resample-move and adaptive resampling, a NumPyro comparison, a self-exciting (Hawkes) model for bursts.
 