# lumpydemand

![lumpydemand](assets/hero.png)

lumpydemand forecasts weekly demand for spare parts that sell in lumps, and judges each forecasting method by the stock and fill rate it produces instead of by forecast error. It implements SES, Croston, the Syntetos-Boylan approximation (SBA), TSB, a 13-week moving average and a zero forecast as one-step-ahead recursive filters in numpy, classifies parts by ADI and CV^2, replays a weekly order-up-to policy on held-out demand, picks a method per demand class from the resulting stock-versus-fill-rate frontier, and flags parts whose demand has stopped with a run-length test. All data is synthetic and generated from a seed.

## The problem

A regional airline's maintenance stores hold 600 expendable and consumable part numbers. Weekly demand for most of them is zero, with lumps when a heavy check or an unscheduled removal needs the part. Planners forecast with moving averages and report accuracy as MAPE, which is undefined on zero weeks, or MAE, which rewards forecasting nothing: when more than half the weeks are zero, the forecast that minimises MAE is zero. Parts for a retiring aircraft type keep being reordered after their demand has stopped. A missing part grounds an aircraft, so both stock-outs and dead stock cost real money.

The question this project answers is which forecast, fed into the same replenishment policy over the same demand, gives the best service for the stock held, and which parts should stop being reordered.

## How it works

```mermaid
flowchart TD
    A["Weekly demand<br/>600 parts x 156 weeks"] --> B["ADI and CV^2 classification<br/>smooth, erratic, intermittent, lumpy"]
    A --> C["Rolling-origin forecasts, weeks 53-156<br/>SES, Croston, SBA, TSB, MA13, zero"]
    C --> D["Error metrics<br/>MAE, MASE, RMSSE, scaled bias, PIS"]
    C --> E["Inventory replay at four target fill rates<br/>85%, 90%, 95%, 98%"]
    E --> F["Stock vs fill-rate frontier per class<br/>method choice per class"]
    B --> F
    F --> G["Per-part recommendations<br/>class, method, S, expected fill rate"]
    A --> H["Run-length obsolescence monitor<br/>(1 - p)^run below 1e-4"]
    H --> G
    D --> I["Markdown report"]
    G --> I
```

1. **Classify.** ADI (weeks per non-zero week) and CV^2 of the non-zero sizes, cut at 1.32 and 0.49, give smooth, erratic, intermittent or lumpy.
2. **Forecast.** Each method is a recursive filter; the value at origin `t` is the per-week rate for week `t + 1` from demand through week `t` only. The backtest scores origins 52 to 155, one step at a time, so weeks 53 to 156 are held out.
3. **Score.** MAE, MASE (scaled by the in-sample naive change), RMSSE, scaled bias and periods in stock per part and method.
4. **Replay.** For each method and target fill rate, every week the stock room orders up to the smallest `S` with `1 - E[(X - S)+] / mu_R >= target`, where `X` is demand over lead time plus a review week (negative binomial by moments, from the forecast mean and the smoothed one-step MSE; Poisson when the variance does not exceed the mean). The replay is receive, review, serve, with lost sales and per-part lead times of 2 to 8 weeks, on the actual held-out demand.
5. **Choose and flag.** Per class, the method chosen is the non-dominated one that reaches the 95% target with the least stock; if none reaches it (erratic parts top out at about 94%), the one with the highest fill rate. A flagged part is recommended S = 0. Separately, a part is flagged when its current run of zero weeks would have probability below 1e-4 at its earlier occurrence rate.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

lumpydemand generate --seed 7 --out data      # demand.csv, skus.csv (with the true parameters)
lumpydemand classify --data data --out out    # classes.csv
lumpydemand backtest --data data --out out    # backtest.csv
lumpydemand frontier --data data --out out    # frontier.csv, frontier.png
lumpydemand recommend --data data --out out   # recommendations.csv
lumpydemand report --data data --out out      # report.md

pytest -q
```

Every command that needs the inventory replay recomputes it from `demand.csv`; the full 600-part replay takes about ten seconds. `--alpha` (default 0.2) and `--beta` (TSB, default 0.1) set the smoothing constants.

## Example output

Produced by the commands above on the seeded data (`--seed 7`). The data is synthetic.

`lumpydemand classify`:

| class | parts | mean ADI | mean CV^2 |
|---|---|---|---|
| smooth | 120 | 1.03 | 0.17 |
| erratic | 90 | 1.02 | 1.05 |
| intermittent | 247 | 5.63 | 0.16 |
| lumpy | 143 | 5.62 | 0.96 |

The classifier matches the generator's class for 97.7% of the 570 stationary parts.

`lumpydemand report`, methods judged by the inventory they generate. Each forecast drives the same order-up-to policy over the same held-out weeks; MASE and scaled bias are class means over the backtest, fill rate and stock value are at the 95% target, and `*` marks the method chosen for the class (reaches 95% with the least stock among the non-dominated methods, else the highest fill rate):

| class | method | MASE | scaled bias | fill rate @ 95% | avg stock value / part |
|---|---|---|---|---|---|
| smooth | ses | 0.75 | +0.2% | 95.9% | $5,568 |
| smooth | croston | 0.75 | +0.4% | 95.9% | $5,560 |
| smooth | sba | 0.74 | -9.6% | 93.6% | $4,717 |
| smooth | tsb | 0.75 | +0.2% | 95.9% | $5,510 |
| smooth | ma13 * | 0.74 | +0.3% | 96.4% | $5,359 |
| smooth | zero | 2.22 | -100.0% | 0.0% | $0 |
| erratic | ses * | 0.82 | +0.0% | 94.0% | $36,035 |
| erratic | croston | 0.82 | +0.3% | 94.0% | $35,925 |
| erratic | sba | 0.79 | -9.7% | 93.1% | $34,429 |
| erratic | tsb | 0.82 | +0.1% | 93.9% | $35,870 |
| erratic | ma13 | 0.81 | +0.2% | 93.8% | $34,581 |
| erratic | zero | 1.10 | -100.0% | 0.0% | $0 |
| intermittent | ses | 1.06 | +0.6% | 99.6% | $86,763 |
| intermittent | croston | 1.10 | +16.4% | 99.0% | $15,368 |
| intermittent | sba | 1.06 | +4.7% | 99.1% | $16,467 |
| intermittent | tsb * | 1.06 | +2.0% | 98.8% | $14,022 |
| intermittent | ma13 | 1.06 | +0.9% | 98.8% | $19,434 |
| intermittent | zero | 0.67 | -100.0% | 0.0% | $0 |
| lumpy | ses | 1.14 | +1.3% | 99.0% | $222,224 |
| lumpy | croston | 1.17 | +17.3% | 96.4% | $82,085 |
| lumpy | sba | 1.12 | +5.6% | 96.7% | $91,096 |
| lumpy | tsb * | 1.12 | +3.3% | 96.2% | $53,497 |
| lumpy | ma13 | 1.14 | +1.8% | 97.1% | $199,416 |
| lumpy | zero | 0.69 | -100.0% | 0.0% | $0 |

The zero-forecast trap, on the parts with more than 60% empty weeks:

On the 382 parts with more than 60% empty weeks, the zero forecast has a lower MAE than SBA for 100% of them.

| method | mean MAE | fill rate @ 95% | avg stock value / part |
|---|---|---|---|
| zero | 3.29 | 0.0% | $0 |
| sba | 5.28 | 98.2% | $44,400 |

Zero wins on MAE and serves nobody. Note also the scaled bias column: SBA's built-in shrinkage leaves it about 10% under-forecast on the dense smooth and erratic classes.

Obsolescence flags:

29 parts are flagged as of week 156: 29 of the 30 injected retiring parts and 0 of the 570 stationary parts.

Median time from last demand to flag: 15 weeks (range 13 to 28).

| part | class | last demand week | flag week | p before streak | retiring |
|---|---|---|---|---|---|
| PN-10400 | intermittent | 114 | 129 | 0.46 | yes |
| PN-10549 | intermittent | 114 | 129 | 0.48 | yes |
| PN-10062 | lumpy | 117 | 131 | 0.50 | yes |
| PN-10025 | intermittent | 117 | 132 | 0.48 | yes |
| PN-10063 | lumpy | 119 | 132 | 0.58 | yes |
| PN-10239 | lumpy | 119 | 132 | 0.54 | yes |
| PN-10335 | lumpy | 119 | 132 | 0.65 | yes |
| PN-10097 | lumpy | 119 | 133 | 0.50 | yes |

(first 8 of 29 flagged parts; the rest are in `out/report.md`)

`lumpydemand frontier` also writes `frontier.png`, one panel per class with a line per method through the four targets:

![Stock versus achieved fill rate](assets/frontier.png)

## Design decisions

- **Methods are judged by inventory, not by error.** MAE and MASE are reported, but the choice per class comes from the replay: achieved fill rate against average stock value. The cost is that results depend on the policy and the demand distribution assumed for `X`. The fill-rate formula counts the whole lead-time shortfall, so for sparse parts it is conservative: every method except zero achieves more than 95% at the 95% target on the intermittent and lumpy classes (96% to 99.6%). The comparison between methods is still like for like, because all of them go through the same policy.
- **Forecast arrays are indexed by origin and seeded at the first demand.** Entry `t` uses demand through week `t` only, which makes look-ahead impossible by construction and is tested by rewriting the future. The price is that Croston, SBA and TSB forecast zero until a part's first sale, and their interval or probability state starts from the weeks elapsed at that first sale instead of from a pooled prior.
- **TSB over Croston for sparse parts.** Croston's estimate is frozen between demands and biased upward (+8.6% on the stationary intermittent and lumpy parts at alpha 0.2); SBA's fixed factor `1 - alpha / 2` over-corrects as demand gets denser (-2.2% on those parts, about -10% on smooth parts). TSB smooths the occurrence probability every week, so it is close to unbiased and decays by exactly `(1 - beta)` per week once demand stops. On the intermittent and lumpy classes it reaches about the same fill rate as Croston with 9% and 35% less stock value. The saving comes from the stationary parts (9.0% and 35.3% on them); on the 20 and 10 injected retiring parts in those classes TSB and Croston hold the same stock (0.3% and 0.0% apart). That is a limitation: the variance fed to the order-up-to rule is `(L + 1)` times the smoothed MSE, which decays no faster than the TSB rate, so a part that has stopped selling still gets a level sized for one large lump against a vanishing mean. The replay therefore does not show TSB's decay paying off on retiring parts, and `recommend` does not rely on it: flagged parts get S = 0. The retiring parts hold roughly 3% of the stock value in the intermittent class.
- **The obsolescence monitor is a state, with a minimum run.** The alarm clears when demand returns, so a part that was idle for a long gap and then sold is not reported. A streak must also last 13 weeks: without that, a fast mover with `p = 1` would be flagged by one zero week, since `0 ** 1 < 1e-4`. A full 52-week window before the streak is required. The cost is a detection delay of about 15 weeks after the last demand on the injected retiring parts.
- **The sparse classes are generated at 10% to 30% weekly occurrence.** SBA's bias at alpha 0.2 grows in magnitude with the occurrence rate: in a simulation of constant-size Bernoulli demand it is about -1.6% at 20%, -3.2% at 30% and -4.2% at 40%. The bias test on stationary sparse parts therefore only holds where demand is sparse enough for SBA's fixed correction to be close. The retiring parts are generated at 30% to 60% occurrence.
- **Closed-form shortfall and an exact search for S.** `E[(X - S)+]` for the negative binomial and Poisson is two regularised-beta (or gamma) evaluations, and `S` is found by jumping along the convex loss curve, which never overshoots and ends on the exact smallest integer. This keeps the 1.2 million order-up-to levels of a full replay to a few seconds.

## Testing

```bash
pytest -q
```

81 tests, offline and deterministic. They check hand-computed filters (SES, Croston, TSB, moving average), metrics and replay fixtures, and these properties on the seeded data (default seed 7):

- classification recovers the generator's class for at least 90% of the 570 stationary parts;
- SBA equals Croston times `1 - alpha / 2` at every step to 1e-12, and on the stationary intermittent and lumpy parts Croston's mean relative bias is positive and larger than SBA's absolute mean relative bias, which is at most 3%;
- TSB's forecast after the last demand equals the forecast at that week times `(1 - beta)^k` to 1e-12 while Croston's stays constant;
- the monitor flags at least 27 of the 30 retiring parts by week 150 and at most 2 of the 570 stationary parts;
- on parts with more than 60% empty weeks the zero forecast has lower MAE than SBA for at least 80% of them, with achieved fill rate 0;
- the replay fixture (S = 3, lead time 1, demand 0 3 0 0 4 0 2 0 0 1) gives fill rate 0.90 and average on-hand 1.30, and a Poisson with mean 4 and `mu_R = 2` at a 95% target gives S = 7;
- achieved fill rate and stock never fall as the target rises, each class's chosen method is non-dominated, and changing demand after origin `t` changes no forecast at or before `t`.

The data-dependent thresholds above hold on the default seed after tuning, not as guarantees for any seed: the occurrence range of the sparse classes and the monitor rule were set so that they pass. Over seeds 1 to 12 the SBA mean relative bias on those parts ranged from -4.8% to +0.9% and exceeded 3% in absolute value on 3 of the 12 (seeds 1, 8 and 10); the monitor flagged 29 or 30 of the 30 retiring parts and 0 or 1 of the 570 stationary parts by week 150. Change the generator parameters and these assertions can move.

## Project layout

```
src/lumpydemand/
  generate.py      seeded synthetic data and the injected retiring parts
  classify.py      ADI / CV^2 classification
  forecasters.py   SES, Croston, SBA, TSB, MA(13), zero
  backtest.py      rolling-origin metrics, smoothed MSE
  inventory.py     negative-binomial order-up-to levels and the weekly replay
  obsolescence.py  run-length monitor
  study.py         lazy pipeline: forecasts, metrics, replays, zero-forecast trap
  frontier.py      stock-vs-fill-rate frontier, dominance, method choice, CSV and PNG
  recommend.py     per-part recommendation table
  report.py        Markdown report
  dataio.py        CSV reading and writing
  cli.py           typer commands
tests/             pytest suite
assets/            frontier.png (hero.png is the repository banner)
```

## License

MIT. See [LICENSE](LICENSE).
