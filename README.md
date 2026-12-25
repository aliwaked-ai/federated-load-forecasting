# Federated load forecasting on Ausgrid homes, and what it is worth

If households cannot share their raw meter data, how much forecast accuracy does federated averaging recover? Does the better forecast lower the electricity bill? And what changes when the battery can react during the day?

This is a small exploratory test on 60 homes from the Ausgrid solar home data set.

**Short answer:** with two weeks of history per home, the federated forecast had 9% less error than networks trained on each home alone. Used to schedule a home battery, it lowered the bill by 1% against the same networks. A simple rule that follows the meter and uses no forecast was 14% cheaper than the federated plan. Planning again every half hour with the same forecast closed that gap. A small network that learned to copy those decisions cost about 3% more, and needed a safety step on about one day in five.

## 1. Forecast error

![Change in forecast error compared with a network trained on each home's own data](federated_results.png)

*Change in mean error against a network trained on each home's own data. Bars are 95% bootstrap intervals over homes.*

Mean absolute error divided by the home's mean load, averaged over four 8-week test windows:

| Load, 60 homes | 14 days of history | 56 days | 182 days |
|---|---|---|---|
| Same as last week | 0.610 | 0.610 | 0.610 |
| Network, own data only | 0.552 | 0.524 | 0.509 |
| Federated network (FedAvg) | 0.501 | 0.501 | 0.512 |
| Pooled network | 0.505 | 0.502 | 0.506 |
| Linear model, own data only | 0.493 | 0.491 | 0.496 |

- With 14 days of history per home, FedAvg had 9.2% less error than networks trained on each home alone (95% interval 6.8% to 12.1%) and matched pooled training.
- With 182 days there was no clear difference (+0.6%, interval -1.2% to +2.7%).
- A regularised linear model using only the home's own data was slightly better than both networks. In this test, federation was not needed for accuracy.
- On 30 homes that took no part in training, the 14-day federated model had 19% less error than repeating last week.
- For rooftop solar the federated gain was smaller (1.5% to 5.1%).

`comparisons.csv` has all paired comparisons and `results_per_home.csv` has the error of every home, window and seed.

## 2. Electricity bill

Each 14-day forecast plans a 10 kWh, 5 kW battery the night before. The plan is then billed on the real load and solar of the next day. Same homes and test windows:

| How the battery is run | AUD per home and day |
|---|---|
| No battery | 5.39 |
| Planned from last week's values | 4.50 |
| Planned from the network, own data only | 4.32 |
| Planned from the linear model, own data only | 4.29 |
| Planned from the pooled network | 4.29 |
| Planned from the federated network | 4.27 |
| **Rule that follows the meter, no forecast** | **3.68** |
| Planned from a perfect forecast | 3.54 |

- The federated plans were 1.1% cheaper than the plans from own-data networks (95% interval 0.8% to 1.4%), in 52 of 60 homes.
- The rule won because it reacts to the real load during the day. A plan fixed the night before cannot. Even a perfect forecast would save only 4% more than the rule.
- A linear model on the home's own data did about as well as the federated network.

So a better forecast was worth little for one home on a fixed tariff. It may be worth more where something has to be committed in advance, such as energy sold a day ahead or traded between homes. This test does not cover that case.

`battery_cost_per_home.csv` has the bill of every home.

## 3. Planning again during the day

In section 2 the whole day is fixed the night before. Here the battery reads the meter every half hour and plans the rest of the day again, with the same forecast. This is a simple form of predictive control.

| How the battery is run | AUD per home and day |
|---|---|
| Last week's values, planned once | 4.50 |
| Federated forecast, planned once | 4.27 |
| Rule that follows the meter, no forecast | 3.68 |
| Last week's values, planned again every half hour | 3.67 |
| **Federated forecast, planned again every half hour** | **3.63** |
| Perfect forecast | 3.54 |

- With the same forecast, planning again was 14.9% cheaper than planning once (95% interval 13.8% to 16.0%), in all 60 homes.
- Last week's values, planned again, were 14.2% cheaper than the federated forecast planned once, although the federated forecast has a much lower error. Reacting to the meter was worth more than a better forecast.
- Planning again did about as well as the simple rule. It was 1.3% cheaper on average, but only in 31 of 60 homes. When buying early and buying late cost the same, it buys late. Buying early removes most of the 1.3%.
- With half the battery, a higher export price, or a peak price of 0.40 or 0.90, planning again was 8% to 19% cheaper than the federated plan made once, and within about 2% of the rule.

`predictive_control_per_home.csv` has the bill of every home.

## 4. A network that copies the decisions

A small network learned the decisions of section 3 on 40 homes and the first four weeks of each season. It was tested on the other 20 homes and the next four weeks.

| 20 homes it had not seen | AUD per home and day |
|---|---|
| Rule that follows the meter | 3.27 |
| Planned again every half hour | 3.26 |
| Network with the safety step, mean of five training runs | 3.36 |

- The network cost 3.3% more than planning again on average (3.33 to 3.42 AUD over the five runs). It was also more expensive than the rule.
- On 23% of the days (20% to 28% over the five runs) it asked at least once for over 0.1 kW more than the battery could do. Most of these requests would have overfilled the battery just before the peak or drained it too far in the evening. The safety step corrects them.
- So a low average bill did not show that the network was safe to use on its own.

The network's results change a little from one computer to another. On a second computer the same script gave a cost 3.0% higher and such requests on 21% of the days (12% to 32%).

## Method

- **Data:** July 2011 to June 2013, half-hourly. 270 of 300 homes had complete records. 60 were drawn at random for training and 30 others were held out.
- **Forecast:** each half-hour of the next day, made at midnight, from the load 1, 2 and 7 days earlier, weekly and daily averages, time of day and weekend. No weather input.
- **Network:** one hidden layer of 32 ReLU units, trained with Adam. In FedAvg each home trains for one pass per round and the server averages the weights.
- **Tuning:** learning rate, training length and regularisation were chosen on April and May 2012 only.
- **Testing:** windows starting July 2012, October 2012, January 2013 and April 2013, with three seeds.
- **Battery plan:** a small convex programme (CVXPY) that minimises the next day's bill for the forecast load and solar. Efficiency is 95% each way. Stored energy stays between 1 and 9 kWh and returns to 5 kWh at midnight.
- **Prices:** 0.6020 AUD/kWh from 15:00 to 21:00 and 0.2404 otherwise (rounded 2026-27 Ausgrid time-of-use caps), and 0.0495 for exports (midpoint of the IPART benchmark range). They are applied to the older load data.
- **Planning again:** the battery sees the meter reading of the current half hour, as the rule does, and keeps the day-ahead forecast for the rest of the day. With one battery the cheapest plan can be worked out exactly, backwards from midnight (dynamic programming). On 56 home-days this was checked against solving the optimisation again every half hour. No move of the optimiser was more than 0.01 AUD worse than the best move found here.
- **Network that copies:** 32 ReLU units, trained on decisions from random battery levels. It sees the battery level, the meter, the time of day and the forecast for the rest of the day.
- **Safety step:** limits each decision to 5 kW and to 1 to 9 kWh of stored energy, and keeps 5 kWh at midnight within reach.
- **Rule:** store spare solar, fill up between 14:00 and 15:00, cover the load until 21:00, return to 5 kWh by midnight. It was not tuned.

## Run it

```
pip install -r requirements.txt
python federated_forecasting.py path/to/Ausgrid_solar_home_data.zip
python battery_cost.py path/to/Ausgrid_solar_home_data.zip
python predictive_control.py path/to/Ausgrid_solar_home_data.zip
```

The first script takes about 25 minutes and 2 GB of memory. Set `BUDGETS = [14]` for a short run. The other two take about 15 minutes each. No script needs the output of another.

The data are not included. The scripts expect the zip archive that contains `Solar home 2011-2012.csv` and `Solar home 2012-2013.csv`.

## Limits

- One region, old data, no weather forecasts, one network size, and every home takes part in every round.
- FedAvg alone does not guarantee privacy. No secure aggregation or differential privacy is used.
- After looking at the tuning window, training was made longer and a time-of-year input was removed. The range of the linear model's regularisation was widened after the first full run, using the tuning window only.
- In section 2 the battery plans are never corrected during the day, which makes the forecasts matter more than they would in practice. Battery wear is not priced.
- The forecast is not updated during the day in section 3. The safety step in section 4 is easy because one battery has simple limits. Voltage and current limits of the network are not tested here.

## Related work

- Akram et al. (2026) found a similar pattern in a real energy community: a load forecast 11% more accurate than a weekly average did not lead to significantly different battery dispatch. [doi:10.3390/en19215308](https://doi.org/10.3390/en19215308)
- Carriere and Kariniotakis (2019) tune forecasts for their value in the decision instead of their accuracy. [doi:10.1109/TSG.2019.2914379](https://doi.org/10.1109/TSG.2019.2914379)
- Liu et al. (2025) train a network to copy predictive control of a microgrid. [doi:10.48550/arXiv.2510.20040](https://doi.org/10.48550/arXiv.2510.20040)
- Drgoňa et al. (2024) learn predictive control policies with probabilistic guarantees that limits are kept. [doi:10.1109/TSMC.2024.3368026](https://doi.org/10.1109/TSMC.2024.3368026)

## Credits

Data: Ausgrid, *Solar home electricity data*, CC BY 3.0 AU, from an archive copy by Pierre Haessig.

The code was written with AI assistance (Claude).
