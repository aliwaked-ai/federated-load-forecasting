# Federated load forecasting on Ausgrid homes, and what it is worth

If households cannot share their raw meter data, how much forecast accuracy does federated averaging recover? And does the better forecast lower the electricity bill?

This is a small exploratory test on 60 homes from the Ausgrid solar home data set.

**Short answer:** with two weeks of history per home, the federated forecast had 9% less error than networks trained on each home alone. Used to schedule a home battery, it lowered the bill by 1% against the same networks. A simple rule that follows the meter and uses no forecast was 14% cheaper than the federated plan.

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

## Method

- **Data:** July 2011 to June 2013, half-hourly. 270 of 300 homes had complete records. 60 were drawn at random for training and 30 others were held out.
- **Forecast:** each half-hour of the next day, made at midnight, from the load 1, 2 and 7 days earlier, weekly and daily averages, time of day and weekend. No weather input.
- **Network:** one hidden layer of 32 ReLU units, trained with Adam. In FedAvg each home trains for one pass per round and the server averages the weights.
- **Tuning:** learning rate, training length and regularisation were chosen on April and May 2012 only.
- **Testing:** windows starting July 2012, October 2012, January 2013 and April 2013, with three seeds.
- **Battery plan:** a small convex programme (CVXPY) that minimises the next day's bill for the forecast load and solar. Efficiency is 95% each way. Stored energy stays between 1 and 9 kWh and returns to 5 kWh at midnight.
- **Prices:** 0.6020 AUD/kWh from 15:00 to 21:00 and 0.2404 otherwise (rounded 2026-27 Ausgrid time-of-use caps), and 0.0495 for exports (midpoint of the IPART benchmark range). They are applied to the older load data.
- **Rule:** store spare solar, fill up between 14:00 and 15:00, cover the load until 21:00, return to 5 kWh by midnight. It was not tuned.

## Run it

```
pip install -r requirements.txt
python federated_forecasting.py path/to/Ausgrid_solar_home_data.zip
python battery_cost.py path/to/Ausgrid_solar_home_data.zip
```

The first script takes about 25 minutes and 2 GB of memory. Set `BUDGETS = [14]` for a short run. The second takes about 15 minutes and does not need the first one's output.

The data are not included. The scripts expect the zip archive that contains `Solar home 2011-2012.csv` and `Solar home 2012-2013.csv`.

## Limits

- One region, old data, no weather forecasts, one network size, and every home takes part in every round.
- FedAvg alone does not guarantee privacy. No secure aggregation or differential privacy is used.
- After looking at the tuning window, training was made longer and a time-of-year input was removed. The range of the linear model's regularisation was widened after the first full run, using the tuning window only.
- The battery plans are never corrected during the day, which makes the forecasts matter more than they would in practice. Battery wear is not priced.

## Related work

- Akram et al. (2026) found a similar pattern in a real energy community: a load forecast 11% more accurate than a weekly average did not lead to significantly different battery dispatch. [doi:10.3390/en19215308](https://doi.org/10.3390/en19215308)
- Carriere and Kariniotakis (2019) tune forecasts for their value in the decision instead of their accuracy. [doi:10.1109/TSG.2019.2914379](https://doi.org/10.1109/TSG.2019.2914379)

## Credits

Data: Ausgrid, *Solar home electricity data*, CC BY 3.0 AU, from an archive copy by Pierre Haessig.

The code was written with AI assistance (Claude).
