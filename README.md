# Federated day-ahead load forecasting on Ausgrid homes

If households cannot share their raw meter data, how much forecast accuracy does federated averaging recover compared with pooling everything?

This is a small exploratory test on 60 homes from the Ausgrid solar home data set.

![Change in forecast error compared with a network trained on each home's own data](federated_results.png)

*Change in mean error against a network trained on each home's own data. Bars are 95% bootstrap intervals over homes.*

## Results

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

## Method

- **Data:** July 2011 to June 2013, half-hourly. 270 of 300 homes had complete records. 60 were drawn at random for training and 30 others were held out.
- **Forecast:** each half-hour of the next day, made at midnight, from the load 1, 2 and 7 days earlier, weekly and daily averages, time of day and weekend. No weather input.
- **Network:** one hidden layer of 32 ReLU units, trained with Adam. In FedAvg each home trains for one pass per round and the server averages the weights.
- **Tuning:** learning rate, training length and regularisation were chosen on April and May 2012 only.
- **Testing:** windows starting July 2012, October 2012, January 2013 and April 2013, with three seeds.

## Run it

```
pip install -r requirements.txt
python federated_forecasting.py path/to/Ausgrid_solar_home_data.zip
```

The full run takes about 25 minutes and 2 GB of memory. Set `BUDGETS = [14]` for a short run.

The data are not included. The script expects the zip archive that contains `Solar home 2011-2012.csv` and `Solar home 2012-2013.csv`.

## Limits

- One region, old data, no weather forecasts, one network size, and every home takes part in every round.
- FedAvg alone does not guarantee privacy. No secure aggregation or differential privacy is used.
- After looking at the tuning window, training was made longer and a time-of-year input was removed. The range of the linear model's regularisation was widened after the first full run, using the tuning window only.

## Credits

Data: Ausgrid, *Solar home electricity data*, CC BY 3.0 AU, from an archive copy by Pierre Haessig.

The code was written with AI assistance (Claude).
