"""Does a better forecast save money?

Each forecast plans a home battery the night before. The next day is then billed on the real meter data.
A simple rule that needs no forecast is billed the same way.

Run:   python battery_cost.py path/to/Ausgrid_solar_home_data.zip      (about 15 minutes)
Needs: federated_forecasting.py in this folder, and numpy, pandas, cvxpy.
"""
import sys
import cvxpy as cp, numpy as np, pandas as pd
import federated_forecasting as ff

# Prices (AUD/kWh) and battery (kWh per half hour) from my thesis proposal
BUY = np.full((ff.TEST_DAYS, 48), .2404); BUY[:, 30:42] = .6020    # peak price from 15:00 to 21:00
SELL = .0495
POWER, EFF, LOW, HIGH, START = 2.5, .95, 1, 9, 5                   # 5 kW, 95% each way, stored energy 1 to 9 kWh

# 14 days of history, where federated learning helped most. Settings found by federated_forecasting.py:
# (learning rate, epochs) for local, fedavg and pooled, then the penalty of the linear model
SETTINGS = {"load": [(.003, 51), (.003, 367), (.003, 35), 1], "pv": [(.003, 70), (.003, 392), (.003, 11), .3]}

# The battery plan, written once and solved again for every home and forecast (8 weeks at a time)
net = cp.Parameter(BUY.shape)                                      # forecast of load minus solar
charge, discharge = cp.Variable(BUY.shape, nonneg=True), cp.Variable(BUY.shape, nonneg=True)
stored = START + cp.cumsum(EFF * charge - discharge / EFF, axis=1)
grid = net + charge - discharge                                    # above 0 we buy, below 0 we sell
cost = cp.sum(cp.maximum(cp.multiply(BUY, grid), SELL * grid))
PLAN = cp.Problem(cp.Minimize(cost + 1e-3 * cp.sum_squares(grid)), # tiny extra term: among equal costs, take the flattest
                  [charge <= POWER, discharge <= POWER, stored >= LOW, stored <= HIGH, stored[:, -1] == START])


def plan(forecasts):
    """Cheapest battery schedule if the forecast were right."""
    out = []
    for f in forecasts:                                            # one home at a time
        net.value = f
        PLAN.solve(solver=cp.CLARABEL)
        out.append(charge.value - discharge.value)
    return np.array(out)


def rule(real):
    """No forecast, only the meter: fill up before the peak, cover the load during it, then go back to START."""
    E, out = np.full(real.shape[:2], float(START)), np.zeros(real.shape)
    for t in range(48):
        goal, left = (HIGH, 30 - t) if t < 30 else (START, 48 - t)
        if t < 28: want = np.maximum(-real[..., t], 0)                      # until 14:00 store spare solar only
        elif 30 <= t < 42: want = -real[..., t]                             # 15:00 to 21:00 follow the meter
        else: want = (goal - E) * np.where(goal > E, 1 / EFF, EFF) / left   # otherwise move evenly to the goal
        c = np.clip(want, 0, np.minimum(POWER, (HIGH - E) / EFF))           # charge, within the limits
        d = np.clip(-want, 0, np.minimum(POWER, (E - LOW) * EFF))           # discharge, within the limits
        E, out[..., t] = E + EFF * c - d / EFF, c - d
    return out


def bill(real, battery):
    """AUD per day for each home, from the real load and solar."""
    g = real + battery
    return np.maximum(BUY * g, SELL * g).sum(2).mean(1)


def forecast(task, y, days, origin):
    """Next-day forecasts in kWh from every method, as {(method, seed): [home, day, half hour]}."""
    Xtr, ytr, Xte, yte, sc = ff.prepare(ff.features(y, days), y, days, origin, 14)
    *nets, penalty = SETTINGS[task]
    out = {("perfect forecast", 0): yte / sc, ("last week", 0): Xte[..., 2],
           ("local linear", 0): ff.ridge_local(Xtr, ytr, Xte, penalty)}
    for seed in ff.SEEDS:
        for name, (lr, epochs) in zip(["local", "fedavg", "pooled"], nets):
            out[name, seed] = ff.forward(ff.train(name, Xtr, ytr, lr, epochs, seed)[0], Xte)[1]
    return {k: (np.maximum(v, 0) * sc).reshape(len(y), -1, 48) for k, v in out.items()}


def main(path):
    days, ids, load, pv = ff.load(path)
    homes, rows = ff.split(len(ids))[0], []
    for origin in ff.TEST_ORIGINS:                                 # four seasons
        L, S = forecast("load", load[homes], days, origin), forecast("pv", pv[homes], days, origin)
        real = L["perfect forecast", 0] - S["perfect forecast", 0]
        use = {("no battery", 0): 0 * real, ("rule, no forecast", 0): rule(real)}
        use.update({k: plan(L[k] - S[k]) for k in L})
        rows += [(name, home, aud) for (name, _), b in use.items() for home, aud in enumerate(bill(real, b))]
        print(origin, "done", flush=True)

    t = pd.DataFrame(rows, columns=["plan", "home", "aud"]).pivot_table("aud", "home", "plan")   # mean of seasons and seeds
    t.round(4).to_csv("battery_cost_per_home.csv")
    print(t.mean().sort_values().round(2).to_string())
    pick = np.random.default_rng(0).integers(0, len(t), (10000, len(t)))                         # bootstrap over homes
    for a, b in [("fedavg", "local"), ("fedavg", "local linear"), ("rule, no forecast", "fedavg")]:
        gap = (t[a] - t[b]).to_numpy(); lo, hi = np.percentile(gap[pick].mean(1), [2.5, 97.5])
        print(f"{a} minus {b}: {gap.mean():+.3f} AUD/day ({gap.mean() / t[b].mean():+.1%}), "
              f"95% interval {lo:+.3f} to {hi:+.3f}, cheaper in {(gap < 0).sum()} of {len(t)} homes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Ausgrid_solar_home_data.zip")
