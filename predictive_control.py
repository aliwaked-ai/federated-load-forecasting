"""Is it worth planning again during the day? And can a small network learn to do it?

battery_cost.py fixes the plan for the whole day the night before. Here the battery reads the meter every half hour
and plans the rest of the day again, with the same forecast (predictive control). A small network then learns to copy
those decisions, and is tested on homes and weeks it has never seen.

Run:   python predictive_control.py path/to/Ausgrid_solar_home_data.zip      (about 15 minutes)
Needs: battery_cost.py and federated_forecasting.py in this folder, and numpy, pandas, cvxpy.
"""
import sys
import numpy as np, pandas as pd
import battery_cost as bc, federated_forecasting as ff
from battery_cost import SELL, POWER, EFF, LOW, HIGH, START

PRICE = bc.BUY[0]                                                  # the same prices every day
LEVELS = np.linspace(LOW, HIGH, 81)                                # stored energy, every 0.1 kWh
flat = lambda a: a.reshape(-1, 48).astype(float)                   # one row per home and day


# A move is the energy into the battery in one half hour (kWh). Below zero it discharges.
def level_after(level, move): return level + np.where(move > 0, move * EFF, move / EFF)
def move_to(level, goal): return np.where(goal > level, (goal - level) / EFF, (goal - level) * EFF)
def reach(left): return max(LOW, START - left * POWER * EFF), min(HIGH, START + left * POWER / EFF)   # can still end at START


def correct(move, level, left=48):
    """Safety step: keep the power and storage limits, and stay able to end the day at START in the half hours left."""
    return move_to(level, np.clip(level_after(level, np.clip(move, -POWER, POWER)), *reach(left)))


def decide(net, level, price, rest):
    """Cheapest move now, if rest is the cheapest cost of the rest of the day from each level. Returns (cost, move)."""
    # Only six moves can be best: follow the meter, wait, or go to the ideal level at each price of stored energy.
    ideal = [LEVELS[(p * LEVELS + rest).argmin(1)][:, None] for p in (price / EFF, price * EFF, SELL / EFF, SELL * EFF)]
    moves = np.array([correct(m + 0 * level, level) for m in [-net, 0 * net] + [move_to(level, i) for i in ideal]])
    x = (level_after(level, moves) - LOW) / (LEVELS[1] - LEVELS[0])                              # place between two levels
    k = np.clip(x.astype(int), 0, len(LEVELS) - 2); day = np.arange(len(rest))[:, None]
    cost = np.maximum(price * (net + moves), SELL * (net + moves)) + rest[day, k] * (k + 1 - x) + rest[day, k + 1] * (x - k)
    best = np.round(cost, 9).argmin(0)[None]                       # equal cost: take the first in the list, so wait
    return np.take_along_axis(cost, best, 0)[0], np.take_along_axis(moves, best, 0)[0]


def look_ahead(forecast):
    """Backwards from midnight: the cheapest rest of the day after each half hour, if the forecast is right."""
    rest = [1e3 * np.abs(LEVELS - START) + 0 * forecast[:, :1]]    # the day has to end at START
    for t in range(47, 0, -1): rest.append(decide(forecast[:, [t]], LEVELS[None], PRICE[t], rest[-1])[0])
    return rest[::-1]


def drive(real, controller):
    """Run the battery through the real days. Also mark where the controller asked for more than the battery can do."""
    level, moves, unsafe = np.full((len(real), 1), float(START)), np.zeros(real.shape), np.zeros(real.shape, bool)
    for t in range(48):
        wish = controller(t, real[:, [t]], level)
        unsafe[:, [t]] = np.abs(wish - correct(wish, level)) > .05                               # by more than 0.1 kW
        moves[:, [t]] = correct(wish, level, 47 - t); level = level_after(level, moves[:, [t]])
    return moves, unsafe


def replan(real, forecast):
    """Predictive control: every half hour, read the meter, plan the rest of the day again and take only the first move."""
    rest = look_ahead(forecast)
    return drive(real, lambda t, net, level: decide(net, level, PRICE[t], rest[t])[1])[0]


def sees(t, net, level, forecast):
    """What the network sees: battery level, meter, time of day, and the forecast for the rest of the day."""
    clock = np.tile(np.arange(48) == t, (len(net), 1))
    return np.concatenate([level / HIGH, net, clock, np.where(np.arange(48) > t, forecast, 0)], 1).astype(np.float32)


def learn(real, forecast, seed):
    """Train a network of 32 units to copy predictive control, from random battery levels."""
    rng, rest, X, Y = np.random.default_rng(seed), look_ahead(forecast), [], []
    for t in [*range(48)] * 2:
        net, level = real[:, [t]], rng.uniform(*reach(48 - t), (len(real), 1))
        X.append(sees(t, net, level, forecast)); Y.append(decide(net, level, PRICE[t], rest[t])[1][:, 0])
    p = ff.train("pooled", np.concatenate(X)[None], np.concatenate(Y)[None].astype(np.float32), .003, 60, seed)[0]
    return lambda t, net, level, forecast: ff.forward(p, sees(t, net, level, forecast)[None])[1][0][:, None].astype(float)


def bill(real, moves):
    """AUD for each home and day, from the real load and solar."""
    return np.maximum(PRICE * (real + moves), SELL * (real + moves)).sum(1)


def main(path):
    days, ids, load, pv = ff.load(path)
    homes, rows, seasons = ff.split(len(ids))[0], [], []
    for origin in ff.TEST_ORIGINS:                                 # four seasons, 8 weeks each
        L, S = bc.forecast("load", load[homes], days, origin), bc.forecast("pv", pv[homes], days, origin)
        net = {k: L[k] - S[k] for k in L}; real = net["perfect forecast", 0]
        use = [("rule, no forecast", bc.rule(real)), ("perfect forecast", bc.plan(real))]
        for (name, seed), f in net.items():
            if name in ("fedavg", "last week"):                    # the best and the worst forecast of battery_cost.py
                use += [(name + ", planned once", bc.plan(f)), (name + ", re-planned", replan(flat(real), flat(f)))]
        rows += [(name, home, aud) for name, m in use for home, aud in enumerate(bill(flat(real), flat(m)).reshape(len(homes), -1).mean(1))]
        seasons.append((real, net["fedavg", 0])); print(origin, "done", flush=True)

    t = pd.DataFrame(rows, columns=["plan", "home", "aud"]).pivot_table("aud", "home", "plan")   # mean of seasons and seeds
    t.round(4).to_csv("predictive_control_per_home.csv")
    print(t.mean().sort_values().round(2).to_string())
    pick = np.random.default_rng(0).integers(0, len(t), (10000, len(t)))                         # bootstrap over homes
    for a, b in [("fedavg, re-planned", "fedavg, planned once"), ("last week, re-planned", "fedavg, planned once"),
                 ("fedavg, re-planned", "rule, no forecast")]:
        gap = (t[a] - t[b]).to_numpy(); lo, hi = np.percentile(gap[pick].mean(1), [2.5, 97.5]) / t[b].mean()
        print(f"{a} against {b}: {gap.mean() / t[b].mean():+.1%} (95% interval {lo:+.1%} to {hi:+.1%}), cheaper in {(gap < 0).sum()} of {len(t)} homes")

    # The network learns on 40 homes and the first 4 weeks of each season. The test is 20 other homes and the next 4 weeks.
    real, forecast = (np.stack(a, 1) for a in zip(*seasons))
    R, F, r, f = flat(real[:40, :, :28]), flat(forecast[:40, :, :28]), flat(real[40:, :, 28:]), flat(forecast[40:, :, 28:])
    print(f"\n20 new homes: rule {bill(r, bc.rule(r[None])[0]).mean():.2f}, re-planned {bill(r, replan(r, f)).mean():.2f} AUD per day")
    aud, share = [], []
    for seed in range(5):
        network = learn(R, F, seed); moves, unsafe = drive(r, lambda t, net, level: network(t, net, level, f))
        aud.append(bill(r, moves).mean()); share.append(unsafe.any(1).mean())
        print(f"network {seed}: {aud[-1]:.2f} AUD per day, unsafe without the safety step on {share[-1]:.0%} of days", flush=True)
    print(f"mean of 5 networks: {np.mean(aud):.2f} AUD per day, {np.mean(aud) / bill(r, replan(r, f)).mean() - 1:+.1%} against re-planning, unsafe on {np.mean(share):.0%} of days")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Ausgrid_solar_home_data.zip")
