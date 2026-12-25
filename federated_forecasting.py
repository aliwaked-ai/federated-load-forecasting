"""Local vs federated vs pooled day-ahead forecasting on the Ausgrid solar home data.

Question: if households cannot share their raw meter data, how much accuracy does
federated averaging (FedAvg) recover compared with pooling all the data?

Run:  python federated_forecasting.py path/to/Ausgrid_solar_home_data.zip
Needs: numpy, pandas. Takes about 15 to 30 minutes and up to 2 GB of memory.
"""
import sys, time, zipfile
import numpy as np, pandas as pd

N_CLIENTS, N_UNSEEN, SPLIT_SEED = 60, 30, 2026
BUDGETS = [14, 56, 182]                       # days of history per household
DEV_ORIGIN = "2012-04-01"                     # used only to choose settings
TEST_ORIGINS = ["2012-07-01", "2012-10-01", "2013-01-01", "2013-04-01"]
TEST_DAYS, SEEDS, HIDDEN, BATCH = 56, [0, 1, 2], 32, 256
LRS = [3e-4, 1e-3, 3e-3]
MAX_EPOCHS = {14: 400, 56: 200, 182: 100}    # upper limits, checked for convergence on the development window

# ---------------------------------------------------------------- data
def load(zip_path):
    """Return days, customer ids, and load / PV arrays [household, day, 48] in kWh."""
    z = zipfile.ZipFile(zip_path); parts = []
    for name in ["Solar home 2011-2012.csv", "Solar home 2012-2013.csv"]:
        d = pd.read_csv(z.open(name), skiprows=1, low_memory=False)
        d["date"] = pd.to_datetime(d["date"], dayfirst=True, format="mixed")
        parts.append(d)
    d = pd.concat(parts); cols = list(d.columns[5:53])
    days = pd.date_range("2011-07-01", "2013-06-30"); ids = sorted(d["Customer"].unique())
    def cube(cat):
        s = d[d["Consumption Category"] == cat].drop_duplicates(["Customer", "date"])
        idx = pd.MultiIndex.from_product([ids, days])
        return s.set_index(["Customer", "date"])[cols].apply(pd.to_numeric, errors="coerce") \
                .reindex(idx).to_numpy(np.float32).reshape(len(ids), len(days), 48)
    gc, cl, gg = cube("GC"), cube("CL"), cube("GG")
    ok = ~np.isnan(gc).any((1, 2)) & ~np.isnan(gg).any((1, 2))          # complete records only
    ok &= (gg == 0).all(2).mean(1) < 0.02                              # drop PV outages
    ok &= (gc == 0).all(2).mean(1) < 0.02                              # drop empty meters
    return days, np.array(ids)[ok], (gc + np.nan_to_num(cl))[ok], gg[ok]

def features(y, days):
    """Inputs known one day ahead. y: [H, D, 48]. The first 7 days have no full history."""
    H, D, S = y.shape
    lag = lambda k: np.concatenate([np.full((H, k, S), np.nan, y.dtype), y[:, :D - k]], 1)
    l1, l2, l7 = lag(1), lag(2), lag(7)
    week = sum(lag(k) for k in range(1, 8)) / 7
    mean1 = np.repeat(l1.mean(2, keepdims=True), S, 2)
    t = np.broadcast_to(2 * np.pi * np.arange(S) / S, (H, D, S))
    per_day = lambda v: np.broadcast_to(np.asarray(v, float)[None, :, None], (H, D, S))
    we = per_day(days.dayofweek >= 5)
    return np.stack([a.astype(np.float32) for a in
                     [l1, l2, l7, week, mean1, np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t),
                      we]], -1)   # no time-of-year input: over a few weeks it acts as a trend and extrapolates badly
SCALED = 5                                    # the first 5 inputs are in kWh

def window(X, y, days, start, n_days):
    i = days.get_loc(pd.Timestamp(start)); s = slice(i, i + n_days)
    return X[:, s].reshape(len(X), -1, X.shape[-1]), y[:, s].reshape(len(y), -1)

def prepare(X, y, days, origin, budget):
    """Scale each household by its own training mean, a number it can compute locally."""
    o = pd.Timestamp(origin)
    Xtr, ytr = window(X, y, days, o - pd.Timedelta(days=budget), budget)
    Xte, yte = window(X, y, days, o, TEST_DAYS)
    sc = np.maximum(ytr.mean(1), 1e-3)[:, None]
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[..., :SCALED] /= sc[..., None]; Xte[..., :SCALED] /= sc[..., None]
    f = np.float32
    return Xtr.astype(f), (ytr / sc).astype(f), Xte.astype(f), yte, sc

# ---------------------------------------------------------------- model
def init(n_models, n_in, seed):
    """One hidden layer of 32 ReLU units. Every home starts from the same weights."""
    r = np.random.default_rng(seed); f = np.float32
    p = [r.normal(0, np.sqrt(2 / n_in), (1, n_in, HIDDEN)), np.zeros((1, 1, HIDDEN)),
         r.normal(0, np.sqrt(1 / HIDDEN), (1, HIDDEN, 1)), np.ones((1, 1, 1))]
    return [np.repeat(q.astype(f), n_models, 0) for q in p]

def forward(p, X):
    h = np.maximum(X @ p[0] + p[1], 0)
    return h, (h @ p[2] + p[3])[..., 0]

def epoch(p, state, X, y, lr, rng):
    """One pass of Adam on the squared error, for many separate models at once: X [models, n, inputs]."""
    m, v, t = state; n = X.shape[1]; order = rng.permutation(n)
    for a in range(0, max(n - n % BATCH, 1), BATCH):
        b = order[a:a + BATCH]; xb, yb = X[:, b], y[:, b]
        h, out = forward(p, xb); e = (np.float32(2 / len(b)) * (out - yb))[..., None]
        back = (e @ p[2].transpose(0, 2, 1)) * (h > 0)
        g = [xb.transpose(0, 2, 1) @ back, back.sum(1, keepdims=True),
             h.transpose(0, 2, 1) @ e, e.sum(1, keepdims=True)]
        t += 1; step = np.float32(lr / (1 - .9 ** t)); fix = np.float32(1 / (1 - .999 ** t))
        for i in range(4):
            m[i] = np.float32(.9) * m[i] + np.float32(.1) * g[i]
            v[i] = np.float32(.999) * v[i] + np.float32(.001) * g[i] ** 2
            p[i] = p[i] - step * m[i] / (np.sqrt(v[i] * fix) + np.float32(1e-8))
    return p, (m, v, t)

fresh = lambda p: ([np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p], 0)

def train(method, Xtr, ytr, lr, epochs, seed, watch=None):
    """local: one model per home. pooled: one model on all data. fedavg: average of home updates."""
    H, n, k = Xtr.shape; rng = np.random.default_rng(1000 + seed); curve = []
    if method == "pooled": Xtr, ytr = Xtr.reshape(1, H * n, k), ytr.reshape(1, H * n)
    p = init(H if method == "local" else 1, k, seed); state = fresh(p)
    for _ in range(epochs):
        if method == "fedavg":                                         # one communication round
            w = [np.repeat(q, H, 0) for q in p]                        # server sends the model
            w, _ = epoch(w, fresh(w), Xtr, ytr, lr, rng)               # each home trains on its own data
            p = [q.mean(0, keepdims=True) for q in w]                  # server averages the weights only
        else:
            p, state = epoch(p, state, Xtr, ytr, lr, rng)
        if watch: curve.append(watch(p))
    return p, curve

def ridge_local(Xtr, ytr, Xte, lam):
    one = lambda X: np.concatenate([X, np.ones((*X.shape[:2], 1), X.dtype)], -1).astype(float)
    A, B = one(Xtr), one(Xte); G = A.transpose(0, 2, 1) @ A + lam * A.shape[1] * np.eye(A.shape[2])
    return (B @ np.linalg.solve(G, A.transpose(0, 2, 1) @ ytr[..., None].astype(float)))[..., 0]

def nmae(pred, yte, sc):
    """Mean absolute error of each home divided by that home's mean in the test window."""
    return np.abs(np.maximum(pred, 0) * sc - yte).mean(1) / yte.mean(1)

# ---------------------------------------------------------------- experiment
def tune(X, y, days, budget, log):
    """Pick learning rate and number of epochs (or rounds) on the development window only."""
    Xtr, ytr, Xte, yte, sc = prepare(X, y, days, DEV_ORIGIN, budget); best = {}
    for method in ["local", "fedavg", "pooled"]:
        for lr in LRS:
            _, c = train(method, Xtr, ytr, lr, MAX_EPOCHS[budget], 0, lambda p: nmae(forward(p, Xte)[1], yte, sc).mean())
            j = int(np.argmin(c)); log.append((method, budget, lr, j + 1, float(c[j])))
            if method not in best or c[j] < best[method][2]: best[method] = (lr, j + 1, float(c[j]))
    best["ridge"] = min(((lam, float(nmae(ridge_local(Xtr, ytr, Xte, lam), yte, sc).mean()))
                         for lam in [1e-3, 1e-2, .03, .1, .3, 1, 3, 10]), key=lambda a: a[1])
    return best

def evaluate(X, y, Xu, yu, days, budget, best, task):
    rows = []
    def add(method, group, origin, seed, e):
        rows.extend((task, budget, origin, method, group, seed, h, float(v)) for h, v in enumerate(e))
    for origin in TEST_ORIGINS:
        Xtr, ytr, Xte, yte, sc = prepare(X, y, days, origin, budget)
        _, _, Xun, yun, scu = prepare(Xu, yu, days, origin, budget)    # unseen homes: only their mean is used
        add("last week", "client", origin, 0, nmae(Xte[..., 2], yte, sc))
        add("last week", "unseen", origin, 0, nmae(Xun[..., 2], yun, scu))
        add("local linear", "client", origin, 0, nmae(ridge_local(Xtr, ytr, Xte, best["ridge"][0]), yte, sc))
        for seed in SEEDS:
            for method in ["local", "fedavg", "pooled"]:
                lr, ep, _ = best[method]; p, _ = train(method, Xtr, ytr, lr, ep, seed)
                add(method, "client", origin, seed, nmae(forward(p, Xte)[1], yte, sc))
                if method != "local": add(method, "unseen", origin, seed, nmae(forward(p, Xun)[1], yun, scu))
    return rows

COLS = ["task", "days", "origin", "method", "group", "seed", "home", "nmae"]
def split(n):
    r = np.random.default_rng(SPLIT_SEED).permutation(n)
    return r[:N_CLIENTS], r[N_CLIENTS:N_CLIENTS + N_UNSEEN]

def main(path, out="results_per_home.csv"):
    t0 = time.time(); days, ids, load_, pv = load(path); a, u = split(len(ids)); rows, log = [], []
    print(len(ids), "homes with complete records")
    for task, y in [("load", load_), ("pv", pv)]:
        Xa, Xu = features(y[a], days), features(y[u], days)
        for b in BUDGETS:
            best = tune(Xa, y[a], days, b, log)
            print(task, b, best, round(time.time() - t0), "s", flush=True)
            rows += evaluate(Xa, y[a], Xu, y[u], days, b, best, task)
            pd.DataFrame(rows, columns=COLS).to_csv(out, index=False)
    pd.DataFrame(log, columns=["method", "days", "lr", "best_epoch", "dev_nmae"]).to_csv("tuning_log.csv", index=False)
    d = pd.DataFrame(rows, columns=COLS)
    print(d.groupby(["task", "group", "days", "method"]).nmae.mean().unstack().round(4)); return d

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Ausgrid_solar_home_data.zip")
