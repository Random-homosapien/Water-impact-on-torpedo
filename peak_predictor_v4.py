"""
Peak impact predictor - torpedo water entry   (v4: multi-target)
(V [m/s], angle [deg]) -> peak resultant acceleration, peak Ax, peak Az and PEAK TIME, each with a calibrated ~90% band.

NEW IN v4 (on top of v3)
  * Predicts four things per (V, angle):   peak_res (g) | peak_ax (g) | peak_az (g, negative) | t_peak (ms)
    - peak Ay is NOT predicted (tiny, +-0.45 g, 20% error in tests - not worth it)
  * Each target has its own physics trend, GP, MLP route choice and angle-dependent conformal band.
  * Consistency rule: peak_res is never below |peak_ax| or |peak_az| (flag: consistency_adjusted).
  * Az at 90 deg is essentially noise (-1 to +0.2 g) -> constant model with an absolute band in g.
  * Peak time: cases whose peak sits at the end of the 10 ms window (t >= 9.9 ms) are left out of the t_peak fit;
    predictions above 9 ms carry a warning (true peak may come later).
  * evaluate() reports metrics for every target (train CV, hold-out test, and the Study-2 curve model where possible).

QUICK START (Colab / terminal)
  from peak_predictor_v4 import PeakPredictor, evaluate, simple_plots
  P = PeakPredictor("peak_table.csv")            # fit + calibrate (~3-4 min), then:  P.save("peak_model_v4.joblib")
  P = PeakPredictor.load("peak_model_v4.joblib") # next session: no refit
  P.predict(25.0, 60)                            # dict with all targets + bands
  P.predict_df(df)                               # df with columns V, angle (vectorised)
  M, P, te = evaluate("peak_table.csv", "test_combinations_predicted_vs_actual.csv")
  simple_plots(P, te, "test_combinations_predicted_vs_actual.csv")
  python peak_predictor_v4.py --selftest         # regression checks after any edit

TARGET SETTINGS  (edit in TARGETS below)
  vexp : MLP is trained on ln(target / V^vexp); "auto" = exponent fitted by the physics trend
  vext : model for velocity extrapolation: "mean" = mean(GP, MLP), "gp" = GP only
  at90 : 90 deg treatment: "line" = ln-linear fit in ln V, "const" = mean value with absolute band
Routing for every target:  interp -> GP | V outside data -> `vext` | angle < 25 -> MLP | 90 -> at90 | 85-90 -> blend, band x2
"""
import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

VERSION = "v4"
# Cases excluded from fitting AND evaluation. Case name as in peak_table.csv (column "case") or a (V, angle) tuple.
EXCLUDE = ["V30.00_A45deg"]       # peak at the window end, ~2x its neighbours

# MLP: best from the Bayesian search (tuned on peak_res only; reused for the other targets).
MLP_PARAMS = dict(depth=1, w=8, act="relu", alpha=0.0356, solver="lbfgs")
ANG_MIN, ANG_MAX_MAIN = 25, 85

TARGETS = {
    "peak_res": dict(col="peak_res", unit="g", vexp=2.0, vext="mean", at90="line", floor90=0.02),
    "peak_ax": dict(col="peak_ax", unit="g", vexp=2.0, vext="mean", at90="line", floor90=0.02),
    "peak_az": dict(col="peak_az", unit="g", vexp="auto", vext="gp", at90="const", floor90=0.02),
    "t_peak": dict(col="t_peak_res_ms", unit="ms", vexp="auto", vext="gp", at90="line", floor90=0.05,
                   drop_ge=9.9, note_ge=9.0),
}
PRIMARY = "peak_res"


# ============================================================ helpers
def _drop_excluded(df, exclude):
    df = df.copy()
    for e in exclude:
        if isinstance(e, str):
            if "case" in df.columns:
                df = df[df["case"] != e]
        else:
            v, a = e
            df = df[~(np.isclose(df["V"], v) & (df["angle"] == a))]
    return df.reset_index(drop=True)


def _prep(df):
    df = df.copy()
    df["lV"] = np.log(df["V"])
    return df


def _X(df):
    return np.c_[df["lV"].values, df["angle"].values]


def _q(err, p=0.90):
    return float(np.quantile(np.abs(err), p))


# ============================================================ models (all work on ln|target| stored in column "y")
class _Trend:
    """ln y = b*ln V + poly_k(angle)   (exact power law in V)."""
    def __init__(self, k=5):
        self.k = k

    def _F(self, df):
        a = (df["angle"].values - 57.5) / 30
        return np.c_[df["lV"].values, np.vander(a, self.k + 1)]

    def fit(self, df):
        self.m = LinearRegression(fit_intercept=False).fit(self._F(df), df["y"])
        return self

    def predict(self, df):
        return self.m.predict(self._F(df))


class _GP:
    """GP on the residual of the physics trend (Matern 2.5, separate length-scales for ln V and angle)."""
    def fit(self, df):
        self.trend = _Trend(5).fit(df)
        r = df["y"].values - self.trend.predict(df)
        self.sc = StandardScaler().fit(_X(df))
        k = C(1.0) * Matern([1.0, 1.0], nu=2.5) + WhiteKernel(1e-3)
        self.g = GPR(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)
        self.g.fit(self.sc.transform(_X(df)), r)
        return self

    def predict(self, df):
        return self.trend.predict(df) + self.g.predict(self.sc.transform(_X(df)))


class _MLP:
    """Small MLP, 5-seed average, predicts ln(y / V^vexp) -> ln y."""
    def __init__(self, vexp=2.0, p=MLP_PARAMS, seeds=5):
        self.vexp, self.p, self.seeds = vexp, p, seeds

    def fit(self, df):
        p = self.p
        self.v = _Trend(5).fit(df).m.coef_[0] if self.vexp == "auto" else float(self.vexp)
        self.sx = StandardScaler().fit(_X(df))
        t = df["y"].values - self.v * df["lV"].values
        self.my, self.sy = t.mean(), t.std()
        h = tuple([p["w"]] * p["depth"])
        self.ms = [MLPRegressor(hidden_layer_sizes=h, activation=p["act"], alpha=p["alpha"], solver=p["solver"],
                                max_iter=1500, tol=1e-9, random_state=i)
                   .fit(self.sx.transform(_X(df)), (t - self.my) / self.sy) for i in range(self.seeds)]
        return self

    def predict(self, df):
        z = np.mean([m.predict(self.sx.transform(_X(df))) for m in self.ms], 0) * self.sy + self.my
        return z + self.v * df["lV"].values


class _Line90:
    def fit(self, df):
        self.c = np.polyfit(df["lV"], df["y"], 1)
        return self

    def predict(self, df):
        return np.polyval(self.c, df["lV"])


# ============================================================ one target
class _TargetModel:
    """Everything for ONE target: models, routing, angle-dependent conformal bands, out-of-fold predictions."""
    def __init__(self, name, spec, d_main, d90, calibrate=True):
        self.name, self.spec, self.unit = name, spec, spec["unit"]
        col = spec["col"]
        self.sign = -1.0 if d_main[col].mean() < 0 else 1.0
        dm = d_main.copy()
        dm["y"] = np.log(dm[col].abs().clip(lower=1e-6))
        keep = (dm[col] < spec["drop_ge"]).values if "drop_ge" in spec else np.ones(len(dm), bool)
        self.dm = dm
        self.keep = keep
        self.dfit = dm[keep].reset_index(drop=True)
        self.gp = _GP().fit(self.dfit)
        self.mlp = _MLP(spec["vexp"]).fit(self.dfit)
        self.d9 = d90.copy()
        if spec["at90"] == "line":
            self.d9["y"] = np.log(self.d9[col].abs().clip(lower=1e-6))
            self.l90 = _Line90().fit(self.d9)
        else:
            self.c90 = float(self.d9[col].mean())
        self.s_grid = np.array(sorted(self.dfit.angle.unique()), float)
        self.s_val = np.full(len(self.s_grid), 0.03)
        self.qz_int, self.qz_ext, self.qz_low, self.q_90 = 2.0, 3.0, 3.0, 0.05
        self.oof_main = self.oof_90 = None
        if calibrate:
            self._calibrate()

    def _s(self, ang):
        return np.interp(np.asarray(ang, float), self.s_grid, self.s_val)

    def _vext_pred(self, tr, te):
        g = _GP().fit(tr).predict(te)
        if self.spec["vext"] == "mean":
            return 0.5 * (g + _MLP(self.spec["vexp"]).fit(tr).predict(te))
        return g

    def _calibrate(self):
        d, col = self.dfit, self.spec["col"]
        # (a) interpolation: 10-fold CV of the GP -> local noise level s(angle), qz_int, out-of-fold predictions
        p = np.zeros(len(d))
        for a, b in KFold(10, shuffle=True, random_state=0).split(d):
            p[b] = _GP().fit(d.iloc[a]).predict(d.iloc[b])
        self.oof_main = p
        r = p - d.y.values
        by = pd.Series(r ** 2).groupby(d.angle.values).mean() ** 0.5
        s_sm = np.convolve(np.pad(by.values, 1, mode="edge"), np.ones(3) / 3, "valid")
        self.s_grid, self.s_val = by.index.values.astype(float), np.maximum(s_sm, 0.008)
        self.qz_int = _q(r / self._s(d.angle.values))
        # (b) velocity extrapolation: train V<=cut, test V>cut (3 cuts pooled)
        z = []
        for cut in (24, 26, 28):
            tr, te = d[d.V <= cut], d[d.V > cut]
            z += list((self._vext_pred(tr, te) - te.y.values) / self._s(te.angle.values))
        self.qz_ext = max(_q(z), self.qz_int)
        # (c) low-angle extrapolation: MLP alone
        z = []
        for lo_cut in (30, 35):
            tr, te = d[d.angle >= lo_cut], d[d.angle < lo_cut]
            z += list((_MLP(self.spec["vexp"]).fit(tr).predict(te) - te.y.values) / self._s(te.angle.values))
        self.qz_low = max(_q(z), self.qz_ext)
        # (d) 90 deg
        d9 = self.d9
        o = np.zeros(len(d9))
        if self.spec["at90"] == "line":
            for a, b in KFold(7, shuffle=True, random_state=0).split(d9):
                o[b] = _Line90().fit(d9.iloc[a]).predict(d9.iloc[b])
            self.q_90 = max(_q(o - d9.y.values), self.spec["floor90"])
        else:
            v = d9[col].values
            for a, b in KFold(7, shuffle=True, random_state=0).split(d9):
                o[b] = v[a].mean()
            self.q_90 = max(_q(o - v), 0.05)              # absolute (g)
        self.oof_90 = o

    # ------------------------------------------------------ vectorised prediction in physical units
    def predict(self, V, ang):
        n = len(V)
        val, lo, hi = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        route = np.empty(n, object)
        notes = [[] for _ in range(n)]
        vlo, vhi = self.V_RANGE
        v_out = (V < vlo) | (V > vhi)
        for i in np.where(v_out & ((V < 0.5 * vlo) | (V > 1.5 * vhi)))[0]:
            notes[i].append("V far outside training range - band optimistic")
        df = _prep(pd.DataFrame({"V": V, "angle": ang}))

        def put(mask, lp, hw):
            v, a, b = self.sign * np.exp(lp), self.sign * np.exp(lp - hw), self.sign * np.exp(lp + hw)
            val[mask], lo[mask], hi[mask] = v, np.minimum(a, b), np.maximum(a, b)

        m90, mb = ang == 90, (ang > ANG_MAX_MAIN) & (ang < 90)
        ml, mm = ang < ANG_MIN, (ang >= ANG_MIN) & (ang <= ANG_MAX_MAIN)
        if m90.any():
            if self.spec["at90"] == "line":
                extra = np.where(v_out[m90], max(self.qz_ext - self.qz_int, 0) * float(np.mean(self.s_val)), 0.0)
                put(m90, self.l90.predict(df[m90]), self.q_90 + extra)
                route[m90] = "90deg line"
            else:
                val[m90], lo[m90], hi[m90] = self.c90, self.c90 - self.q_90, self.c90 + self.q_90
                route[m90] = "90deg const"
        mi = mm & ~v_out
        if mi.any():
            put(mi, self.gp.predict(df[mi]), self.qz_int * self._s(ang[mi]))
            route[mi] = "interp: GP"
        me = mm & v_out
        if me.any():
            g = self.gp.predict(df[me])
            lp = 0.5 * (g + self.mlp.predict(df[me])) if self.spec["vext"] == "mean" else g
            put(me, lp, self.qz_ext * self._s(ang[me]))
            route[me] = "V-extrap: " + ("mean(GP,MLP)" if self.spec["vext"] == "mean" else "GP")
        if ml.any():
            put(ml, self.mlp.predict(df[ml]), self.qz_low * self._s(ang[ml]))
            route[ml] = "angle<25: MLP"
            for i in np.where(ml & (ang < 15))[0]:
                notes[i].append("angle < 15 deg is far from the data (min 25 deg)")
            for i in np.where(ml & v_out)[0]:
                notes[i].append("both V and angle extrapolated")
        if mb.any():
            v85, l85, h85, _, _, _ = self.predict(V[mb], np.full(mb.sum(), 85.0))
            v90, l90, h90, _, _, _ = self.predict(V[mb], np.full(mb.sum(), 90.0))
            w = (ang[mb] - 85) / 5
            v = (1 - w) * v85 + w * v90
            h = 2 * np.maximum((h85 - l85) / 2, (h90 - l90) / 2)
            a, b = v - h, v + h
            if self.name != "peak_az":
                a = np.where(self.sign > 0, np.maximum(a, 0.2 * v), a)
            val[mb], lo[mb], hi[mb] = v, a, b
            route[mb] = "blend 85/90"
            for i in np.where(mb)[0]:
                notes[i].append("angle between 85 and 90: different regimes, low confidence")
        nge = self.spec.get("note_ge")
        if nge is not None:
            for i in np.where(val >= nge)[0]:
                notes[i].append("peak time near the end of the 10 ms window - true peak may come later")
        if self.name == "peak_az":
            for i in np.where(ang >= 90)[0]:
                notes[i].append("Az at 90 deg is ~noise (-1..+0.2 g): constant model, absolute band")
        extrap = v_out | ml | mb
        return val, lo, hi, route, notes, extrap


# ============================================================ predictor
class PeakPredictor:
    def __init__(self, data="peak_table.csv", exclude=EXCLUDE, calibrate=True, targets=TARGETS):
        d = pd.read_csv(data) if isinstance(data, str) else data.copy()
        d = _prep(_drop_excluded(d, exclude))
        need = ["V", "angle"] + [s["col"] for s in targets.values()]
        if d.empty or d[need].isna().any().any():
            raise ValueError(f"peak table is empty or has missing values in {need}")
        self.d90 = d[d.angle == 90].reset_index(drop=True)
        self.d = d[d.angle < 90].reset_index(drop=True)
        self.V_RANGE = (float(d.V.min()), float(d.V.max()))
        self.models = {}
        for name, spec in targets.items():
            m = _TargetModel.__new__(_TargetModel)
            m.V_RANGE = self.V_RANGE
            m.__init__(name, spec, self.d, self.d90, calibrate)
            self.models[name] = m
        self.version = VERSION

    # compatibility with v3 printing / plots
    @property
    def _p(self):
        return self.models[PRIMARY]

    qz_int = property(lambda s: s._p.qz_int)
    qz_ext = property(lambda s: s._p.qz_ext)
    qz_low = property(lambda s: s._p.qz_low)
    q_90 = property(lambda s: s._p.q_90)

    def save(self, path="peak_model_v4.joblib"):
        joblib.dump(self, path)
        print("saved ->", path)

    @staticmethod
    def load(path="peak_model_v4.joblib"):
        return joblib.load(path)

    # ------------------------------------------------------ prediction (vectorised)
    def predict_df(self, df):
        V, ang = np.asarray(df["V"], float), np.asarray(df["angle"], float)
        if V.shape != ang.shape:
            raise ValueError("V and angle must have the same length")
        if not (np.isfinite(V).all() and np.isfinite(ang).all() and (V > 0).all()):
            raise ValueError("V must be positive and finite; angle must be finite")
        if ((ang < 10) | (ang > 90)).any():
            raise ValueError("angle must be in [10, 90] degrees")
        out = {"V": V, "angle": ang}
        res = {n: m.predict(V, ang) for n, m in self.models.items()}
        # consistency: resultant peak >= |peak_ax|, |peak_az|
        adj = np.zeros(len(V), bool)
        if PRIMARY in res:
            v, lo, hi = res[PRIMARY][0].copy(), res[PRIMARY][1].copy(), res[PRIMARY][2].copy()
            for comp in ("peak_ax", "peak_az"):
                if comp in res:
                    c = np.abs(res[comp][0])
                    bad = v < c
                    adj |= bad
                    v = np.where(bad, c, v)
            lo, hi = np.minimum(lo, v), np.maximum(hi, v)
            res[PRIMARY] = (v, lo, hi) + res[PRIMARY][3:]
        for n, (v, lo, hi, route, notes, extrap) in res.items():
            u = self.models[n].unit
            if n == PRIMARY:
                out.update(peak_res_g=v, lo_g=lo, hi_g=hi, half_width_pct=100 * ((hi / lo) ** 0.5 - 1))
            else:
                out.update({f"{n}_{u}": v, f"{n}_lo_{u}": lo, f"{n}_hi_{u}": hi})
        p = res.get(PRIMARY, next(iter(res.values())))
        out["route"], out["extrapolating"] = p[3], p[5]
        out["consistency_adjusted"] = adj
        out["notes"] = ["; ".join(dict.fromkeys(x for r in res.values() for x in r[4][i])) for i in range(len(V))]
        return pd.DataFrame(out)

    def predict(self, V, angle):
        return self.predict_df(pd.DataFrame({"V": [V], "angle": [angle]})).iloc[0].to_dict()

    def half_width_table(self, target=PRIMARY):
        m, a = self.models[target], self.models[target].s_grid
        return pd.DataFrame({"angle": a, "interp +-%": 100 * (np.exp(m.qz_int * m._s(a)) - 1),
                             "V-extrap +-%": 100 * (np.exp(m.qz_ext * m._s(a)) - 1)}).round(1)

    # ------------------------------------------------------ out-of-fold predictions (from calibration)
    def cv_frame(self):
        """Out-of-fold (10-fold GP for angle<90, 7-fold for 90 deg) actual vs predicted, per target."""
        cols = {}
        n0 = len(self.d)
        base = pd.concat([self.d[["V", "angle"]], self.d90[["V", "angle"]]], ignore_index=True)
        for n, m in self.models.items():
            col = m.spec["col"]
            act = np.concatenate([self.d[col].values, self.d90[col].values])
            pred = np.full(len(base), np.nan)
            idx = np.where(m.keep)[0]
            pred[idx] = m.sign * np.exp(m.oof_main)
            if m.spec["at90"] == "line":
                pred[n0:] = m.sign * np.exp(m.oof_90)
            else:
                pred[n0:] = m.oof_90
            cols[f"{n}_act"], cols[f"{n}_cv"] = act, pred
            if (~m.keep).any():
                cols[f"{n}_act"] = np.where(np.concatenate([m.keep, np.ones(len(self.d90), bool)]), act, np.nan)
        return pd.concat([base, pd.DataFrame(cols)], axis=1)

    # ------------------------------------------------------ plots
    def plot_peak_vs_V(self, angles=(30, 60, 90), V_grid=None, ax=None, data=None, test=None):
        V_grid = np.linspace(15, 35, 41) if V_grid is None else V_grid
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        cols = plt.cm.viridis(np.linspace(0, 0.85, len(angles)))
        for a, c in zip(angles, cols):
            r = self.predict_df(pd.DataFrame({"V": V_grid, "angle": [a] * len(V_grid)}))
            ax.plot(V_grid, r.peak_res_g, color=c, label=f"{a} deg")
            ax.fill_between(V_grid, r.lo_g, r.hi_g, color=c, alpha=0.2)
            for df_, fc in ((data, c), (test, "none")):
                if df_ is not None:
                    s = df_[df_.angle == a]
                    ax.scatter(s.V, s.peak_res, facecolors=fc, edgecolors=c, s=22, zorder=3)
        ax.axvspan(*self.V_RANGE, color="grey", alpha=0.06)
        ax.set_xlabel("Impact velocity V (m/s)")
        ax.set_ylabel("Peak resultant acceleration (g)")
        ax.set_title("Prediction + 90% band (shaded grey = training V range)")
        ax.legend(title="angle")
        return ax


# ============================================================ evaluation
def metrics(actual, pred, lo=None, hi=None):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ape = 100 * np.abs(pred - actual) / np.abs(actual)
    ss_res, ss_tot = np.sum((actual - pred) ** 2), np.sum((actual - actual.mean()) ** 2)
    m = {"n": len(actual), "MAE": np.mean(np.abs(pred - actual)), "RMSE": np.sqrt(np.mean((pred - actual) ** 2)),
         "R2": 1 - ss_res / ss_tot, "MAPE (%)": ape.mean(), "median APE (%)": np.median(ape),
         "p95 APE (%)": np.percentile(ape, 95), "max APE (%)": ape.max(),
         "bias (%)": np.mean(100 * (pred - actual) / np.abs(actual)), "within 5% (%)": 100 * np.mean(ape <= 5)}
    if lo is not None:
        m["band coverage (%)"] = 100 * np.mean((actual >= np.asarray(lo)) & (actual <= np.asarray(hi)))
    return m


ANGLE_BANDS = [("25-30", 0, 30), ("35-45", 31, 45), ("50-60", 46, 60), ("65-75", 61, 75), ("80-85", 76, 85), ("90", 90, 90)]


def coverage_by_angle(angle, actual, lo, hi):
    angle, actual, lo, hi = map(np.asarray, (angle, actual, lo, hi))
    rows = {}
    for n, a, b in ANGLE_BANDS:
        m = (angle >= a) & (angle <= b)
        if m.any():
            rows[n] = {"n": int(m.sum()), "coverage (%)": 100 * np.mean((actual[m] >= lo[m]) & (actual[m] <= hi[m])),
                       "mean band half-width (%)": 100 * np.mean((hi[m] / lo[m]) ** 0.5 - 1)}
    return pd.DataFrame(rows).T


def _study2_targets(c):
    """Study-2 curve model -> peak_res, peak_ax, peak_az, t_peak per combo, from the test-file curves."""
    rows = []
    for cid, g in c.groupby("combo_id"):
        t = g.t.values
        ax, az, rs = g.Ax_pred.values, g.Az_pred.values, g.ResAcc_pred.values
        rows.append(dict(V=g.V.iloc[0], angle=g.theta.iloc[0], s2_peak_res=rs.max(), s2_peak_ax=ax[np.abs(ax).argmax()],
                         s2_peak_az=az[np.abs(az).argmax()], s2_t_peak=t[rs.argmax()]))
    return pd.DataFrame(rows)


def evaluate(data="peak_table.csv", test=None, out_png="performance.png", out_csv="performance_metrics.csv",
             out_png2="performance_targets.png", out_csv2="performance_targets.csv", show=True, seed=0):
    """Fit on the training cases; metrics for train (in-sample + out-of-fold CV) and test (hold-out) for ALL targets;
    figures + csv files. `test` = Study-2 style csv (combo curves) or None (random 20% hold-out)."""
    pk = _drop_excluded(pd.read_csv(data), EXCLUDE)
    s2 = None
    if test is not None:
        c = pd.read_csv(test)
        t = c.groupby("combo_id").agg(V=("V", "first"), angle=("theta", "first"), peak_res_t=("ResAcc_actual", "max")).reset_index(drop=True)
        s2 = _study2_targets(c)
        key = set(zip(t.V, t.angle))
        is_test = np.array([(v, a) in key for v, a in zip(pk.V, pk.angle)])
        te, tr = pk[is_test].reset_index(drop=True), pk[~is_test].reset_index(drop=True)
        te = te.merge(s2, on=["V", "angle"], how="left")
        src = f"{len(te)} held-out combos from {os.path.basename(test)}"
    else:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(pk))
        n_te = int(0.2 * len(pk))
        te, tr = pk.iloc[idx[:n_te]].reset_index(drop=True), pk.iloc[idx[n_te:]].reset_index(drop=True)
        src = f"random 20% hold-out ({n_te} cases)"
    print(f"Train cases: {len(tr)} | Test cases: {len(te)} ({src})\nFitting + calibrating on train only (a few minutes) ...")
    P = PeakPredictor(tr, exclude=[])
    r_tr, r_te = P.predict_df(tr), P.predict_df(te)
    cv = P.cv_frame()
    has_s2 = s2 is not None

    # ---------------- primary (resultant) table, same layout as v3
    rows = {"Train (in-sample)": metrics(tr.peak_res, r_tr.peak_res_g, r_tr.lo_g, r_tr.hi_g),
            "Train (10-fold CV, out-of-sample)": metrics(cv.peak_res_act, cv.peak_res_cv),
            "Test (hold-out)": metrics(te.peak_res, r_te.peak_res_g, r_te.lo_g, r_te.hi_g)}
    if has_s2:
        rows["Test - Study 2 curve MLP"] = metrics(te.peak_res, te.s2_peak_res)
    M = pd.DataFrame(rows).T.rename(columns={"MAE": "MAE (g)", "RMSE": "RMSE (g)"})
    pd.set_option("display.width", 220)
    print("\n=== PEAK RESULTANT ===\n" + M.round(3).to_string())
    M.round(4).to_csv(out_csv)
    cov = coverage_by_angle(te.angle, te.peak_res, r_te.lo_g, r_te.hi_g)
    print("\nBand coverage by entry angle (test, nominal 90%):\n" + cov.round(1).to_string())

    # ---------------- all targets
    trows = {}
    for n, m in P.models.items():
        u, col = m.unit, m.spec["col"]
        cn, lo_c, hi_c = (("peak_res_g", "lo_g", "hi_g") if n == PRIMARY else (f"{n}_{u}", f"{n}_lo_{u}", f"{n}_hi_{u}"))
        main = (te.angle < 90).values if n == "peak_az" else np.ones(len(te), bool)     # Az at 90 deg reported separately
        keep_te = main & ((te[col] < m.spec["drop_ge"]).values if "drop_ge" in m.spec else True)
        a_te, p_te = te[col].values[keep_te], r_te[cn].values[keep_te]
        k = cv[f"{n}_act"].notna() & cv[f"{n}_cv"].notna() & ((cv.angle < 90) if n == "peak_az" else True)
        row_cv = metrics(np.abs(cv.loc[k, f"{n}_act"]), np.abs(cv.loc[k, f"{n}_cv"]))
        row_te = metrics(np.abs(a_te), np.abs(p_te), *(np.sort(np.c_[np.abs(r_te[lo_c].values[keep_te]), np.abs(r_te[hi_c].values[keep_te])], 1).T))
        trows[f"{n} [{u}] - CV (train)"] = row_cv
        trows[f"{n} [{u}] - Test"] = row_te
        if has_s2 and f"s2_{n}" in te:
            kk = keep_te & te[f"s2_{n}"].notna().values
            trows[f"{n} [{u}] - Test, Study 2 curve model"] = metrics(np.abs(te[col].values[kk]), np.abs(te[f"s2_{n}"].values[kk]))
    T = pd.DataFrame(trows).T.rename(columns={"MAE": "MAE (unit)", "RMSE": "RMSE (unit)"})
    print("\n=== ALL TARGETS (relative errors on |value|; Az excludes 90 deg; t_peak excludes window-edge cases) ===")
    print(T[["n", "MAE (unit)", "MAPE (%)", "median APE (%)", "p95 APE (%)", "max APE (%)", "R2", "within 5% (%)", "band coverage (%)"]].round(2).to_string())
    T.round(4).to_csv(out_csv2)
    m9 = (te.angle == 90).values
    if m9.any():
        e9 = np.abs(r_te["peak_az_g"].values[m9] - te["peak_az"].values[m9])
        print(f"\nAz at 90 deg (constant model): mean abs error {e9.mean():.2f} g, band half-width {P.models['peak_az'].q_90:.2f} g, "
              f"coverage {100*np.mean((te.peak_az.values[m9] >= r_te.peak_az_lo_g.values[m9]) & (te.peak_az.values[m9] <= r_te.peak_az_hi_g.values[m9])):.0f}%")

    # ---------------- figure 1 (resultant) - same story as v3
    te = te.assign(pred=r_te.peak_res_g, lo=r_te.lo_g, hi=r_te.hi_g)
    te["err"] = 100 * (te.pred - te.peak_res) / te.peak_res
    if has_s2:
        te["study2_peak"] = te.s2_peak_res
        te["err_s2"] = 100 * (te.s2_peak_res - te.peak_res) / te.peak_res
    cvp = cv[cv.peak_res_cv.notna()].copy()
    cvp["err_cv"] = 100 * (cvp.peak_res_cv - cvp.peak_res_act) / cvp.peak_res_act
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    lim = [0, 1.05 * max(pk.peak_res.max(), te.pred.max())]
    a.plot(lim, lim, "k-", lw=0.8)
    a.fill_between(lim, [0.95 * x for x in lim], [1.05 * x for x in lim], color="grey", alpha=0.15, label="+-5%")
    a.scatter(tr.peak_res, r_tr.peak_res_g, s=10, alpha=0.5, label="train (in-sample)")
    a.scatter(cvp.peak_res_act, cvp.peak_res_cv, s=10, alpha=0.5, label="train (CV)")
    a.scatter(te.peak_res, te.pred, s=28, c="crimson", label="test")
    a.set(xlabel="Actual peak (g)", ylabel="Predicted peak (g)", title="Parity plot - peak resultant")
    a.legend()
    for k_, (col, lab) in enumerate((("angle", "Angle (deg)"), ("V", "V (m/s)")), start=1):
        a = ax[0, k_]
        a.axhspan(-5, 5, color="grey", alpha=0.15)
        a.axhline(0, color="k", lw=0.8)
        a.scatter(te[col], te.err, c="crimson", s=28, label="this predictor")
        if has_s2:
            a.scatter(te[col], te.err_s2, marker="x", c="tab:blue", s=30, label="Study 2 curve MLP")
        a.set(xlabel=lab, ylabel="Peak error (%)", title=f"Test error vs {lab.split(' ')[0].lower()}")
        a.legend()
    a = ax[1, 0]
    bins = np.linspace(0, max(20, te.err.abs().max() + 1, (te.err_s2.abs().max() + 1) if has_s2 else 0), 21)
    a.hist(cvp.err_cv.abs(), bins, alpha=0.5, density=True, label="train CV")
    a.hist(te.err.abs(), bins, alpha=0.6, density=True, label="test (this predictor)")
    if has_s2:
        a.hist(te.err_s2.abs(), bins, alpha=0.5, density=True, label="test (Study 2 MLP)")
    a.set(xlabel="|peak error| (%)", ylabel="density", title="Error distribution")
    a.legend()
    a = ax[1, 1]
    names = list(rows)
    x = np.arange(len(names))
    a.bar(x - 0.2, [rows[n]["MAPE (%)"] for n in names], 0.4, label="mean APE")
    a.bar(x + 0.2, [rows[n]["p95 APE (%)"] for n in names], 0.4, label="95th pct APE")
    a.set_xticks(x)
    a.set_xticklabels([n.replace(" (", "\n(").replace(" - ", "\n") for n in names], fontsize=8)
    a.set(ylabel="% error", title="Peak error summary")
    a.legend()
    P.plot_peak_vs_V((30, 50, 70, 90), ax=ax[1, 2], data=tr, test=te)
    ax[1, 2].set_title("Peak vs V (filled = train, hollow = test)\nshaded = 90% band, incl. extrapolation")
    fig.suptitle(f"Peak-acceleration predictor {VERSION} performance - {src}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)

    # ---------------- figure 2 (other targets)
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for j, (n, ttl) in enumerate((("peak_ax", "Peak Ax (g)"), ("peak_az", "Peak Az (g)"), ("t_peak", "Peak time (ms)"))):
        m, u, col = P.models[n], P.models[n].unit, P.models[n].spec["col"]
        cn = f"{n}_{u}"
        a = ax[0, j]
        main_te = te.angle < 90 if n == "peak_az" else np.ones(len(te), bool)
        kcv = cv[f"{n}_cv"].notna() & ((cv.angle < 90) if n == "peak_az" else True)
        xa, ya = cv.loc[kcv, f"{n}_act"], cv.loc[kcv, f"{n}_cv"]
        a.scatter(xa, ya, s=10, alpha=0.5, label="train (CV)")
        a.scatter(te[col][main_te], r_te[cn][main_te], s=26, c="crimson", label="test")
        if has_s2 and f"s2_{n}" in te:
            a.scatter(te[col][main_te], te[f"s2_{n}"][main_te], marker="x", s=26, c="tab:blue", label="Study 2 curve MLP")
        lo_, hi_ = min(xa.min(), te[col][main_te].min()), max(xa.max(), te[col][main_te].max())
        a.plot([lo_, hi_], [lo_, hi_], "k-", lw=0.8)
        if n == "t_peak":
            a.set_xscale("log"); a.set_yscale("log")
        a.set(xlabel=f"actual {ttl}", ylabel=f"predicted {ttl}", title=f"Parity - {ttl}")
        a.legend()
        a = ax[1, j]
        a.axhspan(-5, 5, color="grey", alpha=0.15)
        a.axhline(0, color="k", lw=0.8)
        e = 100 * (r_te[cn] - te[col]) / te[col].abs()
        a.scatter(te.angle[main_te], e[main_te], c="crimson", s=26, label="this predictor")
        if has_s2 and f"s2_{n}" in te:
            es = 100 * (te[f"s2_{n}"] - te[col]) / te[col].abs()
            a.scatter(te.angle[main_te], es[main_te], marker="x", c="tab:blue", s=26, label="Study 2 curve MLP")
        a.set(xlabel="Angle (deg)", ylabel="error (%)", title=f"Test error vs angle - {ttl}")
        a.legend()
    fig.suptitle(f"Other targets - {src}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png2, dpi=140)
    print(f"\nSaved {out_png}, {out_png2}, {out_csv}, {out_csv2}")
    if show:
        plt.show()
    return M, P, te


# ============================================================ regression self-test
def run_self_test(csv="peak_table.csv"):
    """Sanity checks; run after any edit. Prints PASS / FAIL / WARN per check, returns True if no FAIL."""
    res = []

    def chk(name, ok, detail="", warn=False):
        res.append("PASS" if ok else ("WARN" if warn else "FAIL"))
        print(f"  [{res[-1]}] {name} {detail}")

    raw = pd.read_csv(csv)
    need = ["V", "angle"] + [s["col"] for s in TARGETS.values()]
    chk("table has all target columns, no NaN", raw[need].notna().all().all())
    chk("no duplicate (V, angle)", not raw.duplicated(["V", "angle"]).any())
    print("  fitting (a few minutes) ...")
    P = PeakPredictor(csv)
    for n, m in P.models.items():
        qs = [m.qz_int, m.qz_ext, m.qz_low, m.q_90]
        chk(f"{n}: bands finite, positive, ordered int<=ext<=low", np.isfinite(qs).all() and min(qs) > 0 and m.qz_int <= m.qz_ext <= m.qz_low)
    allrows = pd.concat([P.d, P.d90])
    tr = P.predict_df(allrows)
    ape = 100 * np.abs(tr.peak_res_g.values - allrows.peak_res.values) / allrows.peak_res.values
    chk("peak_res in-sample mean error < 4% and max < 20%", ape.mean() < 4 and ape.max() < 20, f"(mean {ape.mean():.2f}%, max {ape.max():.1f}%)")
    for n, m in P.models.items():
        u = m.unit
        v, lo, hi = (tr.peak_res_g, tr.lo_g, tr.hi_g) if n == PRIMARY else (tr[f"{n}_{u}"], tr[f"{n}_lo_{u}"], tr[f"{n}_hi_{u}"])
        chk(f"{n}: lo <= value <= hi everywhere", bool(((lo <= v + 1e-9) & (v <= hi + 1e-9)).all()))
    chk("peak_res >= |peak_ax|, |peak_az|", bool((tr.peak_res_g + 1e-9 >= np.maximum(tr.peak_ax_g.abs(), tr.peak_az_g.abs())).all()))
    main = tr.angle < 90
    chk("peak_az negative for angle < 90", bool((tr.peak_az_g[main] < 0).all()))
    chk("t_peak positive", bool((tr.t_peak_ms > 0).all()))
    V = np.arange(20, 30.01, 0.5)
    bad = 0
    for a in range(25, 91, 5):
        p = P.predict_df(pd.DataFrame({"V": V, "angle": [a] * len(V)})).peak_res_g.values
        bad += int((np.diff(p) < -0.005 * p[:-1]).sum())
    chk("peak_res does not decrease with V (physics)", bad == 0, f"({bad} violations)", warn=True)
    q = pd.DataFrame({"V": [25.0, 33.0, 25.0, 25.0, 25.0, 25.0], "angle": [60, 60, 20, 87, 90, 30]})
    vec = P.predict_df(q)
    sca = pd.DataFrame([P.predict(v, a) for v, a in zip(q.V, q.angle)])
    chk("vectorised == one-by-one (all targets)", all(np.allclose(vec[c], sca[c].astype(float)) for c in vec.columns if vec[c].dtype.kind == "f"))
    chk("extrapolation flags", list(vec.extrapolating) == [False, True, True, True, False, False])
    P.save("_selftest.joblib")
    chk("classes importable by name (models can be loaded from other scripts)", PeakPredictor.__module__ != "__main__")
    chk("save/load round trip", np.allclose(PeakPredictor.load("_selftest.joblib").predict_df(q).t_peak_ms, vec.t_peak_ms))
    os.remove("_selftest.joblib")
    try:
        P.predict(25, 5)
        chk("rejects angle 5", False)
    except ValueError:
        chk("rejects angle 5", True)
    ok = "FAIL" not in res
    print("SELF-TEST", "PASSED" if ok else "FAILED", f"({res.count('PASS')} pass, {res.count('WARN')} warn, {res.count('FAIL')} fail)")
    return ok


# ============================================================ simple, presentation-friendly plots
def simple_plots(P, te, test_csv=None, prefix="simple", show=True):
    """5 easy-to-read figures.
    P        : fitted PeakPredictor (returned by evaluate)
    te       : test table (returned by evaluate) with columns V, angle, peak_res, pred, lo, hi, err
               (and err_s2 / study2_peak if the Study-2 test file was used)
    test_csv : Study-2 test file (optional, only needed for figure 5 - the curve example)
    """
    BLUE, RED, GREY = "#2b6cb0", "#d1342f", "#888888"
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False})
    has_s2 = "err_s2" in te.columns
    ours_lbl, s2_lbl = "New peak model", "Study 2 curve model"

    # ---------- 1. Actual vs predicted peak ----------
    fig, ax = plt.subplots(figsize=(6.5, 6))
    top = 1.05 * max(te.peak_res.max(), te.pred.max())
    ax.plot([0, top], [0, top], color="black", lw=1.2, label="perfect prediction")
    ax.fill_between([0, top], [0, 0.95 * top], [0, 1.05 * top], color=GREY, alpha=0.18, label="within 5%")
    if has_s2:
        ax.scatter(te.peak_res, te.study2_peak, marker="x", s=45, color=BLUE, label=s2_lbl)
    ax.scatter(te.peak_res, te.pred, s=40, color=RED, label=ours_lbl, zorder=3)
    ax.set(xlabel="Actual peak acceleration from simulation (g)", ylabel="Predicted peak acceleration (g)",
           title="Closer to the black line = better")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{prefix}_1_actual_vs_predicted.png", dpi=150)

    # ---------- 2. Average error by impact angle ----------
    bands = [("up to 45°", 0, 45), ("50° - 75°", 46, 75), ("80° - 85°", 76, 89), ("90° (vertical)", 90, 90)]
    names, e_new, e_s2, cnt = [], [], [], []
    for n, lo, hi in bands:
        m = (te.angle >= lo) & (te.angle <= hi)
        if m.sum():
            names.append(f"{n}\n({m.sum()} cases)")
            e_new.append(te.err[m].abs().mean())
            if has_s2:
                e_s2.append(te.err_s2[m].abs().mean())
    names.append("All test\ncases"); e_new.append(te.err.abs().mean())
    if has_s2:
        e_s2.append(te.err_s2.abs().mean())
    x = np.arange(len(names)); w = 0.38 if has_s2 else 0.6
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - (w / 2 if has_s2 else 0), e_new, w, color=RED, label=ours_lbl)
    ax.bar_label(b1, fmt="%.1f%%", padding=2)
    if has_s2:
        b2 = ax.bar(x + w / 2, e_s2, w, color=BLUE, label=s2_lbl)
        ax.bar_label(b2, fmt="%.1f%%", padding=2)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.2 * max(e_new + e_s2))
    ax.set(ylabel="Average error in peak (%)", title="Average error in the peak impact acceleration (lower = better)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{prefix}_2_average_error.png", dpi=150)

    # ---------- 3. How many predictions are accurate enough? ----------
    tol = [2, 5, 10]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    xs = np.arange(len(tol)); w = 0.38 if has_s2 else 0.6
    new_pct = [100 * (te.err.abs() <= t).mean() for t in tol]
    b1 = ax.bar(xs - (w / 2 if has_s2 else 0), new_pct, w, color=RED, label=ours_lbl)
    ax.bar_label(b1, fmt="%.0f%%", padding=2)
    if has_s2:
        s2_pct = [100 * (te.err_s2.abs() <= t).mean() for t in tol]
        b2 = ax.bar(xs + w / 2, s2_pct, w, color=BLUE, label=s2_lbl)
        ax.bar_label(b2, fmt="%.0f%%", padding=2)
    ax.set_xticks(xs); ax.set_xticklabels([f"error under {t}%" for t in tol])
    ax.set(ylim=(0, 112), ylabel="Share of test cases (%)", title="How often is the prediction accurate enough?")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{prefix}_3_accuracy_share.png", dpi=150)

    # ---------- 4. Peak vs impact speed, with uncertainty band ----------
    tr = pd.concat([P.d, P.d90])
    angles = [30, 60, 90]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    Vg = np.linspace(17, 33, 33)
    for ax, a in zip(axs, angles):
        r = P.predict_df(pd.DataFrame({"V": Vg, "angle": [a] * len(Vg)}))
        ax.fill_between(Vg, r.lo_g, r.hi_g, color=RED, alpha=0.2, label="90% range")
        ax.plot(Vg, r.peak_res_g, color=RED, lw=2, label="model prediction")
        s = tr[tr.angle == a]; ax.scatter(s.V, s.peak_res, s=22, color="black", label="simulation (used to train)")
        s = te[te.angle == a]
        if len(s):
            ax.scatter(s.V, s.peak_res, s=38, facecolors="white", edgecolors="black", linewidths=1.5,
                       zorder=4, label="simulation (hidden test)")
        ax.axvspan(*P.V_RANGE, color=GREY, alpha=0.08)
        ax.set(title=f"Entry angle {a}°", xlabel="Impact speed (m/s)")
    axs[0].set_ylabel("Peak acceleration (g)")
    axs[0].legend(frameon=False, loc="upper left", fontsize=10)
    fig.suptitle("Prediction vs impact speed (grey zone = speeds covered by simulations; outside it the model extrapolates)",
                 fontsize=13)
    fig.tight_layout(); fig.savefig(f"{prefix}_4_peak_vs_speed.png", dpi=150)

    # ---------- 5. Why the peak is missed by the curve model (worst case example) ----------
    if test_csv is not None and has_s2:
        c = pd.read_csv(test_csv)
        w_ = te.reindex(te.err_s2.abs().sort_values(ascending=False).index).iloc[0]
        g = c[(c.V == w_.V) & (c.theta == w_.angle)]
        t_, act, s2c = g.t.values, g.ResAcc_actual.values, g.ResAcc_pred.values
        i = act.argmax()
        fig, axs = plt.subplots(1, 2, figsize=(14, 5))
        for k, ax in enumerate(axs):
            ax.plot(t_, act, color="black", lw=2, label="simulation (truth)")
            ax.plot(t_, s2c, color=BLUE, lw=2, label=s2_lbl + " (curve)")
            ax.axhline(w_.pred, color=RED, ls="--", lw=2, label=f"{ours_lbl}: peak = {w_.pred:.1f} g")
            ax.axhspan(w_.lo, w_.hi, color=RED, alpha=0.12)
            ax.set(xlabel="Time after impact (ms)", ylabel="Acceleration (g)")
            if k == 1:
                ax.set_xlim(max(t_[i] - 0.6, 0), t_[i] + 0.6)
                ax.set_title("Zoom on the peak")
            else:
                ax.set_title(f"Full curve: speed {w_.V:g} m/s, angle {w_.angle:g}°")
                ax.legend(frameon=False)
        fig.suptitle(f"Worst case for the curve model: it reaches {s2c.max():.1f} g vs true {act.max():.1f} g "
                     f"({w_.err_s2:+.0f}%); new model error {w_.err:+.1f}%", fontsize=13)
        fig.tight_layout(); fig.savefig(f"{prefix}_5_curve_example.png", dpi=150)
    print("Saved:", ", ".join(f"{prefix}_{n}.png" for n in
          ["1_actual_vs_predicted", "2_average_error", "3_accuracy_share", "4_peak_vs_speed"] +
          (["5_curve_example"] if (test_csv is not None and has_s2) else [])))
    if show:
        plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="peak_table.csv")
    ap.add_argument("--test", default=None, help="Study-2 style test csv (optional)")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="run the regression checks and exit")
    ap.add_argument("--save", default=None, help="fit on ALL cases and save the predictor (joblib)")
    a = ap.parse_args(argv)
    if a.selftest:
        raise SystemExit(0 if run_self_test(a.data) else 1)
    M, P, te = evaluate(a.data, a.test, show=not a.no_show)
    simple_plots(P, te, a.test, show=not a.no_show)
    if a.save:
        PeakPredictor(a.data).save(a.save)     # production model: fitted on ALL cases in the table
    demo = pd.DataFrame({"V": [25, 33, 25, 25, 25, 22], "angle": [60, 60, 20, 87, 90, 28]})
    cols = ["V", "angle", "peak_res_g", "lo_g", "hi_g", "peak_ax_g", "peak_az_g", "peak_az_lo_g", "peak_az_hi_g", "t_peak_ms", "t_peak_lo_ms", "t_peak_hi_ms", "route"]
    print("\nExamples:\n" + P.predict_df(demo)[cols].round(2).to_string(index=False))



if __name__ == "__main__":
    # re-import this file under its real module name so that saved models (pickles) can be loaded from other scripts
    import importlib, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    importlib.import_module(os.path.splitext(os.path.basename(__file__))[0]).main()
