"""
EZ invest - tactische S&P 500-allocatie met de methodes uit Financial Services Analytics (UGent)

Wat het programma doet
  1. Leest de dagelijkse dataset (S&P 500, 3-maands T-bill, 10-jaarsrente, VIX) en maakt er maanddata van.
  2. Bouwt features die op het einde van maand t gekend zijn (geen look-ahead bias).
  3. Backtest met een expanding window: op het einde van elke maand t wordt elk model
     opnieuw geschat op ALLE data tot en met t, en voorspelt het de excess return van maand t+1.
  4. Zet voorspellingen om in posities (bullish = 100% aandelen, bearish = 100% cash/T-bill).
  5. Horse race: statistische nauwkeurigheid (MSE, R2_OS, accuracy) en economische waarde
     (rendement, volatiliteit, Sharpe ratio, max drawdown) op dezelfde out-of-sample periode.
  6. Dagelijkse check: past de laatst geschatte modellen toe op de data van vandaag
     ("wat als de maand vandaag zou eindigen?") en waarschuwt als een signaal dreigt te kantelen.
  7. Schrijft results.json en een interactief dashboard (dashboard.html).

Modellen (zoals in de les)
  - Buy-and-hold (benchmark)
  - Historisch gemiddelde (expanding mean)                              [L8 horse race]
  - AR(1):  Y_t = b0 + b1*Y_{t-1} + e_t                                  [L5/L8]
  - ARX:    Y_t = b0 + b1*Y_{t-1} + b2*X_{t-1} + e_t, X = volatiliteit    [L8]
  - ARX met alle predictors: excess return, volatiliteit, VIX, term spread,
    momentum (12-1) en verandering van de T-bill-rente, allemaal gelagd   [L8]
  - Logit-GLM: P(Y_{t+1} > 0) = exp(z)/(1+exp(z)), cutoff k = 0.5          [L10]
  - Logit-GLM met alle predictors (idem + afstand tot SMA10)              [L10]
  - Faber-regel: beleg als P_t >= m * SMA10_t, m = 1                       [L2/L8]
  - Faber met grid search op m in [0.80, 1.20] (stap 0.01), criterium Sharpe ratio,
    telkens enkel op het verleden gekozen                                  [L8]
  - Combinatie: meerderheidsstem (>= 3 van 5 signalen bullish), in twee varianten
    (basis en uitgebreid); beide vooraf vastgelegd, niet achteraf gekozen.

Gebruik:
  python3 ez_invest.py            -> gebruikt sp500_dataset.csv in deze map
  python3 ez_invest.py --update   -> downloadt eerst de nieuwste koersen (vereist: pip install yfinance)
"""
import json, sys, os, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore", module="statsmodels")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "sp500_dataset.csv")
FIRST_TARGET = "2010-01-31"   # eerste maand waarvan het rendement in de trainingsdata zit
OOS_START = "2013-01-31"      # eerste out-of-sample maand (3 jaar initiële training)
M_GRID = np.round(np.arange(0.80, 1.2001, 0.01), 2)

# predictors (allemaal gekend op het einde van maand t)
X_AR = ["ex"]
X_ARX = ["ex", "vol"]
X_ARX_ALL = ["ex", "vol", "vix", "term", "mom", "dtb"]
X_LOGIT = ["ex", "gap", "vol"]
X_LOGIT_ALL = ["ex", "gap", "vol", "vix", "term", "mom", "dtb"]
FEATS = sorted(set(X_ARX_ALL + X_LOGIT_ALL))
LABELS = {"ex": "excess return t", "vol": "volatiliteit t", "gap": "afstand SMA10 t", "vix": "VIX t",
          "term": "term spread t", "mom": "momentum 12-1", "dtb": "Δ T-bill t"}


# ---------------------------------------------------------------- 1. data
def update_dataset(path, start="2009-01-01"):
    """Haalt ^GSPC, ^IRX, ^VIX (Yahoo Finance) en DGS10 (FRED) opnieuw op en overschrijft de dataset."""
    import yfinance as yf

    def hist(sym):
        for attempt in range(4):                      # Yahoo faalt soms even: opnieuw proberen
            try:
                h = yf.Ticker(sym).history(start=start, auto_adjust=False, actions=False)
                if len(h):
                    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
                    return h
            except Exception as e:
                print(f"  {sym}: poging {attempt + 1} mislukt ({e})")
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"Kon {sym} niet ophalen bij Yahoo Finance")

    g, i, v = hist("^GSPC"), hist("^IRX"), hist("^VIX")
    d = pd.DataFrame({"open": g["Open"], "high": g["High"], "low": g["Low"], "close": g["Close"],
                      "volume": g["Volume"]})
    d["tbill_3m_pct"] = i["Close"].reindex(d.index).ffill()
    d["vix"] = v["Close"].reindex(d.index).ffill()
    # 10-jaarsrente: FRED (DGS10) is de bron; FRED publiceert met 1 dag vertraging,
    # dus de laatste dagen worden aangevuld met ^TNX (Yahoo, quasi identiek).
    y10 = pd.Series(dtype=float)
    try:
        f = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10", na_values=".")
        f.columns = ["date", "y10"]
        y10 = f.assign(date=pd.to_datetime(f["date"])).set_index("date")["y10"].dropna()
    except Exception as e:
        print(f"  FRED DGS10 niet bereikbaar ({e}); enkel ^TNX gebruikt")
    try:
        tnx = hist("^TNX")["Close"]
        y10 = y10.combine_first(tnx.loc[tnx.index > (y10.index.max() if len(y10) else pd.Timestamp(0))])
    except Exception as e:
        print(f"  ^TNX niet bereikbaar ({e})")
    d["y10_pct"] = y10.reindex(d.index.union(y10.index)).sort_index().ffill().reindex(d.index).bfill()
    d = d.dropna(subset=["close"])
    if len(d) < 1000 or d[["tbill_3m_pct", "vix", "y10_pct"]].isna().any().any():
        raise RuntimeError("Gedownloade dataset is onvolledig; bestaande dataset niet overschreven")
    d.index.name = "date"
    d.reset_index().to_csv(path, index=False, float_format="%.4f")
    print(f"Dataset bijgewerkt: {d.index[0].date()} t/m {d.index[-1].date()} ({len(d)} dagen)")


def load_daily(path):
    d = pd.read_csv(path, parse_dates=["date"]).sort_values("date").set_index("date")
    d["logret"] = np.log(d["close"]).diff()
    return d


def make_monthly(d):
    """Maanddata. Alles in rij t is gekend op het einde van maand t."""
    last_day = d.index[-1]
    m = pd.DataFrame({
        "close": d["close"].resample("ME").last(),
        "tbill": d["tbill_3m_pct"].resample("ME").last(),
        "y10": d["y10_pct"].resample("ME").last(),
        "vix_lvl": d["vix"].resample("ME").last(),
        # gerealiseerde volatiliteit van de dagrendementen binnen de maand, geannualiseerd
        "vol": d["logret"].resample("ME").std() * np.sqrt(252),
    })
    # laatste maand is onvolledig zolang de data niet tot de laatste werkdag van die maand loopt
    partial = last_day < pd.offsets.BMonthEnd().rollback(m.index[-1])
    m["sma10"] = m["close"].rolling(10).mean()          # 10-maands voortschrijdend gemiddelde
    m["gap"] = m["close"] / m["sma10"] - 1              # afstand tot SMA10
    m["ret"] = m["close"].pct_change()                  # eenvoudig maandrendement R_t
    m["rf"] = m["tbill"].shift(1) / 100 / 12            # risicovrij rendement van maand t (rente gekend eind t-1)
    m["ex"] = m["ret"] - m["rf"]                        # excess return van maand t
    m["vix"] = m["vix_lvl"] / 100                       # VIX als decimaal (impliciete volatiliteit)
    m["term"] = (m["y10"] - m["tbill"]) / 100           # term spread: 10 jaar - 3 maanden
    m["mom"] = m["close"].shift(1) / m["close"].shift(12) - 1   # momentum 12-1 (laatste maand overgeslagen)
    m["dtb"] = m["tbill"].diff() / 100                  # verandering van de T-bill-rente in maand t
    m["target"] = m["ex"].shift(-1)                     # Y: excess return van maand t+1
    return m, partial, last_day


# ---------------------------------------------------------------- 2. modellen
def ols_fit(y, X):
    return sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()


def logit_fit(y01, X):
    return sm.Logit(y01, sm.add_constant(X, has_constant="add")).fit(disp=0, maxiter=200)


def predict(fit, x_new):
    return float(fit.predict(np.r_[1.0, np.asarray(x_new, float)].reshape(1, -1))[0])


def sharpe(r, rf):
    ex = r - rf
    sd = ex.std(ddof=1)
    return np.nan if not sd > 0 else ex.mean() / sd * np.sqrt(12)


def faber_weights(m, mult):
    """Positie in maand t+1 = 1 als P_t >= mult*SMA10_t (gelagd signaal, zoals lag() in R)."""
    return (m["close"] >= mult * m["sma10"]).astype(float).shift(1)


def best_m_path(m, t_list):
    """Grid search op m: voor elke t de m met de hoogste Sharpe ratio over FIRST_TARGET..t (enkel verleden).
    Gevectoriseerd: per m één keer de rendementen, daarna cumulatieve sommen -> snel."""
    win = m.index >= FIRST_TARGET
    rf = m["rf"]
    ex_all = {}
    for mult in M_GRID:
        w = faber_weights(m, mult)
        r = w * m["ret"] + (1 - w) * rf
        ex_all[mult] = (r - rf)[win]
    E = pd.DataFrame(ex_all)                          # rijen = maanden, kolommen = m
    n = E.notna().cumsum()
    s1, s2 = E.fillna(0).cumsum(), (E.fillna(0) ** 2).cumsum()
    var = (s2 - s1 ** 2 / n) / (n - 1)
    sd = np.sqrt(var.where(var > 1e-14))
    SR = (s1 / n) / sd * np.sqrt(12)
    out = {}
    for t in t_list:
        row = SR.loc[t]
        if row.notna().any():
            best = row.max()
            cands = [mult for mult in M_GRID if abs(row[mult] - best) <= 1e-12]
            out[t] = float(min(cands, key=lambda x: abs(x - 1)))  # bij gelijkstand: dichtst bij 1
        else:
            out[t] = 1.0
    return out


# ---------------------------------------------------------------- 3. backtest (expanding window)
def backtest(m):
    first_feat = pd.Timestamp(FIRST_TARGET) - pd.offsets.MonthEnd(1)
    # forecast-tijdstippen t: van (OOS_START - 1 maand) tot de laatste volledige maand
    t_list = [t for t in m.index if t >= pd.Timestamp(OOS_START) - pd.offsets.MonthEnd(1)]
    m_star = best_m_path(m, t_list)
    rec, fits = [], {}
    for t in t_list:
        # trainingsparen (features_s, target_s) met s+1 <= t  ->  s <= t-1 maand
        base = m.loc[(m.index >= first_feat) & (m.index < t)]
        tr = base.dropna(subset=X_LOGIT + ["target"])
        tr_all = base.dropna(subset=FEATS + ["target"])
        xt = m.loc[t]
        y = tr["target"].values
        fits = dict(
            ar=ols_fit(y, tr[X_AR].values),
            arx=ols_fit(y, tr[X_ARX].values),
            arx_all=ols_fit(tr_all["target"].values, tr_all[X_ARX_ALL].values),
            logit=logit_fit((y > 0).astype(int), tr[X_LOGIT].values),
            logit_all=logit_fit((tr_all["target"].values > 0).astype(int), tr_all[X_LOGIT_ALL].values))
        rec.append(dict(
            t=t, f_mean=float(y.mean()),
            f_ar=predict(fits["ar"], xt[X_AR]), f_arx=predict(fits["arx"], xt[X_ARX]),
            f_arx_all=predict(fits["arx_all"], xt[X_ARX_ALL]),
            p_up=predict(fits["logit"], xt[X_LOGIT]), p_up_all=predict(fits["logit_all"], xt[X_LOGIT_ALL]),
            m_star=m_star[t],
            faber1=float(xt["close"] >= xt["sma10"]),
            faber_grid=float(xt["close"] >= m_star[t] * xt["sma10"]),
            n_train=len(tr), n_train_all=len(tr_all)))
    f = pd.DataFrame(rec).set_index("t")
    # signalen (bullish = 1): verwachte excess return > 0, of kans op stijging > cutoff 0.5
    f["s_mean"] = (f["f_mean"] > 0).astype(float)
    f["s_ar"] = (f["f_ar"] > 0).astype(float)
    f["s_arx"] = (f["f_arx"] > 0).astype(float)
    f["s_arx_all"] = (f["f_arx_all"] > 0).astype(float)
    f["s_logit"] = (f["p_up"] > 0.5).astype(float)
    f["s_logit_all"] = (f["p_up_all"] > 0.5).astype(float)
    f["s_combo"] = (f[COMBO_BASE].sum(axis=1) >= 3).astype(float)
    f["s_combo_all"] = (f[COMBO_ALL].sum(axis=1) >= 3).astype(float)
    return f, fits


COMBO_BASE = ["s_mean", "s_ar", "s_arx", "s_logit", "faber_grid"]
COMBO_ALL = ["s_mean", "s_ar", "s_arx_all", "s_logit_all", "faber_grid"]

# naam -> (signaalkolom, voorspellingskolom of None)
STRATS = {
    "Historisch gemiddelde": ("s_mean", "f_mean"),
    "AR(1)": ("s_ar", "f_ar"),
    "ARX (volatiliteit)": ("s_arx", "f_arx"),
    "ARX (alle predictors)": ("s_arx_all", "f_arx_all"),
    "Logit-GLM": ("s_logit", None),
    "Logit-GLM (alle predictors)": ("s_logit_all", None),
    "Faber (m = 1)": ("faber1", None),
    "Faber (grid search m)": ("faber_grid", None),
    "Combinatie (basis)": ("s_combo", None),
    "Combinatie (uitgebreid)": ("s_combo_all", None),
}


# ---------------------------------------------------------------- 4. evaluatie
def drawdown(r):
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def perf(r, rf, w):
    ann_ret = (1 + r).prod() ** (12 / len(r)) - 1
    return dict(ann_return=ann_ret, ann_vol=r.std(ddof=1) * np.sqrt(12), sharpe=sharpe(r, rf),
                max_dd=float(drawdown(r).min()), invested=float(w.mean()),
                switches=int((w.diff().abs() > 0).sum()), final_wealth=float((1 + r).prod()))


def evaluate(m, f):
    # positie bepaald eind t, toegepast op maand t+1
    nxt = m[["ret", "rf", "ex"]].shift(-1).loc[f.index].dropna()
    f = f.loc[nxt.index]
    strategies = {"Buy-and-hold": pd.Series(1.0, index=f.index)}
    strategies.update({k: f[c] for k, (c, _) in STRATS.items()})
    out, series = {}, {}
    for name, w in strategies.items():
        r = w * nxt["ret"] + (1 - w) * nxt["rf"]
        out[name] = perf(r, nxt["rf"], w)
        series[name] = r
    # statistische horse race (excess return voorspellingen)
    y = nxt["ex"]
    mse = {k: float(((y - f[fc]) ** 2).mean()) for k, (_, fc) in STRATS.items() if fc}
    r2_os = {k: 1 - v / mse["Historisch gemiddelde"] for k, v in mse.items()}
    up = (y > 0).astype(int)
    conf = {}
    for name, (col, _) in STRATS.items():
        p = f[col].astype(int)
        tp = int(((p == 1) & (up == 1)).sum()); fp = int(((p == 1) & (up == 0)).sum())
        tn = int(((p == 0) & (up == 0)).sum()); fn = int(((p == 0) & (up == 1)).sum())
        conf[name] = dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=(tp + tn) / len(p),
                          precision=tp / (tp + fp) if tp + fp else None,
                          recall=tp / (tp + fn) if tp + fn else None)
    conf["Altijd koopsignaal (referentie)"] = dict(TP=int(up.sum()), FP=int((1 - up).sum()), TN=0, FN=0,
                                                   accuracy=float(up.mean()), precision=float(up.mean()), recall=1.0)
    return out, series, mse, r2_os, conf, nxt, f


def in_sample_grid(m, t_end):
    win = (m.index >= FIRST_TARGET) & (m.index <= t_end)
    res = []
    for x in M_GRID:
        w = faber_weights(m, x)
        r = w * m["ret"] + (1 - w) * m["rf"]
        sr = sharpe(r[win], m["rf"][win])
        res.append(dict(m=float(x), sharpe=None if np.isnan(sr) else float(sr)))
    return res


def coef_table(fit, names):
    return dict(names=["β0 (intercept)"] + [f"β{j + 1} ({LABELS[n]})" for j, n in enumerate(names)],
                b=[float(x) for x in fit.params], p=[float(x) for x in fit.pvalues])


# ---------------------------------------------------------------- 5. dagelijkse check
def live_check(d, m, full, partial, fits, now):
    """Past de laatst geschatte modellen toe op de data van vandaag, alsof de maand vandaag eindigt.
    Indicatief: de echte signalen worden pas op het einde van de maand vastgelegd."""
    t_now = full.index[-1]
    if not partial:   # data eindigt op de laatste werkdag van de maand: de maandsignalen zijn de live signalen
        return dict(available=False)
    cur = d.loc[d.index > t_now]
    lt = full.loc[t_now]
    close = cur["close"].iloc[-1]
    rf_m = lt["tbill"] / 100 / 12
    days_month = len(pd.bdate_range(t_now + pd.Timedelta(days=1), m.index[-1]))
    frac = min(1.0, len(cur) / max(days_month, 1))
    sma_live = (full["close"].iloc[-9:].sum() + close) / 10     # SMA10 als de maand vandaag zou sluiten
    x = dict(
        ex=close / lt["close"] - 1 - rf_m * frac,                 # excess return maand-tot-nu
        vol=cur["logret"].std() * np.sqrt(252) if len(cur) >= 3 else lt["vol"],
        gap=close / sma_live - 1,
        vix=cur["vix"].iloc[-1] / 100,
        term=(cur["y10_pct"].iloc[-1] - cur["tbill_3m_pct"].iloc[-1]) / 100,
        mom=lt["close"] / full["close"].iloc[-12] - 1,
        dtb=(cur["tbill_3m_pct"].iloc[-1] - lt["tbill"]) / 100)
    sig = dict(
        mean=int(now.f_mean > 0),
        ar=predict(fits["ar"], [x[k] for k in X_AR]),
        arx=predict(fits["arx"], [x[k] for k in X_ARX]),
        arx_all=predict(fits["arx_all"], [x[k] for k in X_ARX_ALL]),
        logit=predict(fits["logit"], [x[k] for k in X_LOGIT]),
        logit_all=predict(fits["logit_all"], [x[k] for k in X_LOGIT_ALL]))
    faber1 = int(close >= sma_live)
    faber_grid = int(close >= now.m_star * sma_live)
    s = dict(mean=sig["mean"], ar=int(sig["ar"] > 0), arx=int(sig["arx"] > 0), arx_all=int(sig["arx_all"] > 0),
             logit=int(sig["logit"] > 0.5), logit_all=int(sig["logit_all"] > 0.5), faber1=faber1, faber_grid=faber_grid)
    combo = int(s["mean"] + s["ar"] + s["arx"] + s["logit"] + s["faber_grid"] >= 3)
    combo_all = int(s["mean"] + s["ar"] + s["arx_all"] + s["logit_all"] + s["faber_grid"] >= 3)
    names = {"Historisch gemiddelde": ("mean", "s_mean", None), "AR(1)": ("ar", "s_ar", sig["ar"]),
             "ARX (volatiliteit)": ("arx", "s_arx", sig["arx"]),
             "ARX (alle predictors)": ("arx_all", "s_arx_all", sig["arx_all"]),
             "Logit-GLM": ("logit", "s_logit", sig["logit"]),
             "Logit-GLM (alle predictors)": ("logit_all", "s_logit_all", sig["logit_all"]),
             "Faber (m = 1)": ("faber1", "faber1", close / sma_live - 1),
             "Faber (grid search m)": ("faber_grid", "faber_grid", close / (now.m_star * sma_live) - 1)}
    rows = {k: dict(live=s[a], month=int(now[c]), value=None if v is None else float(v)) for k, (a, c, v) in names.items()}
    return dict(available=True, date=str(d.index[-1].date()), days_in_month=int(len(cur)), frac=float(frac),
                features={k: float(v) for k, v in x.items()}, sma_live=float(sma_live),
                faber_threshold=float(now.m_star * sma_live), rows=rows,
                combo=combo, combo_all=combo_all, combo_month=int(now.s_combo), combo_all_month=int(now.s_combo_all))


# ---------------------------------------------------------------- 6. main
def main():
    t0 = time.time()
    if "--update" in sys.argv:
        update_dataset(DATA)
    d = load_daily(DATA)
    m, partial, last_day = make_monthly(d)
    full = m.iloc[:-1] if partial else m       # enkel volledige maanden voor modellen en backtest
    f, fits = backtest(full)
    perf_tab, series, mse, r2_os, conf, nxt, f_eval = evaluate(full, f)
    ret_month = nxt.index + pd.offsets.MonthEnd(1)   # rij t = positie gekozen eind t, rendement van maand t+1

    # huidig signaal: forecasts gemaakt eind laatste volledige maand -> positie voor de lopende maand
    now = f.iloc[-1]
    t_now = f.index[-1]
    lt = full.loc[t_now]
    live_sma = full["close"].iloc[-10:].mean()   # SMA10 op basis van de laatste 10 volledige maanden
    signals = {
        "Historisch gemiddelde": dict(signal=int(now.s_mean), value=now.f_mean, kind="verwachte excess return"),
        "AR(1)": dict(signal=int(now.s_ar), value=now.f_ar, kind="verwachte excess return"),
        "ARX (volatiliteit)": dict(signal=int(now.s_arx), value=now.f_arx, kind="verwachte excess return"),
        "ARX (alle predictors)": dict(signal=int(now.s_arx_all), value=now.f_arx_all, kind="verwachte excess return"),
        "Logit-GLM": dict(signal=int(now.s_logit), value=now.p_up, kind="kans op positieve excess return"),
        "Logit-GLM (alle predictors)": dict(signal=int(now.s_logit_all), value=now.p_up_all,
                                            kind="kans op positieve excess return"),
        "Faber (m = 1)": dict(signal=int(now.faber1), value=float(lt.gap), kind="afstand tot SMA10"),
        "Faber (grid search m)": dict(signal=int(now.faber_grid), value=now.m_star, kind="gekozen m"),
    }
    live = live_check(d, m, full, partial, fits, now)

    # daily data voor de koersgrafiek (vanaf 2010)
    dd = d.loc["2010-01-01":]
    daily_sma = full["sma10"].reindex(dd.index, method="ffill")
    feat_now = {k: float(lt[k]) for k in FEATS}
    res = dict(
        meta=dict(data_start=str(d.index[0].date()), data_end=str(last_day.date()),
                  partial_month=bool(partial), signal_month_end=str(t_now.date()),
                  oos_start=str(ret_month[0].date()), oos_end=str(ret_month[-1].date()),
                  oos_months=len(nxt), first_target=FIRST_TARGET,
                  last_close=float(d["close"].iloc[-1]), last_vix=float(d["vix"].iloc[-1]),
                  last_tbill=float(d["tbill_3m_pct"].iloc[-1]), last_y10=float(d["y10_pct"].iloc[-1]),
                  live_sma10=float(live_sma), live_gap=float(d["close"].iloc[-1] / live_sma - 1),
                  day_change=float(d["close"].iloc[-1] / d["close"].iloc[-2] - 1),
                  ath=float(d["close"].max()), dd_now=float(d["close"].iloc[-1] / d["close"].max() - 1),
                  generated=time.strftime("%Y-%m-%d %H:%M"), runtime_s=None),
        signals=signals, combo=int(now.s_combo), combo_all=int(now.s_combo_all), live=live,
        features_now=feat_now, feature_labels=LABELS,
        latest_models=dict(ar=coef_table(fits["ar"], X_AR), arx=coef_table(fits["arx"], X_ARX),
                           arx_all=coef_table(fits["arx_all"], X_ARX_ALL),
                           logit=coef_table(fits["logit"], X_LOGIT),
                           logit_all=coef_table(fits["logit_all"], X_LOGIT_ALL),
                           n_train=int(now.n_train), n_train_all=int(now.n_train_all)),
        perf=perf_tab, mse=mse, r2_os=r2_os, conf=conf,
        grid_in_sample=in_sample_grid(full, full.index[-1]),
        daily=dict(date=[str(x.date()) for x in dd.index], close=dd["close"].round(2).tolist(),
                   sma10=[None if pd.isna(x) else round(float(x), 2) for x in daily_sma],
                   dd=(dd["close"] / d["close"].cummax().loc[dd.index] - 1).round(4).tolist(),
                   vix=dd["vix"].round(2).tolist()),
        monthly=dict(date=[str(x.date()) for x in ret_month],
                     wealth={k: (1 + v).cumprod().round(4).tolist() for k, v in series.items()},
                     dd={k: drawdown(v).round(4).tolist() for k, v in series.items()},
                     p_up=f_eval["p_up"].round(4).tolist(), p_up_all=f_eval["p_up_all"].round(4).tolist(),
                     m_star=f_eval["m_star"].tolist(),
                     f_ar=f_eval["f_ar"].round(5).tolist(), f_arx=f_eval["f_arx"].round(5).tolist(),
                     f_arx_all=f_eval["f_arx_all"].round(5).tolist(),
                     f_mean=f_eval["f_mean"].round(5).tolist(), real=nxt["ex"].round(5).tolist()),
    )
    res["meta"]["runtime_s"] = round(time.time() - t0, 1)
    js = json.dumps(res, default=float).replace("NaN", "null")
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        fh.write(js)
    tpl = open(os.path.join(HERE, "dashboard_template.html"), encoding="utf-8").read()
    lib = os.path.join(HERE, "chart.umd.min.js")       # Chart.js lokaal inbouwen: dashboard werkt offline
    if os.path.exists(lib):
        cdn = '<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>'
        tpl = tpl.replace(cdn, "<script>" + open(lib, encoding="utf-8").read().replace("</script", "<\\/script") + "</script>")
    with open(os.path.join(HERE, "dashboard.html"), "w", encoding="utf-8") as fh:
        fh.write(tpl.replace("/*__DATA__*/null", js.replace("</", "<\\/")))

    # korte samenvatting in de console
    print(f"Data: {res['meta']['data_start']} t/m {res['meta']['data_end']}  |  out-of-sample: "
          f"{res['meta']['oos_start']} t/m {res['meta']['oos_end']} ({len(nxt)} maanden)")
    print(pd.DataFrame(perf_tab).T.round(4).to_string())
    print("R2_OS:", {k: round(v, 4) for k, v in r2_os.items()})
    print("Signaal voor de maand na", t_now.date(), "->", {k: v["signal"] for k, v in signals.items()},
          "combo basis:", int(now.s_combo), "combo uitgebreid:", int(now.s_combo_all))
    if live.get("available"):
        print("Dagelijkse check", live["date"], "-> combo basis:", live["combo"], "uitgebreid:", live["combo_all"])
    print(f"Klaar in {res['meta']['runtime_s']} s")


if __name__ == "__main__":
    main()
