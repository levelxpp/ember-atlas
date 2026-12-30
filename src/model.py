"""Which mines will be hot in the next three years? Tested on later years AND on countries never seen in training."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import BallTree
from xgboost import XGBClassifier

OUT = Path(__file__).resolve().parents[1] / "outputs"
YEARS = list(range(2012, 2024))
HELD_OUT = ["China", "India", "Indonesia", "United States of America", "Russia", "South Africa", "Australia"]
TRAIN_ORIGINS, TEST_ORIGIN = range(2014, 2018), 2020


def main():
    s = pd.read_csv(OUT / "mine_sites.csv", index_col="site")
    link = pd.read_csv(OUT / "site_heat_links.csv"); src = pd.read_csv(OUT / "heat_sources.csv")
    cols = [f"heat_{y}" for y in YEARS]
    h, v = s[cols].to_numpy(), src[cols].to_numpy()
    v = np.where(src.plant_heat.to_numpy()[:, None], 0, v)   # drop heat explained by plants
    own = link.groupby("site").heat_id.agg(set).to_dict()
    at = np.radians(s[["lat", "lon"]].to_numpy())
    tree = BallTree(np.radians(src[["lat", "lon"]].to_numpy()), metric="haversine")
    near = {r: [np.array([k for k in q if k not in own.get(i, ())], int) for i, q in zip(s.index, tree.query_radius(at, r / 6371))] for r in (10, 50)}
    around = BallTree(at, metric="haversine").query_radius(at, 25 / 6371)
    area = s.area_km2.to_numpy()

    def features(year):                      # uses nothing after `year`
        t = year - 2012; last = h[:, t - 2:t + 1]
        f = {"heat_now": last[:, 2], "heat_prev": last[:, 1], "heat_prev2": last[:, 0], "active3": (last > 0).sum(1), "slope": last[:, 2] - last[:, 0],
             "area": area, "n_poly": s.n_poly.to_numpy(), "shape": (s.perim_km / np.sqrt(s.area_km2.clip(lower=1e-4))).to_numpy()}
        for r in near:
            f[f"nb_heat{r}"] = np.array([v[k, t].sum() for k in near[r]]); f[f"nb_active{r}"] = np.array([(v[k, t] > 0).sum() for k in near[r]])
        f["mines25"] = np.array([len(k) - 1 for k in around])
        f["hotmines25"] = np.array([(h[k, t] > 0).sum() - (h[i, t] > 0) for i, k in enumerate(around)])
        f["mine_area25"] = np.array([area[k].sum() for k in around])
        return pd.DataFrame(f)

    future = lambda year: (h[:, year - 2011:year - 2008] > 0).any(1).astype(int)
    group = np.where(s.country.isin(HELD_OUT), s.country, "Rest of world")
    f_train = {t: features(t) for t in TRAIN_ORIGINS}; x_test, y = features(TEST_ORIGIN), future(TEST_ORIGIN)
    p = np.zeros(len(s))
    for g in np.unique(group):
        x = pd.concat([f_train[t][group != g] for t in TRAIN_ORIGINS]); yy = np.concatenate([future(t)[group != g] for t in TRAIN_ORIGINS])
        p[group == g] = np.mean([XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.04, subsample=.8, colsample_bytree=.7, min_child_weight=5,
                                               reg_lambda=5, random_state=k, n_jobs=2).fit(x, yy).predict_proba(x_test[group == g])[:, 1] for k in range(3)], axis=0)
    rules = {"XGBoost, unseen countries": p, "Rule: all heat so far": h[:, :9].sum(1), "Rule: hottest of last 3 years": h[:, 6:9].max(1), "Rule: heat this year": h[:, 8]}
    # confidence intervals resample 1-degree map cells, because neighbouring mines are not independent
    cell = (np.floor(s.lat) * 1000 + np.floor(s.lon)).to_numpy(); u = np.unique(cell); ix = {a: np.flatnonzero(cell == a) for a in u}
    rng = np.random.default_rng(1); boot = [np.concatenate([ix[a] for a in rng.choice(u, len(u))]) for _ in range(1000)]
    res = {"n": len(s), "positives": int(y.sum()), "models": {}, "by_country": {}}
    for name, q in rules.items():
        b = [average_precision_score(y[i], q[i]) for i in boot]; d = [average_precision_score(y[i], p[i]) - average_precision_score(y[i], q[i]) for i in boot]
        res["models"][name] = {"auc": roc_auc_score(y, q), "ap": average_precision_score(y, q), "ap_ci": list(np.percentile(b, [2.5, 97.5])), "xgb_gain_ci": list(np.percentile(d, [2.5, 97.5]))}
    for g in np.unique(group):
        k = group == g; res["by_country"][g] = {"sites": int(k.sum()), "hot": int(y[k].sum()), "auc": roc_auc_score(y[k], p[k])}
    cool = (h[:, :9] == 0).all(1); res["new_heat"] = {"cool_sites": int(cool.sum()), "became_hot": int(y[cool].sum())}
    (OUT / "model_results.json").write_text(json.dumps(res, indent=1))
    s.assign(p_hot_2021_23=p.round(4), hot_2021_23=y)[["country", "lat", "lon", "area_km2", "p_hot_2021_23", "hot_2021_23"]].sort_values("p_hot_2021_23", ascending=False).to_csv(OUT / "scores.csv")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
