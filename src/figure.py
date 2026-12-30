"""Draw the two README figures from the pipeline outputs."""
import json
import sys
from pathlib import Path
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
YEARS = list(range(2012, 2024))
RED, GREY, BLUE = "#D9480F", "#5F6B76", "#1F5FBF"


def draw():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight"})
    s = pd.read_csv(ROOT / "outputs/mine_sites.csv"); src = pd.read_csv(ROOT / "outputs/heat_sources.csv")
    land = gpd.read_file(ROOT / "data/countries.geojson").to_crs("+proj=robin"); land["geometry"] = land.simplify(15000)
    pts = gpd.GeoSeries(gpd.points_from_xy(s.lon, s.lat), crs=4326).to_crs("+proj=robin")
    mean3 = s[["heat_2021", "heat_2022", "heat_2023"]].mean(axis=1); hot = mean3 > 0

    fig = plt.figure(figsize=(8.5, 8.4), layout="constrained"); gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1])
    a = fig.add_subplot(gs[0, :]); land.plot(ax=a, color="#E9E9E6", edgecolor="white", lw=.3)
    a.scatter(pts.x[~hot], pts.y[~hot], s=4, c="#6F8499", lw=0, label="No persistent heat")
    a.scatter(pts.x[hot], pts.y[hot], s=6 + mean3[hot] / 18, facecolor=RED, edgecolor="white", lw=.4, alpha=.8)
    for n in (100, 1000, 5000):
        a.scatter([], [], s=6 + n / 18, facecolor=RED, edgecolor="white", lw=.4, alpha=.8, label=f"{n:,} detections a year")
    top = pts[mean3.idxmax()]
    a.annotate("Jharia, India:\nthe hottest site", (top.x, top.y), xytext=(top.x - 1.2e6, -3.0e6), ha="center", va="top", fontsize=10, arrowprops=dict(arrowstyle="-", color="#333", lw=.8, shrinkB=14))
    a.set_axis_off(); a.set_xlim(-14.5e6, 16.5e6); a.set_ylim(-6.2e6, 8.3e6)
    a.legend(loc="upper center", bbox_to_anchor=(.5, .02), ncols=4, handletextpad=.5, columnspacing=1.4); a.set_title("Persistent heat at 1,775 coal mine sites, 2021–23")

    v = src[[f"heat_{y}" for y in YEARS]]; mine = src.at_mine & ~src.plant_heat
    jharia = mine & src.lat.between(23.62, 23.85) & src.lon.between(86.12, 86.50)
    b = fig.add_subplot(gs[1, 0])
    for name, k, c, ls, mk, lw in [("Jharia", jharia, RED, "-", "o", 2.4), ("Other Indian mines", mine & ~jharia & (src.nation == "India"), GREY, "--", "s", 1.4),
                                   ("Chinese mines", mine & (src.nation == "China"), BLUE, "-.", "^", 1.4)]:
        z = v[k].sum().to_numpy(); b.plot(YEARS, 100 * z / z[:3].mean(), ls, color=c, marker=mk, ms=4, lw=lw, label=name)
    b.axhline(100, color="#BBB", lw=.8, zorder=0); b.set_ylim(0, 205); b.set_xlim(2011.6, 2023.4); b.set_xticks([2012, 2015, 2018, 2021, 2023])
    b.set_ylabel("Heat detections (2012–14 = 100)"); b.set_title("Heat fell in China; no clear fall in Jharia"); b.legend(loc="lower left", handlelength=3)

    d = fig.add_subplot(gs[1, 1]); m = json.loads((ROOT / "outputs/model_results.json").read_text())["models"]
    order = [("Rule: heat this year", "Heat this year"), ("Rule: hottest of last 3 years", "Hottest of\nlast 3 years"), ("Rule: all heat so far", "All heat\nso far"), ("XGBoost, unseen countries", "XGBoost,\nunseen\ncountries")]
    for i, (k, _) in enumerate(order):
        c = RED if i == 3 else GREY; d.plot(m[k]["ap_ci"], [i, i], color=c, lw=2); d.plot(m[k]["ap"], i, "D" if i == 3 else "o", color=c, ms=7)
    d.set_yticks(range(4), [n for _, n in order]); d.set_ylim(-.5, 3.5); d.set_xlim(.75, 1); d.set_xticks([.75, .8, .85, .9, .95, 1]); d.grid(axis="x", color="#EEE"); d.set_axisbelow(True)
    d.set_xlabel("Average precision (95% interval)"); d.set_title("Predicting hot mines in 2021–23")
    return fig


def draw_jharia():
    j = json.loads((ROOT / "docs/jharia.js").read_text().split("=", 1)[1].rstrip().rstrip(";")); w = pd.DataFrame(j["winters"]); z = pd.read_csv(ROOT / "outputs/jharia_scenes.csv")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight"})
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 9), layout="constrained", height_ratios=[1.75, 1])
    a.imshow(plt.imread(ROOT / "docs/jharia.jpg"), alpha=.8); lw = j["winters"][-1]["winter"]; last = str(lw); span = lambda v: f"{v}–{str(v + 1)[2:]}"
    y, x = np.divmod(np.array(j["zone"]), j["width"]); a.scatter(x, y, s=.5, c="#00B7E0", lw=0)
    y, x = np.divmod(np.array(j["burning"][last]), j["width"]); a.scatter(x, y, s=4, c="#D7263D", lw=0)
    for name, px, py in j["places"]:
        a.annotate(name, (px, py), xytext=(5, 4), textcoords="offset points", fontsize=11, weight="bold", color="white", path_effects=[pe.withStroke(linewidth=3, foreground="black")]); a.plot(px, py, "o", c="white", mec="black", ms=5)
    a.plot([60, 60 + 5000 / 30], [840, 840], c="white", lw=3, path_effects=[pe.withStroke(linewidth=5, foreground="black")]); a.text(60 + 2500 / 30, 822, "5 km", ha="center", color="white", weight="bold", path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    a.set_axis_off(); a.set_title("Jharia from Landsat: burning ground, and where new burning is likeliest next")
    a.legend(handles=[Line2D([], [], ls="", marker="s", ms=8, c="#D7263D", label=f"Burning, winter {span(lw)}" + ("" if j["winter_over"] else " so far")), Line2D([], [], ls="", marker="s", ms=8, c="#00B7E0", label=f"Warning zone, winter {span(lw + 1)}")], loc="upper center", bbox_to_anchor=(.5, 0), ncols=2)
    b.bar(w.winter, w.burning_ha, color="#F0A58F", width=.7, label="Middle value of the winter"); b.plot(z.winter, z.burning_ha, "o", c="#7A1F0B", ms=3.5, mec="white", mew=.4, label="One satellite image")
    b.set_xticks(w.winter, [span(v) for v in w.winter], rotation=45); b.set_ylabel("Burning ground (hectares)"); b.set_ylim(0); b.set_title(f"Burning ground by winter, up {j['trend']['burning_ha']['change_pct']:.0f}% from the first four winters to the last four"); b.legend(loc="lower center", bbox_to_anchor=(.5, -.52), ncols=2)
    return fig


if __name__ == "__main__":
    if "--jharia" not in sys.argv:
        draw().savefig(ROOT / "outputs/ember_atlas_overview.png", dpi=200)
    draw_jharia().savefig(ROOT / "outputs/jharia_burning.png", dpi=130)
