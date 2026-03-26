#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_zomato.py - Production-Grade Data-Science Pipeline
==========================================================
Processes four Zomato datasets to generate publication-quality figures
for analysing algorithmic unit economics and the Last-Mile Trilemma
in Indian food delivery.

Outputs (five PNG figures at 300 DPI):
    1. nn_loss_curve.png     - MLP train/val convergence profile
    2. shap_impact.png       - SHAP beeswarm (or fallback importance) plot
    3. spatial_density.png   - Geospatial hexbin heatmap of restaurant density
    4. market_analysis.png   - Cross-dataset cuisine / pricing / ratings panel
    5. operations_panel.png  - Physical-friction decomposition (traffic, weather, distance)

Datasets (not included; download from source):
    DS1  Delivery Operations Analytics  (6.3 MB, 17 cols)
         https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset
    DS2  Metropolitan Restaurants        (11.2 MB, 12 cols)
         https://www.kaggle.com/datasets/narsingraogoud/zomato-restaurants-dataset-for-metropolitan-areas
    DS3  Zomato Global Dataset           (1.8 MB, 17 cols)
         https://github.com/SouGuit/Zomato_Dataset_Analysis/blob/main/Zomato_Dataset.csv
    DS4  Bangalore Restaurants           (574 MB, 17 cols)
         https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants/data
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import sys
import re
import warnings

warnings.filterwarnings("ignore")

# ── Numerical computing ───────────────────────────────────────────────────────
import numpy as np
import pandas as pd

# ── Visualisation (headless Agg backend for server/CI compatibility) ──────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── Machine learning ──────────────────────────────────────────────────────────
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
BASE = os.path.dirname(os.path.abspath(__file__))

DS1 = os.path.join(BASE, "Zomato Delivery Operations Analytics Dataset.csv")
DS2 = os.path.join(BASE, "Zomato Restaurants Dataset for Metropolitan Areas.csv")
DS3 = os.path.join(BASE, "Zomato_Dataset.csv")
DS4 = os.path.join(BASE, "zomato.csv")

ZOMATO_RED    = "#CB202D"
ZOMATO_DARK   = "#1C1C1C"
ZOMATO_ACCENT = "#EF4F5F"

plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        11,
    "axes.facecolor":   "#F8F8F8",
    "figure.facecolor": "white",
    "axes.edgecolor":   "#333333",
    "axes.labelcolor":  "#1C1C1C",
    "text.color":       "#1C1C1C",
    "xtick.color":      "#333333",
    "ytick.color":      "#333333",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.color":       "#CCCCCC",
})


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
def haversine(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance (km)."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def extract_minutes(s):
    """Parse '25 ' or '(min) 25' into numeric 25."""
    return pd.to_numeric(
        s.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce"
    )


def log(msg):
    print(f"[analyze_zomato] {msg}")


# ══════════════════════════════════════════════════════════════════════════════
#  1. LOAD ALL FOUR DATASETS
# ══════════════════════════════════════════════════════════════════════════════
log("Loading DS1: Delivery Operations …")
df1 = pd.read_csv(DS1)
df1.columns = df1.columns.str.strip()
df1["Time_taken_min"] = extract_minutes(
    df1["Time_taken (min)"] if "Time_taken (min)" in df1.columns else df1.iloc[:, -1]
)
for c in ["Restaurant_latitude", "Restaurant_longitude",
           "Delivery_location_latitude", "Delivery_location_longitude"]:
    if c in df1.columns:
        df1[c] = pd.to_numeric(df1[c], errors="coerce")
if all(c in df1.columns for c in ["Restaurant_latitude", "Restaurant_longitude",
                                   "Delivery_location_latitude", "Delivery_location_longitude"]):
    df1["distance_km"] = haversine(
        df1["Restaurant_latitude"],  df1["Restaurant_longitude"],
        df1["Delivery_location_latitude"], df1["Delivery_location_longitude"],
    )
    df1.loc[df1["distance_km"] > 100, "distance_km"] = np.nan
if "Delivery_person_Age" in df1.columns:
    df1["Delivery_person_Age"] = pd.to_numeric(df1["Delivery_person_Age"], errors="coerce")
if "Delivery_person_Ratings" in df1.columns:
    df1["Delivery_person_Ratings"] = pd.to_numeric(df1["Delivery_person_Ratings"], errors="coerce")
log(f"  → {len(df1):,} delivery records.")

log("Loading DS2: Metropolitan Restaurants …")
df2 = pd.read_csv(DS2)
df2.columns = df2.columns.str.strip()
log(f"  → {len(df2):,} records.")

log("Loading DS3: Global Zomato Dataset …")
df3 = pd.read_csv(DS3, encoding="latin-1")
df3.columns = df3.columns.str.strip()
log(f"  → {len(df3):,} records.")

log("Loading DS4: Bangalore Restaurant Dataset (sampling 400 k rows from 574 MB) …")
try:
    df4 = pd.read_csv(DS4, encoding="latin-1", nrows=400_000)
except Exception:
    df4 = pd.read_csv(DS4, encoding="utf-8", errors="replace", nrows=400_000)
df4.columns = df4.columns.str.strip()
log(f"  → {len(df4):,} records loaded.")


# ══════════════════════════════════════════════════════════════════════════════
#  2. FEATURE ENGINEERING FOR ML  (DS1)
# ══════════════════════════════════════════════════════════════════════════════
log("Engineering features …")

weather_map  = {"Sunny": 0, "Stormy": 1, "Sandstorms": 2, "Windy": 3, "Fog": 4, "Cloudy": 5}
traffic_map  = {"Low": 0, "Medium": 1, "High": 2, "Jam": 3}
vehicle_map  = {"bicycle": 0, "scooter": 1, "motorcycle": 2, "electric_scooter": 3}
city_map     = {"Metropolitian": 2, "Urban": 1, "Semi-Urban": 0}
order_map    = {"Snack": 0, "Meal": 1, "Drinks": 2, "Buffet": 3}

df1["weather_enc"]   = df1["Weather_conditions"].astype(str).str.strip().map(weather_map).fillna(0).astype(int)
df1["traffic_enc"]   = df1["Road_traffic_density"].astype(str).str.strip().map(traffic_map).fillna(1).astype(int)
df1["vehicle_enc"]   = df1["Type_of_vehicle"].astype(str).str.strip().str.lower().map(vehicle_map).fillna(1).astype(int)
df1["city_enc"]      = df1["City"].astype(str).str.strip().map(city_map).fillna(1).astype(int)
df1["order_enc"]     = df1["Type_of_order"].astype(str).str.strip().map(order_map).fillna(0).astype(int)
df1["festival_enc"]  = df1["Festival"].astype(str).str.strip().map({"Yes": 1, "No": 0}).fillna(0).astype(int)
df1["multiple_del"]  = pd.to_numeric(df1["multiple_deliveries"], errors="coerce").fillna(0).astype(int)

FEAT_COLS = [
    "Delivery_person_Age", "Delivery_person_Ratings", "distance_km",
    "weather_enc", "traffic_enc", "vehicle_enc", "city_enc",
    "order_enc", "festival_enc", "multiple_del", "Vehicle_condition",
]
FEAT_NICE = [
    "Rider Age", "Rider Rating", "Distance (km)",
    "Weather", "Traffic Density", "Vehicle Type", "City Tier",
    "Order Type", "Festival", "Stacked Orders", "Vehicle Cond.",
]

ml = df1[FEAT_COLS + ["Time_taken_min"]].dropna()
log(f"  → {len(ml):,} clean samples for ML.")

X = ml[FEAT_COLS].values.astype(np.float32)
y = ml["Time_taken_min"].values.astype(np.float32)

scaler = StandardScaler()
Xs = scaler.fit_transform(X)
X_tr, X_va, y_tr, y_va = train_test_split(Xs, y, test_size=0.2, random_state=42)


# ══════════════════════════════════════════════════════════════════════════════
#  3. FIGURE 1 — NEURAL-NETWORK LOSS CURVE  (PyTorch MLP)
# ══════════════════════════════════════════════════════════════════════════════
log("Training MLP (PyTorch) for delivery-time prediction …")

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class DeliveryMLP(nn.Module):
    """4-hidden-layer MLP with BatchNorm + Dropout."""
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(d_in),
            nn.Linear(d_in, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.15),
            nn.Linear(256, 128),  nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.15),
            nn.Linear(128, 64),   nn.ReLU(), nn.BatchNorm1d(64),  nn.Dropout(0.10),
            nn.Linear(64, 32),    nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"  device = {device}")

t_Xtr = torch.tensor(X_tr); t_ytr = torch.tensor(y_tr)
t_Xva = torch.tensor(X_va); t_yva = torch.tensor(y_va)

tr_loader = DataLoader(TensorDataset(t_Xtr, t_ytr), batch_size=256, shuffle=True)
va_loader = DataLoader(TensorDataset(t_Xva, t_yva), batch_size=512)

model     = DeliveryMLP(X_tr.shape[1]).to(device)
optim     = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched     = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=80)
criterion = nn.HuberLoss(delta=2.0)

EPOCHS = 80
tr_hist, va_hist = [], []

for ep in range(EPOCHS):
    model.train(); ep_loss = 0
    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = criterion(model(xb), yb)
        optim.zero_grad(); loss.backward(); optim.step()
        ep_loss += loss.item() * len(xb)
    tr_hist.append(ep_loss / len(t_Xtr))

    model.eval(); vl = 0
    with torch.no_grad():
        for xb, yb in va_loader:
            xb, yb = xb.to(device), yb.to(device)
            vl += criterion(model(xb), yb).item() * len(xb)
    va_hist.append(vl / len(t_Xva))
    sched.step()

    if (ep + 1) % 20 == 0:
        log(f"  ep {ep+1:3d}/{EPOCHS}  tr={tr_hist[-1]:.4f}  va={va_hist[-1]:.4f}")

model.eval()
with torch.no_grad():
    preds = model(t_Xva.to(device)).cpu().numpy()
MAE = float(np.mean(np.abs(preds - y_va)))
log(f"  → Val MAE = {MAE:.2f} min")

# ── plot ──
fig, ax = plt.subplots(figsize=(10, 6))
ep_arr = np.arange(1, EPOCHS + 1)
ax.plot(ep_arr, tr_hist, color=ZOMATO_RED, lw=2.2, label="Training Loss (Huber)", zorder=3)
ax.plot(ep_arr, va_hist, color="#2563EB", lw=2.2, ls="--", label="Validation Loss (Huber)", zorder=3)
ax.fill_between(ep_arr, tr_hist, alpha=0.07, color=ZOMATO_RED)
ax.fill_between(ep_arr, va_hist, alpha=0.07, color="#2563EB")
best_ep = int(np.argmin(va_hist)) + 1
ax.axvline(best_ep, color="#059669", ls=":", lw=1.4, alpha=0.7)
ax.annotate(f"Best val @ epoch {best_ep}", xy=(best_ep, va_hist[best_ep - 1]),
            xytext=(best_ep + 7, va_hist[best_ep - 1] * 1.12),
            arrowprops=dict(arrowstyle="->", color="#059669"),
            fontsize=9, color="#059669", fontweight="bold")
ax.set_xlabel("Epoch", fontweight="bold", fontsize=12)
ax.set_ylabel("Huber Loss (δ = 2.0)", fontweight="bold", fontsize=12)
ax.set_title(
    f"MLP Delivery-Time Predictor — Convergence Profile\n"
    f"(11 features · 4 hidden layers · AdamW + Cosine Annealing | Val MAE = {MAE:.2f} min)",
    fontsize=12, fontweight="bold", pad=15,
)
ax.legend(fontsize=11, loc="upper right", framealpha=0.9)
ax.set_xlim(1, EPOCHS)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "nn_loss_curve.png"), dpi=300, bbox_inches="tight")
plt.close()
log("  ✓ nn_loss_curve.png")


# ══════════════════════════════════════════════════════════════════════════════
#  4. FIGURE 2 — SHAP FEATURE IMPORTANCE  (XGBoost)
# ══════════════════════════════════════════════════════════════════════════════
log("Training gradient-boosted model + computing feature importances …")

USE_SHAP = True
try:
    import xgboost as xgb
    import shap
except ImportError:
    USE_SHAP = False
    log("  xgboost/shap not installed → falling back to sklearn GBR.")

if USE_SHAP:
    xgb_m = xgb.XGBRegressor(
        n_estimators=500, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
        reg_lambda=1.0, random_state=42, n_jobs=-1, tree_method="hist",
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    xgb_mae = float(np.mean(np.abs(xgb_m.predict(X_va) - y_va)))
    log(f"  XGBoost Val MAE = {xgb_mae:.2f} min")

    explainer = shap.TreeExplainer(xgb_m)
    sv = explainer.shap_values(X_va[:2000] if len(X_va) > 2000 else X_va)

    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(
        sv,
        X_va[:2000] if len(X_va) > 2000 else X_va,
        feature_names=FEAT_NICE,
        plot_type="dot", show=False, max_display=11, plot_size=None,
    )
    plt.title(
        "SHAP Feature Impact on Predicted Delivery Time\n"
        f"(XGBoost · n_est = 500 · Val MAE = {xgb_mae:.2f} min)",
        fontsize=12, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "shap_impact.png"), dpi=300, bbox_inches="tight")
    plt.close()
else:
    from sklearn.ensemble import GradientBoostingRegressor
    gb = GradientBoostingRegressor(n_estimators=300, max_depth=5, random_state=42)
    gb.fit(X_tr, y_tr)
    imp = gb.feature_importances_
    idx = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(10, 7))
    colours = [ZOMATO_RED if v > np.median(imp) else "#666" for v in imp[idx]]
    ax.barh(range(len(FEAT_NICE)), imp[idx], color=colours)
    ax.set_yticks(range(len(FEAT_NICE)))
    ax.set_yticklabels([FEAT_NICE[i] for i in idx])
    ax.set_xlabel("Feature Importance", fontweight="bold")
    ax.set_title("Feature Impact — Gradient Boosting Regressor\n(Zomato Delivery Telemetry)",
                 fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(BASE, "shap_impact.png"), dpi=300, bbox_inches="tight")
    plt.close()

log("  ✓ shap_impact.png")


# ══════════════════════════════════════════════════════════════════════════════
#  5. FIGURE 3 — GEOSPATIAL HEXBIN HEAT-MAP  (DS1 + DS3)
# ══════════════════════════════════════════════════════════════════════════════
log("Generating geospatial hexbin heat-map …")

all_lat, all_lon = [], []

# DS1 restaurant coords
if "Restaurant_latitude" in df1.columns:
    v = df1[["Restaurant_latitude", "Restaurant_longitude"]].dropna()
    v = v[(v["Restaurant_latitude"].between(5, 40)) & (v["Restaurant_longitude"].between(65, 100))]
    all_lat.append(v["Restaurant_latitude"].values)
    all_lon.append(v["Restaurant_longitude"].values)
# DS1 delivery coords
if "Delivery_location_latitude" in df1.columns:
    v2 = df1[["Delivery_location_latitude", "Delivery_location_longitude"]].dropna()
    v2 = v2[(v2["Delivery_location_latitude"].between(5, 40)) & (v2["Delivery_location_longitude"].between(65, 100))]
    all_lat.append(v2["Delivery_location_latitude"].values)
    all_lon.append(v2["Delivery_location_longitude"].values)
# DS3 global → filter India
for lat_c, lon_c in [("Latitude", "Longitude")]:
    if lat_c in df3.columns:
        v3 = df3[[lat_c, lon_c]].dropna()
        v3 = v3[(v3[lat_c].between(5, 40)) & (v3[lon_c].between(65, 100))]
        all_lat.append(v3[lat_c].values)
        all_lon.append(v3[lon_c].values)

if all_lat:
    clat = np.concatenate(all_lat)
    clon = np.concatenate(all_lon)
    zmap = LinearSegmentedColormap.from_list(
        "zomato", ["#FEF3C7", "#FBBF24", "#F59E0B", "#EF4444", ZOMATO_RED, "#7F1D1D"], N=256
    )
    fig, ax = plt.subplots(figsize=(10, 10))
    hb = ax.hexbin(clon, clat, gridsize=60, cmap=zmap, mincnt=1,
                   linewidths=0.2, edgecolors="white", alpha=0.92)
    cb = fig.colorbar(hb, ax=ax, shrink=0.7, label="Restaurant / Delivery Density", pad=0.02)
    cb.ax.tick_params(labelsize=9)
    ax.set_xlabel("Longitude (°E)", fontweight="bold", fontsize=12)
    ax.set_ylabel("Latitude (°N)", fontweight="bold", fontsize=12)
    ax.set_title(
        f"Geospatial Density of Zomato Operations Across India\n"
        f"(H3-Inspired Hexbin Aggregation | n = {len(clat):,} points from 3 datasets)",
        fontsize=12, fontweight="bold", pad=15,
    )
    cities = {"Mumbai": (72.88, 19.08), "Delhi": (77.21, 28.61),
              "Bangalore": (77.59, 12.97), "Kolkata": (88.36, 22.57),
              "Chennai": (80.27, 13.08), "Hyderabad": (78.47, 17.39)}
    for city, (lon, lat) in cities.items():
        ax.annotate(
            city, (lon, lat), fontsize=8, fontweight="bold", color="white",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc=ZOMATO_DARK, alpha=0.75, ec="none"),
            xytext=(0, 8), textcoords="offset points",
        )
    ax.set_facecolor("#F0F0F0")
    plt.tight_layout()
    fig.savefig(os.path.join(BASE, "spatial_density.png"), dpi=300, bbox_inches="tight")
    plt.close()
log("  ✓ spatial_density.png")


# ══════════════════════════════════════════════════════════════════════════════
#  6. FIGURE 4 — CROSS-DATASET MARKET ANALYSIS  (DS2 + DS3 + DS4)
# ══════════════════════════════════════════════════════════════════════════════
log("Generating cross-dataset market-intelligence panel …")

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# (a) Cuisine distribution — DS2
ax = axes[0, 0]
if "Cuisine" in df2.columns:
    cc = df2["Cuisine"].dropna().str.split(",").explode().str.strip().value_counts().head(12)
    ccolors = [ZOMATO_RED] + [ZOMATO_ACCENT] * 2 + ["#888"] * 9
    cc.plot(kind="barh", ax=ax, color=ccolors[: len(cc)])
    ax.set_xlabel("Restaurant Count", fontweight="bold")
    ax.set_title("(a) Top Cuisines — Metropolitan Areas\n[DS 2]", fontweight="bold", fontsize=11)
    ax.invert_yaxis()

# (b) Price-range distribution — DS3
ax = axes[0, 1]
if "Price_range" in df3.columns:
    pr = df3["Price_range"].value_counts().sort_index()
    bars = ax.bar(pr.index.astype(str), pr.values,
                  color=[ZOMATO_RED, ZOMATO_ACCENT, "#F59E0B", "#059669"],
                  edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Price-Range Tier", fontweight="bold")
    ax.set_ylabel("Restaurants", fontweight="bold")
    ax.set_title("(b) Price-Range Distribution — Global\n[DS 3]", fontweight="bold", fontsize=11)
    for b, v in zip(bars, pr.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 20,
                f"{v:,}", ha="center", fontsize=9, fontweight="bold")

# (c) Online-order split — DS4
ax = axes[1, 0]
if "online_order" in df4.columns:
    oc = df4["online_order"].dropna().str.strip().value_counts()
    ax.pie(oc.values, labels=oc.index, autopct="%1.1f%%",
           colors=[ZOMATO_RED, "#4B5563"], startangle=90,
           textprops={"fontsize": 11},
           wedgeprops=dict(linewidth=2, edgecolor="white"))
    ax.set_title("(c) Online vs. Dine-In Orders — Bangalore\n[DS 4]",
                 fontweight="bold", fontsize=11)

# (d) Rating distribution — DS4
ax = axes[1, 1]
if "rate" in df4.columns:
    rates = pd.to_numeric(
        df4["rate"].astype(str).str.extract(r"([\d.]+)", expand=False), errors="coerce"
    ).dropna()
    rates = rates[(rates >= 1) & (rates <= 5)]
    ax.hist(rates, bins=30, color=ZOMATO_RED, edgecolor="white", alpha=0.85, density=True)
    ax.axvline(rates.mean(), color="#2563EB", ls="--", lw=2,
               label=f"μ = {rates.mean():.2f}")
    ax.set_xlabel("Restaurant Rating", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_title(f"(d) Rating Distribution — Bangalore (n = {len(rates):,})\n[DS 4]",
                 fontweight="bold", fontsize=11)
    ax.legend(fontsize=10)

fig.suptitle("Cross-Dataset Zomato Market Intelligence Panel",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "market_analysis.png"), dpi=300, bbox_inches="tight")
plt.close()
log("  ✓ market_analysis.png")


# ══════════════════════════════════════════════════════════════════════════════
#  7. FIGURE 5 — OPERATIONAL ECONOMICS PANEL  (DS1)
# ══════════════════════════════════════════════════════════════════════════════
log("Generating operational-economics panel …")

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

# (a) Delivery time vs traffic
ax = axes[0]
if "Road_traffic_density" in df1.columns:
    torder = ["Low", "Medium", "High", "Jam"]
    vt = df1[df1["Road_traffic_density"].str.strip().isin(torder)].copy()
    vt["Road_traffic_density"] = pd.Categorical(
        vt["Road_traffic_density"].str.strip(), categories=torder, ordered=True
    )
    sns.boxplot(data=vt, x="Road_traffic_density", y="Time_taken_min",
                palette=[ZOMATO_RED, ZOMATO_ACCENT, "#F59E0B", "#DC2626"],
                ax=ax, fliersize=2, linewidth=1.5)
    ax.set_xlabel("Traffic Density", fontweight="bold")
    ax.set_ylabel("Delivery Time (min)", fontweight="bold")
    ax.set_title("(a) Time vs. Traffic\n(Physical Friction)", fontweight="bold", fontsize=11)

# (b) Weather impact
ax = axes[1]
if "Weather_conditions" in df1.columns:
    wm = (df1.groupby(df1["Weather_conditions"].str.strip())["Time_taken_min"]
            .agg(["mean", "std"]).dropna().sort_values("mean", ascending=True))
    cols_w = [ZOMATO_RED if m > wm["mean"].median() else "#4B5563" for m in wm["mean"]]
    ax.barh(wm.index, wm["mean"], xerr=wm["std"] * 0.3,
            color=cols_w, capsize=3, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Mean Delivery Time (min)", fontweight="bold")
    ax.set_title("(b) Weather Impact\n(Environmental Friction)", fontweight="bold", fontsize=11)

# (c) Distance vs time
ax = axes[2]
if "distance_km" in df1.columns:
    samp = df1[["distance_km", "Time_taken_min"]].dropna()
    samp = samp[(samp["distance_km"] > 0) & (samp["distance_km"] < 30)]
    sp = samp.sample(min(3000, len(samp)), random_state=42)
    ax.scatter(sp["distance_km"], sp["Time_taken_min"],
               alpha=0.2, s=8, color=ZOMATO_RED, zorder=2)
    z = np.polyfit(samp["distance_km"], samp["Time_taken_min"], 2)
    xln = np.linspace(0, 30, 100)
    ax.plot(xln, np.poly1d(z)(xln), color="#2563EB", lw=2.5, zorder=3,
            label="Polynomial fit (deg 2)")
    ax.set_xlabel("Distance (km)", fontweight="bold")
    ax.set_ylabel("Delivery Time (min)", fontweight="bold")
    ax.set_title("(c) Distance–Time\n(Non-Linear Friction)", fontweight="bold", fontsize=11)
    ax.legend(fontsize=9); ax.set_xlim(0, 30)

fig.suptitle("Zomato Delivery Operations — Physical-Friction Decomposition",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "operations_panel.png"), dpi=300, bbox_inches="tight")
plt.close()
log("  ✓ operations_panel.png")


# ══════════════════════════════════════════════════════════════════════════════
#  DONE
# ══════════════════════════════════════════════════════════════════════════════
N = len(df1) + len(df2) + len(df3) + len(df4)
log("=" * 60)
log("PIPELINE COMPLETE — five publication-quality figures saved:")
log("  1  nn_loss_curve.png     MLP convergence")
log("  2  shap_impact.png       SHAP / feature importance")
log("  3  spatial_density.png   hexbin heat-map")
log("  4  market_analysis.png   4-panel market intelligence")
log("  5  operations_panel.png  physical-friction economics")
log(f"  Total records consumed: {N:,} (across 4 datasets)")
log("=" * 60)
