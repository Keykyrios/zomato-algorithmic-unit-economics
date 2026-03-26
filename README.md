# Zomato: Algorithmic Unit Economics

A production-grade data science pipeline that analyses 230,000+ records across four Zomato datasets
to investigate how machine learning drives delivery cost compression in India's food-technology sector.
Built as a comprehensive analysis of the **Last-Mile Trilemma**: the structural tension
between speed, cost, and food quality in last-mile fulfilment.

---

## Table of Contents

- [Motivation](#motivation)
- [The Last-Mile Trilemma](#the-last-mile-trilemma)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Pipeline Walkthrough](#pipeline-walkthrough)
  - [Stage 1: Data Ingestion](#stage-1-data-ingestion)
  - [Stage 2: Feature Engineering](#stage-2-feature-engineering)
  - [Stage 3: Neural Network Training](#stage-3-neural-network-training)
  - [Stage 4: Gradient Boosting and Explainability](#stage-4-gradient-boosting-and-explainability)
  - [Stage 5: Geospatial Visualisation](#stage-5-geospatial-visualisation)
  - [Stage 6: Market Intelligence Panel](#stage-6-market-intelligence-panel)
  - [Stage 7: Physical-Friction Decomposition](#stage-7-physical-friction-decomposition)
- [Output Figures](#output-figures)
- [Unit Economics Framework](#unit-economics-framework)
- [Model Architectures](#model-architectures)
  - [MLP Architecture](#mlp-architecture)
  - [XGBoost Configuration](#xgboost-configuration)
- [Feature Catalogue](#feature-catalogue)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Technical Notes](#technical-notes)
- [Analytical Framework](#analytical-framework)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

---

## Motivation

India's online food delivery market was valued at approximately USD 28.3 billion in 2022 and is
projected to reach USD 117 billion by 2028 (IBEF, 2023). The competitive landscape is a
near-duopoly: Zomato and Swiggy jointly command over 95% of the market. In this environment,
the battle for profitability is not fought through marketing budgets or brand perception. It is
fought through **algorithmic cost compression**.

Every single order must satisfy a contribution-margin equation:

```
CM = (AOV * R_take) + F_del - (C_acq + C_log + D)
```

Where:

| Symbol    | Meaning                        | Typical Value   |
|-----------|--------------------------------|-----------------|
| `AOV`     | Average order value            | ~INR 350        |
| `R_take`  | Take rate (commission %)       | ~22%            |
| `F_del`   | Delivery fee                   | ~INR 30         |
| `C_acq`   | Customer acquisition cost      | Amortised       |
| `C_log`   | All-in logistics cost          | Variable        |
| `D`       | Platform-funded discounts      | Variable        |

After netting out acquisition costs and discounts, the **entire margin battle** hinges on
compressing `C_log`, which is a direct function of three algorithmically controllable levers:

1. **Prediction accuracy** of food preparation time and rider travel time
2. **Batching density** via geospatial order stacking
3. **Fleet positioning** through demand forecasting

This pipeline quantifies these levers using real Zomato operational telemetry.

---

## The Last-Mile Trilemma

At the core of every food-delivery company lies an optimisation problem we term the
**Last-Mile Trilemma**: the simultaneous tension among speed, cost, and quality.

```mermaid
graph TD
    A["Speed\n< 30 min"] --- B["Cost\nC_log minimisation"]
    A --- C["Quality\nFood temperature"]
    B --- C

    style A fill:#CB202D,stroke:#7F1D1D,color:#fff,stroke-width:2px
    style B fill:#CB202D,stroke:#7F1D1D,color:#fff,stroke-width:2px
    style C fill:#CB202D,stroke:#7F1D1D,color:#fff,stroke-width:2px
```

Optimising any two dimensions without degrading the third is mathematically intractable
under naive heuristics. Machine learning, specifically ETA prediction and dispatch-batching
algorithms, is the mechanism by which platforms attempt to relax all three constraints
simultaneously.

---

## Architecture

The pipeline is structured as a single-file, sequential execution script that processes
all four datasets and generates five publication-quality figures.

```mermaid
flowchart LR
    subgraph Ingestion
        DS1["DS1\nDelivery Ops\n45,584 rows"]
        DS2["DS2\nMetro Restaurants\n123,657 rows"]
        DS3["DS3\nGlobal Dataset\n9,551 rows"]
        DS4["DS4\nBangalore\n51,717 rows"]
    end

    subgraph Feature Engineering
        FE["11 Engineered\nFeatures"]
    end

    subgraph ML Models
        MLP["PyTorch MLP\n4 Hidden Layers"]
        XGB["XGBoost\n500 Estimators"]
    end

    subgraph Outputs
        F1["nn_loss_curve.png"]
        F2["shap_impact.png"]
        F3["spatial_density.png"]
        F4["market_analysis.png"]
        F5["operations_panel.png"]
    end

    DS1 --> FE
    FE --> MLP --> F1
    FE --> XGB --> F2
    DS1 & DS3 --> F3
    DS2 & DS3 & DS4 --> F4
    DS1 --> F5

    style DS1 fill:#CB202D,stroke:#7F1D1D,color:#fff
    style DS2 fill:#CB202D,stroke:#7F1D1D,color:#fff
    style DS3 fill:#CB202D,stroke:#7F1D1D,color:#fff
    style DS4 fill:#CB202D,stroke:#7F1D1D,color:#fff
    style MLP fill:#2563EB,stroke:#1E40AF,color:#fff
    style XGB fill:#059669,stroke:#065F46,color:#fff
```

---

## Datasets

This project consumes four publicly available Kaggle datasets. They are not included
in this repository due to size constraints. Download them and place them in the project
root directory.

| ID   | Dataset                                           | Records  | Columns | Size    | Key Variables                                   |
|------|---------------------------------------------------|----------|---------|---------|--------------------------------------------------|
| DS 1 | Zomato Delivery Operations Analytics Dataset      | 45,584   | 17      | 6.3 MB  | `Time_taken (min)`, weather, traffic, GPS coords |
| DS 2 | Zomato Restaurants Dataset for Metropolitan Areas | 123,657  | 12      | 11.2 MB | Cuisine, ratings, best-sellers, prices           |
| DS 3 | Zomato_Dataset                                    | 9,551    | 17      | 1.8 MB  | Country, price range, table bookings             |
| DS 4 | zomato (Bangalore)                                | ~170,000 | 17      | 574 MB  | Online orders, rate, rest_type, votes            |

> **Note:** DS 4 is sampled to 400,000 rows at load time to balance memory overhead
> with data density. The script handles both `latin-1` and `utf-8` encodings with
> error replacement for robustness.

### Download Links

- DS 1: [Zomato Delivery Operations Analytics](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset)
- DS 2: [Zomato Restaurants for Metropolitan Areas](https://www.kaggle.com/datasets/narsingraogoud/zomato-restaurants-dataset-for-metropolitan-areas)
- DS 3: [Zomato Dataset](https://github.com/SouGuit/Zomato_Dataset_Analysis/blob/main/Zomato_Dataset.csv)
- DS 4: [Zomato Bangalore Restaurants](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants/data)

---

## Pipeline Walkthrough

### Stage 1: Data Ingestion

The pipeline loads all four CSV files with encoding-aware readers:

```python
# DS4 is 574 MB; sampled to 400k rows for memory efficiency
df4 = pd.read_csv(DS4, encoding="latin-1", nrows=400_000)
```

GPS coordinates are validated (latitude between 5-40, longitude between 65-100 for India),
and delivery distances are computed using the **Haversine formula** for great-circle
distance:

```python
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return R * 2 * arcsin(sqrt(a))
```

Distances exceeding 100 km are treated as GPS errors and set to `NaN`.

---

### Stage 2: Feature Engineering

Eleven features are engineered from DS 1 for the ML models:

```mermaid
graph LR
    subgraph Categorical Encoding
        W["Weather\n6 levels"] --> WE["weather_enc"]
        T["Traffic\n4 levels"] --> TE["traffic_enc"]
        V["Vehicle\n4 types"] --> VE["vehicle_enc"]
        C["City Tier\n3 tiers"] --> CE["city_enc"]
        O["Order Type\n4 types"] --> OE["order_enc"]
        F["Festival\nbinary"] --> FE["festival_enc"]
    end

    subgraph Numeric
        A["Rider Age"]
        R["Rider Rating"]
        D["Distance (km)"]
        M["Stacked Orders"]
        VC["Vehicle Condition"]
    end

    WE & TE & VE & CE & OE & FE --> ML["ML Models"]
    A & R & D & M & VC --> ML

    style ML fill:#CB202D,stroke:#7F1D1D,color:#fff
```

After dropping rows with missing values, the pipeline retains approximately 43,000 clean
samples for model training. Features are standardised using `StandardScaler` before being
passed to the neural network.

---

### Stage 3: Neural Network Training

A 4-hidden-layer Multi-Layer Perceptron (MLP) is trained using PyTorch to predict
delivery time from the 11 engineered features.

**Training configuration:**

| Parameter             | Value              |
|-----------------------|--------------------|
| Architecture          | 256-128-64-32-1    |
| Activation            | ReLU               |
| Regularisation        | BatchNorm + Dropout (0.15/0.10) |
| Loss function         | Huber Loss (delta=2.0)         |
| Optimiser             | AdamW (lr=1e-3, wd=1e-4)       |
| LR schedule           | Cosine Annealing (T_max=80)    |
| Epochs                | 80                              |
| Batch size            | 256 (train) / 512 (val)        |
| Train/val split       | 80/20                          |
| Device                | CUDA if available, else CPU    |

**Output:** `nn_loss_curve.png` showing training vs. validation loss convergence
with the best validation epoch annotated.

---

### Stage 4: Gradient Boosting and Explainability

An XGBoost gradient-boosted regressor is trained on the same feature set, followed
by SHAP (SHapley Additive exPlanations) analysis for global feature importance.

**XGBoost configuration:**

| Parameter        | Value   |
|------------------|---------|
| `n_estimators`   | 500     |
| `max_depth`      | 7       |
| `learning_rate`  | 0.05    |
| `subsample`      | 0.8     |
| `colsample`      | 0.8     |
| `reg_alpha`      | 0.1     |
| `reg_lambda`     | 1.0     |
| `tree_method`    | hist    |

If `xgboost` and `shap` are installed, the pipeline generates a SHAP beeswarm plot.
Otherwise, it falls back to sklearn's `GradientBoostingRegressor` with a horizontal
bar chart of feature importances.

**Output:** `shap_impact.png` showing per-feature SHAP contributions.

---

### Stage 5: Geospatial Visualisation

Restaurant and delivery coordinates from DS 1 and DS 3 are aggregated and plotted
as a hexbin heat-map of operational density across India.

The visualisation is inspired by Uber's H3 hexagonal hierarchical spatial index,
which tessellates geography into uniform hexagonal cells for efficient spatial
queries. While this pipeline uses matplotlib's hexbin (a simpler approximation),
the underlying principle is the same: hexagons provide uniform adjacency, meaning
every cell borders exactly six neighbours at equal distances.

**Features of the plot:**
- Custom Zomato-branded colour ramp (amber to deep maroon)
- Major city annotations (Mumbai, Delhi, Bangalore, Kolkata, Chennai, Hyderabad)
- Coordinate filtering to Indian subcontinent bounds (5-40 N, 65-100 E)
- Minimum count threshold (`mincnt=1`) to suppress empty hexagons

**Output:** `spatial_density.png`

---

### Stage 6: Market Intelligence Panel

A four-panel figure synthesising market structure from three datasets:

| Panel | Dataset | Visualisation                    | Insight                                |
|-------|---------|----------------------------------|----------------------------------------|
| (a)   | DS 2    | Top 12 cuisines (horizontal bar) | Cuisine concentration in metro markets |
| (b)   | DS 3    | Price-range tier distribution     | Dominance of budget tiers (1-2)        |
| (c)   | DS 4    | Online vs. dine-in pie chart     | >60% online order share in Bangalore   |
| (d)   | DS 4    | Rating distribution histogram    | Mean rating annotated                  |

**Output:** `market_analysis.png`

---

### Stage 7: Physical-Friction Decomposition

A three-panel figure decomposing the physical-world friction that the ML stack
must absorb to produce accurate ETAs:

| Panel | Visualisation             | Finding                                    |
|-------|---------------------------|--------------------------------------------|
| (a)   | Box plot: time vs traffic | Jam traffic adds 12-15 min over Low        |
| (b)   | Bar: time vs weather      | Sandstorms/fog add 5-8 min mean latency    |
| (c)   | Scatter: distance vs time | Nonlinear relationship beyond ~12 km       |

The degree-2 polynomial fit in panel (c) reveals that urban congestion dominates
rider speed at longer distances, creating a nonlinear friction surface that
simple linear models systematically underestimate.

**Output:** `operations_panel.png`

---

## Output Figures

The pipeline generates five publication-quality PNG figures at 300 DPI:

| # | Filename               | Contents                                        |
|---|------------------------|-------------------------------------------------|
| 1 | `nn_loss_curve.png`    | MLP training/validation loss convergence        |
| 2 | `shap_impact.png`      | SHAP beeswarm (or fallback importance) plot     |
| 3 | `spatial_density.png`  | Hexbin heat-map of restaurant/delivery density  |
| 4 | `market_analysis.png`  | 4-panel market intelligence dashboard           |
| 5 | `operations_panel.png` | 3-panel physical-friction decomposition         |

All figures use a consistent Zomato-branded colour palette:

| Colour         | Hex       | Usage                          |
|----------------|-----------|--------------------------------|
| Zomato Red     | `#CB202D` | Primary accent                 |
| Zomato Dark    | `#1C1C1C` | Text, borders                  |
| Zomato Accent  | `#EF4F5F` | Secondary highlights           |
| Blue           | `#2563EB` | Validation curves, fit lines   |
| Green          | `#059669` | Annotations, best-epoch marker |

---

## Unit Economics Framework

The mathematical framework that underpins the entire analysis:

```
Contribution Margin per Order:
CM = (AOV * R_take) + F_del - (C_acq + C_log + D)

Batched Logistics Cost:
C_log_batched = C_log_single / k * (1 + epsilon_detour)

Where:
  k              = number of stacked orders per trip
  epsilon_detour = marginal detour penalty (0.08 - 0.15)
```

The key insight: each additional order stacked onto an existing trip reduces
`C_log` without proportionally increasing delivery time, provided the dispatch
engine's detour estimates are accurate. This is the operational lever that
separates structurally profitable markets (dense urban cores) from structurally
unprofitable ones (sparse suburban peripheries).

---

## Model Architectures

### MLP Architecture

```
Input (11 features)
    |
BatchNorm1d(11)
    |
Linear(11, 256) -> ReLU -> BatchNorm1d(256) -> Dropout(0.15)
    |
Linear(256, 128) -> ReLU -> BatchNorm1d(128) -> Dropout(0.15)
    |
Linear(128, 64) -> ReLU -> BatchNorm1d(64) -> Dropout(0.10)
    |
Linear(64, 32) -> ReLU
    |
Linear(32, 1)
    |
Output (predicted delivery time in minutes)
```

**Why Huber Loss?** Delivery time data contains outliers (extremely late deliveries
due to accidents, wrong addresses, etc.). Huber loss with `delta=2.0` provides
robustness to these outliers while maintaining gradient efficiency near zero error,
unlike MAE which has constant gradients everywhere.

**Why Cosine Annealing?** The learning rate follows a cosine decay schedule over
80 epochs, allowing aggressive early learning with a graceful cooldown that helps
the model settle into a sharper minimum without overshooting.

### XGBoost Configuration

The gradient-boosted model uses `hist` tree method for memory efficiency on
large datasets, with moderate regularisation (`alpha=0.1`, `lambda=1.0`) to
prevent overfitting on the 11-feature input space.

SHAP values are computed using `TreeExplainer`, which exploits the additive
structure of tree ensembles for exact (not approximate) Shapley values in
polynomial time.

---

## Feature Catalogue

Complete specification of the 11 features used by both ML models:

| #  | Feature Name             | Source Column               | Type        | Encoding                                          |
|----|--------------------------|-----------------------------|-------------|---------------------------------------------------|
| 1  | Rider Age                | `Delivery_person_Age`       | Numeric     | Raw (years)                                       |
| 2  | Rider Rating             | `Delivery_person_Ratings`   | Numeric     | Raw (1.0-5.0)                                     |
| 3  | Distance (km)            | Computed                    | Numeric     | Haversine from GPS coords                         |
| 4  | Weather                  | `Weather_conditions`        | Categorical | Ordinal: Sunny=0, Stormy=1, ..., Cloudy=5         |
| 5  | Traffic Density          | `Road_traffic_density`      | Categorical | Ordinal: Low=0, Medium=1, High=2, Jam=3           |
| 6  | Vehicle Type             | `Type_of_vehicle`           | Categorical | Ordinal: bicycle=0, scooter=1, motorcycle=2, e-scooter=3 |
| 7  | City Tier                | `City`                      | Categorical | Ordinal: Semi-Urban=0, Urban=1, Metropolitan=2    |
| 8  | Order Type               | `Type_of_order`             | Categorical | Ordinal: Snack=0, Meal=1, Drinks=2, Buffet=3      |
| 9  | Festival                 | `Festival`                  | Binary      | Yes=1, No=0                                       |
| 10 | Stacked Orders           | `multiple_deliveries`       | Numeric     | Raw count                                         |
| 11 | Vehicle Condition        | `Vehicle_condition`         | Numeric     | Raw (0-2 scale)                                   |

**Target variable:** `Time_taken (min)`, extracted via regex from raw string format.

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/Keykyrios/zomato-algorithmic-unit-economics.git
cd zomato-algorithmic-unit-economics

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn torch xgboost shap
```

### Dependency Matrix

| Package        | Minimum Version | Purpose                        | Required |
|----------------|-----------------|--------------------------------|----------|
| `numpy`        | 1.21+           | Numerical computation          | Yes      |
| `pandas`       | 1.4+            | Data manipulation              | Yes      |
| `matplotlib`   | 3.5+            | Figure generation              | Yes      |
| `seaborn`      | 0.12+           | Statistical visualisation      | Yes      |
| `scikit-learn` | 1.1+            | Preprocessing, train/test      | Yes      |
| `torch`        | 1.12+           | MLP neural network             | Yes      |
| `xgboost`      | 1.7+            | Gradient-boosted regressor     | Optional |
| `shap`         | 0.42+           | SHAP explainability            | Optional |

> If `xgboost` and `shap` are not installed, the pipeline automatically falls back
> to sklearn's `GradientBoostingRegressor` with a standard feature importance chart.

---

## Usage

```bash
# Download all 4 datasets from Kaggle and place them in the project root

# Run the pipeline
python analyze_zomato.py
```

Expected output:

```
[analyze_zomato] Loading DS1: Delivery Operations ...
[analyze_zomato]   -> 45,584 delivery records.
[analyze_zomato] Loading DS2: Metropolitan Restaurants ...
[analyze_zomato]   -> 123,657 records.
[analyze_zomato] Loading DS3: Global Zomato Dataset ...
[analyze_zomato]   -> 9,551 records.
[analyze_zomato] Loading DS4: Bangalore Restaurant Dataset (sampling 400 k rows) ...
[analyze_zomato]   -> 51,717 records loaded.
[analyze_zomato] Engineering features ...
[analyze_zomato]   -> ~43,000 clean samples for ML.
[analyze_zomato] Training MLP (PyTorch) ...
[analyze_zomato]   device = cuda
[analyze_zomato]   ep  20/80  tr=X.XXXX  va=X.XXXX
[analyze_zomato]   ep  40/80  tr=X.XXXX  va=X.XXXX
[analyze_zomato]   ep  60/80  tr=X.XXXX  va=X.XXXX
[analyze_zomato]   ep  80/80  tr=X.XXXX  va=X.XXXX
[analyze_zomato]   -> Val MAE = X.XX min
[analyze_zomato]   -> nn_loss_curve.png
[analyze_zomato] Training gradient-boosted model + computing feature importances ...
[analyze_zomato]   XGBoost Val MAE = X.XX min
[analyze_zomato]   -> shap_impact.png
[analyze_zomato] Generating geospatial hexbin heat-map ...
[analyze_zomato]   -> spatial_density.png
[analyze_zomato] Generating cross-dataset market-intelligence panel ...
[analyze_zomato]   -> market_analysis.png
[analyze_zomato] Generating operational-economics panel ...
[analyze_zomato]   -> operations_panel.png
[analyze_zomato] ============================================================
[analyze_zomato] PIPELINE COMPLETE -- five publication-quality figures saved.
[analyze_zomato]   Total records consumed: 230,509 (across 4 datasets)
[analyze_zomato] ============================================================
```

---

## Project Structure

```
zomato-algorithmic-unit-economics/
|
|-- analyze_zomato.py          # Main pipeline script (543 lines)
|-- README.md                  # This file
|-- .gitignore                 # Excludes datasets, tex, generated figures
|
|-- [Generated at runtime]
|   |-- nn_loss_curve.png      # Figure 1: MLP convergence
|   |-- shap_impact.png        # Figure 2: SHAP feature impact
|   |-- spatial_density.png    # Figure 3: Geospatial hexbin
|   |-- market_analysis.png    # Figure 4: Market intelligence
|   |-- operations_panel.png   # Figure 5: Physical friction
|
|-- [Not tracked - download from Kaggle]
    |-- Zomato Delivery Operations Analytics Dataset.csv
    |-- Zomato Restaurants Dataset for Metropolitan Areas.csv
    |-- Zomato_Dataset.csv
    |-- zomato.csv
```

---

## Configuration

All configuration is centralised at the top of `analyze_zomato.py`:

```python
# File paths (resolved relative to script location)
BASE = os.path.dirname(os.path.abspath(__file__))
DS1  = os.path.join(BASE, "Zomato Delivery Operations Analytics Dataset.csv")
DS2  = os.path.join(BASE, "Zomato Restaurants Dataset for Metropolitan Areas.csv")
DS3  = os.path.join(BASE, "Zomato_Dataset.csv")
DS4  = os.path.join(BASE, "zomato.csv")

# Colour palette
ZOMATO_RED    = "#CB202D"
ZOMATO_DARK   = "#1C1C1C"
ZOMATO_ACCENT = "#EF4F5F"
```

Matplotlib is configured with a serif font family, light grey axes background,
and subtle gridlines across all figures for visual consistency.

---

## Technical Notes

### Headless Rendering

The script uses matplotlib's `Agg` backend (`matplotlib.use("Agg")`) to enable
figure generation without a display server. This ensures the pipeline runs
cleanly on headless servers, CI/CD environments, and SSH sessions.

### Encoding Robustness

DS 4 (`zomato.csv`, 574 MB) contains mixed encodings. The pipeline attempts
`latin-1` first, falling back to `utf-8` with `errors="replace"` to avoid
crash-on-load failures:

```python
try:
    df4 = pd.read_csv(DS4, encoding="latin-1", nrows=400_000)
except Exception:
    df4 = pd.read_csv(DS4, encoding="utf-8", errors="replace", nrows=400_000)
```

### GPU Acceleration

PyTorch automatically detects and uses CUDA if available. On CPU-only machines,
the MLP trains in approximately 2-3 minutes for 80 epochs. On a CUDA-enabled GPU,
training completes in under 30 seconds.

### SHAP Fallback

If `xgboost` or `shap` are not installed, the pipeline degrades gracefully to
sklearn's `GradientBoostingRegressor` with a simpler feature importance chart.
The output filename remains `shap_impact.png` for consistency.

---

## Analytical Framework

This project applies two classical strategy frameworks to Zomato's competitive position:

### Porter's Five Forces

```mermaid
graph TD
    NE["Threat of New Entrants\nLOW"]
    SP["Supplier Power\nMODERATE"]
    BP["Buyer Power\nHIGH"]
    TS["Threat of Substitutes\nMODERATE"]
    CR["Competitive Rivalry\nINTENSE"]

    NE --> CR
    SP --> CR
    BP --> CR
    TS --> CR

    style NE fill:#059669,color:#fff
    style SP fill:#F59E0B,color:#fff
    style BP fill:#CB202D,color:#fff
    style TS fill:#F59E0B,color:#fff
    style CR fill:#7F1D1D,color:#fff
```

Key insight: the Zomato-Swiggy rivalry is best understood not as a marketing
war but as an **algorithmic arms race**. Whoever predicts delivery time more
accurately can promise tighter ETA windows, batch more orders, and ultimately
deliver each order at lower cost.

### Porter's Value Chain

The analysis maps Zomato's activities to identify that **Technology Development**
(a support activity) and **Outbound Logistics** (a primary activity) are so deeply
intertwined with ML systems that they constitute the competitive moat. Three ML
subsystems drive this:

1. **Food Preparation Time prediction** (XGBoost + LSTM hybrid)
2. **Rider ETA prediction** (gradient-boosted models)
3. **Self-correcting weights** (reinforcement learning at restaurant level)

---

## Key Findings

Results from the pipeline analysis:

1. **Distance, traffic density, and stacked orders** are the three most
   impactful features on delivery time, as confirmed by SHAP analysis.
   Physical-world friction dominates the variance.

2. **Jam-level traffic** adds 12-15 minutes of mean delivery time compared
   to low-traffic conditions, representing the largest single source of
   ETA prediction error.

3. **Weather effects** (sandstorms, fog) add 5-8 minutes of mean latency,
   requiring explicit weather-conditional prediction heads.

4. **The distance-time relationship is nonlinear.** Beyond approximately
   12 km, urban congestion dominates rider speed, creating a friction surface
   that linear models systematically underestimate.

5. **Budget price tiers (1-2) dominate** the market, and online orders
   exceed 60% of total volume in Bangalore, confirming the volume-driven,
   thin-margin market structure that makes algorithmic cost compression
   existential.

---

## Limitations

- **No real H3 indexing.** The hexbin visualisation approximates H3 behaviour
  using matplotlib's hexbin. A production implementation would use Uber's
  `h3-py` library for true hierarchical resolution indexing.

- **Static training.** The MLP and XGBoost models are trained once. A production
  system would implement online learning or periodic retraining with concept
  drift detection.

- **No rider-level modelling.** The pipeline treats all riders as interchangeable.
  A production dispatch engine would incorporate per-rider speed profiles,
  fatigue models, and historical acceptance rates.

- **Public datasets only.** The Kaggle datasets are snapshots, not live feeds.
  Production Zomato systems ingest real-time GPS pings, kitchen acknowledgement
  signals, and rider heartbeat data.

---

## Citation

If you use this pipeline or reference its findings:

```bibtex
@misc{ghorui2026zomato,
  title   = {Zomato: Algorithmic Unit Economics -- Solving the Last-Mile
             Trilemma with Deep Learning},
  author  = {Ghorui, Mitrajit},
  year    = {2026},
  url     = {https://github.com/Keykyrios/zomato-algorithmic-unit-economics},
  note    = {Zomato algorithmic unit economics, March 2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

The datasets are sourced from Kaggle and are subject to their respective
licensing terms. This repository does not redistribute any dataset files.
