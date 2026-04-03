"""
Lightweight CM computation from DS1 - uses csv module to avoid pandas memory issues.
"""
import csv
import re
import os

DS1 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "Zomato Delivery Operations Analytics Dataset.csv")

# Collect delivery times grouped by (traffic, weather)
groups = {}  # (traffic, weather) -> [times]
traffic_groups = {}  # traffic -> [times]

with open(DS1, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        traffic = row.get("Road_traffic_density", "").strip()
        weather = row.get("Weather_conditions", "").strip()
        time_raw = row.get("Time_taken (min)", "")
        m = re.search(r"(\d+)", str(time_raw))
        if not m or traffic not in ("Low", "Medium", "High", "Jam"):
            continue
        t = int(m.group(1))
        if t < 5 or t > 120:
            continue
        key = (traffic, weather)
        groups.setdefault(key, []).append(t)
        traffic_groups.setdefault(traffic, []).append(t)

def mean(lst):
    return sum(lst) / len(lst) if lst else 0

def std(lst):
    m = mean(lst)
    return (sum((x - m) ** 2 for x in lst) / len(lst)) ** 0.5 if lst else 0

# Print cross-tab
print("=" * 70)
print("MEAN DELIVERY TIME (min) BY TRAFFIC x WEATHER")
print("=" * 70)
weathers = sorted({w for _, w in groups.keys()})
print(f"{'Traffic':<10}", end="")
for w in weathers:
    print(f"{w:>12}", end="")
print(f"{'OVERALL':>12}")
for tr in ["Low", "Medium", "High", "Jam"]:
    print(f"{tr:<10}", end="")
    for w in weathers:
        vals = groups.get((tr, w), [])
        if vals:
            print(f"{mean(vals):>12.1f}", end="")
        else:
            print(f"{'--':>12}", end="")
    print(f"{mean(traffic_groups.get(tr, [])):>12.1f}")

# ── CM Computation ────────────────────────────────────────────────────────
AOV = 350
R_take = 0.22
F_del = 30
C_acq = 12
D = 8
revenue = (AOV * R_take) + F_del  # 107

RIDER_BASE = 25
COST_PER_MIN = 1.4
FUEL_OVERHEAD = 5

def clog(mean_time, k=1, detour=0.12):
    single = RIDER_BASE + (COST_PER_MIN * mean_time) + FUEL_OVERHEAD
    if k > 1:
        return (single / k) * (1 + detour)
    return single

def cm(c):
    return revenue - (C_acq + c + D)

print("\n" + "=" * 70)
print(f"CONTRIBUTION MARGIN SCENARIOS  (Revenue/order = INR {revenue:.0f})")
print("=" * 70)

# 1. Best: Low + Sunny, k=2
best_vals = groups.get(("Low", "Sunny"), groups.get(("Low", "Cloudy"), []))
best_t = mean(best_vals) if best_vals else mean(traffic_groups["Low"])
best_c = clog(best_t, k=2)
best_cm = cm(best_c)
print(f"1. Best (Low/Sunny, k=2):  time={best_t:.1f}min  C_log=INR {best_c:.0f}  CM={best_cm:+.0f}")

# 2. Normal: Medium + Cloudy/Sunny, k=1
norm_vals = groups.get(("Medium", "Cloudy"), []) + groups.get(("Medium", "Sunny"), [])
norm_t = mean(norm_vals) if norm_vals else mean(traffic_groups["Medium"])
norm_c = clog(norm_t, k=1)
norm_cm = cm(norm_c)
print(f"2. Normal (Med/Clear, k=1): time={norm_t:.1f}min  C_log=INR {norm_c:.0f}  CM={norm_cm:+.0f}")

# 3. Bad: High + Stormy/Sandstorms, k=1
bad_vals = groups.get(("High", "Stormy"), []) + groups.get(("High", "Sandstorms"), [])
bad_t = mean(bad_vals) if bad_vals else mean(traffic_groups["High"])
bad_c = clog(bad_t, k=1)
bad_cm = cm(bad_c)
print(f"3. Bad (High/Storm, k=1):  time={bad_t:.1f}min  C_log=INR {bad_c:.0f}  CM={bad_cm:+.0f}")

# 4. Worst: Jam + Fog/Sandstorms, k=1
worst_vals = groups.get(("Jam", "Fog"), []) + groups.get(("Jam", "Sandstorms"), [])
worst_t = mean(worst_vals) if worst_vals else mean(traffic_groups["Jam"])
worst_c = clog(worst_t, k=1)
worst_cm = cm(worst_c)
print(f"4. Worst (Jam/Fog, k=1):   time={worst_t:.1f}min  C_log=INR {worst_c:.0f}  CM={worst_cm:+.0f}")

# 5. Worst + ML batch: same conditions, k=2
worst_bc = clog(worst_t, k=2)
worst_bcm = cm(worst_bc)
print(f"5. Worst+ML (Jam/Fog, k=2):time={worst_t:.1f}min  C_log=INR {worst_bc:.0f}  CM={worst_bcm:+.0f}")

print(f"\nSample sizes: Best={len(best_vals)}, Normal={len(norm_vals)}, Bad={len(bad_vals)}, Worst={len(worst_vals)}")

print("\n" + "=" * 70)
print("LATEX TABLE VALUES:")
print("=" * 70)
print(f"Best       & Low    & Sunny & 2 & {{\\rupee}}{best_c:.0f} & +{{\\rupee}}{best_cm:.0f}")
print(f"Normal     & Medium & Clear & 1 & {{\\rupee}}{norm_c:.0f} & +{{\\rupee}}{norm_cm:.0f}")
print(f"Bad        & High   & Storm & 1 & {{\\rupee}}{bad_c:.0f} & +{{\\rupee}}{bad_cm:.0f}")
print(f"Worst solo & Jam    & Fog   & 1 & {{\\rupee}}{worst_c:.0f} & {worst_cm:+.0f}")
print(f"Worst+ML   & Jam    & Fog   & 2 & {{\\rupee}}{worst_bc:.0f} & +{{\\rupee}}{worst_bcm:.0f}")
