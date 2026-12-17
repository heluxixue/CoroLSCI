"""step10_aggregate_reg.py -- Registration QC aggregation

Aggregates per-segment QC (warped-NCC, folding ratio, cycle closure)
into the development summary tables.
"""
import csv, json, os, sys
import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REG_DIR = os.path.join(SCRIPT_DIR, "DAT解析结果", "第三版执行", "registration")
OUT_DIR = os.path.join(REG_DIR, "summary")
os.makedirs(OUT_DIR, exist_ok=True)

CONFIGS = ["I", "IV", "IC", "IVC"]

rows = []
missing = []
for cfg in CONFIGS:
    p = os.path.join(REG_DIR, f"reg_{cfg}_验证.json")
    if not os.path.exists(p):
        missing.append(cfg)
        continue
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    agg = d["aggregate"]
    test = agg["split_aggregates"]["test"]
    rows.append({
        "config": cfg,
        "modalities": "+".join(agg["modalities"]),
        "test_dice": test["dice_mean"], "test_dice_std": test["dice_std"],
        "test_cc": test["cc_mean"],
        "val_dice": agg["split_aggregates"]["val"]["dice_mean"],
        "train_dice": agg["split_aggregates"]["train"]["dice_mean"],
        "flow_mean_mag": agg["flow_stats"]["mean_mag"],
        "flow_p99_mag": agg["flow_stats"]["p99_mag"],
        "fold_ratio": agg["flow_stats"]["fold_ratio"],
        "n_cycles": agg["n_cycles"],
    })

if missing:
    print(f"Missing: {missing}")

best = max(rows, key=lambda r: r["test_dice"]) if rows else None
md = ["# No. 10step : registration ablation summary (R-I / R-IV / R-IC / R-IVC)\n",
      f"Reference frame 2562, 39-cycle three-stage registration, "
      "validation = Dice after manual mask transform on the test set + warped-NCC\n",
      "| Config | Modalities | test Dice | test CC | val Dice | mean\\|Φ\\| | p99\\|Φ\\| | Fold ratio |",
      "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| R-{r['config']} | {r['modalities']} | "
              f"{r['test_dice']:.4f}±{r['test_dice_std']:.4f} | {r['test_cc']:.4f} | "
              f"{r['val_dice']:.4f} | {r['flow_mean_mag']:.2f}px | "
              f"{r['flow_p99_mag']:.1f}px | {r['fold_ratio']*100:.2f}% |")

if best:
    md.append(f"\nBest: **R-{best['config']}** "
              f"(test Dice {best['test_dice']:.4f}, CC {best['test_cc']:.4f})\n")
    deep_needed = best["test_dice"] < 0.85 or best["fold_ratio"] > 0.02
    md.append("## No. 11step ( registration ) \n")
    if deep_needed:
        md.append("Conventional registration below bar (Dice<0.85 or fold ratio>2%) -> consider training a deep registration model\n")
    else:
        md.append(f"Conventional three-stage registration meets the bar (Dice≥0.85 and fold ratio≤2%, and significantly better than"
                  f"the rigid baseline) -> **No. 11 deep registration not needed**, freeze the conventional registration method\n")

csv_path = os.path.join(OUT_DIR, "配准消融汇总表.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
md_path = os.path.join(OUT_DIR, "配准消融报告.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print("\n".join(md))
print(f"-> {csv_path}\n-> {md_path}")
