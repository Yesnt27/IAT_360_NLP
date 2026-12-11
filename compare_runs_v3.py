"""
compare_runs_v3.py  -  choose the winner from VALIDATION evidence only.

Reads runs/summary.csv and every runs/*/history.csv, then writes:
  runs/compare_table.csv      one row per config: mean +/- std of val F1 over seeds, best epoch, etc.
  runs/all_loss_curves.png    train (solid) and val (dashed) loss for every run on one figure
  runs/all_val_f1.png         validation F1 per epoch for every run

v3 change: a "config" now also includes labelset and train_file when those columns exist, so a
core run is never averaged with a full run, or a gold-only run with a gold+Kaggle run.

Usage:  python compare_runs_v3.py   (optionally --runs runs_v3)
"""
import sys as _sys
# Windows fix: the console uses cp1252 and crashes on characters like "⁄" or "–" in resume text.
if hasattr(_sys.stdout, "reconfigure"): _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, glob, os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs_v3"); a = ap.parse_args()
s = pd.read_csv(os.path.join(a.runs, "summary.csv"))
CFG = [k for k in ["labelset", "train_file", "lr", "bs", "wd"] if k in s.columns]
s = s.drop_duplicates(CFG + ["seed"], keep="last")  # a re-run of the same config+seed replaces the old row

# One config = same labelset / train file / lr / bs / wd; seeds are repeats of the same config.
g = s.groupby(CFG)
table = g.agg(n_seeds=("seed", "count"),
              val_f1_mean=("val_f1", "mean"), val_f1_std=("val_f1", "std"),
              val_macro_f1_mean=("val_macro_f1", "mean"),
              val_p_mean=("val_precision", "mean"), val_r_mean=("val_recall", "mean"),
              best_epoch_mean=("best_epoch", "mean"), stopped_epoch_max=("stopped_epoch", "max"),
              min_val_loss_epoch=("min_val_loss_epoch", "mean")).reset_index()
table = table.sort_values("val_f1_mean", ascending=False)
table.to_csv(os.path.join(a.runs, "compare_table.csv"), index=False)
pd.set_option("display.width", 200)
shown = table.copy(); shown["lr"] = shown["lr"].map(lambda v: f"{v:g}")   # 3e-05, not 0.0 after rounding
print(shown.round(4).to_string(index=False))

top = table.iloc[0]
if len(table) > 1:
    gap = top.val_f1_mean - table.iloc[1].val_f1_mean
    noise = max(table.iloc[0].val_f1_std, table.iloc[1].val_f1_std)
    print(f"\nGap between #1 and #2: {gap:.4f}. Largest seed std of the two: {noise if noise == noise else 'n/a (1 seed)'}")
    print("If the gap is smaller than the seed std, the two configs are a tie on validation: say so in the report,")
    print("and break the tie with a stated rule (e.g. higher macro F1, or lower val loss at the best epoch).")

fig1, ax1 = plt.subplots(figsize=(9, 5)); fig2, ax2 = plt.subplots(figsize=(9, 5))
for i, path in enumerate(sorted(glob.glob(os.path.join(a.runs, "*", "history.csv")))):
    name = os.path.basename(os.path.dirname(path)); h = pd.read_csv(path); c = f"C{i % 10}"
    ax1.plot(h.epoch, h.train_loss, "-", c=c, label=f"{name} train")
    ax1.plot(h.epoch, h.val_loss, "--", c=c, label=f"{name} val")
    ax2.plot(h.epoch, h.val_f1, "o-", c=c, label=name)
ax1.set(xlabel="epoch", ylabel="loss", title="Train (solid) vs validation (dashed) loss, all runs")
ax2.set(xlabel="epoch", ylabel="val entity micro F1", title="Validation F1 per epoch, all runs")
for f, ax, n in [(fig1, ax1, "all_loss_curves.png"), (fig2, ax2, "all_val_f1.png")]:
    ax.legend(fontsize=7, ncol=2); f.tight_layout(); f.savefig(os.path.join(a.runs, n), dpi=150)
