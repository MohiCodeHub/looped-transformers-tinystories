# Plot train/validation loss for one or more runs -> loss.png
# Usage: python plot_loss.py runs/s7 runs/s16 ...   (default: current folder)
import csv
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run_dirs = sys.argv[1:] or ["."]
for d in run_dirs:
    by_iter = {}
    for r in csv.DictReader(open(os.path.join(d, "log.csv"))):
        by_iter[int(r["iter"])] = r          # a resumed run can log the same iter twice; keep the last
    its = sorted(by_iter)
    name = os.path.basename(os.path.normpath(d))
    plt.plot(its, [float(by_iter[i]["val_loss"]) for i in its], label=f"{name} val")
plt.xlabel("iteration")
plt.ylabel("cross-entropy loss")
plt.ylim(top=3)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("loss.png", dpi=150, bbox_inches="tight")
print("saved loss.png")
