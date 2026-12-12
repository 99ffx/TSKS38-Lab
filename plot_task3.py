"""Make the Task 3 figures from the CSV files in save/csv/.

    python plot_task3.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "lines.linewidth": 1.0})
Path("figures").mkdir(exist_ok=True)


def load(iid=True, K=5, B=10, lr=0.1, tau=5, mu=0, sp=None, ratio=None):
    name = f"train-{'iid' if iid else 'noniid1'}-numpart{K}-bs{B}-lr{lr:.3f}-numstep{tau}"
    if sp:
        name += f"-{sp}{ratio:.3f}"
    name += f"-mu{mu:.3f}"
    # rows: train loss, test loss, train acc, test acc
    return np.loadtxt(Path("save/csv") / (name.replace(".", "_") + ".csv"))


def smooth(y, k=10):
    return np.convolve(y, np.ones(k) / k, mode="valid")


def final_acc(run):
    return run[3][-20:].mean()


rounds = np.arange(1, 201)

# FedAvg: one column per parameter, IID and non-IID
sweeps = [("B", "Batch size $B$", [10, 20, 60]),
          ("tau", r"Local steps $\tau$", [1, 5, 10]),
          ("K", "Clients per round $K_S$", [1, 5, 10]),
          ("lr", r"Learning rate $\eta$", [0.1, 0.01, 0.001])]

fig, ax = plt.subplots(4, 4, figsize=(7.2, 5.4), sharex=True, layout="constrained")
for c, (key, title, values) in enumerate(sweeps):
    for r, iid in enumerate([True, False]):
        tag = "IID" if iid else "non-IID"
        for v in values:
            run = load(iid=iid, **{key: v})
            ax[2 * r, c].plot(rounds, run[3], label=str(v))
            ax[2 * r + 1, c].plot(rounds[9:], smooth(run[0]))
            print(f"{tag} {key}={v}: test acc {final_acc(run):.3f}")
        ax[2 * r, c].set_title(f"{title} ({tag})")
        ax[2 * r + 1, c].set_yscale("log")
    ax[0, c].legend(loc="lower right")

for r, label in enumerate(["Test acc. (IID)", "Train loss (IID)",
                           "Test acc. (non-IID)", "Train loss (non-IID)"]):
    ax[r, 0].set_ylabel(label)
for a in ax.flat:
    a.grid(alpha=0.3)
for a in ax[-1]:
    a.set_xlabel("Round")
fig.savefig("figures/task3_fedavg.pdf")

# FedProx and sparsification
fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.0), sharey=True, layout="constrained")

prox_cases = [(True, 5, "FedProx, IID\n" r"$\tau$=5"),
              (False, 5, "FedProx, non-IID\n" r"$\tau$=5"),
              (False, 10, "FedProx, non-IID\n" r"$\tau$=10")]
for i, (iid, tau, title) in enumerate(prox_cases):
    for color, mu in zip(["k", "C0", "C1", "C2"], [0, 0.1, 0.5, 0.8]):
        run = load(iid=iid, tau=tau, mu=mu)
        ax[i].plot(rounds, run[3], color=color, lw=0.8, label=f"$\\mu$={mu}")
        print(f"FedProx iid={iid} tau={tau} mu={mu}: test acc {final_acc(run):.3f}")
    ax[i].set_title(title)
ax[0].legend(loc="lower right", fontsize=5.5)

sparse_cases = [(True, [0.1, 0.5, 0.8], "Sparsification\nIID"),
                (False, [0.8], "Sparsification\nnon-IID")]
for i, (iid, ratios, title) in enumerate(sparse_cases):
    a = ax[3 + i]
    a.plot(rounds, load(iid=iid)[3], "k", lw=0.8, label="none")
    colors = ["C0", "C1", "C2"] if len(ratios) == 3 else ["C2"]
    for sp, ls in [("random", "-"), ("topk", "--")]:
        for color, r in zip(colors, ratios):
            run = load(iid=iid, sp=sp, ratio=r)
            a.plot(rounds, run[3], ls, color=color, lw=0.8, label=f"{sp} {r}")
            print(f"{title.replace(chr(10), ' ')} {sp} {r}: test acc {final_acc(run):.3f}")
    a.set_title(title)
    a.legend(loc="lower right", ncol=2 if iid else 1, fontsize=5.5, columnspacing=0.8)

ax[0].set_ylabel("Test accuracy")
for a in ax:
    a.set_xlabel("Round")
    a.set_ylim(0, 1)
    a.grid(alpha=0.3)
fig.savefig("figures/task3_prox_sparse.pdf")
