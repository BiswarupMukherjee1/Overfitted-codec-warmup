"""Compare warm-up configurations against the Cool-chic default.

Reads the results CSV and the run logs, writes tables to results/ and figures to figures/.
Usage: python analyze.py results_n4000.csv
"""
import argparse, pathlib, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = "default_5cand"
ORDER = ["no_warmup_1cand", "3cand", REF, "8cand"]
LABEL = {"no_warmup_1cand": "no warm-up\n(1 start)", "3cand": "3 candidates",
         REF: "5 candidates\n(default)", "8cand": "8 candidates"}
COLOR = {"no_warmup_1cand": "#00b894", "3cand": "#257de0", REF: "#555555", "8cand": "#f47230"}
IMG_MARK = {"kodim01": "o", "kodim03": "s", "kodim20": "^", "kodim23": "D"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True})


def warmup_iterations(log):
    """Warm-up and main-training iterations, read from the Cool-chic preset line."""
    m = re.search(r"wu_n_stage:(\d+) wu_n_cand:(\d+) wu_n_iter:(\d+) core_training=(\d+)", log)
    if not m:
        return np.nan, np.nan
    n_stage, n_cand, n_iter, core = map(int, m.groups())
    wu = n_cand * n_iter + (n_stage > 1) * 2 * n_iter
    return wu, core


def phase_spreads(log):
    return {int(p): float(s) for p, s in re.findall(r"WUSTAT phase=(\d+) n=\d+ spread=([\d.eE+-]+)", log)}


def run_dir(runs, r):
    return runs / f"{r.image}_l{r.lmbda}_n{r.n_itr}_{r.config}_s{r.seed}"


def bootstrap_ci(cfg_runs, ref_runs, n_boot=10000, seed=0):
    """95% interval of the mean per-image change (%), resampling seeds within each image."""
    rng = np.random.default_rng(seed)
    stats = np.zeros(n_boot)
    for img in cfg_runs:
        c, r = cfg_runs[img], ref_runs[img]
        cb = rng.choice(c, (n_boot, len(c))).mean(1)
        rb = rng.choice(r, (n_boot, len(r))).mean(1)
        stats += 100 * (cb / rb - 1)
    stats /= len(cfg_runs)
    return np.percentile(stats, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--kodak", default="kodak")
    ap.add_argument("--crop_image", default="kodim23")
    args = ap.parse_args()
    runs, out_res, out_fig = pathlib.Path(args.runs), pathlib.Path("results"), pathlib.Path("figures")
    out_res.mkdir(exist_ok=True); out_fig.mkdir(exist_ok=True)

    df = pd.read_csv(args.csv)
    for r in df.itertuples():
        log = (run_dir(runs, r) / "log.txt").read_text()
        df.loc[r.Index, ["wu_itr", "main_itr"]] = warmup_iterations(log)
        for p, s in phase_spreads(log).items():
            df.loc[r.Index, f"spread_p{p}"] = s

    # Main comparison: configurations run with every seed on every image.
    ref_images = set(df[df.config == REF].image)
    n_full = df[df.config == REF].groupby("image").size().max()
    full = [c for c in ORDER if set(df[df.config == c].image) == ref_images
            and (df[df.config == c].groupby("image").size() == n_full).all()]
    main = df[df.config.isin(full)]
    images = sorted(main.image.unique())
    cell = main.groupby(["config", "image"])
    mean_loss, std_loss, worst_loss = cell.loss.mean(), cell.loss.std(), cell.loss.max()

    rows, per_image = [], []
    for c in full:
        d_img = 100 * (mean_loss[c] / mean_loss[REF] - 1)
        worst = 100 * (worst_loss[c] / worst_loss[REF] - 1)
        cfg_runs = {i: main[(main.config == c) & (main.image == i)].loss.values for i in images}
        ref_runs = {i: main[(main.config == REF) & (main.image == i)].loss.values for i in images}
        lo, hi = bootstrap_ci(cfg_runs, ref_runs) if c != REF else (0.0, 0.0)
        g, gr = main[main.config == c], main[main.config == REF]
        rows.append({
            "config": c, "runs": len(g),
            "warmup_itr": int(g.wu_itr.iloc[0]),
            "warmup_share_%": 100 * g.wu_itr.iloc[0] / g.n_itr.iloc[0],
            "d_rd_cost_%": d_img.mean(), "ci95_low_%": lo, "ci95_high_%": hi,
            "images_better": int((d_img < 0).sum()) if c != REF else np.nan,
            "d_worst_run_%": worst.mean(),
            "run_to_run_std_%": (100 * std_loss[c] / mean_loss[c]).mean(),
            "d_psnr_dB": (g.groupby("image").psnr_db.mean() - gr.groupby("image").psnr_db.mean()).mean(),
            "d_rate_%": 100 * (g.groupby("image").rate_bpp.mean() / gr.groupby("image").rate_bpp.mean() - 1).mean(),
            "warmup_time_s": g.wu_time_s.mean(),
            # the first encode of a session carries start-up overhead; drop clear outliers
            "encode_time_s": g[g.encode_time_s < 1.3 * g.encode_time_s.median()].encode_time_s.mean(),
        })
        for i in images:
            per_image.append({"image": i, "config": c, "d_rd_cost_%": d_img[i]})
    summary = pd.DataFrame(rows)
    summary.round(3).to_csv(out_res / "summary.csv", index=False)
    pi = pd.DataFrame(per_image).pivot(index="image", columns="config", values="d_rd_cost_%")[full]
    pi.round(3).to_csv(out_res / "per_image.csv")

    pd.set_option("display.width", 200)
    print(f"Images: {images}; runs per image and configuration: {n_full}\n")
    print(summary.round(2).to_string(index=False))
    print("\nChange in rate-distortion cost vs default, per image (%):")
    print(pi.round(2).to_string())

    # Warm-up phases of the default configuration.
    dflt = main[main.config == REF]
    phases = dflt.groupby("image")[["spread_p0", "spread_p1"]].agg(["mean", "min", "max"])
    phases.round(4).to_csv(out_res / "warmup_phases.csv")
    print("\nRelative loss spread between candidates, default warm-up:")
    print(phases.round(3).to_string())
    if "no_warmup_1cand" in pi:
        sp = dflt.groupby("image").spread_p0.mean()
        gain = pi["no_warmup_1cand"]  # no warm-up is worse by this much
        print("\nPer image: phase-1 spread (default) and gain of default over no warm-up (%):")
        print(pd.DataFrame({"spread_p0": sp, "gain_%": gain}).round(3).to_string())
        print(f"Spearman correlation over {len(images)} images: {sp.rank().corr(gain.rank()):.2f}")

    # Single-seed exploratory configurations (if any).
    extra = df[~df.config.isin(full)]
    if len(extra):
        ref0 = df[df.config == REF].set_index(["image", "seed"]).loss
        e = extra.set_index(["image", "seed"])
        e = e.assign(d=100 * (e.loss / ref0.reindex(e.index) - 1)).reset_index()
        print("\nExploratory configurations (single seed, vs default with the same seed, %):")
        print(e.pivot(index="config", columns="image", values="d").round(2).to_string())
        print("adaptive phase-2 skips:", int(extra[extra.config == "adaptive"].wu_skipped.sum()))

    s_by = summary.set_index("config")

    # Figure 1: change in rate-distortion cost, every run.
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    rng = np.random.default_rng(1)
    for k, c in enumerate(full):
        for i in images:
            v = 100 * (main[(main.config == c) & (main.image == i)].loss / mean_loss[REF][i] - 1)
            ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=22, marker=IMG_MARK.get(i, "o"),
                       facecolor="none", edgecolor=COLOR[c], lw=1, alpha=0.8)
        s = s_by.loc[c]
        ax.errorbar(k + 0.32, s["d_rd_cost_%"], yerr=[[s["d_rd_cost_%"] - s["ci95_low_%"]],
                    [s["ci95_high_%"] - s["d_rd_cost_%"]]], fmt="o", ms=7, color=COLOR[c],
                    capsize=3, lw=1.5)
        ax.annotate(f"{s['d_rd_cost_%']:+.2f}%", (k + 0.42, s["d_rd_cost_%"]), va="center", fontsize=8)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(range(len(full)), [LABEL[c] for c in full])
    ax.set_xlim(-0.5, len(full) - 0.1)
    ax.set_ylabel("rate-distortion cost vs default (%)\nlower is better")
    for i in images:
        ax.scatter([], [], marker=IMG_MARK.get(i, "o"), facecolor="none", edgecolor="#555555", label=i)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    ax.set_title("Hollow markers: single encodes. Filled marker: mean over images, 95% bootstrap interval.",
                 fontsize=8, color="#444444")
    fig.tight_layout(); fig.savefig(out_fig / "rd_cost_change.png", dpi=170); plt.close(fig)

    # Figure 2: warm-up cost against mean result and run-to-run variation.
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), sharex=True)
    for c in full:
        s = s_by.loc[c]
        axs[0].errorbar(s.warmup_itr, s["d_rd_cost_%"], yerr=[[s["d_rd_cost_%"] - s["ci95_low_%"]],
                        [s["ci95_high_%"] - s["d_rd_cost_%"]]], fmt="o", ms=7, color=COLOR[c], capsize=3)
        axs[1].plot(s.warmup_itr, s["run_to_run_std_%"], "o", ms=7, color=COLOR[c])
        for a, y in ((axs[0], s["d_rd_cost_%"]), (axs[1], s["run_to_run_std_%"])):
            a.annotate(LABEL[c].replace("\n", " "), (s.warmup_itr, y), xytext=(6, 4),
                       textcoords="offset points", fontsize=7.5)
    axs[0].axhline(0, color="#333333", lw=0.8)
    axs[0].set_ylabel("mean rate-distortion cost vs default (%)")
    axs[1].set_ylabel("run-to-run std of the cost (%)")
    axs[1].set_ylim(bottom=0)
    n_itr = int(main.n_itr.iloc[0])
    for a in axs:
        a.set_xlabel(f"warm-up iterations (of {n_itr} in total)")
        a.set_xlim(-50, 1350)
    fig.tight_layout(); fig.savefig(out_fig / "cost_vs_variation.png", dpi=170); plt.close(fig)

    # Figure 3: spread between candidates after each warm-up phase (default warm-up).
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for k, i in enumerate(images):
        d = dflt[dflt.image == i]
        ax.scatter(np.full(len(d), k - 0.12), 100 * d.spread_p0, marker=IMG_MARK.get(i, "o"),
                   facecolor="none", edgecolor="#555555", s=28)
        ax.scatter(np.full(len(d), k + 0.12), 100 * d.spread_p1, marker=IMG_MARK.get(i, "o"),
                   color="#555555", s=28)
    sd = s_by.loc[REF, "run_to_run_std_%"]
    ax.axhline(sd, color="#257de0", lw=1, ls="--")
    ax.annotate(f"run-to-run std of the final cost ({sd:.2f}%)", (len(images) - 0.5, sd),
                xytext=(0, 4), textcoords="offset points", ha="right", fontsize=7.5, color="#257de0")
    ax.set_yscale("log")
    ax.set_xticks(range(len(images)), images)
    ax.set_xlim(-0.5, len(images) - 0.5)
    ax.set_ylabel("(worst - best) / best\ncandidate loss (%)")
    ax.scatter([], [], facecolor="none", edgecolor="#555555", label="after phase 1 (5 candidates)")
    ax.scatter([], [], color="#555555", label="after phase 2 (best 2)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out_fig / "candidate_spread.png", dpi=170); plt.close(fig)

    # Figure 4: original and decoded crop.
    i = args.crop_image if args.crop_image in images else images[0]
    r = main[(main.config == REF) & (main.image == i)].iloc[0]
    orig = plt.imread(pathlib.Path(args.kodak) / f"{i}.png")
    dec = plt.imread(next(run_dir(runs, r).glob("*decoded*.png")))
    h, w = orig.shape[:2]
    y0, x0, cs = h // 2 - 96, w // 2 - 96, 192
    co, cd = orig[y0:y0 + cs, x0:x0 + cs, :3], dec[y0:y0 + cs, x0:x0 + cs, :3]
    err = np.abs(co - cd).mean(-1)
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.1))
    axs[0].imshow(co, interpolation="nearest"); axs[0].set_title("original (crop)", fontsize=8.5)
    axs[1].imshow(cd, interpolation="nearest")
    axs[1].set_title(f"decoded: {r.rate_bpp:.2f} bpp, {r.psnr_db:.2f} dB (whole image)", fontsize=8.5)
    axs[2].imshow(err, cmap="Greys", vmin=0, vmax=0.04, interpolation="nearest")
    axs[2].set_title("absolute error, amplified 25x", fontsize=8.5)
    for a in axs:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle(f"{i}, default warm-up, lambda = {r.lmbda}, {r.n_itr} iterations", fontsize=9)
    fig.tight_layout(); fig.savefig(out_fig / "decoded_crop.png", dpi=170); plt.close(fig)
    print("\nWrote results/ and figures/")


if __name__ == "__main__":
    main()
