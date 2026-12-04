"""Encode Kodak images with Cool-chic under several warm-up configurations.

All configurations share the same total iteration budget (--n_itr): the warm-up
iterations are taken out of the main training. Results go to one CSV row per encode.
Usage: python run_study.py --coolchic ../Cool-Chic
"""
import argparse, csv, os, re, subprocess, sys, time, urllib.request, pathlib, itertools

CONFIGS = {
    # name: env overrides (defaults = Cool-chic 5 intra preset: 5 candidates, 2 phases)
    "default_5cand":  {},
    "no_warmup_1cand": {"WU_N_CAND": "1", "WU_N_STAGE": "1"},
    "3cand":          {"WU_N_CAND": "3"},
    "8cand":          {"WU_N_CAND": "8"},
    "1phase_5cand":   {"WU_N_STAGE": "1"},
    "long_wu_iter":   {"WU_N_ITER": "LONG"},       # 2x the default warm-up length
    "adaptive":       {"WU_ADAPTIVE": "THR"},      # skip phase 2 if candidates are close
}

def default_wu_iter(n_itr):  # same rule as Cool-chic's PresetIntra
    return 50 if n_itr < 4000 else 100 if n_itr < 9000 else 200 if n_itr < 12000 else 400

def get_image(name, folder):
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.png"
    if not path.exists():
        url = f"https://r0k.us/graphics/kodak/kodak/{name}.png"
        print("downloading", url); urllib.request.urlretrieve(url, path)
    return path

def parse_log(text):
    out = {"wu_spread_p0": "", "wu_skipped": 0, "wu_time_s": ""}
    m = re.search(r"WUSTAT phase=0 n=\d+ spread=([\d.eE+-]+)", text)
    if m: out["wu_spread_p0"] = float(m.group(1))
    if "WUSKIP" in text: out["wu_skipped"] = 1
    m = re.search(r"Warm-up time \[s\]:\s*([\d.]+)", text)
    if m: out["wu_time_s"] = float(m.group(1))
    return out

def parse_tsv(workdir):
    tsv = next(pathlib.Path(workdir).rglob("*results_decoder.tsv"))
    head, vals = tsv.read_text().strip().split("\n")[:2]
    return dict(zip(head.split(), vals.split()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coolchic", required=True)
    ap.add_argument("--images", nargs="+", default=["kodim01", "kodim03", "kodim20", "kodim23"])
    ap.add_argument("--lmbda", nargs="+", type=float, default=[4e-4, 2e-3])
    ap.add_argument("--n_itr", type=int, default=10000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--adaptive_thr", type=float, default=0.02)
    ap.add_argument("--quick", action="store_true", help="2 images, 1 lambda, n_itr=4000")
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()
    if a.quick:
        a.images, a.lmbda, a.n_itr = a.images[:2], a.lmbda[:1], 4000

    cc = pathlib.Path(a.coolchic).resolve()
    here = pathlib.Path(__file__).parent.resolve()
    subprocess.run([sys.executable, str(here / "patch_coolchic.py"), str(cc)], check=True)
    imgs = {n: get_image(n, here / "kodak") for n in a.images}
    dec_cfg = cc / "cfg/dec/intra/hop.cfg"

    done = set()
    out_path = here / a.out
    if out_path.exists():
        with open(out_path) as f:
            done = {(r["image"], r["lmbda"], r["config"], r["seed"]) for r in csv.DictReader(f)}
    fields = ["image", "lmbda", "config", "seed", "n_itr", "psnr_db", "rate_bpp", "loss",
              "encode_time_s", "wu_time_s", "wu_spread_p0", "wu_skipped"]
    new_file = not out_path.exists()
    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file: w.writeheader()
        for img, lm, cfg, seed in itertools.product(a.images, a.lmbda, a.configs, a.seeds):
            key = (img, str(lm), cfg, str(seed))
            if key in done: continue
            env = dict(os.environ, CC_SEED=str(seed))
            for k, v in CONFIGS[cfg].items():
                if v == "LONG": v = str(2 * default_wu_iter(a.n_itr))
                if v == "THR": v = str(a.adaptive_thr)
                env[k] = v
            wd = here / "runs" / f"{img}_l{lm}_n{a.n_itr}_{cfg}_s{seed}"
            wd.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(cc / "cc_encode.py"), "-i", str(imgs[img]),
                   "-o", str(wd / "bitstream.cool"), f"--workdir={wd}", f"--lmbda={lm}",
                   f"--n_itr={a.n_itr}", f"--dec_cfg_residue={dec_cfg}", "--start_lr=1e-2"]
            print(f"\n=== {key} ===", flush=True)
            t0 = time.time()
            p = subprocess.run(cmd, env=env, cwd=cc, capture_output=True, text=True)
            dt = time.time() - t0
            (wd / "log.txt").write_text(p.stdout + "\n" + p.stderr)
            if p.returncode != 0:
                print(p.stderr[-2000:]); continue
            r = parse_tsv(wd); r.update(parse_log(p.stdout))
            row = {"image": img, "lmbda": lm, "config": cfg, "seed": seed, "n_itr": a.n_itr,
                   "psnr_db": r["psnr_db"], "rate_bpp": r["rate_bpp"], "loss": r["loss"],
                   "encode_time_s": round(dt, 1), "wu_time_s": r["wu_time_s"],
                   "wu_spread_p0": r["wu_spread_p0"], "wu_skipped": r["wu_skipped"]}
            w.writerow(row); f.flush()
            print(row, flush=True)

if __name__ == "__main__":
    main()
