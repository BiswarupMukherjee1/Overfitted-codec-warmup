"""Add warm-up controls to a Cool-chic checkout (idempotent).

Environment variables read by the patched code (all optional, defaults = original Cool-chic):
  WU_N_CAND      number of warm-up candidates in the first phase (default 5)
  WU_N_STAGE     number of warm-up phases, 1 or 2 (default 2)
  WU_N_ITER      iterations per candidate per warm-up phase (default: set from --n_itr)
  WU_ADAPTIVE    if set (e.g. 0.02), skip the 2nd warm-up phase when the relative loss
                 spread between candidates after phase 1 is below this value, and give
                 the saved iterations to the main training (same total budget)
  CC_SEED        torch seed for the candidate initialisations
Machine-readable lines printed: WUCAND (each candidate), WUSTAT (spread per phase), WUSKIP.
Usage: python patch_coolchic.py /path/to/Cool-Chic
"""
import sys, pathlib

root = pathlib.Path(sys.argv[1])
MARK = "# [warmup-study patch]"

def patch(rel, edits):
    p = root / rel
    s = p.read_text()
    if MARK in s:
        print(f"{rel}: already patched"); return
    for old, new in edits:
        assert s.count(old) == 1, f"{rel}: anchor not found or not unique:\n{old}"
        s = s.replace(old, new)
    p.write_text(s)
    print(f"{rel}: patched")

patch("coolchic/training/presets.py", [
    ("import math\n", f"import math\nimport os  {MARK}\n"),
    ("        wu_n_stage = 2\n        wu_n_cand = 5\n",
     f"        wu_n_stage = int(os.environ.get('WU_N_STAGE', 2))  {MARK}\n"
     "        wu_n_cand = int(os.environ.get('WU_N_CAND', 5))\n"),
    ("        wu_stages = []\n",
     f"        if os.environ.get('WU_N_ITER'):  {MARK}\n"
     "            wu_n_iter = int(os.environ['WU_N_ITER'])\n"
     "        wu_stages = []\n"),
])

patch("coolchic/training/warmup.py", [
    ("import copy\n", f"import copy\nimport os  {MARK}\n"),
    ("        print(s)\n",
     "        print(s)\n"
     f"        # {MARK} machine-readable log + optional adaptive skip\n"
     "        _losses = [c.get('metrics').loss.item() for c in all_candidates]\n"
     "        for c in all_candidates:\n"
     "            print(f\"WUCAND phase={idx_warmup_phase} id={c.get('id')} \"\n"
     "                  f\"loss={c.get('metrics').loss.item():.6e} \"\n"
     "                  f\"psnr={c.get('metrics').detailed_dist_db.get('psnr_db'):.4f}\")\n"
     "        _spread = (max(_losses) - min(_losses)) / max(min(_losses), 1e-12)\n"
     "        print(f'WUSTAT phase={idx_warmup_phase} n={len(_losses)} spread={_spread:.6f}')\n"
     "        _thr = os.environ.get('WU_ADAPTIVE')\n"
     "        if _thr and idx_warmup_phase + 1 < len(warmup.phases) and _spread < float(_thr):\n"
     "            _rest = warmup.phases[idx_warmup_phase + 1:]\n"
     "            _saved = sum(p.candidates * p.training_phase.max_itr for p in _rest)\n"
     "            training_preset.training_phases[0].max_itr += _saved\n"
     "            print(f'WUSKIP after_phase={idx_warmup_phase} refunded_itr={_saved}')\n"
     "            break\n"),
])

patch("coolchic/component/video.py", [
    ("    list_candidates = []\n",
     f"    if os.environ.get('CC_SEED'):  {MARK}\n"
     "        torch.manual_seed(int(os.environ['CC_SEED']))\n"
     "    list_candidates = []\n"),
])
