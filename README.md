# Warm-up in overfitted image codecs: experimental study with Cool-chic

Overfitted image codecs such as [Cool-chic](https://github.com/Orange-OpenSource/Cool-Chic) compress an image by training a small set of latent grids and lightweight networks on that one image, then quantising and entropy coding them. Decoding is cheap, but encoding is a full optimisation, so the way this optimisation starts has a direct effect on rate-distortion performance and encoding time.

Before the main training, Cool-chic runs a warm-up: several randomly initialised candidates are trained for a few iterations and only the best ones are kept. This repository measures what that warm-up actually buys, how its settings change the result, and whether it could be adapted to the image being encoded.

## Background: the Cool-chic warm-up

With the intra preset of Cool-chic 5.0, the warm-up has two phases:

1. 5 candidates (different random initialisations) are each trained for `wu_n_iter` iterations.
2. The best 2 are trained for another `wu_n_iter` iterations, and the best one starts the main training.

`wu_n_iter` depends on the total budget `--n_itr` (100 iterations for the 4000-iteration budget used here). The warm-up iterations are subtracted from the main training, so every configuration below uses the same total number of iterations. A larger warm-up explores more starting points but leaves fewer iterations to refine the chosen one.

## Questions

1. How much does the default warm-up gain over a single random start, once run-to-run variation is accounted for?
2. How do the number of candidates and the warm-up length change rate-distortion cost and encoding time?
3. Does the spread between candidates after the first phase indicate which images benefit from the warm-up? This is the signal an image-adaptive warm-up would rely on.

## Setup

| | |
|---|---|
| Codec | Cool-chic 5.0, commit `a6fe38a`, intra preset, `hop.cfg` decoder (high operating point) |
| Images | Kodak `kodim01`, `kodim03`, `kodim20`, `kodim23` (768x512) |
| Rate-distortion trade-off | lambda = 4e-4 |
| Iteration budget | 4000 per encode (Cool-chic default is 10000; see Limitations) |
| Repetitions | 3 seeds per image and configuration (12 encodes per configuration) |
| Hardware | one NVIDIA RTX 4000 Ada GPU |

All metrics are measured on the decoded bitstream written by Cool-chic, not on training estimates. The main metric is the rate-distortion cost that Cool-chic minimises, `MSE + lambda * rate` (lower is better). For each image, the mean over the 3 seeds is compared with the mean of the default warm-up, and the relative change is averaged over the 4 images. The 95% intervals come from a bootstrap that resamples the seeds within each image.

Configurations compared (same total budget):

| Configuration | Phase 1 | Phase 2 | Warm-up iterations | Share of budget |
|---|---|---|---|---|
| no warm-up | 1 start | none | 100 | 2.5% |
| 3 candidates | 3 x 100 | 2 x 100 | 500 | 12.5% |
| 5 candidates (default) | 5 x 100 | 2 x 100 | 700 | 17.5% |
| 8 candidates | 8 x 100 | 2 x 100 | 1000 | 25.0% |

## Results

| Configuration | RD cost vs default | 95% interval | Images better than default | Run-to-run std of cost | Warm-up time | Encode time |
|---|---|---|---|---|---|---|
| no warm-up | +0.91% | [+0.24, +1.55] | 0 / 4 | 1.19% | 3.8 s | 129.5 s |
| 3 candidates | +0.08% | [-0.47, +0.61] | 2 / 4 | 0.77% | 17.2 s | 134.1 s |
| 5 candidates (default) | 0 | | | 0.57% | 23.9 s | 137.1 s |
| 8 candidates | +0.58% | [+0.16, +1.03] | 0 / 4 | 0.65% | 33.9 s | 141.4 s |

Full tables: [`results/summary.csv`](results/summary.csv), [`results/per_image.csv`](results/per_image.csv). Raw per-encode results: [`results_n4000.csv`](results_n4000.csv).

![Change in rate-distortion cost for every encode](figures/rd_cost_change.png)

### 1. Run-to-run variation is as large as the effects being measured

Encoding the same image with the same configuration and a different seed changes the final cost by 0.6 to 1.2% (standard deviation). Even with the same seed, results differ by up to 0.75% because GPU training is not bit-exact. This is the same order as the differences between warm-up settings. The single-seed pilot run is a good example: there, no warm-up gave the lowest cost on both test images. With three seeds the conclusion reverses. Any comparison of warm-up strategies therefore needs several seeds per image.

### 2. The default warm-up is a good setting, and 3 candidates matches it

Skipping the warm-up costs +0.91% on average and is worse on all four images. Going to 8 candidates is also worse (+0.58%, all four images): the extra 300 warm-up iterations are taken from the main training and the wider search does not pay them back. Three candidates is within noise of the default (+0.08%, interval spanning zero) and needs 28% less warm-up time (17.2 s instead of 23.9 s). The warm-up is about 17% of the encoding time at this budget, so the saving on the full encode is a few seconds.

![Warm-up cost against mean result and run-to-run variation](figures/cost_vs_variation.png)

### 3. The warm-up mainly makes the encoder more reliable

The right panel above shows that the warm-up halves the run-to-run standard deviation, from 1.19% with a single start to 0.57% with the default. Without warm-up, the worst of the three runs is on average 1.33% above the worst default run. In practice, the warm-up protects against an unlucky initialisation more than it improves the typical encode.

### 4. Candidates differ a lot early on, much less after training

![Spread between warm-up candidates after each phase](figures/candidate_spread.png)

After the first 100 iterations, the loss of the worst candidate is 1.6 to 104% above the best one. After the second phase this drops to 0.2 to 7%, and the final cost varies by only about 0.6% between runs. Most of the early difference between initialisations is washed out by training. Selecting on the loss after 100 iterations is a noisy signal of which start will end best.

### 5. The benefit depends on the image

| Image | Candidate spread after phase 1 (mean of 3 runs) | Cost increase without warm-up |
|---|---|---|
| kodim01 | 3.6% | +0.08% |
| kodim20 | 59.2% | +0.45% |
| kodim03 | 24.0% | +0.92% |
| kodim23 | 24.4% | +2.20% |

The image with the smallest candidate spread (kodim01) gains almost nothing from the warm-up. This supports the idea that the phase-1 spread can tell when the rest of the warm-up is not worth its iterations. Across the other three images, though, the spread does not order the gain (rank correlation 0.4 over 4 images). Four images are not enough to calibrate an adaptive rule.

### Adaptive warm-up (implemented, not yet evaluated)

The patch includes an adaptive mode: if the relative spread after phase 1 is below a threshold, phase 2 is skipped and its iterations are given to the main training. In the two pilot runs of this mode, the spread after phase 1 (0.021 and 0.215) was above the threshold of 0.02, so it never triggered. The observed spreads (0.016 to 1.04) suggest a threshold around 0.05, which in these runs would have skipped phase 2 on two of the three kodim01 encodes and nowhere else. This has not been run yet.

### What the decoded images look like

![Original and decoded crop of kodim23](figures/decoded_crop.png)

At this operating point the differences between warm-up configurations (below 1% in cost, below 0.05 dB in PSNR) are not visible. The error concentrates on edges and textured regions.

## Limitations

- 4 images and a single lambda. The ranking may change at lower rates or on other content.
- 4000 iterations, below Cool-chic's default of 10000. With a longer main training, the share of the warm-up is smaller and the initialisation may matter less.
- 3 seeds per configuration. The bootstrap intervals are approximate with so few repetitions.
- Encoding times are wall-clock on one GPU and include quantisation and entropy coding, which do not depend on the warm-up.
- Configurations `1phase_5cand`, `long_wu_iter` and `adaptive` were only run once, on two images, in the pilot. Their rows in `results_n4000.csv` are exploratory and are not used in the analysis above.

## Reproduce

```bash
git clone https://github.com/Orange-OpenSource/Cool-Chic.git
cd Cool-Chic && git checkout a6fe38a && pip install -r requirements.txt && cd ..
pip install pandas
git clone https://github.com/BiswarupMukherjee1/Overfitted-codec-warmup.git
cd Overfitted-codec-warmup

# pilot: 2 images, 7 configurations, 1 seed
python run_study.py --coolchic ../Cool-Chic --quick --out results_n4000.csv
# main comparison: 4 images, 4 configurations, 3 seeds (about 1.5 h on one GPU)
python run_study.py --coolchic ../Cool-Chic --n_itr 4000 --lmbda 4e-4 \
    --configs default_5cand no_warmup_1cand 3cand 8cand --seeds 0 1 2 --out results_n4000.csv
python analyze.py results_n4000.csv
```

`run_study.py` patches the Cool-chic checkout (see below), downloads the Kodak images and skips encodes already present in the output CSV, so it can be restarted after an interruption.

## Files

| File | Content |
|---|---|
| `patch_coolchic.py` | Adds warm-up controls to a Cool-chic checkout through environment variables: number of candidates and phases, warm-up length, adaptive skip, seed. It also prints the candidate losses after each phase. With no variables set, Cool-chic behaves as the original. |
| `run_study.py` | Runs every image, lambda, configuration and seed with the Cool-chic encoder and writes one CSV row per encode. |
| `analyze.py` | Compares configurations with the default warm-up and produces the tables in `results/` and the figures in `figures/`. |
| `results_n4000.csv` | One row per encode. `wu_spread_p0` is the relative loss spread between candidates after phase 1. |

## References

- T. Ladune et al., *Cool-chic 5.0: Faster Encoding and Inter-Feature Entropy Modeling for Overfitted Image Compression*, [arXiv:2605.02726](https://arxiv.org/abs/2605.02726).

Cool-chic is developed by Orange and released under the BSD 3-Clause licence; this repository does not include its code and only patches a local checkout. The Kodak images are downloaded from [r0k.us/graphics/kodak](https://r0k.us/graphics/kodak/).
