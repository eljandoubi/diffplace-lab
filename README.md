# diffplace-lab

When does gradient-based placement with smooth wirelength and an overlap penalty beat a tuned simulated annealer at equal wall-clock time on mixed-size circuit boards (keep-out zones, fixed connectors, decoupling proximity rules), and from which component count does a GPU pay?

## Hypotheses

Committed before running the benchmark studies. Every threshold below is fixed in advance and tested over 5 seeded board instances per cell using 10,000-resample paired sum-ratio 95% bootstrap intervals. A verdict is yes when the whole interval satisfies the hypothesis criterion, no when the whole interval violates it, and inconclusive otherwise.

1. H1: For $N \ge 400$, the gradient placer followed by legalisation reaches a legal half-perimeter wirelength (HPWL) at least 5% lower than simulated annealing (SA) at equal wall-clock time on one CPU thread, with the paired 95% interval excluding 0%.
2. H2: For $N \le 100$, SA at equal wall-clock time is not worse than the gradient placer (SA geometrically legal HPWL is less than or equal to the gradient placer, or the paired 95% interval includes 0%).
3. H3: Legalisation raises the gradient placer HPWL by at most 5% at board utilisation 0.35 and by more than 5% at board utilisation 0.60.
4. H4: Gradient iteration time on the GPU is at least 5 times lower than on one CPU thread at $N = 1600$ and not lower at $N = 50$.
5. H5: At $N = 400$, fixing the wirelength smoothing parameter $\gamma$ to its final small value ($0.005 \min(W, H)$) ends with a geometrically legal HPWL at least 3% higher than geometric $\gamma$ annealing.
6. H6: At $N = 400$, when active nets are re-wired at random while preserving net degrees and per-component pin counts, the relative HPWL reduction of the gradient placer over random legalised placement is at most half of its reduction on structured boards.

## Results

Hypothesis verdicts over seeds `1` to `5` (10,000-resample paired sum-ratio 95% bootstrap intervals). Here, geometrically legal means only that hard geometry passes. Decoupling is a separate soft rule, and every HPWL comparison is conditional on both methods allowing decoupling violations.

- H1 (no): With the default centre-plus-noise start on one CPU thread (`results/s1_equal_time.json`), legalised gradient HPWL exceeds `SA (1x)` at every $N \ge 400$, from `+32.2%` (`[20.2, 45.6]%`) at $N=400, u=0.35$ to `+257.1%` (`[240.4, 273.7]%`) at $N=3200, u=0.35$ and `+261.0%` (`[251.0, 274.1]%`) at $N=3200, u=0.60$. At $N=3200, u=0.35$, one gradient run takes `65.64 s`, while the compiled annealer uses the same measured wall-clock budget. S3 compares gradient start variants at a fixed iteration count, not at equal wall-clock time; its `init_quadratic` result does not test H1.
- H2 (not rejected, noninferiority not claimed): At $N=50$ and $N=100$, the intervals at $u=0.35$ contain 0%, at `[-7.2, 10.0]%` and `[-2.2, 41.8]%`. The $u=0.60$ intervals are positive at `[5.9, 41.6]%` and `[4.1, 34.3]%`. No noninferiority margin was fixed in advance, so these results do not reject H2, but they do not establish noninferiority.
- H3 (no overall): At $u=0.60$, every legalisation interval lies above `5%`. At $u=0.35$, $N=200$ supports the ceiling with `+2.7%` (`[0.8, 4.8]%`), while $N=400$ is inconclusive because `+4.5%` (`[1.8, 7.9]%`) crosses `5%`. The other low-utilisation cells lie above or cross the threshold.
- H4 (yes): At $N=50$, the full GPU iteration speedup interval is below 1x (`[0.40, 0.44]x`). At $N=1600$, its full interval is above 5x (`[8.25, 10.47]x`). The log-linear crossing between measured sizes 200 and 400 is $N=362.9$ for iteration time and $N=364.2$ for end-to-end time.
- H5 (no): The `gamma_fixed_small` interval never establishes an increase of at least `3%`. It is `[-5.9, 1.2]%` at $u=0.35$ and `[-14.2, -4.7]%` at $u=0.60`, so the claimed degradation is rejected in both cells. `lambda_fixed_low` and `lambda_fixed_high` are separate ablations, not evidence that one schedule choice is uniquely necessary.
- H6 (no at $u=0.35$; inconclusive at $u=0.60$): Re-wiring active nets at $N=400$ (`results/s5_structure.json`) gives aggregate gains of `80.4%` versus `52.3%` at $u=0.35` and `64.4%` versus `32.2%` at $u=0.60$. The shuffled-to-structured gain ratio is `0.651` (`[0.636, 0.665]`) and `0.500` (`[0.464, 0.530]`). The low-utilisation interval is wholly above `0.5`; the high-utilisation interval crosses it.

### S1: Equal wall-clock quality

Measured on one `Darwin-arm64` host with one CPU thread; committed per-cell load averages range from `9.66` to `34.07` (`results/s1_equal_time.json`). SA used the Linux-tuned parameters from disjoint seeds `101` to `103` in `results/sa_tuning.json`: `c_t0=1.0, r_cool=2e-4, p_swap=0.1, s_scale=0.35, dec_weight=4.0`. Columns `Random` through `Grad` report geometrically legal HPWL divided by the best geometrically legal HPWL on each instance; all 350 runs (`100%`) produced geometrically legal placements.

| Util | N | Random | Quadratic | SA (1x) | SA (4x) | Grad | Grad vs SA (1x) | Grad time (s) | Dec viol (SA1 / Grad) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 50 | 3.422 | 1.786 | 1.130 | 1.033 | 1.131 | +0.0% ([-7.2, 10.0]%) | 0.333 | 1.8 / 0.6 (of 4) |
| 0.35 | 100 | 4.898 | 1.764 | 1.168 | 1.000 | 1.356 | +16.1% ([-2.2, 41.8]%) | 0.341 | 3.4 / 3.2 (of 9) |
| 0.35 | 200 | 6.537 | 1.747 | 1.111 | 1.026 | 1.397 | +25.7% ([13.6, 38.1]%) | 0.343 | 8.2 / 6.0 (of 20) |
| 0.35 | 400 | 7.981 | 1.655 | 1.184 | 1.000 | 1.565 | +32.2% ([20.2, 45.6]%) | 0.809 | 14.0 / 17.6 (of 40) |
| 0.35 | 800 | 11.634 | 2.287 | 1.306 | 1.000 | 2.275 | +74.2% ([55.1, 95.5]%) | 1.995 | 30.4 / 40.6 (of 79) |
| 0.35 | 1600 | 14.065 | 3.072 | 1.093 | 1.002 | 2.991 | +173.7% ([152.9, 190.3]%) | 11.407 | 58.0 / 105.2 (of 157) |
| 0.35 | 3200 | 13.806 | 3.967 | 1.003 | 1.021 | 3.583 | +257.1% ([240.4, 273.7]%) | 65.640 | 121.0 / 256.8 (of 317) |
| 0.60 | 50 | 2.147 | 1.662 | 1.097 | 1.027 | 1.359 | +23.9% ([5.9, 41.6]%) | 1.028 | 1.6 / 3.2 (of 4) |
| 0.60 | 100 | 2.996 | 1.556 | 1.054 | 1.060 | 1.240 | +17.7% ([4.1, 34.3]%) | 0.724 | 4.6 / 6.4 (of 9) |
| 0.60 | 200 | 3.831 | 1.592 | 1.054 | 1.017 | 1.332 | +26.4% ([9.0, 46.6]%) | 0.886 | 10.8 / 12.4 (of 20) |
| 0.60 | 400 | 4.615 | 1.547 | 1.109 | 1.000 | 1.642 | +48.0% ([28.7, 69.8]%) | 2.633 | 20.0 / 29.6 (of 40) |
| 0.60 | 800 | 6.468 | 2.158 | 1.157 | 1.000 | 2.279 | +96.9% ([85.1, 109.8]%) | 5.261 | 39.8 / 62.0 (of 79) |
| 0.60 | 1600 | 7.998 | 3.219 | 1.031 | 1.003 | 3.095 | +200.1% ([183.5, 215.4]%) | 19.225 | 79.8 / 137.4 (of 157) |
| 0.60 | 3200 | 8.941 | 4.017 | 1.034 | 1.012 | 3.732 | +261.0% ([251.0, 274.1]%) | 49.179 | 166.2 / 295.0 (of 317) |

![Equal wall-clock HPWL ratio](results/fig_s1_hpwl.png)

![Legalised N=100 board layouts](results/fig_layout_n100.png)

### S1b: Quadratic-start equal-time comparison

S1b is exploratory, not pre-registered. It keeps the S1 boards and seeds, starts the gradient placer from the sparse quadratic solve, and gives SA the measured wall-clock of each gradient run. H1 keeps its verdict for the committed default start.

The table below is generated from `results/s1b_quadratic_equal_time.json`. It ran on `Darwin-arm64` with one CPU thread and final load averages `16.73`, `17.61`, and `15.46`.

| Util | N | Quadratic grad HPWL | SA HPWL | Gradient vs SA (95% CI) | Grad time (s) | SA overrun (max) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 50 | 1292.6 | 1241.6 | +4.1% ([-8.5, 17.7]%) | 0.346 | 0.0% |
| 0.35 | 100 | 2441.7 | 2468.1 | -1.1% ([-7.8, 5.3]%) | 0.530 | 0.0% |
| 0.35 | 200 | 5215.3 | 5191.9 | +0.5% ([-6.0, 8.0]%) | 0.627 | 0.2% |
| 0.35 | 400 | 11824.3 | 13829.4 | -14.5% ([-18.8, -10.8]%) | 1.073 | 0.0% |
| 0.35 | 800 | 27648.5 | 29656.7 | -6.8% ([-11.9, -2.4]%) | 2.206 | 0.0% |
| 0.35 | 1600 | 72310.3 | 58584.1 | +23.4% ([18.3, 29.3]%) | 12.266 | 0.0% |
| 0.60 | 50 | 1753.7 | 1455.2 | +20.5% ([8.5, 33.6]%) | 0.557 | 0.0% |
| 0.60 | 100 | 3161.3 | 2982.1 | +6.0% ([-3.9, 18.4]%) | 0.595 | 0.0% |
| 0.60 | 200 | 6154.4 | 6850.2 | -10.2% ([-16.7, -3.7]%) | 0.845 | 0.0% |
| 0.60 | 400 | 13637.9 | 17171.8 | -20.6% ([-29.2, -11.1]%) | 1.289 | 0.0% |
| 0.60 | 800 | 35754.8 | 37780.6 | -5.4% ([-30.0, 35.4]%) | 4.053 | 0.2% |
| 0.60 | 1600 | 105953.4 | 73744.4 | +43.7% ([14.8, 80.3]%) | 12.269 | 0.0% |

### S2: CPU vs GPU scaling

Measured on one `Linux-x86_64` host (`1` CPU thread vs NVIDIA Tesla T4 GPU, `u = 0.35`, `80` fixed iterations per run, `5` seeds, load average `1.26` to `1.62` in `results/s2_gpu_scaling.json`). The crossover is log-linearly interpolated between measured sizes `200` and `400`. Per-iteration timing includes an `.item()` host synchronisation at every step, so it is an implementation timing rather than raw GPU kernel throughput.

| N | CPU iter (ms) | GPU iter (ms) | Iter speedup (95% CI) | CPU total (s) | GPU total (s) | Total speedup (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 3.20 | 7.63 | 0.42x ([0.40, 0.44]x) | 0.258 | 0.614 | 0.42x ([0.40, 0.45]x) |
| 100 | 3.75 | 8.34 | 0.45x ([0.41, 0.49]x) | 0.306 | 0.674 | 0.45x ([0.42, 0.49]x) |
| 200 | 4.29 | 8.44 | 0.51x ([0.49, 0.54]x) | 0.356 | 0.687 | 0.52x ([0.49, 0.55]x) |
| 400 | 9.30 | 8.61 | 1.08x ([1.04, 1.15]x) | 0.788 | 0.732 | 1.07x ([1.03, 1.14]x) |
| 800 | 31.60 | 7.99 | 3.96x ([3.63, 4.43]x) | 2.703 | 0.799 | 3.38x ([3.11, 3.76]x) |
| 1600 | 85.93 | 9.12 | 9.42x ([8.25, 10.47]x) | 7.743 | 1.502 | 5.15x ([4.73, 5.62]x) |
| 3200 | 319.13 | 19.00 | 16.80x ([16.56, 17.00]x) | 29.051 | 4.965 | 5.85x ([5.44, 6.18]x) |
| 6400 | 1352.26 | 67.48 | 20.04x ([19.94, 20.14]x) | 125.335 | 22.681 | 5.53x ([5.41, 5.65]x) |

![CPU vs GPU scaling](results/fig_s2_scaling.png)

### S3: Schedule and start ablations

Measured on `Darwin-arm64` at $N = 400$ over seeds `1` to `5` with one CPU thread (`results/s3_ablations.json`; final load averages `10.65`, `15.18`, `14.99`).

| Util | Variant | Geometrically legal HPWL (mm) | vs default (95% CI) | Before legalisation overlap | Dec viol |
|---:|---|---:|---:|---:|---:|
| 0.35 | `annealed_ramped_centre` | 18241.5 | +0.0% (0.0%) | 0.0100 | 17.6 |
| 0.35 | `gamma_fixed_small` | 17747.1 | -2.7% ([-5.9, 1.2]%) | 0.0098 | 14.6 |
| 0.35 | `gamma_fixed_large` | 21116.1 | +15.8% ([10.5, 21.6]%) | 0.0102 | 15.8 |
| 0.35 | `lambda_fixed_low` | 32178.8 | +76.4% ([62.9, 88.0]%) | 1.0014 | 37.2 |
| 0.35 | `lambda_fixed_high` | 64034.1 | +251.0% ([234.5, 266.1]%) | 0.1568 | 30.8 |
| 0.35 | `init_random` | 17643.3 | -3.3% ([-8.0, 1.7]%) | 0.0032 | 13.8 |
| 0.35 | `init_quadratic` | 11824.3 | -35.2% ([-38.4, -31.8]%) | 0.0002 | 4.6 |
| 0.60 | `annealed_ramped_centre` | 25588.2 | +0.0% (0.0%) | 0.0522 | 29.6 |
| 0.60 | `gamma_fixed_small` | 23255.0 | -9.1% ([-14.2, -4.7]%) | 0.0433 | 25.4 |
| 0.60 | `gamma_fixed_large` | 26089.0 | +2.0% ([-4.0, 7.8]%) | 0.0494 | 28.4 |
| 0.60 | `lambda_fixed_low` | 38909.6 | +52.1% ([44.7, 63.0]%) | 1.3849 | 39.0 |
| 0.60 | `lambda_fixed_high` | 64409.1 | +151.7% ([127.9, 172.1]%) | 0.2690 | 35.8 |
| 0.60 | `init_random` | 19607.4 | -23.4% ([-28.4, -17.1]%) | 0.0226 | 28.2 |
| 0.60 | `init_quadratic` | 13638.0 | -46.7% ([-54.0, -38.6]%) | 0.0142 | 16.0 |

### S4: Constraint cost

Measured on `Darwin-arm64` at $N = 400$ over seeds `1` to `5` with one CPU thread (`results/s4_constraints.json`; final load averages `11.67`, `15.02`, `14.94`; `39.6` decoupling pairs per board on average). Post-legalisation keep-out overlap area is `0.00 mm^2` in every mode.

| Util | Penalties | Pre HPWL | Geometrically legal HPWL | vs none (95% CI) | Pre keep-out area (mm^2) | Pre legalisation dec viol / mean excess (mm) | Post legalisation dec viol / mean excess (mm) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.35 | `none` | 16519.4 | 17403.2 | +0.0% (0.0%) | 232.19 | 92.9% / 6.774 | 93.4% / 7.165 |
| 0.35 | `keepout_only` | 17640.8 | 17807.7 | +2.3% ([-1.5, 6.4]%) | 7.92 | 97.0% / 7.564 | 96.0% / 7.609 |
| 0.35 | `decoupling_only` | 16998.9 | 18197.3 | +4.6% ([1.6, 7.2]%) | 234.41 | 17.7% / 0.113 | 35.9% / 1.293 |
| 0.35 | `both` | 17463.7 | 18241.5 | +4.8% ([-0.5, 9.6]%) | 24.61 | 26.8% / 0.300 | 44.4% / 1.102 |
| 0.60 | `none` | 16485.9 | 21441.0 | +0.0% (0.0%) | 156.22 | 89.4% / 7.047 | 91.4% / 8.251 |
| 0.60 | `keepout_only` | 17641.5 | 21932.6 | +2.3% ([-6.3, 11.4]%) | 22.98 | 95.0% / 7.812 | 90.4% / 9.082 |
| 0.60 | `decoupling_only` | 17420.8 | 24542.0 | +14.5% ([11.8, 17.3]%) | 164.75 | 38.4% / 0.514 | 73.7% / 4.079 |
| 0.60 | `both` | 18279.0 | 25588.2 | +19.3% ([9.9, 29.4]%) | 49.67 | 41.4% / 0.613 | 74.8% / 4.529 |

### S5: Shuffled connectivity control

Measured on `Darwin-arm64` at $N = 400$ over seeds `1` to `5` with one CPU thread (`results/s5_structure.json`; final load averages `12.03`, `14.92`, `14.90`). Each board gets one degree-preserving connectivity shuffle and one random layout in each condition. The shuffle changes active-net structure while retaining the decoupling pairs, so it is a partial structural control.

For each condition, gain is $1 - \sum \mathrm{HPWL}_{\mathrm{placer}} / \sum \mathrm{HPWL}_{\mathrm{random}}$ over boards. The reported ratio is shuffled gain divided by structured gain, recomputed on every joint bootstrap resample of boards.

| Util | Structured gain vs random | Shuffled gain vs random | Shuffled / structured gain ratio (95% CI) |
|---:|---:|---:|---:|
| 0.35 | 80.4% ([79.5, 81.1]%) | 52.3% ([51.2, 53.3]%) | 0.651 ([0.636, 0.665]) |
| 0.60 | 64.4% ([60.4, 67.3]%) | 32.2% ([29.8, 34.1]%) | 0.500 ([0.464, 0.530]) |

## What is in the repo

- `src/diffplace/board.py`: board geometry, CSR active-net packing (ignoring nets above 50 pins), exact HPWL, hard legality checks, and JSON serialisation.
- `src/diffplace/generator.py`: deterministic mixed-footprint board generator (`make_board`) with functional blocks, perimeter connectors, mounting holes, keep-outs, decoupling pairs, and degree-preserving netlist shuffling (`shuffle_connectivity`).
- `src/diffplace/wirelength.py`: smooth weighted-average wirelength implemented with `scatter_reduce_` and `index_add_` without Python net loops.
- `src/diffplace/objectives.py`: upper-triangular chunked overlap penalty and exact inflated overlap area, board margin penalty, keep-out penalty, and decoupling distance penalty.
- `src/diffplace/legaliser_py.py` and `cpp/diffplace_core.cpp`: largest-first spatial grid-hash spiral legaliser with quadrant macro fallback in pure Python and C++17 (`ctypes` wrapper in `src/diffplace/_cpp.py`), plus single-threaded C++17 simulated annealing (`src/diffplace/sa.py`).
- `src/diffplace/baselines.py` and `src/diffplace/placer.py`: sparse clique-model quadratic placement, random legalised placement, and the PyTorch Adam gradient placer.
- `src/diffplace/stats.py` and `src/diffplace/studies.py`: paired sum-ratio bootstrap intervals and runners for SA validation tuning and studies S1 to S5.
- `scripts/`: `tune_sa.py`, `run_studies.py`, `gpu_phase.sh`, `plot_figures.py`, `report.py`, and `mutants.py` (`34` hand-made code faults evaluated offline in `results/mutants.txt`: clean control passed, `34` caught, `0` survived, `0` errors; failure nodes and output are in `results/mutants_failures.log`).
- `tests/`: `53` unit, property, C++/Python parity, and schema tests executed in CI (`make CXX=g++`, `ruff check .`, `ruff format --check .`, `pytest -q` on Python 3.11 and 3.12; `mutants.py` is an offline check and does not run in CI).

## Reproduce

Build the C++17 shared library and run the unit test suite on CPU:

```bash
make
pip install -e ".[dev]"
pytest -q
```

New runs default to `results/runs/<os>-<arch>` and do not overwrite the tracked headline files. The CPU command uses the tracked tuned SA parameters when it runs S1 or S1b:

```bash
OMP_NUM_THREADS=1 python3 scripts/run_studies.py --only cpu_ablations
OMP_NUM_THREADS=1 python3 scripts/run_studies.py --only s1b
python3 scripts/mutants.py
```

`scripts/gpu_phase.sh` writes S2 and S1 to the ignored `results/linux_gpu` directory. `scripts/report.py` and `scripts/plot_figures.py` read the tracked `results/` by default; point `--results-dir` at another machine directory to inspect a new run.

```bash
bash scripts/gpu_phase.sh
python3 scripts/plot_figures.py --results-dir results/linux_gpu
python3 scripts/report.py --results-dir results/linux_gpu
```

The headline SA tuning in `results/sa_tuning.json` ran on a `Linux-x86_64` VM CPU at final load averages `1.26`, `0.85`, and `0.46`. The annealer rescales its cooling over elapsed and remaining budget, so `r_cool=2e-4` is a final-to-initial temperature ratio rather than a machine-specific move interval. New layout snapshots store full float precision; the committed `results/layout_n100.json` remains the original four-decimal S1 artifact and is not a fixed-movement round-trip file.

## Method notes

A board is a rectangle $[0, W] \times [0, H]$ in mm containing $N$ axis-aligned rectangular components $(w_i, h_i)$ with fixed orientation and centres $(x_i, y_i)$. Component $i$ carries 2 to 40 pins at fixed offsets $(dx_{i,p}, dy_{i,p})$ inside its footprint. Every net connects at least 2 pins on distinct components; nets with more than 50 pins represent global power or ground rails and are excluded from wirelength evaluation by all methods. For active nets $E$, half-perimeter wirelength is

$$\text{HPWL}(x, y) = \sum_{e \in E} \left( \max_{p \in e} x_p - \min_{p \in e} x_p + \max_{p \in e} y_p - \min_{p \in e} y_p \right)$$

where $x_p = x_{i(p)} + dx_p$ and $y_p = y_{i(p)} + dy_p$.

Hard constraints require zero pairwise overlap after inflating each component by half the clearance $c = 0.2\text{ mm}$ per side, containment inside board edge margins ($0.5\text{ mm}$), zero overlap with rectangular keep-out zones, and zero motion of fixed connectors and mounting holes. The native legaliser rejects exact boundary contact with a keep-out, while the area-based verifier accepts zero-area contact. Decoupling rules specify pairs `(capacitor, IC pin)` with maximum Euclidean distance $d_{\max} = 3.0\text{ mm}$; both the gradient placer and SA treat excess distance above $d_{\max}$ as a soft penalty during search, and final violation counts are checked on legalised outputs.

The gradient placer approximates each net span along $x$ (and analogously $y$) with the max-shifted weighted-average wirelength. With $a_p^+ = \exp((x_p - x_{e,\max})/\gamma)$ and $a_p^- = \exp((x_{e,\min} - x_p)/\gamma)$, the smooth span is:

$$\text{WA}_x(e; \gamma) = (x_{e,\max} - x_{e,\min}) + \frac{\sum_{p \in e} (x_p - x_{e,\max}) a_p^+}{\sum_{p \in e} a_p^+} - \frac{\sum_{p \in e} (x_p - x_{e,\min}) a_p^-}{\sum_{p \in e} a_p^-}.$$

Here $x_{e,\max}$ and $x_{e,\min}$ are detached net extrema so float32 exponentials stay bounded under large coordinate shifts. Adam updates movable coordinates under cosine step-size decay while $\gamma$ anneals geometrically from $0.1 \min(W, H)$ to $0.005 \min(W, H)$ and penalty weight $\lambda$ grows geometrically whenever the inflated overlap ratio exceeds $10^{-3}$. After termination, components are legalised largest-area-first onto the nearest collision-free spiral grid point using a C++17 spatial hash.

For the gradient placer, overlap and keep-out intersection products are divided by half the sum of the two minimum footprint dimensions. The boundary penalty has weight 2 inside the ramped $\lambda$ term. Decoupling uses $\sum (e + 0.5e^2)$ over excess distances $e$ with weight clipped to $[2.5, 25]$ from $\lambda$. The reported overlap ratio is recomputed on the coordinates after the final Adam step and before legalisation.

The SA baseline runs in single-threaded C++17 starting from a legalised uniform random layout. Each move shifts one component with step proportional to temperature or swaps two movable components within 25% footprint tolerance, rejecting collisions in $O(1)$ via the spatial hash. Accepted moves update HPWL incrementally over incident active nets; $T_0$ is set from random feasible moves, the wall-clock deadline is checked before the first 1000-move block and at each block boundary, and the best geometrically legal state is returned. The tuned SA decoupling term is $4\sum e$, so it has a different scale from the gradient penalty.

## Limits

- All boards are synthetic 2D single-sided instances; no real open-hardware PCB netlists are evaluated.
- Component orientations are fixed, so 90-degree and 180-degree package rotations are not explored by any method.
- Wirelength uses half-perimeter bounding boxes without routing congestion, layer assignment, or via costs.
- Pairwise overlap evaluation scales as $O(N^2)$ per iteration in chunks rather than $O(N \log N)$ electrostatic FFT density.
- Five instances per cell leave wide bootstrap intervals on effects smaller than about 2%. S1 ran on a loaded Mac. Raw per-seed paired timings are not available in the older committed S2 file.

## License

Apache License 2.0. See `LICENSE`.
