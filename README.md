# diffplace-lab

When does gradient-based placement with smooth wirelength and an overlap penalty beat a tuned simulated annealer at equal wall-clock time on mixed-size circuit boards (keep-out zones, fixed connectors, decoupling proximity rules), and from which component count does a GPU pay?

## Hypotheses

Committed before running the benchmark studies. Every threshold below is fixed in advance and tested over 5 seeded board instances per cell using 10,000-resample paired sum-ratio 95% bootstrap intervals.

1. H1: For $N \ge 400$, the gradient placer followed by legalisation reaches a legal half-perimeter wirelength (HPWL) at least 5% lower than simulated annealing (SA) at equal wall-clock time on one CPU thread, with the paired 95% interval excluding 0%.
2. H2: For $N \le 100$, SA at equal wall-clock time is not worse than the gradient placer (SA legal HPWL is less than or equal to the gradient placer, or the paired 95% interval includes 0%).
3. H3: Legalisation raises the gradient placer HPWL by at most 5% at board utilisation 0.35 and by more than 5% at board utilisation 0.60.
4. H4: Gradient iteration time on the GPU is at least 5 times lower than on one CPU thread at $N = 1600$ and not lower at $N = 50$.
5. H5: At $N = 400$, fixing the wirelength smoothing parameter $\gamma$ to its final small value ($0.005 \min(W, H)$) ends with a legal HPWL at least 3% higher than geometric $\gamma$ annealing.
6. H6: At $N = 400$, when active nets are re-wired at random while preserving net degrees and per-component pin counts, the relative HPWL reduction of the gradient placer over random legalised placement is at most half of its reduction on structured boards.

## Results

Study runs (`results/*.json`) and plots will be added in subsequent commits once SA validation tuning and studies S1 to S5 finish.

## What is in the repo

- `src/diffplace/board.py`: board geometry, CSR active-net packing (ignoring nets above 50 pins), exact HPWL, hard legality checks, and JSON serialisation.
- `src/diffplace/generator.py`: deterministic mixed-footprint board generator (`make_board`) with functional blocks, perimeter connectors, mounting holes, keep-outs, decoupling pairs, and degree-preserving netlist shuffling (`shuffle_connectivity`).
- `src/diffplace/wirelength.py`: smooth weighted-average wirelength implemented with `scatter_reduce_` and `index_add_` without Python net loops.
- `src/diffplace/objectives.py`: upper-triangular chunked overlap penalty and exact inflated overlap area, board margin penalty, keep-out penalty, and decoupling distance penalty.
- `src/diffplace/legaliser_py.py` and `cpp/diffplace_core.cpp`: largest-first spatial grid-hash spiral legaliser in pure Python and C++17 (`ctypes` wrapper in `src/diffplace/_cpp.py`), plus single-threaded C++17 simulated annealing (`src/diffplace/sa.py`).
- `src/diffplace/baselines.py` and `src/diffplace/placer.py`: sparse clique-model quadratic placement, random legalised placement, and the PyTorch Adam gradient placer.
- `src/diffplace/stats.py` and `src/diffplace/studies.py`: paired sum-ratio bootstrap intervals and runners for SA validation tuning and studies S1 to S5.
- `scripts/`: `tune_sa.py`, `run_studies.py`, `gpu_phase.sh`, `plot_figures.py`, and `report.py`.

## Reproduce

Build the C++17 shared library and run the unit test suite on CPU:

```bash
make
pip install -e ".[dev]"
pytest -q
```

Tune SA on disjoint validation seeds (`101, 102, 103`) and run the single-thread CPU studies at $N = 400$:

```bash
OMP_NUM_THREADS=1 python3 scripts/tune_sa.py
OMP_NUM_THREADS=1 python3 scripts/run_studies.py --only cpu_ablations
```

On a machine with a CUDA GPU, run the scaling benchmark S2 and full equal-time study S1, then render figures and Markdown tables:

```bash
bash scripts/gpu_phase.sh
python3 scripts/plot_figures.py
python3 scripts/report.py
```

## Method notes

A board is a rectangle $[0, W] \times [0, H]$ in mm containing $N$ axis-aligned rectangular components $(w_i, h_i)$ with fixed orientation and centres $(x_i, y_i)$. Component $i$ carries 2 to 40 pins at fixed offsets $(dx_{i,p}, dy_{i,p})$ inside its footprint. Every net connects at least 2 pins on distinct components; nets with more than 50 pins represent global power or ground rails and are excluded from wirelength evaluation by all methods. For active nets $E$, half-perimeter wirelength is

$$\text{HPWL}(x, y) = \sum_{e \in E} \left( \max_{p \in e} x_p - \min_{p \in e} x_p + \max_{p \in e} y_p - \min_{p \in e} y_p \right)$$

where $x_p = x_{i(p)} + dx_p$ and $y_p = y_{i(p)} + dy_p$.

Hard constraints require zero pairwise overlap after inflating each component by half the clearance $c = 0.2\text{ mm}$ per side, containment inside board edge margins ($0.5\text{ mm}$), zero overlap with rectangular keep-out zones, and zero motion of fixed connectors and mounting holes. Decoupling rules specify pairs `(capacitor, IC pin)` with maximum Euclidean distance $d_{\max} = 3.0\text{ mm}$; both the gradient placer and SA treat excess distance above $d_{\max}$ as a soft penalty during search, and final violation counts are checked on legalised outputs.

The gradient placer approximates each net span along $x$ (and analogously $y$) with the max-shifted weighted-average wirelength. With $a_p^+ = \exp((x_p - x_{e,\max})/\gamma)$ and $a_p^- = \exp((x_{e,\min} - x_p)/\gamma)$, the smooth span is:

$$\text{WA}_x(e; \gamma) = (x_{e,\max} - x_{e,\min}) + \frac{\sum_{p \in e} (x_p - x_{e,\max}) a_p^+}{\sum_{p \in e} a_p^+} - \frac{\sum_{p \in e} (x_p - x_{e,\min}) a_p^-}{\sum_{p \in e} a_p^-}.$$

Here $x_{e,\max}$ and $x_{e,\min}$ are detached net extrema so float32 exponentials stay bounded under large coordinate shifts. Adam updates movable coordinates under cosine step-size decay while $\gamma$ anneals geometrically from $0.1 \min(W, H)$ to $0.005 \min(W, H)$ and penalty weight $\lambda$ grows geometrically whenever the inflated overlap ratio exceeds $10^{-3}$. After termination, components are legalised largest-area-first onto the nearest collision-free spiral grid point using a C++17 spatial hash.

The SA baseline runs in single-threaded C++17 starting from a legalised uniform random layout. Each move shifts one component with step proportional to temperature or swaps two movable components within 25% footprint tolerance, rejecting collisions in $O(1)$ via the spatial hash. Accepted moves update HPWL incrementally over incident active nets; $T_0$ is set from random feasible moves, the wall-clock budget is checked every 1000 moves, and the best legal state is returned.

## Limits

- All boards are synthetic 2D single-sided instances; no real open-hardware PCB netlists are evaluated.
- Component orientations are fixed, so 90-degree and 180-degree package rotations are not explored by any method.
- Wirelength uses half-perimeter bounding boxes without routing congestion, layer assignment, or via costs.
- Pairwise overlap evaluation scales as $O(N^2)$ per iteration in chunks rather than $O(N \log N)$ electrostatic FFT density.
- Five seeds per cell leave wide bootstrap intervals on effects smaller than about 2%.

## License

Apache License 2.0. See `LICENSE`.
