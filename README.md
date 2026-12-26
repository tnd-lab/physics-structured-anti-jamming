# Physics-structured learning against a reactive jammer

Code for the paper "Physics-Structured Learning Against a Reactive Jammer in
Mobile Multi-Pair MIMO Networks," under review at the *IEEE Transactions on
Information Forensics and Security* (TIFS), from TND Lab.

**Authors:** Yosefine Triwidyastuti<sup>1</sup>, Tri Nhu Do<sup>1</sup>,
François Leduc-Primeau<sup>1</sup>, and Georges Kaddoum<sup>2</sup>

<sup>1</sup> Department of Electrical Engineering, Polytechnique Montréal,
Montreal, QC, Canada  
<sup>2</sup> Department of Electrical Engineering, École de technologie
supérieure (ÉTS), Université du Québec, Montreal, QC, Canada

A Hub assigns orthogonal frequency bands to several mobile transmitter-receiver
pairs. A reactive jammer overhears the transmissions, picks the pair it hears
loudest, and jams that pair's band. The Hub knows the legitimate channels but
not the jammer's channels or whether the jammer is currently on.

The sum rate splits into a term the Hub can compute (the unjammed rates) and a
hidden term (the damage on the attacked pair). This repository contains:

- the **legitimate-rate map**: the allocation that maximizes the known term,
  solved as an assignment problem with no training;
- the **physics-structured PPO actor**, which keeps the known term and learns
  only the hidden damage term;
- seven **unstructured learners** for comparison (categorical, embedding and
  factored PPO, discrete SAC, DDQN, auxiliary DDQN, and an LSTM-based
  two-network DDQN);
- the **references**: a fixed allocation, exhaustive search with full channel
  knowledge, and two partial-knowledge allocations that split the loss of the
  rate map into its causes;
- the **closed-form ergodic-capacity analysis** and its Monte Carlo checks.

No trained weights and no stored results are included. Every number and figure
is produced by running the code.

## Setup

```bash
git clone https://github.com/tnd-lab/physics-structured-anti-jamming.git
cd physics-structured-anti-jamming
conda create -n jamming python=3.11 numpy scipy matplotlib mpmath
conda activate jamming
pip install torch          # pick the CUDA build for your GPU from pytorch.org
```

`requirements.txt` lists the versions the code was developed with. If a
`latex` command is on the PATH, figure text is rendered with LaTeX; otherwise
Matplotlib's own text rendering is used and the figures look slightly
different. No path setup is needed: the scripts find `config/`, `results/` and
`figures/` relative to their own location.

## Quick check

```bash
python run_all.py --only selfcheck --device cpu
```

This runs about seventy assertions in a few seconds: the closed forms against
numerical integration, the ordering of the bounds, the optimality of the rate
map while the jammer is off, and the MIMO rate expressions. Nothing is
written except a log line.

## Full run

```bash
python run_all.py --jobs 8        # everything; uses CUDA when available
python run_all.py --only ppo      # one stage
python run_all.py --from plots    # that stage and the ones after it
python run_all.py --device cpu    # force CPU
```

A full run with `--jobs 8` took about two hours on a 24-core workstation with
a 24 GB GPU and used about 3.5 GB of GPU memory. Raw outputs go to `results/`,
figures to `figures/` (PDF and 300-dpi PNG), and the console log to
`results/run_log.txt`. After one full run, `python code/replot.py` redraws
every figure from the saved results without training.

| Stage | What it does |
|---|---|
| `selfcheck` | Assertions on the analysis, the references, and the learners. |
| `ppo` | Trains the physics, categorical and embedding PPO actors on ten seeds. |
| `baselines` | Trains DDQN, auxiliary DDQN, discrete SAC and factored PPO on ten seeds. |
| `coherence` | Repeats the training for coherence blocks of 5 to 500 steps. |
| `regimes` | Trains at higher jammer powers and with two and three jammed bands. |
| `holdout` | Trains on eight seeds and scores the frozen policies on ten unseen seeds. |
| `control` | Categorical PPO with twenty times the updates. |
| `plots` | Learning-free sweeps over 100 seeds, summaries, analysis figures. |
| `mimo` | Antenna arrays from 1x1 to 64x64 with SVD precoding and MMSE reception. |
| `tifs` | Training curves with the loss of every update, numerical verification of every analytical statement, and the paper-style figures. |
| `check` | Reports how many figures were drawn. |

## Example output

These images come from one run of the pipeline. Your run will give the same
picture with slightly different numbers (see "Reproducibility").

Node and jammer trajectories of one seed:

![Trajectories](docs/example_geometry.png)

Sum-rate loss of every allocator against full channel knowledge, with the
jammer off and on:

![Loss of every allocator](docs/example_policies.png)

The same loss on trajectories that no training run has seen, as the training
budget grows:

![Unseen trajectories](docs/example_unseen_trajectories.png)

The same loss as the fading coherence time changes:

![Coherence time](docs/example_coherence.png)

## Things to try

- Another seed: `python code/train_ppo.py --seed 14` (writes to
  `results/seeds/seed14/`).
- Another scenario: edit `config/paper.json` (jammer power, number of pairs or
  bands, speeds, steps per coherence block, jammer activity), then
  `python run_all.py`.
- More training for one learner:
  `python code/train_ppo.py --mode categorical --passes 20 --out results/my_test`.

## Code map

Model and analysis

- `shared_config.py` loads `config/paper.json`; path loss and noise helpers.
- `mobility.py` draws the group (reference-point group mobility) and jammer
  (random waypoint) trajectories.
- `network_topology.py` builds positions and shadowing per epoch, Nakagami
  channels per block, the Markov activity of the jammer, and the per-block
  environment `NetworkEnv`.
- `ec_theory.py` holds the closed forms; `ec_validation.py` evaluates them.
- `references.py` gives the learning-free allocations: the rate map, the
  fixed allocation, exhaustive search with full knowledge, the bounds on the
  loss of the rate map, and the two partial-knowledge allocations.
- `regime_sweep.py` sweeps jammer power, jammed bands, spare bands and the
  channel-estimation error over 100 seeds.

Learning

- `ppo.py` is the block loop (a frozen greedy pass, then a training pass);
  `policy.py`, `physics.py` and `belief.py` are the actor and critic, the
  physics formula that turns the actor outputs into allocation scores, and the
  filter for the jammer's activity.
- `baseline_loop.py` runs `baseline_sac.py`, `baseline_factored.py` and
  `baseline_auxddqn.py` in the same block order; `replay.py` is their buffer.
- `manuscript_agents.py` is the LSTM-based two-network DDQN.
- `coherence_sweep.py`, `learning_regimes.py` and `holdout.py` rerun the
  learners at other coherence times, under stronger jamming, and on unseen
  trajectories. `compare_policies.py` scores every allocator on every seed.

Antenna arrays

- `mimo_link.py` is one pair: SVD precoder, matched-filter and MMSE rates.
- `mimo_simulate.py`, `mimo_env.py`, `mimo_policy.py` and `train_mimo.py` run
  and train on arrays of every size.

Figures and checks

- `plotting.py` sets the figure style; `plot_tifs.py`, `plot_figures.py` and
  `plot_geometry.py` draw from saved results only.
- `verify_statements.py` checks every lemma, theorem, proposition and
  corollary numerically. `complexity_table.py` prints the operation counts.

## Reproducibility

Seeds are fixed, so the channels, trajectories and jammer activity are the
same on every machine, and so are all learning-free results. Trained results
are reproducible statistically but not digit for digit, because GPU training
is not bit-identical across hardware and library versions.

The default seed (13) replays the two trajectory files in `code/` (`data_pos_*.csv`);
every other seed draws its own trajectories.

## Troubleshooting

- "OMP: Error #15 ... libiomp5md.dll already initialized" on Windows means two
  OpenMP runtimes are loaded, usually because NumPy and PyTorch come from
  different channels. Install both with pip, or both with conda, in a fresh
  environment.

## License

GNU General Public License v3.0. See `LICENSE`.
