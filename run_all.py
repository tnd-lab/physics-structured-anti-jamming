"""Retrain every agent and redraw every manuscript figure.

    python run_all.py --jobs 4        # everything; CUDA when available
    python run_all.py --only plots    # one stage (see ``stages``)
    python run_all.py --from plots    # that stage and the ones after it
    python run_all.py --device cpu

``--jobs N`` runs up to N training processes at once where a stage allows it
(the extra seeds, the coherence and regime points, the held-out runs, and the
MIMO arrays). Raw
outputs go to ``results/``, figures to ``figures/``, and the console log to
``results/run_log.txt``. The last stage checks that every figure the
manuscripts include exists.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
# The submitted paper and its supplement, then the earlier long version, whose
# figures the plots stage still draws.
MANUSCRIPTS = ("manuscript_tifs.tex", "supplement_tifs.tex", "backup/manuscript_v8.tex")
LAMBDAS = (5, 10, 25, 50, 100, 500)
REGIME_POINTS = ("30,1", "40,1", "50,1", "60,1", "30,2", "30,3")
HOLDOUT_LEARNERS = ("physics", "categorical", "ddqn", "atrtr")
HOLDOUT_REPEATS = 3
CURVE_LEARNERS = ("physics", "embedding", "categorical", "sac", "factored", "auxddqn", "ddqn", "atrtr")


def stages(device, jobs, extra_seeds, paper_seed):
    """Stage name -> list of batches. The commands of one batch may run together."""
    dev = ["--device", device]
    seeds = [str(seed) for seed in extra_seeds]
    every = [str(paper_seed)] + seeds
    return {
        "selfcheck": [[["selfcheck_ppo.py"]], [["selfcheck_baselines.py"]], [["selfcheck_mimo.py"]]],
        # Paper profile, every seed: PPO modes and the baselines (DDQN among them).
        "ppo": [[["train_ppo.py", "--seed", seed, "--mode", mode, *dev]
                 for seed in every for mode in ("physics", "categorical", "embedding")]],
        "baselines": [[["train_baselines.py", "--seed", seed, "--method", method, *dev]
                       for seed in every for method in ("ddqn", "sac", "factored", "auxddqn")]],
        # Fading coherence sweep (AT--RTR at every point, the others off the paper profile).
        "coherence": [[["coherence_sweep.py", "--lambdas", str(lam), "--seed", seed, *dev]
                       for seed in every for lam in LAMBDAS]],
        # Strong and multi-band jamming: physics and categorical PPO.
        "regimes": [[["learning_regimes.py", "--point", point, "--seed", seed, *dev]
                     for seed in every for point in REGIME_POINTS]],
        # Held-out test: train on eight seeds, score frozen weights on ten unseen ones.
        "holdout": [[["holdout.py", "--learner", learner, "--repeat", str(repeat), *dev]
                     for learner in HOLDOUT_LEARNERS for repeat in range(HOLDOUT_REPEATS)]],
        # Control: categorical PPO with twenty times the updates.
        "control": [[["train_ppo.py", "--mode", "categorical", "--passes", "20",
                      "--out", str(RESULTS / "long_categorical"), *dev]]],
        # Learning-free: regime sweep, summaries, analysis validation and figures.
        "plots": [[["regime_sweep.py", "--workers", str(max(1, jobs))]],
                  [["compare_policies.py"]], [["coherence_sweep.py", "--collect"]],
                  [["learning_regimes.py", "--collect"]], [["holdout.py", "--collect"]],
                  [["figure_data.py"]],
                  [["plot_figures.py"]], [["plot_geometry.py"]], [["complexity_table.py"]]],
        "mimo": [
            [["mimo_simulate.py"]],
            [["train_mimo.py", "--shard", f"{index}/{jobs}", *dev] for index in range(jobs)],
            [["train_mimo.py", "--collect-only"]],
        ],
        # TIFS version: one logging run at a time on the paper seed, the numerical
        # verification of the statements, and the figures of both TIFS documents.
        "tifs": [*[[["training_curves.py", "--learner", learner, *dev]] for learner in CURVE_LEARNERS],
                 [["training_curves.py", "--check"]], [["verify_statements.py"]], [["plot_tifs.py"]]],
    }


def included_figures():
    """Figure files named by \\includegraphics in the manuscripts found in this folder."""
    present = [ROOT / name for name in MANUSCRIPTS if (ROOT / name).is_file()]
    text = "".join(path.read_text(encoding="utf-8") for path in present)
    return sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)))


def check_figures():
    wanted = included_figures()
    if not wanted:
        drawn = sorted(p.name for p in FIGURES.iterdir() if p.suffix == ".pdf")
        print(f"[run_all] no manuscript in this folder; figures drawn: {len(drawn)}")
        return
    missing = [name for name in wanted if not (FIGURES / name).is_file()]
    extra = sorted(p.name for p in FIGURES.iterdir()
                   if p.suffix in (".png", ".pdf") and p.name not in wanted)
    print(f"[run_all] manuscript figures: {len(wanted)}, missing: {missing or 'none'}")
    if extra:
        print(f"[run_all] in figures/ but not in a manuscript: {extra}")
    if missing:
        raise SystemExit(1)


def run_batch(batch, jobs, env, emit):
    """Run the commands of ``batch``, at most ``jobs`` at a time. Returns the worst exit code."""
    queue = list(batch)
    codes = []
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                command = queue.pop(0)
            process = subprocess.Popen(
                [sys.executable, "-u", "-B", str(CODE / command[0]), *command[1:]],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env)
            for line in process.stdout:
                emit(line.rstrip("\n"))
            code = process.wait()
            if code:
                emit(f"[run_all] exit {code}: {' '.join(command)}")
            with lock:
                codes.append(code)

    threads = [threading.Thread(target=worker) for _ in range(max(1, min(jobs, len(batch))))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return max(codes, default=0)


def main():
    names = list(stages("cpu", 1, [], 0)) + ["check"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="cuda or cpu; default picks CUDA when available")
    parser.add_argument("--jobs", type=int, default=1, help="parallel training processes")
    parser.add_argument("--extra-seeds", type=int, default=9,
                        help="seeds trained in addition to the paper seed")
    parser.add_argument("--only", choices=names, default=None)
    parser.add_argument("--from", dest="start", choices=names, default=None)
    args = parser.parse_args()

    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = names
    if args.only:
        selected = [args.only]
    elif args.start:
        selected = names[names.index(args.start):]

    sys.path.insert(0, str(CODE))
    from shared_config import load_config
    paper_seed = load_config("paper")["seed"]
    plan = stages(device, max(1, args.jobs), [paper_seed + 1 + i for i in range(args.extra_seeds)], paper_seed)

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    # The scripts print Greek letters; keep the pipes and the console in UTF-8.
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if args.jobs > 1:
        # Many small processes: keep each one from claiming every core.
        env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with (RESULTS / "run_log.txt").open("a", encoding="utf-8") as log:
        lock = threading.Lock()

        def emit(line):
            with lock:
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()

        emit(f"[run_all] START {time.strftime('%Y-%m-%d %H:%M:%S')} device={device} jobs={args.jobs} "
             f"python={sys.executable} stages={','.join(selected)}")
        for name, batches in plan.items():
            if name not in selected:
                continue
            started = time.time()
            emit(f"[run_all] STAGE {name}")
            for batch in batches:
                if batch and run_batch(batch, max(1, args.jobs), env, emit) != 0:
                    emit(f"[run_all] FAILED stage={name} scripts={sorted({command[0] for command in batch})}")
                    raise SystemExit(1)
            emit(f"[run_all] STAGE_END {name} {time.time() - started:.0f}s")
        emit(f"[run_all] DONE {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if "check" in selected:
        check_figures()


if __name__ == "__main__":
    main()
