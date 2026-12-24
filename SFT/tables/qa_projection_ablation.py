#!/usr/bin/env python
"""Paper table qa_projection.tex (adxtab:topk-vs-projection): exact projection vs. top-k selection on two question-answering settings.

The paper's curated updates select by top-k on the first-order alignment scores. The theory's update is the exact Euclidean
projection of Eq. 2, argmin_{|S|=k} ||g_S - g*||^2, which also weighs the redundancy term ||g_S||^2. With n = 8, k = 4 it is solved
exactly by enumerating the 70 subsets (selection_mode: projection, drpt.utils.exact_projection_selection). This script compares,
on Llama-3.2-1B LoRA with exact GIP scores, 5 seeds:

    Full-Training            FullTraining-LoRA              (SFT/runs)
    Global, top-k            GlobalSubset-LoRA-gip          (SFT/runs, the paper's exact-GIP arm)
    Global, projection       GlobalSubset-LoRA-proj         (SFT/runs_projection)
    Layer-Wise, top-k        LayerWiseSubset-LoRA-gip       (SFT/runs)
    Layer-Wise, projection   LayerWiseSubset-LoRA-proj      (SFT/runs_projection)

Experiments run on : one node with 4x A40 (one GPU per run)
Launcher           : SFT/train/qa_matrix_task.sh <setting> <yaml> <seed> over SFT/train/manifests/qa_projection.txt (the -proj arms,
                     run dirs moved to SFT/runs_projection so the QA scanner of qa_downstream.py ignores them)
Results read from  : <results root>/SFT/runs{,_projection}/<pool>_<target>-Llama-3.2-1B-<yaml>-p<pct>-lr1.00e-04-b8-v16-s<seed>/
                     {<target>_results.json, evaluation_results.json} (qa_downstream.read_run)
Seeds / statistics : 2, 22, 42, 62, 82; downstream metric (F1, %) and final evaluation perplexity on the 500 held-out rows at the final
                     checkpoint, and the trainer's train_wall_time; mean +- SE over seeds (population std / sqrt n, tables.common.mean_se);
                     best F1 / lowest perplexity per column bold (ties at the displayed precision all bold). The markdown report adds the
                     paired per-seed difference projection - top-k (same seed = same data order and target draws).
Usage              : python SFT/tables/qa_projection_ablation.py [--results-root DIR] [--paper-root DIR] [--venues ICLR] [--check|--stdout]
                     (also writes the markdown report SFT/tables/data/qa_projection.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "SFT" / "tables"))

import argparse  # noqa: E402

from tables.common import add_common_args, emit, fmt_cell, mean_se, results_root  # noqa: E402
from qa_downstream import lowest_mask, read_run  # noqa: E402
from tables.common import best_mask  # noqa: E402

RUNS, RUNS_PROJ = "SFT/runs", "SFT/runs_projection"   # relative to the results root
SEEDS = [2, 22, 42, 62, 82]
SETTINGS = {  # config dir -> (run-dir prefix, percentage, display name), in the paper's order
    "less_tydiqa": ("less_tydiqa", "0.005", "less-mix / tydiqa"),
    "triviaqa_nq": ("triviaqa_nq_open", "0.05", "triviaqa / nq_open"),
}
SETTING_TEX = {"less_tydiqa": r"\texttt{less-mix}/\texttt{tydiqa}", "triviaqa_nq": r"\texttt{triviaqa}/\texttt{nq\_open}"}
ARM_TEX = {"FullTraining-LoRA": "Full-Training", "GlobalSubset-LoRA-gip": r"Global Subset, top-\(k\)",
           "GlobalSubset-LoRA-proj": "Global Subset, exact projection", "LayerWiseSubset-LoRA-gip": r"Layer-Wise Subset, top-\(k\)",
           "LayerWiseSubset-LoRA-proj": "Layer-Wise Subset, exact projection"}
ARMS = [  # (display, yaml, runs root)
    ("Full-Training", "FullTraining-LoRA", RUNS),
    ("Global, top-k", "GlobalSubset-LoRA-gip", RUNS),
    ("Global, exact projection", "GlobalSubset-LoRA-proj", RUNS_PROJ),
    ("Layer-Wise, top-k", "LayerWiseSubset-LoRA-gip", RUNS),
    ("Layer-Wise, exact projection", "LayerWiseSubset-LoRA-proj", RUNS_PROJ),
]
PAIRS = [("Global", "GlobalSubset-LoRA-gip", "GlobalSubset-LoRA-proj"),
         ("Layer-Wise", "LayerWiseSubset-LoRA-gip", "LayerWiseSubset-LoRA-proj")]


def runs_of(setting: str, yaml_name: str, root: Path) -> dict:
    prefix, pct, _ = SETTINGS[setting]
    out = {}
    for s in SEEDS:
        d = Path(root) / f"{prefix}-Llama-3.2-1B-{yaml_name}-p{pct}-lr1.00e-04-b8-v16-s{s}"
        r = read_run(d, setting) if d.is_dir() else None
        if r is not None:
            out[s] = r
    return out


def fmt(ms, prec=1):
    if ms is None:
        return "--"
    m, se, n = ms
    return f"{m:.{prec}f} ± {se:.{prec}f}" + ("" if n == len(SEEDS) else f" (n={n})")


def collect(root: Path) -> dict:
    """{setting: {yaml: {seed: run row}}} for every arm."""
    return {setting: {yml: runs_of(setting, yml, root / sub) for _, yml, sub in ARMS} for setting in SETTINGS}


def markdown(res: dict) -> str:
    lines = ["# Exact projection vs. top-k (Llama-3.2-1B, LoRA, exact GIP scores, n = 8, k = 4, m = 1)", ""]
    for setting, (_, _, name) in SETTINGS.items():
        lines += [f"## {name}", "", "| Arm | F1 (%) | Final held-out ppl | Train wall time (min) |", "| :-- | :-: | :-: | :-: |"]
        for disp, yml, _ in ARMS:
            rr = res[setting][yml]
            f1 = mean_se({s: r["metric"] for s, r in rr.items()})
            ppl = mean_se({s: r["final_eval_ppl"] for s, r in rr.items()})
            wall = mean_se({s: r["train_wall_s"] / 60 for s, r in rr.items() if r["train_wall_s"]})
            lines.append(f"| {disp} | {fmt(f1)} | {fmt(ppl, 2)} | {fmt(wall, 2)} |")
        lines += ["", "Paired difference, exact projection - top-k (same seeds):", ""]
        for disp, topk, proj in PAIRS:
            a, b = res[setting][topk], res[setting][proj]
            common = sorted(set(a) & set(b))
            if not common:
                lines.append(f"- {disp}: no paired seeds yet")
                continue
            d_f1 = mean_se([b[s]["metric"] - a[s]["metric"] for s in common])
            d_ppl = mean_se([b[s]["final_eval_ppl"] - a[s]["final_eval_ppl"] for s in common
                             if b[s]["final_eval_ppl"] is not None and a[s]["final_eval_ppl"] is not None])
            lines.append(f"- {disp}: ΔF1 {fmt(d_f1)}, Δppl {fmt(d_ppl, 2)} over seeds {common}")
        lines.append("")
    return "\n".join(lines)


def latex(res: dict) -> str:
    """Rows = the five arms (rules between Full-Training, the Global pair and the Layer-Wise pair); per setting F1, perplexity and
    training time. Bold = best F1 / lowest perplexity per column over the five arms; time is not bolded. A cell needs all 5 seeds."""
    full = lambda d: d if len(d) == len(SEEDS) else {}  # noqa: E731
    cols = []   # (values per arm, kind)
    for setting in SETTINGS:
        rr = [res[setting][yml] for _, yml, _ in ARMS]
        cols.append(([full({s: r["metric"] for s, r in x.items()}) for x in rr], "f1"))
        cols.append(([full({s: r["final_eval_ppl"] for s, r in x.items()}) for x in rr], "ppl"))
        cols.append(([full({s: r["train_wall_s"] / 60 for s, r in x.items() if r["train_wall_s"]}) for x in rr], "time"))
    masks = [best_mask(v) if k == "f1" else lowest_mask(v) if k == "ppl" else [False] * len(v) for v, k in cols]
    prec = {"f1": 1, "ppl": 2, "time": 2}
    n = len(SETTINGS)
    L = [r"\begin{tabular}{l " + " ".join(["ccc"] * n) + "}", "\t\\toprule",
         "\t & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SETTING_TEX[s]}}}" for s in SETTINGS) + r" \\",
         "\t" + "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(n)),
         "\t\\textbf{Method} & " + " & ".join(["F1 (\\%) & Perplexity & Time (min)"] * n) + r" \\", "\t\\midrule"]
    for i, (_, yml, _) in enumerate(ARMS):
        if i in (1, 3):
            L.append("\t\\midrule")
        cells = [fmt_cell(v[i], masks[j][i], prec=prec[k], missing="--") for j, (v, k) in enumerate(cols)]
        L.append(f"\t{ARM_TEX[yml]} & " + " & ".join(cells) + r" \\")
    return "\n".join(L + ["\t\\bottomrule", r"\end{tabular}"]) + "\n"


def main() -> int:
    args = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    root = results_root(args.results_root)
    res = collect(root)
    text = markdown(res)
    if not (args.check or args.stdout):
        print(text)
        (REPO / "SFT" / "tables" / "data" / "qa_projection.md").write_text(text + "\n")
    return emit({"qa_projection.tex": latex(res)}, args, __file__, root,
                note="Llama-3.2-1B LoRA, exact GIP, top-k vs. exact projection, 5 seeds, final checkpoint")


if __name__ == "__main__":
    sys.exit(main())
