#!/usr/bin/env python
"""Paper tables qa_bias_variance.tex (tab:bias-variance-measured) and qa_bias_variance_full.tex (adxtab:bias-variance-measured):
bias B(U_t), exposed variance V(U_t) and the realized one-step error MSE(u_t) of Thm. 2.1 (thm:one-step-informal), measured along the
partition spectrum Full-Training -> Global -> Block-Wise -> Sublayer-Wise -> Layer-Wise -> Target-Only.

Experiments run on : one node with 4x A40 (one GPU per probe; the CPU post-processing anywhere)
Launcher           : SFT/theory-probe/gram_probe.py (exact per-layer Gram matrices of the per-sample gradients at a checkpoint of the
                     full-parameter Full-Training run, seed 42, 32 training batches of n = 8 candidates) followed by
                     SFT/theory-probe/partition_bv.py (B, V and the MSE of the exact projection for each partition, k = 4, m = 1)
Results read from  : <results root>/SFT/theory-probe/results/partition/<setting>-step<step>-s42.partition.json for less_tydiqa and
                     triviaqa_nq (target "emp16": the run's 16-example target set, i.e. conditional on the target set as in the
                     appendix); the base model (step 0) is excluded, and a final checkpoint identical to the last saved step is kept once.
                     The perplexity row of the appendix table comes from SFT/tables/data/qa_runs.csv (qa_downstream.py --scan): final
                     evaluation perplexity on the 500 held-out rows of the full-parameter runs with exact (GIP) scoring, Target-Only at the
                     budget of the other arms.
Statistics         : B, V and MSE are divided by ||g*||^2 at each checkpoint and averaged over the checkpoints (three decimals); the
                     perplexity is mean +- SE over the 5 seeds (population std / sqrt n). The script also verifies, at every checkpoint,
                     that B is non-increasing and V non-decreasing along the spectrum and that sqrt(MSE) <= sqrt(B) + 2 sqrt(V), and
                     prints the result (the captions state both).
Usage              : python SFT/tables/qa_bias_variance.py [--results-root DIR] [--paper-root DIR] [--venues ICLR] [--check|--stdout]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables.common import add_common_args, emit, fmt_cell, mrow, results_root  # noqa: E402
from qa_downstream import Cells, SETTING_TEX, load_csv  # noqa: E402

SETTINGS = ["less_tydiqa", "triviaqa_nq"]
RULES = ["full", "global", "block", "sublayer", "layer", "target_only"]
RULE_TEX = {"full": "Full-Training", "global": "Global", "block": "Block-Wise", "sublayer": "Sublayer-Wise", "layer": "Layer-Wise",
            "target_only": "Target-Only"}
PPL_ARM = {"full": ("FullTraining", "-"), "global": ("GlobalSubset", "gip"), "block": ("BlockWiseSubset", "gip"),
           "sublayer": ("SublayerWiseSubset", "gip"), "layer": ("LayerWiseSubset", "gip"), "target_only": ("TargetOnly", "-")}
TARGET, M = "emp16", "1"
TOL = 1e-9


def load(root: Path, setting: str) -> list[tuple[str, dict]]:
    """[(step label, partition json)] over the training checkpoints, in step order."""
    by_step = {}
    for f in glob.glob(str(root / "SFT" / "theory-probe" / "results" / "partition" / f"{setting}-step*-s42.partition.json")):
        d = json.load(open(f))
        by_step[d["meta"]["step_label"]] = d
    by_step.pop("0", None)
    if "final" in by_step:   # triviaqa_nq: the last saved step is the final model; keep one copy
        fin = by_step["final"]["results"][TARGET]["rules"]["full"]["B"][0]
        if any(s != "final" and abs(d["results"][TARGET]["rules"]["full"]["B"][0] - fin) < 1e-9 * abs(fin) for s, d in by_step.items()):
            del by_step["final"]
    if not by_step:
        sys.exit(f"no partition results for {setting} under {root}")
    return [(s, by_step[s]) for s in sorted(by_step, key=lambda s: 10 ** 9 if s == "final" else int(s))]


def rel(d: dict, rule: str, key: str) -> float:
    r = d["results"][TARGET]
    v = r["rules"][rule][key]
    return (v if key == "B" else v[M])[0] / r["gstar_sq"]


def stats(data: list[tuple[str, dict]]) -> dict:
    """{quantity: {rule: mean over checkpoints}} for B, V, MSE (exact projection) and the oracle bound (sqrt B + 2 sqrt V)^2."""
    out = {q: {} for q in ("B", "V", "MSE", "bound")}
    for rule in RULES:
        b = [rel(d, rule, "B") for _, d in data]
        v = [rel(d, rule, "V") for _, d in data]
        mse = [rel(d, rule, "MSE_proj") for _, d in data]
        out["B"][rule], out["V"][rule], out["MSE"][rule] = (sum(x) / len(x) for x in (b, v, mse))
        out["bound"][rule] = sum((math.sqrt(x) + 2 * math.sqrt(y)) ** 2 for x, y in zip(b, v)) / len(b)
    return out


def verify(setting: str, data: list[tuple[str, dict]]) -> None:
    """Print whether the orderings of Thm. 2.1 and its one-step bound hold at every checkpoint."""
    order_ok, bound_ok = True, True
    for s, d in data:
        b = [rel(d, r, "B") for r in RULES]
        v = [rel(d, r, "V") for r in RULES]
        order_ok &= all(b[i + 1] <= b[i] * (1 + TOL) for i in range(len(RULES) - 1))
        order_ok &= all(v[i + 1] >= v[i] * (1 - TOL) for i in range(len(RULES) - 1))
        bound_ok &= all(math.sqrt(rel(d, r, "MSE_proj")) <= math.sqrt(rel(d, r, "B")) + 2 * math.sqrt(rel(d, r, "V")) + TOL for r in RULES)
    steps = ", ".join(s for s, _ in data)
    print(f"{setting} (checkpoints {steps}): B non-increasing and V non-decreasing at every checkpoint: {order_ok}; "
          f"one-step bound at every checkpoint: {bound_ok}", file=sys.stderr)


def num(x: float) -> str:
    return "\\(0\\)" if abs(x) < 5e-4 else f"\\({x:.3f}\\)"


def header(L: list[str], ncols: int) -> None:
    L += [r"\begin{tabular}{l l " + " ".join("c" for _ in RULES) + "}", "\t\\toprule",
          "\t\\textbf{Setting} & & " + " & ".join(RULE_TEX[r] for r in RULES) + r" \\"]


def main_table(all_stats: dict) -> str:
    rows = [("B", r"\(\mathcal{B}(U_t)\)"), ("V", r"\(\mathcal{V}(U_t)\)"), ("MSE", r"\(\MSE(u_t)\)")]
    L: list[str] = []
    header(L, len(RULES))
    for setting in SETTINGS:
        L.append("\t\\midrule")
        for i, (q, lab) in enumerate(rows):
            L.append(f"\t{mrow(len(rows), SETTING_TEX[setting]) if i == 0 else ''} & {lab} & "
                     + " & ".join(num(all_stats[setting][q][r]) for r in RULES) + r" \\")
    return "\n".join(L + ["\t\\bottomrule", r"\end{tabular}"]) + "\n"


def full_table(all_stats: dict, cells: Cells) -> str:
    rows = [("B", r"\(\mathcal{B}(U_t)\)"), ("V", r"\(\mathcal{V}(U_t)\)"), ("MSE", r"\(\MSE(u_t)\)"),
            ("bound", r"\((\sqrt{\mathcal{B}} + 2\sqrt{\mathcal{V}})^2\)"), ("ppl", "Perplexity")]
    L: list[str] = []
    header(L, len(RULES))
    for setting in SETTINGS:
        L.append("\t\\midrule")
        for i, (q, lab) in enumerate(rows):
            if q == "ppl":
                vals = []
                for r in RULES:
                    m, b = PPL_ARM[r]
                    p = cells.p(setting, "Full", m, b, "")
                    vals.append(fmt_cell(p if len(p) == 5 else {}, prec=2, missing="--"))
            else:
                vals = [num(all_stats[setting][q][r]) for r in RULES]
            L.append(f"\t{mrow(len(rows), SETTING_TEX[setting]) if i == 0 else ''} & {lab} & " + " & ".join(vals) + r" \\")
    return "\n".join(L + ["\t\\bottomrule", r"\end{tabular}"]) + "\n"


def main() -> int:
    args = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    root = results_root(args.results_root)
    all_stats = {}
    for setting in SETTINGS:
        data = load(root, setting)
        verify(setting, data)
        all_stats[setting] = stats(data)
    files = {"qa_bias_variance.tex": main_table(all_stats), "qa_bias_variance_full.tex": full_table(all_stats, Cells(load_csv()))}
    return emit(files, args, __file__, root, note="Llama-3.2-1B full-parameter Full-Training trajectory, seed 42, mean over checkpoints")


if __name__ == "__main__":
    sys.exit(main())
