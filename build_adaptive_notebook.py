"""Build the SELF-CONTAINED adaptive-threshold notebook + script.

Cell 1 is elliptic_tables_regen.py's machinery with its __main__ guard
removed (a notebook runs as __main__, so leaving it in would fire the
2.8 h regeneration). Cells 2+ are the experiment, with the `R.` module
prefix stripped using a word-boundary-safe pattern -- a plain
str.replace("R.", "") also eats ORDER.index, which is how that bug got in.
"""
import json
import re

REGEN = "/home/claude/paper/elliptic_tables_regen.py"
ADAPT = "/home/claude/paper/elliptic_adaptive_threshold.py"
NB = "/home/claude/paper/elliptic_adaptive_threshold.ipynb"
PY = "/home/claude/paper/elliptic_adaptive_threshold_standalone.py"

HEADER = '''# =====================================================================
#  ADAPTIVE-THRESHOLD COMPARISON FOR EVERY MODEL IN TABLE I
#  SELF-CONTAINED -- no external files, nothing to upload.
#
#  Cell 1 (this one) is elliptic_tables_regen.py's machinery: the data
#  loader, the 1,158-column block, StackedTreeEnsemble, the GNN scaffold
#  and the statistics helpers, byte-identical to the released script.
#  Its __main__ guard has been REMOVED, so nothing runs here except the
#  definitions -- the 2.8 h table regeneration is NOT triggered.
#
#  Cells 2+ are the adaptive-threshold experiment itself.
#
#  Runtime: ~2.5-3.5 h on a free Kaggle T4 at the default seed counts.
#  Set N_SEEDS_TREE = 5 in cell 2 to roughly halve it.
# =====================================================================

'''

NEEDED = [
    "load_elliptic", "build_global_adjacency", "STAT_TRAIN_MAX_T",
    "STAT_CALIB_MAX_T", "STAT_THRESH_MAX_T", "build_spectral_block_1158",
    "standardize_fit_on_train", "best_threshold_by_f1", "StackedTreeEnsemble",
    "set_seed", "RF_WEBER_PARAMS", "_build_snapshot_cache", "train_gnn",
    "GNN_DEFAULT_PARAMS", "predict_gnn", "welch_mannwhitney",
    "bootstrap_ci_diff", "holm_correction", "paired_wilcoxon",
    "OUT_DIR", "DEVICE",
]


def build():
    lines = open(REGEN).read().split("\n")
    gi = next(i for i, l in enumerate(lines) if l.startswith("if __name__"))
    machinery = "\n".join(lines[:gi]).rstrip()
    assert "def main()" in machinery and "\nif __name__" not in machinery

    body = open(ADAPT).read()
    body = body[body.index("# ----------------------------------------"
                           "-----------------------------\n# CONFIG"):]
    body = body.replace(
        '# Path to elliptic_tables_regen.py. Leave as "" if that script has\n'
        "# already been run in this same kernel, or if it is importable.\n"
        'REGEN_PATH = ""\n\n', "")
    a = body.index("# -------------------------------------------------"
                   "--------------------\n# Locate the machinery")
    b = body.index("# -------------------------------------------------"
                   "--------------------\n# Data, blocks")
    body = (body[:a]
            + 'OUT = OUT_DIR\nprint(f"[setup] device={DEVICE}  out={OUT}",'
              " flush=True)\n\n"
            + body[b:])
    body = re.sub(r"(?<![A-Za-z0-9_])R\.", "", body)

    assert "ORDER.index" in body, "ORDER.index damaged by the prefix strip"
    assert "REGEN_PATH" not in body and "importlib" not in body
    for n in NEEDED:
        assert n in body, "missing in body: " + n
        assert (f"def {n}" in machinery or f"class {n}" in machinery
                or re.search(rf"^{n} *=", machinery, re.M)), "undefined: " + n

    cells, marker = [HEADER + machinery], (
        "\n# -------------------------------------------------"
        "--------------------\n")
    head, *rest = body.split(marker)
    chunks = [head] + [marker.strip("\n") + "\n" + r for r in rest]
    buf = ""
    for c in chunks:
        buf += ("\n" if buf else "") + c
        if len(buf) > 900:
            cells.append(buf)
            buf = ""
    if buf.strip():
        cells.append(buf)

    nb = {"cells": [{"cell_type": "code", "execution_count": None,
                     "metadata": {}, "outputs": [], "id": f"cell{i:02d}",
                     "source": c.rstrip()} for i, c in enumerate(cells)],
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    for c in nb["cells"]:
        s = c["source"].split("\n")
        c["source"] = [l + "\n" for l in s[:-1]] + [s[-1]]

    json.dump(nb, open(NB, "w"), indent=1)
    open(PY, "w").write(HEADER + machinery + "\n\n" + body)

    src = "".join("".join(c["source"]) for c in nb["cells"])
    compile(src, "nb", "exec")
    assert not re.search(r"^if __name__", src, re.M)
    assert not re.search(r"^\s*main\(\)", src, re.M)
    assert not re.search(r"import +elliptic_tables_regen", src)
    assert not re.search(r"(?<![A-Za-z0-9_])R\.[a-zA-Z_]", src)
    print(f"built {len(nb['cells'])} cells, {len(src)} chars; all checks pass")


if __name__ == "__main__":
    build()
