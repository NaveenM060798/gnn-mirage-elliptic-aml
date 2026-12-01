"""Build the SELF-CONTAINED threshold-ablation notebook + script.

Same pattern as build_adaptive_notebook.py: cell 1 is
elliptic_tables_regen.py's machinery with its __main__ guard removed
(a notebook runs as __main__, so leaving it in would fire the full
regeneration), cells 2+ are the experiment. Nothing is imported from
the project, so only this one file needs uploading.
"""
import json
import re

REGEN = "/home/claude/paper/elliptic_tables_regen.py"
EXP = "/home/claude/paper/elliptic_threshold_ablation.py"
NB = "/home/claude/paper/elliptic_threshold_ablation.ipynb"
PY = "/home/claude/paper/elliptic_threshold_ablation_standalone.py"

HEADER = '''# =====================================================================
#  THRESHOLD-RULE ABLATION  --  Reviewer #7, comment 7.7, fourth factor
#  SELF-CONTAINED: nothing to upload, nothing to import.
#
#  Cell 1 (this one) is elliptic_tables_regen.py's machinery -- the data
#  loader, the 1,158-column block, StackedTreeEnsemble and the
#  statistics helpers, byte-identical to the released script. Its
#  __main__ guard has been REMOVED, so nothing runs here except the
#  definitions: the full table regeneration is NOT triggered.
#
#  Cells 2+ are the threshold ablation itself.
#
#  Runtime: 40 stacked fits. Expect ~4-5 h on a free Kaggle T4.
#  Set SPLITS = ["chronological"] in cell 2 to halve it (you then lose
#  the protocol-x-threshold interaction, keeping the ablation itself).
# =====================================================================

'''

NEEDED = [
    "load_elliptic", "build_global_adjacency", "STAT_TRAIN_MAX_T",
    "STAT_CALIB_MAX_T", "STAT_THRESH_MAX_T", "build_spectral_block_1158",
    "standardize_fit_on_train", "best_threshold_by_f1", "StackedTreeEnsemble",
    "set_seed", "paired_wilcoxon", "holm_correction", "OUT_DIR", "DEVICE",
]


def build():
    lines = open(REGEN).read().split("\n")
    gi = next(i for i, l in enumerate(lines) if l.startswith("if __name__"))
    machinery = "\n".join(lines[:gi]).rstrip()
    assert "def main()" in machinery and "\nif __name__" not in machinery

    body = open(EXP).read()
    body = body[body.index("# ----------------------------------------"
                           "-----------------------------\n# CONFIG"):]
    body = re.sub(r"(?<![A-Za-z0-9_])R\.", "", body)

    for n in NEEDED:
        assert n in body, "missing in body: " + n
        assert (f"def {n}" in machinery or f"class {n}" in machinery
                or re.search(rf"^{n} *=", machinery, re.M)), "undefined: " + n
    assert "build_global_adjacency(node_ids, edges)" in body
    assert "A, _ = build_global_adjacency" in body, "adjacency returns a tuple"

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
    print(f"built {len(nb['cells'])} cells, {len(src)} chars; all checks pass")


if __name__ == "__main__":
    build()
