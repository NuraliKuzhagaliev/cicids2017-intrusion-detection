"""Assemble notebooks/assignment1.ipynb from the cells listed in this file.

Keeping the notebook as plain text makes reviews and diffs readable:
``python tools/build_notebook.py`` and then run the notebook.
"""

import re
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "assignment1.cells.py"
TARGET = ROOT / "notebooks" / "assignment1.ipynb"


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    cells = []
    for kind, body in re.findall(r"^# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", text, re.M | re.S):
        body = body.strip()
        if kind:
            body = re.sub(r"^# ?", "", body, flags=re.M)
            cells.append(new_markdown_cell(body))
        else:
            cells.append(new_code_cell(body))
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:03d}"
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbformat.validate(notebook)
    nbformat.write(notebook, TARGET)
    print(f"{TARGET} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
