"""One file for every table body: results/paper/tables.tex.

Each table is a macro, \\table<name> with the underscores dropped (cases -> \\tablecases,
pass_counts -> \\tablepasscounts), defined in its own marked block. The paper inputs the file
once in its preamble and calls the macros inside its table environments.
The table scripts call write_table(), which replaces that table's block and leaves the
others alone. Do not edit between the markers by hand; rerun the script that owns the block.
"""
import re
from pathlib import Path

TABLES = Path(__file__).resolve().parents[2] / "results" / "paper" / "tables.tex"
HEADER = (
    "% Every table body of the paper, one macro per table. GENERATED: each block between\n"
    "% '>>> name' and '<<< name' is written by the script named on its first line\n"
    "% (analysis/paper/_tables.py). Rerun the script; do not edit a block by hand.\n"
)


def macro(name):
    return "\\table" + name.replace("_", "")


def write_table(name, body, source):
    """Put `body` (a tabular, as text or lines) into the block for `name`."""
    if not isinstance(body, str):
        body = "\n".join(body)
    lines = [ln for ln in body.splitlines() if ln.strip()]  # a blank line is a \par inside the macro
    assert not any("#" in ln for ln in lines), "a # cannot sit inside a macro body"
    block = "\n".join([f"% >>> {name} ({source})", f"\\newcommand{{{macro(name)}}}{{%", *lines, "}", f"% <<< {name}"])
    text = TABLES.read_text() if TABLES.exists() else HEADER
    old = re.compile(rf"^% >>> {re.escape(name)} \(.*?^% <<< {re.escape(name)}$", re.S | re.M)
    text = old.sub(lambda _: block, text) if old.search(text) else text.rstrip("\n") + "\n\n" + block + "\n"
    TABLES.write_text(text)
    print(f"wrote {macro(name)} into {TABLES}")
