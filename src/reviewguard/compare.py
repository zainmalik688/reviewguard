"""Collect every saved result into one table: reports/comparison.md.

Run: python -m reviewguard.compare  (after the models have been tested)
Only numbers already measured and saved in reports/*.json appear in the table.
"""

import json
from pathlib import Path

from reviewguard import config

COLUMNS = ["n", "accuracy", "precision", "recall", "f1", "roc_auc"]


def table(reports_dir: Path) -> str:
    rows = []
    for path in sorted(reports_dir.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if "f1" not in result:
            continue
        cells = ["-" if result.get(c) is None else str(result[c]) for c in COLUMNS]
        rows.append(f"| {path.stem} | " + " | ".join(cells) + f" | {result.get('measured_at', '-')} |")
    header = "| Result | " + " | ".join(COLUMNS) + " | Measured at |"
    divider = "|" + "---|" * (len(COLUMNS) + 2)
    if not rows:
        return "No results yet. Run the baseline, transformer or profile test first.\n"
    return "\n".join([header, divider, *rows]) + "\n"


def main():
    out = config.REPORTS_DIR / "comparison.md"
    out.write_text("# ReviewGuard results\n\n" + table(config.REPORTS_DIR), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
