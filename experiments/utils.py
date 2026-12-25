import json
from pathlib import Path


def read_document(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def write_report(output: Path, report: dict) -> None:
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
