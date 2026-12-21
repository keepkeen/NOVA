"""Fail-closed source-package checks."""

import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {
    ".git",
    ".ruff_cache",
    ".venv",
    ".venv-gpu",
    ".venv-refine",
    "__pycache__",
    ".pytest_cache",
    "outputs",
    "artifacts",  # Local replay downloads are verified by nova.reproduce.
    "build",
    "dist",
}
FORBIDDEN_EXT = {".pt", ".pth", ".npz", ".npy", ".zip", ".log", ".pem", ".key"}
# Patterns assembled to avoid flagging the scanner's own source.
PATTERNS = [
    r"/" + "Users/" + r"[^/\s]+",
    r"/" + "home/" + r"[^/\s]+",
    "gh" + r"[opusr]_[A-Za-z0-9]{20,}",
    "github" + r"_pat_[A-Za-z0-9_]{20,}",
    "-----BEGIN " + "(?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
]


def check():
    errors = []
    count = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(p in EXCLUDED or p.endswith(".egg-info") for p in rel.parts):
            continue
        if path.is_symlink():
            errors.append(f"symlink:{rel}")
            continue
        if not path.is_file():
            continue
        count += 1
        if path.suffix in FORBIDDEN_EXT or path.name.startswith(".env"):
            errors.append(f"forbidden artifact:{rel}")
            continue
        if str(rel) == "assets/overview.png":
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())["overview_sha256"]
            ):
                errors.append("overview checksum")
            continue
        try:
            text = path.read_text()
        except UnicodeError:
            errors.append(f"unreviewed binary:{rel}")
            continue
        for pattern in PATTERNS:
            if re.search(pattern, text):
                errors.append(f"identity/secret pattern:{rel}")
        if path.suffix == ".py":
            try:
                ast.parse(text)
            except SyntaxError:
                errors.append(f"syntax:{rel}")
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())["files"]
    for item in manifest:
        digest = hashlib.sha256((ROOT / item["file"]).read_bytes()).hexdigest()
        if digest != item["release_sha256"]:
            errors.append("source hash:" + item["file"])
    recorded = {item["file"] for item in manifest}
    actual = {
        str(p.relative_to(ROOT))
        for folder in ("src/core", "src/entries")
        for p in (ROOT / folder).rglob("*.py")
    }
    if recorded != actual:
        errors.append("implementation manifest coverage")
    splits = {p.stem: json.loads(p.read_text()) for p in (ROOT / "configs/splits").glob("*.json")}
    if len(splits["real3d"]) != 12 or len(splits["asn_original40"]) != 40:
        errors.append("category count")
    for name, classes in splits.items():
        packaged = ROOT / "src/nova/resources" / f"{name}.json"
        if not packaged.exists() or json.loads(packaged.read_text()) != classes:
            errors.append("packaged category resource:" + name)
    cfg = json.loads((ROOT / "configs/asn.json").read_text())
    if cfg["training_categories_file"] != cfg["evaluation_categories_file"]:
        errors.append("train/eval category mismatch")
    print(
        json.dumps(
            {"status": "PASS" if not errors else "FAIL", "files_checked": count, "errors": errors},
            indent=2,
        )
    )
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(check())
