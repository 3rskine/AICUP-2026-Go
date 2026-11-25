import py_compile
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_EXTS = {".pt", ".pth", ".ckpt", ".h5", ".npz", ".npy", ".tar", ".gz", ".zip", ".7z", ".parquet"}
FORBIDDEN_PATTERNS = [
    re.compile(r"erskine123", re.IGNORECASE),
    re.compile(r"134\.208\.25\.203"),
    re.compile(r"kinelin72123", re.IGNORECASE),
    re.compile(r"411321224"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
]


def test_all_python_files_compile():
    py_files = [p for p in REPO_ROOT.rglob("*.py") if ".git" not in p.parts]
    assert len(py_files) > 20
    for p in py_files:
        py_compile.compile(str(p), doraise=True)


def test_no_large_or_binary_files():
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        assert p.suffix.lower() not in FORBIDDEN_EXTS, f"Forbidden binary extension: {p}"
        assert p.stat().st_size <= 2 * 1024 * 1024, f"File exceeds 2 MB: {p}"


def test_no_pii_or_tokens():
    text_exts = {".py", ".md", ".txt", ".json", ".sh", ".yaml", ".yml", ".ipynb"}
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts or not p.is_file() or p.suffix.lower() not in text_exts or p.resolve() == Path(__file__).resolve():
            continue
        content = p.read_text(encoding="utf-8", errors="replace")
        for pat in FORBIDDEN_PATTERNS:
            assert not pat.search(content), f"Forbidden pattern {pat.pattern} found in {p}"
