"""Acceptance checks for the T2 final-training bundle (synthetic only).

Never reads the 144 GB official cache or the external shards. Paths are
derived from this file's location, so the same file runs on Windows
(C:\\Python314\\python tests/test_t2_accept.py) and on Colab
(python tests/test_t2_accept.py from /content/t2_bundle).

Each criterion is a test_* function. Missing optional features are reported
as SKIP with a message, not as FAIL.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile

BUNDLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task2", "bundle")


class Skipped(Exception):
    """Mirrors pytest's Skipped so the plain runner and pytest agree."""


try:
    import pytest  # noqa: F401

    def _skip(msg):
        pytest.skip(msg)
except ImportError:
    def _skip(msg):
        raise Skipped(msg)


def _path(*parts):
    return os.path.join(BUNDLE, *parts)


def _read(*parts):
    with open(_path(*parts), encoding="utf-8") as f:
        return f.read()


def _load_module(name, *parts):
    spec = importlib.util.spec_from_file_location(name, _path(*parts))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_config():
    with open(_path("run_config.json"), encoding="utf-8") as f:
        return json.load(f)


# 1. run_all.py refuses to run while an enabled command contains TODO -------
def test_1_run_all_refuses_enabled_todo():
    run_all = _load_module("run_all_under_test", "run_all.py")

    # Real config: no enabled command may contain TODO.
    assert run_all.todo_models(_run_config()) == [], \
        "an enabled model in run_config.json still has TODO"

    # Synthetic config: an enabled TODO model must make main() exit 1
    # before any subprocess is launched.
    synthetic = {
        "deadline": "2099-01-01T00:00:00+08:00",
        "drive_dir": "/content/synthetic_drive",
        "models": [{"name": "SYN-TODO", "enabled": True, "command": ["TODO"]}],
    }
    tmp = tempfile.mkdtemp()
    cfg_file = os.path.join(tmp, "run_config.json")
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(synthetic, f)

    real_cfg_path = run_all.CONFIG_PATH
    real_run = run_all.subprocess.run

    def _no_launch(*a, **k):
        raise AssertionError("subprocess launched despite TODO")

    run_all.CONFIG_PATH = cfg_file
    run_all.subprocess.run = _no_launch
    try:
        exit_code = None
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                run_all.main()
            except SystemExit as exc:
                exit_code = exc.code
        assert exit_code == 1, f"expected exit 1, got {exit_code!r}"
    finally:
        run_all.CONFIG_PATH = real_cfg_path
        run_all.subprocess.run = real_run


# 2. run_config.json enabled models have the required flags -----------------
REQUIRED_FLAGS = ["--official-data", "--keep-index", "--run-dir", "--log-dir", "--sampling"]


def test_2_enabled_models_have_required_flags():
    problems = []
    enabled = [m for m in _run_config()["models"] if m.get("enabled", True)]
    if not enabled:
        raise AssertionError("no enabled models in run_config.json")
    for m in enabled:
        cmd = m["command"]
        for flag in REQUIRED_FLAGS:
            if flag not in cmd:
                problems.append(f"{m['name']}: missing {flag}")
                continue
            idx = cmd.index(flag)
            if idx + 1 >= len(cmd) or cmd[idx + 1].startswith("--"):
                problems.append(f"{m['name']}: {flag} has no value")
        if "--sampling" in cmd and cmd[cmd.index("--sampling") + 1] != "question":
            problems.append(f"{m['name']}: --sampling is not 'question'")
        if "--ext-shards-dir" in cmd:
            value = cmd[cmd.index("--ext-shards-dir") + 1]
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{m['name']}: --ext-shards-dir is not a path string")
    assert not problems, "; ".join(problems)


# 3. precompute_t2_features.py compiles and has no hardcoded drive paths ----
def test_3_precompute_compiles_and_has_no_drive_paths():
    src = _read("cache_builder", "precompute_t2_features.py")
    compile(src, "precompute_t2_features.py", "exec")  # syntax check only, no pycache
    for needle in ("C:" + "\\", "D:" + "\\"):
        assert needle not in src, f"hardcoded path {needle!r} found in precompute_t2_features.py"


# 4. train_t2.py argparse flags -------------------------------------------
def _has_flag(flag):
    src = _read("train_t2.py")
    return re.search(r"add_argument\(\s*[\"']" + re.escape(flag) + r"[\"']", src) is not None


def test_4a_train_t2_has_ext_shards_dir():
    if not _has_flag("--ext-shards-dir"):
        _skip("train_t2.py has no --ext-shards-dir (not yet implemented)")


def test_4b_train_t2_has_init_ckpt():
    if not _has_flag("--init-ckpt"):
        _skip("train_t2.py has no --init-ckpt (not yet implemented)")


def test_4c_train_t2_has_early_stop():
    if not _has_flag("--early-stop"):
        _skip("train_t2.py has no --early-stop (not yet implemented)")


def test_4d_train_t2_has_swa_last():
    if not _has_flag("--swa-last"):
        _skip("train_t2.py has no --swa-last (not yet implemented)")


# 5. eval_t2.py exposes predict_proba_tta, fit_temperature, decode_bayes ----
def test_5_eval_t2_functions():
    if not os.path.isfile(_path("eval_t2.py")):
        _skip("eval_t2.py does not exist yet")
    src = _read("eval_t2.py")
    missing = [fn for fn in ("predict_proba_tta", "fit_temperature", "decode_bayes")
               if re.search(r"^def " + fn + r"\(", src, re.M) is None]
    assert not missing, f"eval_t2.py missing functions: {missing}"


# 6. sampler_t2.py self-test -----------------------------------------------
def test_6_sampler_self_test():
    sampler = _load_module("sampler_t2_under_test", "sampler_t2.py")
    fn = getattr(sampler, "self_test", None) or getattr(sampler, "_self_test", None)
    assert fn is not None, "sampler_t2.py has neither self_test() nor _self_test()"
    with contextlib.redirect_stdout(io.StringIO()):
        fn()


# 7. tests/test_t2_index.py passes -----------------------------------------
def test_7_index_tests_pass():
    # Run through pytest when available: the file's plain-python runner does not
    # catch pytest-style skips and would exit 1 on a skip.
    try:
        import pytest  # noqa: F401
        cmd = [sys.executable, "-m", "pytest", _path("tests", "test_t2_index.py"), "-q"]
    except ImportError:
        cmd = [sys.executable, _path("tests", "test_t2_index.py")]
    proc = subprocess.run(
        cmd,
        cwd=BUNDLE, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "FAIL " not in out, \
        f"test_t2_index.py exit {proc.returncode}\n{out[-1500:]}"


# Plain-python runner --------------------------------------------------------
if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    tests.sort(key=lambda t: t[0])
    passed = failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS {name}")
        except BaseException as exc:  # pytest's Skipped derives from BaseException
            if type(exc).__name__ in ("Skipped", "Skipped_"):
                skipped += 1
                print(f"SKIP {name}: {exc}")
            else:
                failed += 1
                print(f"FAIL {name}: {exc}")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)
