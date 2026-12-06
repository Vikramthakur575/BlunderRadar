"""Guards against deployment drift: requirements.txt must mirror pyproject's core deps."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _names(lines):
    out = set()
    for line in lines:
        line = line.split("#")[0].strip()
        if line:
            out.add(re.split(r"[<>=!~ \[]", line, maxsplit=1)[0].lower().replace("_", "-"))
    return out


def test_requirements_txt_matches_core_dependencies():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    core = _names(pyproject["project"]["dependencies"])
    reqs = _names((ROOT / "requirements.txt").read_text().splitlines())
    assert core == reqs


def test_streamlit_theme_is_not_gitignored():
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert ".streamlit/" not in ignored
    assert (ROOT / ".streamlit" / "config.toml").exists()


def test_hosting_entrypoint_exists():
    assert (ROOT / "streamlit_app.py").exists()
    assert (ROOT / "packages.txt").read_text().strip() == "libgomp1"
