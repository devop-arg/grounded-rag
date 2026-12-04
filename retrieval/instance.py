"""Where an instance keeps its data: this repository, or ``GROUNDED_RAG_INSTANCE_DIR``.

The code serves one corpus per process.  By default that is the PostgreSQL 17
documentation, with every file inside this repository.  Setting
``GROUNDED_RAG_INSTANCE_DIR`` to a directory runs the same code over another
corpus kept there, with the same layout as the repository:

* ``data/``: ``index.sqlite``, ``chunks.jsonl``, the vector files and ``usage.sqlite``;
* ``eval/questions.jsonl`` and ``eval/reports/``;
* ``generation/threshold.json`` and ``generation/threshold-remote.json``;
* ``.env.local``: the per-instance settings (same format as the repository's);
* ``web/`` (optional): the web page; the repository's page when absent;
* ``corpus.json`` (optional): ``{"description": ..., "source_language": ...}``,
  what the system prompt says the passages are.

The embedding model files stay in the repository (``data/models``): they are
the same for every instance.  The variable is read once, at import, so it must
be set before the process starts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

ENV_VAR = "GROUNDED_RAG_INSTANCE_DIR"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = {
    "description": "the PostgreSQL 17 documentation",
    "source_language": "English",
}


def instance_dir(environ: Mapping[str, str] | None = None) -> Path | None:
    """The instance directory, or ``None`` for this repository's own corpus."""
    environ = os.environ if environ is None else environ
    value = (environ.get(ENV_VAR) or "").strip()
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{ENV_VAR} is not a directory: {path}")
    return path


def root(environ: Mapping[str, str] | None = None) -> Path:
    """The directory that holds ``data/``, ``eval/``, ``generation/`` and ``.env.local``."""
    return instance_dir(environ) or REPO_ROOT


def web_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The instance's ``web/`` when it has one, else the repository's page."""
    base = instance_dir(environ)
    if base is not None and (base / "web" / "index.html").is_file():
        return base / "web"
    return REPO_ROOT / "web"


def corpus(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """What the corpus is, for the system prompt; the PostgreSQL docs by default."""
    base = instance_dir(environ)
    described = dict(DEFAULT_CORPUS)
    if base is None:
        return described
    path = base / "corpus.json"
    if not path.is_file():
        return described
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in DEFAULT_CORPUS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            described[key] = value.strip()
    return described


ROOT = root()
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"
REPORTS_DIR = EVAL_DIR / "reports"
GENERATION_DIR = ROOT / "generation"
WEB_DIR = web_dir()
CORPUS = corpus()
