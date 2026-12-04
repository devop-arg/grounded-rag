"""GROUNDED_RAG_INSTANCE_DIR: another corpus with the same code, the default untouched."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from retrieval import instance, search
from retrieval.store import SqliteNumpyStore

from helpers import make_settings

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Printed by a fresh interpreter, so the paths are the ones resolved at import.
PROBE = """
import json
import app.metrics as metrics
import eval.__main__ as ev
import eval.generate as eval_generate
import generation.config as config
import generation.generate as generate
import retrieval.embed as embed
import retrieval.store as store
from generation.prompt import build_messages

system = build_messages("q", [], "en")[0]["content"]
print(json.dumps({
    "index": str(store.INDEX_PATH),
    "local_env": str(config.LOCAL_ENV_FILE),
    "usage_db": str(config.USAGE_DB),
    "threshold": str(generate.THRESHOLD_PATH),
    "remote_threshold": str(generate.REMOTE_THRESHOLD_PATH),
    "metrics_threshold": str(metrics.THRESHOLD_PATH),
    "reports": str(eval_generate.REPORTS_DIR),
    "metrics_reports": str(metrics.REPORTS_DIR),
    "questions": str(ev.QUESTIONS_PATH),
    "web": str(metrics.WEB_DIR),
    "models": str(embed.MODELS_DIR),
    "system": system,
}))
"""


def probe(instance_dir: Path | None) -> dict:
    env = {key: value for key, value in os.environ.items() if key != instance.ENV_VAR}
    if instance_dir is not None:
        env[instance.ENV_VAR] = str(instance_dir)
    output = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(output)


def make_instance(tmp_path: Path, *, web: bool = False, corpus: dict | None = None) -> Path:
    root = tmp_path / "instance"
    (root / "data").mkdir(parents=True)
    if web:
        (root / "web").mkdir()
        (root / "web" / "index.html").write_text("<!doctype html><title>other</title>")
    if corpus is not None:
        (root / "corpus.json").write_text(json.dumps(corpus))
    return root


def test_without_the_variable_everything_stays_in_the_repository() -> None:
    paths = probe(None)
    assert paths["index"] == str(REPO_ROOT / "data" / "index.sqlite")
    assert paths["local_env"] == str(REPO_ROOT / ".env.local")
    assert paths["usage_db"] == str(REPO_ROOT / "data" / "usage.sqlite")
    assert paths["threshold"] == str(REPO_ROOT / "generation" / "threshold.json")
    assert paths["remote_threshold"] == str(REPO_ROOT / "generation" / "threshold-remote.json")
    assert paths["reports"] == str(REPO_ROOT / "eval" / "reports")
    assert paths["questions"] == str(REPO_ROOT / "eval" / "questions.jsonl")
    assert paths["web"] == str(REPO_ROOT / "web")
    assert "about the PostgreSQL 17 documentation." in paths["system"]
    assert "(the\n   documentation is English)" in paths["system"]


def test_an_instance_moves_data_reports_thresholds_and_settings(tmp_path: Path) -> None:
    root = make_instance(tmp_path)
    paths = probe(root)
    assert paths["index"] == str(root / "data" / "index.sqlite")
    assert paths["local_env"] == str(root / ".env.local")
    assert paths["usage_db"] == str(root / "data" / "usage.sqlite")
    assert paths["threshold"] == str(root / "generation" / "threshold.json")
    assert paths["remote_threshold"] == str(root / "generation" / "threshold-remote.json")
    assert paths["metrics_threshold"] == paths["threshold"]
    assert paths["reports"] == paths["metrics_reports"] == str(root / "eval" / "reports")
    assert paths["questions"] == str(root / "eval" / "questions.jsonl")
    # The embedding model files are shared, and without its own page the
    # instance serves the repository's.
    assert paths["models"] == str(REPO_ROOT / "data" / "models")
    assert paths["web"] == str(REPO_ROOT / "web")
    assert "about the PostgreSQL 17 documentation." in paths["system"]


def test_an_instance_describes_its_corpus_and_serves_its_own_page(tmp_path: Path) -> None:
    root = make_instance(
        tmp_path,
        web=True,
        corpus={"description": "the configuration management standards", "source_language": "mostly English"},
    )
    paths = probe(root)
    assert paths["web"] == str(root / "web")
    assert "about the configuration management standards." in paths["system"]
    assert "documentation is mostly English" in paths["system"]
    assert "PostgreSQL" not in paths["system"]


def test_corpus_ignores_blank_or_foreign_fields(tmp_path: Path) -> None:
    root = make_instance(tmp_path, corpus={"description": "  ", "source_language": 3, "other": "x"})
    assert instance.corpus({instance.ENV_VAR: str(root)}) == instance.DEFAULT_CORPUS


def test_a_missing_instance_directory_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        instance.instance_dir({instance.ENV_VAR: str(tmp_path / "missing")})
    assert instance.instance_dir({instance.ENV_VAR: "  "}) is None
    assert instance.root({}) == REPO_ROOT


def test_ingest_refuses_to_build_inside_an_instance(tmp_path: Path) -> None:
    root = make_instance(tmp_path)
    env = dict(os.environ, **{instance.ENV_VAR: str(root)})
    result = subprocess.run(
        [sys.executable, "-m", "ingest", "--skip-download"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert instance.ENV_VAR in result.stdout
    assert not (root / "data" / "index.sqlite").exists()


def lexical_only_store(tmp_path: Path) -> SqliteNumpyStore:
    chunks = [
        {
            "id": "c1",
            "page_file": "doc-a",
            "page_title": "Configuration management",
            "section_path": ["Doc A", "Baselines"],
            "anchor": "page=3",
            "url": "https://example.org/a.pdf?page=3#page=3",
            "text": "A configuration baseline is the approved configuration at a point in time.",
            "n_words": 12,
        },
        {
            "id": "c2",
            "page_file": "doc-b",
            "page_title": "Interface management",
            "section_path": ["Doc B", "Interfaces"],
            "anchor": "page=7",
            "url": "https://example.org/b.pdf?page=7#page=7",
            "text": "An interface control document defines the interfaces between two items.",
            "n_words": 11,
        },
    ]
    return SqliteNumpyStore.build(
        chunks,
        None,
        index_path=tmp_path / "index.sqlite",
        vectors_path=tmp_path / "vectors.npy",
        vector_ids_path=tmp_path / "vector_ids.json",
    )


def refuse_the_local_model():
    raise AssertionError("the local embedding model must not be loaded")


def test_a_store_without_local_vectors_searches_lexically_without_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = lexical_only_store(tmp_path)
    assert store.has_vectors() is False
    monkeypatch.setattr(search, "get_embedder", refuse_the_local_model)
    info: dict = {}
    results = search.hybrid_search("configuration baseline", k=8, store=store, info=info)
    assert [result["id"] for result in results][0] == "c1"
    assert info == {"embedding": "none", "vector_cosine": 0.0}


def test_has_local_vectors_assumes_yes_for_a_store_that_cannot_tell() -> None:
    assert search.has_local_vectors(object()) is True


def test_the_app_does_not_load_the_model_for_an_index_without_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "get_embedder", refuse_the_local_model)
    application = main_module.create_app(make_settings(tmp_path), store=lexical_only_store(tmp_path))
    with TestClient(application) as client:
        assert client.get("/api/health").status_code == 200
    assert application.state.embedder is None
