"""``python -m eval --generate``: grounded answer metrics over a question set.

Runs the full pipeline (retrieval -> threshold -> model -> citation validation)
one question at a time (concurrency 1) and writes a versioned JSON report with
the aggregate metrics plus one row per question.  No API key, header or secret
reaches the report.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from generation.config import Config
from generation.generate import Thresholds, answer_question, load_thresholds
from generation.llm import ChatModel
from retrieval import instance

REPORTS_DIR = instance.REPORTS_DIR
K = 8
#: Suffix of a generation report whose retrieval used remote parts.
REMOTE_SUFFIX = "-remote"


def percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolated percentile (``fraction`` in ``[0, 1]``)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)


def ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def cost_usd(rows: list[dict], price_input_per_m: float, price_output_per_m: float) -> float:
    """USD spent on these rows: prompt and completion tokens times their prices."""
    prompt = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion = sum(int(row.get("completion_tokens") or 0) for row in rows)
    return round((prompt * price_input_per_m + completion * price_output_per_m) / 1_000_000, 6)


def summarize_rows(rows: list[dict], prices: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Aggregate metrics for a list of per-question rows.

    ``prices`` is ``(input, output)`` in USD per million tokens, used only for
    the ``cost_usd`` of the block; the token counts are always summed.
    """
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    abstained = [row for row in rows if row["abstain"]]
    true_positive = sum(1 for row in abstained if not row["answerable"])
    false_positive = sum(1 for row in abstained if row["answerable"])
    false_negative = sum(1 for row in unanswerable if not row["abstain"])

    retrieval = [row["retrieval_ms"] for row in rows]
    llm = [row["llm_ms"] for row in rows if row["llm_ms"]]
    tokens = [row["tokens"] for row in rows]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in rows)

    reasons: dict[str, int] = {}
    for row in abstained:
        reasons[row["reason"] or "unknown"] = reasons.get(row["reason"] or "unknown", 0) + 1

    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answered": sum(1 for row in answerable if not row["abstain"]),
        "answer_rate_answerable": ratio(sum(1 for row in answerable if not row["abstain"]), len(answerable)),
        "abstention": {
            "abstained_total": len(abstained),
            "precision": ratio(true_positive, true_positive + false_positive),
            "recall": ratio(true_positive, true_positive + false_negative),
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "reasons": reasons,
        },
        "citations": {
            "valid": sum(row["citations_valid"] for row in rows),
            "total": sum(row["citations_total"] for row in rows),
            "validity_rate": ratio(
                sum(row["citations_valid"] for row in rows), sum(row["citations_total"] for row in rows)
            ),
            "sentences_total": sum(row["sentences_total"] for row in rows),
            "sentences_with_valid_citation": sum(row["sentences_with_valid"] for row in rows),
            "sentence_citation_rate": ratio(
                sum(row["sentences_with_valid"] for row in rows), sum(row["sentences_total"] for row in rows)
            ),
        },
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": sum(tokens),
            "mean_per_question": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
        },
        "cost_usd": cost_usd(rows, *prices),
        "latency_ms": {
            "retrieval": {
                "median": round(percentile(retrieval, 0.5), 1),
                "p95": round(percentile(retrieval, 0.95), 1),
            },
            "llm": {
                "median": round(percentile(llm, 0.5), 1),
                "p95": round(percentile(llm, 0.95), 1),
            },
        },
    }


def run_generate(
    questions: list[dict],
    *,
    store,
    embedder,
    llm: ChatModel,
    config: Config,
    limit: int | None = None,
    remote=None,
    thresholds: Thresholds | None = None,
    log=None,
) -> dict:
    """Answer every question (concurrency 1) and return the report dict.

    ``remote`` turns the optional remote retrieval parts on (see
    :mod:`retrieval.remote`) and ``thresholds`` is the pair read once here, so
    each answer is compared with the threshold of the index its search used.
    Without ``remote`` the run is local and the report is the local one.  The
    counters of ``remote`` are the run's remote cost, so it is built for it.
    """
    table = thresholds if thresholds is not None else load_thresholds()
    selected = questions[:limit] if limit else questions
    rows: list[dict] = []
    started = time.perf_counter()
    for position, question in enumerate(selected, start=1):
        answer = answer_question(
            question["question"],
            question.get("lang"),
            config=config,
            store=store,
            embedder=embedder,
            llm=llm,
            k=K,
            thresholds=table,
            use_threshold=table.active,
            remote=remote,
        )
        row = {
            "id": question["id"],
            "lang": question["lang"],
            "question": question["question"],
            "answerable": bool(question["answerable"]),
            "abstain": bool(answer["abstain"]),
            "reason": answer["reason"],
            "outcome": answer.get("outcome"),
            # ``remote`` only when the remote embedding of a query really worked.
            "embedding": answer["embedding"],
            "n_sentences": len(answer["sentences"]),
            "citations_valid": answer["stats"]["citations_valid"],
            "citations_total": answer["stats"]["citations_total"],
            "sentences_total": answer["stats"]["sentences_total"],
            "sentences_with_valid": answer["stats"]["sentences_with_valid_citation"],
            "prompt_tokens": answer["prompt_tokens"],
            "completion_tokens": answer["completion_tokens"],
            "tokens": answer["prompt_tokens"] + answer["completion_tokens"],
            "retrieval_ms": answer["retrieval_ms"],
            "llm_ms": answer["llm_ms"],
            "signals": {name: round(value, 6) for name, value in answer["signals"].items()},
            "cited_urls": [source["url"] for source in answer["sources"]],
            # Kept per question so ``web.record`` can replay a real answer
            # (never a mock one) without calling the model again.
            "sentences": [
                {
                    "text": sentence["text"],
                    "citations": [
                        {"n": int(citation["n"]), "quote": citation["quote"]}
                        for citation in sentence["citations"]
                    ],
                }
                for sentence in answer["sentences"]
            ],
            "sources": [
                {"n": int(source["n"]), "url": source["url"], "title": source["title"]}
                for source in answer["sources"]
            ],
        }
        rows.append(row)
        if log:
            log(
                f"[{position:>2}/{len(selected)}] {row['id']:<4} {row['lang']} "
                f"abstain={str(row['abstain']):<5} reason={str(row['reason']):<12} "
                f"sentences={row['n_sentences']} citations={row['citations_valid']}/{row['citations_total']} "
                f"tokens={row['tokens']}"
            )

    languages = sorted({row["lang"] for row in rows})
    prices = (config.llm_price_input_per_m, config.llm_price_output_per_m)
    summary = summarize_rows(rows, prices)
    remote_run = bool(remote is not None and remote.active)
    remote_stats = remote.stats if remote_run else None
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.perf_counter() - started, 1),
        # The threshold of the index this run compared its searches against.
        "threshold": table.for_index("remote" if remote_run else "local"),
        "config": config_block(config, summary, table, remote if remote_run else None),
        "summary": summary,
        "by_lang": {
            lang: summarize_rows([row for row in rows if row["lang"] == lang], prices)
            for lang in languages
        },
        "questions": rows,
    }
    if remote_stats is not None:
        report["remote"] = remote_stats.as_dict()
    return report


def config_block(config: Config, summary: dict, thresholds: Thresholds, remote=None) -> dict:
    """The public ``config`` of a report, plus the remote run when there is one.

    A local run keeps the five public settings; a run with remote parts adds
    which of them were on (last path segment of each model), both thresholds and
    the cost split between the model and the remote calls.  No endpoint, path or
    provider route is ever added.
    """
    block = config.public()
    if remote is None:
        return block
    block["retrieval_remote"] = remote.describe()
    block["thresholds"] = thresholds.public()
    block["cost_usd"] = {
        "llm": round(float(summary["cost_usd"]), 6),
        "remote": round(float(remote.stats.cost_usd), 6),
        "total": round(float(summary["cost_usd"]) + float(remote.stats.cost_usd), 6),
    }
    return block


def public_config(raw: dict) -> dict:
    """Reduce a serialised ``config`` block (old or new shape) to the public one.

    Accepts a :meth:`Config.public` dict as-is and also a report written before
    the endpoint and the paths were dropped: the model keeps only the part after
    the last ``/`` and unknown keys are ignored.  The remote-run keys
    (``retrieval_remote``, ``thresholds``, the cost split) are kept when the
    report has them, with every model name reduced the same way.
    """
    model = str(raw.get("llm_model") or "")
    block = {
        "llm_model": model.rsplit("/", 1)[-1],
        "llm_price_input_per_m": float(raw.get("llm_price_input_per_m") or 0.0),
        "llm_price_output_per_m": float(raw.get("llm_price_output_per_m") or 0.0),
        "budget_usd_per_month": float(raw.get("budget_usd_per_month") or 0.0),
        "generation": bool(raw.get("generation", True)),
    }
    remote = raw.get("retrieval_remote")
    if isinstance(remote, dict):
        parts = {
            name: bool(remote.get(name))
            for name in ("embeddings", "rerank", "translate")
        }
        for name in ("embed_model", "rerank_model", "translate_model"):
            parts[name] = str(remote.get(name) or "").rsplit("/", 1)[-1]
        block["retrieval_remote"] = parts
    thresholds = raw.get("thresholds")
    if isinstance(thresholds, dict):
        block["thresholds"] = {
            name: None
            if not isinstance(value, dict)
            else {"signal": value.get("signal"), "value": value.get("value")}
            for name, value in thresholds.items()
        }
    cost = raw.get("cost_usd")
    if isinstance(cost, dict):
        block["cost_usd"] = {
            name: round(float(cost.get(name) or 0.0), 6) for name in ("llm", "remote", "total")
        }
    return block


def refresh_report(report: dict) -> dict:
    """Rebuild ``config``, ``summary`` and ``by_lang`` of a stored report.

    Uses only the rows already in the file, so the per-question answers,
    sentences and timings are copied verbatim and no model is called.  Meant for
    reports written before the public ``config`` and the cost were added.
    """
    rows = report.get("questions") or []
    config = public_config(report.get("config") or {})
    prices = (config["llm_price_input_per_m"], config["llm_price_output_per_m"])
    languages = sorted({row["lang"] for row in rows})
    summary = summarize_rows(rows, prices)
    if "cost_usd" in config:
        # The model part is repriced from the rows, the remote one is not.
        config["cost_usd"]["llm"] = round(float(summary["cost_usd"]), 6)
        config["cost_usd"]["total"] = round(
            config["cost_usd"]["llm"] + config["cost_usd"]["remote"], 6
        )
    refreshed = dict(report)
    refreshed["config"] = config
    refreshed["summary"] = summary
    refreshed["by_lang"] = {
        lang: summarize_rows([row for row in rows if row["lang"] == lang], prices)
        for lang in languages
    }
    return refreshed


def report_path(when: str | None = None, mock: bool = False, remote: bool = False) -> Path:
    stamp = when or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    suffix = "-generate-mock.json" if mock else f"-generate{REMOTE_SUFFIX if remote else ''}.json"
    return REPORTS_DIR / f"{stamp}{suffix}"


def write_report(
    report: dict,
    mock: bool = False,
    remote: bool = False,
    out: Path | str | None = None,
) -> Path:
    """Write the report; ``out`` wins over the dated name of the run's kind."""
    path = Path(out) if out is not None else report_path(mock=mock, remote=remote)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def print_summary(report: dict) -> None:
    summary = report["summary"]
    abstention = summary["abstention"]
    citations = summary["citations"]
    tokens = summary["tokens"]
    latency = summary["latency_ms"]

    print("summary")
    print(f"  questions: {summary['questions']} ({summary['answerable']} answerable, {summary['unanswerable']} not)")
    print(f"  answered (answerable): {summary['answered']}/{summary['answerable']} ({summary['answer_rate_answerable']})")
    print(
        f"  abstention: precision={abstention['precision']} recall={abstention['recall']} "
        f"(tp={abstention['true_positive']} fp={abstention['false_positive']} fn={abstention['false_negative']})"
    )
    print(f"  abstain reasons: {abstention['reasons']}")
    print(
        f"  citations: {citations['valid']}/{citations['total']} valid ({citations['validity_rate']}); "
        f"sentences with a valid citation: {citations['sentences_with_valid_citation']}/{citations['sentences_total']} "
        f"({citations['sentence_citation_rate']})"
    )
    print(
        f"  tokens: input={tokens['prompt']} output={tokens['completion']} total={tokens['total']} "
        f"mean/question={tokens['mean_per_question']} cost=${summary['cost_usd']:.6f}"
    )
    print(
        f"  latency: retrieval median={latency['retrieval']['median']}ms p95={latency['retrieval']['p95']}ms; "
        f"llm median={latency['llm']['median']}ms p95={latency['llm']['p95']}ms"
    )
    cost = report.get("config", {}).get("cost_usd")
    if isinstance(cost, dict):
        print(
            f"  cost: llm=${cost['llm']:.6f} remote=${cost['remote']:.6f} total=${cost['total']:.6f}"
        )
    remote = report.get("remote")
    if isinstance(remote, dict):
        print(
            f"  remote calls: {remote['calls']} (errors={remote['errors']} fallbacks={remote['fallbacks']})"
        )
    for lang in sorted(report["by_lang"]):
        block = report["by_lang"][lang]["abstention"]
        print(
            f"  [{lang}] answer rate={report['by_lang'][lang]['answer_rate_answerable']} "
            f"abstain precision={block['precision']} recall={block['recall']}"
        )
