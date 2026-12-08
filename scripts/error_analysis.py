from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, REPORTS_DIR
from src.data import load_corpus, load_qrels, load_queries


def _doc_title(corpus: dict[str, dict[str, str]], doc_id: str) -> str:
    doc = corpus.get(doc_id)
    if not doc:
        return f"[{doc_id}] (missing)"
    title = doc["title"].strip() or "(no title)"
    return f"`{doc_id}` — {title}"


def generate_error_analysis(
    eval_results_path: Path = REPORTS_DIR / "eval_results.json",
    data_dir: Path = DATA_DIR,
    output_path: Path = REPORTS_DIR / "error_cases.md",
) -> Path:
    """Generate reports/error_cases.md with 3 diagnostic error analysis sections."""
    with eval_results_path.open("r", encoding="utf-8") as f:
        eval_data: dict[str, Any] = json.load(f)

    corpus = load_corpus(data_dir)
    queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split="test")

    per_query = eval_data["per_query"]
    hr25 = per_query["hybrid_rerank_25"]
    lexical = per_query["lexical"]
    dense = per_query["dense"]

    lines: list[str] = [
        "# Error Analysis — BEIR SciFact (Test Split)",
        "",
        f"Generated from `{eval_results_path.as_posix()}` "
        f"({eval_data['metadata']['query_count']} queries, "
        f"{eval_data['metadata']['doc_count']} documents).",
        "",
    ]

    # Section 1: Top 5 worst queries for hybrid_rerank_25
    lines.append("## 1. Top 5 Worst Queries for `hybrid_rerank_25` (Lowest nDCG@10)")
    lines.append("")
    worst_hr25 = sorted(hr25.items(), key=lambda kv: (kv[1]["ndcg_10"], kv[0]))[:5]
    for rank, (qid, metrics) in enumerate(worst_hr25, start=1):
        q_text = queries.get(qid, "")
        gold_ids = sorted(qrels.get(qid, {}).keys())
        pred_ids = metrics["top_10_ids"][:3]

        lines.append(
            f"### {rank}. Query `{qid}` (nDCG@10 = {metrics['ndcg_10']:.4f}, "
            f"Recall@10 = {metrics['recall_10']:.4f})"
        )
        lines.append(f"- **Query:** {q_text}")
        lines.append(
            "- **Relevant (qrels):** " + "; ".join(_doc_title(corpus, d) for d in gold_ids)
        )
        lines.append("- **Top-3 Predicted (`hybrid_rerank_25`):**")
        for idx, doc_id in enumerate(pred_ids, start=1):
            lines.append(f"  {idx}. {_doc_title(corpus, doc_id)}")
        lines.append("")

    # Section 2: Top 3 queries where lexical beats dense by the largest margin
    lines.append("## 2. Top 3 Queries Where `lexical` Outperforms `dense` (Max `lexical - dense`)")
    lines.append("")
    lex_over_dense = sorted(
        (
            (qid, lexical[qid]["ndcg_10"] - dense[qid]["ndcg_10"])
            for qid in lexical
            if qid in dense
        ),
        key=lambda item: (-item[1], item[0]),
    )[:3]
    for rank, (qid, delta) in enumerate(lex_over_dense, start=1):
        q_text = queries.get(qid, "")
        gold_ids = sorted(qrels.get(qid, {}).keys())
        lines.append(
            f"### {rank}. Query `{qid}` (`lexical` = {lexical[qid]['ndcg_10']:.4f}, "
            f"`dense` = {dense[qid]['ndcg_10']:.4f}, delta = +{delta:.4f})"
        )
        lines.append(f"- **Query:** {q_text}")
        lines.append(
            "- **Relevant (qrels):** " + "; ".join(_doc_title(corpus, d) for d in gold_ids)
        )
        lines.append("- **Top-3 Predicted (`lexical`):**")
        for idx, doc_id in enumerate(lexical[qid]["top_10_ids"][:3], start=1):
            lines.append(f"  {idx}. {_doc_title(corpus, doc_id)}")
        lines.append("- **Top-3 Predicted (`dense`):**")
        for idx, doc_id in enumerate(dense[qid]["top_10_ids"][:3], start=1):
            lines.append(f"  {idx}. {_doc_title(corpus, doc_id)}")
        lines.append("")

    # Section 3: Top 3 queries where dense beats lexical by the largest margin
    lines.append("## 3. Top 3 Queries Where `dense` Outperforms `lexical` (Max `dense - lexical`)")
    lines.append("")
    dense_over_lex = sorted(
        (
            (qid, dense[qid]["ndcg_10"] - lexical[qid]["ndcg_10"])
            for qid in dense
            if qid in lexical
        ),
        key=lambda item: (-item[1], item[0]),
    )[:3]
    for rank, (qid, delta) in enumerate(dense_over_lex, start=1):
        q_text = queries.get(qid, "")
        gold_ids = sorted(qrels.get(qid, {}).keys())
        lines.append(
            f"### {rank}. Query `{qid}` (`dense` = {dense[qid]['ndcg_10']:.4f}, "
            f"`lexical` = {lexical[qid]['ndcg_10']:.4f}, delta = +{delta:.4f})"
        )
        lines.append(f"- **Query:** {q_text}")
        lines.append(
            "- **Relevant (qrels):** " + "; ".join(_doc_title(corpus, d) for d in gold_ids)
        )
        lines.append("- **Top-3 Predicted (`dense`):**")
        for idx, doc_id in enumerate(dense[qid]["top_10_ids"][:3], start=1):
            lines.append(f"  {idx}. {_doc_title(corpus, doc_id)}")
        lines.append("- **Top-3 Predicted (`lexical`):**")
        for idx, doc_id in enumerate(lexical[qid]["top_10_ids"][:3], start=1):
            lines.append(f"  {idx}. {_doc_title(corpus, doc_id)}")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main() -> None:
    out = generate_error_analysis()
    print(f"Wrote error analysis to {out.resolve()}")


if __name__ == "__main__":
    main()
