
import json
from pathlib import Path

from machinemind.config import PROJECT_ROOT, MIN_SIMILARITY
from machinemind.rag.retriever import retrieve


EVAL_PATH = (
    PROJECT_ROOT / "tests" / "evaluation" / "rag_eval_set.json"
)


def load_eval_set():
    with EVAL_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_question(question, top_k=5, threshold=MIN_SIMILARITY):
    result = retrieve(
        query=question["question"],
        top_k=top_k,
        machine_type=question.get("machine_type"),
        min_similarity=threshold,
    )

    expected = set(question.get("relevant_doc_ids", []))

    retrieved_ids = []
    for item in result["results"]:
        doc_id = item["metadata"]["doc_id"]
        if doc_id not in retrieved_ids:
            retrieved_ids.append(doc_id)

    if expected:
        relevant_found = len(set(retrieved_ids) & expected)
        precision = relevant_found / max(len(retrieved_ids), 1)
        recall = relevant_found / len(expected)

        reciprocal_rank = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in expected:
                reciprocal_rank = 1.0 / rank
                break
    else:
        precision = 0.0
        recall = 0.0
        reciprocal_rank = 0.0

    return {
        "question_id": question["id"],
        "expected": sorted(expected),
        "retrieved": retrieved_ids,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "sufficient": result["sufficient"],
        "best_similarity": result["best_similarity"],
        "is_oos": question.get("is_oos", False),
    }


def main():
    evaluation_set = load_eval_set()

    answerable = [
        q for q in evaluation_set if not q.get("is_oos", False)
    ]

    out_of_scope = [
        q for q in evaluation_set if q.get("is_oos", False)
    ]

    results = [
        evaluate_question(question)
        for question in evaluation_set
    ]

    answerable_results = [
        r for r in results if not r["is_oos"]
    ]

    precision = sum(
        r["precision_at_k"] for r in answerable_results
    ) / max(len(answerable_results), 1)

    recall = sum(
        r["recall_at_k"] for r in answerable_results
    ) / max(len(answerable_results), 1)

    mrr = sum(
        r["reciprocal_rank"] for r in answerable_results
    ) / max(len(answerable_results), 1)

    threshold_results = []

    for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        threshold_output = [
            evaluate_question(q, threshold=threshold)
            for q in evaluation_set
        ]

        answerable_output = [
            r for r in threshold_output if not r["is_oos"]
        ]

        oos_output = [
            r for r in threshold_output if r["is_oos"]
        ]

        threshold_results.append({
            "threshold": threshold,
            "answerable_acceptance_rate": (
                sum(r["sufficient"] for r in answerable_output)
                / max(len(answerable_output), 1)
            ),
            "oos_rejection_rate": (
                sum(not r["sufficient"] for r in oos_output)
                / max(len(oos_output), 1)
            ),
        })

    report = {
        "evaluation_question_count": len(evaluation_set),
        "answerable_question_count": len(answerable),
        "out_of_scope_question_count": len(out_of_scope),
        "top_k": 5,
        "configured_threshold": MIN_SIMILARITY,
        "precision_at_5": precision,
        "recall_at_5": recall,
        "mrr": mrr,
        "threshold_sweep": threshold_results,
        "question_results": results,
    }

    report_path = PROJECT_ROOT / "reports" / "phase4_retrieval_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
