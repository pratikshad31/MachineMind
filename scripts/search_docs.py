
import argparse

from machinemind.rag.retriever import retrieve


def main():
    parser = argparse.ArgumentParser(
        description="Search the MachineMind document collection."
    )

    parser.add_argument(
        "query",
        nargs="+",
        help="Question or search query",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--machine-type",
        type=str,
        default=None,
    )

    args = parser.parse_args()
    query = " ".join(args.query)

    result = retrieve(
        query=query,
        top_k=args.top_k,
        machine_type=args.machine_type,
    )

    print("\nQuery:", result["query"])
    print("Best similarity:", round(result["best_similarity"], 4))
    print("Sufficient documentation:", result["sufficient"])

    if not result["results"]:
        print("\nNo sufficiently relevant documents found.")
        return

    for index, item in enumerate(result["results"], start=1):
        citation = item["citation"]

        print(f"\nResult {index}")
        print("Similarity:", round(item["similarity"], 4))
        print("Document ID:", citation["doc_id"])
        print("Title:", citation["title"])
        print("Section:", citation["section"])
        print("Page:", citation["page"])
        print("Text:", item["text"])


if __name__ == "__main__":
    main()
