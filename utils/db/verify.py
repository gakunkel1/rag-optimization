from collections import defaultdict

from utils.db.mongo import mongo_client

DEFAULT_CHUNK_COLLECTIONS = {
    "fixed_size": "chunks_fixed_size",
    "recursive_char": "chunks_recursive_char",
    "semantic": "chunks_semantic",
}


def _summarize_chunks(col, expected_method: str) -> dict:
    """
    Group in MongoDB by document_id. Summarize chunk stats for verification.
    """
    pipeline = [
        {
            "$group": {
                "_id": "$document_id",
                "chunk_count": {"$sum": 1},
                "min_index": {"$min": "$chunk_index"},
                "max_index": {"$max": "$chunk_index"},
                "index_sum": {"$sum": "$chunk_index"},
                "methods": {"$addToSet": "$chunking_method"},
                "empty_chunks": {
                    "$sum": {"$cond": [{"$gt": ["$chunk_length", 0]}, 0, 1]}
                },
            }
        }
    ]

    summary = {}
    for doc in col.aggregate(pipeline, allowDiskUse=True):
        n = doc["chunk_count"]
        problems = []

        if doc["min_index"] != 0:
            problems.append(f"first chunk_index is {doc['min_index']}, expected 0")
        if doc["max_index"] != n - 1:
            problems.append(f"max chunk_index {doc['max_index']} != count-1 ({n - 1})")
        if doc["index_sum"] != n * (n - 1) // 2:
            problems.append("chunk_index sequence has gaps or duplicates")
        if doc["methods"] != [expected_method]:
            problems.append(f"unexpected chunking_method values: {doc['methods']}")
        if doc["empty_chunks"]:
            problems.append(f"{doc['empty_chunks']} chunk(s) with zero length")

        summary[doc["_id"]] = {"chunk_count": n, "problems": problems}

    return summary


def verify_chunk_coverage(
    db_name: str,
    corpus_collection: str = "corpus",
    chunk_collections: dict = None,
    errors_collection: str = "chunking_errors",
    verbose: bool = True,
    sample_size: int = 10,
) -> dict:
    """
    Confirm every document in the corpus has chunks in all three chunk
    collections, and that each document's chunks form a complete 0..n-1 run.
    """
    chunk_collections = chunk_collections if chunk_collections is not None else DEFAULT_CHUNK_COLLECTIONS
    db = mongo_client[db_name]

    corpus_ids = {d["_id"] for d in db[corpus_collection].find({}, {"_id": 1})}

    report = {
        "db": db_name,
        "corpus_count": len(corpus_ids),
        "by_method": {},
        "missing_any": [],
        "incomplete_any": [],
        "error_count": db[errors_collection].estimated_document_count(),
        "complete": False,
    }

    missing_counts = defaultdict(list)

    for method, collection_name in chunk_collections.items():
        summary = _summarize_chunks(db[collection_name], method)
        chunked_ids = set(summary)

        missing = sorted(corpus_ids - chunked_ids, key=str)
        orphaned = sorted(chunked_ids - corpus_ids, key=str)
        malformed = {
            doc_id: s["problems"]
            for doc_id, s in summary.items()
            if s["problems"]
        }

        report["by_method"][method] = {
            "collection": collection_name,
            "documents_with_chunks": len(chunked_ids),
            "total_chunks": sum(s["chunk_count"] for s in summary.values()),
            "missing": missing,
            "orphaned": orphaned,
            "malformed": malformed,
        }

        for doc_id in missing:
            missing_counts[doc_id].append(method)
        for doc_id in malformed:
            report["incomplete_any"].append((doc_id, method))

    report["missing_any"] = {
        doc_id: methods for doc_id, methods in missing_counts.items()
    }

    report["complete"] = (
        not report["missing_any"]
        and not report["incomplete_any"]
        and all(not m["orphaned"] for m in report["by_method"].values())
    )

    if verbose:
        _print_report(report, sample_size)

    return report


def _print_report(report: dict, sample_size: int) -> None:
    def sample(items):
        items = list(items)
        shown = ", ".join(str(i) for i in items[:sample_size])
        return shown + (f" ... (+{len(items) - sample_size} more)" if len(items) > sample_size else "")

    print(f"\nCorpus [{report['db']}]: {report['corpus_count']} documents")

    for method, m in report["by_method"].items():
        covered = m["documents_with_chunks"]
        pct = 100 * covered / report["corpus_count"] if report["corpus_count"] else 0
        print(
            f"\n  {method:<16} {covered}/{report['corpus_count']} documents "
            f"({pct:.2f}%), {m['total_chunks']} chunks"
        )
        if m["missing"]:
            print(f"    missing:   {sample(m['missing'])}")
        if m["orphaned"]:
            print(f"    orphaned:  {sample(m['orphaned'])}")
        if m["malformed"]:
            print(f"    malformed: {sample(m['malformed'])}")
            for doc_id, problems in list(m["malformed"].items())[:sample_size]:
                print(f"      {doc_id}: {'; '.join(problems)}")

    if report["error_count"]:
        print(f"\n  {report['error_count']} record(s) in the chunking_errors collection")

    print("\n  PASS: all documents chunked by all methods" if report["complete"]
          else "\n  FAIL: see above")


def create_verification_indexes(
    db_name: str,
    chunk_collections: dict = None,
) -> None:
    """
    Compound index to let verification pipeline use the index instead of scanning chunk_text.
    """
    chunk_collections = chunk_collections if chunk_collections is not None else DEFAULT_CHUNK_COLLECTIONS
    db = mongo_client[db_name]

    for collection_name in chunk_collections.values():
        db[collection_name].create_index(
            [
                ("document_id", 1),
                ("chunk_index", 1),
                ("chunking_method", 1),
                ("chunk_length", 1),
            ],
            name="verify_coverage_idx",
        )
        print(f"Created verify_coverage_idx on [{db_name}].[{collection_name}].")