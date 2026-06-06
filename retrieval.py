"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.

Methodology (canonical — autograder enforces):
- recall@k: gold_doc_id in top_k_returned_ids; mean over all queries.
- MRR: 1-indexed position of gold_doc_id in returned list of length 10;
  1/rank if found, 0 if not; mean over all queries.
- Hybrid alpha: 0.5 for the base assignment.
- Top-k for retrieval calls during evaluation: k=10; recall@5 is the top-5
  slice of those 10. One retrieval call per query.
"""

import json
from typing import Callable

import weaviate
import json
CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:
    """Create the Post class in Weaviate.

    Properties:
      - doc_id (text, filterable): globally-unique "{subset}:{post_id}"
      - subset (text, filterable): one of "programmers" / "webmasters" / "android"
      - title (text, BM25-indexed)
      - question_text (text, BM25-indexed)
      - answer_text (text, BM25-indexed)
      - text (text, stored — NOT BM25-indexed; double-counts otherwise)

    Class-level config:
      - vectorizer: "none" (we supply vectors externally)
      - vectorIndexConfig: {"distance": "cosine"}

    If the class already exists, delete it first (so re-running create_schema
    on an existing index is idempotent).

    The BM25 retrieval surface is the three BM25-indexed properties; `text`
    exists as the unified dense-embedding source and a backward-compat
    "full doc" view but does not participate in BM25.
    """
    # TODO: if the class exists, delete it
    # TODO: build the class definition dict with the 6 properties above
    # TODO: client.schema.create_class(class_def)
    if client.schema.exists(CLASS_NAME):
        client.schema.delete_class(CLASS_NAME)

    class_def = {
        "class": CLASS_NAME,
        "vectorizer": "none",
        "vectorIndexConfig": {
            "distance": "cosine"
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field"
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word"
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word"
            }
        ]
    }

    client.schema.create_class(class_def)


def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:
    """Embed and ingest the corpus into the Post class.

    For each line in `corpus_path` (JSONL, one document per line):
      - Embed `row["text"]` with `embedder.encode(...)` (returns a numpy array)
      - Add a Weaviate object with vector=qv.tolist() and all 6 properties
        populated from the row.

    Use `client.batch` for efficiency. Call `client.batch.flush()` (or use
    a `with client.batch as batch:` context) so the final batch commits.

    Returns the count of ingested objects (verify via Aggregate query, or
    simply track count as you ingest).
    """
    # TODO: load the corpus from corpus_path (JSONL)
    # TODO: batch-embed the texts (model.encode(texts, batch_size=64) for speed)
    # TODO: ingest each row with vector + all 6 properties
    # TODO: flush the batch and return the count
    rows = []
    texts = []
    count = 0

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.append(row)
            texts.append(row["text"])

    embeddings = embedder.encode(texts, batch_size=64)

    with client.batch as batch:
        for row, vec in zip(rows, embeddings):
            properties = {
                "doc_id": row["id"],
                "subset": row["subset"],
                "title": row["title"],
                "question_text": row["question_text"],
                "answer_text": row["answer_text"],
                "text": row["text"]
            }

            batch.add_data_object(
                data_object=properties,
                class_name=CLASS_NAME,
                vector=vec.tolist()
            )
            count += 1

        

    return count


def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:
    """BM25 retrieval. Return ordered list of doc_id strings, length <= k.

    Use:
        client.query.get("Post", ["doc_id"]).with_bm25(query=query).with_limit(k).do()
    """
    # TODO: run the BM25 query; extract doc_id values from response
    result = (
        client.query
        .get("Post", ["doc_id"])
        .with_bm25(query=query)
        .with_limit(k)
        .do()
    )

    docs = result["data"]["Get"]["Post"]

    return [d["doc_id"] for d in docs]


def dense_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dense retrieval. Embed the query with the same embedder used at ingest.

    Use:
        client.query.get("Post", ["doc_id"]).with_near_vector({"vector": qv}).with_limit(k).do()
    """
    # TODO: embed the query (qv = embedder.encode(query).tolist())
    # TODO: run the near_vector query; extract doc_id values
    qv = embedder.encode(query).tolist()

    result = (
        client.query
        .get("Post", ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )

    docs = result["data"]["Get"]["Post"]

    return [d["doc_id"] for d in docs]


def hybrid_search(client: weaviate.Client, query: str, k: int, embedder, alpha: float = 0.5) -> list[str]:
    """Hybrid retrieval. alpha=0.5 is the canonical mix for the base assignment.

    Use:
        client.query.get("Post", ["doc_id"]).with_hybrid(query=query, vector=qv, alpha=alpha).with_limit(k).do()
    """
    # TODO: embed the query, run hybrid, extract doc_id values
    qv = embedder.encode(query).tolist()

    result = (
        client.query
        .get("Post", ["doc_id"])
        .with_hybrid(
            query=query,
            vector=qv,
            alpha=alpha
        )
        .with_limit(k)
        .do()
    )

    docs = result["data"]["Get"]["Post"]

    return [d["doc_id"] for d in docs]


def evaluate_retriever(eval_path: str, search_fn: Callable, k_values=(5, 10)) -> dict:
    """Evaluate a retriever against the labeled set.

    For each (query, gold_doc_id, query_type) row:
      - Call search_fn(query, k=max(k_values))  # one call per query
      - Compute hit@5 (gold in top-5) and hit@10 (gold in top-10)
      - Compute MRR contribution: 1/rank (1-indexed) if gold in top-10, else 0

    Return:
        {
          "recall@5": <mean hit@5>,
          "recall@10": <mean hit@10>,
          "mrr": <mean MRR>,
          "by_type": {  # REQUIRED — used in the comparison brief
            "factoid": {"recall@5": ..., "recall@10": ..., "mrr": ...},
            "paraphrastic": {"recall@5": ..., "recall@10": ..., "mrr": ...}
          }
        }
    """
    # TODO: load eval_path (JSONL); iterate rows
    # TODO: for each row, call search_fn(query, k=max(k_values)); compute hit@5/hit@10/MRR
    # TODO: aggregate across all rows; also split by query_type into by_type
    with open(eval_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    total_r5 = 0
    total_r10 = 0
    total_mrr = 0

    by_type = {
        "factoid": {"r5": 0, "r10": 0, "mrr": 0, "n": 0},
        "paraphrastic": {"r5": 0, "r10": 0, "mrr": 0, "n": 0}
    }

    top_k = max(k_values)

    for row in rows:
        results = search_fn(row["query"], k=top_k)
        gold = row["gold_doc_id"]
        qtype = row["query_type"]

        hit5 = 1 if gold in results[:5] else 0
        hit10 = 1 if gold in results[:10] else 0

        try:
            rank = results.index(gold) + 1
            mrr = 1 / rank
        except ValueError:
            mrr = 0

        total_r5 += hit5
        total_r10 += hit10
        total_mrr += mrr

        if qtype in by_type:
            by_type[qtype]["r5"] += hit5
            by_type[qtype]["r10"] += hit10
            by_type[qtype]["mrr"] += mrr
            by_type[qtype]["n"] += 1

    n = len(rows)

    final_by_type = {}
    for t, c in by_type.items():
        if c["n"] == 0:
            continue
        final_by_type[t] = {
            "recall@5": c["r5"] / c["n"],
            "recall@10": c["r10"] / c["n"],
            "mrr": c["mrr"] / c["n"]
        }

    return {
        "recall@5": total_r5 / n,
        "recall@10": total_r10 / n,
        "mrr": total_mrr / n,
        "by_type": final_by_type
    }
