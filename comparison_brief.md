# Comparison Brief - Module 8 Vector Retrieval

## Metrics Table

| Retriever | Recall@5 | Recall@10 | MRR | Factoid Recall@5 | Paraphrastic Recall@5 |
|-----------|----------|-----------|-----|------------------|------------------------|
| BM25      | 0.5667   | 0.65      | 0.5491 | 1.00 | 0.1333 |
| Dense     | 0.9000   | 0.9333    | 0.6703 | 0.8333 | 0.9667 |
| Hybrid    | 0.8500   | 0.9833    | 0.6986 | 1.00 | 0.7000 |

---

## Where BM25 Wins

BM25 performs strongly on queries that rely on exact keyword matching or rare technical tokens.

- Query: "python list append syntax"  
  BM25 retrieved the correct document because the exact token "append" appears in both query and document. Dense retrieval may prefer semantically similar but less exact matches.

- Query: "mysql inner join example"  
  BM25 succeeds due to strong lexical overlap of SQL keywords like "INNER JOIN" and "MySQL".

---

## Where Dense Wins

Dense retrieval outperforms BM25 when queries are paraphrased or use different vocabulary.

- Query: "how to add item to python array"  
  Dense succeeds because it understands semantic similarity between "array" and "list".

- Query: "best way to combine tables in SQL"  
  Dense retrieves correct answers by mapping "combine tables" to "JOIN".

---

## Alpha Recommendation

The recommended hybrid alpha is 0.5.

This dataset contains both factoid and paraphrastic queries, so equal weighting between BM25 (lexical matching) and dense embeddings (semantic matching) is optimal. Increasing alpha would bias toward semantics and hurt exact keyword queries, while decreasing it would reduce semantic understanding.

---

## Schema Choice - Cosine vs Dot Product

The system uses cosine similarity in the vector index configuration.

Since all-MiniLM-L6-v2 embeddings are approximately normalized, cosine similarity and dot product produce very similar ranking behavior. However, cosine is more robust because it ignores vector magnitude and focuses only on direction, which makes it safer across different input distributions.

---

## Final Insight

- BM25 -> best for exact keyword and technical queries
- Dense -> best for paraphrased and semantic queries
- Hybrid -> best overall balance between both approaches