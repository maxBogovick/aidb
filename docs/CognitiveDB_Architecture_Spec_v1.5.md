# CognitiveDB Architecture Specification v1.5

Date: 2026-02-27  
Status: Implementation Draft (Revised after deep architecture review)  
Owner: Core Engine Team

## 1. Executive Summary

CognitiveDB is a specialized **Retrieval Kernel for AI applications**, not a general-purpose database.

The product objective is to provide:
1. High-quality Graph + Vector retrieval.
2. Deterministic token-budget context assembly.
3. Provenance-first outputs for citation and traceability.

This document defines the production architecture and removes high-risk scope that does not belong in database core.

## 2. Product Scope

### 2.1 In Scope (Permanent)

1. Segment-based storage engine with WAL, immutable segments, and compaction.
2. Graph + Vector retrieval with typed metadata filtering.
3. Query planner/executor with explain output.
4. Token-aware context assembly using precomputed token counts.
5. Provenance map and retrieval trace for each response.
6. CDC/event stream for external memory pipelines.
7. Multi-tenant isolation, auth, and audit-ready observability.

### 2.2 Out of Scope (Permanent)

1. KV-cache offloading of GPU tensor state.
2. Built-in calls to external LLM APIs from the database runtime.
3. Redis-style general ephemeral cache subsystem.
4. Full SQL OLTP engine.
5. Full distributed ACID transactions across arbitrary entities.

## 3. Core Design Decisions

1. **Document is a Node kind.** There is no separate document table in core storage.
2. **Primary Key Index is authoritative.** `NodeId -> latest state location` is resolved via mmap-friendly PK index, not by segment min/max ranges.
3. **Vector and State lifecycles are separated.** Vector data is immutable and updated rarely; graph/metadata/payload state is mutable.
4. **Token counts are ingest-time artifacts.** Runtime assembly does not batch-tokenize thousands of candidates.
5. **Graph expansion is budgeted.** Hard limits prevent supernode fan-out collapse.
6. **Deletes are tombstone-based.** Physical cleanup is compaction-only.
7. **Late binding of edges is supported.** Dangling edges are legal and resolved when/if target nodes appear.
8. **Snapshot roots are immutable.** Compaction swaps root pointers via atomic publish, with epoch-based readers.
9. **Segment fan-in is bounded.** Query may read only a capped number of vector segments; ingest is throttled when compaction falls behind.
10. **Span-first assembly is mandatory.** Packing prioritizes continuous spans, not isolated chunks.
11. **Chunk payloads are atomic in assembly.** v1 never trims chunk text in-place to fit budget.
12. **Tenant isolation is physical in ANN.** Vector indexes are partitioned by `tenant_id` (and collection/model space).

## 4. Data Model

## 4.1 Unified Node Model

Every knowledge object is a `Node`, including documents, chunks, summaries, and facts.

Required node fields:
1. `node_id` (external stable ID)
2. `tenant_id`
3. `collection_id`
4. `kind` (`document`, `chunk`, `fact`, `summary`, `event`)
5. `version`
6. `created_at_ms`, `updated_at_ms`
7. `parent_document_id` (required for non-document chunks)
8. `payload_ref` (text/blob reference)
9. `metadata_ref` (typed metadata columns)
10. `token_stats_inline`
11. `prev_node_id` / `next_node_id` (optional linear text neighbors)
12. `is_continuous_prev` / `is_continuous_next` (continuity guards for assembly)

## 4.2 Edge Model

Edges are directed and typed:
1. `PART_OF_DOCUMENT`
2. Domain-specific types (`causes`, `mentions`, `derived_from`, and others)

Required edge fields:
1. `src_node_id`
2. `dst_node_id`
3. `edge_type_id`
4. `weight`
5. `version`
6. `deleted` flag (logical delete)

## 4.3 Embedding Model

Each node may hold multiple embeddings, isolated by model space:
1. `model_space_id` (for example, `text-embedding-3-small@1536`)
2. `dim`
3. `vector_ref`

Embeddings from different model spaces are never mixed in one ANN index.

## 4.4 Token Stats Model

Token stats are inline with node metadata:
1. Compact array: `(tokenizer_profile_id: u8, token_count: u16|u32)`
2. At least one profile required at ingest.
3. Additional profiles can be added asynchronously.

No standalone token table is required in core path.

## 4.5 Edge Type Registry

`edge_type_id` is resolved through a global registry:
1. Clients submit symbolic names (`"causes"`, `"mentions"`).
2. Ingest resolves names to stable `u32` IDs.
3. Runtime engine stores and compares only numeric IDs.
4. Registry is versioned and loaded at startup into memory cache.
5. ID space is namespaced: reserved global range + tenant-local range.
6. ID reuse is forbidden once published.

## 4.6 Document Tombstone Model

Document deletion is logical and lazy:
1. Delete document writes one `DocumentTombstone(parent_document_id)` record.
2. Chunk-level cascade delete is not expanded synchronously in WAL.
3. Read path filters chunks by parent document tombstone.
4. Compaction performs physical cleanup of covered chunks.

## 5. Identity and Translation Layer

## 5.1 External vs Internal IDs

1. External API uses stable time-sortable `NodeId` (Snowflake/KSUID class).
2. Segment-local indexes use `LocalRowId (u32)` for cache efficiency.
3. Graph and ANN hot paths avoid wide ID scans through compact row maps and posting structures.
4. Time-sortable IDs are helpful for ingest locality, but not relied on as authoritative lookup.

## 5.2 Primary Key Index (Authoritative Locator)

The engine uses a persistent PK index as source of truth for latest state location.

Components:
1. `PKIndex` (LSM/B-Tree style, mmap-backed): `node_id -> (segment_id, local_row_id, version, deleted_flag)`.
2. `PKCache` (LRU): hot node locators for traversal locality.
3. Segment-local `node_id_to_row` indexes for validation and compaction rebuild.
4. Optional segment Bloom filters for negative checks.

Lookup flow:
1. Lookup `node_id` in `PKIndex` (or `PKCache`).
2. Resolve `(segment_id, local_row_id)` directly.
3. Read latest visible state row.
4. Cache locator for subsequent hops.

No per-hop full-segment probing is allowed.  
Segment min/max ranges are advisory only and never used as correctness boundary.

## 5.3 Snapshot Model (No Time-Travel in v1)

v1 supports manifest-generation snapshot isolation for request consistency only.

Rules:
1. A query pins one manifest generation for its full execution.
2. Compaction publishes a new generation without blocking current readers.
3. Historical `as_of` time-travel retrieval is out of scope for v1.

## 6. Storage Engine

## 6.1 Write Path

1. Validate schema, tenant, model space, and idempotency key.
2. Append operation to WAL.
3. Apply to memtable.
4. Acknowledge based on durability policy.
5. Flush memtable to immutable segment in background.
6. Persist periodic checkpoints for fast restart.

Durability modes:
1. `strong`: fsync WAL before ACK.
2. `batch`: group commit with bounded ACK delay.

## 6.2 Segment Layout

Storage is split into two planes with different mutation rates.

Vector plane (immutable, low-churn):
1. `vectors_<model_space>.f32`
2. `vector_nodeid_to_row.idx`
3. `ann_<tenant>_<collection>_<model_space>.idx`
4. Vector segment manifest and checksums

State plane (LSM, high-churn):
1. `state_rows.col` (payload, metadata, graph edges, lineage pointers)
2. `state_nodeid_to_row.idx`
3. `node_tombstones.bitset`
4. `document_tombstones.col`
5. `meta_bitmap.idx`

## 6.3 State Update Strategy (No Vector Rewrite)

To avoid vector write amplification:
1. Edge/metadata/payload updates write new state rows only.
2. PK index is updated to the newest state row location.
3. Existing vector row remains valid and is not rewritten.
4. Full node delete writes a state tombstone; document delete writes one document tombstone record.
5. Embedding changes are explicit operations and update vector plane asynchronously.

## 6.4 Compaction

Compaction responsibilities:
1. Merge state segments by policy.
2. Apply node and document tombstones.
3. Rebuild state indexes and metadata bitmaps.
4. Rebuild PK index deltas for compacted keys.
5. Build new snapshot root and manifest in background.
6. Write new manifest file with checksum.
7. Publish root pointer with atomic swap (CAS).
8. Readers use epoch-pinned snapshot until request completes.
9. Retire old snapshots via epoch-based reclamation (RCU style).

## 6.5 Crash Recovery

Startup recovery flow:
1. Load last valid manifest by checksum and generation number.
2. Rebuild snapshot root and PK index view from manifest.
3. Replay WAL records after manifest checkpoint into memtables/state index.
4. Re-open serving only after recovery watermark is reached.

Safety rules:
1. Queries must not observe partially published compaction results.
2. Manifest publish is single-writer and monotonic by generation.
3. Recovery is idempotent under repeated crash/restart cycles.

## 7. Index Strategy

## 7.1 Vector Index

1. HNSW exists only on immutable vector segments.
2. Fresh vectors in memtable are searched by brute-force flat distance (SIMD), not by transient HNSW.
3. ANN is physically partitioned by `tenant_id` + `collection_id` + `model_space_id`.
4. HNSW returns `node_id` candidates, not mutable state row IDs.
5. Candidate state is resolved through PK index to latest non-deleted state.
6. Segment preselection runs before ANN fan-in using recency tiers and routing hints.
7. Fresh segments get explicit priority during preselection.
8. Search coordinator gathers candidates only from bounded segments (`max_vector_segments_per_query`).
9. Coordinator uses bounded heaps (`max_candidates_per_segment`, `max_global_candidates`) to avoid OOM.
10. Tiered compaction keeps active segment count under read budget.
11. Write throttling is enabled when segment count exceeds threshold.
12. Long-term option: DiskANN-style index for very large corpora.

## 7.2 Graph Index

1. CSR-like out-adjacency on `LocalRowId`.
2. Edge-type selective access path.
3. Degree histograms for traversal guards.

## 7.3 Metadata Index

1. Typed schema registry controls indexed fields.
2. Roaring bitmaps or equivalent for categorical/tag filters.
3. Numeric range indexes for timestamp and numeric fields.

Raw untyped JSON scanning is not allowed in hot query path.

## 7.4 Full-Text Strategy for v1

v1 does not implement a custom lexical engine.

Options:
1. Vector + typed metadata retrieval is default.
2. If lexical search is required, integrate external engine (for example, Tantivy) as adapter.
3. Adapter results can be fused, but lexical indexing is not built from scratch in core v1.

## 8. Query Engine

## 8.1 Query Contract

A retrieval request must include:
1. `tenant_id`, `collection_id`
2. `model_space_id`
3. `seed_mode` (`vector`, `metadata`, `hybrid_adapter`)
4. `query_embedding` or `query_text` (depending on seed mode)
5. `filters`
6. Graph traversal budget
7. Token assembly budget
8. Optional `seed_policy` (`recency_bias`, `quality_bias`, `balanced`)

## 8.2 Execution Pipeline

1. Seed planner selects retrieval path from `seed_mode`.
2. Seed retrieval (`vector`, typed `metadata`, or hybrid via adapter) returns `node_id` candidates.
3. Resolve latest state rows via PK index.
4. Apply node tombstone and document tombstone filters.
5. Metadata pre-filter (where applicable).
6. Graph expansion from current state edges with strict budgets.
7. Candidate fusion and scoring.
8. Provenance construction.
9. Token-aware assembly.
10. Response serialization.

## 8.3 Graph Expansion Safety Controls

Hard limits:
1. `max_hops`
2. `max_degree_per_node`
3. `max_frontier_size`
4. `max_expanded_nodes`
5. `max_expanded_edges`
6. `latency_budget_ms`

Fallback behavior:
1. Weighted neighbor sampling or random-walk-with-restart on limit breach.
2. Early-stop with explicit explain diagnostics.

## 8.4 Scoring Model

Primary ranking flow:
1. Vector seeds define root relevance.
2. Expanded neighbors receive propagated score:
   `score_neighbor = score_root * edge_weight * hop_decay`
3. Optional adapter ranker can be fused with vector rank via RRF.
4. Graph is not treated as independent rank list for RRF by default.

Final score includes:
1. Root relevance or propagated relevance
2. Metadata match bonuses
3. Freshness modifiers
4. Redundancy penalties

## 9. Token-Aware Context Assembly

## 9.1 Ingest-Time Requirements

1. Token counts are precomputed at ingest.
2. Counts are stored inline in node metadata.
3. Profile versioning is explicit.

## 9.2 Assembly Algorithm

1. Candidate normalization and deduplication.
2. Anchor selection by relevance (`seed anchors`).
3. Span expansion around anchors using `prev_node_id` / `next_node_id` only when continuity flags are true and `parent_document_id` matches.
4. Span scoring (`utility / tokens`) with coherence bonus.
5. Budgeted packing over spans, not isolated chunks.
6. Diversity constraints across documents/subtopics.
7. Optional parent overscan:
   1. Follow `PART_OF_DOCUMENT` for summary context.
8. Output in deterministic section order.
9. Apply 0/1 packing: if a chunk does not fit fully, skip it and try smaller candidates.
10. Apply gap-break rule: if neighbor pointer resolves to missing/tombstoned chunk, stop span growth.

## 9.3 Assembly Guarantees

1. `used_tokens <= token_budget`
2. No orphan citation spans
3. Stable ordering under same snapshot and params
4. Continuous-span preference over disjoint single-chunk selection
5. Citation contract is `CitationRange {start_token, end_token, sources[]}`
6. Chunk payloads are atomic (no in-place trim in v1)
7. Span boundaries never cross deleted-gap discontinuities

## 10. Consistency and Semantics

## 10.1 Write Guarantees

1. Atomic state upsert for a knowledge unit (`node state + edges + metadata`) per request.
2. Idempotent retry using request key.
3. WAL-backed durability policy.
4. Embedding updates are explicit and versioned separately from state updates.

## 10.2 Read Guarantees

1. Snapshot read consistency by pinned manifest generation.
2. Node tombstones and document tombstones are respected at read time.
3. Snapshot generation pinned for whole request.

## 10.3 Edge Semantics

1. Dangling edges are allowed.
2. Missing target nodes are skipped during traversal/assembly.
3. Strict referential mode can be enabled per collection if needed.

## 10.4 Document Delete Semantics

1. `DeleteDocument` writes one logical document tombstone record.
2. No synchronous O(N) chunk deletion is required at write time.
3. Query path lazily filters chunks by `parent_document_id` tombstone state.
4. Compaction physically removes covered chunks and stale references.

## 11. API Surface

Mandatory APIs:
1. `UpsertKnowledgeUnit`
2. `SearchGraph`
3. `RetrieveAndAssemble`
4. `GetProvenance`
5. `ExplainQuery`
6. `SubscribeCDC`
7. `ListEdgeTypes` / `RegisterEdgeType` (admin-scoped)
8. `BatchUpsertKnowledgeUnit`
9. `GetTenantQuota` / `UpdateTenantQuota` (platform admin)
10. `DeleteDocument` (logical tombstone)

Transport:
1. gRPC as primary.
2. HTTP gateway for ecosystem compatibility.

`RetrieveAndAssemble` returns:
1. `assembled_text`
2. `used_tokens`, `budget_tokens`
3. `citations[]` as `CitationRange`
4. `trace_id`
5. `snapshot_generation`

## 12. CDC and External Memory Pipeline

Database responsibility:
1. Emit ordered change events.
2. Provide replay from offset/checkpoint.
3. Guarantee at-least-once delivery.

External pipeline responsibility:
1. Episodic to semantic consolidation with LLM calls.
2. Domain transformation and upsert back to CognitiveDB.

This separation keeps core query path deterministic and operationally safe.

## 13. Observability and Explainability

## 13.1 Metrics

1. Query p50/p95/p99 by stage
2. Segment count and compaction lag
3. Tombstone ratio
4. Graph expansion cutoff count
5. Token packing efficiency
6. Segment fan-in per query
7. Write throttle activation rate
8. PK index lookup latency and cache hit ratio
9. Tenant-partition ANN miss rate

## 13.2 Tracing

1. Retrieval trace ID in every response
2. Stage-level spans with timing and counters
3. Correlation to ingest and compaction events

## 13.3 Explain Output

`ExplainQuery` returns:
1. Physical plan
2. Applied budgets and cutoffs
3. Candidate counts per stage
4. Score decomposition for top results
5. Drop reasons (`filtered`, `deleted`, `over_budget`, `duplicate`)

## 14. Security and Multi-Tenancy

1. Hard tenant boundary in data layout and planner checks.
2. Token/JWT auth and role-based authorization.
3. Audit log for writes, admin operations, and sensitive reads.
4. Optional encryption at rest.
5. Per-tenant quotas: QPS, ingest bandwidth, storage bytes, and CDC lag limits.
6. Admission control rejects over-budget requests before expensive planning.
7. Query budget guardrails cap `token_budget`, `max_hops`, and frontier by tenant tier.
8. Background jobs (compaction/index rebuild) use fair-share scheduling across tenants.

## 15. SLO Targets (Single Node Reference)

1. `SearchGraph` p95 <= 80 ms on target workload.
2. `RetrieveAndAssemble` p95 <= 140 ms for 4k token budget.
3. Sustained ingest >= 20k nodes/sec (medium chunk profile).
4. Stable recall under tombstone churn with compaction policy in place.
5. Active vector segments read per query <= configured cap.

## 16. Benchmark Plan

1. Golden datasets with fixed relevance labels.
2. Offline metrics: Recall@K, nDCG, MRR, citation coverage.
3. Online metrics: answer acceptance rate and latency SLO compliance.
4. Dedicated stress suites:
   1. Supernode stress
   2. High tombstone churn
   3. Multi-model-space retrieval
   4. High state-churn with stable vectors (edge updates without vector rewrite)
   5. Tenant isolation recall (small-tenant-in-large-index scenario)
5. Recovery suites:
   1. Crash during compaction publish
   2. Crash during WAL group commit
   3. Repeated restart idempotency
6. Consistency suites:
   1. Snapshot-generation deterministic replay checks
   2. Dangling edge late-binding behavior
   3. `CitationRange` token offset integrity
   4. Assembly gap-break correctness on deleted/missing neighbors

## 17. Implementation Plan

Phase 1:
1. WAL + memtable + immutable segments
2. Primary key index (`node_id -> latest state location`) + cache
3. Typed metadata index and document tombstone filter

Phase 2:
1. Vector plane + state plane split
2. ANN per tenant/collection/model space + flat search for fresh vectors
3. `SearchGraph` + `ExplainQuery`

Phase 3:
1. Token stats ingest pipeline
2. `RetrieveAndAssemble` with continuity/gap-break policies
3. Provenance output and citation validation

Phase 4:
1. CDC stream and replay
2. Observability hardening
3. Performance tuning and regression gates

## 18. Non-Negotiable Invariants

1. No query stage may do unbounded graph expansion.
2. No hot-path index may use external `u128` IDs directly.
3. No runtime mass tokenization in retrieval hot path.
4. No external network calls from storage/query core.
5. Every assembled context must be provenance-addressable.
6. No stop-the-world global directory rewrite during compaction.
7. Query vector fan-in must respect configured segment cap.
8. No historical time-travel retrieval in v1.
9. Citation ranges must map to valid output token boundaries.
10. Chunk text is not partially trimmed in assembler v1.
11. PK index is authoritative for latest state lookup.
12. State-only updates must not rewrite vector plane data.
13. ANN partitions must enforce tenant/collection isolation.
14. Document delete must be logical O(1) tombstone write.

## 19. Open Engineering Questions

1. Final ANN implementation choice for v1 (`hnswlib-rs` variant vs native implementation).
2. PK index implementation trade-off (embedded LSM vs B-Tree with mmap pages).
3. Best default hop decay and expansion sampling policy per domain.
4. External full-text adapter contract (Tantivy integration boundaries).
5. Registry replication strategy for edge type dictionary in clustered mode.
6. Vector-plane re-embedding migration workflow and cutover safety.

## 20. Acceptance Criteria for v1 Release

1. All mandatory APIs are stable and versioned.
2. SLO targets are met on reference hardware and benchmark suite.
3. Explain output is sufficient for debugging ranking and latency.
4. Tombstone + compaction behavior passes long-run stability tests.
5. End-to-end CDC integration with external consolidation pipeline is validated.
6. Crash recovery tests pass for manifest and WAL failure scenarios.
7. Snapshot-generation replay returns deterministic identical results across restarts.
8. `CitationRange` validation passes on golden answer-pack dataset.
9. No-trim assembly rule passes atomic chunk tests.
10. State-only update workload shows no vector rewrite amplification.
11. Tenant-partition ANN recall passes small-tenant stress benchmark.
12. Document delete path performs single tombstone write (no eager cascade).
