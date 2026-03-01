use cdb_domain::{CollectionId, ModelSpaceId, NodeId, NodeState, TenantId};
use cdb_index::{VectorIndex, VectorQuery};
use cdb_storage::{SnapshotGeneration, StateStore, is_node_visible};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum SeedMode {
    Vector,
    Metadata,
    HybridAdapter,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphBudget {
    pub max_hops: usize,
    pub max_degree_per_node: usize,
    pub max_expanded_nodes: usize,
    pub hop_decay: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetrieveRequest {
    pub tenant_id: TenantId,
    pub collection_id: CollectionId,
    pub model_space_id: ModelSpaceId,
    pub seed_mode: SeedMode,
    pub query_embedding: Vec<f32>,
    pub top_k: usize,
    pub token_budget: u32,
    pub graph_budget: GraphBudget,
    pub metadata_filters: HashMap<String, String>,
    pub metadata_seed_ids: Vec<NodeId>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CitationRange {
    pub start_token: u32,
    pub end_token: u32,
    pub sources: Vec<NodeId>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetrieveResponse {
    pub assembled_text: String,
    pub used_tokens: u32,
    pub budget_tokens: u32,
    pub citations: Vec<CitationRange>,
    pub snapshot_generation: SnapshotGeneration,
}

#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    #[error("token budget must be > 0")]
    EmptyBudget,
    #[error(
        "tenant {tenant_id:?} exceeded token budget; requested={requested}, max_allowed={max_allowed}"
    )]
    BudgetExceeded {
        tenant_id: TenantId,
        requested: u32,
        max_allowed: u32,
    },
}

pub struct QueryEngine {
    state: Arc<dyn StateStore>,
    vectors: Arc<dyn VectorIndex>,
}

impl QueryEngine {
    const MAX_TOKEN_BUDGET: u32 = 16_384;

    pub fn new(state: Arc<dyn StateStore>, vectors: Arc<dyn VectorIndex>) -> Self {
        Self { state, vectors }
    }

    pub fn retrieve_and_assemble(
        &self,
        request: &RetrieveRequest,
    ) -> Result<RetrieveResponse, QueryError> {
        if request.token_budget == 0 {
            return Err(QueryError::EmptyBudget);
        }
        if request.token_budget > Self::MAX_TOKEN_BUDGET {
            return Err(QueryError::BudgetExceeded {
                tenant_id: request.tenant_id,
                requested: request.token_budget,
                max_allowed: Self::MAX_TOKEN_BUDGET,
            });
        }

        let snapshot_generation = self.state.current_snapshot_generation();
        let mut scores = self.seed_scores(request);
        self.expand_graph(request, &mut scores);

        let mut candidates = self.materialize_and_filter(request, &scores);
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (assembled_text, used_tokens, citations) = assemble_spans(
            &*self.state,
            request.tenant_id,
            request.token_budget,
            candidates,
        );

        Ok(RetrieveResponse {
            assembled_text,
            used_tokens,
            budget_tokens: request.token_budget,
            citations,
            snapshot_generation,
        })
    }

    fn seed_scores(&self, request: &RetrieveRequest) -> HashMap<NodeId, f32> {
        let mut scores = HashMap::<NodeId, f32>::new();

        match request.seed_mode {
            SeedMode::Vector | SeedMode::HybridAdapter => {
                let hits = self.vectors.search(&VectorQuery {
                    tenant_id: request.tenant_id,
                    collection_id: request.collection_id,
                    model_space_id: request.model_space_id,
                    query: request.query_embedding.clone(),
                    top_k: request.top_k,
                });
                for hit in hits {
                    scores.insert(hit.node_id, hit.score);
                }
            }
            SeedMode::Metadata => {}
        }

        for node_id in &request.metadata_seed_ids {
            scores.entry(*node_id).or_insert(0.8);
        }

        scores
    }

    fn expand_graph(&self, request: &RetrieveRequest, scores: &mut HashMap<NodeId, f32>) {
        if request.graph_budget.max_hops == 0 || scores.is_empty() {
            return;
        }

        let mut visited = HashSet::<NodeId>::new();
        let mut queue = VecDeque::<(NodeId, usize, f32)>::new();

        for (node_id, score) in scores.clone() {
            queue.push_back((node_id, 0, score));
            visited.insert(node_id);
        }

        while let Some((node_id, depth, parent_score)) = queue.pop_front() {
            if depth >= request.graph_budget.max_hops
                || visited.len() >= request.graph_budget.max_expanded_nodes
            {
                continue;
            }

            let edges = self.state.get_edges(node_id);
            for edge in edges
                .into_iter()
                .take(request.graph_budget.max_degree_per_node)
            {
                let propagated = parent_score
                    * edge.weight
                    * request.graph_budget.hop_decay.powi((depth + 1) as i32);
                let previous = scores.get(&edge.dst_node_id).copied().unwrap_or(f32::MIN);
                if propagated > previous {
                    scores.insert(edge.dst_node_id, propagated);
                }
                if visited.insert(edge.dst_node_id) {
                    queue.push_back((edge.dst_node_id, depth + 1, propagated));
                }
            }
        }
    }

    fn materialize_and_filter(
        &self,
        request: &RetrieveRequest,
        scores: &HashMap<NodeId, f32>,
    ) -> Vec<(NodeState, f32)> {
        let ids = scores.keys().copied().collect::<Vec<_>>();
        let nodes = self.state.get_many(&ids);

        nodes
            .into_iter()
            .filter(|node| is_node_visible(&*self.state, node, request.tenant_id))
            .filter(|node| node.collection_id == request.collection_id)
            .filter(|node| matches_metadata(node, &request.metadata_filters))
            .filter_map(|node| scores.get(&node.node_id).copied().map(|s| (node, s)))
            .collect()
    }
}

fn matches_metadata(node: &NodeState, filters: &HashMap<String, String>) -> bool {
    filters.iter().all(|(k, v)| {
        node.metadata
            .get(k)
            .and_then(|x| x.as_str())
            .map(|x| x == v)
            .unwrap_or(false)
    })
}

fn assemble_spans(
    store: &dyn StateStore,
    tenant_id: TenantId,
    token_budget: u32,
    ranked: Vec<(NodeState, f32)>,
) -> (String, u32, Vec<CitationRange>) {
    let mut used_tokens = 0_u32;
    let mut used_nodes = HashSet::<NodeId>::new();
    let mut citations = Vec::<CitationRange>::new();
    let mut assembled_chunks = SmallVec::<[String; 16]>::new();

    for (anchor, _) in ranked {
        if used_nodes.contains(&anchor.node_id) {
            continue;
        }

        let span = build_span(store, tenant_id, &anchor, &used_nodes);
        let span_tokens = span.iter().map(NodeState::token_count).sum::<u32>();
        if span_tokens == 0 || used_tokens + span_tokens > token_budget {
            continue;
        }

        let start = used_tokens;
        let mut local_sources = Vec::new();
        for node in span {
            used_nodes.insert(node.node_id);
            used_tokens += node.token_count();
            assembled_chunks.push(node.payload.clone());
            local_sources.push(node.node_id);
        }
        let end = used_tokens;

        citations.push(CitationRange {
            start_token: start,
            end_token: end,
            sources: local_sources,
        });

        if used_tokens >= token_budget {
            break;
        }
    }

    (assembled_chunks.join("\n\n"), used_tokens, citations)
}

fn build_span(
    store: &dyn StateStore,
    tenant_id: TenantId,
    anchor: &NodeState,
    used_nodes: &HashSet<NodeId>,
) -> Vec<NodeState> {
    if anchor.deleted {
        return Vec::new();
    }

    let mut left = Vec::<NodeState>::new();
    let mut right = Vec::<NodeState>::new();

    if anchor.is_continuous_prev {
        let mut cursor = anchor.prev_node_id;
        while let Some(id) = cursor {
            if used_nodes.contains(&id) {
                break;
            }

            let Some(node) = store.get_node(id) else {
                break; // gap-break on missing
            };

            if !is_node_visible(store, &node, tenant_id) {
                break; // gap-break on tombstone/invisible
            }

            if node.parent_document_id != anchor.parent_document_id {
                break;
            }

            let next = node.prev_node_id;
            let can_continue = node.is_continuous_prev;
            left.push(node);
            if !can_continue {
                break;
            }
            cursor = next;
        }
    }

    if anchor.is_continuous_next {
        let mut cursor = anchor.next_node_id;
        while let Some(id) = cursor {
            if used_nodes.contains(&id) {
                break;
            }

            let Some(node) = store.get_node(id) else {
                break;
            };

            if !is_node_visible(store, &node, tenant_id) {
                break;
            }

            if node.parent_document_id != anchor.parent_document_id {
                break;
            }

            let next = node.next_node_id;
            let can_continue = node.is_continuous_next;
            right.push(node);
            if !can_continue {
                break;
            }
            cursor = next;
        }
    }

    left.reverse();
    let mut span = left;
    span.push(anchor.clone());
    span.extend(right);
    span
}

#[cfg(test)]
mod tests {
    use super::*;
    use cdb_domain::{CollectionId, NodeKind, TokenStat};
    use cdb_index::{InMemoryVectorIndex, VectorIndex};
    use cdb_storage::InMemoryStateStore;

    fn node(id: u128, payload: &str, tokens: u32) -> NodeState {
        NodeState {
            node_id: NodeId(id),
            tenant_id: TenantId(1),
            collection_id: CollectionId(1),
            kind: NodeKind::Chunk,
            version: 1,
            parent_document_id: Some(NodeId(1000)),
            payload: payload.to_string(),
            metadata: serde_json::json!({"lang":"ru"}),
            token_stats: vec![TokenStat {
                profile_id: 1,
                token_count: tokens,
            }],
            prev_node_id: None,
            next_node_id: None,
            is_continuous_prev: false,
            is_continuous_next: false,
            deleted: false,
        }
    }

    fn request(seed_mode: SeedMode) -> RetrieveRequest {
        RetrieveRequest {
            tenant_id: TenantId(1),
            collection_id: CollectionId(1),
            model_space_id: ModelSpaceId(1),
            seed_mode,
            query_embedding: vec![1.0, 0.0],
            top_k: 10,
            token_budget: 100,
            graph_budget: GraphBudget {
                max_hops: 1,
                max_degree_per_node: 8,
                max_expanded_nodes: 32,
                hop_decay: 0.7,
            },
            metadata_filters: HashMap::from([(String::from("lang"), String::from("ru"))]),
            metadata_seed_ids: Vec::new(),
        }
    }

    #[test]
    fn no_trim_rule_skips_too_large_chunk() {
        let store = Arc::new(InMemoryStateStore::new());
        let vectors = Arc::new(InMemoryVectorIndex::new());
        let mut n = node(1, "large", 5000);
        n.is_continuous_next = false;
        store.upsert_node(n);
        vectors.upsert_vector(
            TenantId(1),
            CollectionId(1),
            ModelSpaceId(1),
            NodeId(1),
            vec![1.0, 0.0],
        );

        let mut req = request(SeedMode::Vector);
        req.token_budget = 100;

        let engine = QueryEngine::new(store, vectors);
        let out = engine
            .retrieve_and_assemble(&req)
            .expect("query should succeed");

        assert_eq!(out.used_tokens, 0);
        assert!(out.assembled_text.is_empty());
    }

    #[test]
    fn gap_break_stops_span_on_missing_neighbor() {
        let store = Arc::new(InMemoryStateStore::new());
        let vectors = Arc::new(InMemoryVectorIndex::new());

        let mut a = node(1, "A", 10);
        a.is_continuous_next = true;
        a.next_node_id = Some(NodeId(999));
        store.upsert_node(a);
        vectors.upsert_vector(
            TenantId(1),
            CollectionId(1),
            ModelSpaceId(1),
            NodeId(1),
            vec![1.0, 0.0],
        );

        let engine = QueryEngine::new(store, vectors);
        let out = engine
            .retrieve_and_assemble(&request(SeedMode::Vector))
            .expect("query should succeed");

        assert_eq!(out.used_tokens, 10);
        assert_eq!(out.citations.len(), 1);
    }

    #[test]
    fn document_tombstone_hides_chunks() {
        let store = Arc::new(InMemoryStateStore::new());
        let vectors = Arc::new(InMemoryVectorIndex::new());

        store.mark_document_deleted(NodeId(1000));
        store.upsert_node(node(1, "hidden", 10));
        vectors.upsert_vector(
            TenantId(1),
            CollectionId(1),
            ModelSpaceId(1),
            NodeId(1),
            vec![1.0, 0.0],
        );

        let engine = QueryEngine::new(store, vectors);
        let out = engine
            .retrieve_and_assemble(&request(SeedMode::Vector))
            .expect("query should succeed");

        assert_eq!(out.used_tokens, 0);
        assert!(out.assembled_text.is_empty());
    }
}
