use cdb_domain::{CollectionId, ModelSpaceId, NodeId, NodeKind, NodeState, TenantId, TokenStat};
use cdb_index::{InMemoryVectorIndex, VectorIndex};
use cdb_query::{GraphBudget, QueryEngine, RetrieveRequest, SeedMode};
use cdb_storage::{InMemoryStateStore, StateStore};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::info;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .with_target(false)
        .compact()
        .init();

    let state = Arc::new(InMemoryStateStore::new());
    let vectors = Arc::new(InMemoryVectorIndex::new());

    seed_data(&*state, &*vectors);

    let engine = QueryEngine::new(state.clone(), vectors.clone());

    let req = RetrieveRequest {
        tenant_id: TenantId(1),
        collection_id: CollectionId(7),
        model_space_id: ModelSpaceId(1),
        seed_mode: SeedMode::Vector,
        query_embedding: vec![1.0, 0.0],
        top_k: 5,
        token_budget: 120,
        graph_budget: GraphBudget {
            max_hops: 1,
            max_degree_per_node: 8,
            max_expanded_nodes: 128,
            hop_decay: 0.8,
        },
        metadata_filters: HashMap::from([(String::from("lang"), String::from("ru"))]),
        metadata_seed_ids: Vec::new(),
    };

    let res = engine
        .retrieve_and_assemble(&req)
        .expect("query execution should succeed");

    info!(
        used_tokens = res.used_tokens,
        budget_tokens = res.budget_tokens,
        "assembled context"
    );
    println!("\n--- Assembled Text ---\n{}", res.assembled_text);
    println!("\n--- Citations ---\n{:#?}", res.citations);
}

fn seed_data(state: &dyn StateStore, vectors: &dyn VectorIndex) {
    let doc = NodeId(9000);

    let chunk1 = NodeState {
        node_id: NodeId(1),
        tenant_id: TenantId(1),
        collection_id: CollectionId(7),
        kind: NodeKind::Chunk,
        version: 1,
        parent_document_id: Some(doc),
        payload: "Продажи в B2B снизились после изменения ценового пакета.".to_string(),
        metadata: serde_json::json!({"lang":"ru","topic":"sales"}),
        token_stats: vec![TokenStat {
            profile_id: 1,
            token_count: 32,
        }],
        prev_node_id: None,
        next_node_id: Some(NodeId(2)),
        is_continuous_prev: false,
        is_continuous_next: true,
        deleted: false,
    };

    let chunk2 = NodeState {
        node_id: NodeId(2),
        tenant_id: TenantId(1),
        collection_id: CollectionId(7),
        kind: NodeKind::Chunk,
        version: 1,
        parent_document_id: Some(doc),
        payload: "Клиенты с низким ARPU начали уходить после отмены скидок.".to_string(),
        metadata: serde_json::json!({"lang":"ru","topic":"sales"}),
        token_stats: vec![TokenStat {
            profile_id: 1,
            token_count: 28,
        }],
        prev_node_id: Some(NodeId(1)),
        next_node_id: None,
        is_continuous_prev: true,
        is_continuous_next: false,
        deleted: false,
    };

    state.upsert_node(chunk1);
    state.upsert_node(chunk2);

    vectors.upsert_vector(
        TenantId(1),
        CollectionId(7),
        ModelSpaceId(1),
        NodeId(1),
        vec![1.0, 0.0],
    );
    vectors.upsert_vector(
        TenantId(1),
        CollectionId(7),
        ModelSpaceId(1),
        NodeId(2),
        vec![0.9, 0.1],
    );
}
