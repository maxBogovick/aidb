use cdb_domain::{CollectionId, ModelSpaceId, TenantId};
use cdb_query::{GraphBudget, RetrieveRequest, SeedMode};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetrieveAndAssembleRequestDto {
    pub tenant_id: u64,
    pub collection_id: u64,
    pub model_space_id: u32,
    pub seed_mode: String,
    pub query_embedding: Vec<f32>,
    pub top_k: usize,
    pub token_budget: u32,
    pub max_hops: usize,
    pub max_degree_per_node: usize,
    pub max_expanded_nodes: usize,
    pub hop_decay: f32,
    pub metadata_filters: HashMap<String, String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("invalid seed mode: {0}")]
    InvalidSeedMode(String),
}

impl TryFrom<RetrieveAndAssembleRequestDto> for RetrieveRequest {
    type Error = ApiError;

    fn try_from(v: RetrieveAndAssembleRequestDto) -> Result<Self, Self::Error> {
        let seed_mode = match v.seed_mode.as_str() {
            "vector" => SeedMode::Vector,
            "metadata" => SeedMode::Metadata,
            "hybrid_adapter" => SeedMode::HybridAdapter,
            _ => return Err(ApiError::InvalidSeedMode(v.seed_mode)),
        };

        Ok(Self {
            tenant_id: TenantId(v.tenant_id),
            collection_id: CollectionId(v.collection_id),
            model_space_id: ModelSpaceId(v.model_space_id),
            seed_mode,
            query_embedding: v.query_embedding,
            top_k: v.top_k,
            token_budget: v.token_budget,
            graph_budget: GraphBudget {
                max_hops: v.max_hops,
                max_degree_per_node: v.max_degree_per_node,
                max_expanded_nodes: v.max_expanded_nodes,
                hop_decay: v.hop_decay,
            },
            metadata_filters: v.metadata_filters,
            metadata_seed_ids: Vec::new(),
        })
    }
}
