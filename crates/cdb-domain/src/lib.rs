use serde::{Deserialize, Serialize};
use std::fmt;

/// A globally unique 128-bit identifier (e.g., Snowflake or KSUID).
/// 16 bytes. Aligns perfectly for SIMD and CPU registers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(transparent)]
pub struct NodeId(pub u128);

impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NodeId({})", self.0)
    }
}

/// A unique identifier for a tenant.
/// 8 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Debug)]
#[repr(transparent)]
pub struct TenantId(pub u64);

/// A unique identifier for a logical collection of nodes.
/// 8 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Debug)]
#[repr(transparent)]
pub struct CollectionId(pub u64);

/// A unique identifier for a partition of the vector space.
/// 4 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Debug)]
#[repr(transparent)]
pub struct ModelSpaceId(pub u32);

/// Identifies the kind of data this node contains.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[repr(u8)]
pub enum NodeKind {
    Document = 0,
    Chunk = 1,
    Fact = 2,
    Summary = 3,
    Event = 4,
}

/// Token metrics for a Node, calculated during ingestion.
///
/// **Architectural Role:**
/// Used by the `QueryEngine` to perform "0/1 Greedy Packing" during retrieval.
/// Without this, the engine would have to blindly trim strings to fit the LLM context
/// window (`max_tokens`), which causes broken sentences and hallucinatory context.
///
/// **Memory Layout:** 8 bytes (1 for ID, 4 for Count, 3 padding to match CPU word alignment).
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq)]
pub struct TokenStat {
    /// Identifies the tokenizer model (e.g., 0 = cl100k_base for GPT-4).
    pub profile_id: u8,
    /// Absolute number of tokens in this node's payload.
    pub token_count: u32,
}

/// Represents a directed semantic link between two Nodes (e.g., A "discusses" B, or A "is a chunk of" Document B).
///
/// **Architectural Role:**
/// CognitiveDB is a *Semantic Graph* database as well as a Vector database.
/// Edges allow the `GraphExpander` to traverse from a high-similarity seed chunk
/// to its neighboring concepts, pulling in surrounding context via Graph RAG.
///
/// **Design Choice (Embedded vs External):**
/// In v1.5, we embed `EdgeState` directly inside the source `NodeState` as a `Vec<EdgeState>`.
/// This maximizes read performance (Data Locality): reading one Node gives you all its edges instantly.
/// The tradeoff is Write Amplification: adding an edge rewrites the entire source NodeState row.
///
/// **Memory Layout:** 32 bytes. No `deleted` flag here; to delete an edge, we write a
/// new version of the parent `NodeState` without this edge.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct EdgeState {
    /// The target of this directional link.
    pub dst_node_id: NodeId,
    /// The semantic type of the link (integer mapping helps compression/speed).
    pub edge_type_id: u32,
    /// Graph Expansion decay parameter. A higher weight means this edge is followed with higher priority.
    pub weight: f32,
    /// Transaction Generation timestamp for Snapshot Isolation.
    pub version: u64,
}

/// The core logical entity of the database (Chunk, Document, Fact).
///
/// **Architectural Role (The State Plane):**
/// This structure represents the "Truth" of a piece of data. While the *Vector Plane* only
/// holds floating point numbers for fast ANN search, the *State Plane* holds the actual text,
/// the edges, and the continuity pointers.
///
/// **Lifecycle (Immutability):**
/// Once a `NodeState` is serialized and flushed to a State Segment on disk, it is Immutable.
/// Any updates to the node (changing payload, adding edges) result in a brand new `NodeState`
/// written to the WAL, and the Primary Key Index (`PKIndex`) is updated to point to the new location.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct NodeState {
    /// Authoritative ID. The `PKIndex` maps this to a physical `(SegmentId, LocalRowId)`.
    pub node_id: NodeId,
    /// Hard separation. Queries must physically isolate based on this.
    pub tenant_id: TenantId,
    pub collection_id: CollectionId,
    pub kind: NodeKind,

    /// Concurrency Version (Snapshot Generation). Keeps readers isolated from writers.
    pub version: u64,

    /// Binds Chunks to a Document. Crucial for "Lazy Deletion": if a Parent Document
    /// receives a tombstone marker, all its child Chunks are instantly hidden from queries (O(1) delete).
    pub parent_document_id: Option<NodeId>,

    /// The actual text or data.
    pub payload: String,

    /// Flexible schema-less properties (stored as Bincode-serialized bytes or JSON string).
    pub metadata: Vec<u8>,

    /// Pre-computed token sizes for dynamic assembly budgets.
    pub token_stats: Vec<TokenStat>,

    /// Semantic connections to other nodes.
    pub edges: Vec<EdgeState>,

    /// **The Assembly Pointers (Continuity Pointers)**
    /// Used heavily in Phase 4 (Token Assembly). If `is_continuous_next` is true,
    /// the engine will attempt to stitch `payload` together with `next_node_id`'s payload,
    /// but ONLY IF `next_node_id` hasn't been tombstoned ("Gap-Break Rule").
    pub prev_node_id: Option<NodeId>,
    pub next_node_id: Option<NodeId>,
    pub is_continuous_prev: bool,
    pub is_continuous_next: bool,

    /// Tombstone marker. If true, this row acts as a logical delete for `node_id`.
    /// Physical deletion only happens during background Segment Compaction.
    pub deleted: bool,
}
