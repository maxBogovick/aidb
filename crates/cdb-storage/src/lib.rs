pub mod segment;
pub mod wal;

use cdb_domain::NodeId;
use dashmap::DashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Internal identifier for an immutable state segment (file) on disk.
/// 4 bytes allows up to 4 billion segments.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
#[repr(transparent)]
pub struct SegmentId(pub u32);

/// Offset/index of a row within a single state segment.
/// 4 bytes allows up to 4 billion rows per segment.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
#[repr(transparent)]
pub struct LocalRowId(pub u32);

/// The authoritative location of a Node's state.
/// Memory layout: 4 bytes + 4 bytes + 8 bytes = 16 bytes.
/// Fits perfectly into CPU cache lines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowLocator {
    pub segment_id: SegmentId,
    pub local_row_id: LocalRowId,
    /// Transaction Generation timestamp for Snapshot Isolation.
    pub ts_generation: u64,
}

/// Global generation counter used across the Storage node.
#[derive(Debug, Default)]
pub struct GenerationClock {
    current: AtomicU64,
}

impl GenerationClock {
    pub fn current(&self) -> u64 {
        self.current.load(Ordering::Acquire)
    }
    pub fn next(&self) -> u64 {
        self.current.fetch_add(1, Ordering::SeqCst) + 1
    }
}

/// The Primary Key Index.
/// Resolves NodeId (16 bytes) -> RowLocator (16 bytes).
/// Used strictly to find the latest version on disk/memtable before reading state.
pub struct PkIndex {
    /// Hot data (Memtable locator projections).
    /// Uses 64 shards internally by default, avoiding global lock contention.
    active: DashMap<NodeId, RowLocator>,
    // TODO: implement `memmaps: Vec<memmap2::Mmap>` for cold on-disk data.
}

impl PkIndex {
    pub fn new() -> Self {
        Self {
            active: DashMap::new(),
            // memmaps will be initialized from WAL/Manifest discovery
        }
    }

    /// Update the authoritative location for a given node.
    pub fn upsert(&self, node_id: NodeId, locator: RowLocator) {
        self.active.insert(node_id, locator);
    }

    /// Retrieve the authoritative location.
    pub fn locate(&self, node_id: NodeId) -> Option<RowLocator> {
        // Look in hot data first
        if let Some(entry) = self.active.get(&node_id) {
            return Some(*entry.value());
        }

        // TODO: Binary search through cold `memmaps` vectors.
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_sizes() {
        assert_eq!(std::mem::size_of::<SegmentId>(), 4);
        assert_eq!(std::mem::size_of::<LocalRowId>(), 4);
        assert_eq!(std::mem::size_of::<RowLocator>(), 16);
    }

    #[test]
    fn test_pk_index_hot_lookup() {
        let index = PkIndex::new();
        let id = NodeId(12345);
        let loc = RowLocator {
            segment_id: SegmentId(1),
            local_row_id: LocalRowId(42),
            ts_generation: 100,
        };

        index.upsert(id, loc);

        // Ensure no cloning of massive structures, just a 16-byte copy.
        let found = index.locate(id).expect("should find locator");
        assert_eq!(found, loc);
    }
}

/// A serialized representation of a node for zero-copy I/O handling.
/// The Memtable stores these raw bytes to avoid CPU-bound serialization during the
/// expensive disk-flush phase.
pub struct NodeRecord {
    pub node_id: NodeId,
    pub tenant_id: cdb_domain::TenantId,
    pub collection_id: cdb_domain::CollectionId,
    pub version: u64,
    /// Bincode serialized `NodeState`
    pub raw_bytes: Vec<u8>,
}

/// The Mutable In-Memory State Store.
/// Acts as the buffer for incoming writes before they are flushed into
/// Immutable State Segments on disk.
pub struct Memtable {
    /// Internal Memtable generation (used for WAL and crash recovery checkpoints).
    pub generation: u64,

    /// Hot lock-free storage of nodes.
    nodes: DashMap<NodeId, NodeRecord>,

    /// Tracks the approximate size in bytes.
    /// Used by the MemtableManager to trigger async flush when a threshold (e.g. 64MB) is hit.
    approximate_size_bytes: AtomicU64,
}

impl Memtable {
    pub fn new(generation: u64) -> Self {
        Self {
            generation,
            nodes: DashMap::new(),
            approximate_size_bytes: AtomicU64::new(0),
        }
    }

    /// Insert a raw node record into the memtable.
    pub fn put(&self, record: NodeRecord) {
        let size = record.raw_bytes.len() as u64;
        self.nodes.insert(record.node_id, record);
        self.approximate_size_bytes
            .fetch_add(size, Ordering::Relaxed);
    }

    /// Get the approximate memory footprint of the payload bytes.
    pub fn byte_size(&self) -> u64 {
        self.approximate_size_bytes.load(Ordering::Relaxed)
    }

    /// Get a node record by ID if it exists in this memtable.
    pub fn get(&self, node_id: NodeId) -> Option<Vec<u8>> {
        self.nodes
            .get(&node_id)
            .map(|entry| entry.value().raw_bytes.clone())
    }
}
