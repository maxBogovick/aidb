use crate::{LocalRowId, NodeRecord, SegmentId};
use cdb_domain::NodeId;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

// Magic bytes used to identify a valid CognitiveDB State Segment.
const MAGIC_BYTES: [u8; 4] = *b"CDB1";

/// The 12-byte footer that resides at the very end of every segment file.
/// Points to the starting byte of the Index Zone.
#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct SegmentFooter {
    pub magic: [u8; 4],
    pub index_offset: u32,
    pub node_count: u32,
}

impl SegmentFooter {
    const SIZE: usize = 12; // 4 + 4 + 4
}

/// A highly-optimized 32-byte layout for a single index entry in the segment.
/// Represents: NodeId (16) + Padding (4) + Offset (4) + Version (8).
/// `repr(C)` guarantees stable memory layout across platforms, meaning we can
/// cast a raw byte slice straight into this struct without allocations!
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct IndexEntry {
    pub node_id: NodeId, // 16 bytes
    // Padding 4 bytes automatically inserted here by Rust/C compiler to align `version` on 8 bytes
    pub offset: u32,   // 4 bytes
    pub _padding: u32, // Explicit padding for cleanliness/clarity
    pub version: u64,  // 8 bytes
}

/// Responsible for draining a Memtable and writing an Immutable Segment to disk.
pub struct SegmentWriter {
    writer: BufWriter<File>,
    current_offset: u32,
    // (NodeId, File Offset, Version)
    index_entries: Vec<(NodeId, u32, u64)>,
}

impl SegmentWriter {
    /// Create a new file for writing the immutable segment.
    pub fn create(dir: &Path, segment_id: SegmentId) -> std::io::Result<Self> {
        let path = dir.join(format!("segment_{:08}.csd", segment_id.0)); // .csd = Cognitive State Data
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?;

        Ok(Self {
            writer: BufWriter::with_capacity(1024 * 1024, file), // 1MB buffer
            current_offset: 0,
            index_entries: Vec::new(),
        })
    }

    /// Append a NodeRecord to the data zone and track its physical offset.
    pub fn append_node(&mut self, record: &NodeRecord) -> std::io::Result<LocalRowId> {
        let payload_len = record.raw_bytes.len() as u32;

        // Write Framing Length (4 bytes)
        self.writer.write_all(&payload_len.to_le_bytes())?;
        // Write Raw Payload
        self.writer.write_all(&record.raw_bytes)?;

        let start_offset = self.current_offset;

        // Track for the Footer Index
        self.index_entries
            .push((record.node_id, start_offset, record.version));

        // Update total offset (4 bytes length + N bytes payload)
        self.current_offset += 4 + payload_len;

        // LocalRowId is essentially the index in the array of entries
        Ok(LocalRowId((self.index_entries.len() - 1) as u32))
    }

    /// Finalize the segment. Writes the index array followed by the 12-byte footer.
    /// Returns the total number of nodes written.
    pub fn finish(mut self) -> std::io::Result<u32> {
        // Pad data zone to 8-byte alignment so that IndexEntry pointers are valid for zero-copy
        let remainder = self.current_offset % 8;
        if remainder != 0 {
            let padding = 8 - remainder;
            let pad_bytes = vec![0u8; padding as usize];
            self.writer.write_all(&pad_bytes)?;
            self.current_offset += padding;
        }

        // Record the exact byte where the Data Zone ends and Index Zone begins
        let index_offset = self.current_offset;
        let node_count = self.index_entries.len() as u32;

        // Sort entries by NodeId so we can perform O(log N) binary search at read-time!
        self.index_entries.sort_by(|a, b| a.0.cmp(&b.0));

        // Write the Index Entries
        for (node_id, offset, version) in &self.index_entries {
            // We construct the `IndexEntry` and convert to bytes
            let entry = IndexEntry {
                node_id: *node_id,
                offset: *offset,
                _padding: 0,
                version: *version,
            };

            // Safety: Turning a statically-sized POD struct into bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&entry as *const IndexEntry) as *const u8,
                    std::mem::size_of::<IndexEntry>(),
                )
            };
            self.writer.write_all(bytes)?;
        }

        // Write the 12-byte Footer
        let footer = SegmentFooter {
            magic: MAGIC_BYTES,
            index_offset,
            node_count,
        };

        let _footer_bytes = bincode::serialize(&footer)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

        // Because Bincode could encode integers as var-length (in v3 or specifically configured v1)
        // We write it manually to guarantee EXACTLY 12 bytes
        self.writer.write_all(&MAGIC_BYTES)?;
        self.writer.write_all(&index_offset.to_le_bytes())?;
        self.writer.write_all(&node_count.to_le_bytes())?;

        self.writer.flush()?;
        Ok(node_count)
    }
}

/// Reads a Segment using memory-mapped I/O (Zero-Copy).
pub struct SegmentReader {
    pub segment_id: SegmentId,
    mmap: Mmap,
    footer: SegmentFooter,
}

impl SegmentReader {
    /// Opens the segment file, memory-maps it, and verifies the footer.
    pub fn open(path: &Path, segment_id: SegmentId) -> std::io::Result<Self> {
        let file = File::open(path)?;

        // Safety: The file must not be truncated by another process while mapped.
        // In CognitiveDB, Segments are Immutable after creation, satisfying this requirement.
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < SegmentFooter::SIZE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Segment file too small",
            ));
        }

        // Parse Footer (last 12 bytes)
        let footer_start = mmap.len() - SegmentFooter::SIZE;
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&mmap[footer_start..footer_start + 4]);

        if magic != MAGIC_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid magic bytes in segment footer",
            ));
        }

        let mut index_offset_bytes = [0u8; 4];
        index_offset_bytes.copy_from_slice(&mmap[footer_start + 4..footer_start + 8]);
        let index_offset = u32::from_le_bytes(index_offset_bytes);

        let mut node_count_bytes = [0u8; 4];
        node_count_bytes.copy_from_slice(&mmap[footer_start + 8..footer_start + 12]);
        let node_count = u32::from_le_bytes(node_count_bytes);

        let footer = SegmentFooter {
            magic,
            index_offset,
            node_count,
        };

        Ok(Self {
            segment_id,
            mmap,
            footer,
        })
    }

    /// Provides a zero-copy slice view into the Index over the mmap memory.
    pub fn index_view(&self) -> &[IndexEntry] {
        let index_bytes_start = self.footer.index_offset as usize;
        let index_bytes_end = self.mmap.len() - SegmentFooter::SIZE;

        let bytes = &self.mmap[index_bytes_start..index_bytes_end];

        // Safety: We control the alignment and size of IndexEntry.
        unsafe {
            std::slice::from_raw_parts(
                bytes.as_ptr() as *const IndexEntry,
                self.footer.node_count as usize,
            )
        }
    }

    /// Read raw bytes of a node given its exact physical offset in the file.
    pub fn read_node_by_offset(&self, offset: u32) -> std::io::Result<&[u8]> {
        let start = offset as usize;

        if start + 4 > self.footer.index_offset as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Offset out of bounds",
            ));
        }

        let mut len_bytes = [0u8; 4];
        len_bytes.copy_from_slice(&self.mmap[start..start + 4]);
        let len = u32::from_le_bytes(len_bytes) as usize;

        Ok(&self.mmap[start + 4..start + 4 + len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_segment_write_and_mmap_read() {
        let dir = tempdir().unwrap();
        let seg_id = SegmentId(1);

        // --- 1. WRITE ---
        let mut writer = SegmentWriter::create(dir.path(), seg_id).unwrap();

        let rec1 = NodeRecord {
            node_id: NodeId(999), // Will sort second
            tenant_id: cdb_domain::TenantId(1),
            collection_id: cdb_domain::CollectionId(1),
            version: 1,
            raw_bytes: vec![1, 2, 3, 4], // 4 bytes
        };
        let rec2 = NodeRecord {
            node_id: NodeId(111), // Will sort first!
            tenant_id: cdb_domain::TenantId(1),
            collection_id: cdb_domain::CollectionId(1),
            version: 1,
            raw_bytes: vec![5, 6, 7], // 3 bytes
        };

        writer.append_node(&rec1).unwrap();
        writer.append_node(&rec2).unwrap();

        let total = writer.finish().unwrap();
        assert_eq!(total, 2);

        // --- 2. READ (Zero-Copy) ---
        let path = dir.path().join("segment_00000001.csd");
        let reader = SegmentReader::open(&path, seg_id).unwrap();

        // Check Footer
        assert_eq!(reader.footer.node_count, 2);

        let index = reader.index_view();
        assert_eq!(index.len(), 2);

        // Validation: They must be sorted by NodeId!
        assert_eq!(index[0].node_id.0, 111);
        assert_eq!(index[1].node_id.0, 999);

        // Let's read the payload of Node 999
        let offset = index[1].offset;
        let bytes = reader.read_node_by_offset(offset).unwrap();
        assert_eq!(bytes, &[1, 2, 3, 4]);

        // Check structural size mapping sanity
        assert_eq!(std::mem::size_of::<IndexEntry>(), 32);
    }
}
