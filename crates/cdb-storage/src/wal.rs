use cdb_domain::NodeId;
use crossbeam_channel::{Receiver, Sender};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// An operation that needs to be durably logged before being applied
/// to the In-Memory State.
#[derive(Serialize, Deserialize, Debug)]
pub enum WalMessage {
    /// Insertion or full update of a Node State.
    PutNode {
        node_id: NodeId,
        version: u64,
        /// Holds the Bincode-serialized `NodeState`.
        payload_bytes: Vec<u8>,
    },
    /// Logical deletion of a node.
    DeleteNode { node_id: NodeId, version: u64 },
    /// Marker that a Memtable has been successfully flushed to an Immutable
    /// Segment on disk, meaning all WAL entries up to this point are safe to trim.
    Checkpoint { memtable_generation: u64 },
}

/// The lock-free producer handle that worker threads use to submit operations
/// to the durable log without waiting for disk I/O.
#[derive(Clone)]
pub struct WalWriter {
    sender: Sender<WalMessage>,
}

impl WalWriter {
    /// Submit a message to the WAL background thread.
    /// Returns immediately without blocking for disk sync.
    pub fn write(&self, msg: WalMessage) -> Result<(), crossbeam_channel::SendError<WalMessage>> {
        self.sender.send(msg)
    }
}

pub struct WalConfig {
    /// Directory where `.wal` files will be stored.
    pub directory: PathBuf,
    /// Maximum time to wait before forcing a flush to disk,
    /// even if the batch size limit hasn't been reached.
    pub flush_interval: Duration,
    /// Target size in bytes for a single batch before forcing a flush.
    pub max_batch_bytes: usize,
}

impl Default for WalConfig {
    fn default() -> Self {
        Self {
            directory: PathBuf::from("data/wal"),
            flush_interval: Duration::from_millis(50),
            max_batch_bytes: 2 * 1024 * 1024, // 2 MB
        }
    }
}

/// The background subsystem that aggregates concurrent writes into
/// large sequential blocks and syncs them to disk.
pub struct WalManager {
    writer: WalWriter,
    shutdown_flag: Arc<AtomicBool>,
    flusher_handle: Option<JoinHandle<()>>,
}

impl WalManager {
    /// Start the background WAL Flusher thread and return a manager
    /// that can be used to spawn writers and cleanly shut down.
    pub fn start(config: WalConfig) -> std::io::Result<Self> {
        std::fs::create_dir_all(&config.directory)?;

        // MPSC queue to handle millions of tiny messages per second.
        // We use an unbounded channel here because backpressure should ideally
        // be handled at the API/Ingestion layer, but a bounded channel (e.g., 100k limit)
        // is also an option if we want strict memory bounds.
        let (tx, rx) = crossbeam_channel::unbounded();
        let writer = WalWriter { sender: tx };
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let flusher_flag = shutdown_flag.clone();
        let flusher_handle = thread::Builder::new()
            .name("wal-flusher".to_string())
            .spawn(move || {
                run_flusher(rx, config, flusher_flag);
            })?;

        Ok(Self {
            writer,
            shutdown_flag,
            flusher_handle: Some(flusher_handle),
        })
    }

    /// Obtain a lock-free Writer handle. This can be cloned and shared
    /// freely among millions of query/ingest worker threads.
    pub fn get_writer(&self) -> WalWriter {
        self.writer.clone()
    }

    /// Gracefully stop the background flusher, ensuring all pending
    /// messages in the channel are written to disk.
    pub fn shutdown(mut self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.flusher_handle.take() {
            let _ = handle.join();
        }
    }
}

/// The actual background loop executing disk I/O.
fn run_flusher(receiver: Receiver<WalMessage>, config: WalConfig, shutdown: Arc<AtomicBool>) {
    let mut current_wal_file = open_wal_file(&config.directory, 1).expect("Failed to open WAL");

    // The zero-allocation buffer. Capacity matches batch target.
    let mut write_buffer = Vec::with_capacity(config.max_batch_bytes);

    while !shutdown.load(Ordering::Relaxed) {
        // Wait for at least one message, up to flush_interval timeout.
        match receiver.recv_timeout(config.flush_interval) {
            Ok(msg) => {
                // We received at least one msg.
                // Step 1: Serialize it.
                // Note: Unwrapping bincode assuming it won't fail for these simple types.
                let encoded = bincode::serialize(&msg).unwrap();
                let msg_len = encoded.len() as u32;

                // Simple Framing: [4 bytes length][N bytes payload]
                write_buffer.extend_from_slice(&msg_len.to_le_bytes());
                write_buffer.extend_from_slice(&encoded);

                // Step 2: Try to greedily drain the channel up to max_batch_bytes limit.
                while write_buffer.len() < config.max_batch_bytes {
                    match receiver.try_recv() {
                        Ok(next_msg) => {
                            let next_encoded = bincode::serialize(&next_msg).unwrap();
                            let len = next_encoded.len() as u32;
                            write_buffer.extend_from_slice(&len.to_le_bytes());
                            write_buffer.extend_from_slice(&next_encoded);
                        }
                        Err(_) => break, // Channel is temporarily empty
                    }
                }

                // Step 3: We have a batch (either due to timeout or channel drain).
                // Flush to OS page cache.
                if let Err(e) = current_wal_file.write_all(&write_buffer) {
                    eprintln!("CRITICAL: Failed to write to WAL: {}", e);
                }

                // Step 4: Group-Commit to physical disk.
                if let Err(e) = current_wal_file.sync_data() {
                    eprintln!("CRITICAL: Failed to fsync WAL: {}", e);
                }

                // Step 5: Reuse the buffer memory without freeing it!
                write_buffer.clear();
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                // Interval passed but no messages. Just loop and check shutdown flag.
                continue;
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                // The Sender was dropped (Server shutting down).
                break;
            }
        }
    }

    // Final shutdown flush logic (Drain the remaining channel)
    while let Ok(msg) = receiver.try_recv() {
        let encoded = bincode::serialize(&msg).unwrap();
        let msg_len = encoded.len() as u32;
        write_buffer.extend_from_slice(&msg_len.to_le_bytes());
        write_buffer.extend_from_slice(&encoded);

        if write_buffer.len() >= config.max_batch_bytes {
            let _ = current_wal_file.write_all(&write_buffer);
            let _ = current_wal_file.sync_data();
            write_buffer.clear();
        }
    }

    // Dump whatever is left
    if !write_buffer.is_empty() {
        let _ = current_wal_file.write_all(&write_buffer);
        let _ = current_wal_file.sync_data();
    }
}

fn open_wal_file(dir: &std::path::Path, generation: u64) -> std::io::Result<File> {
    let path = dir.join(format!("wal_{:08}.log", generation));
    OpenOptions::new().create(true).append(true).open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_wal_flusher_group_commit() {
        let temp_dir = tempfile::tempdir().unwrap();
        let config = WalConfig {
            directory: temp_dir.path().to_path_buf(),
            flush_interval: Duration::from_millis(100),
            max_batch_bytes: 1024,
        };

        let manager = WalManager::start(config).unwrap();
        let writer = manager.get_writer();

        let start = Instant::now();
        // Fire 100 messages instantly (Asynchronous Group-Commit advantage!)
        for i in 0..100 {
            writer
                .write(WalMessage::PutNode {
                    node_id: NodeId(i),
                    version: 1,
                    payload_bytes: vec![0, 1, 2],
                })
                .unwrap();
        }

        // Writer unblocks instantly (in microseconds, not milliseconds like sync-disk normally needs)
        assert!(start.elapsed() < Duration::from_millis(50));

        manager.shutdown();

        // Ensure the file was actually created and written to
        // Sometimes shutdown takes a microsecond, give it a tiny breath to join.
        std::thread::sleep(Duration::from_millis(5));
        let wal_path = temp_dir.path().join("wal_00000001.log");
        assert!(wal_path.exists());
        let meta = std::fs::metadata(wal_path).unwrap();
        assert!(meta.len() > 0);
    }
}
