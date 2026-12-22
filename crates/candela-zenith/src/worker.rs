#![forbid(unsafe_code)]

//! `worker-entry.run-task`: runs on Zenith host worker threads, each task in a
//! worker instance with its own linear memory (no UI state).
//!
//! Task `decode[:<max_texture_dim>[:<memory_budget_bytes>]]`, payload = the
//! file blob from `read-descriptor-to-blob`. The UI encodes its parameters in
//! the task name so the file blob moves into `worker::spawn` untouched (no UI
//! copy to build a payload). The budget travels from the UI because Zenith's
//! worker linker traps every `system` import (`zenith-host/src/worker.rs`,
//! `build_worker_linker`), so a worker cannot call `memory-budget-bytes`.

use xl_view::decode::{DecodeLimits, Rendition};
use xl_view::zenith_viewer::decode_bytes_to_stream;
use zenith_sdk::{Blob, BlobWriter, CancelToken, ZenithWorker};

pub const TASK_DECODE: &str = "decode";
/// Texture dimension cap when the task name does not carry one.
pub const DEFAULT_MAX_TEXTURE_DIM: u32 = 8192;

/// Payload bytes per `read-range` call (cancellation is checked before each).
const READ_CHUNK: u32 = 64 << 10;

/// Default hard cap assumed when `ZENITH_WORKER_HARD_CAP_MIB` is unset.
const DEFAULT_WORKER_HARD_CAP_MIB: usize = 128;
/// Headroom reserved inside the worker linear-memory cap for allocator
/// fragmentation, WASI tables, decoder structs, and the 64 KiB strip buffer.
const WORKER_LINEAR_HEADROOM_BYTES: usize = 24 * 1024 * 1024;
/// INVARIANT: default total worker linear-memory budget reserved for input bytes
/// plus decoded storage + conversion scratch inside Zenith's 128 MiB default
/// `WORKER_HARD_CAP` (scales dynamically when `ZENITH_WORKER_HARD_CAP_MIB` is set).
pub const WORKER_MEMORY_CEILING_BYTES: usize = 104 * 1024 * 1024;
/// Maximum compressed file bytes read into worker memory under the default 128 MiB cap.
pub const WORKER_MAX_INPUT_BYTES: usize = 48 * 1024 * 1024;
/// Reserved headroom for decoder metadata/allocator overhead subtracted from
/// `DecodeLimits` alongside the live compressed input slice.
const WORKER_DECODE_OVERHEAD_BYTES: usize = 16 * 1024 * 1024;

/// Zenith's per-worker linear-memory hard cap in MiB, from the
/// `ZENITH_WORKER_HARD_CAP_MIB` env var (clamped to `32..=512`, default `128`).
/// Shared by the worker (decode limits) and the UI (prefetch concurrency gate).
pub(crate) fn worker_hard_cap_mib() -> usize {
    std::env::var("ZENITH_WORKER_HARD_CAP_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|m| m.clamp(32, 512))
        .unwrap_or(DEFAULT_WORKER_HARD_CAP_MIB)
}

/// Effective `(memory_ceiling_bytes, max_input_bytes)` derived from
/// [`worker_hard_cap_mib`].
fn effective_worker_budget() -> (usize, usize) {
    let cap_mib = worker_hard_cap_mib();
    if cap_mib == DEFAULT_WORKER_HARD_CAP_MIB {
        return (WORKER_MEMORY_CEILING_BYTES, WORKER_MAX_INPUT_BYTES);
    }
    let cap_bytes = cap_mib * 1024 * 1024;
    let ceiling = cap_bytes.saturating_sub(WORKER_LINEAR_HEADROOM_BYTES);
    let max_input = (ceiling / 2).max(WORKER_MAX_INPUT_BYTES.min(ceiling));
    (ceiling, max_input)
}

/// Parsed `decode[:dim[:budget]]` task name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeTask {
    pub max_texture_dim: u32,
    /// Host memory budget (`system.memory-budget-bytes` in the UI); 0 = unknown.
    pub memory_budget_bytes: u64,
}

impl DecodeTask {
    pub fn task_name(self) -> String {
        format!(
            "{TASK_DECODE}:{}:{}",
            self.max_texture_dim, self.memory_budget_bytes
        )
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        let mut parts = name.split(':');
        if parts.next() != Some(TASK_DECODE) {
            return Err(format!("unknown task {name:?}"));
        }
        let max_texture_dim = match parts.next() {
            None => DEFAULT_MAX_TEXTURE_DIM,
            Some(s) => s
                .parse()
                .map_err(|e| format!("task {name:?}: bad max texture dim: {e}"))?,
        };
        let memory_budget_bytes = match parts.next() {
            None => 0,
            Some(s) => s
                .parse()
                .map_err(|e| format!("task {name:?}: bad memory budget: {e}"))?,
        };
        if parts.next().is_some() {
            return Err(format!("task {name:?}: too many fields"));
        }
        if max_texture_dim == 0 {
            return Err(format!("task {name:?}: max texture dim is 0"));
        }
        Ok(Self {
            max_texture_dim,
            memory_budget_bytes,
        })
    }

    /// Host-budget limits (when known), capped at the active worker linear-memory ceiling.
    pub fn limits(self) -> DecodeLimits {
        let (ceiling, _) = effective_worker_budget();
        let mut limits = if self.memory_budget_bytes > 0 {
            DecodeLimits::from_total_memory_bytes(self.memory_budget_bytes)
        } else {
            DecodeLimits {
                memory_ceiling_bytes: ceiling,
            }
        };
        limits.memory_ceiling_bytes = limits.memory_ceiling_bytes.min(ceiling);
        limits
    }
}

pub struct CandelaWorker;

impl ZenithWorker for CandelaWorker {
    fn run_task(task_name: String, payload: Blob, cancel: &CancelToken) -> Result<Blob, String> {
        let task = DecodeTask::parse(&task_name)?;
        decode(task, payload, cancel)
    }
}

fn cancelled() -> String {
    "cancelled".to_owned()
}

/// Read the whole payload in [`READ_CHUNK`] pieces (fallible reservation,
/// cancellation checked before every chunk), then free the host blob.
fn read_payload(payload: Blob, max_bytes: usize, cancel: &CancelToken) -> Result<Vec<u8>, String> {
    let size = payload.size();
    let len = usize::try_from(size)
        .ok()
        .filter(|&n| n <= max_bytes)
        .ok_or_else(|| {
            format!("file is {size} bytes, over the {max_bytes}-byte worker decode limit")
        })?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| format!("cannot reserve {len} bytes for the file: {e}"))?;
    while bytes.len() < len {
        if cancel.is_cancelled() {
            return Err(cancelled());
        }
        let offset = bytes.len();
        let want = u32::try_from(len - offset)
            .unwrap_or(READ_CHUNK)
            .min(READ_CHUNK);
        let chunk = payload.read_range(offset as u64, want);
        if chunk.is_empty() || chunk.len() > len - offset {
            return Err(format!(
                "read-range returned {} bytes at {offset} of {len}",
                chunk.len()
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    drop(payload);
    Ok(bytes)
}

fn decode(task: DecodeTask, payload: Blob, cancel: &CancelToken) -> Result<Blob, String> {
    let (_, worker_max_input) = effective_worker_budget();
    let total_limits = task.limits();
    let max_input = total_limits.memory_ceiling_bytes.min(worker_max_input);
    let bytes = read_payload(payload, max_input, cancel)?;
    if cancel.is_cancelled() {
        return Err(cancelled());
    }
    // Charge the live compressed input slice and decoder/allocator overhead
    // against the worker's linear-memory ceiling before invoking decoders.
    let remaining = total_limits
        .memory_ceiling_bytes
        .saturating_sub(bytes.len())
        .saturating_sub(WORKER_DECODE_OVERHEAD_BYTES);
    if remaining == 0 {
        return Err(format!(
            "file ({} bytes) leaves no decode memory inside the worker budget",
            bytes.len()
        ));
    }
    let decode_limits = DecodeLimits {
        memory_ceiling_bytes: remaining,
    };
    let writer = BlobWriter::new(0);
    decode_bytes_to_stream(
        &bytes,
        decode_limits,
        Rendition::Sdr,
        task.max_texture_dim,
        &mut || cancel.is_cancelled(),
        &mut |chunk| writer.append(chunk),
    )?;
    Ok(writer.finish())
}
