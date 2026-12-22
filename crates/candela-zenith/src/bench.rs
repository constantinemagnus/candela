#![forbid(unsafe_code)]

//! `--bench-frames` / `--bench-scrub` / `--bench-prefetch-scrub` accumulators.

use std::time::Instant;

/// Value at quantile `q` (nearest rank) of an ascending-sorted slice.
fn quantile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (q * (sorted.len() - 1) as f32).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

/// (p50, p95, p99) of `v`.
pub fn percentiles(v: &[f32]) -> (f32, f32, f32) {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    (quantile(&s, 0.50), quantile(&s, 0.95), quantile(&s, 0.99))
}

/// `--bench-frames N`: N consecutive animated draws.
pub struct FrameBench {
    pub target: u64,
    pub draws: u64,
    pub started: bool,
    pub done: bool,
    /// Draw-start to draw-start, ms (one fewer than `draws`).
    pub intervals_ms: Vec<f32>,
    /// Time spent inside `draw`, ms.
    pub cpu_ms: Vec<f32>,
    pub last_start: Option<Instant>,
}

impl FrameBench {
    pub fn new(target: u64) -> Self {
        let target = target.max(1);
        let cap = usize::try_from(target).unwrap_or(0).min(1 << 16);
        Self {
            target,
            draws: 0,
            started: false,
            done: false,
            intervals_ms: Vec::with_capacity(cap),
            cpu_ms: Vec::with_capacity(cap),
            last_start: None,
        }
    }

    pub fn running(&self) -> bool {
        self.started && !self.done
    }
}

/// `--bench-scrub N`: N Next/Prev steps, then wait for the final image.
pub struct ScrubBench {
    pub target: u32,
    pub steps: u32,
    pub dir: isize,
    pub start: Option<Instant>,
    pub cancelled_base: u64,
    pub errors_base: u64,
    pub done: bool,
}

impl ScrubBench {
    pub fn new(target: u32) -> Self {
        Self {
            target,
            steps: 0,
            dir: 1,
            start: None,
            cancelled_base: 0,
            errors_base: 0,
            done: false,
        }
    }

    pub fn stepping(&self) -> bool {
        self.start.is_some() && !self.done && self.steps < self.target
    }
}

/// `--bench-prefetch-scrub N`: N Next steps (ping-pong at the folder ends),
/// each taken only once the previous image is installed and neighbour
/// prefetch has settled; records each step's perceived latency.
pub struct PrefetchScrubBench {
    pub target: u32,
    pub steps: u32,
    pub dir: isize,
    pub started: bool,
    /// A step was taken and its image is not installed (or failed) yet.
    pub armed: bool,
    pub latencies_ms: Vec<f32>,
    pub hits: u32,
    pub misses: u32,
    pub errors: u32,
    pub done: bool,
}

impl PrefetchScrubBench {
    pub fn new(target: u32) -> Self {
        Self {
            target,
            steps: 0,
            dir: 1,
            started: false,
            armed: false,
            latencies_ms: Vec::with_capacity(usize::try_from(target).unwrap_or(0).min(1 << 16)),
            hits: 0,
            misses: 0,
            errors: 0,
            done: false,
        }
    }

    /// Ready for the next step (caller also requires an idle pipeline).
    pub fn stepping(&self) -> bool {
        self.started && !self.done && !self.armed && self.steps < self.target
    }

    /// The armed step's image is on screen after `total_ms`.
    pub fn record(&mut self, cache_hit: bool, total_ms: f32) {
        if !self.armed {
            return;
        }
        self.armed = false;
        self.latencies_ms.push(total_ms);
        if cache_hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    /// The armed step's load failed.
    pub fn record_error(&mut self) {
        if self.armed {
            self.armed = false;
            self.errors += 1;
        }
    }

    /// (p50, p95, max) of the recorded latencies.
    pub fn summary(&self) -> (f32, f32, f32) {
        let mut s = self.latencies_ms.clone();
        s.sort_by(f32::total_cmp);
        let max = s.last().copied().unwrap_or(0.0);
        (quantile(&s, 0.50), quantile(&s, 0.95), max)
    }
}
