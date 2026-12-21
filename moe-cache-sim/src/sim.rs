//! Simulation engine. The default `Policy::access` implements the shared
//! demand-paging mechanics; policies only choose victims and observe outcomes.

use crate::cache::CacheStore;

pub struct SimConfig {
    pub capacity_bytes: u64,
    pub ram_hit_latency_ns: u64,
    pub ssd_read_latency_ns: u64,
    pub ssd_bandwidth_bytes_per_s: u64,
}

impl SimConfig {
    /// SSD miss cost = fixed read latency + transfer time at the given bandwidth.
    pub fn miss_latency_ns(&self, size: u64) -> u64 {
        let transfer =
            (size as f64 / self.ssd_bandwidth_bytes_per_s as f64 * 1e9).ceil() as u64;
        self.ssd_read_latency_ns + transfer
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessResult {
    pub hit: bool,
    pub latency_ns: u64,
    pub ssd_bytes: u64,
}

/// Next occurrence of expert `id` strictly after position `pos`, if any.
/// Only Belady (the offline upper bound) is allowed to call this.
pub type NextUse<'a> = dyn Fn(u32, usize) -> Option<usize> + 'a;

pub trait Policy {
    fn name(&self) -> &'static str;
    fn store(&self) -> &CacheStore;
    fn store_mut(&mut self) -> &mut CacheStore;

    /// Pick one victim while the cache cannot fit the incoming expert.
    /// Called only when the store is non-empty. Causal policies must not use
    /// any information beyond `pos` (in particular `next_use` is off-limits).
    fn choose_victim(
        &mut self,
        incoming: u32,
        pos: usize,
        prev: Option<u32>,
        next_use: &NextUse,
    ) -> Option<u32>;

    /// Learning hook invoked on every access with the latest observation.
    fn notify_access(&mut self, _id: u32, _pos: usize, _prev: Option<u32>) {}

    /// Outcome hook invoked after every access, hit or miss.
    fn on_outcome(&mut self, _hit: bool, _pos: usize) {}

    fn access(
        &mut self,
        id: u32,
        size: u64,
        pos: usize,
        prev: Option<u32>,
        next_use: &NextUse,
        cfg: &SimConfig,
    ) -> AccessResult {
        self.notify_access(id, pos, prev);
        let result = if self.store().contains(id) {
            self.store_mut().touch(id, pos);
            AccessResult {
                hit: true,
                latency_ns: cfg.ram_hit_latency_ns,
                ssd_bytes: 0,
            }
        } else if size > cfg.capacity_bytes || cfg.capacity_bytes == 0 {
            // Oversized experts (or a zero-sized cache) bypass the cache:
            // every access is a miss that reads the expert from SSD.
            AccessResult {
                hit: false,
                latency_ns: cfg.miss_latency_ns(size),
                ssd_bytes: size,
            }
        } else {
            while self.store().bytes + size > cfg.capacity_bytes {
                match self.choose_victim(id, pos, prev, next_use) {
                    Some(victim) => {
                        self.store_mut().remove(victim);
                    }
                    None => break,
                }
            }
            self.store_mut().insert(id, size, pos);
            AccessResult {
                hit: false,
                latency_ns: cfg.miss_latency_ns(size),
                ssd_bytes: size,
            }
        };
        self.on_outcome(result.hit, pos);
        result
    }
}

/// Builds a next-use oracle from occurrence lists. O(trace) to build,
/// O(log occurrences) per query.
pub fn build_next_use(trace: &[u32]) -> impl Fn(u32, usize) -> Option<usize> + '_ {
    let mut occ: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    for (i, &id) in trace.iter().enumerate() {
        occ.entry(id).or_default().push(i);
    }
    move |id, pos| {
        occ.get(&id).and_then(|v| {
            let k = v.partition_point(|&p| p <= pos);
            v.get(k).copied()
        })
    }
}

pub fn simulate(
    trace: &[u32],
    size_of: &dyn Fn(u32) -> u64,
    cfg: &SimConfig,
    policy: &mut dyn Policy,
) -> Vec<AccessResult> {
    let next_use = build_next_use(trace);
    let mut results = Vec::with_capacity(trace.len());
    for (pos, &id) in trace.iter().enumerate() {
        let prev = if pos == 0 { None } else { Some(trace[pos - 1]) };
        let size = size_of(id);
        results.push(policy.access(id, size, pos, prev, &next_use, cfg));
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn miss_latency_includes_transfer() {
        let cfg = SimConfig {
            capacity_bytes: 1 << 30,
            ram_hit_latency_ns: 100,
            ssd_read_latency_ns: 5_000,
            ssd_bandwidth_bytes_per_s: 1 << 30,
        };
        assert_eq!(cfg.miss_latency_ns(1 << 30), 5_000 + 1_000_000_000);
        assert_eq!(cfg.miss_latency_ns(0), 5_000);
        assert_eq!(cfg.miss_latency_ns(1), 5_001);
    }

    #[test]
    fn next_use_finds_following_occurrence() {
        let trace = vec![5, 7, 5, 9, 7];
        let nu = build_next_use(&trace);
        assert_eq!(nu(5, 0), Some(2));
        assert_eq!(nu(5, 2), None);
        assert_eq!(nu(7, 1), Some(4));
        assert_eq!(nu(7, 4), None);
        assert_eq!(nu(9, 0), Some(3));
        assert_eq!(nu(9, 3), None);
        assert_eq!(nu(42, 0), None);
    }
}
