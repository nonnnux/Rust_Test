use moe_cache_sim::metrics::compute_from;
use moe_cache_sim::policies::{Belady, Lfu, Lru, Predictor};
use moe_cache_sim::sim::{simulate, Policy, SimConfig};
use moe_cache_sim::workload::{self, ExpertSizes};

const SIZE: u64 = 1024;

fn cfg(capacity_entries: u64) -> SimConfig {
    SimConfig {
        capacity_bytes: capacity_entries * SIZE,
        ram_hit_latency_ns: 100,
        ssd_read_latency_ns: 5_000,
        ssd_bandwidth_bytes_per_s: 1_000_000_000,
    }
}

fn hits(trace: &[u32], cap: u64, policy: &mut dyn Policy) -> Vec<bool> {
    let sizes = ExpertSizes::uniform(4096, SIZE);
    simulate(trace, &|id| sizes.size(id), &cfg(cap), policy)
        .into_iter()
        .map(|r| r.hit)
        .collect()
}

#[test]
fn lru_known_sequence() {
    let trace = [1, 2, 1, 3, 1, 2];
    let mut lru = Lru::new();
    assert_eq!(
        hits(&trace, 2, &mut lru),
        vec![false, false, true, false, true, false]
    );
}

#[test]
fn lru_capacity_one() {
    let trace = [1, 1, 2, 2, 1, 1];
    let mut lru = Lru::new();
    assert_eq!(
        hits(&trace, 1, &mut lru),
        vec![false, true, false, true, false, true]
    );
}

#[test]
fn lfu_keeps_frequent_expert() {
    let trace = [1, 1, 1, 2, 3, 1];
    let mut lfu = Lfu::new();
    let mut lru = Lru::new();
    let lfu_hits = hits(&trace, 2, &mut lfu);
    let lru_hits = hits(&trace, 2, &mut lru);
    assert!(lfu_hits[5], "LFU should still hold expert 1");
    assert!(!lru_hits[5], "LRU evicted expert 1 at this point");
}

#[test]
fn belady_beats_lru_on_cyclic_trace() {
    let trace: Vec<u32> = [1, 2, 3].into_iter().cycle().take(9).collect();
    let mut belady = Belady::new();
    let mut lru = Lru::new();
    let b = hits(&trace, 2, &mut belady);
    let l = hits(&trace, 2, &mut lru);
    assert_eq!(l.iter().filter(|&&h| h).count(), 0, "LRU should miss everywhere");
    assert!(
        b.iter().filter(|&&h| h).count() > 0,
        "Belady should exploit future knowledge"
    );
}

#[test]
fn oversized_expert_always_misses_and_reads_ssd() {
    let sizes = ExpertSizes::uniform(16, 4 * SIZE);
    let trace = [7, 7, 7];
    let mut lru = Lru::new();
    let results = simulate(&trace, &|id| sizes.size(id), &cfg(2), &mut lru);
    assert!(results.iter().all(|r| !r.hit));
    assert_eq!(
        results.iter().map(|r| r.ssd_bytes).sum::<u64>(),
        3 * 4 * SIZE
    );
}

#[test]
fn zero_capacity_means_all_misses() {
    let sizes = ExpertSizes::uniform(16, SIZE);
    let trace = [1, 1, 2, 2];
    let mut lru = Lru::new();
    let results = simulate(&trace, &|id| sizes.size(id), &cfg(0), &mut lru);
    assert!(results.iter().all(|r| !r.hit));
    assert_eq!(results.iter().map(|r| r.ssd_bytes).sum::<u64>(), 4 * SIZE);
}

#[test]
fn empty_trace_produces_no_results() {
    let sizes = ExpertSizes::uniform(16, SIZE);
    let mut lru = Lru::new();
    let results = simulate(&[], &|id| sizes.size(id), &cfg(2), &mut lru);
    assert!(results.is_empty());
    let m = compute_from(&results);
    assert_eq!(m.hit_ratio, 0.0);
    assert!(!m.hit_ratio.is_nan());
}

#[test]
fn single_expert_becomes_all_hits_after_warmup() {
    let trace = [3, 3, 3, 3];
    let mut lru = Lru::new();
    assert_eq!(hits(&trace, 1, &mut lru), vec![false, true, true, true]);
}

#[test]
fn causal_policies_are_prefix_deterministic() {
    let full = workload::domain_switch(6_000, 256, 1.3, 11);
    let k = 2_000;
    let sizes = ExpertSizes::random(256, 256 * 1024 * 1024, 1024 * 1024 * 1024, 42);
    let cfg = SimConfig {
        capacity_bytes: (8.0 * sizes.mean()) as u64,
        ram_hit_latency_ns: 100,
        ssd_read_latency_ns: 5_000,
        ssd_bandwidth_bytes_per_s: 3_500_000_000,
    };
    macro_rules! check {
        ($p:expr) => {{
            let mut full_policy = $p;
            let full_results =
                simulate(&full.trace, &|id| sizes.size(id), &cfg, &mut full_policy);
            let mut prefix_policy = $p;
            let prefix_results =
                simulate(&full.trace[..k], &|id| sizes.size(id), &cfg, &mut prefix_policy);
            assert_eq!(
                full_results[..k],
                prefix_results[..],
                "causal policy must not depend on future accesses"
            );
        }};
    }
    check!(Lru::new());
    check!(Lfu::new());
    check!(Predictor::new());
}

#[test]
fn predictor_handles_domain_switch() {
    let w = workload::domain_switch(20_000, 256, 1.3, 11);
    let sizes = ExpertSizes::random(256, 256 * 1024 * 1024, 1024 * 1024 * 1024, 42);
    let cfg = SimConfig {
        capacity_bytes: (16.0 * sizes.mean()) as u64,
        ram_hit_latency_ns: 100,
        ssd_read_latency_ns: 5_000,
        ssd_bandwidth_bytes_per_s: 3_500_000_000,
    };
    let mut p = Predictor::new();
    let results = simulate(&w.trace, &|id| sizes.size(id), &cfg, &mut p);
    let m = compute_from(&results);
    assert!(m.hit_ratio > 0.0);
    assert!(m.hit_ratio <= 1.0);
    assert!(m.ssd_read_bytes > 0);
}
