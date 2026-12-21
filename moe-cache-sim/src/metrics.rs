//! Aggregation of per-access results into hit ratio, SSD read volume and
//! estimated inference latency. Empty inputs yield zeros, never NaN.

use crate::sim::AccessResult;

#[derive(Debug, Clone, Copy)]
pub struct Metrics {
    pub accesses: u64,
    pub hits: u64,
    pub hit_ratio: f64,
    pub ssd_read_bytes: u64,
    pub ssd_reads: u64,
    pub total_latency_ns: u64,
    pub avg_latency_ns: f64,
}

pub fn compute_from(results: &[AccessResult]) -> Metrics {
    let accesses = results.len() as u64;
    let hits = results.iter().filter(|r| r.hit).count() as u64;
    let ssd_reads = results.iter().filter(|r| r.ssd_bytes > 0).count() as u64;
    let ssd_read_bytes = results.iter().map(|r| r.ssd_bytes).sum();
    let total_latency_ns = results.iter().map(|r| r.latency_ns).sum();
    let hit_ratio = if accesses == 0 {
        0.0
    } else {
        hits as f64 / accesses as f64
    };
    let avg_latency_ns = if accesses == 0 {
        0.0
    } else {
        total_latency_ns as f64 / accesses as f64
    };
    Metrics {
        accesses,
        hits,
        hit_ratio,
        ssd_read_bytes,
        ssd_reads,
        total_latency_ns,
        avg_latency_ns,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_results_give_zero_not_nan() {
        let m = compute_from(&[]);
        assert_eq!(m.accesses, 0);
        assert_eq!(m.hit_ratio, 0.0);
        assert!(!m.hit_ratio.is_nan());
        assert_eq!(m.avg_latency_ns, 0.0);
        assert_eq!(m.ssd_read_bytes, 0);
        assert_eq!(m.total_latency_ns, 0);
    }

    #[test]
    fn known_results_aggregate() {
        let results = vec![
            AccessResult {
                hit: true,
                latency_ns: 100,
                ssd_bytes: 0,
            },
            AccessResult {
                hit: false,
                latency_ns: 1_100,
                ssd_bytes: 1000,
            },
            AccessResult {
                hit: false,
                latency_ns: 1_100,
                ssd_bytes: 1000,
            },
            AccessResult {
                hit: true,
                latency_ns: 100,
                ssd_bytes: 0,
            },
        ];
        let m = compute_from(&results);
        assert_eq!(m.accesses, 4);
        assert_eq!(m.hits, 2);
        assert_eq!(m.hit_ratio, 0.5);
        assert_eq!(m.ssd_read_bytes, 2000);
        assert_eq!(m.ssd_reads, 2);
        assert_eq!(m.total_latency_ns, 2400);
        assert_eq!(m.avg_latency_ns, 600.0);
    }
}
