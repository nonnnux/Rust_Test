//! Runs every policy on every workload and prints an honest comparison,
//! including cases where PREDICTOR loses to LRU.

use std::fmt::Write as _;

use moe_cache_sim::metrics::compute_from;
use moe_cache_sim::policies::{Belady, Lfu, Lru, Predictor};
use moe_cache_sim::sim::{simulate, Policy, SimConfig};
use moe_cache_sim::workload::{self, ExpertSizes};

fn make_policies() -> Vec<Box<dyn Policy>> {
    vec![
        Box::new(Lru::new()),
        Box::new(Lfu::new()),
        Box::new(Predictor::new()),
        Box::new(Belady::new()),
    ]
}

fn main() {
    let trace_len = 200_000usize;
    let n = workload::DEFAULT_EXPERTS;
    let sizes = ExpertSizes::random(n, 256 * 1024 * 1024, 1024 * 1024 * 1024, 42);
    let capacity = (48.0 * sizes.mean()) as u64;
    let cfg = SimConfig {
        capacity_bytes: capacity,
        ram_hit_latency_ns: 100,
        ssd_read_latency_ns: 5_000,
        ssd_bandwidth_bytes_per_s: 3_500_000_000,
    };

    let mut out = String::new();
    writeln!(out, "MoE expert offload cache simulator").unwrap();
    writeln!(out, "dependencies: Rust std only").unwrap();
    writeln!(
        out,
        "experts={} trace_length={} cache_capacity={:.2} GiB (~48 mean experts, mean expert size={:.1} MiB)",
        n,
        trace_len,
        capacity as f64 / 1073741824.0,
        sizes.mean() / 1048576.0
    )
    .unwrap();
    writeln!(
        out,
        "latency model: RAM hit={} ns; SSD miss={} ns + size/3.5GB/s",
        cfg.ram_hit_latency_ns, cfg.ssd_read_latency_ns
    )
    .unwrap();

    let workloads = vec![
        workload::zipf(trace_len, n, 1.1, 7),
        workload::sequential(trace_len, n),
        workload::domain_switch(trace_len, n, 1.3, 11),
        workload::random(trace_len, n, 13),
    ];

    for w in &workloads {
        writeln!(
            out,
            "\n=== workload: {} (accesses={}) ===",
            w.name,
            w.trace.len()
        )
        .unwrap();
        writeln!(
            out,
            "{:<12} {:>8} {:>14} {:>12} {:>16} {:>16}",
            "policy", "hit%", "ssd_read_GB", "ssd_reads", "total_lat_s", "avg_ms/access"
        )
        .unwrap();
        let (mut lru_hit, mut lru_bytes) = (0.0, 0u64);
        let (mut pred_hit, mut pred_bytes) = (0.0, 0u64);
        for mut p in make_policies() {
            let results = simulate(&w.trace, &|id| sizes.size(id), &cfg, p.as_mut());
            let m = compute_from(&results);
            writeln!(
                out,
                "{:<12} {:>8.2} {:>14.3} {:>12} {:>16.1} {:>16.3}",
                p.name(),
                m.hit_ratio * 100.0,
                m.ssd_read_bytes as f64 / 1e9,
                m.ssd_reads,
                m.total_latency_ns as f64 / 1e9,
                m.avg_latency_ns as f64 / 1e6
            )
            .unwrap();
            if p.name() == "LRU" {
                lru_hit = m.hit_ratio;
                lru_bytes = m.ssd_read_bytes;
            }
            if p.name() == "PREDICTOR" {
                pred_hit = m.hit_ratio;
                pred_bytes = m.ssd_read_bytes;
            }
            if w.phases.len() > 1 {
                for (phase, s, e) in &w.phases {
                    let pm = compute_from(&results[*s..*e]);
                    writeln!(
                        out,
                        "    {:<12} phase {:<9} hit%={:6.2} ssd_read_GB={:8.3}",
                        p.name(),
                        phase,
                        pm.hit_ratio * 100.0,
                        pm.ssd_read_bytes as f64 / 1e9
                    )
                    .unwrap();
                }
            }
        }
        let d_hit = (pred_hit - lru_hit) * 100.0;
        let d_gb = (pred_bytes as f64 - lru_bytes as f64) / 1e9;
        let verdict = if d_hit < 0.0 || d_gb > 0.0 {
            "REGRESSION vs LRU (reported, not hidden)"
        } else {
            "PREDICTOR >= LRU on this workload"
        };
        writeln!(
            out,
            "  PREDICTOR vs LRU: hit {:+.2}%p, ssd {:+.3} GB -> {}",
            d_hit, d_gb, verdict
        )
        .unwrap();
    }

    print!("{}", out);
    let _ = std::fs::write("report.txt", &out);
}
