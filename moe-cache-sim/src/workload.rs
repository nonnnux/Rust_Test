//! Trace generators: Zipf, sequential, sudden domain switch, and uniform random.
//! All generators are deterministic given their seeds.

use crate::prng::Rng;

pub const DEFAULT_EXPERTS: u32 = 1024;

pub struct Workload {
    pub name: String,
    pub trace: Vec<u32>,
    /// (phase name, start inclusive, end exclusive) for per-phase reporting.
    pub phases: Vec<(String, usize, usize)>,
}

/// Per-expert sizes in bytes, indexed by expert id.
pub struct ExpertSizes {
    sizes: Vec<u64>,
}

impl ExpertSizes {
    pub fn uniform(n: u32, size: u64) -> Self {
        ExpertSizes {
            sizes: vec![size; n as usize],
        }
    }

    pub fn random(n: u32, min: u64, max: u64, seed: u64) -> Self {
        assert!(max > min, "max must exceed min");
        let mut rng = Rng::new(seed);
        let span = max - min + 1;
        ExpertSizes {
            sizes: (0..n).map(|_| min + rng.next_u64() % span).collect(),
        }
    }

    pub fn size(&self, id: u32) -> u64 {
        self.sizes[id as usize]
    }

    pub fn len(&self) -> usize {
        self.sizes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    pub fn mean(&self) -> f64 {
        if self.sizes.is_empty() {
            return 0.0;
        }
        self.sizes.iter().map(|&s| s as f64).sum::<f64>() / self.sizes.len() as f64
    }
}

/// Normalized CDF of 1/(i+1)^s over i in [0, n).
fn zipf_table(n: u32, s: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(n as usize);
    let mut acc = 0.0;
    for i in 0..n as usize {
        acc += 1.0 / (i as f64 + 1.0).powf(s);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }
    cdf
}

fn sample_zipf(rng: &mut Rng, cdf: &[f64], offset: u32) -> u32 {
    let u = rng.next_f64();
    // u < 1.0 and cdf.last() == 1.0, so a partition point always exists.
    let idx = cdf.partition_point(|&c| c < u);
    offset + idx as u32
}

pub fn zipf(len: usize, n: u32, s: f64, seed: u64) -> Workload {
    let mut rng = Rng::new(seed);
    let cdf = zipf_table(n, s);
    let trace = (0..len).map(|_| sample_zipf(&mut rng, &cdf, 0)).collect();
    Workload {
        name: format!("zipf(s={})", s),
        trace,
        phases: vec![("all".to_string(), 0, len)],
    }
}

pub fn sequential(len: usize, n: u32) -> Workload {
    let trace = (0..len).map(|i| (i % n as usize) as u32).collect();
    Workload {
        name: format!("sequential(n={})", n),
        trace,
        phases: vec![("all".to_string(), 0, len)],
    }
}

pub fn random(len: usize, n: u32, seed: u64) -> Workload {
    let mut rng = Rng::new(seed);
    let trace = (0..len).map(|_| rng.below(n)).collect();
    Workload {
        name: format!("random(n={})", n),
        trace,
        phases: vec![("all".to_string(), 0, len)],
    }
}

/// Two halves with disjoint expert id ranges: a sudden domain switch at len/2.
pub fn domain_switch(len: usize, n: u32, s: f64, seed: u64) -> Workload {
    let half = len / 2;
    let mut rng = Rng::new(seed);
    let cdf = zipf_table(n / 2, s);
    let mut trace = Vec::with_capacity(len);
    for _ in 0..half {
        trace.push(sample_zipf(&mut rng, &cdf, 0));
    }
    for _ in 0..(len - half) {
        trace.push(sample_zipf(&mut rng, &cdf, n / 2));
    }
    Workload {
        name: format!("domain_switch(s={})", s),
        trace,
        phases: vec![
            ("phase_a".to_string(), 0, half),
            ("phase_b".to_string(), half, len),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zipf_ids_in_range_and_skewed() {
        let n = 1024;
        let w = zipf(100_000, n, 1.1, 7);
        assert_eq!(w.trace.len(), 100_000);
        assert!(w.trace.iter().all(|&id| id < n));
        let top = w.trace.iter().filter(|&&id| id < n / 10).count();
        let bottom = w.trace.iter().filter(|&&id| id >= n - n / 10).count();
        assert!(top > bottom, "top={} bottom={}", top, bottom);
    }

    #[test]
    fn sequential_cycles_through_experts() {
        let w = sequential(25, 4);
        let expected: Vec<u32> = (0..25).map(|i| (i % 4) as u32).collect();
        assert_eq!(w.trace, expected);
    }

    #[test]
    fn random_ids_in_range_and_cover_all() {
        let n = 128;
        let w = random(100_000, n, 13);
        assert!(w.trace.iter().all(|&id| id < n));
        let mut seen = vec![false; n as usize];
        for &id in &w.trace {
            seen[id as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn domain_switch_phases_are_disjoint() {
        let n = 1024;
        let len = 10_000;
        let w = domain_switch(len, n, 1.3, 11);
        let half = len / 2;
        assert!(w.trace[..half].iter().all(|&id| id < n / 2));
        assert!(w.trace[half..].iter().all(|&id| id >= n / 2));
        assert_eq!(w.phases.len(), 2);
        assert_eq!(w.phases[0].1, 0);
        assert_eq!(w.phases[0].2, half);
        assert_eq!(w.phases[1].1, half);
        assert_eq!(w.phases[1].2, len);
    }

    #[test]
    fn expert_sizes_uniform_and_mean() {
        let s = ExpertSizes::uniform(4, 2048);
        assert_eq!(s.size(3), 2048);
        assert_eq!(s.mean(), 2048.0);
        assert_eq!(s.len(), 4);
    }

    #[test]
    fn expert_sizes_random_within_bounds() {
        let s = ExpertSizes::random(1000, 100, 200, 42);
        assert!(s.sizes.iter().all(|&v| (100..=200).contains(&v)));
        assert!(s.mean() >= 100.0 && s.mean() <= 200.0);
    }

    #[test]
    #[should_panic]
    fn expert_sizes_random_rejects_invalid_bounds() {
        ExpertSizes::random(4, 200, 100, 42);
    }
}
