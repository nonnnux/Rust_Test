//! Cache policies: LRU, LFU, Belady's offline OPT (upper bound), and PREDICTOR,
//! a causal self-learning policy that never looks at future accesses.
//!
//! PREDICTOR maintains an exponentially-weighted Markov model of expert
//! transitions learned only from the observed prefix (prev -> current), plus
//! recency and frequency statistics. On a miss it scores every cached candidate
//! by how likely it is to be needed soon given the incoming expert and the
//! previous one, and evicts the lowest-scoring candidate. When the miss rate
//! spikes (e.g. a domain switch), the prediction weight is damped so the policy
//! falls back to recency/frequency and re-learns.

use std::collections::HashMap;

use crate::cache::{CacheStore, EntryMeta};
use crate::sim::{NextUse, Policy};

pub struct Lru {
    store: CacheStore,
}

impl Lru {
    pub fn new() -> Self {
        Lru {
            store: CacheStore::new(),
        }
    }
}

impl Default for Lru {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for Lru {
    fn name(&self) -> &'static str {
        "LRU"
    }
    fn store(&self) -> &CacheStore {
        &self.store
    }
    fn store_mut(&mut self) -> &mut CacheStore {
        &mut self.store
    }
    fn choose_victim(
        &mut self,
        _incoming: u32,
        _pos: usize,
        _prev: Option<u32>,
        _next_use: &NextUse,
    ) -> Option<u32> {
        self.store
            .candidates()
            .into_iter()
            .min_by_key(|(_, e)| e.last_pos)
            .map(|(id, _)| id)
    }
}

pub struct Lfu {
    store: CacheStore,
}

impl Lfu {
    pub fn new() -> Self {
        Lfu {
            store: CacheStore::new(),
        }
    }
}

impl Default for Lfu {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for Lfu {
    fn name(&self) -> &'static str {
        "LFU"
    }
    fn store(&self) -> &CacheStore {
        &self.store
    }
    fn store_mut(&mut self) -> &mut CacheStore {
        &mut self.store
    }
    fn choose_victim(
        &mut self,
        _incoming: u32,
        _pos: usize,
        _prev: Option<u32>,
        _next_use: &NextUse,
    ) -> Option<u32> {
        self.store
            .candidates()
            .into_iter()
            .min_by_key(|(_, e)| (e.freq, e.last_pos))
            .map(|(id, _)| id)
    }
}

/// Offline optimal: evicts the expert whose next use is farthest in the future
/// (or never). Uses future knowledge, so it is an upper bound, not a
/// deployable policy.
pub struct Belady {
    store: CacheStore,
}

impl Belady {
    pub fn new() -> Self {
        Belady {
            store: CacheStore::new(),
        }
    }
}

impl Default for Belady {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for Belady {
    fn name(&self) -> &'static str {
        "BELADY-OPT"
    }
    fn store(&self) -> &CacheStore {
        &self.store
    }
    fn store_mut(&mut self) -> &mut CacheStore {
        &mut self.store
    }
    fn choose_victim(
        &mut self,
        _incoming: u32,
        pos: usize,
        _prev: Option<u32>,
        next_use: &NextUse,
    ) -> Option<u32> {
        self.store
            .candidates()
            .into_iter()
            .max_by_key(|(id, _)| next_use(*id, pos).unwrap_or(usize::MAX))
            .map(|(id, _)| id)
    }
}

pub struct Predictor {
    store: CacheStore,
    /// EMA of transition counts: (from, to) -> expected count.
    trans: HashMap<(u32, u32), f64>,
    /// EMA of total transitions out of each expert.
    trans_total: HashMap<u32, f64>,
    /// EMA of miss indicator, used to damp predictions after a domain switch.
    miss_ema: f64,
}

const ALPHA: f64 = 0.05;
const MISS_EMA_ALPHA: f64 = 0.01;
const W_REC: f64 = 1.0;
const W_FREQ: f64 = 8.0;
const W_PRED: f64 = 24.0;

impl Predictor {
    pub fn new() -> Self {
        Predictor {
            store: CacheStore::new(),
            trans: HashMap::new(),
            trans_total: HashMap::new(),
            miss_ema: 0.0,
        }
    }

    /// Smoothed estimate of P(next = to | current = from), from observed history only.
    fn next_prob(&self, from: u32, to: u32) -> f64 {
        match self.trans_total.get(&from) {
            Some(&tot) if tot > 0.0 => self.trans.get(&(from, to)).copied().unwrap_or(0.0) / tot,
            _ => 0.0,
        }
    }

    fn score(&self, id: u32, e: &EntryMeta, incoming: u32, prev: Option<u32>, pos: usize) -> f64 {
        let age = pos.saturating_sub(e.last_pos) as f64;
        let recency = 1.0 / (1.0 + age);
        let freq_rate = e.freq as f64 / (pos as f64 + 1.0);
        let mut pred = self.next_prob(incoming, id);
        if let Some(p) = prev {
            pred += 0.5 * self.next_prob(p, id);
        }
        let adapt = (1.0 - self.miss_ema).max(0.1);
        W_REC * recency + W_FREQ * freq_rate + W_PRED * pred * adapt
    }
}

impl Default for Predictor {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for Predictor {
    fn name(&self) -> &'static str {
        "PREDICTOR"
    }
    fn store(&self) -> &CacheStore {
        &self.store
    }
    fn store_mut(&mut self) -> &mut CacheStore {
        &mut self.store
    }

    fn notify_access(&mut self, id: u32, _pos: usize, prev: Option<u32>) {
        if let Some(p) = prev {
            let key = (p, id);
            let cur = self.trans.get(&key).copied().unwrap_or(0.0);
            self.trans.insert(key, cur + ALPHA * (1.0 - cur));
            let tot = self.trans_total.get(&p).copied().unwrap_or(0.0);
            self.trans_total.insert(p, tot + ALPHA * (1.0 - tot));
        }
    }

    fn on_outcome(&mut self, hit: bool, _pos: usize) {
        let target = if hit { 0.0 } else { 1.0 };
        self.miss_ema += MISS_EMA_ALPHA * (target - self.miss_ema);
    }

    fn choose_victim(
        &mut self,
        incoming: u32,
        pos: usize,
        prev: Option<u32>,
        _next_use: &NextUse,
    ) -> Option<u32> {
        let cands = self.store.candidates();
        cands
            .into_iter()
            .min_by(|a, b| {
                let sa = self.score(a.0, &a.1, incoming, prev, pos);
                let sb = self.score(b.0, &b.1, incoming, prev, pos);
                sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(id, _)| id)
    }
}
