//! Shared cache store used by every policy. Policies differ only in how they
//! pick victims; hit/miss mechanics, byte accounting and latency attribution
//! live in `sim.rs` so they cannot drift apart.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct EntryMeta {
    pub size: u64,
    pub last_pos: usize,
    pub freq: u64,
}

#[derive(Default)]
pub struct CacheStore {
    pub map: HashMap<u32, EntryMeta>,
    pub bytes: u64,
}

impl CacheStore {
    pub fn new() -> Self {
        CacheStore::default()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn get(&self, id: u32) -> Option<&EntryMeta> {
        self.map.get(&id)
    }

    pub fn contains(&self, id: u32) -> bool {
        self.map.contains_key(&id)
    }

    pub fn touch(&mut self, id: u32, pos: usize) {
        if let Some(e) = self.map.get_mut(&id) {
            e.last_pos = pos;
            e.freq += 1;
        }
    }

    pub fn insert(&mut self, id: u32, size: u64, pos: usize) {
        self.bytes += size;
        self.map.insert(
            id,
            EntryMeta {
                size,
                last_pos: pos,
                freq: 1,
            },
        );
    }

    pub fn remove(&mut self, id: u32) -> Option<EntryMeta> {
        let e = self.map.remove(&id)?;
        self.bytes -= e.size;
        Some(e)
    }

    /// Owned snapshot of all entries, so policies can rank victims without
    /// holding a borrow on the store.
    pub fn candidates(&self) -> Vec<(u32, EntryMeta)> {
        self.map.iter().map(|(&id, &e)| (id, e)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_touch_remove_accounting() {
        let mut c = CacheStore::new();
        c.insert(1, 100, 0);
        c.insert(2, 200, 1);
        assert_eq!(c.bytes, 300);
        assert_eq!(c.len(), 2);
        c.touch(1, 5);
        let e = c.get(1).unwrap();
        assert_eq!(e.last_pos, 5);
        assert_eq!(e.freq, 2);
        let removed = c.remove(1).unwrap();
        assert_eq!(removed.size, 100);
        assert_eq!(c.bytes, 200);
        assert!(c.remove(99).is_none());
        assert_eq!(c.bytes, 200);
    }

    #[test]
    fn candidates_reflect_current_entries() {
        let mut c = CacheStore::new();
        c.insert(1, 100, 0);
        c.insert(2, 200, 1);
        let mut ids: Vec<u32> = c.candidates().into_iter().map(|(id, _)| id).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn touch_on_missing_entry_is_noop() {
        let mut c = CacheStore::new();
        c.touch(7, 3);
        assert!(c.is_empty());
        assert_eq!(c.bytes, 0);
    }
}
