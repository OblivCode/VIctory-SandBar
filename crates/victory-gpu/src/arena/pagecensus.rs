//! Census of the arena pages the title writes through its other views
//! (`VICTORY_ARENA_PAGE_CENSUS=1`; off unless asked for, nothing runs when
//! off): every guard fault on an aliased arena page (`crate::watch`, with or
//! without the hooks) notes its 4 KiB page; each frame the pages noted are
//! held against the last eight frames.
//!
//! What it tells: how many distinct pages and 64 KiB blocks are written a
//! frame, how many were written the frame before too, how many are new
//! (none of the last eight), and the hot set: pages written in at least six
//! of the last eight frames (and in all eight). A small, stable hot set can be
//! taken from the guards and copied whole every frame with no fault and no
//! compare; the rest stays guarded.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering::{AcqRel, Relaxed};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock};

const PAGE: usize = 4096;
const BLOCK: usize = 64 << 10;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_PAGE_CENSUS") || crate::watch::hot_on())
}

/// Pages noted since the last take (fault path: no lock, no allocation).
const RING: usize = 1 << 16;
static RING_AT: [AtomicUsize; RING] = [const { AtomicUsize::new(0) }; RING];
static NEXT: AtomicUsize = AtomicUsize::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// A guard fault at `at`, an aliased arena page's address the title wrote.
pub(crate) fn note(at: usize) {
    if !on() {
        return;
    }
    let i = NEXT.fetch_add(1, Relaxed);
    if i < RING {
        RING_AT[i].store(at / PAGE + 1, Relaxed);
    } else {
        DROPPED.fetch_add(1, Relaxed);
    }
}

#[derive(Default)]
struct State {
    frame: u64,
    /// Pages and faults of the frame being gathered.
    now: HashSet<usize>,
    faults_now: u64,
    /// Each page's last eight frames, a bit each (bit 0: the last frame rolled).
    history: HashMap<usize, u8>,
    /// The same of 64 KiB view blocks, and the hot ones with the frame they
    /// became hot (`crate::watch::hot_on`).
    block_history: HashMap<usize, u8>,
    hot: HashMap<usize, u64>,
    hot_made: u64,
    hot_ended: u64,
    // Sums over the frames rolled since the last line.
    frames: u64,
    faults: u64,
    pages: u64,
    blocks: u64,
    again: u64,
    new: u64,
    hot6: u64,
    hot8: u64,
    hot6_blocks: u64,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// At each submission: the ring taken into this frame's pages, and the frame
/// rolled into the history when it changed.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    let n = NEXT.swap(0, AcqRel).min(RING);
    let mut s = state();
    for slot in &RING_AT[..n] {
        let page = slot.swap(0, Relaxed);
        if page != 0 {
            s.now.insert(page - 1);
        }
    }
    s.faults_now += n as u64;
    let frame = crate::host::moment() >> 32;
    if frame == s.frame {
        return;
    }
    s.frame = frame;
    roll(&mut s);
    if crate::watch::hot_on() {
        learn_hot(&mut s, frame);
    }
}

/// At each sweep, before the line notes are taken: every hot page noted
/// whole (they are writable, nothing else tells their writes).
pub(crate) fn note_hot() {
    if !crate::watch::hot_on() {
        return;
    }
    let pages: Vec<usize> = state().hot.keys().copied().collect();
    for page in pages {
        let _ = super::hooks::note_store(page * PAGE, PAGE);
    }
}

/// Pages written in 6+ of the last 8 frames become hot; a hot page is
/// guarded again after `HOT_FRAMES` frames (noted once more: what it took
/// before is sent) and learnt anew.
fn learn_hot(s: &mut State, frame: u64) {
    let ended: Vec<usize> = s.hot.iter().filter(|&(_, &since)| frame.saturating_sub(since) > crate::watch::HOT_FRAMES).map(|(&p, _)| p).collect();
    for p in ended {
        s.hot.remove(&p);
        s.history.remove(&p);
        crate::watch::hot_page(p, false);
        let _ = super::hooks::note_store(p * PAGE, PAGE);
        s.hot_ended += 1;
    }
    let new: Vec<usize> = s.history.iter().filter(|&(p, bits)| bits.count_ones() >= 6 && !s.hot.contains_key(p)).map(|(&p, _)| p).collect();
    for p in new {
        s.hot.insert(p, frame);
        crate::watch::hot_page(p, true);
        s.hot_made += 1;
    }
}

fn roll(s: &mut State) {
    let now = std::mem::take(&mut s.now);
    let mut again = 0u64;
    let mut new = 0u64;
    for bits in s.history.values_mut() {
        *bits <<= 1;
    }
    for &page in &now {
        let bits = s.history.entry(page).or_insert(0);
        if *bits & 0b10 != 0 {
            again += 1;
        }
        if *bits == 0 {
            new += 1;
        }
        *bits |= 1;
    }
    s.history.retain(|_, bits| *bits != 0);
    let hot6: Vec<usize> = s.history.iter().filter(|(_, b)| b.count_ones() >= 6).map(|(&p, _)| p).collect();
    let hot8 = s.history.values().filter(|b| **b == 0xff).count();
    let hot6_blocks: HashSet<usize> = hot6.iter().map(|p| p * PAGE / BLOCK).collect();
    let blocks: HashSet<usize> = now.iter().map(|p| p * PAGE / BLOCK).collect();
    s.frames += 1;
    s.faults += std::mem::take(&mut s.faults_now);
    s.pages += now.len() as u64;
    s.blocks += blocks.len() as u64;
    s.again += again;
    s.new += new;
    s.hot6 += hot6.len() as u64;
    s.hot8 += hot8 as u64;
    s.hot6_blocks += hot6_blocks.len() as u64;
}

/// The census line (with the arena's frame line).
pub(crate) fn line() {
    if !on() {
        return;
    }
    let mut s = state();
    if s.frames == 0 {
        return;
    }
    let f = s.frames as f64;
    let mb = |pages: f64| pages * PAGE as f64 / (1 << 20) as f64;
    tracing::info!(
        "arena page census (VICTORY_ARENA_PAGE_CENSUS): a frame over {} frames: {:.0} guard faults on aliased arena pages, \
         {:.0} distinct 4 KiB pages ({:.1} MB) in {:.0} 64 KiB blocks ({:.1} MB); of the pages {:.0} written the frame before too, \
         {:.0} new (none of the last 8 frames); hot set: {:.0} pages ({:.2} MB) written in 6+ of the last 8 frames, in {:.0} blocks \
         ({:.1} MB), {:.0} pages in all 8; {} pages known; {} notes dropped; hot pages (VICTORY_ARENA_HOT): {} now, \n         {} made and {} ended since the last line, {:.1} made writable again a frame after their block's guard",
        s.frames,
        s.faults as f64 / f,
        s.pages as f64 / f,
        mb(s.pages as f64 / f),
        s.blocks as f64 / f,
        s.blocks as f64 / f * BLOCK as f64 / (1 << 20) as f64,
        s.again as f64 / f,
        s.new as f64 / f,
        s.hot6 as f64 / f,
        mb(s.hot6 as f64 / f),
        s.hot6_blocks as f64 / f,
        s.hot6_blocks as f64 / f * BLOCK as f64 / (1 << 20) as f64,
        s.hot8 as f64 / f,
        s.history.len(),
        DROPPED.swap(0, Relaxed),
        s.hot.len(),
        s.hot_made,
        s.hot_ended,
        crate::watch::hot_left() as f64 / f,
    );
    let keep = std::mem::take(&mut s.history);
    let block_history = std::mem::take(&mut s.block_history);
    let hot = std::mem::take(&mut s.hot);
    let frame = s.frame;
    *s = State { frame, history: keep, block_history, hot, ..Default::default() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_written_every_frame_become_hot_and_others_do_not() {
        let mut s = State::default();
        for frame in 0..8 {
            s.now.insert(10);
            if frame % 2 == 0 {
                s.now.insert(20);
            }
            s.now.insert(1000 + frame);
            roll(&mut s);
        }
        assert_eq!(s.history[&10], 0xff);
        assert_eq!(s.history[&20].count_ones(), 4);
        assert_eq!(s.frames, 8);
        // The last roll: 10 hot in all 8; 20 not hot; each 1000+ page new.
        assert!(s.hot8 >= 1);
        assert_eq!(s.new, 8 + 2);
        assert_eq!(s.again, 7);
    }
}
