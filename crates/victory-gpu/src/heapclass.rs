//! The title's own word on which of its GPU memory the CPU reads
//! (`VICTORY_HEAP_CLASSES`, off by default).
//!
//! Every placed buffer and texture the title makes in its heap 0 (cached)
//! or heap 2 (write-combined; the 1277 MiB pool, heap slot 2) gets its
//! memory from one small function of the title's, which is given the
//! resource's CPU access as the title declared it: 0 the GPU only, 1 the
//! CPU writes it, 2 the CPU reads it back, 3 both. `victory-hle`'s
//! `heapclass` hooks that function and the two heaps' allocators and frees
//! (the title's bytes are checked first, by their hash, and nothing is
//! hooked if any differs), and tells [`allocated`], [`allocated_unknown`]
//! and [`freed`]. Nothing the title does changes: the hooks only look.
//!
//! Ported from the ReVIctory fork, commit ee24708f (its
//! `VICTORY_RECOMP_READBACK`, `crates/victory-recomp/src/mem.rs` and
//! `crates/victory-gpu/src/recomp_mem.rs`), which replaces the function
//! instead and measured, in the same build of the title (1.0.2.1), 956 of
//! the 971 MB of these allocations declared as never read back, its copy-back
//! from 8.8 to 0.5 ms a frame (its aggressive mode) and ~38k refreshes a
//! frame left out. Its conservative mode is the one taken here, narrowed to
//! what this fork's copies can hold to; where that cannot be told, things
//! stay as they were.
//!
//! What the classes change, part by part (`VICTORY_HEAP_CLASSES=1` all of
//! them; or a comma list of `refresh`, `back`, `textures`; `classes` alone
//! only keeps the classes, for the counts):
//!
//! - `refresh`: a title buffer's own copy (not a window, not in place) whose
//!   whole span lies in one allocation declared GPU-only is *armed* once a
//!   submission has refreshed all of it (its refreshes are widened to the
//!   whole span until then). An armed copy's refreshes are left out at
//!   submission (`crate::shadow::Shadow::update`): no write-watch asking,
//!   nothing compared or copied; the copy is only kept alive with the list.
//!   Every writer of title memory we know of (DirectStorage, Bink, file
//!   reads, remaps, our buffer copies, the title's `CopyMemoryToMemory`, a
//!   flight's landing) gives the allocation a new number ([`written`],
//!   [`landed`]), which disarms every copy armed for the old one, until it
//!   has been refreshed whole again; the copy a landing came out of holds
//!   the bytes, and stays armed (`Shadow::class_landed`). A copy disarmed
//!   or failing to arm 16 times stops trying ([`gave_up`]). The title's own
//!   CPU is not such a writer: it declared it does not write there after
//!   the first use.
//! - `back`: what shaders write into an armed copy stays on the card: it is
//!   not snapshotted, compared or landed in title memory (and the copy's
//!   refreshes are left out as above, or a refresh could put title memory's
//!   older bytes over it). Title memory there keeps the bytes from before.
//!   So any other reader of those bytes would read old ones: another copy's
//!   refresh or shader write over them (an armed one's left-out refresh
//!   too), a buffer copy, fill, placed copy or step of ours read at
//!   submission, or the title's `CopyMemoryToMemory`. The first such reader
//!   *demotes* the allocation ([`read_by`]): it never skips again, and its
//!   copy-backs come back. That one reader still reads the old bytes (said
//!   in the log, the first 16 times). Not told: a texture's staging or a
//!   movie plane read at submission (their title ranges are not at hand
//!   there), and the title's CPU, which declared it does not read there.
//! - `textures`: a texture of the kinds `crate::texback` copies back for the
//!   title's CPU (the ocean's height maps) is not copied back when its
//!   memory is in an allocation declared as not read by the CPU (0 or 1).
//!   The water textures the title reads are declared 3 (ReVIctory's trace).
//!
//! Left as they were: windows (a window can show several allocations, and
//! title memory is how two copies of the same bytes see each other's
//! writes); copies in place (nothing to copy anyway); the GPU arena
//! (`VICTORY_ARENA_UPLOAD` already takes it out of watching: allocations in
//! it are not classed); allocations made some other way than through the
//! hooked functions (unknown: as before); memory declared CPU-written or
//! read.
//!
//! `VICTORY_HEAP_CLASSES_STATS=1` (with the above, in diagnostics builds;
//! off by default): a line
//! every 5 s with the live allocations by class and what each part skipped
//! and kept, per frame.
#![cfg(windows)]

use std::cell::Cell;
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::RwLock;

/// Parts of [`parts`]: refreshes of armed copies left out.
pub const REFRESH: u8 = 1;
/// Shader writes into armed copies not landed (and their refreshes left out).
pub const BACK: u8 = 2;
/// Texture copy-backs of memory the CPU does not read left out.
pub const TEXTURES: u8 = 4;
/// The classes kept (any part).
pub const CLASSES: u8 = 8;

/// The title's declared CPU access: the GPU only.
pub const GPU_ONLY: u8 = 0;

#[cfg(test)]
static TEST_PARTS: AtomicU8 = AtomicU8::new(0);

/// `VICTORY_HEAP_CLASSES` as parts ([`REFRESH`], [`BACK`], [`TEXTURES`],
/// [`CLASSES`]); 0 off.
pub fn parts() -> u8 {
    #[cfg(test)]
    {
        TEST_PARTS.load(Relaxed)
    }
    #[cfg(not(test))]
    {
        static PARTS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *PARTS.get_or_init(|| parse(std::env::var("VICTORY_HEAP_CLASSES").ok().as_deref()))
    }
}

/// What a value of `VICTORY_HEAP_CLASSES` asks for.
fn parse(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        None | Some("" | "0") => 0,
        Some("1") => CLASSES | REFRESH | BACK | TEXTURES,
        Some(list) => list.split(',').fold(0, |parts, word| {
            parts
                | match word.trim() {
                    "classes" => CLASSES,
                    "refresh" => CLASSES | REFRESH,
                    "back" => CLASSES | BACK,
                    "textures" => CLASSES | TEXTURES,
                    _ => 0,
                }
        }),
    }
}

/// Whether the classes are kept (the hooks are wanted).
pub fn on() -> bool {
    parts() != 0
}

/// Whether refreshes of armed copies are left out (`refresh`, and `back`,
/// which needs it).
pub(crate) fn skips_refresh() -> bool {
    parts() & (REFRESH | BACK) != 0
}

/// Whether shader writes into armed copies stay on the card.
pub(crate) fn skips_back() -> bool {
    parts() & BACK != 0
}

/// Whether copies are armed at all (their refreshes widened until then).
pub(crate) fn arms() -> bool {
    skips_refresh()
}

#[cfg(feature = "diagnostics")]
fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_CLASSES_STATS").is_some_and(|v| v == "1"))
}

/// One live allocation, by its first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    end: u64,
    access: u8,
    heap: u8,
    /// Its number: new when it is made and whenever a writer we know of
    /// writes it ([`written`]); a copy is armed for one number.
    id: u64,
    /// The copy whose shader writes were kept on the card (0: none).
    owner: u64,
    /// A reader other than the owner came: never skipped again.
    demoted: bool,
}

/// An allocation declared GPU-only, not demoted, outside the arena: what a
/// copy can be armed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Class {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) id: u64,
    /// The copy whose shader writes stay on the card (0: none, [`owned`]).
    pub(crate) owner: u64,
}

static MAP: RwLock<BTreeMap<u64, Entry>> = RwLock::new(BTreeMap::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
/// Raised at every change of [`MAP`], for the threads' caches.
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// Live entries per 1 MiB of addresses (folded into 256 counters), and
/// entries with an owner: most asks are answered by one load.
const BUCKETS: usize = 256;
const SHIFT: u32 = 20;
static LIVE: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];
static OWNED: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];
static OWNED_ALL: AtomicU64 = AtomicU64::new(0);

/// Live allocations and bytes by declared access.
static LIVE_N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LIVE_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Counts since the last line ([`log`]).
mod c {
    pub(super) const REFRESH_SKIPPED: usize = 0;
    pub(super) const REFRESH_SKIPPED_BYTES: usize = 1;
    pub(super) const BACK_SKIPPED: usize = 2;
    pub(super) const BACK_SKIPPED_BYTES: usize = 3;
    pub(super) const BACK_KEPT_UNARMED: usize = 4;
    pub(super) const TEX_SKIPPED: usize = 5;
    pub(super) const TEX_KEPT_READ: usize = 6;
    pub(super) const TEX_KEPT_UNKNOWN: usize = 7;
    pub(super) const ARMED: usize = 8;
    pub(super) const WIDENED: usize = 9;
    pub(super) const RENUMBERED: usize = 10;
    pub(super) const DEMOTED: usize = 11;
    pub(super) const UNKNOWN_ALLOCS: usize = 12;
    pub(super) const GAVE_UP: usize = 13;
    pub(super) const N: usize = 14;
}
static COUNTS: [AtomicU64; c::N] = [const { AtomicU64::new(0) }; c::N];

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Relaxed);
}

fn buckets(start: u64, end: u64) -> impl Iterator<Item = usize> {
    let (first, last) = (start >> SHIFT, end.saturating_sub(1) >> SHIFT);
    let n = if start >= end { 0 } else { (last - first + 1).min(BUCKETS as u64) };
    (0..n).map(move |k| ((first + k) as usize) & (BUCKETS - 1))
}

fn any_in(counters: &[AtomicU32; BUCKETS], start: u64, end: u64) -> bool {
    buckets(start, end).any(|b| counters[b].load(Relaxed) != 0)
}

fn add_buckets(counters: &[AtomicU32; BUCKETS], start: u64, end: u64, add: bool) {
    for b in buckets(start, end) {
        if add {
            counters[b].fetch_add(1, Relaxed);
        } else {
            counters[b].fetch_sub(1, Relaxed);
        }
    }
}

fn new_id() -> u64 {
    NEXT_ID.fetch_add(1, Relaxed)
}

/// Takes `entry` (at `start`) out of the counts.
fn forget(start: u64, entry: &Entry) {
    let a = usize::from(entry.access & 3);
    LIVE_N[a].fetch_sub(1, Relaxed);
    LIVE_BYTES[a].fetch_sub(entry.end - start, Relaxed);
    add_buckets(&LIVE, start, entry.end, false);
    if entry.owner != 0 {
        add_buckets(&OWNED, start, entry.end, false);
        OWNED_ALL.fetch_sub(1, Relaxed);
    }
}

/// Removes every entry overlapping `[start, end)`.
fn clear(map: &mut BTreeMap<u64, Entry>, start: u64, end: u64) -> bool {
    let mut stale: Vec<u64> = map.range(start..end).map(|(&k, _)| k).collect();
    if let Some((&k, e)) = map.range(..start).next_back()
        && e.end > start
    {
        stale.push(k);
    }
    for k in &stale {
        if let Some(e) = map.remove(k) {
            forget(*k, &e);
        }
    }
    !stale.is_empty()
}

/// The title made an allocation of `len` bytes at `at` in heap `heap` (1:
/// write-combined, 2: cached) through the hooked function, declared with
/// CPU access `access` (0-3). An entry it overlaps is gone (freed some other
/// way).
pub fn allocated(at: u64, len: u64, access: u8, heap: u8) {
    let Some(end) = at.checked_add(len).filter(|_| at != 0 && len != 0) else {
        return;
    };
    let access = access & 3;
    let mut map = MAP.write().unwrap_or_else(|e| e.into_inner());
    clear(&mut map, at, end);
    map.insert(at, Entry { end, access, heap, id: new_id(), owner: 0, demoted: false });
    LIVE_N[usize::from(access)].fetch_add(1, Relaxed);
    LIVE_BYTES[usize::from(access)].fetch_add(len, Relaxed);
    add_buckets(&LIVE, at, end, true);
    GENERATION.fetch_add(1, Release);
}

/// The title made an allocation in one of the heaps that did not come
/// through the hooked function (its class is not known): what it overlaps
/// is gone, and nothing is kept for it (as before).
pub fn allocated_unknown(at: u64, len: u64) {
    let Some(end) = at.checked_add(len).filter(|_| at != 0 && len != 0) else {
        return;
    };
    count(c::UNKNOWN_ALLOCS, 1);
    if !any_in(&LIVE, at, end) {
        return;
    }
    let mut map = MAP.write().unwrap_or_else(|e| e.into_inner());
    if clear(&mut map, at, end) {
        GENERATION.fetch_add(1, Release);
    }
}

/// The title frees the allocation that begins at `at` (through one of the
/// heaps' frees).
pub fn freed(at: u64) {
    if at == 0 || !any_in(&LIVE, at, at + 1) {
        return;
    }
    let mut map = MAP.write().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = map.remove(&at) {
        forget(at, &e);
        GENERATION.fetch_add(1, Release);
    }
}

/// No entry (an empty slot of [`CACHE`]).
const EMPTY: Entry = Entry { end: 0, access: 0, heap: 0, id: 0, owner: 0, demoted: false };

crate::hot_local::hot_local! {
    /// The last entries found, with the [`GENERATION`] they were found in.
    static CACHE: Cell<(u64, [(u64, Entry); 4], usize)> = const { Cell::new((0, [(0, EMPTY); 4], 0)) };
}

/// The entry that holds all of `[from, to)`, with its first byte.
fn holding(from: u64, to: u64) -> Option<(u64, Entry)> {
    if from >= to || !any_in(&LIVE, from, to) {
        return None;
    }
    let generation = GENERATION.load(Acquire);
    let (seen, cached, next) = CACHE.get();
    if seen == generation
        && let Some(&hit) = cached.iter().find(|(start, e)| e.end != 0 && *start <= from && to <= e.end)
    {
        return Some(hit);
    }
    let hit = {
        let map = MAP.read().unwrap_or_else(|e| e.into_inner());
        map.range(..=from).next_back().filter(|(_, e)| e.end >= to).map(|(&k, &e)| (k, e))
    }?;
    let (mut cached, next) = if seen == generation { (cached, next) } else { ([(0, EMPTY); 4], 0) };
    cached[next & 3] = hit;
    CACHE.set((generation, cached, (next + 1) & 3));
    Some(hit)
}

/// Whether `[from, to)` meets the GPU arena (left to `crate::arena`).
fn in_arena(from: u64, to: u64) -> bool {
    crate::arena::range().is_some_and(|(lo, hi)| (from as usize) < hi && (to as usize) > lo)
}

/// The GPU-only allocation (not demoted, not in the arena) that holds all of
/// `[from, to)`, if there is one.
pub(crate) fn gpu_only(from: u64, to: u64) -> Option<Class> {
    if parts() == 0 {
        return None;
    }
    let (start, e) = holding(from, to)?;
    (e.access == GPU_ONLY && !e.demoted && !in_arena(start, e.end)).then_some(Class { start, end: e.end, id: e.id, owner: e.owner })
}

/// Gives every entry overlapping `[at, at + len)` a new number; the old and
/// new numbers of each.
fn renumber(at: u64, len: u64) -> Vec<(u64, u64)> {
    let Some(end) = at.checked_add(len).filter(|_| len != 0 && parts() != 0) else {
        return Vec::new();
    };
    if !any_in(&LIVE, at, end) {
        return Vec::new();
    }
    let first = {
        let map = MAP.read().unwrap_or_else(|e| e.into_inner());
        let before = map.range(..at).next_back().filter(|(_, e)| e.end > at).map(|(&k, _)| k);
        match before.or_else(|| map.range(at..end).next().map(|(&k, _)| k)) {
            Some(k) => k,
            None => return Vec::new(),
        }
    };
    let mut map = MAP.write().unwrap_or_else(|e| e.into_inner());
    let mut changed = Vec::new();
    for (_, e) in map.range_mut(first..end) {
        if e.end <= at {
            continue;
        }
        let id = new_id();
        changed.push((e.id, id));
        e.id = id;
    }
    if !changed.is_empty() {
        count(c::RENUMBERED, changed.len() as u64);
        GENERATION.fetch_add(1, Release);
    }
    changed
}

thread_local! {
    /// Inside [`landing`]: the writes told are a landing's, of which the
    /// copy it came out of tells ([`landed`]).
    static LANDING: Cell<u32> = const { Cell::new(0) };
}

/// A writer we know of wrote title memory `[at, at + len)`: the copies armed
/// for what it overlaps are disarmed. (Not inside [`landing`].)
pub(crate) fn written(at: u64, len: u64) {
    if parts() == 0 || LANDING.get() != 0 {
        return;
    }
    renumber(at, len);
}

/// Runs `f`, a landing of shader writes into title memory whose copy tells
/// [`landed`] itself afterwards (or [`written`] outside this, if it cannot):
/// the notices of the writes inside it (`crate::arena::wrote`) do not
/// renumber, or the copy would be disarmed by its own landing.
pub(crate) fn landing<R>(f: impl FnOnce() -> R) -> R {
    struct Out;
    impl Drop for Out {
        fn drop(&mut self) {
            LANDING.set(LANDING.get() - 1);
        }
    }
    LANDING.set(LANDING.get() + 1);
    let _out = Out;
    f()
}

/// A flight's shader writes into `[at, at + len)` were landed in title
/// memory by the copy they were declared for: as [`written`], and the old
/// and new numbers, so that the copy itself, which holds those bytes, stays
/// armed ([`crate::shadow::Shadow`]'s `class_landed`).
pub(crate) fn landed(at: u64, len: u64) -> Vec<(u64, u64)> {
    renumber(at, len)
}

/// Shader writes declared through copy `copy` (armed for `class`) stay on
/// the card: the copy is the allocation's owner, of which any other reader
/// is told ([`read_by`]).
pub(crate) fn owned(class: Class, copy: u64, bytes: u64) {
    count(c::BACK_SKIPPED, 1);
    count(c::BACK_SKIPPED_BYTES, bytes);
    if class.owner == copy {
        return;
    }
    let mut map = MAP.write().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = map.get_mut(&class.start)
        && e.id == class.id
        && e.owner == 0
    {
        e.owner = copy;
        add_buckets(&OWNED, class.start, e.end, true);
        OWNED_ALL.fetch_add(1, Relaxed);
        // (The threads' caches show the owner from now on.)
        GENERATION.fetch_add(1, Release);
    }
}

/// Whether any allocation has shader writes kept on the card.
pub(crate) fn any_owned() -> bool {
    OWNED_ALL.load(Relaxed) != 0
}

/// `[at, at + len)` of title memory is read at submission by `reader` (a
/// copy's number; 0 for a step of ours, a buffer copy or the like): an
/// allocation in it whose shader writes another copy kept on the card is
/// demoted (never skipped again, and given a new number, so that its owner
/// lands from now on).
pub(crate) fn read_by(at: u64, len: u64, reader: u64) {
    let Some(end) = at.checked_add(len).filter(|_| len != 0) else {
        return;
    };
    if !any_owned() || !any_in(&OWNED, at, end) {
        return;
    }
    let meets = |e: &Entry| e.owner != 0 && e.owner != reader && !e.demoted;
    let found = {
        let map = MAP.read().unwrap_or_else(|e| e.into_inner());
        let before = map.range(..at).next_back().filter(|(_, e)| e.end > at && meets(e)).is_some();
        before || map.range(at..end).any(|(_, e)| meets(e))
    };
    if !found {
        return;
    }
    let mut map = MAP.write().unwrap_or_else(|e| e.into_inner());
    let first = map.range(..at).next_back().filter(|(_, e)| e.end > at).map_or(at, |(&k, _)| k);
    let mut demoted = Vec::new();
    for (&start, e) in map.range_mut(first..end) {
        if e.end <= at || !meets(e) {
            continue;
        }
        demoted.push((start, e.end, e.owner, e.heap));
        add_buckets(&OWNED, start, e.end, false);
        OWNED_ALL.fetch_sub(1, Relaxed);
        e.owner = 0;
        e.demoted = true;
        e.id = new_id();
    }
    drop(map);
    if demoted.is_empty() {
        return;
    }
    GENERATION.fetch_add(1, Release);
    count(c::DEMOTED, demoted.len() as u64);
    let before = DEMOTED_ALL.fetch_add(demoted.len() as u64, Relaxed);
    if before < 16 {
        for (start, end, owner, heap) in demoted {
            tracing::info!(
                allocation = format_args!("{start:#x}+{:#x}", end - start),
                heap,
                owner,
                reader,
                read = format_args!("{at:#x}+{len:#x}"),
                "heap classes: an allocation the title declared GPU-only, whose shader writes stayed on the card, is read \
                 by something else; it lands its writes from now on, and this read saw the bytes from before \
                 (VICTORY_HEAP_CLASSES)"
            );
        }
    }
}

/// Whether a texture of a kind copied back for the title's CPU
/// (`crate::texback`) whose memory begins at `at` is left on the card: its
/// allocation is declared as not read by the CPU.
pub(crate) fn skips_texture_back(at: u64) -> bool {
    if parts() & TEXTURES == 0 || at == 0 {
        return false;
    }
    match holding(at, at + 1) {
        Some((_, e)) if e.access & 2 == 0 => {
            count(c::TEX_SKIPPED, 1);
            true
        }
        Some(_) => {
            count(c::TEX_KEPT_READ, 1);
            false
        }
        None => {
            count(c::TEX_KEPT_UNKNOWN, 1);
            false
        }
    }
}

/// A refresh of `bytes` of an armed copy left out.
pub(crate) fn refresh_skipped(bytes: u64) {
    count(c::REFRESH_SKIPPED, 1);
    count(c::REFRESH_SKIPPED_BYTES, bytes);
}

/// Shader writes into a copy that could be armed but is not (yet) are landed.
pub(crate) fn back_kept_unarmed() {
    count(c::BACK_KEPT_UNARMED, 1);
}

/// A copy was armed.
pub(crate) fn armed() {
    count(c::ARMED, 1);
}

/// A refresh was widened to its copy's whole span, to arm it.
pub(crate) fn widened() {
    count(c::WIDENED, 1);
}

/// A copy stopped trying to be armed.
pub(crate) fn gave_up() {
    count(c::GAVE_UP, 1);
}

/// Whether the hooks are in, said once (`victory-hle`'s `heapclass`).
pub fn hooked(installed: bool) {
    let p = parts();
    let named: Vec<&str> =
        [(REFRESH, "refresh"), (BACK, "back"), (TEXTURES, "textures")].iter().filter(|(b, _)| p & b != 0).map(|(_, n)| *n).collect();
    if installed {
        tracing::info!(
            parts = %named.join(","),
            "heap classes: the title's heap 0/2 allocations are classed by its declared CPU access (VICTORY_HEAP_CLASSES)"
        );
    } else {
        tracing::warn!("heap classes: not hooked, nothing is classed and everything stays as before (VICTORY_HEAP_CLASSES)");
    }
}

/// The 5 s line (`VICTORY_HEAP_CLASSES_STATS=1`, diagnostics builds), per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    if parts() == 0 || !stats_on() {
        return;
    }
    let n: [u64; c::N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let f = frames.max(1.0);
    let per = |i: usize| n[i] as f64 / f;
    let mb = |i: usize| n[i] as f64 / f / (1 << 20) as f64;
    let live: [(u64, u64); 4] = std::array::from_fn(|i| (LIVE_N[i].load(Relaxed), LIVE_BYTES[i].load(Relaxed) >> 20));
    tracing::info!(
        "heap classes per frame (VICTORY_HEAP_CLASSES_STATS): refreshes left out {:.0} ({:.2} MB), shader writes kept on the card \
         {:.0} ({:.2} MB), landed for copies not armed {:.0}, texture copy-backs left out {:.1} / kept {:.1} (+{:.1} unknown); \
         {:.1} armed, {:.1} widened, {:.1} renumbered, {:.2} gave up, {:.1} unknown allocations; {:.2} demoted ({} in all); live \
         allocations GPU-only {} ({} MB), CPU-write {} ({} MB), CPU-read {} ({} MB), both {} ({} MB)",
        per(c::REFRESH_SKIPPED),
        mb(c::REFRESH_SKIPPED_BYTES),
        per(c::BACK_SKIPPED),
        mb(c::BACK_SKIPPED_BYTES),
        per(c::BACK_KEPT_UNARMED),
        per(c::TEX_SKIPPED),
        per(c::TEX_KEPT_READ),
        per(c::TEX_KEPT_UNKNOWN),
        per(c::ARMED),
        per(c::WIDENED),
        per(c::RENUMBERED),
        per(c::GAVE_UP),
        per(c::UNKNOWN_ALLOCS),
        per(c::DEMOTED),
        DEMOTED_ALL.load(Relaxed),
        live[0].0,
        live[0].1,
        live[1].0,
        live[1].1,
        live[2].0,
        live[2].1,
        live[3].0,
        live[3].1,
    );
}

#[cfg(feature = "diagnostics")]
fn pool_map_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_CLASSES_POOL_MAP").is_some_and(|v| v == "1"))
}

/// The title's GPU pool (the one `VICTORY_POOL_MIRROR` mirrors) by 64 KiB
/// blocks against the classes (`VICTORY_HEAP_CLASSES_POOL_MAP=1`,
/// diagnostics builds, with the classes kept and the mirror on): how much of
/// it could go to the card a block at a time (only GPU-only allocations in
/// it) and how much must stay where the CPU reads it.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_pool_map() {
    if parts() == 0 || !pool_map_on() {
        return;
    }
    let Some((start, end)) = crate::arena::mirror::pool_range() else {
        return;
    };
    let (start, end) = (start as u64, end as u64);
    let held = crate::arena::mirror::pool_committed();
    let map = PoolMap::of(&MAP.read().unwrap_or_else(|e| e.into_inner()), start, end, &held);
    let mb = |b: u64| b >> 20;
    let blk = |n: u64| (n * BLOCK) >> 20;
    tracing::info!(
        "heap classes over the pool (VICTORY_HEAP_CLASSES_POOL_MAP): {} MB in {} blocks of 64 KiB; GPU-only whole {} MB ({} \
         runs, longest {} MB), GPU-only with a part unclassed {} MB, CPU access only {} MB, mixed GPU-only and CPU {} MB, \
         nothing classed {} MB; classed bytes in it GPU-only {} MB, CPU-write {} MB, CPU-read {} MB, both {} MB (heap 1: {} MB, \
         heap 2: {} MB, other {} MB); {} allocations, {} not on 64 KiB edges, {} sharing a block with another class; the mirror holds {} MB of card memory: GPU-only whole {} MB, GPU-only part {} MB, CPU only {} MB, mixed {} MB, no live allocation {} MB",
        mb(end - start),
        map.blocks,
        blk(map.gpu_whole),
        map.gpu_runs,
        blk(map.gpu_longest),
        blk(map.gpu_part),
        blk(map.cpu),
        blk(map.mixed),
        blk(map.empty),
        mb(map.bytes[0]),
        mb(map.bytes[1]),
        mb(map.bytes[2]),
        mb(map.bytes[3]),
        mb(map.heap_bytes[1]),
        mb(map.heap_bytes[2]),
        mb(map.heap_bytes[0] + map.heap_bytes[3]),
        map.allocations,
        map.unaligned,
        map.shared,
        blk(map.held.iter().sum()),
        blk(map.held[0]),
        blk(map.held[1]),
        blk(map.held[2]),
        blk(map.held[3]),
        blk(map.held[4]),
    );
}

/// The block [`PoolMap`] counts by.
#[cfg(any(feature = "diagnostics", test))]
const BLOCK: u64 = 64 << 10;

/// [`log_pool_map`]'s counts.
#[cfg(any(feature = "diagnostics", test))]
#[derive(Debug, Default, PartialEq, Eq)]
struct PoolMap {
    blocks: u64,
    /// Blocks wholly of GPU-only allocations.
    gpu_whole: u64,
    /// Runs of such blocks, and the longest (in blocks).
    gpu_runs: u64,
    gpu_longest: u64,
    /// Blocks with GPU-only allocations and the rest of the block unclassed.
    gpu_part: u64,
    /// Blocks with only allocations the CPU writes or reads.
    cpu: u64,
    /// Blocks with both.
    mixed: u64,
    /// Blocks with no allocation known.
    empty: u64,
    /// Bytes of allocations in the pool by declared access, and by heap.
    bytes: [u64; 4],
    heap_bytes: [u64; 4],
    allocations: u64,
    /// Allocations whose first or end byte is not on a block's edge.
    unaligned: u64,
    /// Allocations in a block with one of the other side (GPU-only and CPU).
    shared: u64,
    /// Blocks the mirror holds card memory for, by kind: GPU-only whole,
    /// GPU-only part, CPU only, mixed, no live allocation.
    held: [u64; 5],
}

#[cfg(any(feature = "diagnostics", test))]
impl PoolMap {
    fn of(map: &BTreeMap<u64, Entry>, start: u64, end: u64, held: &[(usize, usize)]) -> Self {
        let mut out = PoolMap { blocks: (end - start).div_ceil(BLOCK), ..Default::default() };
        let n = out.blocks as usize;
        // Per block: bytes covered, and the sides seen (1 GPU-only, 2 CPU).
        let mut covered = vec![0u32; n];
        let mut sides = vec![0u8; n];
        let first = map.range(..start).next_back().filter(|(_, e)| e.end > start);
        let entries: Vec<(u64, Entry)> = first.into_iter().chain(map.range(start..end)).map(|(&k, &e)| (k, e)).collect();
        for &(at, e) in &entries {
            let (lo, hi) = (at.max(start), e.end.min(end));
            if lo >= hi {
                continue;
            }
            out.allocations += 1;
            out.bytes[usize::from(e.access & 3)] += hi - lo;
            out.heap_bytes[usize::from(e.heap & 3)] += hi - lo;
            if at % BLOCK != 0 || e.end % BLOCK != 0 {
                out.unaligned += 1;
            }
            let side = if e.access & 3 == GPU_ONLY { 1 } else { 2 };
            for b in (lo - start) / BLOCK..=(hi - 1 - start) / BLOCK {
                let (b_lo, b_hi) = (start + b * BLOCK, (start + (b + 1) * BLOCK).min(end));
                covered[b as usize] += (hi.min(b_hi) - lo.max(b_lo)) as u32;
                sides[b as usize] |= side;
            }
        }
        for &(at, e) in &entries {
            let (lo, hi) = (at.max(start), e.end.min(end));
            if lo < hi && ((lo - start) / BLOCK..=(hi - 1 - start) / BLOCK).any(|b| sides[b as usize] == 3) {
                out.shared += 1;
            }
        }
        let mut run = 0u64;
        let mut kinds = vec![0u8; n];
        for b in 0..n {
            let size = ((start + (b as u64 + 1) * BLOCK).min(end) - (start + b as u64 * BLOCK)) as u32;
            let whole_gpu = sides[b] == 1 && covered[b] >= size;
            kinds[b] = match sides[b] {
                0 => 4,
                1 if whole_gpu => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            };
            *[&mut out.gpu_whole, &mut out.gpu_part, &mut out.cpu, &mut out.mixed, &mut out.empty][usize::from(kinds[b])] += 1;
            if whole_gpu {
                if run == 0 {
                    out.gpu_runs += 1;
                }
                run += 1;
                out.gpu_longest = out.gpu_longest.max(run);
            } else {
                run = 0;
            }
        }
        for &(from, to) in held {
            for b in from..to.min(n) {
                out.held[usize::from(kinds[b])] += 1;
            }
        }
        out
    }
}

/// Demotions since the start (the line's count).
static DEMOTED_ALL: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());

    fn reset(parts: u8) -> std::sync::MutexGuard<'static, ()> {
        let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut map = MAP.write().unwrap();
        let keys: Vec<u64> = map.keys().copied().collect();
        for k in keys {
            let e = map.remove(&k).unwrap();
            forget(k, &e);
        }
        drop(map);
        GENERATION.fetch_add(1, Release);
        TEST_PARTS.store(parts, Relaxed);
        guard
    }

    #[test]
    fn the_pool_map_sorts_blocks_by_the_classes_in_them() {
        let e = |end, access| Entry { end, access, heap: 1, id: 1, owner: 0, demoted: false };
        let p = 0x10_0000_0000u64;
        let mut map = BTreeMap::new();
        // Blocks 0-1 GPU-only whole; block 2 half GPU-only; block 3 CPU and
        // GPU-only (mixed); block 4 CPU-write only; block 5 empty.
        map.insert(p, e(p + 2 * BLOCK, 0));
        map.insert(p + 2 * BLOCK, e(p + 2 * BLOCK + BLOCK / 2, 0));
        map.insert(p + 3 * BLOCK, e(p + 3 * BLOCK + 0x100, 0));
        map.insert(p + 3 * BLOCK + 0x100, e(p + 5 * BLOCK, 1));
        // Before the pool, reaching into nothing of it.
        map.insert(p - BLOCK, e(p, 0));
        let m = PoolMap::of(&map, p, p + 6 * BLOCK, &[(1, 2), (4, 6)]);
        assert_eq!((m.blocks, m.gpu_whole, m.gpu_runs, m.gpu_longest), (6, 2, 1, 2));
        assert_eq!((m.gpu_part, m.mixed, m.cpu, m.empty), (1, 1, 1, 1));
        assert_eq!((m.allocations, m.unaligned, m.shared), (4, 3, 2));
        assert_eq!(m.bytes[0], 2 * BLOCK + BLOCK / 2 + 0x100);
        assert_eq!(m.bytes[1], 2 * BLOCK - 0x100);
        assert_eq!(m.held, [1, 0, 1, 0, 1]);
    }

    #[test]
    fn the_switch_names_its_parts() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("1")), CLASSES | REFRESH | BACK | TEXTURES);
        assert_eq!(parse(Some("refresh, textures")), CLASSES | REFRESH | TEXTURES);
        assert_eq!(parse(Some("classes")), CLASSES);
        assert_eq!(parse(Some("nonsense")), 0);
    }

    #[test]
    fn only_gpu_only_allocations_holding_the_whole_range_are_classes() {
        let _g = reset(CLASSES | REFRESH | BACK);
        allocated(0xd_0000_0000, 0x10000, 0, 2);
        allocated(0xd_0001_0000, 0x10000, 1, 2);
        allocated(0xd_0002_0000, 0x10000, 2, 1);
        allocated(0xd_0003_0000, 0x10000, 3, 1);
        let c = gpu_only(0xd_0000_0100, 0xd_0000_0200).unwrap();
        assert_eq!((c.start, c.end), (0xd_0000_0000, 0xd_0001_0000));
        // Wider than the allocation, or another class, or nothing there.
        assert!(gpu_only(0xd_0000_0000, 0xd_0001_0001).is_none());
        assert!(gpu_only(0xd_0001_0000, 0xd_0001_0100).is_none());
        assert!(gpu_only(0xd_0002_0000, 0xd_0002_0100).is_none());
        assert!(gpu_only(0xd_0003_0000, 0xd_0003_0100).is_none());
        assert!(gpu_only(0xe_0000_0000, 0xe_0000_0100).is_none());
        // Off: nothing is a class.
        TEST_PARTS.store(0, Relaxed);
        assert!(gpu_only(0xd_0000_0100, 0xd_0000_0200).is_none());
    }

    #[test]
    fn a_free_or_an_overlapping_allocation_ends_a_class() {
        let _g = reset(CLASSES | REFRESH);
        allocated(0xd_1000_0000, 0x4000, 0, 2);
        assert!(gpu_only(0xd_1000_0000, 0xd_1000_4000).is_some());
        freed(0xd_1000_0000);
        assert!(gpu_only(0xd_1000_0000, 0xd_1000_4000).is_none());
        // Freed some other way: a new allocation over it replaces it.
        allocated(0xd_1000_0000, 0x4000, 0, 2);
        allocated(0xd_1000_2000, 0x4000, 2, 2);
        assert!(gpu_only(0xd_1000_0000, 0xd_1000_1000).is_none());
        allocated(0xd_1000_0000, 0x8000, 0, 2);
        allocated_unknown(0xd_1000_1000, 0x100);
        assert!(gpu_only(0xd_1000_0000, 0xd_1000_1000).is_none());
        assert_eq!(LIVE_N.iter().map(|n| n.load(Relaxed)).sum::<u64>(), 0);
    }

    #[test]
    fn a_known_write_renumbers_what_it_meets_and_only_that() {
        let _g = reset(CLASSES | REFRESH);
        allocated(0xd_2000_0000, 0x1000, 0, 2);
        allocated(0xd_2000_1000, 0x1000, 0, 2);
        let (a, b) = (gpu_only(0xd_2000_0000, 0xd_2000_1000).unwrap(), gpu_only(0xd_2000_1000, 0xd_2000_2000).unwrap());
        written(0xd_2000_0ff0, 0x8);
        assert_ne!(gpu_only(0xd_2000_0000, 0xd_2000_1000).unwrap().id, a.id);
        assert_eq!(gpu_only(0xd_2000_1000, 0xd_2000_2000).unwrap().id, b.id);
        let moved = landed(0xd_2000_1800, 0x10);
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].0, b.id);
        assert_eq!(gpu_only(0xd_2000_1000, 0xd_2000_2000).unwrap().id, moved[0].1);
    }

    #[test]
    fn another_reader_demotes_an_owned_allocation_and_its_owner_does_not() {
        let _g = reset(CLASSES | REFRESH | BACK);
        allocated(0xd_3000_0000, 0x10000, 0, 2);
        let class = gpu_only(0xd_3000_0000, 0xd_3001_0000).unwrap();
        owned(class, 7, 0x100);
        assert!(any_owned());
        read_by(0xd_3000_0000, 0x100, 7);
        assert!(gpu_only(0xd_3000_0000, 0xd_3001_0000).is_some());
        // Outside it: nothing.
        read_by(0xd_3001_0000, 0x100, 0);
        assert!(gpu_only(0xd_3000_0000, 0xd_3001_0000).is_some());
        read_by(0xd_2fff_ff00, 0x200, 0);
        assert!(gpu_only(0xd_3000_0000, 0xd_3001_0000).is_none());
        assert!(!any_owned());
        // A new allocation there starts afresh.
        allocated(0xd_3000_0000, 0x10000, 0, 2);
        assert!(gpu_only(0xd_3000_0000, 0xd_3001_0000).is_some());
    }

    #[test]
    fn a_landing_leaves_the_number_to_its_copy_and_an_owner_shows() {
        let _g = reset(CLASSES | REFRESH | BACK);
        allocated(0xd_5000_0000, 0x1000, 0, 2);
        let first = gpu_only(0xd_5000_0000, 0xd_5000_1000).unwrap();
        // Inside a landing the write's notice renumbers nothing.
        landing(|| written(0xd_5000_0000, 0x10));
        assert_eq!(gpu_only(0xd_5000_0000, 0xd_5000_1000).unwrap().id, first.id);
        written(0xd_5000_0000, 0x10);
        let second = gpu_only(0xd_5000_0000, 0xd_5000_1000).unwrap();
        assert_ne!(second.id, first.id);
        assert_eq!(second.owner, 0);
        // The cached lookup shows the owner once there is one.
        owned(second, 9, 0x10);
        assert_eq!(gpu_only(0xd_5000_0000, 0xd_5000_1000).unwrap().owner, 9);
    }

    #[test]
    fn texture_copy_backs_are_left_out_only_where_the_cpu_does_not_read() {
        let _g = reset(CLASSES | TEXTURES);
        allocated(0xd_4000_0000, 0x10000, 0, 2);
        allocated(0xd_4001_0000, 0x10000, 1, 1);
        allocated(0xd_4002_0000, 0x10000, 2, 1);
        allocated(0xd_4003_0000, 0x10000, 3, 2);
        assert!(skips_texture_back(0xd_4000_0000));
        assert!(skips_texture_back(0xd_4001_8000));
        assert!(!skips_texture_back(0xd_4002_0000));
        assert!(!skips_texture_back(0xd_4003_0000));
        assert!(!skips_texture_back(0xd_5000_0000));
        TEST_PARTS.store(CLASSES | REFRESH, Relaxed);
        assert!(!skips_texture_back(0xd_4000_0000));
    }
}
