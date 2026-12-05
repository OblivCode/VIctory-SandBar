//! Hardware RT's inputs from the card's copy (`VICTORY_HWRT_CARD_INPUTS`;
//! on by default with `VICTORY_HW_RT=1`, `=0`: off).
//!
//! Before each BLAS or TLAS build `crate::hwrt` refreshes its inputs (vertex,
//! index, transform and instance ranges) like any draw: at submission the
//! pages of title memory written since their last copy are copied into the
//! host copy, and in a copy in the card's memory (`crate::shadow`'s `Card`)
//! what changed on its CPU side goes up to the card's side. A skinning or
//! vertex-animation shader writes the card's side; title memory gets those
//! bytes only from the copy-back, later (or never, with `VICTORY_WC_NO_BACK`).
//! Wherever the title's CPU wrote some other byte of the same 4 KiB (64 KiB
//! without the write journal), where a page was never taken, where the memory
//! is not write-watched, or where a landing's 4 KiB differs from the CPU's side
//! (`take_landed`), the refresh copies the whole run, and the bytes the shader
//! wrote go back to what title memory held: last frame's positions, or older.
//! The copy probe (rt-probe 71979c4e, 2026-12-03) found ~200 vertex, ~28 index
//! and a few instance ranges a frame that RT reads were written by shaders in
//! the current or the previous frame, always through the copy RT reads.
//!
//! With the switch, the ranges a shader of another list wrote in this frame or
//! the last that an RT build reads ([`Marks::rt_input`]) are kept out of every
//! refresh for two frames: in a copy in the card's memory only the dwords whose
//! title bytes differ from the CPU's side (the CPU rewrote them after it was
//! last taken) are taken and sent, the rest stays as the card holds it; in a
//! copy in the PC's memory, which has no side to compare with, none are
//! taken. No copy is made and nothing is write-watched for it: what shaders
//! write is noted from the ranges they are declared to write
//! (`Shadow::shader_writes`, `Shadow::gpu_writes`).
//!
//! shortcut: "more recently than the CPU" is told byte by byte only in copies
//! in the card's memory, and there a CPU write of the same value the CPU's side
//! already holds is not seen. In a copy in the PC's memory a CPU write inside a
//! kept range within its two frames is lost until the CPU writes its page again.
//!
//! `VICTORY_HWRT_CARD_INPUTS_STATS=1` (diagnostics builds): every 60 frames, a
//! frame's average of the bytes kept from refreshes, and, with the switch on or
//! off, of the bytes refreshes took from title memory over ranges a shader of
//! another list wrote recently (RT inputs, and all others) where title memory
//! held what the CPU's side held: the bytes that put an older value over the
//! shader's on the card.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Frames a mark stays: this frame and the last.
const WROTE_FRAMES: u64 = 1;
/// Frames a kept RT input stays kept (one more than [`WROTE_FRAMES`]: the
/// refresh is done at submission, which may come a frame after the record).
const KEEP_FRAMES: u64 = 2;

/// `VICTORY_HWRT_CARD_INPUTS`: RT inputs a shader wrote are not refreshed
/// from title memory. On by default with hardware RT (`VICTORY_HW_RT=1`;
/// `=0`: off), off without.
/// Read once: it is asked at every shader write a list records.
pub(crate) fn on() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SET.get_or_init(|| std::env::var_os("VICTORY_HWRT_CARD_INPUTS").is_some()) {
        return crate::asked_for!("VICTORY_HWRT_CARD_INPUTS");
    }
    crate::hwrt::requested()
}

/// `VICTORY_HWRT_CARD_INPUTS_STATS=1` (diagnostics builds): the counts.
pub(crate) fn stats() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::asked_for!("VICTORY_HWRT_CARD_INPUTS_STATS")
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// `VICTORY_CARD_INPUTS_ALL` (on with hardware RT, see below): every range a shader
/// of another list wrote in this frame or the last is kept from refreshes as
/// RT inputs are, in copies in the card's memory only (their CPU side tells
/// the dwords the CPU rewrote since, which are still taken). With
/// `VICTORY_HWRT_CARD_INPUTS_STATS` (switch off) ~20 MB a frame of refreshes
/// went over such ranges with title memory unchanged (city save, RT on,
/// VICTORY_WC_NO_BACK, 2026-12-03).
///
/// On by default with hardware RT (`VICTORY_HW_RT=1`; `=0`: off): with it on
/// the city save's RT went wrong over a few seconds and came back with
/// `VICTORY_HWRT_CARD_INPUTS` alone, and was clean with both, spinning
/// (RTX 3080, 2026-12-03); copies a frame 44 -> 15 MB, fps level.
/// Read once, as [`on`].
pub(crate) fn all() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SET.get_or_init(|| std::env::var_os("VICTORY_CARD_INPUTS_ALL").is_some()) {
        return crate::asked_for!("VICTORY_CARD_INPUTS_ALL");
    }
    crate::hwrt::requested()
}

/// Whether shader writes and RT inputs are noted at all.
pub(crate) fn tracking() -> bool {
    on() || all() || stats()
}

/// The frame marks are made in.
pub(crate) fn now() -> u64 {
    crate::queue::presented()
}

/// Disjoint, sorted ranges `[from, to)` each with a value; a range set over
/// others takes their place where it lies ([`Spans::assign`]).
#[derive(Debug)]
pub(crate) struct Spans<V> {
    spans: Vec<(usize, usize, V)>,
}

impl<V> Default for Spans<V> {
    fn default() -> Self {
        Spans { spans: Vec::new() }
    }
}

impl<V: Copy + PartialEq> Spans<V> {
    /// `[from, to)` holds `value` now; neighbours with the same value join it.
    pub(crate) fn assign(&mut self, from: usize, to: usize, value: V) {
        if from >= to {
            return;
        }
        // The first that ends at or after `from` (a neighbour that touches it too).
        let first = self.spans.partition_point(|s| s.1 < from);
        let mut last = first;
        let mut keep: [Option<(usize, usize, V)>; 2] = [None, None];
        while last < self.spans.len() && self.spans[last].0 <= to {
            let s = self.spans[last];
            if s.0 < from {
                keep[0] = Some((s.0, from, s.2));
            }
            if s.1 > to {
                keep[1] = Some((to, s.1, s.2));
            }
            last += 1;
        }
        let (mut lo, mut hi) = (from, to);
        let mut put: Vec<(usize, usize, V)> = Vec::with_capacity(3);
        match keep[0] {
            Some(k) if k.2 == value => lo = k.0,
            Some(k) if k.0 < k.1 => put.push(k),
            _ => {}
        }
        let after = match keep[1] {
            Some(k) if k.2 == value => {
                hi = k.1;
                None
            }
            Some(k) if k.0 < k.1 => Some(k),
            _ => None,
        };
        put.push((lo, hi, value));
        put.extend(after);
        self.spans.splice(first..last, put);
    }

    /// The pieces of `[from, to)` that hold a value, in order, cut to it.
    pub(crate) fn within(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize, V)> + '_ {
        let first = self.spans.partition_point(|s| s.1 <= from);
        self.spans[first..].iter().take_while(move |s| s.0 < to).map(move |s| (s.0.max(from), s.1.min(to), s.2))
    }

    /// Only the ranges whose value `keep` keeps.
    pub(crate) fn retain(&mut self, keep: impl Fn(&V) -> bool) {
        self.spans.retain(|s| keep(&s.2));
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

/// What a shader last wrote: the frame, and the list it was recorded in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Wrote {
    pub(crate) frame: u64,
    pub(crate) list: usize,
}

/// A copy's notes: what shaders wrote of it lately, and which of that RT
/// reads. Title addresses.
#[derive(Default)]
pub(crate) struct Marks {
    /// Whether either set holds anything (the refresh's look without the lock).
    any: AtomicBool,
    sets: Mutex<Sets>,
}

#[derive(Default)]
struct Sets {
    wrote: Spans<Wrote>,
    /// Kept from refreshes: the frame each was marked in.
    rt: Spans<u64>,
}

impl Sets {
    fn prune(&mut self, now: u64) {
        self.wrote.retain(|w| w.frame + KEEP_FRAMES >= now);
        self.rt.retain(|&f| f + KEEP_FRAMES >= now);
    }
}

impl Marks {
    /// Whether either set may hold anything (no lock).
    pub(crate) fn any(&self) -> bool {
        self.any.load(Ordering::Acquire)
    }

    /// Shaders of `list` write `[from, to)` (recorded now).
    pub(crate) fn shader_wrote(&self, list: usize, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let now = now();
        let mut sets = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        sets.prune(now);
        sets.wrote.assign(from, to, Wrote { frame: now, list });
        self.any.store(true, Ordering::Release);
    }

    /// An RT build recorded in `list` reads `[from, to)`: what of it a shader
    /// of another list (or of this list in an earlier frame) wrote in this
    /// frame or the last is kept from refreshes. Returns the bytes marked.
    pub(crate) fn rt_input(&self, list: usize, from: usize, to: usize) -> usize {
        if !self.any.load(Ordering::Acquire) || from >= to {
            return 0;
        }
        let now = now();
        let mut sets = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        let found: Vec<(usize, usize)> = sets
            .wrote
            .within(from, to)
            // Written before the build in its own list: the refresh, done
            // before any list of the submission runs, is written over by it.
            .filter(|&(_, _, w)| w.frame + WROTE_FRAMES >= now && !(w.list == list && w.frame == now))
            .map(|(a, b, _)| (a, b))
            .collect();
        let mut marked = 0;
        for (a, b) in found {
            sets.rt.assign(a, b, now);
            marked += b - a;
        }
        marked
    }

    /// Of `[from, to)`: the bytes a shader of any list wrote in this frame or
    /// the last ([`stale`]'s counts).
    pub(crate) fn wrote_lately(&self, from: usize, to: usize) -> usize {
        if !self.any.load(Ordering::Acquire) || from >= to {
            return 0;
        }
        let now = now();
        let sets = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        sets.wrote.within(from, to).filter(|&(_, _, w)| w.frame + WROTE_FRAMES >= now).map(|(a, b, _)| b - a).sum()
    }

    /// Of `[from, to)`, at a refresh: the pieces kept for RT, and (with
    /// `all`) those a shader of any list wrote lately that are not kept for
    /// RT. Both empty when there is nothing.
    pub(crate) fn at_refresh(&self, from: usize, to: usize, all: bool) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        if !self.any.load(Ordering::Acquire) {
            return (Vec::new(), Vec::new());
        }
        let now = now();
        let mut sets = self.sets.lock().unwrap_or_else(|e| e.into_inner());
        sets.prune(now);
        if sets.wrote.is_empty() && sets.rt.is_empty() {
            self.any.store(false, Ordering::Release);
            return (Vec::new(), Vec::new());
        }
        let rt: Vec<(usize, usize)> = sets.rt.within(from, to).map(|(a, b, _)| (a, b)).collect();
        let mut other = Vec::new();
        if all {
            for (a, b, _) in sets.wrote.within(from, to) {
                outside(a, b, &rt, &mut other);
            }
        }
        (rt, other)
    }
}

/// The pieces of `[from, to)` outside `cut` (sorted, disjoint), onto `out`.
pub(crate) fn outside(from: usize, to: usize, cut: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    let mut at = from;
    for &(a, b) in cut {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
}

/// The counts, in bytes, since the last line: kept from refreshes, taken
/// though kept (title memory differed from the CPU's side), taken over RT
/// inputs a shader wrote with title memory as the CPU's side held it, the
/// same over other ranges shaders wrote, and RT inputs marked.
#[cfg(feature = "diagnostics")]
static COUNTS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) const KEPT: usize = 0;
pub(crate) const CPU_NEWER: usize = 1;
pub(crate) const STALE_RT: usize = 2;
pub(crate) const STALE_OTHER: usize = 3;
pub(crate) const MARKED: usize = 4;

/// Adds `bytes` to count `which` (with the counts on).
pub(crate) fn count(which: usize, bytes: u64) {
    #[cfg(feature = "diagnostics")]
    if stats() && bytes != 0 {
        COUNTS[which].fetch_add(bytes, Ordering::Relaxed);
        say();
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (which, bytes);
}

/// Every 60 frames: a frame's average of each count, and the largest
/// frame's of the stale ones.
#[cfg(feature = "diagnostics")]
fn say() {
    use std::sync::atomic::AtomicU64;
    const EVERY: u64 = 60;
    static SINCE: AtomicU64 = AtomicU64::new(u64::MAX);
    static FRAME: Mutex<(u64, [u64; 5], [u64; 5])> = Mutex::new((0, [0; 5], [0; 5]));
    let now = now();
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    if frame.0 == now {
        return;
    }
    // A frame ended: its counts, and the most of any frame.
    let taken: [u64; 5] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    for i in 0..5 {
        frame.1[i] += taken[i];
        frame.2[i] = frame.2[i].max(taken[i]);
    }
    frame.0 = now;
    let since = SINCE.load(Ordering::Relaxed);
    if since == u64::MAX {
        SINCE.store(now, Ordering::Relaxed);
        return;
    }
    let frames = now.saturating_sub(since);
    if frames < EVERY {
        return;
    }
    SINCE.store(now, Ordering::Relaxed);
    let (sum, most) = (frame.1, frame.2);
    frame.1 = [0; 5];
    frame.2 = [0; 5];
    let avg = |i: usize| format!("{:.1}", sum[i] as f64 / frames as f64 / 1024.0);
    tracing::info!(
        on = on(),
        frames,
        kept_kb = avg(KEPT),
        cpu_newer_kb = avg(CPU_NEWER),
        stale_rt_kb = avg(STALE_RT),
        stale_rt_most_kb = most[STALE_RT] / 1024,
        stale_other_kb = avg(STALE_OTHER),
        stale_other_most_kb = most[STALE_OTHER] / 1024,
        marked_kb = avg(MARKED),
        "hardware RT card inputs, a frame's average (VICTORY_HWRT_CARD_INPUTS_STATS): kept = refresh skipped, stale_rt = \
         taken from title memory over RT inputs a shader wrote, title memory unchanged since last taken (0 with the switch \
         off: refreshes do not write over them), stale_other = the same over other shader-written ranges"
    );
}

/// `VICTORY_HWRT_STALE_STATS=1` (diagnostics builds, off by default): where
/// hardware RT may see data a frame old, counted, a line every 60 frames.
/// - What the CPU reads of title memory when a build is recorded (not at its
///   submission): quant24 vertices decoded, transforms not 16-byte aligned
///   copied, meshlet indices decoded (and cache hits, decoded earlier); how
///   much of it a shader wrote in this frame or the last (title memory then
///   holds an older value, or none with `VICTORY_WC_NO_BACK`), and of a
///   sample, the bytes where title memory differs from the copy (its CPU side
///   in the card's memory, the copy itself in the PC's).
/// - At each fill of the TLAS's BLAS table: the structures it names whose
///   address in `as_map` (as recorded) is not the one shown (as submitted).
/// - Refreshes kept for RT and card inputs, copies in the card's memory and
///   in the PC's apart; of the latter, a sample where title memory differs.
/// - BLAS builds deferred past the frame's budget, and the most waiting.
/// - Ray-tracing dispatches whose TLAS descriptor names another structure at
///   the submission than at the record, and the TLASes bound a frame; TLAS
///   table fills while BLAS refits wait past the budget (masked there).
/// - Where RT's inputs live: each copy's allocation class (the card pool's
///   front and the PC part behind it, the title's 1277 MiB write-combined
///   pool, the 16 GiB arena, views of physical pages, other write-combined,
///   cached, other), with the inputs and record-time reads, shader-written
///   and differing bytes by class; every 600 frames the 10 copies RT read
///   most.
pub(crate) mod stale {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Whether the counts are on.
    pub(crate) fn on() -> bool {
        #[cfg(feature = "diagnostics")]
        {
            crate::asked_for!("VICTORY_HWRT_STALE_STATS")
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            false
        }
    }

    /// Bytes compared of each probe, at most (from its start).
    pub(crate) const SAMPLE: usize = 4096;

    /// What the CPU reads at the record: quant24 vertices, transforms,
    /// meshlet indices decoded, meshlet indices found decoded.
    pub(crate) const Q24: usize = 0;
    pub(crate) const TX: usize = 1;
    pub(crate) const MIB: usize = 2;
    pub(crate) const MIB_HIT: usize = 3;
    #[cfg(feature = "diagnostics")]
    const KINDS: [&str; 4] = ["q24", "tx", "mib", "mib_hit"];
    /// Per kind: reads, bytes, reads with no copy found, bytes a shader wrote
    /// lately, bytes sampled, bytes sampled that differ.
    const FIELDS: usize = 6;
    pub(crate) const N: usize = 0;
    pub(crate) const BYTES: usize = 1;
    pub(crate) const NO_COPY: usize = 2;
    pub(crate) const WROTE: usize = 3;
    pub(crate) const SAMPLED: usize = 4;
    pub(crate) const DIFFER: usize = 5;
    const READS: usize = 4 * FIELDS;
    /// Table fills, structures named, named with `as_map` elsewhere, named
    /// and not in `as_map`.
    pub(crate) const FILLS: usize = READS;
    pub(crate) const NAMED: usize = READS + 1;
    pub(crate) const AHEAD: usize = READS + 2;
    pub(crate) const GONE: usize = READS + 3;
    /// Bytes kept from refreshes in copies in the card's memory, in the PC's;
    /// of the latter, bytes sampled and those that differ.
    pub(crate) const KEPT_CARD: usize = READS + 4;
    pub(crate) const KEPT_PC: usize = READS + 5;
    pub(crate) const PC_SAMPLED: usize = READS + 6;
    pub(crate) const PC_DIFFER: usize = READS + 7;
    /// BLAS requests deferred; the most waiting (a maximum, not a sum).
    pub(crate) const DEFERRED: usize = READS + 8;
    pub(crate) const WAITING: usize = READS + 9;
    /// TLAS root views bound from a descriptor at the record; of those, the
    /// descriptor naming another console TLAS at the submission; distinct
    /// TLASes bound, summed over frames; TLAS views made in descriptor heaps.
    pub(crate) const TLAS_BOUND: usize = READS + 10;
    pub(crate) const TLAS_MOVED: usize = READS + 11;
    const TLAS_DISTINCT: usize = READS + 12;
    pub(crate) const TLAS_HEAP_VIEWS: usize = READS + 13;
    /// BLAS refits waiting at TLAS table fills (summed), and fills with any.
    pub(crate) const REFITS_WAITING: usize = READS + 14;
    pub(crate) const FILLS_REFITS: usize = READS + 15;
    /// Decoded meshlet buffers found in the cache (`hwrt::meshlet_still`):
    /// looked at and title memory still holding their bytes, trusted (looked
    /// at earlier in the frame), title memory holding others (decoded again
    /// with `VICTORY_HWRT_MESHLET_CHECK`, used as they were with it `=0`);
    /// bytes stamped for the looks, and microseconds spent on them.
    pub(crate) const MIB_CHECKED: usize = READS + 16;
    pub(crate) const MIB_TRUSTED: usize = READS + 17;
    pub(crate) const MIB_CHANGED: usize = READS + 18;
    pub(crate) const MIB_CHECK_BYTES: usize = READS + 19;
    pub(crate) const MIB_CHECK_US: usize = READS + 20;
    const ALL: usize = READS + 21;

    static COUNTS: [AtomicU64; ALL] = [const { AtomicU64::new(0) }; ALL];

    /// Allocation classes of title memory a copy lies in.
    pub(crate) const C_CARD_FRONT: usize = 0;
    pub(crate) const C_CARD_BACK: usize = 1;
    pub(crate) const C_POOL: usize = 2;
    pub(crate) const C_ARENA_OWNED: usize = 3;
    pub(crate) const C_ARENA: usize = 4;
    pub(crate) const C_MAPPED: usize = 5;
    pub(crate) const C_WC: usize = 6;
    pub(crate) const C_CACHED: usize = 7;
    pub(crate) const C_OTHER: usize = 8;
    #[cfg(feature = "diagnostics")]
    const CLASSES: [&str; 9] =
        ["card_front", "card_back", "pool1277", "arena_owned", "arena", "mapped", "wc_other", "cached", "other"];
    /// Per class: RT inputs refreshed (count, bytes, bytes a shader wrote
    /// lately), record-time reads (count, bytes, shader-written, sampled,
    /// differing).
    pub(crate) const IN_N: usize = 0;
    pub(crate) const IN_BYTES: usize = 1;
    pub(crate) const IN_WROTE: usize = 2;
    pub(crate) const REC_N: usize = 3;
    pub(crate) const REC_BYTES: usize = 4;
    pub(crate) const REC_WROTE: usize = 5;
    pub(crate) const REC_SAMPLED: usize = 6;
    pub(crate) const REC_DIFFER: usize = 7;
    const CLASS_FIELDS: usize = 8;
    static BY_CLASS: [AtomicU64; 9 * CLASS_FIELDS] = [const { AtomicU64::new(0) }; 9 * CLASS_FIELDS];

    /// Adds `n` to `field` of `class`.
    pub(crate) fn class_add(class: usize, field: usize, n: u64) {
        if n != 0 {
            BY_CLASS[class * CLASS_FIELDS + field].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// The title's 1277 MiB pool (`XMemVirtualAlloc` of 0x4fd00000 bytes,
    /// the first) and the arena (the first placeholder of 4 GiB or more with
    /// GPU protection, as `crate::arena` takes it): `[start, end)`, 0 before.
    static POOL: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    static ARENA: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    const POOL_BYTES: usize = 0x4fd0_0000;

    /// The title allocated `[at, at + len)`: the pool, if it is the first of
    /// its size.
    pub(crate) fn allocated(at: usize, len: usize) {
        if len == POOL_BYTES && at != 0 && POOL[0].compare_exchange(0, at as u64, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            POOL[1].store((at + len) as u64, Ordering::Release);
        }
    }

    /// The title reserved a placeholder `[at, at + len)` with `protect`: the
    /// arena, if it is the first big one with GPU protection.
    pub(crate) fn placeholder(at: usize, len: usize, protect: u32) {
        if protect & 0xf800 != 0
            && len >= 4 << 30
            && at != 0
            && ARENA[0].compare_exchange(0, at as u64, Ordering::AcqRel, Ordering::Relaxed).is_ok()
        {
            ARENA[1].store((at + len) as u64, Ordering::Release);
        }
    }

    fn within(range: &[AtomicU64; 2], at: u64, len: u64) -> bool {
        let lo = range[0].load(Ordering::Acquire);
        lo != 0 && at >= lo && at.saturating_add(len) <= range[1].load(Ordering::Acquire)
    }

    /// Whether `[at, at + len)` lies in the 1277 MiB pool.
    pub(crate) fn in_pool(at: u64, len: u64) -> bool {
        within(&POOL, at, len)
    }

    /// Where the arena starts (0 before it is reserved).
    pub(crate) fn arena_start() -> u64 {
        ARENA[0].load(Ordering::Acquire)
    }

    /// Whether `[at, at + len)` lies in the arena.
    pub(crate) fn in_arena(at: u64, len: u64) -> bool {
        within(&ARENA, at, len)
    }

    /// The copies RT read since the last top list: by start, (bytes, class,
    /// bytes read).
    static TOP: std::sync::Mutex<Option<std::collections::HashMap<u64, (u64, usize, u64)>>> = std::sync::Mutex::new(None);

    /// RT read `bytes` of the copy `[start, start + len)` of `class`.
    pub(crate) fn top_add(start: u64, len: u64, class: usize, bytes: u64) {
        let mut top = TOP.lock().unwrap_or_else(|e| e.into_inner());
        let e = top.get_or_insert_with(Default::default).entry(start).or_insert((len, class, 0));
        e.2 += bytes;
    }

    /// The TLASes bound this frame (the frame, their console addresses).
    static BOUND: std::sync::Mutex<(u64, Vec<u64>)> = std::sync::Mutex::new((u64::MAX, Vec::new()));

    /// A dispatch binds console TLAS `va` (recorded now).
    pub(crate) fn tlas_bound(va: u64) {
        if !on() {
            return;
        }
        let now = super::now();
        let mut bound = BOUND.lock().unwrap_or_else(|e| e.into_inner());
        if bound.0 != now {
            let distinct = bound.1.len() as u64;
            *bound = (now, Vec::new());
            drop(bound);
            add(TLAS_DISTINCT, distinct);
            bound = BOUND.lock().unwrap_or_else(|e| e.into_inner());
        }
        if !bound.1.contains(&va) {
            bound.1.push(va);
        }
        drop(bound);
        add(TLAS_BOUND, 1);
    }

    /// The index of `field` of reads of `kind`.
    pub(crate) const fn read(kind: usize, field: usize) -> usize {
        kind * FIELDS + field
    }

    /// Adds `n` to `which` (with the counts on).
    pub(crate) fn add(which: usize, n: u64) {
        if on() {
            if n != 0 {
                COUNTS[which].fetch_add(n, Ordering::Relaxed);
            }
            say();
        }
    }

    /// `which` is at least `n`.
    pub(crate) fn most(which: usize, n: u64) {
        if on() {
            COUNTS[which].fetch_max(n, Ordering::Relaxed);
            say();
        }
    }

    /// Of `title` and `copy` (the same range): the bytes that differ.
    pub(crate) fn differing(title: &[u8], copy: &[u8]) -> usize {
        title.iter().zip(copy).filter(|(a, b)| a != b).count()
    }

    /// Every 60 frames: each count's average a frame.
    fn say() {
        #[cfg(feature = "diagnostics")]
        {
            const EVERY: u64 = 60;
            static SINCE: AtomicU64 = AtomicU64::new(u64::MAX);
            let now = super::now();
            let since = SINCE.load(Ordering::Relaxed);
            if since == u64::MAX {
                let _ = SINCE.compare_exchange(since, now, Ordering::Relaxed, Ordering::Relaxed);
                return;
            }
            let frames = now.saturating_sub(since);
            if frames < EVERY || SINCE.compare_exchange(since, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
                return;
            }
            let c: [u64; ALL] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
            let f = frames as f64;
            let per = |i: usize| format!("{:.1}", c[i] as f64 / f);
            let kb = |i: usize| format!("{:.1}", c[i] as f64 / f / 1024.0);
            let reads: Vec<String> = KINDS
                .iter()
                .enumerate()
                .map(|(k, name)| {
                    format!(
                        "{name} {} reads {} KB (no copy {}), shader-written {} KB, sampled {} KB of which differ {} KB",
                        per(read(k, N)),
                        kb(read(k, BYTES)),
                        per(read(k, NO_COPY)),
                        kb(read(k, WROTE)),
                        kb(read(k, SAMPLED)),
                        kb(read(k, DIFFER)),
                    )
                })
                .collect();
            tracing::info!(
                frames,
                "hardware RT stale stats (VICTORY_HWRT_STALE_STATS), a frame's average: record-time reads of title memory: \
                 {}; BLAS table: fills {}, named {}, as_map ahead of shown {}, named not in as_map {}; kept from refreshes: \
                 card {} KB, PC {} KB (sampled {} KB, title differs {} KB); BLAS deferred {}, most waiting {}",
                reads.join("; "),
                per(FILLS),
                per(NAMED),
                per(AHEAD),
                per(GONE),
                kb(KEPT_CARD),
                kb(KEPT_PC),
                kb(PC_SAMPLED),
                kb(PC_DIFFER),
                per(DEFERRED),
                c[WAITING],
            );
            tracing::info!(
                frames,
                "hardware RT stale stats, TLAS: root views bound {} a frame, descriptor naming another TLAS at the submission {}, \
                 distinct TLASes bound {} a frame, TLAS views made in heaps {}; BLAS refits waiting at table fills {} (fills \
                 with any {}; masked in the table, not their old pose)",
                per(TLAS_BOUND),
                per(TLAS_MOVED),
                per(TLAS_DISTINCT),
                per(TLAS_HEAP_VIEWS),
                per(REFITS_WAITING),
                per(FILLS_REFITS),
            );
            tracing::info!(
                frames,
                "hardware RT stale stats, meshlet cache (VICTORY_HWRT_MESHLET_CHECK {}), a frame's average: found and                  still the same {}, trusted (looked at earlier in the frame) {}, changed in title memory {} ({}),                  stamped {} KB in {} us",
                if crate::toggled!("VICTORY_HWRT_MESHLET_CHECK") { "on" } else { "off" },
                per(MIB_CHECKED),
                per(MIB_TRUSTED),
                per(MIB_CHANGED),
                if crate::toggled!("VICTORY_HWRT_MESHLET_CHECK") { "decoded again" } else { "used stale" },
                kb(MIB_CHECK_BYTES),
                per(MIB_CHECK_US),
            );
            let k: [u64; 9 * CLASS_FIELDS] = std::array::from_fn(|i| BY_CLASS[i].swap(0, Ordering::Relaxed));
            let classes: Vec<String> = CLASSES
                .iter()
                .enumerate()
                .filter(|(c, _)| k[c * CLASS_FIELDS..(c + 1) * CLASS_FIELDS].iter().any(|&v| v != 0))
                .map(|(c, name)| {
                    let at = |field: usize| k[c * CLASS_FIELDS + field] as f64 / f;
                    format!(
                        "{name}: inputs {:.1} {:.1} KB (shader-written {:.1} KB), record reads {:.1} {:.1} KB (shader-written {:.1} KB, \
                         sampled {:.1} KB, differ {:.1} KB)",
                        at(IN_N),
                        at(IN_BYTES) / 1024.0,
                        at(IN_WROTE) / 1024.0,
                        at(REC_N),
                        at(REC_BYTES) / 1024.0,
                        at(REC_WROTE) / 1024.0,
                        at(REC_SAMPLED) / 1024.0,
                        at(REC_DIFFER) / 1024.0,
                    )
                })
                .collect();
            tracing::info!(
                frames,
                "hardware RT stale stats, where RT's inputs live (a frame's average): {}",
                classes.join("; ")
            );
            // Every 600 frames: the copies read most.
            static TOP_SINCE: AtomicU64 = AtomicU64::new(0);
            let top_since = TOP_SINCE.load(Ordering::Relaxed);
            if top_since == 0 {
                TOP_SINCE.store(now, Ordering::Relaxed);
            } else if now.saturating_sub(top_since) >= 600 {
                let top_frames = (now - top_since) as f64;
                TOP_SINCE.store(now, Ordering::Relaxed);
                let taken = TOP.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
                let mut all: Vec<(u64, (u64, usize, u64))> = taken.into_iter().collect();
                all.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.2));
                let lines: Vec<String> = all
                    .iter()
                    .take(10)
                    .map(|&(start, (len, class, read))| {
                        format!(
                            "{start:#x}+{len:#x} {} {:.2} MB/frame",
                            CLASSES[class],
                            read as f64 / top_frames / (1 << 20) as f64
                        )
                    })
                    .collect();
                tracing::info!(
                    copies = all.len(),
                    "hardware RT stale stats, the 10 copies RT read most over {top_frames} frames: {}",
                    lines.join("; ")
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all<V: Copy + PartialEq>(s: &Spans<V>) -> Vec<(usize, usize, V)> {
        s.within(0, usize::MAX).collect()
    }

    #[test]
    fn a_range_set_over_others_takes_their_place_and_joins_its_like() {
        let mut s = Spans::default();
        s.assign(10, 20, 1);
        s.assign(30, 40, 1);
        assert_eq!(all(&s), vec![(10, 20, 1), (30, 40, 1)]);
        // Over the middle of both, another value: they are cut around it.
        s.assign(15, 35, 2);
        assert_eq!(all(&s), vec![(10, 15, 1), (15, 35, 2), (35, 40, 1)]);
        // The same value as a neighbour that touches it: one range.
        s.assign(40, 50, 1);
        assert_eq!(all(&s), vec![(10, 15, 1), (15, 35, 2), (35, 50, 1)]);
        // Inside one with another value: it is split in three.
        s.assign(20, 25, 3);
        assert_eq!(all(&s), vec![(10, 15, 1), (15, 20, 2), (20, 25, 3), (25, 35, 2), (35, 50, 1)]);
        // Over all of them: one.
        s.assign(0, 60, 4);
        assert_eq!(all(&s), vec![(0, 60, 4)]);
        // Empty ranges change nothing.
        s.assign(5, 5, 9);
        assert_eq!(all(&s), vec![(0, 60, 4)]);
    }

    #[test]
    fn pieces_within_are_cut_to_the_range_asked() {
        let mut s = Spans::default();
        s.assign(10, 20, 1);
        s.assign(30, 40, 2);
        assert_eq!(s.within(15, 35).collect::<Vec<_>>(), vec![(15, 20, 1), (30, 35, 2)]);
        assert_eq!(s.within(20, 30).count(), 0);
        assert_eq!(s.within(0, 11).collect::<Vec<_>>(), vec![(10, 11, 1)]);
        s.retain(|&v| v == 2);
        assert_eq!(all(&s), vec![(30, 40, 2)]);
    }

    #[test]
    fn outside_leaves_the_gaps() {
        let mut out = Vec::new();
        outside(0, 100, &[(10, 20), (30, 40), (90, 120)], &mut out);
        assert_eq!(out, vec![(0, 10), (20, 30), (40, 90)]);
        out.clear();
        outside(15, 35, &[(10, 20), (30, 40)], &mut out);
        assert_eq!(out, vec![(20, 30)]);
        out.clear();
        outside(0, 10, &[], &mut out);
        assert_eq!(out, vec![(0, 10)]);
    }

    #[test]
    fn an_rt_input_is_kept_only_where_another_list_wrote_it_lately() {
        let marks = Marks::default();
        // Another list wrote [100, 200); this list wrote [200, 300) this frame.
        marks.shader_wrote(1, 100, 200);
        marks.shader_wrote(2, 200, 300);
        assert_eq!(marks.rt_input(2, 50, 350), 100);
        let (rt, other) = marks.at_refresh(0, 400, true);
        assert_eq!(rt, vec![(100, 200)]);
        assert_eq!(other, vec![(200, 300)]);
        // Nothing written: nothing kept.
        assert_eq!(Marks::default().rt_input(1, 0, 400), 0);
    }
}
