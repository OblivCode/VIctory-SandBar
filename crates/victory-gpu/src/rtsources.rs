//! Where the hardware ray-tracing path's inputs come from
//! (`VICTORY_HWRT_SOURCES=1`, off by default; a measurement): per frame, the
//! bytes each kind of read of `crate::hwrt` takes from each source, and how
//! fresh those sources were when the read was recorded.
//!
//! Why (RTX 3080, 2026-12-03): with `VICTORY_HW_RT=1` and the title's ray
//! tracing on, meshes in the ray-traced image jump and reflections are wrong
//! and jump, while the rasterised image is right; "copying back" went from
//! 4.9 to 18.4 ms a frame, the landing from 1.0 MB to 27.8 MB of new bytes a
//! frame, and refreshes of copies outside the arena and the pool from 16 to
//! 65 MB a frame. The structure builds read the title's geometry through
//! `crate::shadow::find` (a host copy of title memory, or title memory in
//! place over the card pool's front or the arena's mirror), and some of it
//! on the CPU (the title's quantised vertices and meshlet indices, decoded at
//! recording; the largest index, scanned as a hint; a transform the card
//! cannot read aligned). Which of these the builds really use, and whether
//! what they read can be behind what the card wrote, was not known.
//!
//! What is counted, per kind of read (vertices, indices, boxes, transforms,
//! instances, postbuild answers; and the CPU's decodes and scans):
//! - the source: a host copy (the shadow), the card pool (title memory in
//!   the card's own memory), the arena's or the pool's mirror (with
//!   `VICTORY_PAGES_ON_CARD=1`, the pages' homes), title memory in place in
//!   the PC's memory, the CPU reading the PC's memory, the CPU reading the
//!   card's memory (slow, ~540 ns a load, and it may not hold what the card
//!   wrote), or nothing found;
//! - where the address lies: the arena, the pool, the card pool, or other
//!   memory;
//! - freshness: a read through a host copy while a submission not yet copied
//!   back may be writing that range of it (the card's bytes are newer than
//!   title memory; the build reads them only if it runs after that
//!   submission); a read through a host copy when shaders were declared to
//!   write the range through *another* copy in the last two frames (the
//!   writer's bytes reach this copy only by the copy-back into title memory
//!   and a refresh after it: a frame or more behind, the prime suspect for
//!   the jumping); a CPU read of a range shaders were declared to write in
//!   the last two frames (what the CPU sees is at best the last copy-back,
//!   and nothing at all of what `VICTORY_WC_NO_BACK` leaves on the card); a
//!   meshlet index buffer taken from the cache after a write notice came for
//!   its memory (`crate::cardpool::card_generation`: the arena's remaps and
//!   DirectStorage writes count there with the mirror on).
//!
//! The declared writes are noted from `crate::shadow`'s `gpu_writes` and
//! `shader_writes` while this is on ([`declared`]): ranges by copy, kept two
//! frames.
//!
//! shortcut: no byte compare of a copy against the card's truth. The card's
//! side of a copy and the mirror's tiles are not CPU-readable cheaply (a
//! default heap; a load from a mapped one costs ~540 ns), so a compare needs
//! a pass on the card. The counts above say where one would pay.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_HWRT_SOURCES=1`.
#[inline]
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_HWRT_SOURCES")
}

/// Kinds of reads.
pub(crate) const VERTICES: usize = 0;
pub(crate) const INDICES: usize = 1;
pub(crate) const BOXES: usize = 2;
pub(crate) const TRANSFORM: usize = 3;
pub(crate) const INSTANCES: usize = 4;
/// A postbuild answer written into title memory (a write, not a read).
pub(crate) const POSTBUILD: usize = 5;
/// The title's 24-24-16 quantised vertices, decoded on the CPU.
pub(crate) const CPU_QUANT24: usize = 6;
/// The title's meshlet indices, decoded on the CPU (or from the cache).
pub(crate) const CPU_MESHLET: usize = 7;
/// The largest index, scanned on the CPU (a hint for the vertex count).
pub(crate) const CPU_INDEX_SCAN: usize = 8;
/// A transform copied by the CPU (the card's copy of it not 16-aligned).
pub(crate) const CPU_TRANSFORM: usize = 9;
const KINDS: usize = 10;
const KIND_NAMES: [&str; KINDS] =
    ["vertices", "indices", "boxes", "transforms", "instances", "postbuild", "CPU quant24", "CPU meshlet", "CPU index scan", "CPU transform"];

/// Sources.
const SHADOW: usize = 0;
const CARD_POOL: usize = 1;
const MIRROR: usize = 2;
const IN_PLACE: usize = 3;
const CPU_PC: usize = 4;
const CPU_CARD: usize = 5;
const NONE: usize = 6;
/// The host copy shaders write ([`crate::hwrt`]'s direct inputs): the
/// card's bytes, read where the writer left them.
pub(crate) const WRITER: usize = 7;
/// A copy of exactly the bytes read, from title memory in the PC's memory,
/// made at submission ([`crate::hwrt`]'s direct inputs).
pub(crate) const SMALL_COPY: usize = 8;
const SOURCES: usize = 9;
const SOURCE_NAMES: [&str; SOURCES] =
    ["shadow", "card pool", "mirror", "in place", "CPU of PC memory", "CPU of card memory", "none", "writer's copy", "small copy"];

/// Where the address lies.
const AT_ARENA: usize = 0;
const AT_POOL: usize = 1;
const AT_CARD_POOL: usize = 2;
const AT_OTHER: usize = 3;
const PLACES: usize = 4;

/// Bytes and counts by kind and source.
static BYTES: [[AtomicU64; SOURCES]; KINDS] = [const { [const { AtomicU64::new(0) }; SOURCES] }; KINDS];
static COUNT: [[AtomicU64; SOURCES]; KINDS] = [const { [const { AtomicU64::new(0) }; SOURCES] }; KINDS];
/// Bytes by where the address lies.
static PLACE_BYTES: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];

/// Freshness counts (count, bytes): 0 a host copy read with a flight
/// writing that range in the air; 1 a host copy read when another copy was
/// declared written over it; 2 the same with that copy in place (mirror,
/// card pool); 3 a host copy read the same copy was declared written over;
/// 4 a CPU read of a range declared written; 5 a meshlet cache hit after a
/// write notice; 6 meshlet cache hits.
static FRESH: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];
const IN_FLIGHT: usize = 0;
const OTHER_COPY: usize = 1;
const OTHER_PLACED: usize = 2;
const SAME_COPY: usize = 3;
const CPU_WRITTEN: usize = 4;
const MESHLET_NOTICED: usize = 5;
const MESHLET_HITS: usize = 6;

fn place_of(va: u64, len: u64) -> usize {
    if crate::cardpool::in_front(va, len) {
        AT_CARD_POOL
    } else if crate::arena::mirror::in_pool(va as usize) {
        AT_POOL
    } else if crate::arena::part(va as usize, len as usize).is_some() {
        AT_ARENA
    } else {
        AT_OTHER
    }
}

fn add(kind: usize, source: usize, len: u64) {
    BYTES[kind][source].fetch_add(len, Relaxed);
    COUNT[kind][source].fetch_add(1, Relaxed);
}

fn fresh(which: usize, len: u64) {
    FRESH[which][0].fetch_add(1, Relaxed);
    FRESH[which][1].fetch_add(len, Relaxed);
}

/// A read of `[va, va + len)` by kind `kind` through `found`, what
/// `crate::shadow::find` gave (`None`: nothing).
pub(crate) fn read(kind: usize, found: Option<&crate::shadow::Shadow>, va: u64, len: u64) {
    if !on() {
        return;
    }
    let place = place_of(va, len);
    PLACE_BYTES[place].fetch_add(len, Relaxed);
    let Some(sh) = found else {
        add(kind, NONE, len);
        return;
    };
    if sh.in_place() && !sh.has_parts() {
        let source = if place == AT_CARD_POOL {
            CARD_POOL
        } else if crate::arena::mirror::holds(va, len) || place == AT_POOL {
            MIRROR
        } else {
            IN_PLACE
        };
        add(kind, source, len);
        return;
    }
    if sh.has_parts() && crate::cardpool::holds(va, len) {
        add(kind, CARD_POOL, len);
        return;
    }
    add(kind, SHADOW, len);
    if sh.writes_pending_in(va as usize, va.saturating_add(len) as usize) {
        fresh(IN_FLIGHT, len);
    }
    match writers(va, len, sh.id()) {
        Writers { other_copy: true, .. } => fresh(OTHER_COPY, len),
        Writers { other_placed: true, .. } => fresh(OTHER_PLACED, len),
        Writers { same: true, .. } => fresh(SAME_COPY, len),
        _ => {}
    }
}

/// A read of `[va, va + len)` by kind `kind` from a source the caller
/// names ([`WRITER`], [`SMALL_COPY`]).
pub(crate) fn from(kind: usize, source: usize, va: u64, len: u64) {
    if !on() {
        return;
    }
    PLACE_BYTES[place_of(va, len)].fetch_add(len, Relaxed);
    add(kind, source, len);
}

/// Structure builds asked for (bottom and top levels), per frame.
static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Host copies the builds read through, each counted once a frame: how
/// many, and their whole lengths; and the bytes of the ranges the builds
/// asked those copies to bring up to date (a refresh is of the range asked
/// for, not the copy: these copies are the writers' own, made and kept for
/// the title's shaders, not for the builds).
static HELD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static HELD_SEEN: Mutex<(u64, Vec<u64>)> = Mutex::new((u64::MAX, Vec::new()));

/// A structure build was asked for (`top`: a top level).
pub(crate) fn build_call(top: bool) {
    if on() {
        CALLS[usize::from(top)].fetch_add(1, Relaxed);
    }
}

/// A build read `asked` bytes through host copy `id` of `len` bytes (not
/// title memory in place), brought up to date over them: the copy counted
/// once a frame.
pub(crate) fn copy_held(id: u64, len: u64, asked: u64) {
    if !on() {
        return;
    }
    HELD[2].fetch_add(asked, Relaxed);
    let frame = crate::frame::current();
    let mut seen = HELD_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.0 != frame {
        *seen = (frame, Vec::new());
    }
    if !seen.1.contains(&id) {
        seen.1.push(id);
        HELD[0].fetch_add(1, Relaxed);
        HELD[1].fetch_add(len, Relaxed);
    }
}

/// A read of `[va, va + len)` of title memory by the CPU, of kind `kind`.
pub(crate) fn cpu(kind: usize, va: u64, len: u64) {
    if !on() {
        return;
    }
    let place = place_of(va, len);
    PLACE_BYTES[place].fetch_add(len, Relaxed);
    let card = place == AT_CARD_POOL || place == AT_ARENA && crate::arena::mirror::pages();
    add(kind, if card { CPU_CARD } else { CPU_PC }, len);
    let w = writers(va, len, 0);
    if w.same || w.other_copy || w.other_placed {
        fresh(CPU_WRITTEN, len);
    }
}

/// The write-notice count over a meshlet index buffer's first block, kept
/// with its decode ([`meshlet_hit`]); 0 when off.
pub(crate) fn meshlet_generation(va: u64) -> u64 {
    if !on() {
        return 0;
    }
    crate::cardpool::card_generation(va, 1 << 16)
}

/// A meshlet index buffer at `va` taken from the cache, decoded when the
/// count was `generation`.
pub(crate) fn meshlet_hit(va: u64, generation: u64, len: u64) {
    if !on() {
        return;
    }
    fresh(MESHLET_HITS, len);
    if crate::cardpool::card_generation(va, 1 << 16) > generation {
        fresh(MESHLET_NOTICED, len);
    }
}

/// Ranges shaders were declared to write, by copy: `(start, copy id)` to
/// `(end, frame, in place)`.
struct Declared {
    by: BTreeMap<(u64, u64), (u64, u64, bool)>,
    /// The longest range kept (how far back a lookup starts).
    longest: u64,
    /// The frame the old ones were last let go in.
    swept: u64,
}

static DECLARED: Mutex<Declared> = Mutex::new(Declared { by: BTreeMap::new(), longest: 0, swept: 0 });

/// Frames a declared write is kept.
const KEEP_FRAMES: u64 = 2;

/// Shaders of a list may write `[address, address + len)` through copy `id`
/// (`in_place`: title memory in place, over the card pool or a mirror, or
/// in the PC's memory). From `crate::shadow`'s `gpu_writes` and
/// `shader_writes`.
pub(crate) fn declared(id: u64, in_place: bool, address: u64, len: u64) {
    if !on() || len == 0 || !crate::hwrt::requested() {
        return;
    }
    let frame = crate::frame::current();
    let mut d = DECLARED.lock().unwrap_or_else(|e| e.into_inner());
    if d.swept != frame {
        d.swept = frame;
        d.by.retain(|_, &mut (_, at, _)| at + KEEP_FRAMES >= frame);
        d.longest = d.by.iter().map(|(&(start, _), &(end, ..))| end - start).max().unwrap_or(0);
    }
    let end = address.saturating_add(len);
    let e = d.by.entry((address, id)).or_insert((end, frame, in_place));
    e.0 = e.0.max(end);
    e.1 = frame;
    let span = e.0 - address;
    d.longest = d.longest.max(span);
}

#[derive(Default)]
struct Writers {
    /// Declared through copy `id` itself.
    same: bool,
    /// Through another host copy.
    other_copy: bool,
    /// Through title memory in place.
    other_placed: bool,
}

/// Who was declared to write over `[va, va + len)` in the last frames.
fn writers(va: u64, len: u64, id: u64) -> Writers {
    let frame = crate::frame::current();
    let end = va.saturating_add(len);
    let d = DECLARED.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = Writers::default();
    for (&(_, by), &(e, at, placed)) in d.by.range((va.saturating_sub(d.longest), 0)..(end, 0)) {
        if e <= va || at + KEEP_FRAMES < frame {
            continue;
        }
        if by == id {
            w.same = true;
        } else if placed {
            w.other_placed = true;
        } else {
            w.other_copy = true;
        }
    }
    w
}

/// The line of the log every five seconds, over `frames` frames.
pub(crate) fn line(frames: f64) {
    if !on() || !crate::hwrt::requested() {
        return;
    }
    let per = |n: u64| n as f64 / frames.max(1.0);
    let mb = |n: u64| n as f64 / frames.max(1.0) / f64::from(1 << 20);
    let mut kinds = String::new();
    let mut named = 0u64;
    let mut copied = 0u64;
    for k in 0..KINDS {
        let mut parts = String::new();
        for s in 0..SOURCES {
            let n = COUNT[k][s].swap(0, Relaxed);
            let b = BYTES[k][s].swap(0, Relaxed);
            if k != POSTBUILD {
                named += b;
                if matches!(s, SHADOW | WRITER | SMALL_COPY) {
                    copied += b;
                }
            }
            if n > 0 {
                if !parts.is_empty() {
                    parts.push_str(", ");
                }
                parts.push_str(&format!("{} {:.1} ({:.2} MB)", SOURCE_NAMES[s], per(n), mb(b)));
            }
        }
        if !parts.is_empty() {
            kinds.push_str(&format!("; {}: {parts}", KIND_NAMES[k]));
        }
    }
    let p = PLACE_BYTES.each_ref().map(|c| mb(c.swap(0, Relaxed)));
    let f = FRESH.each_ref().map(|c| (per(c[0].swap(0, Relaxed)), mb(c[1].swap(0, Relaxed))));
    let [blas, tlas] = CALLS.each_ref().map(|c| per(c.swap(0, Relaxed)));
    let [held_n, held_bytes, held_asked] = HELD.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        "hardware RT inputs per frame (VICTORY_HWRT_SOURCES=1): {blas:.1} BLAS and {tlas:.1} TLAS builds asked for;          the ranges they name {:.2} MB, of them read through a host copy or a small copy {:.2} MB; host copies          they read through {:.1} ({:.2} MB whole, the writers' own), brought up to date over the ranges read only,          {:.2} MB asked",
        mb(named),
        mb(copied),
        per(held_n),
        mb(held_bytes),
        mb(held_asked),
    );
    tracing::info!(
        "hardware RT sources per frame (VICTORY_HWRT_SOURCES=1), reads by kind and source, count (MB){kinds}; \
         by where they lie: arena {:.2} MB, pool {:.2}, card pool {:.2}, other {:.2}; \
         host copies read with a flight writing the range {:.1} ({:.2} MB), with another copy declared to write \
         it {:.1} ({:.2} MB), with title memory in place declared to write it {:.1} ({:.2} MB), with the same copy \
         declared to write it {:.1} ({:.2} MB); CPU reads of ranges declared written {:.1} ({:.2} MB); meshlet \
         cache hits {:.1}, of them after a write notice {:.1}",
        p[0],
        p[1],
        p[2],
        p[3],
        f[IN_FLIGHT].0,
        f[IN_FLIGHT].1,
        f[OTHER_COPY].0,
        f[OTHER_COPY].1,
        f[OTHER_PLACED].0,
        f[OTHER_PLACED].1,
        f[SAME_COPY].0,
        f[SAME_COPY].1,
        f[CPU_WRITTEN].0,
        f[CPU_WRITTEN].1,
        f[MESHLET_HITS].0,
        f[MESHLET_NOTICED].0,
    );
}
