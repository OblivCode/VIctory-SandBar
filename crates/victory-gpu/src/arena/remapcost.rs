//! What the title's `XMemMapPhysicalPages` costs on its own thread, by part,
//! and what its remaps cost the submitting thread (`VICTORY_REMAP_STATS=1`,
//! diagnostics builds only, off by default; a measurement).
//!
//! Why: timeline pages-timeline-1828 (city save, RTX 3080, RT on, pages on
//! the card with `VICTORY_DSTORAGE_HOMES=1`, 2026-12-03) put the title's
//! `XMemMapPhysicalPages` on the frame's critical chain: 7.8 ms of a 52.5 ms
//! frame on one title thread, 9.0 ms a frame over 36 calls, the longest
//! 17 ms. The thread ran 2.0 ms a frame (its cycles) while 2.7 ms a frame of
//! it lay in that call, so part of the call was not running: a wait, in a
//! lock of ours or of the kernel's. The timeline's one span could not say
//! which. The parts, every 5 s, a frame's worth each (by the frame counter):
//! - the call on the title's thread, all of it, and its pages;
//! - lock waits: the change of mapping (`crate::watch`'s `MAPPING`, written
//!   alone, which waits for every read of title memory in place) with
//!   `xmem`'s views, ray tracing's map of structures (written alone at every
//!   unmapping, `crate::hwrt`'s `title_memory_freed`), the homes' and the
//!   mirror's to-map locks (`super::mirror`'s `shown`);
//! - the system's map, unmap and split calls (the TLB shootdown of an unmap
//!   is in there, and any wait for the kernel's address-space lock, which
//!   our guards' protection changes and the write watch take too);
//! - the notices to the GPU side: unmapping (ray tracing's part apart),
//!   remapped, the view (the mirror's homes apart);
//! - on the submitting thread: remaps resolved there
//!   (`VICTORY_REMAP_DEFERRED=1`), in how many batches, how long they waited
//!   in the queue and how long resolving took; `UpdateTileMappings` calls and
//!   their time (the D3D12 call itself). No fence or queue wait lies on
//!   either path: the mappings go on the queue in order and nothing waits
//!   for the card there (said in the line, so a reader need not look).
//! - the card's memory as the system counts it (budget and use, the card's
//!   own and the PC's shared): over budget, the system pages the card's
//!   memory, which slows mapping calls and the card's reads alike.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The parts timed ([`Timer`]).
#[derive(Clone, Copy)]
pub enum RemapPart {
    /// The whole call on the title's thread.
    Call = 0,
    /// Waiting for the change of mapping and the views (`xmem`).
    MappingLock,
    /// The system's map, unmap, split and commit calls.
    System,
    /// The unmapping notice (`crate::watch`'s `title_memory_unmapping`).
    Unmapping,
    /// Of it, ray tracing forgetting the memory.
    Hwrt,
    /// Of that, waiting for ray tracing's map of structures.
    HwrtLock,
    /// The remapped notice (`crate::watch`'s `title_memory_remapped`).
    Remapped,
    /// The view notice (`crate::inplace`'s `title_memory_view`).
    View,
    /// Of it, the mirror's homes (`super::mirror`'s `shown`), on the title's
    /// thread.
    Shown,
    /// Of that, waiting for the homes' and the mirror's locks.
    ShownLock,
    /// On the submitting thread: resolving deferred remaps.
    Deferred,
    /// On the submitting thread: `UpdateTileMappings` calls.
    UpdateTiles,
}

const PARTS: usize = RemapPart::UpdateTiles as usize + 1;
const NAMES: [&str; PARTS] = [
    "the call",
    "lock: the change of mapping and the views",
    "system map/unmap/split/commit",
    "unmapping notice",
    "of it ray tracing",
    "of that lock: ray tracing's map",
    "remapped notice",
    "view notice",
    "of it the mirror's homes",
    "of that lock: homes and to-map",
    "submitting thread: deferred remaps resolved",
    "submitting thread: UpdateTileMappings",
];

/// Per part: nanoseconds, and how many.
static NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static N: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// Other counts: pages mapped by the calls, remaps queued for the submitting
/// thread, batches it resolved, tiles it resolved, nanoseconds they waited
/// in the queue (summed), the longest call (ns).
static MORE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const PAGES: usize = 0;
const QUEUED: usize = 1;
const BATCHES: usize = 2;
const TILES: usize = 3;
const QUEUED_NS: usize = 4;
const LONGEST: usize = 5;

/// Whether the parts are counted (`VICTORY_REMAP_STATS=1`, diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
#[inline]
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_STATS").is_some_and(|v| v == "1"))
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
pub fn on() -> bool {
    false
}

thread_local! {
    /// Whether this thread is inside the title's `XMemMapPhysicalPages`
    /// ([`Scope`]): the GPU side's notices count their parts only then.
    static IN_REMAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives this thread is in the title's `XMemMapPhysicalPages`.
pub struct Scope(bool);

/// [`Scope`], begun.
pub fn scope() -> Scope {
    Scope(IN_REMAP.replace(true))
}

impl Drop for Scope {
    fn drop(&mut self) {
        IN_REMAP.set(self.0);
    }
}

/// Whether this thread is in the title's `XMemMapPhysicalPages`.
pub fn in_remap() -> bool {
    IN_REMAP.get()
}

/// Times a part until dropped ([`timer`]).
pub struct Timer(Option<(Instant, RemapPart)>);

/// Times `part` (nothing when the counts are off; the GPU side's parts only
/// inside a [`Scope`], the submitting thread's always).
#[inline]
pub fn timer(part: RemapPart) -> Timer {
    let wanted = on() && (matches!(part, RemapPart::Call | RemapPart::Deferred | RemapPart::UpdateTiles) || in_remap());
    Timer(wanted.then(|| (Instant::now(), part)))
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((from, part)) = self.0 {
            let ns = from.elapsed().as_nanos() as u64;
            NS[part as usize].fetch_add(ns, Relaxed);
            N[part as usize].fetch_add(1, Relaxed);
            if matches!(part, RemapPart::Call) {
                MORE[LONGEST].fetch_max(ns, Relaxed);
            }
        }
    }
}

/// A call mapped `pages` pages.
pub fn pages(pages: usize) {
    if on() {
        MORE[PAGES].fetch_add(pages as u64, Relaxed);
    }
}

/// A remap was queued for the submitting thread.
pub(crate) fn queued() {
    if on() {
        MORE[QUEUED].fetch_add(1, Relaxed);
    }
}

/// The submitting thread resolved a batch of `tiles` tiles, which waited
/// `waited_ns` in the queue, summed.
pub(crate) fn resolved(tiles: usize, waited_ns: u64) {
    if on() {
        MORE[BATCHES].fetch_add(1, Relaxed);
        MORE[TILES].fetch_add(tiles as u64, Relaxed);
        MORE[QUEUED_NS].fetch_add(waited_ns, Relaxed);
    }
}

/// Says the line if 5 s passed since the last one (any thread; one says it).
pub fn tick() {
    if !on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let last = LAST.load(Relaxed);
    if now < last + 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAME.swap(frame, Relaxed)).max(1) as f64;
    let ns: [u64; PARTS] = std::array::from_fn(|i| NS[i].swap(0, Relaxed));
    let n: [u64; PARTS] = std::array::from_fn(|i| N[i].swap(0, Relaxed));
    let more: [u64; 6] = std::array::from_fn(|i| MORE[i].swap(0, Relaxed));
    let parts: Vec<String> = (0..PARTS)
        .map(|i| format!("{} {:.2} ms in {:.1}", NAMES[i], ns[i] as f64 / 1e6 / frames, n[i] as f64 / frames))
        .collect();
    let memory = crate::host::host().and_then(|h| h.video_memory_groups()).map_or_else(
        || "unknown".to_string(),
        |[own, shared]| {
            format!(
                "the card's own: budget {} MB, in use {} MB{}; the PC's shared: budget {} MB, in use {} MB",
                own[0] >> 20,
                own[1] >> 20,
                if own[1] > own[0] { " (OVER BUDGET)" } else { "" },
                shared[0] >> 20,
                shared[1] >> 20
            )
        },
    );
    tracing::info!(
        "remaps (VICTORY_REMAP_STATS), a frame over {frames:.0} frames: {}; pages {:.1}, longest call {:.2} ms; deferred (VICTORY_REMAP_DEFERRED): {:.1} queued, {:.1} batches, {:.1} tiles, {:.3} ms waited in the queue (summed); no fence or queue wait lies on these paths; video memory: {memory}",
        parts.join(", "),
        more[PAGES] as f64 / frames,
        more[LONGEST] as f64 / 1e6,
        more[QUEUED] as f64 / frames,
        more[BATCHES] as f64 / frames,
        more[TILES] as f64 / frames,
        more[QUEUED_NS] as f64 / 1e6 / frames,
    );
}
