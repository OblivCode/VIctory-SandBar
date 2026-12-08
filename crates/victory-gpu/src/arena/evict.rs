//! The homes as a cache of title memory (`VICTORY_HOMES_EVICT=1`, with
//! `VICTORY_PAGES_ON_CARD=1`; off by default): a home the card has not been
//! seen to read for a while is given back when the card's memory runs short,
//! and the page gets a home again, filled from title memory, the next time
//! it is seen used.
//!
//! Why (city save, RTX 3080 10 GB, RT on, card pools on, 2026-12-03): with the
//! pages on the card 50,978 homes stood, 3.19 GB in 13 heaps of 256 MB, and
//! not one was given back a frame; the card's own memory in use went 8.1 ->
//! 9.7-9.8 GB, at or over its budget. Homes were only ever given back with
//! their section (`super::homes`' `section_gone`). Title memory holds every
//! page anyway (the title shows the same physical page at several fixed
//! addresses of its own, so it stays the store of record), so a home is a
//! copy that can go, except for what the card wrote there (below).
//!
//! What counts as used, all of it cheap and known on our side
//! (`super::mirror`'s `used`, `touch` and `commit_homes`, per tile of the
//! arena, and per home in `super::homes`):
//! - a buffer, view or texture made over the tiles (`super::mirror`'s
//!   `take`);
//! - every range a submission's lists refresh over a copy in place (the
//!   host's `Step::Refresh`): the root views a draw binds, hardware RT's
//!   inputs, and the heap pass, which goes over every buffer view of the
//!   title's shader-visible heap each frame (`crate::draw`'s
//!   `heap_buffer_pass`), so a buffer view the title keeps in its bindless
//!   heap is used every frame, whether a shader reads it or not;
//! - every texture over the mirror that a list samples (`Step::Texture`);
//! - the title's buffer copies done on the card (`Step::Placed`), and what
//!   shaders are declared to write (`Step::GpuWrite`);
//! - the writers' notices and remaps of the page (`super::homes`' `home`,
//!   `written`, `copy_in`).
//!
//! What it misses: a shader that reads the arena through a descriptor that is
//! in none of the above when the submission is made (one it builds or loads
//! from memory, one written into the heap after the pass ran this frame and
//! read in the same frame), indirect arguments or ray tracing's records that
//! point into the arena by address alone, and a texture over the mirror
//! detiled again without being sampled. Such a read of a home given back
//! reads zeros (the tile is mapped to nothing, `D3D12_TILE_RANGE_FLAG_NULL`)
//! until a use above makes the home again: on screen, a mesh, decal or
//! texture missing, black or flickering for a frame or so, then right. The
//! counts say how often a page came back soon after it went
//! (`VICTORY_HOMES_EVICT_STATS=1`): that many were given back too early.
//!
//! What is never given back: a home whose page the card writes
//! (`Step::GpuWrite` over a copy in place, the title's copies on the card,
//! `crate::shadow`'s `copy_back_done`): title memory does not have those
//! bytes (`super::homes`' module notes), so it is pinned for good. A shader's
//! write the runtime is not told of (an unordered view in the heap whose
//! writes are not declared) is not seen: such a page may go after it went
//! unused for the frames asked, and come back with title memory's older
//! bytes.
//!
//! How, on the submitting thread, before the submission's mappings
//! (`super::mirror`'s `map_pending`), every [`EVERY`] frames: if the card's
//! own memory in use, less what free homes hold, is above its budget less
//! `VICTORY_HOMES_EVICT_MARGIN_MB` (512), as many homes as that is over (at
//! most `VICTORY_HOMES_EVICT_MAX_MB` a pass, 256) are given back, those not
//! used for `VICTORY_HOMES_EVICT_FRAMES` (600, at least [`FEWEST_FRAMES`])
//! first, from the heaps with the fewest homes in use (so whole heaps
//! empty). Their tiles are taken out of the mirror's (not committed: the
//! next buffer, view, texture or refresh over them makes a home again) and
//! checked once more against their last use, and their mapping goes to
//! nothing on the queue, in front of the submission's lists. The home
//! itself is held until the host's fence says the work submitted before
//! that mapping is done (the card may still read it) and two frames passed;
//! then it is free, and a heap all of whose homes are free is released.
//! Heaps of homes are 64 MiB with this on (256 MiB otherwise), so that they
//! do empty.
//!
//! Part of this, from a page given back on, is the copy into a home made
//! again: a page's 64 KiB filled from title memory (our own view of its
//! section), the same copy a new home has always had.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Frames between looks at the card's memory.
pub(super) const EVERY: u64 = 30;
/// The fewest frames a home must go unused before it may be given back.
const FEWEST_FRAMES: u32 = 8;
/// A page made a home again within this many frames of being given back is
/// counted as given back too early.
pub(super) const EARLY: u32 = 300;

/// Whether homes are given back (`VICTORY_HOMES_EVICT=1`, with
/// `VICTORY_PAGES_ON_CARD=1`). Read once: the tiles' books are kept from
/// the start or not at all.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| budget_on() || unshown_on() || unbound_on())
}

/// Whether homes are given back when the card's memory runs short
/// (`VICTORY_HOMES_EVICT=1`, with `VICTORY_PAGES_ON_CARD=1`).
pub(super) fn budget_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::homes::asked() && crate::asked_for!("VICTORY_HOMES_EVICT");
        if on {
            tracing::info!(
                frames = frames(),
                margin_mb = margin() >> 20,
                most_mb = most() >> 20,
                stats = stats_on(),
                "pages on the card: homes not used for a while are given back when the card's memory runs short, made again from title memory when used (VICTORY_HOMES_EVICT=1)"
            );
        }
        on
    })
}

/// Whether a home goes as soon as the title shows its page nowhere in the
/// arena (`VICTORY_HOMES_UNSHOWN=1`, with `VICTORY_PAGES_ON_CARD=1`; off by
/// default), whatever the card's memory: the title's own unmapping says it
/// is done with the page there, as its streaming lets textures go.
///
/// Why (city save, RTX 3080 10 GB, RT on, 2026-12-05): with the pages on the
/// card 35,816 homes stood, 2.2 GB, the card's memory 85-100 MB over its
/// budget, and fps 9% down on the same setup without homes. The title maps
/// about 3,470 pages a second into the arena, nearly all of them pages shown
/// there before at another address, and 98% with other bytes than then: a
/// home kept for a page no address shows holds bytes that will be written
/// again before they are shown. The homes the title shows at once are a
/// fraction of those ever made.
///
/// How: the mirror counts, for each home, the tiles that show it (its
/// homes journal, `super::mirror`'s `showing_moved`, where each tile's home
/// is noted or forgotten). A home whose count goes to 0 and stays there for
/// `VICTORY_HOMES_UNSHOWN_FRAMES` (4, at least 2) frames, and was not
/// touched in them (found for a remap, written by DirectStorage), is given
/// back as eviction gives one back: held until the card is done with the
/// submissions before it, then free for the next page. Never a pinned one
/// (the card wrote it). The page gets a home again, filled from our own
/// view of its section, when the title shows it again.
pub(crate) fn unshown_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::homes::asked() && crate::asked_for!("VICTORY_HOMES_UNSHOWN");
        if on {
            tracing::info!(
                frames = unshown_frames(),
                "pages on the card: a home is given back once the title shows its page nowhere in the arena (VICTORY_HOMES_UNSHOWN=1)"
            );
        }
        on
    })
}

/// Whether a home whose tiles no title buffer, view or texture stands over
/// is given back once unused for `VICTORY_HOMES_UNBOUND_FRAMES` (8, at least
/// 4) frames, at each look (every [`EVERY`] frames), whatever the card's
/// memory (`VICTORY_HOMES_UNBOUND=1`, with `VICTORY_PAGES_ON_CARD=1`; off by
/// default). A page the title still shows but reads through nothing of ours
/// (`super::mirror`'s `Over`: placed buffers and views, textures detiled from
/// the mirror, counted while they stand). Only what reads the arena by
/// address alone (ray tracing's records, indirect arguments) can still read
/// it: the blind spot the frames above cover in part, as with
/// `VICTORY_HOMES_EVICT`.
pub(crate) fn unbound_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::homes::asked() && crate::asked_for!("VICTORY_HOMES_UNBOUND");
        if on {
            tracing::info!(
                frames = unbound_frames(),
                "pages on the card: a home no title buffer, view or texture stands over is given back once unused for a few frames (VICTORY_HOMES_UNBOUND=1)"
            );
        }
        on
    })
}

/// Frames an unbound home must go unused (`VICTORY_HOMES_UNBOUND_FRAMES`, 8).
fn unbound_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| (number("VICTORY_HOMES_UNBOUND_FRAMES", 8).min(u32::MAX as u64 / 2) as u32).max(4))
}

/// Frames a home must go unshown and untouched (`VICTORY_HOMES_UNSHOWN_FRAMES`, 4).
pub(super) fn unshown_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| (number("VICTORY_HOMES_UNSHOWN_FRAMES", 4).min(u32::MAX as u64 / 2) as u32).max(2))
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Frames a home must go unused (`VICTORY_HOMES_EVICT_FRAMES`, 600).
pub(super) fn frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| (number("VICTORY_HOMES_EVICT_FRAMES", 600).min(u32::MAX as u64 / 2) as u32).max(FEWEST_FRAMES))
}

/// Bytes kept free under the card's budget (`VICTORY_HOMES_EVICT_MARGIN_MB`,
/// 512).
fn margin() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_HOMES_EVICT_MARGIN_MB", 512) << 20)
}

/// Bytes given back a look at most (`VICTORY_HOMES_EVICT_MAX_MB`, 256).
fn most() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_HOMES_EVICT_MAX_MB", 256).max(1) << 20)
}

/// `VICTORY_HOMES_EVICT_STATS=1` (diagnostics builds, off by default): a
/// line every 5 s ([`line`]).
#[cfg(feature = "diagnostics")]
pub(super) fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HOMES_EVICT_STATS").is_some_and(|v| v == "1"))
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
pub(super) fn stats_on() -> bool {
    false
}

/// The frame, as the tiles and homes keep it (low 32 bits, never 0).
pub(super) fn now() -> u32 {
    (crate::frame::current() as u32).max(1)
}

/// Counts since the last line: homes given back by eviction, given back
/// with their section, made again (a page given back before), made again
/// within [`EARLY`] frames, given back and found used again in the last
/// look (left), heaps released, pages pinned, tiles mapped to nothing,
/// microseconds of the passes, passes; given back unshown
/// ([`unshown_on`]), unshown but touched lately and kept; given back
/// unbound ([`unbound_on`]), found unbound in the looks.
pub(super) static COUNTS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
pub(super) const EVICTED: usize = 0;
pub(super) const GONE: usize = 1;
pub(super) const MISSES: usize = 2;
pub(super) const EARLY_MISSES: usize = 3;
pub(super) const KEPT: usize = 4;
pub(super) const RELEASED: usize = 5;
pub(super) const PINNED: usize = 6;
pub(super) const NULLED: usize = 7;
pub(super) const PASS_US: usize = 8;
pub(super) const PASSES: usize = 9;
pub(super) const UNSHOWN: usize = 10;
pub(super) const UNSHOWN_KEPT: usize = 11;
pub(super) const UNBOUND: usize = 12;
pub(super) const UNBOUND_FOUND: usize = 13;
/// Microseconds of the looks: picking the idle homes, finding the unbound.
pub(super) const LOOK_PICK_US: usize = 14;
pub(super) const LOOK_UNBOUND_US: usize = 15;
/// Idle homes the looks picked from the journal's order.
pub(super) const LOOK_LOOKED: usize = 16;
/// Homes a look gives back unbound at most.
pub(super) const UNBOUND_MOST: usize = 4096;

pub(super) fn counted(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The card's own memory: budget and use, bytes.
fn card_memory() -> Option<(u64, u64)> {
    crate::host::host().and_then(|h| h.video_memory_groups()).map(|[own, _]| (own[0], own[1]))
}

/// How many homes to give back for `budget` and `use_` (the card's own
/// memory), with `free` bytes of homes free or held already: what is over
/// the budget less the margin, in homes, at most `most` bytes' worth.
fn wanted(budget: u64, in_use: u64, free: u64, margin: u64, most: u64) -> usize {
    let target = budget.saturating_sub(margin);
    let over = in_use.saturating_sub(free).saturating_sub(target);
    (over.min(most) as usize).div_ceil(super::homes::PAGE)
}

/// At a submission, on the submitting thread, before its mappings go to the
/// queue (`super::mirror`'s `map_pending`), `fence` being the host fence's
/// last value signalled: homes held long enough are free; every [`EVERY`]
/// frames, homes are given back if the card's memory is short. The tiles to
/// map to nothing now, and of them those to give a home again at once, after
/// that (`VICTORY_HOMES_DRAIN`'s moves).
pub(super) fn tick(fence: u64) -> super::homes::GivenBack {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    super::homes::free_held();
    let mut want = 0;
    let mut memory = None;
    if unshown_on() {
        let kept = super::homes::give_back_unshown(&super::mirror::take_unshown(unshown_frames()), unshown_frames(), fence);
        super::mirror::unshown_again(&kept);
    }
    let mut unbound = 0;
    let mut drain = 0;
    if (budget_on() || unbound_on()) && frame >= NEXT.load(Relaxed) {
        NEXT.store(frame + EVERY, Relaxed);
        if budget_on() {
            memory = card_memory();
            if let Some((budget, in_use)) = memory {
                want = wanted(budget, in_use, super::homes::spare_bytes(), margin(), most());
            }
            // `VICTORY_HOMES_DRAIN=1`: sparse heaps emptied while the card
            // is short, and drained no more once it is not.
            if super::homes::drain_on() {
                if want != 0 {
                    drain = super::homes::drain_most();
                } else {
                    super::homes::drain_stop();
                }
            }
        }
        if unbound_on() {
            unbound = unbound_frames();
        }
    }
    let started = std::time::Instant::now();
    let given = super::homes::give_back(want, frames(), fence, unbound, drain);
    if want != 0 || unbound != 0 {
        counted(PASS_US, started.elapsed().as_micros() as u64);
        counted(PASSES, 1);
    }
    counted(NULLED, given.nulls.len() as u64);
    if stats_on() {
        line(memory);
    }
    given
}

/// `VICTORY_HOMES_EVICT_STATS=1`: every 5 s, a frame's worth.
fn line(memory: Option<(u64, u64)>) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    if now < LAST.load(Relaxed) + 5000 {
        return;
    }
    LAST.store(now, Relaxed);
    super::mirror::life_line();
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAME.swap(frame, Relaxed)).max(1) as f64;
    let c: [u64; 17] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames;
    let memory = memory.or_else(card_memory).map_or_else(
        || "unknown".to_owned(),
        |(budget, in_use)| {
            format!(
                "budget {} MB, in use {} MB, target {} MB{}",
                budget >> 20,
                in_use >> 20,
                budget.saturating_sub(margin()) >> 20,
                if in_use > budget { " (OVER BUDGET)" } else { "" }
            )
        },
    );
    tracing::info!(
        "homes given back (VICTORY_HOMES_EVICT_STATS) over {frames:.0} frames: {}; a frame: {:.1} given back unused, {:.1} with their section, {:.1} made again \
         ({:.1} within {EARLY} frames of going: too early), {:.2} found used at the last check and kept, {:.2} heaps released, {:.1} pages pinned (the card writes them), \
         {:.1} tiles mapped to nothing; looks {} taking {:.2} ms each ({:.2} picking {:.0} idle from the journal's order, {:.2} finding the unbound); unshown (VICTORY_HOMES_UNSHOWN): {:.1} given back, {:.1} touched lately and kept,          journal {:?} (homes shown, waiting unshown, in the order); unbound (VICTORY_HOMES_UNBOUND): {:.1} given back, {:.1} found; the card's own memory: {memory}",
        super::homes::evict_state(),
        per(c[EVICTED]),
        per(c[GONE]),
        per(c[MISSES]),
        per(c[EARLY_MISSES]),
        per(c[KEPT]),
        per(c[RELEASED]),
        per(c[PINNED]),
        per(c[NULLED]),
        c[PASSES],
        c[PASS_US] as f64 / 1e3 / c[PASSES].max(1) as f64,
        c[LOOK_PICK_US] as f64 / 1e3 / c[PASSES].max(1) as f64,
        c[LOOK_LOOKED] as f64 / c[PASSES].max(1) as f64,
        c[LOOK_UNBOUND_US] as f64 / 1e3 / c[PASSES].max(1) as f64,
        per(c[UNSHOWN]),
        per(c[UNSHOWN_KEPT]),
        super::mirror::showing_state(),
        per(c[UNBOUND]),
        per(c[UNBOUND_FOUND]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is over the budget less the margin, less what free homes hold
    /// already, in homes, at most the most a look gives back.
    #[test]
    fn homes_wanted_are_what_is_over_the_target() {
        const MB: u64 = 1 << 20;
        let page = super::super::homes::PAGE as u64;
        // Under the target: none.
        assert_eq!(wanted(9000 * MB, 8000 * MB, 0, 512 * MB, 256 * MB), 0);
        // 100 MB over: 1600 homes.
        assert_eq!(wanted(9000 * MB, 8588 * MB, 0, 512 * MB, 256 * MB) as u64, 100 * MB / page);
        // Free homes count as room already.
        assert_eq!(wanted(9000 * MB, 8588 * MB, 100 * MB, 512 * MB, 256 * MB), 0);
        // At most the most.
        assert_eq!(wanted(9000 * MB, 9800 * MB, 0, 512 * MB, 256 * MB) as u64, 256 * MB / page);
    }
}
