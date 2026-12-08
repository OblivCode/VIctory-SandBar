//! The title's physical pages at home on the card (`VICTORY_PAGES_ON_CARD=1`,
//! off by default; an experiment, with the arena's mirror implied): a page
//! the card reads through a buffer or view over the arena gets a 64 KiB tile
//! of the card's memory that the CPU can write (`D3D12_HEAP_TYPE_GPU_UPLOAD`,
//! over resizable BAR), its home. The mirror's tiles over the arena are
//! mapped to the homes of the pages the title shows there, and mapped again
//! when it shows others: a remap is one tile mapping on the queue, no bytes
//! sent (`super::mirror`'s `shown`).
//!
//! Why (RTX 3080, Series S, the prison yard, 2026-12-02, `super::remaps` and
//! `super::probe`): the title maps 300-2,600 pages a second into the arena,
//! nearly all of them pages it had shown there before at another address,
//! 98% with other bytes than then. No code touches the arena or the page
//! pool (where every physical page is shown, mapped once while loading) with
//! the processor; what writes those pages is DirectStorage (~0.4 MB a frame,
//! through our own view of the section) and the card. Each remap was sent
//! again from title memory, and what the card wrote there was carried back
//! to it first.
//!
//! The bytes:
//! - A home is filled from title memory when it is made (the page's bytes
//!   as the PC has them then).
//! - DirectStorage's writes into physical pages are copied into the homes
//!   of those pages ([`written`], from `xmem`'s `pages_written`): the home
//!   stays as new as the PC's copy. With `VICTORY_DSTORAGE_HOMES=1`
//!   ([`ds_homes_on`]) a request over a page with a home is decoded into a
//!   scratch of DirectStorage's and goes from there into title memory and
//!   into the homes, a page at a time; nothing reads it back from title
//!   memory for the homes.
//! - What the card writes there stays there: title memory does not have it.
//!   A texture over the same page (detiled from title memory) would not see
//!   it; textures are not on homes (their raw bytes took the card's budget,
//!   `super::mirror`'s `textures`).
//!
//! The homes are given out in heaps of [`heap_bytes`] bytes, each mapped for the
//! CPU once, as the mirror's ranges ask for them, up to
//! `VICTORY_ARENA_MIRROR_MB`; the pages of a section the title gives back
//! give theirs back ([`section_gone`]).
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// A page of the title's, and a home.
pub(crate) const PAGE: usize = 64 << 10;
/// The homes' heaps: few, so few mappings for the CPU take the title's
/// address window. With homes given back (`super::evict`) 64 MiB, so that a
/// heap does empty and can be released.
fn heap_bytes() -> u64 {
    if super::evict::on() { evict_heap_mb() << 20 } else { 256 << 20 }
}
/// `VICTORY_HOMES_HEAP_MB` (with homes given back; 64 unless set): smaller
/// heaps empty sooner, at more mappings for the CPU.
fn evict_heap_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_HOMES_HEAP_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(64, |mb| mb.clamp(1, 256).next_power_of_two())
    })
}

/// `VICTORY_HOMES_CENSUS=1` (a measurement, off): for the homes' line, how
/// full the heaps are, what holds the emptiest, and the homes by the size
/// of the title's section their page is of.
fn census(homes: &Homes) -> String {
    if !crate::asked_for!("VICTORY_HOMES_CENSUS") {
        return String::new();
    }
    let pages = heap_pages() as usize;
    let n = homes.heaps.len();
    let (mut live, mut pinned) = (vec![0usize; n], vec![0usize; n]);
    let mut by_section: BTreeMap<usize, usize> = BTreeMap::new();
    for (key, home) in &homes.of {
        live[home.heap as usize] += 1;
        pinned[home.heap as usize] += home.pinned as usize;
        *by_section.entry(key.0).or_default() += 1;
    }
    // Heaps by how full: under 1/4, 1/2, 3/4, more; those only pinned homes hold.
    let mut fill = [0usize; 4];
    let (mut only_pinned, mut with_pinned, mut free_pages) = (0, 0, 0);
    for (i, heap) in homes.heaps.iter().enumerate() {
        if heap.is_none() {
            continue;
        }
        fill[(live[i] * 4 / pages.max(1)).min(3)] += 1;
        free_pages += pages - live[i];
        with_pinned += (pinned[i] != 0) as usize;
        only_pinned += (pinned[i] != 0 && pinned[i] == live[i]) as usize;
    }
    // Sections by size: up to 1, 4, 16, 64, 256 MB, more: sections, their MB, MB of homes.
    let sizes: BTreeMap<usize, u64> = crate::inplace::section_sizes().into_iter().collect();
    let mut buckets = [(0usize, 0u64, 0usize); 7];
    for (section, count) in &by_section {
        let bucket = match sizes.get(section) {
            None => 6,
            Some(&bytes) => [1u64, 4, 16, 64, 256].iter().position(|&mb| bytes <= mb << 20).unwrap_or(5),
        };
        buckets[bucket].0 += 1;
        buckets[bucket].1 += sizes.get(section).copied().unwrap_or(0) >> 20;
        buckets[bucket].2 += count;
    }
    let names = ["<=1", "<=4", "<=16", "<=64", "<=256", ">256", "unknown"];
    let parts: Vec<String> = names
        .iter()
        .zip(buckets)
        .filter(|(_, b)| b.0 != 0)
        .map(|(name, b)| format!("{name} MB: {} sections of {} MB with {} MB of homes", b.0, b.1, (b.2 * PAGE) >> 20))
        .collect();
    // Heaps set apart for pinned homes and heaps draining (`VICTORY_HOMES_PINNED_HEAPS`,
    // `VICTORY_HOMES_DRAIN`), and the counts since the start.
    let (mut apart, mut apart_homes, mut apart_pinned, mut draining) = (0, 0, 0, 0);
    for (i, heap) in homes.heaps.iter().enumerate() {
        let Some(heap) = heap else {
            continue;
        };
        if heap.pinned {
            apart += 1;
            apart_homes += live[i];
            apart_pinned += pinned[i];
        }
        draining += heap.draining as usize;
    }
    let h: [u64; 11] = std::array::from_fn(|i| HEAPS[i].load(Relaxed));
    let extra = format!(
        "; heaps since the start: {} made, {} released, {} alive; set apart for pinned homes (VICTORY_HOMES_PINNED_HEAPS): {apart} heaps with {apart_homes} homes, {apart_pinned} of them pinned, \
         {} pinned homes in ordinary heaps; since the start {} homes made in them, pins {} there and {} in ordinary heaps; draining (VICTORY_HOMES_DRAIN): {draining} heaps now, \
         since the start {} marked, {} given up, {} homes moved ({} MB), {} given back ({} MB), {} of their pages made a home again ({} within {} frames)",
        h[H_MADE],
        h[H_RELEASED],
        homes.heaps.iter().flatten().count(),
        pinned.iter().sum::<usize>() - apart_pinned,
        h[H_PLACED_PINNED],
        h[H_PIN_SET_APART],
        h[H_PIN_ORDINARY],
        h[H_DRAINING],
        h[H_DRAIN_GAVE_UP],
        h[H_MOVED],
        (h[H_MOVED] * PAGE as u64) >> 20,
        h[H_DRAINED],
        (h[H_DRAINED] * PAGE as u64) >> 20,
        h[H_DRAIN_MISSES],
        h[H_DRAIN_EARLY],
        super::evict::EARLY,
    );
    format!(
        "; census (VICTORY_HOMES_CENSUS): heaps of {} MB by homes in use: {} under 1/4, {} under 1/2, {} under 3/4, {} more; {} MB not in use in them; {} heaps hold a pinned home, {} only pinned ones; {} homes pinned; homes by their section's size: [{}]",
        heap_bytes() >> 20,
        fill[0],
        fill[1],
        fill[2],
        fill[3],
        (free_pages * PAGE) >> 20,
        with_pinned,
        only_pinned,
        pinned.iter().sum::<usize>(),
        parts.join("; ")
    ) + &extra
}
pub(crate) fn heap_pages() -> u32 {
    (heap_bytes() / PAGE as u64) as u32
}

/// Whether the pages are at home on the card (`VICTORY_PAGES_ON_CARD=1`).
pub(crate) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGES_ON_CARD").is_some_and(|v| v == "1"))
}

/// A heap of homes: mapped for the CPU at `cpu`.
struct Heap {
    heap: ID3D12Heap,
    /// Kept mapped for the heap's life.
    _buffer: ID3D12Resource,
    cpu: usize,
    /// Homes given out of it so far, from its start.
    bumped: u32,
    /// Its homes given back, to be given out again.
    free: Vec<u32>,
    /// Its homes not free: a page's, or given back and still held
    /// ([`Homes::held`]).
    live: u32,
    /// Set apart for homes of pages the card writes
    /// ([`pinned_heaps_on`]): only those are given out of it, and only it
    /// gives them.
    pinned: bool,
    /// Being emptied ([`drain_on`]): nothing is given out of it, and its
    /// homes are given back as they go idle; the frame it began.
    draining: bool,
    drain_since: u32,
}

/// Whether homes of pages the card writes are given out of heaps set apart
/// for them (`VICTORY_HOMES_PINNED_HEAPS=1`, with homes given back,
/// `super::evict`; off by default), so that the other heaps can empty.
///
/// Why (walking, 16 MiB heaps, 2026-12-05): 231 pinned homes lay in 29 of
/// 99 heaps, and a heap holding one is never released.
///
/// How: a home is pinned after it is made (the card is seen to write its
/// page at a submission, [`pin`]), and a pinned home cannot be moved
/// safely: the card may be writing it in work already on the queue, and
/// the title's hooks and DirectStorage write it through its CPU mapping at
/// any time, so neither a copy by the processor nor one on the queue
/// carries every byte to a new place. So the place is chosen when the home
/// is made: a page shown at an arena address the card has written before
/// (each 64 KiB of the arena the card writes is remembered,
/// [`note_card_writes`]), or made by the card's own write (`super::mirror`'s
/// `card_writes` notes before it makes the homes), gets its home in a heap
/// set apart. A guess: such a home that is never pinned is given back as any
/// other; a page pinned in an ordinary heap stays there. The census
/// (`VICTORY_HOMES_CENSUS=1`) counts both.
pub(crate) fn pinned_heaps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::evict::on() && crate::asked_for!("VICTORY_HOMES_PINNED_HEAPS");
        if on {
            tracing::info!("pages on the card: homes of pages the card writes are given out of heaps set apart for them (VICTORY_HOMES_PINNED_HEAPS=1)");
        }
        on
    })
}

/// Whether sparse heaps of homes are emptied when the card's memory is short
/// (`VICTORY_HOMES_DRAIN=1`, with `VICTORY_HOMES_EVICT=1`; off by default).
///
/// Why (walking, 16 MiB heaps, 2026-12-05): 21 of 99 heaps were under a
/// quarter full and none ever emptied, 432 MB of their room unused, while
/// the card sat at its budget: eviction takes only homes idle for its
/// frames, and a heap with one home still used stays.
///
/// How, at eviction's look when it finds the card short
/// (`super::evict`'s `tick`): the emptiest heaps that hold no pinned home
/// and are under `VICTORY_HOMES_DRAIN_FILL` percent full (25) are marked
/// draining, at most `VICTORY_HOMES_DRAIN_MAX_MB` (16) of their homes a
/// look, and only as many as the other ordinary heaps have room for (no heap
/// is made to take them): nothing more is given out of them
/// ([`Homes::take_slot`]), and all their homes are given back by eviction's
/// own way (out of the mirror's tiles, tiles mapped to nothing in front of
/// the submission, held until the fence passes, then free), so the heap
/// empties and is released. A home the card used in the last
/// `VICTORY_HOMES_DRAIN_FRAMES` (4, at least 2) frames, or found used at the
/// last check, is moved rather than left out: its tiles get a home again at
/// once in another heap, filled from title memory (our own view of the
/// page's section, as a home made again always is), mapped right after
/// their mapping to nothing, before the submission's lists
/// (`super::mirror`'s `map_pending`). Nothing is read back from the card:
/// a home not pinned holds nothing title memory lacks (`super::evict`). The
/// others get homes again at their next use. A heap is drained no more when
/// the card is no longer short, when it comes to hold a pinned home, or after
/// [`DRAIN_GIVE_UP`] frames.
///
/// First run with homes only given back once idle 4 frames (walking,
/// 2026-12-05): 21 heaps marked, 2 released, 682 homes given back and 434 of
/// them made again within 300 frames: the sparse heaps' homes are hot.
pub(crate) fn drain_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::evict::budget_on() && crate::asked_for!("VICTORY_HOMES_DRAIN");
        if on {
            tracing::info!(
                most_mb = (drain_most() * PAGE) >> 20,
                fill_percent = drain_fill(),
                frames = drain_frames(),
                "pages on the card: sparse heaps of homes are emptied when the card's memory is short (VICTORY_HOMES_DRAIN=1)"
            );
        }
        on
    })
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Homes of draining heaps a look takes at most (`VICTORY_HOMES_DRAIN_MAX_MB`,
/// 16: at most that many MB filled from title memory in one submission).
pub(super) fn drain_most() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| ((number("VICTORY_HOMES_DRAIN_MAX_MB", 16).max(1) << 20) as usize).div_ceil(PAGE))
}

/// Heaps under this percent full may be drained (`VICTORY_HOMES_DRAIN_FILL`, 25).
fn drain_fill() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_HOMES_DRAIN_FILL", 25).clamp(1, 100) as usize)
}

/// Frames a home of a draining heap must go unused to be left out rather
/// than moved (`VICTORY_HOMES_DRAIN_FRAMES`, 4).
fn drain_frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| (number("VICTORY_HOMES_DRAIN_FRAMES", 4).min(u32::MAX as u64 / 2) as u32).max(2))
}

/// Frames a heap stays draining at most, if it does not empty.
const DRAIN_GIVE_UP: u32 = 600;

/// Since the start, for the census: heaps made, released; homes made in a
/// heap set apart for pinned ones; pins of a home in such a heap, of one in
/// an ordinary heap; heaps marked draining, given up draining; homes given
/// back by draining; of those, pages made a home again, within
/// `super::evict::EARLY` frames.
static HEAPS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const H_MADE: usize = 0;
const H_RELEASED: usize = 1;
const H_PLACED_PINNED: usize = 2;
const H_PIN_SET_APART: usize = 3;
const H_PIN_ORDINARY: usize = 4;
const H_DRAINING: usize = 5;
const H_DRAIN_GAVE_UP: usize = 6;
const H_DRAINED: usize = 7;
const H_DRAIN_MISSES: usize = 8;
const H_DRAIN_EARLY: usize = 9;
/// Homes of a draining heap the card used lately, moved to another heap.
const H_MOVED: usize = 10;

/// The arena's 64 KiB pages the card has written ([`pinned_heaps_on`]), a
/// bit each from the arena's start.
struct CardWrote {
    lo: usize,
    words: Vec<AtomicU64>,
}

static CARD_WROTE: OnceLock<CardWrote> = OnceLock::new();

fn card_wrote_bits() -> Option<&'static CardWrote> {
    if let Some(bits) = CARD_WROTE.get() {
        return Some(bits);
    }
    let (lo, hi) = super::range()?;
    let pages = (hi.saturating_sub(lo)).div_ceil(PAGE);
    Some(CARD_WROTE.get_or_init(|| CardWrote { lo, words: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect() }))
}

/// The card writes `[at, at + len)` of the arena ([`pinned_heaps_on`]): its
/// pages are remembered, so a home made for a page shown there later is put
/// in a heap set apart. Before the homes of the range are made
/// (`super::mirror`'s `card_writes`).
pub(crate) fn note_card_writes(at: usize, len: usize) {
    if !pinned_heaps_on() || len == 0 {
        return;
    }
    let Some(bits) = card_wrote_bits() else {
        return;
    };
    let from = at.saturating_sub(bits.lo) / PAGE;
    let to = at.saturating_add(len).saturating_sub(bits.lo).div_ceil(PAGE);
    for page in from..to.min(bits.words.len() * 64) {
        let (word, bit) = (page / 64, 1u64 << (page % 64));
        if bits.words[word].load(Relaxed) & bit == 0 {
            bits.words[word].fetch_or(bit, Relaxed);
        }
    }
}

/// Whether the card has written the arena's page at `at` ([`note_card_writes`]).
fn card_wrote_at(at: usize) -> bool {
    let Some(bits) = CARD_WROTE.get() else {
        return false;
    };
    let Some(page) = at.checked_sub(bits.lo).map(|o| o / PAGE) else {
        return false;
    };
    bits.words.get(page / 64).is_some_and(|w| w.load(Relaxed) & (1 << (page % 64)) != 0)
}

/// A page's home: the heap and the page in it; the frame it was last told
/// of (made, found, written; `super::evict::now`); whether the card writes
/// it (never given back, `super::evict`).
#[derive(Clone, Copy)]
struct Home {
    heap: u32,
    page: u32,
    touched: u32,
    pinned: bool,
}

struct Homes {
    /// By number (a released heap's place stays empty, `super::evict`).
    heaps: Vec<Option<Heap>>,
    /// A physical page (section, byte offset) and its home.
    of: BTreeMap<(usize, u64), Home>,
    /// With homes given back: each page's home by its number ([`index`]).
    back: BTreeMap<u32, (usize, u64)>,
    /// Homes given back and not free yet: the home's number, the host
    /// fence's value signalled before its tiles were mapped to nothing (0:
    /// not yet), the frame it was given back.
    held: Vec<(u32, u64, u32)>,
    /// Pages given back by eviction, and the frame: one made a home again
    /// is a miss.
    evicted: BTreeMap<(usize, u64), u32>,
    /// Of them, those given back by draining a heap ([`drain_on`]).
    drained: BTreeMap<(usize, u64), u32>,
}

impl Homes {
    fn heap(&self, h: u32) -> &Heap {
        self.heaps[h as usize].as_ref().expect("a home's heap stands while the home does")
    }

    /// Where home `home` is mapped for the CPU.
    fn cpu(&self, home: &Home) -> usize {
        self.heap(home.heap).cpu + home.page as usize * PAGE
    }

    /// A home to give out: a free one (with homes given back, in the heap
    /// with the most homes in use, so the others empty), else the next of a
    /// heap not given out whole, else one of a new heap. Only of heaps set
    /// apart for pinned homes if `pinned`, only of the others if not
    /// ([`pinned_heaps_on`]; else every heap is an ordinary one), and never
    /// of a heap being drained ([`drain_on`]).
    fn take_slot(&mut self, pinned: bool) -> Option<(u32, u32)> {
        let fits = |h: &Heap| h.pinned == pinned && !h.draining;
        let mut free =
            self.heaps.iter().enumerate().filter_map(|(i, h)| h.as_ref().filter(|h| fits(h) && !h.free.is_empty()).map(|h| (i, h.live)));
        let pick = if super::evict::on() { free.max_by_key(|&(_, live)| live) } else { free.next_back() };
        if let Some((i, _)) = pick {
            let heap = self.heaps[i].as_mut().expect("picked above");
            let page = heap.free.pop().expect("picked with one");
            heap.live += 1;
            return Some((i as u32, page));
        }
        let pages = heap_pages();
        if let Some(i) = self.heaps.iter().rposition(|h| h.as_ref().is_some_and(|h| fits(h) && h.bumped < pages)) {
            let heap = self.heaps[i].as_mut().expect("found above");
            let page = heap.bumped;
            heap.bumped += 1;
            heap.live += 1;
            return Some((i as u32, page));
        }
        let mut heap = make_heap()?;
        heap.bumped = 1;
        heap.live = 1;
        heap.pinned = pinned;
        let i = match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(heap);
                i
            }
            None => {
                self.heaps.push(Some(heap));
                self.heaps.len() - 1
            }
        };
        Some((i as u32, 0))
    }

    /// Home `(heap, page)` is free again.
    fn free(&mut self, heap: u32, page: u32) {
        if let Some(h) = self.heaps.get_mut(heap as usize).and_then(Option::as_mut) {
            h.free.push(page);
            h.live -= 1;
        }
    }
}

/// A home's number: its heap's and its place there, together.
fn index(heap: u32, page: u32) -> u32 {
    heap * heap_pages() + page
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Homes {}

static HOMES: Mutex<Homes> =
    Mutex::new(Homes { heaps: Vec::new(), of: BTreeMap::new(), back: BTreeMap::new(), held: Vec::new(), evicted: BTreeMap::new(), drained: BTreeMap::new() });

/// Counters for the line: homes made, given back, bytes of DirectStorage
/// copied into homes, tile mappings asked for by remaps, refused (full or no
/// heap).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const MADE: usize = 0;
const GIVEN_BACK: usize = 1;
const WRITTEN_BYTES: usize = 2;
const REMAPS: usize = 3;
const REFUSED: usize = 4;
const FILLED_BYTES: usize = 5;
const COPIED_BYTES: usize = 6;

pub(crate) fn counted(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}
pub(crate) const COUNT_REMAPS: usize = REMAPS;

/// The home of the physical page `(section, offset)`, made now if it has
/// none (its bytes read from title memory at `from`, where the page is shown
/// now): its heap and the page in it. `None`: no room (`most` homes at
/// most), or no heap to be had. `at` is the arena address it is shown at,
/// for where a new home goes ([`pinned_heaps_on`]).
pub(crate) fn home(section: usize, offset: u64, from: usize, at: usize, most: u64) -> Option<(ID3D12Heap, u32)> {
    let mut homes = {
        let _waiting = super::remapcost::timer(super::remapcost::RemapPart::ShownLock);
        HOMES.lock().unwrap_or_else(|e| e.into_inner())
    };
    let now = super::evict::now();
    if let Some(home) = homes.of.get_mut(&(section, offset)) {
        home.touched = now;
        let home = *home;
        if check() != 0 {
            check_page(homes.cpu(&home), from);
        }
        return Some((homes.heap(home.heap).heap.clone(), home.page));
    }
    if homes.of.len() as u64 >= most {
        COUNTS[REFUSED].fetch_add(1, Relaxed);
        return None;
    }
    let set_apart = pinned_heaps_on() && card_wrote_at(at);
    let Some((h, p)) = homes.take_slot(set_apart) else {
        COUNTS[REFUSED].fetch_add(1, Relaxed);
        return None;
    };
    if set_apart {
        HEAPS[H_PLACED_PINNED].fetch_add(1, Relaxed);
    }
    let home = Home { heap: h, page: p, touched: now, pinned: false };
    let to = homes.cpu(&home);
    // The page's bytes as the PC has them now. (A page that cannot be read
    // is left as the heap had it: the title has not written it.)
    // SAFETY: a home of ours, mapped for the CPU, a page long.
    let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, PAGE) };
    if crate::host::read_into(from as *const u8, dst) {
        COUNTS[FILLED_BYTES].fetch_add(PAGE as u64, Relaxed);
    }
    let heap = homes.heap(h).heap.clone();
    homes.of.insert((section, offset), home);
    homes.back.insert(index(h, p), (section, offset));
    // A page given back before (`super::evict`): a miss.
    if let Some(at) = homes.evicted.remove(&(section, offset)) {
        super::evict::counted(super::evict::MISSES, 1);
        if now.wrapping_sub(at) < super::evict::EARLY {
            super::evict::counted(super::evict::EARLY_MISSES, 1);
        }
    }
    if let Some(at) = homes.drained.remove(&(section, offset)) {
        HEAPS[H_DRAIN_MISSES].fetch_add(1, Relaxed);
        if now.wrapping_sub(at) < super::evict::EARLY {
            HEAPS[H_DRAIN_EARLY].fetch_add(1, Relaxed);
        }
    }
    COUNTS[MADE].fetch_add(1, Relaxed);
    Some((heap, p))
}

/// `VICTORY_PAGES_CHECK` (off by default; a measurement): `1`, a page that
/// has a home and is shown again (a remap, or a range made over it) has its
/// home compared with title memory, and the pages that differ are counted;
/// `refill`, those are then filled from title memory again (the copy by
/// address the mirror did, for these pages only).
fn check() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_PAGES_CHECK").as_deref() {
        Ok("1") => 1,
        Ok("refill") => 2,
        _ => 0,
    })
}

/// Checked pages: the same, differing, and their differing bytes.
static CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn check_page(home: usize, from: usize) {
    let mut title = vec![0u8; PAGE];
    if !crate::host::read_into(from as *const u8, &mut title) {
        return;
    }
    let mut ours = vec![0u8; PAGE];
    // SAFETY: a home of ours, mapped for the CPU, a page long.
    unsafe { std::ptr::copy_nonoverlapping(home as *const u8, ours.as_mut_ptr(), PAGE) };
    let differ = title.iter().zip(&ours).filter(|(a, b)| a != b).count();
    if differ == 0 {
        CHECKED[0].fetch_add(1, Relaxed);
        return;
    }
    CHECKED[1].fetch_add(1, Relaxed);
    CHECKED[2].fetch_add(differ as u64, Relaxed);
    if check() == 2 {
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr(), home as *mut u8, PAGE) };
    }
}

/// The heap of any home (for a copy in place over tiles with no page yet,
/// to hold). With homes given back (`super::evict`) a small heap of its
/// own, so that the copies in place hold no heap of homes, which could then
/// never be released.
pub(crate) fn any_heap() -> Option<ID3D12Heap> {
    if super::evict::on() {
        return keep_heap();
    }
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(heap) = homes.heaps.iter().flatten().next() {
        return Some(heap.heap.clone());
    }
    let mut heap = make_heap()?;
    heap.bumped = 0;
    let held = heap.heap.clone();
    homes.heaps.push(Some(heap));
    Some(held)
}

/// [`any_heap`]'s heap with homes given back: one of 64 KiB, made once.
fn keep_heap() -> Option<ID3D12Heap> {
    struct Kept(Option<ID3D12Heap>);
    // SAFETY: D3D12 objects are free-threaded.
    unsafe impl Send for Kept {}
    // SAFETY: as above.
    unsafe impl Sync for Kept {}
    static KEPT: OnceLock<Kept> = OnceLock::new();
    KEPT.get_or_init(|| {
        let host = crate::host::host();
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: PAGE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: a valid description; the out pointer is ours.
        let made = host.map(|host| unsafe { host.device.CreateHeap(&desc, &mut heap) });
        Kept(heap.filter(|_| made.is_some_and(|m| m.is_ok())))
    })
    .0
    .clone()
}

/// DirectStorage wrote `bytes` bytes at `within` of physical page `(section,
/// offset)`, read from `from`: copied into its home, if it has one. `path`
/// is the way they came ([`DS_PLAIN`], [`DS_WINDOW`], [`DS_SCATTERED`]),
/// `direct` whether `from` is the writer's own bytes rather than our view of
/// the section (for the counts, [`ds_line`]). `ram` is where the whole page
/// is in title memory or our view of it (null: unknown), for
/// `VICTORY_ARENA_DIRECT_CHECK`.
#[allow(clippy::too_many_arguments)]
pub fn written(section: usize, offset: u64, within: usize, from: *const u8, bytes: usize, path: usize, direct: bool, ram: *const u8) {
    if !asked() || bytes == 0 || within + bytes > PAGE || path >= DS.len() {
        return;
    }
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(found) = homes.of.get_mut(&(section, offset)) else {
        DS[path][DS_RAM_ONLY].fetch_add(bytes as u64, Relaxed);
        return;
    };
    found.touched = super::evict::now();
    let found = *found;
    let home = homes.cpu(&found);
    // SAFETY: `bytes` bytes of the writer's, read; a home of ours past
    // `within`, inside its page (checked above).
    unsafe { std::ptr::copy_nonoverlapping(from, (home + within) as *mut u8, bytes) };
    if path != DS_PLAIN {
        COUNTS[WRITTEN_BYTES].fetch_add(bytes as u64, Relaxed);
    }
    DS[path][if direct { DS_DIRECT } else { DS_VIA_RAM }].fetch_add(bytes as u64, Relaxed);
    // Under the lock: the home cannot be given to another page meanwhile.
    if !ram.is_null() && direct_check_due() {
        direct_compare(section, offset, home, ram as usize, within, bytes, path);
    }
}

/// DirectStorage's ways into title memory, for the counts ([`ds_line`]): a
/// plain address (`dstorage`'s `into_destination`), pages decoded in place
/// through our view of their section, scattered pages written from a
/// buffer.
pub const DS_PLAIN: usize = 0;
pub const DS_WINDOW: usize = 1;
pub const DS_SCATTERED: usize = 2;
const DS_PATHS: [&str; 3] = ["plain", "pages in place", "scattered pages"];
/// Per way: bytes copied into homes from the writer's own bytes; bytes
/// copied into homes from title memory (`copy_in`, at each notice, or our
/// view of the section); bytes on pages with no home (only title memory has
/// them).
const DS_DIRECT: usize = 0;
const DS_VIA_RAM: usize = 1;
const DS_RAM_ONLY: usize = 2;
static DS: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];

/// Whether DirectStorage puts its bytes into the pages' homes itself, once,
/// after they are in title memory (`VICTORY_ARENA_DIRECT_WRITES=1`, with
/// `VICTORY_PAGES_ON_CARD=1`; off by default): a plain write from what it
/// wrote, a write to scattered pages from its buffer.
///
/// Why: a plain write was copied into the homes from title memory at every
/// notice of it, three (`crate::watch`'s `kernel_writing` before the bytes
/// and when they are in, then `stream_written`), the first of them before
/// the bytes (run arena-readers-2, 2026-12-03: `dstorage.rs:2861` 0.5-9.7 MB
/// a frame, twice `watch.rs:4435`'s). A step toward no copy of the arena in
/// title memory: title memory is still written as before (the double
/// write), so what reads it (a home's first fill, textures detiled from it,
/// the shadow copies) sees what it saw. Every notice is still given,
/// without the copy (`super::wrote_by`); the bytes are in the homes, fenced,
/// before the last of them, so a texture that takes the count finds them.
///
/// [`ds_homes_on`] implies it.
pub(crate) fn direct_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked() && std::env::var_os("VICTORY_ARENA_DIRECT_WRITES").is_some_and(|v| v == "1") || ds_homes_on();
        if on {
            tracing::info!(
                check = direct_check(),
                "pages on the card: DirectStorage writes into the homes from its own bytes, title memory written too (VICTORY_ARENA_DIRECT_WRITES=1, or implied by VICTORY_DSTORAGE_HOMES=1)"
            );
        }
        on
    })
}

thread_local! {
    /// The way of the DirectStorage write this thread is making (1 + the
    /// way; 0: none), and whether it puts its bytes into the homes itself
    /// ([`DsScope`]).
    static DS_SCOPE: std::cell::Cell<(u8, bool)> = const { std::cell::Cell::new((0, false)) };
}

/// While it lives, this thread is making a DirectStorage plain write: what
/// its notices copy into the homes is counted as that write's, and with
/// [`direct_on`] they copy nothing (the write puts its bytes there itself,
/// [`direct_plain`]); every notice is given all the same.
pub struct DsScope((u8, bool));

impl DsScope {
    pub fn plain() -> DsScope {
        DsScope(DS_SCOPE.replace((1 + DS_PLAIN as u8, direct_on())))
    }
}

impl Drop for DsScope {
    fn drop(&mut self) {
        DS_SCOPE.set(self.0);
    }
}

/// Whether this thread's notices leave the homes alone: a DirectStorage
/// write that puts its bytes there itself ([`DsScope`]).
pub(crate) fn homes_have_it() -> bool {
    DS_SCOPE.get().1
}

/// A DirectStorage plain write put `src` into title memory at `at`
/// (`VICTORY_ARENA_DIRECT_WRITES=1`): what of it lies on pages with a home,
/// wherever the title shows them, is copied there from `src`, then fenced.
/// Call after the bytes are in title memory and before the notice that
/// follows them: a home made before this is written here, one made after
/// is filled from title memory, which has them by then.
///
/// `direct`: `src` is the writer's own bytes (a scratch of its, or the
/// card pool's buffer), not title memory (`VICTORY_DSTORAGE_HOMES=1`'s old
/// path, where the decoder wrote title memory itself: counted as copied
/// from title memory).
pub(crate) fn direct_plain(at: usize, src: &[u8], direct: bool) {
    if !direct_on() || src.is_empty() || HOMES.lock().unwrap_or_else(|e| e.into_inner()).of.is_empty() {
        return;
    }
    for (page, within, from, bytes) in pieces(at, src.len()) {
        if let Some((section, offset)) = crate::inplace::page_at(page) {
            written(section, offset, within, src[from..].as_ptr(), bytes, DS_PLAIN, direct, page as *const u8);
        }
    }
    // The stores into the homes (write-combined memory) out before any
    // notice: a submission that takes the count reads them.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// Title memory `[at, at + len)` by 64 KiB page: the page's address, where
/// in it the bytes start, where among the `len` they start, how many.
fn pieces(at: usize, len: usize) -> Vec<(usize, usize, usize, usize)> {
    let to = at.saturating_add(len);
    let mut page = at & !(PAGE - 1);
    let mut out = Vec::new();
    while page < to {
        let (a, b) = (at.max(page), to.min(page + PAGE));
        out.push((page, a - page, a - at, b - a));
        page += PAGE;
    }
    out
}

/// The fence [`direct_plain`] ends with, for the writers that call
/// [`written`] themselves (`xmem`'s `pages_written`), before their notices.
pub(crate) fn direct_fence() {
    if direct_on() {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Whether DirectStorage decodes into a scratch of its own and streams the
/// bytes from there into the homes of the destination's pages, once
/// (`VICTORY_DSTORAGE_HOMES=1`, with `VICTORY_PAGES_ON_CARD=1`; off by
/// default). Implies [`direct_on`]: no notice copies the bytes into the homes
/// again from title memory (the notices are given inside a [`DsScope`], or,
/// for page destinations, as `super::wrote_not_homes`).
///
/// Why: with the pages on the card, DirectStorage's bytes reached the homes
/// from title memory, a plain write three times (run bink-B2-ram,
/// 2026-12-03: 39.6 MB a frame into the homes for 13.2 MB written, plus
/// 6.8 MB of page writes read back from our view of the section), and with
/// `VICTORY_ARENA_DIRECT_WRITES=1` once, still read back from title memory
/// (a plain write's destination, or our view of the pages written in
/// place). Here the decoder writes a scratch of ours (write-back memory:
/// decompressors read back what they wrote, which the homes, write-combined
/// over the bus, must never be read for). The scratch then goes a page at a
/// time into title memory and, while the piece is still in the cache, into
/// its home in one sequential pass (`dstorage`'s `put_both`, `xmem`'s
/// `pages_written_into`); the stores into the homes are fenced before the
/// notice, so before the request is done and before any list that reads
/// them is submitted.
///
/// Title memory is written too, from the same scratch (the double write):
/// readers of it remain, so none of it can be left out yet. Textures over
/// the arena are detiled from title memory (`super::mirror`'s `textures`
/// off by default, and [`RAM_WHY`] with it on), and which pages a texture
/// will be made over is not known when the bytes land; every page is also
/// shown in the title's page pool and often in its CPU placeholder, which
/// the title's code may read; a page whose home is made later is filled
/// from it ([`home`]). Only a request that touches a page with a home when it
/// starts takes the scratch; the rest decode into title memory as before
/// (counted), and a home made meanwhile is written from title memory once.
///
/// The arena's mirror sends nothing for these bytes at a submission: with
/// the pages on the card nothing of the arena is marked to be sent
/// (`super::mirror`'s `mark`); its sent MB are the pool mirror's (the
/// mirror line says how many of them lie in the arena).
pub(crate) fn ds_homes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DSTORAGE_HOMES").is_some_and(|v| v == "1");
        if on && !asked() {
            tracing::info!("VICTORY_DSTORAGE_HOMES=1 left off: it needs VICTORY_PAGES_ON_CARD=1");
        }
        let on = on && asked();
        if on {
            tracing::info!(
                stats = ds_stats_on(),
                "pages on the card: DirectStorage decodes into a scratch and streams it into the homes once, title memory written too (VICTORY_DSTORAGE_HOMES=1)"
            );
        }
        on
    })
}

/// Whether any byte of title memory `[at, at + len)` lies on a page with a
/// home now ([`ds_homes_on`]'s choice for a plain write).
pub(crate) fn homes_under(at: usize, len: usize) -> bool {
    if HOMES.lock().unwrap_or_else(|e| e.into_inner()).of.is_empty() {
        return false;
    }
    let keys: Vec<(usize, u64)> = pieces(at, len).into_iter().filter_map(|(page, ..)| crate::inplace::page_at(page)).collect();
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    keys.iter().any(|key| homes.of.contains_key(key))
}

/// Whether the physical page `(section, offset)` has a home now.
pub(crate) fn has_home(section: usize, offset: u64) -> bool {
    HOMES.lock().unwrap_or_else(|e| e.into_inner()).of.contains_key(&(section, offset))
}

/// [`ds_homes_on`]'s requests by way ([`DS_PLAIN`], [`DS_WINDOW`],
/// [`DS_SCATTERED`]): decoded into a scratch and streamed into the homes,
/// and their bytes; left to the old path (no page with a home), and their
/// bytes. Since the last line.
static DS_HOMES: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];
const DSH_SCRATCH: usize = 0;
const DSH_SCRATCH_BYTES: usize = 1;
const DSH_OLD: usize = 2;
const DSH_OLD_BYTES: usize = 3;

/// A DirectStorage request of `bytes` bytes by `path` went through a scratch
/// into the homes (`scratch`), or the old way.
pub(crate) fn ds_homes_counted(path: usize, scratch: bool, bytes: usize) {
    if let Some(n) = DS_HOMES.get(path) {
        let (count, sum) = if scratch { (DSH_SCRATCH, DSH_SCRATCH_BYTES) } else { (DSH_OLD, DSH_OLD_BYTES) };
        n[count].fetch_add(1, Relaxed);
        n[sum].fetch_add(bytes as u64, Relaxed);
    }
}

/// `VICTORY_DSTORAGE_HOMES_STATS=1` (off by default; a measurement, with
/// `VICTORY_PAGES_ON_CARD=1`, `VICTORY_DSTORAGE_HOMES` on or off): what
/// DirectStorage writes, by physical page, each byte once: by what was made
/// over the page's views in the arena (textures, buffers or views, both,
/// nothing yet: every one ever made there, `super::mirror`'s `made_over`; or
/// no view of it there) and whether the page has a home; how much of it was
/// BCPack (texture blocks); and the decoders' time (zlib, BCPack). For
/// whether the homes can take the bulk of it: bytes under textures alone
/// are read from title memory by their detiling whatever the homes hold
/// (the next step there would be to detile the stream on the card), and
/// for whether the CPU's decoding is the next wall.
pub(crate) fn ds_stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked() && std::env::var_os("VICTORY_DSTORAGE_HOMES_STATS").is_some_and(|v| v == "1"))
}

/// What was made over a page's views in the arena ([`ds_stats_on`]); or no
/// view of it there.
const KIND_TEXTURE: usize = 0;
const KIND_BUFFER: usize = 1;
const KIND_BOTH: usize = 2;
const KIND_NONE: usize = 3;
const KIND_OUTSIDE: usize = 4;
const KIND_NAMES: [&str; 5] = ["textures alone", "buffers/views alone", "both", "nothing made", "no view in the arena"];
/// Bytes by kind, on a page without a home and with one; requests' bytes,
/// of them BCPack. Since the last line.
static DS_KINDS: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
static DS_TOTAL: AtomicU64 = AtomicU64::new(0);
static DS_BCPACK: AtomicU64 = AtomicU64::new(0);
/// The decoders' work ([`ds_decoded`]): zlib's bytes out and nanoseconds,
/// BCPack's the same. Since the last line.
static DS_DECODE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A DirectStorage request wrote `len` bytes, `bcpack` if BCPack
/// ([`ds_stats_on`]).
pub(crate) fn ds_request(len: usize, bcpack: bool) {
    if !ds_stats_on() {
        return;
    }
    DS_TOTAL.fetch_add(len as u64, Relaxed);
    if bcpack {
        DS_BCPACK.fetch_add(len as u64, Relaxed);
    }
}

/// A decoder (`bcpack`, else zlib) put out `bytes` bytes in `nanos`
/// nanoseconds of a worker's time ([`ds_stats_on`]).
pub(crate) fn ds_decoded(bcpack: bool, bytes: usize, nanos: u64) {
    let i = if bcpack { 2 } else { 0 };
    DS_DECODE[i].fetch_add(bytes as u64, Relaxed);
    DS_DECODE[i + 1].fetch_add(nanos, Relaxed);
}

/// The kind of tile `tile` given the tiles under textures and under buffers
/// or views (start to end, apart): `(texture, buffer)`.
fn kind_of(tile: usize, textures: &BTreeMap<usize, usize>, buffers: &BTreeMap<usize, usize>) -> (bool, bool) {
    let within = |set: &BTreeMap<usize, usize>| set.range(..=tile).next_back().is_some_and(|(_, &end)| end > tile);
    (within(textures), within(buffers))
}

/// The kind of a page shown at the title addresses `views` (64 KiB each):
/// what was ever made over those of them in the arena `[lo, hi)`, together.
fn kind_of_views(views: &[usize], lo: usize, hi: usize) -> usize {
    let tiles: Vec<usize> = views.iter().filter(|&&at| (lo..hi).contains(&at)).map(|&at| (at - lo) / PAGE).collect();
    if tiles.is_empty() {
        return KIND_OUTSIDE;
    }
    let (texture, buffer) = super::mirror::with_tile_kinds(|textures, buffers| {
        tiles.iter().fold((false, false), |(t, b), &tile| {
            let (t2, b2) = kind_of(tile, textures, buffers);
            (t || t2, b || b2)
        })
    });
    kind(texture, buffer)
}

/// The kind of a page under textures, buffers or views, both or nothing.
fn kind(texture: bool, buffer: bool) -> usize {
    match (texture, buffer) {
        (true, false) => KIND_TEXTURE,
        (false, true) => KIND_BUFFER,
        (true, true) => KIND_BOTH,
        (false, false) => KIND_NONE,
    }
}

/// `bytes` DirectStorage bytes on the physical page `key` (none: not a
/// page of the title's sections), shown at `views`: counted by kind and
/// home, once whatever the number of views ([`ds_stats_on`]).
fn ds_counted(key: Option<(usize, u64)>, views: &[usize], bytes: usize) {
    let kind = super::range().map_or(KIND_OUTSIDE, |(lo, hi)| kind_of_views(views, lo, hi));
    let home = key.is_some_and(|(section, offset)| has_home(section, offset));
    DS_KINDS[kind][usize::from(home)].fetch_add(bytes as u64, Relaxed);
}

/// A DirectStorage plain write put `[at, at + len)` of title memory: by
/// page, counted by what was made over the page's views in the arena (this
/// address or any other showing the same physical page) and whether the
/// page has a home ([`ds_stats_on`]).
pub(crate) fn ds_wrote(at: usize, len: usize) {
    if !ds_stats_on() || len == 0 {
        return;
    }
    for (page, _, _, bytes) in pieces(at, len) {
        let key = crate::inplace::page_at(page);
        let mut views = if key.is_some() { crate::inplace::pages_of(page) } else { Vec::new() };
        if !views.contains(&page) {
            views.push(page);
        }
        ds_counted(key, &views, bytes);
    }
}

/// DirectStorage wrote `bytes` bytes of the physical page `(section,
/// offset)` through a view of ours: counted as [`ds_wrote`]'s, by every
/// title address showing the page.
pub(crate) fn ds_wrote_page(section: usize, offset: u64, bytes: usize) {
    if !ds_stats_on() || bytes == 0 {
        return;
    }
    let views: Vec<usize> = crate::inplace::views_of_section(section, offset, PAGE)
        .into_iter()
        .flat_map(|(at, n)| (at..at + n).step_by(PAGE))
        .collect();
    ds_counted(Some((section, offset)), &views, bytes);
}

/// [`ds_homes_on`]'s and [`ds_stats_on`]'s part of the line.
fn ds_homes_line(frames: f64) -> String {
    let mb = |n: u64| n as f64 / 1e6 / frames.max(1.0);
    let per = |n: u64| n as f64 / frames.max(1.0);
    let mut out = String::new();
    if ds_homes_on() {
        let parts: Vec<String> = DS_HOMES
            .iter()
            .zip(DS_PATHS)
            .map(|(n, path)| {
                let [s, sb, o, ob] = std::array::from_fn(|i| n[i].swap(0, Relaxed));
                format!("{path} {:.1} ({:.2} MB) through a scratch, {:.1} ({:.2} MB) the old way", per(s), mb(sb), per(o), mb(ob))
            })
            .collect();
        out += &format!("; DirectStorage requests a frame (VICTORY_DSTORAGE_HOMES=1; no page with a home: the old way): [{}]", parts.join(", "));
    }
    if ds_stats_on() {
        let parts: Vec<String> = DS_KINDS
            .iter()
            .zip(KIND_NAMES)
            .map(|(n, name)| {
                let [none, home] = std::array::from_fn(|i| n[i].swap(0, Relaxed));
                format!("{name} {:.2} no home / {:.2} home", mb(none), mb(home))
            })
            .collect();
        let [zb, zns, bb, bns] = std::array::from_fn(|i| DS_DECODE[i].swap(0, Relaxed));
        out += &format!(
            "; DirectStorage, MB a frame (VICTORY_DSTORAGE_HOMES_STATS): {:.2} written ({:.2} BCPack); by page, by what was ever made over its views in the arena \
             (a texture there is detiled from title memory) and whether it has a home: [{}]; decoding a frame, workers' time: zlib {:.2} MB out in {:.2} ms, BCPack {:.2} MB out in {:.2} ms",
            mb(DS_TOTAL.swap(0, Relaxed)),
            mb(DS_BCPACK.swap(0, Relaxed)),
            parts.join(", "),
            mb(zb),
            per(zns) / 1e6,
            mb(bb),
            per(bns) / 1e6,
        );
    }
    out
}

/// `VICTORY_ARENA_DIRECT_CHECK=<N>` (off by default; a measurement, with
/// `VICTORY_PAGES_ON_CARD=1`, `VICTORY_ARENA_DIRECT_WRITES` on or off: off,
/// the copies of a plain write's notices are checked): one in `N` of
/// DirectStorage's copies into a home has the whole home compared with the page in title memory
/// right after, pages the card has written left out (only the home has what
/// it wrote). Counted on the homes' line, in two parts: the bytes this write
/// wrote (they must be the same: that is the copy itself), and the rest of
/// the page. A page that differs only in the rest is looked at again a
/// moment later ([`recheck`]): another worker's write into the same page
/// (the title packs several small textures into one page, each a request of
/// its own) is in title memory before it is in the home, and is in the home
/// by then; what differs still is a real difference. The first few of each
/// are written to the log with their bytes. Reads the home back from the
/// card's memory: slow, a measurement only.
///
/// (Run direct-B-check, 2026-12-03, one in 64: 15-30% of the pages compared
/// differed, by 1-10 KB, the size of one of those small requests, in a
/// check that did not tell the two parts apart.)
fn direct_check() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_ARENA_DIRECT_CHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

fn direct_check_due() -> bool {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = direct_check();
    n != 0 && asked() && SEEN.fetch_add(1, Relaxed).is_multiple_of(n)
}

/// [`direct_check`]'s counts, since the last line.
static DIRECT_CHECKED: [AtomicU64; CHECK_FIELDS] = [const { AtomicU64::new(0) }; CHECK_FIELDS];
/// Pages the same.
const CHECK_SAME: usize = 0;
/// Pages whose written bytes differ, and those bytes.
const CHECK_WRITTEN: usize = 1;
const CHECK_WRITTEN_BYTES: usize = 2;
/// Pages that differ only outside the written bytes, and those bytes.
const CHECK_ELSEWHERE: usize = 3;
const CHECK_ELSEWHERE_BYTES: usize = 4;
/// Left out: the card wrote the page.
const CHECK_CARD: usize = 5;
/// Looked at again ([`recheck`]): the same by then; still differing, and
/// their bytes; not comparable (title memory shows another page there now,
/// or the home was given back, or title memory could not be read).
const CHECK_SETTLED: usize = 6;
const CHECK_STILL: usize = 7;
const CHECK_STILL_BYTES: usize = 8;
const CHECK_GONE: usize = 9;
const CHECK_FIELDS: usize = 10;

/// Pages the card wrote (section, offset), with [`direct_check`] on: the
/// check leaves them out.
static CARD_PAGES: Mutex<std::collections::BTreeSet<(usize, u64)>> = Mutex::new(std::collections::BTreeSet::new());

/// The card wrote title memory `[at, at + len)` (a flight over memory in
/// place is done, `crate::shadow`'s `copy_back_done`): with
/// [`direct_check`] on, its pages are left out of the check from now on.
pub(crate) fn card_wrote(at: usize, len: usize) {
    // (Homes given back, `super::evict`: never these.)
    pin(at, len);
    if direct_check() == 0 || !asked() || len == 0 {
        return;
    }
    let mut card = CARD_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut page = at & !(PAGE - 1);
    while page < at.saturating_add(len) {
        if let Some(key) = crate::inplace::page_at(page) {
            card.insert(key);
        }
        page += PAGE;
    }
}

/// A page whose home differed from title memory outside the bytes written,
/// to be looked at again ([`recheck`]): its key, where title memory shows
/// it (a title address, or our view of its section), the way, when.
struct Later {
    key: (usize, u64),
    ram: usize,
    path: usize,
    at: std::time::Instant,
}

static LATER: Mutex<Vec<Later>> = Mutex::new(Vec::new());

/// Differing bytes of `a` and `b` inside `[lo, hi)` and outside it, and the
/// first differing byte inside and outside.
fn differ(a: &[u8], b: &[u8], lo: usize, hi: usize) -> (usize, usize, Option<usize>, Option<usize>) {
    let (mut inside, mut outside, mut first_in, mut first_out) = (0, 0, None, None);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x == y {
            continue;
        }
        if (lo..hi).contains(&i) {
            inside += 1;
            first_in.get_or_insert(i);
        } else {
            outside += 1;
            first_out.get_or_insert(i);
        }
    }
    (inside, outside, first_in, first_out)
}

/// Up to 16 bytes from `i` on, in hex.
fn hex(bytes: &[u8], i: usize) -> String {
    bytes[i.min(bytes.len())..(i + 16).min(bytes.len())].iter().map(|b| format!("{b:02x}")).collect()
}

/// The page at home at `home` and in title memory at `ram`, a page each;
/// `None` if title memory could not be read.
fn both(home: usize, ram: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut title = vec![0u8; PAGE];
    if !crate::host::read_into(ram as *const u8, &mut title) {
        return None;
    }
    let mut ours = vec![0u8; PAGE];
    // SAFETY: a home of ours, mapped for the CPU, a page long.
    unsafe { std::ptr::copy_nonoverlapping(home as *const u8, ours.as_mut_ptr(), PAGE) };
    Some((ours, title))
}

/// Compares the home at `home` with the page at `ram` ([`direct_check`]),
/// just after `bytes` bytes at `within` were written to both. Under the
/// homes' lock.
#[allow(clippy::too_many_arguments)]
fn direct_compare(section: usize, offset: u64, home: usize, ram: usize, within: usize, bytes: usize, path: usize) {
    if CARD_PAGES.lock().unwrap_or_else(|e| e.into_inner()).contains(&(section, offset)) {
        DIRECT_CHECKED[CHECK_CARD].fetch_add(1, Relaxed);
        return;
    }
    let Some((ours, title)) = both(home, ram) else {
        return;
    };
    let (inside, outside, first_in, first_out) = differ(&ours, &title, within, within + bytes);
    if inside == 0 && outside == 0 {
        DIRECT_CHECKED[CHECK_SAME].fetch_add(1, Relaxed);
        return;
    }
    if inside != 0 {
        DIRECT_CHECKED[CHECK_WRITTEN].fetch_add(1, Relaxed);
        DIRECT_CHECKED[CHECK_WRITTEN_BYTES].fetch_add(inside as u64, Relaxed);
    } else {
        DIRECT_CHECKED[CHECK_ELSEWHERE].fetch_add(1, Relaxed);
        DIRECT_CHECKED[CHECK_ELSEWHERE_BYTES].fetch_add(outside as u64, Relaxed);
        let mut later = LATER.lock().unwrap_or_else(|e| e.into_inner());
        if later.len() < 256 {
            later.push(Later { key: (section, offset), ram, path, at: std::time::Instant::now() });
        }
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 24 {
        let first = first_in.or(first_out).unwrap_or(0);
        tracing::info!(
            way = DS_PATHS[path],
            section = format_args!("{section:#x}"),
            offset = format_args!("{offset:#x}"),
            ram = format_args!("{ram:#x}"),
            within,
            bytes,
            differing_in_written = inside,
            differing_elsewhere = outside,
            first_in_written = ?first_in,
            first_elsewhere = ?first_out,
            home = %hex(&ours, first),
            title = %hex(&title, first),
            "direct check (VICTORY_ARENA_DIRECT_CHECK): a home differs from title memory right after a DirectStorage write"
        );
    }
}

/// [`direct_check`]: the pages that differed only outside the bytes
/// written are compared again once they are 100 ms old. Called without the
/// homes' lock held.
fn recheck() {
    let due: Vec<Later> = {
        let mut later = LATER.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let (due, wait): (Vec<Later>, Vec<Later>) =
            std::mem::take(&mut *later).into_iter().partition(|l| now - l.at >= std::time::Duration::from_millis(100));
        *later = wait;
        due
    };
    static SAID: AtomicU64 = AtomicU64::new(0);
    for l in due {
        let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
        // Still this page's home, and title memory still shows the page
        // there (a plain write's title address may show another by now).
        let Some(&found) = homes.of.get(&l.key) else {
            DIRECT_CHECKED[CHECK_GONE].fetch_add(1, Relaxed);
            continue;
        };
        if l.path == DS_PLAIN && crate::inplace::page_at(l.ram) != Some(l.key) {
            DIRECT_CHECKED[CHECK_GONE].fetch_add(1, Relaxed);
            continue;
        }
        let home = homes.cpu(&found);
        let Some((ours, title)) = both(home, l.ram) else {
            DIRECT_CHECKED[CHECK_GONE].fetch_add(1, Relaxed);
            continue;
        };
        drop(homes);
        let (_, n, _, first) = differ(&ours, &title, 0, 0);
        if n == 0 {
            DIRECT_CHECKED[CHECK_SETTLED].fetch_add(1, Relaxed);
            continue;
        }
        DIRECT_CHECKED[CHECK_STILL].fetch_add(1, Relaxed);
        DIRECT_CHECKED[CHECK_STILL_BYTES].fetch_add(n as u64, Relaxed);
        if SAID.fetch_add(1, Relaxed) < 24 {
            let first = first.unwrap_or(0);
            let last = (0..PAGE).rev().find(|&i| ours[i] != title[i]).unwrap_or(first);
            let shown = shown_line(l.ram & !(PAGE - 1), first, last + 1);
            tracing::info!(
                way = DS_PATHS[l.path],
                section = format_args!("{:#x}", l.key.0),
                offset = format_args!("{:#x}", l.key.1),
                ram = format_args!("{:#x}", l.ram),
                differing = n,
                first,
                last,
                home = %hex(&ours, first),
                title = %hex(&title, first),
                shown = %shown,
                "direct check (VICTORY_ARENA_DIRECT_CHECK): a home still differs from title memory 100 ms after a DirectStorage write, outside its bytes"
            );
        }
    }
}

/// Where the title shows the page at title address `page` now (that view
/// and the page's others, at most 8), each marked `A` in the arena, `A*`
/// there in a tile the card reads (the home), `D` with its block due
/// (`crate::watch`'s `ARENA_DUE`: written through another view, not yet
/// noted), `P` in the pool mirror, and with `VICTORY_ARENA_COVER_STATS=1`
/// `R` if the card reads bytes `[lo, hi)` of the page there (the differing
/// ones) or `r` if it reads none of them; for the check's log.
fn shown_line(page: usize, lo: usize, hi: usize) -> String {
    let mut views = crate::inplace::pages_of(page);
    if !views.contains(&page) {
        views.push(page);
    }
    views.sort_unstable();
    let arena = super::range();
    let all = views.len();
    let parts: Vec<String> = views
        .into_iter()
        .take(8)
        .map(|at| {
            let mut marks = String::new();
            if arena.is_some_and(|(lo, hi)| (lo..hi).contains(&at)) {
                marks.push('A');
                if super::mirror::card_sees(at) {
                    marks.push('*');
                }
                if crate::watch::arena_due_blocks(at, at + PAGE) != 0 {
                    marks.push('D');
                }
                match super::mirror::card_reads(at + lo, at + hi) {
                    Some(true) => marks.push('R'),
                    Some(false) => marks.push('r'),
                    None => {}
                }
            }
            if super::mirror::in_pool(at) {
                marks.push('P');
            }
            format!("{at:#x}{}{marks}", if marks.is_empty() { "" } else { " " })
        })
        .collect();
    format!("{} view(s): [{}]", all, parts.join(", "))
}

/// DirectStorage's MB into homes a frame, by way ([`DS`]), and the check.
fn ds_line(frames: f64) -> String {
    let mb = |n: u64| n as f64 / 1e6 / frames.max(1.0);
    let parts: Vec<String> = DS
        .iter()
        .zip(DS_PATHS)
        .map(|(n, path)| {
            let [direct, via, only] = std::array::from_fn(|i| n[i].swap(0, Relaxed));
            format!("{path} {:.2} direct / {:.2} via title memory / {:.2} no home", mb(direct), mb(via), mb(only))
        })
        .collect();
    let checked = if direct_check() != 0 {
        let c: [u64; CHECK_FIELDS] = std::array::from_fn(|i| DIRECT_CHECKED[i].swap(0, Relaxed));
        let per = |n: u64| n as f64 / frames.max(1.0);
        let each = |bytes: u64, n: u64| bytes as f64 / n.max(1) as f64;
        format!(
            "; direct check (VICTORY_ARENA_DIRECT_CHECK) a frame: {:.1} pages home == title memory, {:.1} differing in the bytes written ({:.0} bytes each), \
             {:.1} differing elsewhere only ({:.0} bytes each), {:.1} left out (the card wrote them); looked at again 100 ms later: {:.1} the same, \
             {:.1} still differing ({:.0} bytes each), {:.1} not comparable",
            per(c[CHECK_SAME]),
            per(c[CHECK_WRITTEN]),
            each(c[CHECK_WRITTEN_BYTES], c[CHECK_WRITTEN]),
            per(c[CHECK_ELSEWHERE]),
            each(c[CHECK_ELSEWHERE_BYTES], c[CHECK_ELSEWHERE]),
            per(c[CHECK_CARD]),
            per(c[CHECK_SETTLED]),
            per(c[CHECK_STILL]),
            each(c[CHECK_STILL_BYTES], c[CHECK_STILL]),
            per(c[CHECK_GONE]),
        )
    } else {
        String::new()
    };
    format!(
        "; DirectStorage into homes, MB a frame (VICTORY_ARENA_DIRECT_WRITES {}): [{}]",
        if direct_on() { "on" } else { "off" },
        parts.join(", ")
    ) + &checked
}

/// The home of the page the title shows at `at` (its number and the CPU's
/// address of it), if it has one.
pub(crate) fn home_at(at: usize) -> Option<(u32, usize)> {
    let (section, offset) = crate::inplace::page_at(at)?;
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let home = homes.of.get(&(section, offset))?;
    Some((index(home.heap, home.page), homes.cpu(home)))
}

/// [`copy_in`] of the hooks' runs in one page (`super::wrote_runs`): the
/// runs `[a, b)` (byte offsets in the page at `page`, in order) copied from
/// title memory into its home, if it has one, under one look and one lock.
#[track_caller]
pub(crate) fn copy_runs_in(page: usize, runs: &[(usize, usize)]) {
    let Some((section, offset)) = crate::inplace::page_at(page) else {
        return;
    };
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(home) = homes.of.get_mut(&(section, offset)).map(|home| {
        home.touched = super::evict::now();
        *home
    }) else {
        return;
    };
    let base = homes.cpu(&home);
    // Homes are given back on the submitting thread only (`super::evict`'s
    // tick), and freed there after the card is done with them: this is
    // called on it, or on helpers it waits for (`VICTORY_ARENA_HOOK_WIDE`),
    // so the home stays while its bytes are copied without the lock.
    drop(homes);
    let mut copied = 0u64;
    for &(a, b) in runs {
        if b <= a || b > PAGE {
            continue;
        }
        // SAFETY: a home of ours, mapped for the CPU; `b - a` bytes inside its page.
        let dst = unsafe { std::slice::from_raw_parts_mut((base + a) as *mut u8, b - a) };
        if crate::host::read_into((page + a) as *const u8, dst) {
            copied += (b - a) as u64;
        }
    }
    COUNTS[COPIED_BYTES].fetch_add(copied, Relaxed);
}

/// A writer wrote `[at, at + len)` of title memory (`super::wrote`, every
/// channel but remaps): what of it lies on pages with a home, wherever the
/// title shows them (the arena, the page pool, any view), is copied into
/// those homes from title memory.
pub(crate) fn copy_in(at: usize, len: usize, by: &'static std::panic::Location<'static>) {
    if HOMES.lock().unwrap_or_else(|e| e.into_inner()).of.is_empty() {
        return;
    }
    // A DirectStorage write's notice: counted as its way's.
    let ds = DS_SCOPE.get().0.checked_sub(1).map(usize::from);
    let (from, to) = (at, at.saturating_add(len));
    let mut page = from & !(PAGE - 1);
    while page < to {
        let (a, b) = (from.max(page), to.min(page + PAGE));
        if let Some((section, offset)) = crate::inplace::page_at(page) {
            let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
            let home = homes.of.get_mut(&(section, offset)).map(|home| {
                home.touched = super::evict::now();
                *home
            });
            if let Some(ds) = ds {
                DS[ds][if home.is_some() { DS_VIA_RAM } else { DS_RAM_ONLY }].fetch_add((b - a) as u64, Relaxed);
            }
            if let Some(home) = home {
                let dst = homes.cpu(&home) + (a - page);
                // SAFETY: a home of ours, mapped for the CPU; `b - a` bytes
                // inside its page.
                let dst = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, b - a) };
                if crate::host::read_into(a as *const u8, dst) {
                    COUNTS[COPIED_BYTES].fetch_add((b - a) as u64, Relaxed);
                    let mut by_whom = BY.lock().unwrap_or_else(|e| e.into_inner());
                    *by_whom.entry((by.file(), by.line())).or_default() += (b - a) as u64;
                    drop(by_whom);
                    // `VICTORY_ARENA_DIRECT_CHECK` with the switch off: a
                    // DirectStorage write's copy, checked as the direct one.
                    if let Some(ds) = ds
                        && direct_check_due()
                    {
                        let home = homes.cpu(&home);
                        direct_compare(section, offset, home, page, a - page, b - a, ds);
                    }
                }
            }
        }
        page += PAGE;
    }
}

/// `VICTORY_ARENA_DIRECT_CHECK` with the pages at home on the card: the
/// title's writes that fault on the guard of a view outside the arena of a
/// page the card reads at home (the arena shows it in a tile with memory,
/// `super::mirror`'s `card_sees`), counted by the code that wrote. To name
/// the writer of what the homes miss, and so what to hook or which view to
/// map onto the homes: the title maps the same physical pages into the
/// arena and into its CPU placeholder (0x100000000, 16 GiB, no GPU
/// protection) and writes its own data structures there (run
/// direct2-B-check, 2026-12-03: homes of such pages differed from title
/// memory by 1-2 KB of pointers and counters). Only writes are seen (the
/// guards are read-only), and only while the arena shows the page (only
/// then are its other views guarded, `crate::watch`'s `arena_cover`).
///
/// A table of atomics, filled in the fault handler with no lock and no
/// allocation beyond the views' read lock the handler takes anyway; named
/// on the homes' line.
const SITES: usize = 512;
static SITE_RIP: [std::sync::atomic::AtomicUsize; SITES] = [const { std::sync::atomic::AtomicUsize::new(0) }; SITES];
static SITE_N: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
/// The last address each site wrote.
static SITE_AT: [std::sync::atomic::AtomicUsize; SITES] = [const { std::sync::atomic::AtomicUsize::new(0) }; SITES];
/// The last [`RECENT`] addresses each site wrote, for [`site_use`].
const RECENT: usize = 8;
static SITE_RECENT: [[std::sync::atomic::AtomicUsize; RECENT]; SITES] =
    [const { [const { std::sync::atomic::AtomicUsize::new(0) }; RECENT] }; SITES];
/// Faults counted since the last line, and those the full table dropped.
static SITE_FAULTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether [`outside_write`] is wanted (cheap: for the fault handler).
pub(crate) fn outside_writes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked() && direct_check() != 0)
}

/// The title's code at `rip` faulted writing `at`, a guarded view that
/// shares its page with another: counted if `at` is outside the arena and a
/// view of the page in the arena is read by the card at home; whether it was.
pub(crate) fn outside_write(rip: usize, at: usize) -> bool {
    let Some((lo, hi)) = super::range() else {
        return false;
    };
    if (lo..hi).contains(&at)
        || !crate::inplace::pages_of(at & !(PAGE - 1)).iter().any(|&a| (lo..hi).contains(&a) && super::mirror::card_sees(a))
    {
        return false;
    }
    SITE_FAULTS[0].fetch_add(1, Relaxed);
    ages(at & !(PAGE - 1), lo, hi);
    // Where they land, by the title's reservation (`VICTORY_TITLE_WRITE_PLACES`,
    // `VICTORY_TITLE_READS`).
    super::titleviews::written(at, rip);
    let mut i = (rip.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7) % SITES;
    for _ in 0..SITES {
        match SITE_RIP[i].compare_exchange(0, rip, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire) {
            Ok(_) => {}
            Err(other) if other == rip => {}
            Err(_) => {
                i = (i + 1) % SITES;
                continue;
            }
        }
        let n = SITE_N[i].fetch_add(1, Relaxed);
        SITE_AT[i].store(at, Relaxed);
        SITE_RECENT[i][n as usize % RECENT].store(at, Relaxed);
        return true;
    }
    SITE_FAULTS[1].fetch_add(1, Relaxed);
    true
}

/// When each 64 KiB page of a title view was last mapped there, in ms since
/// the first (`crate::inplace::title_memory_view`), for [`outside_write`]'s
/// ages: whether the title writes a page through one view while the arena
/// has shown it a while (two views at once), or just after mapping one of
/// them (pages moved around). Kept with [`outside_writes_on`] only.
static MAPPED_AT: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);

/// Milliseconds since the first view was noted.
fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// The title's view `[at, at + len)` was mapped now.
pub(crate) fn view_mapped(at: usize, len: usize) {
    if !outside_writes_on() {
        return;
    }
    let now = now_ms();
    let mut m = MAPPED_AT.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(std::collections::HashMap::new);
    let first = at & !(PAGE - 1);
    for k in 0..(at + len - first).div_ceil(PAGE) {
        m.insert(first + k * PAGE, now);
    }
}

/// Age buckets, ms: under 10, 100, 1000, 10000, older, not noted.
const AGE_LIMITS: [u64; 4] = [10, 100, 1_000, 10_000];
/// [`outside_write`]'s faults by the age of the arena's view of the page
/// (`[0]`) and of the view written (`[1]`); `[2][0]`: the view written was
/// mapped after the arena's.
static AGES: [[AtomicU64; 6]; 3] = [const { [const { AtomicU64::new(0) }; 6] }; 3];

fn bucket(age: Option<u64>) -> usize {
    age.map_or(5, |a| AGE_LIMITS.iter().position(|&l| a < l).unwrap_or(4))
}

/// [`outside_write`]'s faults by what the card reads the page as in the
/// arena: buffers or views only, textures only, both, nothing taken over it
/// yet (with `VICTORY_ARENA_COVER_STATS=1`; else all "nothing").
static USE_FAULTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The arena pages written so since the last line: (class as in
/// [`USE_FAULTS`], buffers or views and textures taken over it since the start).
static WRITTEN: Mutex<Option<std::collections::HashMap<usize, (usize, u32, u32)>>> = Mutex::new(None);

/// The last line's part on what the card reads the pages written so as.
fn use_line(frames: f64) -> String {
    let faults: Vec<u64> = USE_FAULTS.iter().map(|f| f.swap(0, Relaxed)).collect();
    let pages = WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut count = [0u64; 4];
    let mut takes = [0u64; 4];
    for &(class, buffers, textures) in pages.values() {
        count[class] += 1;
        takes[class] += u64::from(buffers) + u64::from(textures);
    }
    let names = ["buffers or views only", "textures only", "both", "nothing taken yet"];
    let parts: Vec<String> = (0..4)
        .map(|c| {
            format!(
                "{} {:.1} a frame, {} pages ({:.1} MB), {:.0} takes a page since the start",
                names[c],
                faults[c] as f64 / frames.max(1.0),
                count[c],
                count[c] as f64 * PAGE as f64 / (1 << 20) as f64,
                takes[c] as f64 / count[c].max(1) as f64
            )
        })
        .collect();
    format!("; the pages written so by what the card takes them for (VICTORY_ARENA_COVER_STATS): [{}]", parts.join("; "))
}

/// Notes the ages of the views of `page` (written, outside the arena) and of
/// its view in the arena the card reads.
fn ages(page: usize, lo: usize, hi: usize) {
    let arena = crate::inplace::pages_of(page).into_iter().find(|&a| (lo..hi).contains(&a) && super::mirror::card_sees(a));
    let now = now_ms();
    let m = MAPPED_AT.lock().unwrap_or_else(|e| e.into_inner());
    let at = |a: usize| m.as_ref().and_then(|m| m.get(&a).copied());
    let (inside, outside) = (arena.and_then(at), at(page));
    drop(m);
    if let Some(a) = arena {
        let [buffers, textures] = super::mirror::page_use(a);
        let class = match (buffers > 0, textures > 0) {
            (true, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
            (false, false) => 3,
        };
        USE_FAULTS[class].fetch_add(1, Relaxed);
        WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(std::collections::HashMap::new).insert(a, (class, buffers, textures));
    }
    AGES[0][bucket(inside.map(|t| now.saturating_sub(t)))].fetch_add(1, Relaxed);
    AGES[1][bucket(outside.map(|t| now.saturating_sub(t)))].fetch_add(1, Relaxed);
    if let (Some(i), Some(o)) = (inside, outside)
        && o > i
    {
        AGES[2][0].fetch_add(1, Relaxed);
    }
}

/// [`outside_write`]'s faults a frame and its busiest sites since the start.
fn sites_line(frames: f64) -> String {
    if !outside_writes_on() {
        return String::new();
    }
    let [faults, dropped] = std::array::from_fn(|i| SITE_FAULTS[i].swap(0, Relaxed));
    let mut sites: Vec<(u64, usize, usize)> = (0..SITES)
        .filter_map(|i| {
            let rip = SITE_RIP[i].load(Relaxed);
            (rip != 0).then(|| (SITE_N[i].load(Relaxed), rip, SITE_AT[i].load(Relaxed)))
        })
        .collect();
    sites.sort_by_key(|s| std::cmp::Reverse(s.0));
    let named: Vec<String> = sites
        .iter()
        .take(12)
        .map(|&(n, rip, at)| format!("{} {n} (last at {at:#x}{})", crate::copycount::code_at(rip as u64), site_use(rip)))
        .collect();
    format!(
        "; the title's writes faulting at views outside the arena of pages the card reads at home (VICTORY_ARENA_DIRECT_CHECK): {:.1} a frame{}, {} sites, by code since the start: [{}]",
        faults as f64 / frames.max(1.0),
        if dropped != 0 { format!(" ({dropped} past the table)") } else { String::new() },
        sites.len(),
        named.join(", ")
    ) + &{
        let take = |k: usize| -> Vec<String> { (0..6).map(|b| AGES[k][b].swap(0, Relaxed).to_string()).collect() };
        let (inside, outside, later) = (take(0), take(1), AGES[2][0].swap(0, Relaxed));
        use_line(frames)
            + &format!(
            "; their pages' views by how long ago they were mapped (under 10 ms / 100 ms / 1 s / 10 s / longer / not seen mapped): the arena's [{}], the one written [{}]; the one written mapped after the arena's: {later}",
            inside.join(" / "),
            outside.join(" / ")
        )
    }
}

/// Whether the card reads what site `rip` wrote, at its last [`RECENT`]
/// addresses: with `VICTORY_ARENA_COVER_STATS=1`, how many of them the card
/// reads 8 bytes of at their arena view (`R`: a buffer, view or texture of
/// the mirror over them, `r`: none; `super::mirror`'s `card_reads`), and
/// the 8 bytes 16 below each (an object's first, where a C++ object keeps
/// its table of functions: named if it lies in an image). To tell a field
/// the card reads from a processor's object that only shares its 64 KiB
/// page with what the card reads (the title's reference counts, +0x10 of
/// their objects, 2026-12-03).
fn site_use(rip: usize) -> String {
    let Some(i) = (0..SITES).find(|&i| SITE_RIP[i].load(Relaxed) == rip) else {
        return String::new();
    };
    let Some((lo, hi)) = super::range() else {
        return String::new();
    };
    let (mut read, mut unread, mut tables) = (0, 0, BTreeMap::<String, u32>::new());
    for slot in &SITE_RECENT[i] {
        let at = slot.load(Relaxed);
        if at == 0 {
            continue;
        }
        let page = at & !(PAGE - 1);
        for view in crate::inplace::pages_of(page).into_iter().filter(|a| (lo..hi).contains(a)) {
            let x = view + (at - page);
            match super::mirror::card_reads(x, x + 8) {
                Some(true) => read += 1,
                Some(false) => unread += 1,
                None => {}
            }
        }
        let mut first = [0u8; 8];
        if at >= 16 && crate::host::read_into((at - 16) as *const u8, &mut first) {
            let word = u64::from_le_bytes(first);
            let name = crate::copycount::code_at(word);
            *tables.entry(if name.contains('+') { name } else { "not in an image".into() }).or_default() += 1;
        }
    }
    let tables: Vec<String> = tables.into_iter().map(|(name, n)| format!("{name} x{n}")).collect();
    format!("; card reads R {read} r {unread}; 16 below: [{}]", tables.join(", "))
}

/// Bytes [`copy_in`] copied, by the code that told of the write.
static BY: Mutex<BTreeMap<(&'static str, u32), u64>> = Mutex::new(BTreeMap::new());

/// The title gave back a section: its pages' homes are given out again. (The
/// mirror's tiles that show them are mapped anew when the title shows other
/// pages there; until then they read what the homes' next pages hold, as
/// unmapped title memory reads nothing the title may rely on.) With homes
/// given back (`super::evict`) they are held first, their tiles mapped to
/// nothing at the next submission, and free once the card is done with them.
pub(crate) fn section_gone(section: usize) {
    if !asked() {
        return;
    }
    if let Some(set) = IN_PLACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.retain(|k| k.0 != section);
    }
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<(usize, u64)> = homes.of.keys().filter(|k| k.0 == section).copied().collect();
    let now = super::evict::now();
    for key in gone {
        if let Some(home) = homes.of.remove(&key) {
            homes.back.remove(&index(home.heap, home.page));
            super::mirror::life_gone(index(home.heap, home.page), 2, &[]);
            super::hooks::home_gone(index(home.heap, home.page));
            if super::evict::on() {
                homes.held.push((index(home.heap, home.page), 0, now));
                super::evict::counted(super::evict::GONE, 1);
            } else {
                homes.free(home.heap, home.page);
            }
            COUNTS[GIVEN_BACK].fetch_add(1, Relaxed);
        }
    }
    if super::evict::on() {
        homes.evicted.retain(|k, _| k.0 != section);
        homes.drained.retain(|k, _| k.0 != section);
    }
}

/// The card writes `[at, at + len)` of the arena (declared shader writes,
/// its copies, `super::mirror`'s `card_writes`): with homes given back
/// (`super::evict`) the homes of those pages are never given back, title
/// memory not having what the card writes there.
pub(crate) fn pin(at: usize, len: usize) {
    if !super::evict::on() || len == 0 {
        return;
    }
    let Some((lo, hi)) = super::range() else {
        return;
    };
    let (at, end) = (at.max(lo), at.saturating_add(len).min(hi));
    if at >= end {
        return;
    }
    let len = end - at;
    let keys: Vec<(usize, u64)> = pieces(at, len).into_iter().filter_map(|(page, ..)| crate::inplace::page_at(page)).collect();
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    for key in keys {
        if let Some(home) = homes.of.get_mut(&key)
            && !home.pinned
        {
            home.pinned = true;
            let heap = home.heap;
            super::evict::counted(super::evict::PINNED, 1);
            if pinned_heaps_on() {
                let set_apart = homes.heaps.get(heap as usize).and_then(Option::as_ref).is_some_and(|h| h.pinned);
                HEAPS[if set_apart { H_PIN_SET_APART } else { H_PIN_ORDINARY }].fetch_add(1, Relaxed);
            }
        }
    }
}

/// Of the mappings `(heap, page)` about to go to the queue, the numbers of
/// the homes that are still a page's (`None`: given back meanwhile, its
/// section gone; its tile is to be mapped to nothing instead).
pub(super) fn live_numbers(mappings: &[(usize, u32)]) -> Vec<Option<u32>> {
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    mappings
        .iter()
        .map(|&(raw, page)| {
            let h = homes.heaps.iter().position(|h| h.as_ref().is_some_and(|h| h.heap.as_raw() as usize == raw))? as u32;
            let n = index(h, page);
            homes.back.contains_key(&n).then_some(n)
        })
        .collect()
}

/// Bytes of homes free or held: room the homes have without a new heap
/// (`super::evict`'s look at the card's memory).
pub(super) fn spare_bytes() -> u64 {
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let free: usize = homes.heaps.iter().flatten().map(|h| h.free.len()).sum();
    ((free + homes.held.len()) * PAGE) as u64
}

/// Held homes the card is done with are free (their tiles were mapped to
/// nothing in front of a submission the host fence has passed since, and
/// two frames went by); a heap all of whose homes are free is released.
pub(super) fn free_held() {
    let Some(host) = crate::host::host() else {
        return;
    };
    let now = super::evict::now();
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    if homes.held.is_empty() {
        return;
    }
    let pages = heap_pages();
    let held = std::mem::take(&mut homes.held);
    let mut freed = false;
    for (n, fence, at) in held {
        if fence != 0 && host.fence_reached(fence + 1) && now.wrapping_sub(at) >= 2 {
            homes.free(n / pages, n % pages);
            freed = true;
        } else {
            homes.held.push((n, fence, at));
        }
    }
    if !freed {
        return;
    }
    for slot in &mut homes.heaps {
        if slot.as_ref().is_some_and(|h| h.live == 0 && h.bumped != 0) {
            *slot = None;
            super::evict::counted(super::evict::RELEASED, 1);
            HEAPS[H_RELEASED].fetch_add(1, Relaxed);
        }
    }
}

/// `super::evict`'s look: up to `want` homes not used for `frames` frames
/// are given back (pinned ones never), those of the heaps with the fewest
/// homes in use first, then the longest unused. Their tiles are taken out
/// of the mirror's and their last use looked at once more (a buffer, view or
/// refresh over them since keeps them: `super::mirror`'s `touch` and
/// `uncommit`); the homes are held. Then every held home not yet unmapped
/// (these, and those whose section went) has its tiles named, to be mapped
/// to nothing in front of this submission, and is held until the host
/// fence passes `fence`, its value signalled last (and one more).
///
/// `drain` ([`drain_on`], the card short at this look): the homes of heaps
/// being drained, at most that many, are given back first, the same way
/// ([`drain_pick`]), and count toward `want`; those the card used lately are
/// moved ([`GivenBack`]'s `again`).
pub(super) fn give_back(want: usize, frames: u32, fence: u64, unbound: u32, drain: usize) -> GivenBack {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let mut again = Vec::new();
    if want == 0 && unbound == 0 && drain == 0 && homes.held.iter().all(|h| h.1 != 0) {
        return GivenBack { nulls: Vec::new(), again };
    }
    let started = std::time::Instant::now();
    let now = super::evict::now();
    let mut tiles = super::mirror::tiles_by_home();
    if want != 0 || unbound != 0 || drain != 0 {
        let cutoff = now.saturating_sub(frames);
        // `(heap, last use, page, the cutoff it is judged by, why: BUDGET,
        // UNBOUND or DRAIN)`. The oldest homes first, from the homes
        // journal's order (not every home looked at: `super::mirror`'s
        // `HomesTiles::oldest`).
        let mut idle: Vec<(u32, u32, (usize, u64), u32, u8)> = Vec::new();
        let mut draining = std::collections::HashSet::new();
        if drain != 0 {
            idle = drain_pick(&mut homes, &tiles, drain, now);
            draining = idle.iter().map(|i| i.2).collect();
        }
        let want = want.saturating_sub(idle.len());
        if want != 0 {
            let of_home = |n: u32, used: u32| {
                let key = homes.back.get(&n)?;
                let h = homes.of.get(key)?;
                (!h.pinned).then_some(used.max(h.touched))
            };
            let most = want.saturating_mul(4).max(1024);
            let mut looked = 0;
            for (n, at) in tiles.oldest(want, cutoff, most, of_home) {
                if let Some(&key) = homes.back.get(&n)
                    && !draining.contains(&key)
                {
                    idle.push((n / heap_pages(), at, key, cutoff, BUDGET));
                    looked += 1;
                }
            }
            super::evict::counted(super::evict::LOOK_LOOKED, looked);
        }
        let picked = std::time::Instant::now();
        // [`super::evict::unbound_on`]: homes whose tiles no title buffer,
        // view or texture stands over, unused for `unbound` frames, whatever
        // the card's memory.
        let last = |home: &Home| tiles.get(&index(home.heap, home.page)).map_or(home.touched, |t| t.0.max(home.touched));
        if unbound != 0 {
            let ucut = now.saturating_sub(unbound);
            let taken: std::collections::HashSet<(usize, u64)> = idle.iter().map(|i| i.2).collect();
            let free = homes
                .of
                .iter()
                .filter(|(k, h)| {
                    !h.pinned
                        && !taken.contains(*k)
                        && last(h) <= ucut
                        && tiles.get(&index(h.heap, h.page)).is_some_and(|t| t.1.iter().all(|&tile| !super::mirror::bound(tile)))
                })
                .map(|(k, h)| (h.heap, last(h), *k, ucut, UNBOUND))
                .take(super::evict::UNBOUND_MOST)
                .collect::<Vec<_>>();
            super::evict::counted(super::evict::UNBOUND_FOUND, free.len() as u64);
            idle.extend(free);
        }
        super::evict::counted(super::evict::LOOK_UNBOUND_US, picked.elapsed().as_micros() as u64);
        super::evict::counted(super::evict::LOOK_PICK_US, picked.duration_since(started).as_micros() as u64);
        // Out of the mirror's tiles first; then, after them, their uses
        // looked at again (a use in between finds them out and makes them
        // again, or is seen here).
        for (_, _, key, _, _) in &idle {
            let home = homes.of[key];
            if let Some((_, t)) = tiles.get(&index(home.heap, home.page)) {
                super::mirror::uncommit(t);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        for (_, last, key, cut, why) in idle {
            let home = homes.of[&key];
            let n = index(home.heap, home.page);
            let t = tiles.get(&n).map_or(&[][..], |t| t.1);
            let used = super::mirror::used_since(t, cut);
            // A draining heap's home is never kept: one used lately (or
            // found used now) is moved, its tiles given a home again at once,
            // filled from title memory, mapped right after their mapping to
            // nothing and before this submission's lists.
            let moved = why == DRAIN && (used || last > cut) && !t.is_empty();
            if why != DRAIN && (used || (why == UNBOUND && t.iter().any(|&tile| super::mirror::bound(tile)))) {
                super::mirror::recommit(t);
                super::evict::counted(super::evict::KEPT, 1);
                tiles.kept(n);
                continue;
            }
            homes.of.remove(&key);
            homes.back.remove(&n);
            super::mirror::life_gone(n, 1, t);
            super::hooks::home_gone(n);
            homes.held.push((n, 0, now));
            COUNTS[GIVEN_BACK].fetch_add(1, Relaxed);
            if moved {
                again.extend_from_slice(t);
                HEAPS[H_MOVED].fetch_add(1, Relaxed);
                continue;
            }
            homes.evicted.insert(key, now);
            match why {
                UNBOUND => super::evict::counted(super::evict::UNBOUND, 1),
                DRAIN => {
                    homes.drained.insert(key, now);
                    HEAPS[H_DRAINED].fetch_add(1, Relaxed);
                }
                _ => super::evict::counted(super::evict::EVICTED, 1),
            }
        }
        // Pages given back long ago: their misses are no longer counted.
        let old = super::evict::EARLY.saturating_mul(10);
        homes.evicted.retain(|_, at| now.wrapping_sub(*at) < old);
        homes.drained.retain(|_, at| now.wrapping_sub(*at) < old);
    }
    let fence = fence.max(1);
    let mut nulls = Vec::new();
    for held in homes.held.iter_mut().filter(|h| h.1 == 0) {
        if let Some((_, t)) = tiles.get(&held.0) {
            nulls.extend_from_slice(t);
        }
        held.1 = fence;
    }
    GivenBack { nulls, again }
}

/// Why [`give_back`] gives a home back: eviction's budget, unbound
/// (`super::evict::unbound_on`), its heap drained ([`drain_on`]).
const BUDGET: u8 = 0;
const UNBOUND: u8 = 1;
const DRAIN: u8 = 2;

/// [`drain_on`], the card short at this look: heaps to drain are marked
/// (those draining already first, then the emptiest under
/// [`drain_fill`] percent full that hold no pinned home and are not set apart
/// for pinned ones, as long as their homes come to at most `most` and fit in
/// the room the other ordinary heaps have, so that none is made for them),
/// and all their homes (none is pinned) are given for [`give_back`] (as its
/// list: heap, last use, page, the cutoff of [`drain_frames`] frames, why).
/// Those used since the cutoff are moved there, the others given back. A
/// heap draining that now holds a pinned home, or has drained for
/// [`DRAIN_GIVE_UP`] frames, is drained no more. One heap not draining is
/// always left, so that a home has somewhere to go.
fn drain_pick(homes: &mut Homes, tiles: &super::mirror::HomesTiles, most: usize, now: u32) -> Vec<(u32, u32, (usize, u64), u32, u8)> {
    let n = homes.heaps.len();
    let mut of_heap: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    let mut pinned = vec![false; n];
    for (key, home) in &homes.of {
        if let Some(list) = of_heap.get_mut(home.heap as usize) {
            list.push(*key);
            pinned[home.heap as usize] |= home.pinned;
        }
    }
    for (i, slot) in homes.heaps.iter_mut().enumerate() {
        if let Some(h) = slot
            && h.draining
            && (pinned[i] || now.wrapping_sub(h.drain_since) > DRAIN_GIVE_UP)
        {
            h.draining = false;
            HEAPS[H_DRAIN_GAVE_UP].fetch_add(1, Relaxed);
        }
    }
    let pages = heap_pages() as usize;
    let ordinary = homes.heaps.iter().flatten().filter(|h| !h.pinned).count();
    let mut draining = homes.heaps.iter().flatten().filter(|h| !h.pinned && h.draining).count();
    // (Draining first, then by homes in use.)
    let mut candidates: Vec<(bool, u32, usize)> = homes
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| {
            let h = slot.as_ref()?;
            (!h.pinned && !pinned[i] && h.bumped != 0 && (h.draining || (h.live as usize) * 100 < pages * drain_fill())).then_some((!h.draining, h.live, i))
        })
        .collect();
    candidates.sort_unstable();
    // Homes the ordinary heaps not draining can still give out.
    let room_of = |h: &Heap| h.free.len() + (pages - h.bumped as usize);
    let mut room: usize = homes.heaps.iter().flatten().filter(|h| !h.pinned && !h.draining).map(room_of).sum();
    let cut = now.saturating_sub(drain_frames());
    let mut left = most;
    let mut out = Vec::new();
    for (new, live, i) in candidates {
        let h = homes.heaps[i].as_ref().expect("a candidate stands");
        // Its own room is no longer to be had once it drains.
        let own = if new { room_of(h) } else { 0 };
        let moving = of_heap[i].len();
        if live as usize > left || moving > room.saturating_sub(own) {
            continue;
        }
        if new && draining + 1 >= ordinary {
            break;
        }
        left -= live as usize;
        room = room.saturating_sub(own) - moving;
        let h = homes.heaps[i].as_mut().expect("a candidate stands");
        if new {
            h.draining = true;
            h.drain_since = now;
            draining += 1;
            HEAPS[H_DRAINING].fetch_add(1, Relaxed);
        }
        for key in &of_heap[i] {
            let home = homes.of[key];
            let last = tiles.get(&index(home.heap, home.page)).map_or(home.touched, |t| t.0.max(home.touched));
            if !home.pinned {
                out.push((i as u32, last, *key, cut, DRAIN));
            }
        }
    }
    out
}

/// [`give_back`]'s answer: the tiles to map to nothing now, and of them
/// those to be given a home again at once, after them (homes of a draining
/// heap the card used lately, moved: [`drain_on`]).
pub(super) struct GivenBack {
    pub(super) nulls: Vec<u32>,
    pub(super) again: Vec<u32>,
}

/// [`drain_on`]: the card is no longer short, so no heap is drained; their
/// free homes are given out again.
pub(super) fn drain_stop() {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    for h in homes.heaps.iter_mut().flatten() {
        h.draining = false;
    }
}

/// `super::evict`'s [`super::evict::unshown_on`]: of homes `numbers`, which
/// no tile of the mirror has shown for `frames` frames (the homes journal),
/// those still no page's but a home, not pinned, not shown again and not
/// touched in those frames are given back: held until the host fence passes
/// `fence` (its value signalled last; no tile is to be mapped to nothing,
/// none shows them). Returns the homes touched lately, to be looked at again.
pub(super) fn give_back_unshown(numbers: &[u32], frames: u32, fence: u64) -> Vec<u32> {
    if numbers.is_empty() {
        return Vec::new();
    }
    let now = super::evict::now();
    let mut kept = Vec::new();
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    for &n in numbers {
        let Some(&key) = homes.back.get(&n) else {
            continue;
        };
        let home = homes.of[&key];
        if home.pinned || super::mirror::shows(n) {
            continue;
        }
        if now.wrapping_sub(home.touched) < frames {
            kept.push(n);
            super::evict::counted(super::evict::UNSHOWN_KEPT, 1);
            continue;
        }
        homes.of.remove(&key);
        homes.back.remove(&n);
        super::mirror::life_gone(n, 0, &[]);
        super::hooks::home_gone(n);
        homes.held.push((n, fence.max(1), now));
        homes.evicted.insert(key, now);
        COUNTS[GIVEN_BACK].fetch_add(1, Relaxed);
        super::evict::counted(super::evict::UNSHOWN, 1);
    }
    kept
}

/// The homes' state for `super::evict`'s line: homes, heaps, free, held,
/// pinned.
pub(super) fn evict_state() -> String {
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = homes.heaps.iter().flatten().count();
    let free: usize = homes.heaps.iter().flatten().map(|h| h.free.len()).sum();
    let pinned = homes.of.values().filter(|h| h.pinned).count();
    format!(
        "{} homes ({} MB) in {heaps} heaps of {} MB ({} MB), {free} free, {} held, {pinned} pinned",
        homes.of.len(),
        (homes.of.len() * PAGE) >> 20,
        heap_bytes() >> 20,
        (heaps as u64 * heap_bytes()) >> 20,
        homes.held.len()
    )
}

fn make_heap() -> Option<Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_bytes(),
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: a valid description; the out pointer is ours.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = heap.filter(|_| made.is_ok()) else {
        tracing::warn!(error = ?made.err(), "pages on the card: no GPU upload heap for homes");
        return None;
    };
    // The card's only copy of what the card writes there: kept as any
    // memory the card reads.
    // (`VICTORY_RESIDENCY_LADDER=1`: high. The CPU has it mapped, and a
    // mapped heap the system moves stalls the process.)
    let priority = if crate::host::residency_ladder() { D3D12_RESIDENCY_PRIORITY_HIGH } else { D3D12_RESIDENCY_PRIORITY_NORMAL };
    crate::cardpool::set_priority(&host.device, &heap, priority);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer over the whole heap; the out pointer is ours.
    let placed = unsafe {
        host.device.CreatePlacedResource(&heap, 0, &crate::cardpool::buffer_desc(heap_bytes()), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
    };
    let Some(buffer) = buffer.filter(|_| placed.is_ok()) else {
        tracing::warn!(error = ?placed.err(), "pages on the card: no buffer over a heap of homes");
        return None;
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: our buffer, mapped whole for the process's life.
    if let Err(e) = unsafe { buffer.Map(0, None, Some(&mut at)) } {
        tracing::warn!(%e, "pages on the card: a heap of homes could not be mapped for the CPU");
        return None;
    }
    tracing::info!(at = format_args!("{:#x}", at as usize), mb = heap_bytes() >> 20, "pages on the card: a heap of homes made");
    HEAPS[H_MADE].fetch_add(1, Relaxed);
    Some(Heap { heap, _buffer: buffer, cpu: at as usize, bumped: 0, free: Vec::new(), live: 0, pinned: false, draining: false, drain_since: 0 })
}

/// A texture's fingerprint (`crate::texture::fingerprint`) in the arena with
/// its pages at home on the card: the count of write notices over
/// `[at, at + len)` (`crate::cardpool::card_generation`), so the check
/// reads nothing of title memory. Every change there is told: the title's
/// code never writes the arena (its no-access probe, 2026-12-02), and every
/// writer of ours and every remap raises the count (`super::wrote_by`).
/// `None` outside the arena, or with the pages not on the card.
pub(crate) fn noticed_print(at: u64, len: u64) -> Option<u64> {
    if !super::mirror::pages() {
        return None;
    }
    let (lo, hi) = super::range()?;
    if (at as usize) < lo || (at as usize).saturating_add(len as usize) > hi {
        return None;
    }
    NOTICED_PRINTS.fetch_add(1, Relaxed);
    Some(crate::cardpool::card_generation(at, len).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
}

/// Whether `[at, at + len)` is all shown by views of physical pages, from
/// the runtime's books (`crate::inplace`), in the arena with its pages at
/// home on the card: what `crate::texture`'s `committed` asks there, with
/// no question to Windows about the pages and no touch of them. In the arena
/// every page the title sees is a view the runtime mapped and told of
/// (`title_memory_view`, unmapped by `title_memory_remapped`). `None`
/// outside the arena, or with the pages not on the card.
pub(crate) fn shown_in_arena(at: usize, len: usize) -> Option<bool> {
    if !super::mirror::pages() {
        return None;
    }
    let (lo, hi) = super::range()?;
    if at < lo || at.saturating_add(len) > hi {
        return None;
    }
    SHOWN_ASKED.fetch_add(1, Relaxed);
    let len = len.max(1);
    Some(crate::inplace::shown_bytes(at, len).is_some_and(|there| there >= len as u64))
}

/// [`shown_in_arena`]'s answers, since the last line.
static SHOWN_ASKED: AtomicU64 = AtomicU64::new(0);

/// [`noticed_print`]s given, since the last line.
static NOTICED_PRINTS: AtomicU64 = AtomicU64::new(0);

/// Why an arena texture is detiled from title memory with the pages at home
/// on the card (`crate::texture`'s `ram_why`, from 1).
pub(crate) const RAM_WHY: [&str; 5] = [
    "the card writes it",
    "not from mip 0",
    "mirror textures off (VICTORY_ARENA_MIRROR_TEXTURES)",
    "refused by the mirror",
    "no detile on the card for its layout",
];

/// [`RAM_WHY`]'s detilings from title memory and their bytes.
static FROM_RAM: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];

/// An arena texture was detiled from `bytes` of title memory, for `why`
/// ([`RAM_WHY`], from 1).
pub(crate) fn texture_from_ram(why: u8, bytes: usize) {
    if let Some(n) = FROM_RAM.get(why as usize - 1) {
        n[0].fetch_add(1, Relaxed);
        n[1].fetch_add(bytes as u64, Relaxed);
    }
}

/// [`texture_from_ram`] a frame, by why.
fn ram_line(frames: f64) -> String {
    let parts: Vec<String> = FROM_RAM
        .iter()
        .zip(RAM_WHY)
        .filter_map(|(n, why)| {
            let [count, bytes] = [n[0].swap(0, Relaxed), n[1].swap(0, Relaxed)];
            (count != 0).then(|| {
                format!("{why} {:.1} ({:.2} MB)", count as f64 / frames.max(1.0), bytes as f64 / 1e6 / frames.max(1.0))
            })
        })
        .collect();
    format!(
        "; arena textures detiled from title memory a frame: [{}]; texture fingerprints from write notices, not title memory, a frame: {:.1}; mapped checks from the runtime's books, not Windows, a frame: {:.1}",
        parts.join(", "),
        NOTICED_PRINTS.swap(0, Relaxed) as f64 / frames.max(1.0),
        SHOWN_ASKED.swap(0, Relaxed) as f64 / frames.max(1.0)
    )
}

/// The busiest tellers of [`copy_in`]'s bytes, MB a frame.
fn by_line(frames: f64) -> String {
    let mut all: Vec<((&str, u32), u64)> = std::mem::take(&mut *BY.lock().unwrap_or_else(|e| e.into_inner())).into_iter().collect();
    all.sort_by_key(|e| std::cmp::Reverse(e.1));
    let parts: Vec<String> =
        all.iter().take(6).map(|((file, line), n)| format!("{file}:{line} {:.2}", *n as f64 / 1e6 / frames.max(1.0))).collect();
    format!("; copied in by: [{}]", parts.join(", "))
}

/// The line for the mirror's frame line: homes now and their MB; per frame,
/// made, given back, remaps served by a tile mapping, DirectStorage's MB
/// copied in, MB filled from title memory, refused.
pub(crate) fn line(frames: f64) -> String {
    // (Before the homes' lock is taken below: it takes it.)
    if direct_check() != 0 {
        recheck();
    }
    static BEFORE: Mutex<[u64; 7]> = Mutex::new([0; 7]);
    let now: [u64; 7] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let d: [f64; 7] = std::array::from_fn(|i| (now[i] - before[i]) as f64 / frames.max(1.0));
    *before = now;
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let checked = if check() != 0 {
        let [same, differ, bytes] = std::array::from_fn(|i| CHECKED[i].swap(0, Relaxed));
        format!(
            "; checked (VICTORY_PAGES_CHECK) a frame: {:.1} pages the same as title memory, {:.1} differing ({:.0} bytes each){}",
            same as f64 / frames.max(1.0),
            differ as f64 / frames.max(1.0),
            bytes as f64 / differ.max(1) as f64,
            if check() == 2 { ", filled again" } else { "" }
        )
    } else {
        String::new()
    };
    format!(
        "; pages on the card (VICTORY_PAGES_ON_CARD): {} homes ({} MB in {} heaps); a frame {:.1} made, {:.1} given back, {:.1} remaps as tile mappings, {:.2} MB from DirectStorage, {:.2} MB filled from title memory, {:.2} MB of other writers' notices copied in, {:.1} refused",
        homes.of.len(),
        (homes.of.len() * PAGE) >> 20,
        homes.heaps.iter().flatten().count(),
        d[MADE],
        d[GIVEN_BACK],
        d[REMAPS],
        d[WRITTEN_BYTES] / 1e6,
        d[FILLED_BYTES] / 1e6,
        d[COPIED_BYTES] / 1e6,
        d[REFUSED],
    ) + &census(&homes) + &checked + &in_place_line(frames, &homes) + &by_line(frames) + &crate::bink_planes::line(frames) + &ds_line(frames) + &ds_homes_line(frames) + &sites_line(frames) + &ram_line(frames)
}

/// `VICTORY_ARENA_ALIAS_IN_PLACE=1` (with `VICTORY_PAGES_ON_CARD=1`; off by
/// default): a physical page the title shows both in the arena and at
/// another address (an alias: its CPU placeholder at 0x100000000 in the runs
/// of 2026-12-03) is read in place, decided when the second view is mapped
/// ([`page_shown`], from `crate::inplace`'s `title_memory_view`). A buffer or
/// view over the arena whose pages are all such pages, and one run of one
/// section, is placed over our own view of that run
/// (`crate::inplace::place_view_run`): the card reads the title's bytes
/// where they are, so the title's stores through its other view need no
/// finding and nothing is copied. Such a range takes no tile of the mirror
/// and so no home, and the arena's blocks over such pages are no longer
/// covered by guards nor noted due (`crate::watch`'s `arena_cover`).
///
/// Why: the title writes these pages through its other view (~440 guard
/// faults a frame, 25-42 MB of pages, run writer-use 2026-12-03, both views
/// mapped more than 10 s before), and the homes never had those stores.
///
/// What stays on the homes: textures over such pages (tiled layouts the
/// card detiles from the mirror; a heap opened on title memory takes only
/// row-major textures with one level), and buffers or views whose pages are
/// not all in place or not one run of one section (no tile mapping may point
/// into an opened heap: it removes the device).
pub(crate) fn alias_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked() && (std::env::var_os("VICTORY_ARENA_ALIAS_IN_PLACE").is_some_and(|v| v == "1") || written_in_place());
        if on {
            tracing::info!("pages on the card: arena pages the title also shows elsewhere are read in place (VICTORY_ARENA_ALIAS_IN_PLACE=1)");
        }
        on
    })
}

/// `VICTORY_ARENA_WRITTEN_IN_PLACE=1` (with `VICTORY_PAGES_ON_CARD=1`; off
/// by default): [`alias_in_place`] keyed on the title's writes, not on its
/// mappings. A physical page goes in place when the title first writes it
/// through a view outside the arena ([`note_written`], from the guards'
/// fault), not when a second view is mapped: nearly every arena page has
/// one (the title's own view of its whole memory, 3.3 GB of pages marked
/// in place in the runs of 2026-12-03 to 05), while the pages it writes so
/// are some 90 MB in any 60 frames (`VICTORY_ARENA_PAGE_CENSUS`, spin,
/// 2026-12-05).
///
/// The guards leave a block over such a page alone ([`block_in_place`]) only
/// once nothing of ours reads it from its home:
/// - not before [`GRACE`] frames after it went in place, so that what was
///   placed over its home before is let go of and asked anew
///   (`crate::shadow::in_place_let_go`) and the lists and heap slots that
///   held it are done with it;
/// - never while a texture or a range not placed in place reads it from the
///   mirror ([`held_by_mirror`]); one that comes later makes it guarded and
///   due again (its home is behind).
pub(crate) fn written_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked() && std::env::var_os("VICTORY_ARENA_WRITTEN_IN_PLACE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("pages on the card: arena pages the title writes through another view are read in place from then on (VICTORY_ARENA_WRITTEN_IN_PLACE=1)");
        }
        on
    })
}

/// Frames a block over a page newly in place stays guarded ([`written_in_place`]).
const GRACE: u64 = 60;

/// Title addresses written through a view outside the arena, noted by the
/// guards' fault handler (no lock there), taken at the arena's sweep.
const WRITTEN_RING: usize = 8192;
static WRITTEN_AT: [AtomicUsize; WRITTEN_RING] = [const { AtomicUsize::new(0) }; WRITTEN_RING];
static WRITTEN_NEXT: AtomicUsize = AtomicUsize::new(0);

/// The arena's blocks left alone by the guards ([`written_in_place`]), and
/// those a texture or a range not in place reads from the mirror.
static FREE_BITS: [AtomicU64; IN_PLACE_WORDS] = [const { AtomicU64::new(0) }; IN_PLACE_WORDS];
static HELD_BITS: [AtomicU64; IN_PLACE_WORDS] = [const { AtomicU64::new(0) }; IN_PLACE_WORDS];
/// Arena blocks gone in place, with the frame they did, waiting for [`GRACE`].
static GRACE_LIST: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
/// Counters: pages gone in place, blocks freed, blocks held back by the
/// mirror, blocks made guarded again, notes dropped (the ring full).
static WRITTEN_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const W_PAGES: usize = 0;
const W_FREED: usize = 1;
const W_HELD: usize = 2;
const W_AGAIN: usize = 3;
const W_DROPPED: usize = 4;

/// The guards' fault handler: the title wrote `at`, a view outside the arena
/// of an arena page ([`written_in_place`]). No lock, no allocation.
#[inline]
pub(crate) fn note_written(at: usize) {
    if !written_in_place() {
        return;
    }
    let i = WRITTEN_NEXT.fetch_add(1, Relaxed);
    if i < WRITTEN_RING {
        WRITTEN_AT[i].store(at | 1, Relaxed);
    } else {
        WRITTEN_COUNTS[W_DROPPED].fetch_add(1, Relaxed);
    }
}

fn frame_now() -> u64 {
    crate::host::moment() >> 32
}

/// At the arena's sweep (the submitting thread): the pages written since go
/// in place, and blocks past their grace are left to the title.
pub(crate) fn written_tick() {
    if !written_in_place() {
        return;
    }
    let n = WRITTEN_NEXT.swap(0, Relaxed).min(WRITTEN_RING);
    let mut pages: Vec<usize> = Vec::new();
    for slot in &WRITTEN_AT[..n] {
        let at = slot.swap(0, Relaxed);
        if at != 0 {
            pages.push((at & !1) & !(PAGE - 1));
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let frame = frame_now();
    let Some((lo, hi)) = super::range() else {
        return;
    };
    let mut newly: Vec<usize> = Vec::new();
    for page in pages {
        let Some((section, offset)) = crate::inplace::page_at(page) else {
            continue;
        };
        {
            let mut set = IN_PLACE.lock().unwrap_or_else(|e| e.into_inner());
            if !set.get_or_insert_with(std::collections::HashSet::new).insert((section, offset)) {
                continue;
            }
        }
        WRITTEN_COUNTS[W_PAGES].fetch_add(1, Relaxed);
        for a in crate::inplace::pages_of(page).into_iter().filter(|a| (lo..hi).contains(a)) {
            if let Some((w, m)) = in_place_bit(a) {
                IN_PLACE_BITS[w].fetch_or(m, Relaxed);
                newly.push(a);
            }
        }
    }
    for &a in &newly {
        // What was placed over its home before: asked anew, now in place.
        crate::shadow::in_place_let_go(a as u64, PAGE as u64);
    }
    let mut list = GRACE_LIST.lock().unwrap_or_else(|e| e.into_inner());
    list.extend(newly.into_iter().map(|a| (a, frame)));
    list.retain(|&(a, since)| {
        if frame.saturating_sub(since) < GRACE {
            return true;
        }
        let Some((w, m)) = in_place_bit(a) else {
            return false;
        };
        if IN_PLACE_BITS[w].load(Relaxed) & m == 0 {
            return false;
        }
        if HELD_BITS[w].load(Relaxed) & m != 0 {
            WRITTEN_COUNTS[W_HELD].fetch_add(1, Relaxed);
            return false;
        }
        FREE_BITS[w].fetch_or(m, Relaxed);
        WRITTEN_COUNTS[W_FREED].fetch_add(1, Relaxed);
        false
    });
}

/// The mirror lends `[start, start + len)` of the arena to a texture or to a
/// range not placed in place ([`written_in_place`]): its blocks stay
/// guarded from now on, and one left to the title so far is guarded and due
/// again (its home missed the title's writes meanwhile).
pub(crate) fn held_by_mirror(start: usize, len: usize) {
    if !written_in_place() || len == 0 {
        return;
    }
    let mut a = start & !(PAGE - 1);
    while a < start.saturating_add(len) {
        if let Some((w, m)) = in_place_bit(a)
            && HELD_BITS[w].fetch_or(m, Relaxed) & m == 0
            && FREE_BITS[w].fetch_and(!m, Relaxed) & m != 0
        {
            WRITTEN_COUNTS[W_AGAIN].fetch_add(1, Relaxed);
            crate::watch::arena_guard_again(a / PAGE);
        }
        a += PAGE;
    }
}

/// A buffer or view over the arena placed on the mirror (`crate::shadow`):
/// with [`written_in_place`], remembered with the copies in place (`remember`)
/// so that a page going in place lets go of it, and, over a page already in
/// place (a range not placed in place), its blocks held by the mirror.
pub(crate) fn placed_on_mirror<T>(shadow: &std::sync::Arc<T>, start: u64, len: u64, remember: fn(&std::sync::Arc<T>)) {
    if !written_in_place() {
        return;
    }
    remember(shadow);
    if range_in_place(start as usize, len as usize).0 {
        held_by_mirror(start as usize, len as usize);
    }
}

/// The physical pages read in place (section, byte offset of the page).
static IN_PLACE: Mutex<Option<std::collections::HashSet<(usize, u64)>>> = Mutex::new(None);
/// The arena's 64 KiB blocks (from its start) that show a page read in
/// place now: one bit each, for the guards' paths and the fault handler (no
/// lock). Up to 32 GiB of arena.
const IN_PLACE_WORDS: usize = (32usize << 30) / PAGE / 64;
static IN_PLACE_BITS: [AtomicU64; IN_PLACE_WORDS] = [const { AtomicU64::new(0) }; IN_PLACE_WORDS];

/// The bit of arena address `at`: (word, mask); `None` outside the arena.
fn in_place_bit(at: usize) -> Option<(usize, u64)> {
    let (lo, hi) = super::range()?;
    if at < lo || at >= hi {
        return None;
    }
    let i = (at - lo) / PAGE;
    (i / 64 < IN_PLACE_WORDS).then(|| (i / 64, 1u64 << (i % 64)))
}

/// Counters for the in-place part of the line: pages marked (since the
/// last line), buffers or views placed in place and their bytes, ranges over
/// such pages left to the mirror (not all pages in place; not one run, or
/// refused by the host), textures over such pages taken on the mirror, and
/// the arena sweep's microseconds (guards and due blocks, at each
/// submission).
static IN_PLACE_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const IP_PAGES: usize = 0;
const IP_PLACED: usize = 1;
const IP_NOT_ALL: usize = 2;
const IP_NOT_RUN: usize = 3;
pub(crate) const IP_TEXTURES: usize = 4;
pub(crate) const IP_SWEEP_US: usize = 5;
const IP_PLACED_BYTES: usize = 6;

pub(crate) fn in_place_counted(what: usize, n: u64) {
    IN_PLACE_COUNTS[what].fetch_add(n, Relaxed);
}

/// The views of physical page `(section, offset)` are `shown` now (one was
/// just mapped; under the views' lock): with [`alias_in_place`], a page
/// shown in the arena and outside it is read in place from now on, and the
/// arena's blocks that show a page read in place are marked.
pub(crate) fn page_shown(section: usize, offset: u64, shown: &[usize]) {
    if !alias_in_place() {
        return;
    }
    let Some((lo, hi)) = super::range() else {
        return;
    };
    let inside = |a: &usize| (lo..hi).contains(a);
    if !shown.iter().any(inside) {
        return;
    }
    let mut set = IN_PLACE.lock().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(std::collections::HashSet::new);
    if written_in_place() {
        // Keyed on writes: a page written before shown at a new address of
        // the arena is in place there too, guarded through its grace.
        if !set.contains(&(section, offset)) {
            return;
        }
        let frame = frame_now();
        let mut list = GRACE_LIST.lock().unwrap_or_else(|e| e.into_inner());
        for &a in shown.iter().filter(|a| inside(a)) {
            if let Some((w, m)) = in_place_bit(a)
                && IN_PLACE_BITS[w].fetch_or(m, Relaxed) & m == 0
            {
                list.push((a, frame));
            }
        }
        return;
    }
    if !set.contains(&(section, offset)) {
        if !shown.iter().any(|a| !inside(a)) {
            return;
        }
        set.insert((section, offset));
        IN_PLACE_COUNTS[IP_PAGES].fetch_add(1, Relaxed);
    }
    for &a in shown.iter().filter(|a| inside(a)) {
        if let Some((w, m)) = in_place_bit(a) {
            IN_PLACE_BITS[w].fetch_or(m, Relaxed);
        }
    }
}

/// The title's view of `[at, at + len)` is gone (it shows other pages
/// there, or none): the arena's blocks there no longer show a page read in
/// place, until a view says so again ([`page_shown`]).
pub(crate) fn arena_views_gone(at: usize, len: usize) {
    if !alias_in_place() {
        return;
    }
    let Some((at, len)) = super::part(at, len) else {
        return;
    };
    let mut a = at & !(PAGE - 1);
    while a < at + len {
        if let Some((w, m)) = in_place_bit(a) {
            IN_PLACE_BITS[w].fetch_and(!m, Relaxed);
            FREE_BITS[w].fetch_and(!m, Relaxed);
        }
        a += PAGE;
    }
}

/// Whether the arena's 64 KiB block `block` (an address / 64 KiB) shows a
/// page read in place. Cheap, no lock: for the guards and the fault handler.
#[inline]
pub(crate) fn block_in_place(block: usize) -> bool {
    // Keyed on writes: left alone by the guards only once free.
    let bits = if written_in_place() { &FREE_BITS } else { &IN_PLACE_BITS };
    alias_in_place() && in_place_bit(block.wrapping_mul(PAGE)).is_some_and(|(w, m)| bits[w].load(Relaxed) & m != 0)
}

/// Whether the arena's block `block` shows a page read in place (for the
/// views made over it; [`block_in_place`] is the guards').
fn block_shows_in_place(block: usize) -> bool {
    alias_in_place() && in_place_bit(block.wrapping_mul(PAGE)).is_some_and(|(w, m)| IN_PLACE_BITS[w].load(Relaxed) & m != 0)
}

/// Of the arena's `[at, at + len)`: whether any page, and whether every
/// page, is read in place.
pub(crate) fn range_in_place(at: usize, len: usize) -> (bool, bool) {
    let (mut any, mut all) = (false, true);
    let mut a = at & !(PAGE - 1);
    while a < at.saturating_add(len.max(1)) {
        let here = block_shows_in_place(a / PAGE);
        any |= here;
        all &= here;
        a += PAGE;
    }
    (any, all)
}

/// A buffer or view over the arena's `[start, start + len)` (`window`: one
/// outside buffers) in place, when every page under it is read in place
/// ([`alias_in_place`]) and it is one run of one section; `None` leaves it
/// to the mirror, as before.
pub(crate) fn in_place(start: u64, len: u64, window: bool) -> Option<crate::inplace::Placed> {
    if !alias_in_place() || len == 0 || !super::mirror::pages() {
        return None;
    }
    let (any, all) = range_in_place(start as usize, len as usize);
    if !any {
        return None;
    }
    if !all {
        IN_PLACE_COUNTS[IP_NOT_ALL].fetch_add(1, Relaxed);
        return None;
    }
    match crate::inplace::place_view_run(start, len, window) {
        Some(placed) => {
            IN_PLACE_COUNTS[IP_PLACED].fetch_add(1, Relaxed);
            IN_PLACE_COUNTS[IP_PLACED_BYTES].fetch_add(len, Relaxed);
            Some(placed)
        }
        None => {
            IN_PLACE_COUNTS[IP_NOT_RUN].fetch_add(1, Relaxed);
            None
        }
    }
}

/// The in-place part of the line ([`alias_in_place`]).
fn in_place_line(frames: f64, homes: &Homes) -> String {
    if !alias_in_place() {
        return String::new();
    }
    let per = |i: usize| IN_PLACE_COUNTS[i].swap(0, Relaxed) as f64 / frames.max(1.0);
    let set = IN_PLACE.lock().unwrap_or_else(|e| e.into_inner());
    let (pages, with_home) = set.as_ref().map_or((0, 0), |s| (s.len(), s.iter().filter(|k| homes.of.contains_key(k)).count()));
    drop(set);
    let shown: u64 = IN_PLACE_BITS.iter().map(|w| u64::from(w.load(Relaxed).count_ones())).sum();
    let written = if written_in_place() {
        let count = |bits: &[AtomicU64; IN_PLACE_WORDS]| bits.iter().map(|w| u64::from(w.load(Relaxed).count_ones())).sum::<u64>();
        let w = |i: usize| WRITTEN_COUNTS[i].swap(0, Relaxed) as f64 / frames.max(1.0);
        format!(
            "; keyed on writes (VICTORY_ARENA_WRITTEN_IN_PLACE): {} blocks left to the title, {} held by the mirror, {} in their grace; a frame {:.1} pages gone in place, {:.1} blocks freed, {:.1} held back, {:.2} guarded again, {:.1} notes dropped",
            count(&FREE_BITS),
            count(&HELD_BITS),
            GRACE_LIST.lock().unwrap_or_else(|e| e.into_inner()).len(),
            w(W_PAGES),
            w(W_FREED),
            w(W_HELD),
            w(W_AGAIN),
            w(W_DROPPED),
        )
    } else {
        String::new()
    };
    format!(
        "; read in place (VICTORY_ARENA_ALIAS_IN_PLACE): {pages} pages ({} MB, {with_home} of them with a home), {shown} arena blocks show them; a frame {:.1} pages marked, {:.1} buffers/views placed in place ({:.2} MB), left to the mirror: {:.1} not all pages in place, {:.1} not one run or refused, {:.1} textures over such pages; arena sweep (guards, due blocks) {:.2} ms",
        (pages * PAGE) >> 20,
        per(IP_PAGES),
        per(IP_PLACED),
        per(IP_PLACED_BYTES) / 1e6,
        per(IP_NOT_ALL),
        per(IP_NOT_RUN),
        per(IP_TEXTURES),
        per(IP_SWEEP_US) / 1e3,
    ) + &written
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain write at an address partway into a page, across pages: each
    /// page's piece starts where the write does in it, and takes the
    /// write's bytes from the right place ([`direct_plain`]).
    #[test]
    fn pieces_of_a_write_across_pages() {
        let base = 0x5_0000_0000usize;
        for (at, len) in [(base + 0x3000, 2 * PAGE + 5), (base, PAGE), (base + PAGE - 1, 2), (base + 0x1234, 0x100)] {
            let pieces = pieces(at, len);
            let mut next = 0;
            for &(page, within, from, bytes) in &pieces {
                assert_eq!(page % PAGE, 0);
                assert!(bytes != 0 && within + bytes <= PAGE);
                assert_eq!(page + within, at + from);
                assert_eq!(from, next);
                next += bytes;
            }
            assert_eq!(next, len);
        }
    }

    /// A tile is told by what was made over it: textures, buffers or views,
    /// both, nothing; ranges' ends are not theirs.
    #[test]
    fn tiles_are_told_by_what_was_made_over_them() {
        let textures: BTreeMap<usize, usize> = [(2, 5), (10, 11)].into_iter().collect();
        let buffers: BTreeMap<usize, usize> = [(4, 8)].into_iter().collect();
        let kinds: Vec<usize> = (0..12)
            .map(|t| {
                let (texture, buffer) = kind_of(t, &textures, &buffers);
                kind(texture, buffer)
            })
            .collect();
        assert_eq!(
            kinds,
            [
                KIND_NONE, KIND_NONE, KIND_TEXTURE, KIND_TEXTURE, KIND_BOTH, KIND_BUFFER, KIND_BUFFER, KIND_BUFFER, KIND_NONE, KIND_NONE,
                KIND_TEXTURE, KIND_NONE
            ]
        );
    }

    /// The check's two parts: bytes differing inside the written range and
    /// outside it are told apart.
    #[test]
    fn differences_inside_and_outside_the_written_bytes() {
        let a = vec![0u8; 64];
        let mut b = a.clone();
        b[3] = 1;
        b[20] = 1;
        b[21] = 1;
        assert_eq!(differ(&a, &b, 16, 32), (2, 1, Some(20), Some(3)));
        assert_eq!(differ(&a, &a, 0, 64), (0, 0, None, None));
    }
}
