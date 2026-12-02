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
//!   stays as new as the PC's copy.
//! - What the card writes there stays there: title memory does not have it.
//!   A texture over the same page (detiled from title memory) would not see
//!   it; textures are not on homes (their raw bytes took the card's budget,
//!   `super::mirror`'s `textures`).
//!
//! The homes are given out in heaps of [`HEAP`] bytes, each mapped for the
//! CPU once, as the mirror's ranges ask for them, up to
//! `VICTORY_ARENA_MIRROR_MB`; the pages of a section the title gives back
//! give theirs back ([`section_gone`]).
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// A page of the title's, and a home.
pub(crate) const PAGE: usize = 64 << 10;
/// The homes' heaps: few, so few mappings for the CPU take the title's
/// address window.
const HEAP: u64 = 256 << 20;
const HEAP_PAGES: u32 = (HEAP / PAGE as u64) as u32;

/// Whether the pages are at home on the card (`VICTORY_PAGES_ON_CARD=1`).
pub(crate) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGES_ON_CARD").is_some_and(|v| v == "1"))
}

/// A heap of homes: mapped for the CPU at `cpu`.
struct Heap {
    heap: ID3D12Heap,
    /// Kept mapped for the process's life.
    _buffer: ID3D12Resource,
    cpu: usize,
}

struct Homes {
    heaps: Vec<Heap>,
    /// Homes of the last heap given out.
    used: u32,
    /// Homes given back, to be given out again.
    free: Vec<(u32, u32)>,
    /// A physical page (section, byte offset) and its home (heap, page in it).
    of: BTreeMap<(usize, u64), (u32, u32)>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Homes {}

static HOMES: Mutex<Homes> = Mutex::new(Homes { heaps: Vec::new(), used: 0, free: Vec::new(), of: BTreeMap::new() });

/// Counters for the line: homes made, given back, bytes of DirectStorage
/// copied into homes, tile mappings asked for by remaps, refused (full or no
/// heap).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const MADE: usize = 0;
const GIVEN_BACK: usize = 1;
const WRITTEN_BYTES: usize = 2;
const REMAPS: usize = 3;
const REFUSED: usize = 4;
const FILLED_BYTES: usize = 5;

pub(crate) fn counted(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}
pub(crate) const COUNT_REMAPS: usize = REMAPS;

/// The home of the physical page `(section, offset)`, made now if it has
/// none (its bytes read from title memory at `from`, where the page is shown
/// now): its heap and the page in it. `None`: no room (`most` homes at
/// most), or no heap to be had.
pub(crate) fn home(section: usize, offset: u64, from: usize, most: u64) -> Option<(ID3D12Heap, u32)> {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(h, p)) = homes.of.get(&(section, offset)) {
        return Some((homes.heaps[h as usize].heap.clone(), p));
    }
    if homes.of.len() as u64 >= most {
        COUNTS[REFUSED].fetch_add(1, Relaxed);
        return None;
    }
    let (h, p) = match homes.free.pop() {
        Some(free) => free,
        None => {
            if homes.heaps.is_empty() || homes.used == HEAP_PAGES {
                let Some(heap) = make_heap() else {
                    COUNTS[REFUSED].fetch_add(1, Relaxed);
                    return None;
                };
                homes.heaps.push(heap);
                homes.used = 0;
            }
            let at = (homes.heaps.len() as u32 - 1, homes.used);
            homes.used += 1;
            at
        }
    };
    let heap = &homes.heaps[h as usize];
    let to = heap.cpu + p as usize * PAGE;
    // The page's bytes as the PC has them now. (A page that cannot be read
    // is left as the heap had it: the title has not written it.)
    // SAFETY: a home of ours, mapped for the CPU, a page long.
    let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, PAGE) };
    if crate::host::read_into(from as *const u8, dst) {
        COUNTS[FILLED_BYTES].fetch_add(PAGE as u64, Relaxed);
    }
    let heap = heap.heap.clone();
    homes.of.insert((section, offset), (h, p));
    COUNTS[MADE].fetch_add(1, Relaxed);
    Some((heap, p))
}

/// The heap of any home (for a copy in place over tiles with no page yet).
pub(crate) fn any_heap() -> Option<ID3D12Heap> {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    if homes.heaps.is_empty() {
        let heap = make_heap()?;
        homes.heaps.push(heap);
        homes.used = 0;
    }
    Some(homes.heaps[0].heap.clone())
}

/// DirectStorage wrote `bytes` bytes at `within` of physical page `(section,
/// offset)`, now at `from` in our view of it: copied into its home, if it
/// has one.
pub fn written(section: usize, offset: u64, within: usize, from: *const u8, bytes: usize) {
    if !asked() || bytes == 0 || within + bytes > PAGE {
        return;
    }
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&(h, p)) = homes.of.get(&(section, offset)) else {
        return;
    };
    let to = homes.heaps[h as usize].cpu + p as usize * PAGE + within;
    // SAFETY: `bytes` bytes of the writer's view, read; a home of ours past
    // `within`, inside its page (checked above).
    unsafe { std::ptr::copy_nonoverlapping(from, to as *mut u8, bytes) };
    COUNTS[WRITTEN_BYTES].fetch_add(bytes as u64, Relaxed);
}

/// The title gave back a section: its pages' homes are given out again. (The
/// mirror's tiles that show them are mapped anew when the title shows other
/// pages there; until then they read what the homes' next pages hold, as
/// unmapped title memory reads nothing the title may rely on.)
pub(crate) fn section_gone(section: usize) {
    if !asked() {
        return;
    }
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<(usize, u64)> = homes.of.keys().filter(|k| k.0 == section).copied().collect();
    for key in gone {
        if let Some(home) = homes.of.remove(&key) {
            homes.free.push(home);
            COUNTS[GIVEN_BACK].fetch_add(1, Relaxed);
        }
    }
}

fn make_heap() -> Option<Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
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
    crate::cardpool::set_priority(&host.device, &heap, D3D12_RESIDENCY_PRIORITY_NORMAL);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer over the whole heap; the out pointer is ours.
    let placed = unsafe {
        host.device.CreatePlacedResource(&heap, 0, &crate::cardpool::buffer_desc(HEAP), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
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
    tracing::info!(at = format_args!("{:#x}", at as usize), mb = HEAP >> 20, "pages on the card: a heap of homes made");
    Some(Heap { heap, _buffer: buffer, cpu: at as usize })
}

/// The line for the mirror's frame line: homes now and their MB; per frame,
/// made, given back, remaps served by a tile mapping, DirectStorage's MB
/// copied in, MB filled from title memory, refused.
pub(crate) fn line(frames: f64) -> String {
    static BEFORE: Mutex<[u64; 6]> = Mutex::new([0; 6]);
    let now: [u64; 6] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let d: [f64; 6] = std::array::from_fn(|i| (now[i] - before[i]) as f64 / frames.max(1.0));
    *before = now;
    let homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    format!(
        "; pages on the card (VICTORY_PAGES_ON_CARD): {} homes ({} MB in {} heaps); a frame {:.1} made, {:.1} given back, {:.1} remaps as tile mappings, {:.2} MB from DirectStorage, {:.2} MB filled from title memory, {:.1} refused",
        homes.of.len(),
        (homes.of.len() * PAGE) >> 20,
        homes.heaps.len(),
        d[MADE],
        d[GIVEN_BACK],
        d[REMAPS],
        d[WRITTEN_BYTES] / 1e6,
        d[FILLED_BYTES] / 1e6,
        d[REFUSED],
    )
}
