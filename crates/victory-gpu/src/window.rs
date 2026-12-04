//! Reservations in a window of addresses (the title's [4 GiB, 2^37), the low
//! 4 GiB), placed at an address our own walk of the window found and never
//! by the system's search of it.
//!
//! The system's search for room under an address ceiling
//! (`VirtualAlloc2` with `MEM_ADDRESS_REQUIREMENTS`) runs in the kernel
//! (`nt!MiSelectUserAddress` -> `MiFindEmptyAddressRange` ->
//! `RtlFindClearBitsEx`) holding the process's address-space lock. In a
//! full, broken-up window it can run without end:
//!
//! - an earlier fork's issue #3765 (also #2737): 27 s for the title's 3.9 GB
//!   placeholder on a second start; `dxgmms2` waited for that lock under its
//!   own, every program's GPU allocations behind it, and the PC needed its
//!   power button. Our own walk for the title's `XMemVirtualAlloc`
//!   (`VICTORY_XMEM_OWN_SEARCH`) came of it, but a request it found no room
//!   for still went to the system's search, as did the spares, `XMemAlloc`'s
//!   large blocks and the upload arenas;
//! - SandBar #6 and a kernel dump of the same hang on 0.3.0 (RTX 4070 Ti,
//!   Windows 11 build 26300, Series X, 2026-12-02): the title's 6.5 GB heap
//!   found 6143 MB in 5 free runs of its window, our walk found no room, the
//!   system refused it at once and the spare was given back. Three seconds
//!   later a 64 KiB request in [4 GiB, 2^37) went to the system's search
//!   and never came back: one thread 13 minutes at 100% in
//!   `RtlFindClearBitsEx`, holding the lock; the title's threads, then the
//!   ones Task Manager ended, waiting for it in `LOCK_ADDRESS_SPACE`. The
//!   game froze, its window could not be closed, and Windows could not
//!   restart.
//!
//! A walk of the regions (`VirtualQuery`, a few thousand at most) holds no
//! lock between its calls, and an address given to the system is not
//! searched for. A window with no room is said as
//! `ERROR_NOT_ENOUGH_MEMORY`, as the system's search says it when it does
//! end. `VICTORY_XMEM_OWN_SEARCH=0`: the system's search, as before.
#![cfg(windows)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{ERROR_NOT_ENOUGH_MEMORY, SetLastError};
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualAlloc2, VirtualFree,
    VirtualQuery,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

/// The title's window: from 4 GiB (below is kept for its 32-bit requests) to
/// 2^37, the reach of the shaders' by-address directory
/// (`victory_shader::emit::MEMORY_PAGES`), as `victory-hle`'s `xmem` gives it.
pub const TITLE: (usize, usize) = (1 << 32, (1 << 37) - 1);

/// The system's allocation granularity, the least alignment of a reservation.
const GRANULARITY: usize = 64 << 10;
/// `MEM_TOP_DOWN`: from the window's top.
const MEM_TOP_DOWN: u32 = 0x10_0000;
/// Tries at a place found free, as another thread (ours, or the driver's,
/// which takes room from the bottom up) may take it between the walk and the
/// call.
const TRIES: usize = 8;

/// Whether reservations in a window are placed by our own walk of it
/// (`VICTORY_XMEM_OWN_SEARCH=0`: the system's search, as before).
///
/// Off by default under Wine (`VICTORY_XMEM_OWN_SEARCH=1`: on there too).
/// The kernel search this avoids (#6, `nt!RtlFindClearBitsEx` holding the
/// address-space lock) is Windows' own, and under Wine the walk fails: the
/// title's 3.9 GB placeholder (`kind=0x42000`) was refused at every start
/// with 79 GB free in the window, and the title stopped two seconds later
/// (Proton Experimental 11, NVIDIA 620.73.04; bisected to #25: `a4f4ee31`
/// starts, `8de89234` does not). Wine's view of what is free misses what
/// Linux libraries map behind its back, so an address the walk finds can be
/// taken; the system's search, as before #25, places it.
///
/// Read once, first from `main`'s early reservations
/// (`reserve_upload_space`, `reserve_title_spare`), before `play` applies
/// `--set` and the settings file: only the process's own environment
/// reaches it.
pub fn own_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_XMEM_OWN_SEARCH").ok();
        match asked.as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => !on_wine(),
        }
    })
}

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain lookups in ntdll, always loaded.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    }
}

/// The first address from `from` at which `size` bytes, `align`ed (64 KiB at
/// least, the allocation granularity), fit inside one free region of
/// `regions` (start, length, free; in address order) and end by `highest`
/// (the window's last address, inclusive). Regions are read only as far as
/// the first that holds it.
pub fn first_fit(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    from: usize,
    highest: usize,
    size: usize,
    align: usize,
) -> Option<usize> {
    let align = align.max(GRANULARITY).next_power_of_two();
    let limit = highest.saturating_add(1);
    regions.into_iter().filter(|&(_, _, free)| free).find_map(|(start, len, _)| {
        let end = start.saturating_add(len).min(limit);
        let at = start.max(from).checked_add(align - 1)? & !(align - 1);
        (at < end && end - at >= size).then_some(at)
    })
}

/// As [`first_fit`], the highest such address instead: from the window's
/// top, as `MEM_TOP_DOWN` asks. Every region is read.
pub fn last_fit(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    from: usize,
    highest: usize,
    size: usize,
    align: usize,
) -> Option<usize> {
    let align = align.max(GRANULARITY).next_power_of_two();
    let limit = highest.saturating_add(1);
    regions
        .into_iter()
        .filter(|&(_, _, free)| free)
        .filter_map(|(start, len, _)| {
            let end = start.saturating_add(len).min(limit);
            let at = end.checked_sub(size)? & !(align - 1);
            (at >= start.max(from)).then_some(at)
        })
        .last()
}

/// This process's regions of addresses from `from` up to `highest`: start,
/// length and whether free, in address order, each asked for as it is read.
pub fn regions(from: usize, highest: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let mut at = from;
    std::iter::from_fn(move || {
        if at > highest {
            return None;
        }
        // SAFETY: plain data, filled by the call.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is an out-parameter of the right size.
        let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        WALK_QUERIES.fetch_add(1, Relaxed);
        let start = info.BaseAddress as usize;
        let next = start.saturating_add(info.RegionSize);
        if n == 0 || info.RegionSize == 0 || next <= at {
            return None;
        }
        at = next;
        Some((start, info.RegionSize, info.State == MEM_FREE))
    })
}

/// Reserves (or reserves and commits, as `kind` says) `size` bytes in
/// [`lowest`, `highest`] at the first place [`first_fit`] finds there, or the
/// last [`last_fit`] finds with `MEM_TOP_DOWN` in `kind`; the address given
/// to the system, so that it searches nothing. Tried again past a place
/// taken in between. Null when nothing fits or every try was refused, with
/// `ERROR_NOT_ENOUGH_MEMORY` as the thread's last error: the system's search
/// is never asked.
pub fn reserve(lowest: usize, highest: usize, size: usize, align: usize, kind: u32, protect: u32) -> *mut c_void {
    // While the window is fenced ([`fence`]) its room is ours: wait for it,
    // unless this thread is the one holding the fence.
    let _open = (FENCED_BY.load(Relaxed) != current_thread()).then(|| FENCE.read().unwrap_or_else(|e| e.into_inner()));
    let step = align.max(GRANULARITY).next_power_of_two();
    let top_down = kind & MEM_TOP_DOWN != 0;
    // (Not a placement bit with an address: the system refuses it there.)
    let kind = kind & !MEM_TOP_DOWN;
    // Not from 0 (the 32-bit window's start): a null address is the system's
    // to choose, anywhere.
    let floor = lowest.max(step);
    let window = (lowest, highest);
    // Bottom up, the walk starts at the lowest address the last walk of this
    // window found free ([`FREE_FROM`]): below it nothing is free, so the
    // first fit is the same.
    let (hint, released) = if top_down { (floor, 0) } else { free_from(window, floor) };
    let (mut from, mut highest) = (hint, highest);
    let mut first_walk = !top_down;
    for _ in 0..TRIES {
        let found = if top_down {
            last_fit(regions(from, highest), from, highest, size, align)
        } else {
            let mut first_free = None;
            let walk = regions(from, highest).inspect(|&(start, _, free)| {
                if free && first_free.is_none() {
                    first_free = Some(start.max(from));
                }
            });
            let found = first_fit(walk, from, highest, size, align);
            if std::mem::take(&mut first_walk) {
                if hint > floor {
                    FREE_FROM_SKIPS.fetch_add(1, Relaxed);
                }
                // Nothing free seen up to the fit: free starts at the fit's
                // end at the least. No fit: as it was (see below).
                if let Some(low) = first_free.or_else(|| found.map(|at| at.saturating_add(size))) {
                    set_free_from(window, low, released);
                }
                if found.is_none() && hint > floor {
                    // Nothing from the hint: the whole window from its floor,
                    // as before, for room a release we did not see made.
                    FREE_FROM_MISSES.fetch_add(1, Relaxed);
                    from = floor;
                    continue;
                }
            }
            found
        };
        let Some(at) = found else { break };
        // SAFETY: a free range of our own addresses, as the walk just found
        // it; the system refuses it if it has been taken since.
        let got = unsafe { VirtualAlloc2(GetCurrentProcess(), at as *const c_void, size, kind, protect, std::ptr::null_mut(), 0) };
        if !got.is_null() {
            return got;
        }
        // On past the place taken: up from it, or down from its end.
        if top_down {
            let Some(below) = (at + size).checked_sub(step + 1) else { break };
            highest = below;
        } else {
            from = at.saturating_add(step);
        }
    }
    // SAFETY: plain call.
    unsafe { SetLastError(ERROR_NOT_ENOUGH_MEMORY) };
    std::ptr::null_mut()
}

/// For each window (`lowest`, `highest`) [`reserve`] walked bottom up: the
/// lowest address its last walk found free. Below it every address is
/// taken, so the next walk starts there and finds the same first fit
/// without reading again, region by region, the reservations below. In the
/// city's loading frames the title's `XMemVirtualAlloc` walked from the
/// window's floor at every call, each region a `VirtualQuery` of 4-16 ms
/// while the address space was busy (151 of the title thread's samples,
/// RTX 3080, 2026-12-04). A release we see ([`released`]) lowers it; one we
/// do not (a library's own) leaves a hole below it unused until then, never
/// a wrong place: the system refuses an address taken.
static FREE_FROM: std::sync::Mutex<Vec<((usize, usize), usize)>> = std::sync::Mutex::new(Vec::new());
/// Releases seen ([`released`]): a walk that began before one does not
/// raise [`FREE_FROM`] past it.
static RELEASES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Walks that started above the window's floor ([`FREE_FROM`]).
pub static FREE_FROM_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `VirtualQuery` calls of [`regions`]' walks.
pub static WALK_QUERIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Walks from [`FREE_FROM`] that found no room, so walked again from the
/// window's floor.
pub static FREE_FROM_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Where [`reserve`]'s walk of `window` starts (`floor` at the least), and
/// the count of releases as it was read.
fn free_from(window: (usize, usize), floor: usize) -> (usize, u64) {
    let hints = FREE_FROM.lock().unwrap_or_else(|e| e.into_inner());
    let released = RELEASES.load(Relaxed);
    let at = hints.iter().find(|(w, _)| *w == window).map_or(floor, |&(_, at)| at.clamp(floor, window.1));
    (at, released)
}

fn set_free_from(window: (usize, usize), at: usize, released: u64) {
    let mut hints = FREE_FROM.lock().unwrap_or_else(|e| e.into_inner());
    if RELEASES.load(Relaxed) != released {
        // Something was released while the walk ran: it may lie below.
        return;
    }
    match hints.iter_mut().find(|(w, _)| *w == window) {
        Some(hint) => hint.1 = at,
        None => hints.push((window, at)),
    }
}

/// Addresses from `at` were given back to the system (a release): every
/// window's [`FREE_FROM`] above it comes down to it.
pub fn released(at: usize) {
    let mut hints = FREE_FROM.lock().unwrap_or_else(|e| e.into_inner());
    RELEASES.fetch_add(1, Relaxed);
    for (_, hint) in hints.iter_mut() {
        *hint = (*hint).min(at);
    }
}

/// Held for writing while a [`Fence`] stands: [`reserve`] waits for it.
static FENCE: RwLock<()> = RwLock::new(());
/// The thread that holds [`FENCE`] (0: none).
static FENCED_BY: AtomicU32 = AtomicU32::new(0);

fn current_thread() -> u32 {
    // SAFETY: plain call.
    unsafe { GetCurrentThreadId() }
}

/// Every free run of the title's window reserved for the moment, so that a
/// library that places its own reservations at fixed addresses or wherever
/// the system finds room (`/HIGHENTROPYVA:NO`: from the bottom up, so in the
/// window) puts them above it. Given back when dropped; meanwhile
/// [`reserve`] on other threads waits.
///
/// Made for DLSS's start (`crate::streamline::device_made`): `slSetD3DDevice`
/// starts NGX, NGX starts CUDA through NVAPI, and CUDA reserves 36 GB at
/// 0xf00000000 and 16 GB at 0x1800000000, 52 of the window's 124 GB (a
/// debugger on `VirtualAlloc2`, RTX 4070 Ti, driver of 2026-11, 2026-12-02).
/// After the title's two 24 GB placeholders and its 6.1 GB heap, its 2.4 GB
/// heap on Series X then found 507 MB at most (#6, #17, the stop at
/// +0x5eb1fcc). `VICTORY_FENCE_DLSS_START=0`: not fenced.
pub struct Fence {
    pieces: Vec<usize>,
    _held: RwLockWriteGuard<'static, ()>,
}

/// Fences [`TITLE`] (see [`Fence`]); `None` when switched off.
pub fn fence_title() -> Option<Fence> {
    if !crate::toggled!("VICTORY_FENCE_DLSS_START") {
        return None;
    }
    let held = FENCE.write().unwrap_or_else(|e| e.into_inner());
    FENCED_BY.store(current_thread(), Relaxed);
    let (lowest, highest) = TITLE;
    let free: Vec<(usize, usize)> = regions(lowest, highest)
        .filter(|&(_, _, free)| free)
        .filter_map(|(start, len, _)| {
            // Whole allocation units only, and inside the window.
            let at = start.max(lowest).checked_add(GRANULARITY - 1)? & !(GRANULARITY - 1);
            let end = start.saturating_add(len).min(highest.saturating_add(1)) & !(GRANULARITY - 1);
            (end > at).then_some((at, end - at))
        })
        .collect();
    let mut pieces = Vec::with_capacity(free.len());
    let mut bytes = 0usize;
    for (at, len) in free {
        // SAFETY: address space only, at a free run the walk just found;
        // refused if it has been taken since.
        let got = unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        if got == at {
            pieces.push(at);
            bytes += len;
        }
    }
    tracing::info!(
        pieces = pieces.len(),
        mb = bytes >> 20,
        "the title's window held, so that CUDA reserves its own room (36 and 16 GB on NVIDIA's drivers of 2026-11) above it (VICTORY_FENCE_DLSS_START=0: not)"
    );
    Some(Fence { pieces, _held: held })
}

/// The bytes free in [`TITLE`].
pub fn title_free() -> usize {
    let (lowest, highest) = TITLE;
    regions(lowest, highest)
        .filter(|r| r.2)
        .map(|(start, len, _)| start.saturating_add(len).min(highest + 1).saturating_sub(start.max(lowest)))
        .sum()
}

impl Drop for Fence {
    fn drop(&mut self) {
        for &at in &self.pieces {
            // SAFETY: our own reservation, nothing in it.
            unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
        }
        if let Some(&lowest) = self.pieces.iter().min() {
            released(lowest);
        }
        FENCED_BY.store(0, Relaxed);
        tracing::info!(free_mb = title_free() >> 20, "the title's window given back");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualFree};

    const PAGE: usize = 64 << 10;
    const M2: usize = 2 << 20;
    /// The title's window, as `victory-hle`'s `xmem` gives it.
    const WINDOW: (usize, usize) = (1 << 32, (1 << 37) - 1);

    fn release(p: *mut c_void) {
        // SAFETY: a reservation of this test's, nothing in it.
        assert!(unsafe { VirtualFree(p, 0, MEM_RELEASE) } != 0);
    }

    /// The first free region that holds the size from an aligned start, in
    /// the window: taken regions and gaps too small are passed over, the
    /// start is aligned up, and nothing past the window's end is used.
    #[test]
    fn our_own_search_takes_the_first_aligned_room_in_the_window() {
        let regions = [
            (0x1_0000_0000, 0x1000_0000, false), // taken
            (0x1_1000_0000, 0x10_0000, true),    // 1 MiB free: too small
            (0x1_1010_0000, 0x1000_0000, false), // taken
            (0x1_2010_0000, 0x4000_0000, true),  // 1 GiB free, not 2 MiB aligned
        ];
        let fit = |from, highest, size, align| first_fit(regions, from, highest, size, align);
        // 64 KiB (or no alignment asked): the second free region, at its start.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, 0), Some(0x1_2010_0000));
        // 2 MiB: its start rounded up.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, M2), Some(0x1_2020_0000));
        // The 1 MiB gap holds 512 KiB.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, PAGE), Some(0x1_1000_0000));
        // Bigger than any free region: nothing.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8000_0000, PAGE), None);
        // A window that ends inside the free region: only what fits before its end.
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x2000_0000 - 1, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x1000_0000 - 1, 0x2000_0000, PAGE), None);
        // Searching on from further in (a retry): past the first place.
        assert_eq!(fit(0x1_2010_0000 + PAGE, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2011_0000));
    }

    /// From the top: the highest aligned place in the last free region that
    /// holds the size, ending by the window's end; a region too small, or
    /// one whose aligned place would start before it or before `from`, is
    /// passed over.
    #[test]
    fn our_own_search_from_the_top_takes_the_last_aligned_room_in_the_window() {
        let regions = [
            (0x1_0000_0000, 0x4000_0000, true),  // 1 GiB free
            (0x1_4000_0000, 0x1000_0000, false), // taken
            (0x1_5000_0000, 0x10_0000, true),    // 1 MiB free
            (0x1_5010_0000, 0x1000_0000, false), // taken
        ];
        let fit = |from, highest, size, align| last_fit(regions, from, highest, size, align);
        // 512 KiB: the end of the 1 MiB gap.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, PAGE), Some(0x1_5008_0000));
        // 2 MiB aligned 512 KiB: rounded down to the gap's 2 MiB-aligned start.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, M2), Some(0x1_5000_0000));
        // 2 MiB aligned 2 MiB: not in the gap, so the top of the 1 GiB region.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, M2, M2), Some(0x1_3fe0_0000));
        // 256 MiB: only the 1 GiB region holds it, at its top.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x1000_0000, PAGE), Some(0x1_3000_0000));
        // A window that ends inside the 1 GiB region: up to its end.
        assert_eq!(fit(0x1_0000_0000, 0x1_1fff_ffff, 0x1000_0000, PAGE), Some(0x1_1000_0000));
        // Bigger than any free region, or not above `from`: nothing.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8000_0000, PAGE), None);
        assert_eq!(fit(0x1_3800_0000, usize::MAX, 0x1000_0000, PAGE), None);
    }

    /// On this process's own addresses: a reservation lands in the window,
    /// aligned, at the first room the walk finds, and one made after it at
    /// that room is placed elsewhere. A window with no room gives null and
    /// says `ERROR_NOT_ENOUGH_MEMORY`, without the system's search.
    #[test]
    fn our_own_search_places_reservations_in_the_window() {
        let (lowest, highest) = WINDOW;
        let take = |size| reserve(lowest, highest, size, M2, MEM_RESERVE, PAGE_NOACCESS);
        let a = take(8 * M2);
        assert!(!a.is_null(), "room in the title's window");
        let at = a as usize;
        assert!(at >= lowest && at + 8 * M2 - 1 <= highest && at.is_multiple_of(M2), "{at:#x}");
        // The walk sees it taken: a window that is only `a` has no room.
        assert_eq!(regions(at, at).next(), Some((at, 8 * M2, false)));
        assert!(reserve(at, at + 8 * M2 - 1, M2, M2, MEM_RESERVE, PAGE_NOACCESS).is_null());
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(ERROR_NOT_ENOUGH_MEMORY as i32));
        let b = take(8 * M2);
        assert!(!b.is_null(), "more room in the title's window");
        assert!(b as usize >= at + 8 * M2 || (b as usize) + 8 * M2 <= at, "{b:p} overlaps {a:p}");
        release(b);
        release(a);
    }

    /// The walk starts at the lowest address the last one found free
    /// ([`FREE_FROM`]), and the first fit stays the first: room released
    /// below it ([`released`]) is taken again before room above.
    #[test]
    fn a_walk_from_the_free_hint_still_takes_the_first_room() {
        // A window of its own: room for four, made free again.
        let room = reserve(WINDOW.0, WINDOW.1, 4 * M2, M2, MEM_RESERVE, PAGE_NOACCESS) as usize;
        assert_ne!(room, 0);
        release(room as *mut c_void);
        let (lowest, highest) = (room, room + 4 * M2 - 1);
        let take = || reserve(lowest, highest, M2, M2, MEM_RESERVE, PAGE_NOACCESS) as usize;
        let (a, b) = (take(), take());
        assert_eq!((a, b), (room, room + M2));
        assert!(free_from((lowest, highest), lowest).0 >= room + M2, "the hint is past `a`");
        release(a as *mut c_void);
        released(a);
        assert_eq!(take(), a, "the room `a` left is found again");
        let c = take();
        assert_eq!(c, room + 2 * M2);
        for at in [a, b, c] {
            release(at as *mut c_void);
        }
    }

    /// While fenced, nothing is free in the window and a reservation in it
    /// from this thread (the fence's) is refused; once dropped the room is
    /// back, as it was.
    #[test]
    fn a_fence_holds_the_whole_window_and_gives_it_back() {
        let (lowest, highest) = WINDOW;
        let free = || -> usize { regions(lowest, highest).filter(|r| r.2).map(|(s, l, _)| (s + l).min(highest + 1) - s.max(lowest)).sum() };
        let before = free();
        let fence = fence_title().expect("on by default");
        // Less than an allocation unit may stay free at a run's ends.
        assert!(free() < before / 1000, "{} of {before} bytes still free", free());
        assert!(reserve(lowest, highest, M2, M2, MEM_RESERVE, PAGE_NOACCESS).is_null());
        drop(fence);
        assert!(free() + (64 << 20) >= before, "{} of {before} bytes back", free());
        let p = reserve(lowest, highest, M2, M2, MEM_RESERVE, PAGE_NOACCESS);
        assert!(!p.is_null());
        release(p);
    }

    /// From the top: the reservation lies in the window, above one made from
    /// the bottom, and a full window from the top gives null as well.
    #[test]
    fn our_own_search_places_reservations_from_the_top() {
        let (lowest, highest) = WINDOW;
        let low = reserve(lowest, highest, M2, M2, MEM_RESERVE, PAGE_NOACCESS);
        let high = reserve(lowest, highest, M2, M2, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS);
        assert!(!low.is_null() && !high.is_null());
        let at = high as usize;
        assert!(at >= lowest && at + M2 - 1 <= highest && at.is_multiple_of(M2), "{at:#x}");
        assert!(at > low as usize, "{high:p} not above {low:p}");
        assert!(reserve(at, at + M2 - 1, PAGE, PAGE, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS).is_null());
        release(high);
        release(low);
    }
}
