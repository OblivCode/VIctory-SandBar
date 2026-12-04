//! Hooks that tell `victory-gpu`'s `heapclass` the CPU access the title
//! declares for each placed resource's memory in its heaps 0 and 2
//! (`VICTORY_HEAP_CLASSES`, off by default; why, and what is done with it,
//! is in `victory_gpu::heapclass`).
//!
//! In `game_scarlett_master.exe` 1.0.2.1 every placed buffer and texture of
//! those heaps gets its memory from one function (at +0x2474690, 61 bytes)
//! given the resource's CPU access (0-3), its heap (1 or less:
//! write-combined, heap 2; more: cached, heap 0), the size and the
//! alignment; it rounds a CPU-written one's size up to 128 bytes and jumps
//! to heap 2's allocator (+0x221ad20) or heap 0's (+0x24746d0). The memory
//! goes back through heap 2's free (+0x2472ef0) or heap 0's (+0xbfae70).
//! (The ReVIctory fork, commit ee24708f, found the function and its
//! arguments; it replaces it and the free that calls the two frees with
//! code of its own. Here nothing of the title's is replaced: entry hooks
//! only look, `victory_loader::callhook`.)
//!
//! - The function, where it is about to jump (+0x22 into it, after the
//!   rounding; nothing jumps into the six bytes taken but at their start):
//!   the access, heap and rounded size are kept for this thread.
//! - The two allocators, at their entry: the return is taken, and what they
//!   return is told with the kept access if it came for this size and this
//!   heap (`heapclass::allocated`), else as an allocation of no known class
//!   (`heapclass::allocated_unknown`: their other callers).
//! - The two frees, at their entry: the address (`heapclass::freed`).
//!
//! Each place is checked first: its offset in the image, its length and the
//! BLAKE3-64 of its bytes, as `victory_loader::heap_sites` records its
//! sites (the title's bytes are not in the tree; the six or five bytes an
//! entry hook moves are read from the checked image). If one differs
//! (another build of the title), nothing is hooked and everything stays as
//! before. Frees are hooked first, then the allocators, then the function,
//! so that a hook that cannot be made leaves no allocation known without
//! its free.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_loader::callhook::{self, Regs};
use victory_loader::heap_sites::Site;

/// A place in the title's code: the window checked (offset, length, BLAKE3-64)
/// and the entry hooked in it (offset in the window, bytes moved).
struct Place {
    name: &'static str,
    window: usize,
    len: usize,
    digest: u64,
    hook: usize,
    moved: usize,
}

/// The function that is given the access (`+0x2474690`).
const CLASSED: Place =
    Place { name: "resource memory from heap 0 or 2", window: 0x247_4690, len: 0x3d, digest: 0x4b97_63ec_c772_b046, hook: 0x22, moved: 6 };
/// Heap 2's allocator (`+0x221ad20`): size in rcx, alignment in rdx.
const ALLOC_WC: Place = Place { name: "heap 2 allocation", window: 0x221_ad20, len: 0x29, digest: 0x08ba_91d1_0952_6902, hook: 0, moved: 6 };
/// Heap 0's allocator (`+0x24746d0`).
const ALLOC_CACHED: Place =
    Place { name: "heap 0 allocation", window: 0x247_46d0, len: 0x29, digest: 0x6841_91d2_3719_2758, hook: 0, moved: 6 };
/// Heap 2's free (`+0x2472ef0`): the address in rcx.
const FREE_WC: Place = Place { name: "heap 2 free", window: 0x247_2ef0, len: 0x21, digest: 0xbd45_8d75_4314_65a9, hook: 0, moved: 5 };
/// Heap 0's free (`+0xbfae70`).
const FREE_CACHED: Place = Place { name: "heap 0 free", window: 0x0bf_ae70, len: 0x21, digest: 0xe576_0945_9ff9_d0cb, hook: 0, moved: 5 };

/// In the order they are hooked.
const PLACES: [&Place; 5] = [&FREE_WC, &FREE_CACHED, &ALLOC_WC, &ALLOC_CACHED, &CLASSED];

/// No class came with an allocation.
const UNKNOWN: u8 = 0xff;

/// The stub the allocators return to ([`callhook::after_stub`]).
static AFTER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// What the classed function was given, until the allocator it jumps
    /// to takes it: (access, heap, rounded size).
    static GIVEN: Cell<Option<(u8, u8, u64)>> = const { Cell::new(None) };
    /// Allocator calls whose return was taken, innermost last: (return
    /// address, size, access or [`UNKNOWN`], heap), and how many.
    static TAKEN: Cell<([(u64, u64, u8, u8); 4], usize)> = const { Cell::new(([(0, 0, 0, 0); 4], 0)) };
}

/// Installs the hooks if `VICTORY_HEAP_CLASSES` asks for them.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread
/// runs yet.
pub unsafe fn install(base: usize, size: usize) {
    if !victory_gpu::heapclass::on() {
        return;
    }
    // SAFETY: the caller's mapped image.
    let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
    for place in PLACES {
        if let Err(why) = check(image, place) {
            tracing::warn!(place = place.name, at = format_args!("{:#x}", place.window), why, "heap classes: the title's code is not as recorded");
            victory_gpu::heapclass::hooked(false);
            return;
        }
    }
    match callhook::after_stub(allocator_returned) {
        Ok(stub) => AFTER.store(stub, Ordering::Relaxed),
        Err(e) => {
            tracing::warn!(error = %e, "heap classes: no stub for the allocators' returns");
            victory_gpu::heapclass::hooked(false);
            return;
        }
    }
    let routines: [callhook::Before; 5] = [freeing, freeing, allocating_wc, allocating_cached, classing];
    for (place, routine) in PLACES.into_iter().zip(routines) {
        let at = place.window + place.hook;
        let moved = &image[at..at + place.moved];
        // SAFETY: checked above (whole instructions, position independent,
        // entered only at their start); no title thread runs yet.
        if let Err(e) = unsafe { callhook::hook_entry(base + at, moved, routine) } {
            tracing::warn!(place = place.name, error = %e, "heap classes: a hook could not be made; those before it stay, and classify nothing new");
            victory_gpu::heapclass::hooked(false);
            return;
        }
    }
    victory_gpu::heapclass::hooked(true);
}

/// Whether `image` holds `place` as recorded.
fn check(image: &[u8], place: &Place) -> Result<(), &'static str> {
    let Some(bytes) = image.get(place.window..place.window + place.len) else {
        return Err("outside the image");
    };
    if place.hook + place.moved > place.len {
        return Err("the hook is outside its window");
    }
    if Site::tag(bytes) != place.digest {
        return Err("its bytes hash otherwise");
    }
    Ok(())
}

unsafe extern "C" fn classing(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let regs = unsafe { &*regs };
    GIVEN.set(Some(((regs.rcx & 3) as u8, (regs.rdx & 0xff) as u8, regs.r8)));
}

unsafe extern "C" fn allocating_wc(regs: *mut Regs) {
    // SAFETY: as `allocating`'s.
    unsafe { allocating(regs, true) }
}

unsafe extern "C" fn allocating_cached(regs: *mut Regs) {
    // SAFETY: as `allocating`'s.
    unsafe { allocating(regs, false) }
}

/// An allocator's entry: its return is taken, with the class given for it.
///
/// # Safety
/// `regs` is `callhook`'s saved registers and return slot.
unsafe fn allocating(regs: *mut Regs, wc: bool) {
    // SAFETY: the caller's.
    let regs = unsafe { &mut *regs };
    let size = regs.rcx;
    let access = GIVEN
        .take()
        .filter(|&(_, heap, given)| given == size && (heap <= 1) == wc)
        .map_or(UNKNOWN, |(access, _, _)| access);
    let (mut taken, n) = TAKEN.get();
    let after = AFTER.load(Ordering::Relaxed);
    if n == taken.len() || after == 0 {
        return;
    }
    taken[n] = (regs.ret, size, access, if wc { 1 } else { 2 });
    TAKEN.set((taken, n + 1));
    regs.ret = after as u64;
}

unsafe extern "C" fn allocator_returned(rax: u64, slot: *mut u64) {
    let (taken, n) = TAKEN.get();
    let Some(last) = n.checked_sub(1) else {
        // Only a taken return comes here.
        std::process::abort();
    };
    let (ret, size, access, heap) = taken[last];
    TAKEN.set((taken, last));
    // SAFETY: `callhook`'s return-address slot.
    unsafe { *slot = ret };
    if rax == 0 {
        return;
    }
    if access == UNKNOWN {
        victory_gpu::heapclass::allocated_unknown(rax, size);
    } else {
        victory_gpu::heapclass::allocated(rax, size, access, heap);
    }
}

unsafe extern "C" fn freeing(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let regs = unsafe { &*regs };
    victory_gpu::heapclass::freed(regs.rcx);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_are_whole_and_hooks_inside() {
        for place in PLACES {
            assert!(place.moved >= 5 && place.hook + place.moved <= place.len, "{}", place.name);
        }
    }

    #[test]
    fn a_class_goes_with_the_allocation_it_was_given_for_and_the_return_is_given_back() {
        AFTER.store(0x5678, Ordering::Relaxed);
        let mut regs = Regs { r11: 0, r10: 0, r9: 0x100, r8: 0x1000, rdx: 1, rcx: 0, rax: 0, flags: 0, ret: 0 };
        // SAFETY: registers of our own.
        unsafe { classing(&mut regs) };
        assert_eq!(GIVEN.get(), Some((0, 1, 0x1000)));
        // Heap 0's allocator does not take heap 2's class.
        regs.rcx = 0x1000;
        regs.ret = 0x1234;
        // SAFETY: as above.
        unsafe { allocating_cached(&mut regs) };
        assert_eq!(GIVEN.get(), None);
        assert_eq!(regs.ret, 0x5678);
        assert_eq!(TAKEN.get().0[0].2, UNKNOWN);
        let mut slot = 0u64;
        // SAFETY: a slot of our own; nothing was allocated.
        unsafe { allocator_returned(0, &mut slot) };
        assert_eq!((slot, TAKEN.get().1), (0x1234, 0));
        // Heap 2's does, for the same size.
        regs.rcx = 0;
        // SAFETY: as above.
        unsafe { classing(&mut regs) };
        regs.rcx = 0x1000;
        regs.ret = 0x4321;
        // SAFETY: as above.
        unsafe { allocating_wc(&mut regs) };
        assert_eq!(TAKEN.get().0[0], (0x4321, 0x1000, 0, 1));
        // SAFETY: as above.
        unsafe { allocator_returned(0, &mut slot) };
        assert_eq!((slot, TAKEN.get().1), (0x4321, 0));
    }

    /// With `VICTORY_GAME_DIR` naming a dump of 1.0.2.1: the recorded places
    /// are what its image holds (prints what it finds).
    #[test]
    fn the_title_holds_the_places() {
        let Some(dir) = std::env::var_os("VICTORY_GAME_DIR") else {
            return;
        };
        let path = std::path::Path::new(&dir).join("game_scarlett_master.exe");
        let Ok(file) = std::fs::read(&path) else {
            return;
        };
        let info = victory_pe::ImageInfo::parse(&file).expect("a PE image");
        let mut differ = Vec::new();
        for place in PLACES {
            let at = info.rva_to_file_offset(place.window as u32).expect("in a section") as usize;
            let tag = Site::tag(&file[at..at + place.len]);
            eprintln!("{}: {:#x}+{:#x} digest {tag:#018x}", place.name, place.window, place.len);
            if tag != place.digest {
                differ.push(place.name);
            }
        }
        assert!(differ.is_empty(), "{differ:?}");
    }
}
