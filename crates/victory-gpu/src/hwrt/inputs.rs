//! Where the structure builds read the title's geometry from: the card's
//! bytes where they are the truth, else exactly the bytes read, copied
//! (`VICTORY_HWRT_DIRECT`, on by default; `=0`: every read through a host
//! copy of title memory as before, `crate::shadow::find` and a refresh).
//!
//! Why (2026-12-03, RTX 3080): the builds read vertices, indices, boxes,
//! transforms and instances through `crate::shadow::find`, which makes a host
//! copy of the whole title buffer or 4 MiB window a range lies in, and
//! refreshes it from title memory at each submission. Where the title's
//! memory is the card's (the card pool's front, the arena's or the pool's
//! mirror over the pages' homes) that copy is title memory in place and
//! costs nothing; elsewhere it is a copy kept up to date with the write
//! watch, and when shaders write the range through another copy than the
//! one the build reads, the build sees their bytes only after the copy-back
//! into title memory and a refresh, a frame or more late. The card-pools
//! rule (no shadow, watch, compare or landing for memory the card uses; the
//! CPU never reads the card's memory) applied to the builds' inputs:
//!
//! 1. A copy already made over the range that is title memory in place
//!    (card pool, mirror, or the PC's memory opened in place): its address.
//! 2. A copy already made that shaders were declared to write: the card's
//!    bytes are newer than title memory, so the build reads that copy, the
//!    one the writer wrote (brought up to date as before: a refresh never
//!    copies title memory over ranges a flight writes).
//! 3. No copy yet, and the range in the card pool or the arena or pool
//!    mirrored: `crate::shadow::find` makes the copy in place (once; kept by
//!    the copies' table, not refreshed) and its address is taken.
//! 4. Else the bytes live in the PC's memory and the card wrote none of them
//!    (no copy shaders write holds them): exactly the bytes read are copied
//!    into upload memory as the list is submitted (after the title wrote
//!    them, the console's rule; a flight declared to write them first
//!    lands), and the build reads them there. No host copy is made, watched
//!    or refreshed for it.
//!
//! What remains a copy kept up to date (2 and a refused 3) is counted on the
//! sources line (`VICTORY_HWRT_SOURCES=1`, `crate::rtsources`).
//!
//! shortcut: a range across two copies, or across a copy's end, takes 3 or
//! 4 (whatever `find` makes, or a small copy) even if one of them was
//! written by shaders.

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::HostList;
use crate::rtsources::{SMALL_COPY, WRITER};
use crate::shadow::Shadow;

/// `VICTORY_HWRT_DIRECT=0`: the inputs through host copies as before.
fn direct() -> bool {
    crate::toggled!("VICTORY_HWRT_DIRECT")
}

/// The card address the build reads `[va, va + len)` of the title's at, of
/// kind `kind` (`crate::rtsources`' kinds), kept alive on `list`; `None` if
/// there is none (the geometry is then given inactive); with it the host
/// copy it is in (`None` for a small copy, in upload memory), for
/// `HostList::read_by_us`.
pub(super) fn resolve(list: &HostList, kind: usize, va: u64, len: u64) -> Option<(u64, Option<ID3D12Resource>)> {
    if va == 0 || len == 0 {
        return None;
    }
    if !direct() {
        return through_copy(list, kind, va, len);
    }
    let end = va.checked_add(len)?;
    // 1 and 2: the copies made already that hold the whole range.
    let mut in_place: Option<Arc<Shadow>> = None;
    let mut writer: Option<Arc<Shadow>> = None;
    crate::shadow::for_each_overlapping(va, len, |sh| {
        let (start, n) = sh.span();
        if va < start || end > start + n {
            return;
        }
        if sh.in_place() && !sh.has_parts() {
            in_place.get_or_insert_with(|| sh.clone());
        } else if sh.has_parts() && crate::cardpool::holds(va, len) {
            in_place.get_or_insert_with(|| sh.clone());
        } else if sh.was_written() || sh.writes_pending_in(va as usize, end as usize) {
            writer.get_or_insert_with(|| sh.clone());
        }
    });
    if let Some(sh) = in_place {
        crate::rtsources::read(kind, Some(&sh), va, len);
        list.keep(&sh.buffer);
        return Some((sh.gpu(va), Some(sh.buffer.clone())));
    }
    if let Some(sh) = writer {
        crate::rtsources::from(kind, WRITER, va, len);
        crate::rtsources::copy_held(sh.id(), sh.span().1, len);
        sh.refresh_rt(list, va, len);
        list.keep(&sh.buffer);
        return Some((sh.gpu(va), Some(sh.buffer.clone())));
    }
    // 3: memory that is the card's, its copy in place made now.
    let cards = crate::cardpool::in_front(va, len)
        || crate::arena::mirror::in_pool(va as usize)
        || crate::arena::mirror::on() && crate::arena::part(va as usize, len as usize).is_some();
    if cards {
        return through_copy(list, kind, va, len);
    }
    // 4: exactly the bytes read, from the PC's memory.
    small_copy(list, kind, va, len).map(|at| (at, None))
}

/// Whether shaders write `[va, va + len)`: a copy made over it (not title
/// memory in place) was declared to be written, or a flight not yet done may
/// be writing it there. Title memory may then not have its bytes (behind by
/// the copy-back, or never with what is left on the card), so the CPU does
/// not read them.
pub(super) fn card_written(va: u64, len: u64) -> bool {
    let end = va.saturating_add(len);
    let mut written = false;
    crate::shadow::for_each_overlapping(va, len, |sh| {
        written |= !sh.in_place() && (sh.was_written() || sh.writes_pending_in(va as usize, end as usize));
    });
    written
}

/// As before: the host copy `crate::shadow::find` gives, brought up to date.
fn through_copy(list: &HostList, kind: usize, va: u64, len: u64) -> Option<(u64, Option<ID3D12Resource>)> {
    let sh = crate::shadow::find(va, len);
    crate::rtsources::read(kind, sh.as_deref(), va, len);
    let sh = sh?;
    if !sh.in_place() {
        crate::rtsources::copy_held(sh.id(), sh.span().1, len);
    }
    sh.refresh_rt(list, va, len);
    list.keep(&sh.buffer);
    Some((sh.gpu(va), Some(sh.buffer.clone())))
}

/// Exactly `[va, va + len)` of title memory in the PC's memory, copied into
/// upload memory as `list` is submitted.
fn small_copy(list: &HostList, kind: usize, va: u64, len: u64) -> Option<u64> {
    // Only what the CPU can read (`readable_len` makes views of the
    // runtime's books mappings of the host's first).
    if super::readable_len(va, len) < len {
        crate::rtsources::read(kind, None, va, len);
        return None;
    }
    let buffer = list.plane_upload(len, (va as usize, len as usize), move |dst| {
        // SAFETY: `len` readable bytes of title memory (checked when the
        // build was recorded; the title frees nothing a list it submits
        // reads) into the `len` bytes `plane_upload` gave.
        unsafe { std::ptr::copy_nonoverlapping(va as *const u8, dst as *mut u8, len as usize) };
    })?;
    crate::rtsources::from(kind, SMALL_COPY, va, len);
    list.keep(&buffer);
    // SAFETY: a live buffer.
    Some(unsafe { buffer.GetGPUVirtualAddress() })
}
