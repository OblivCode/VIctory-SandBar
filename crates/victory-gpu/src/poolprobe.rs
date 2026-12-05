//! Diagnostics (`VICTORY_POOL_PROBE=1`; off by default): what the title's
//! write-combined pools hold and how the CPU touches them, for putting them
//! in the card's own memory mapped for the CPU, where
//! a store is cheap and a load costs half a microsecond.
//!
//! The pools are the title's allocations it asked write-combined
//! (`crate::shadow::title_memory_write_combined`). Every [`PERIOD`] seconds
//! after [`FIRST`], for [`WINDOW`] seconds, one page of 4 KiB in every
//! [`EVERY`] of each pool (never the first of a 64 KiB block: the guards
//! take that one's protection for the block) is made no-access; each touch
//! faults, is counted (load, store, read-modify-write, `lock`ed; by the
//! title's image, the C runtime's copy routines, ours or another module), the
//! page is opened for that one instruction (single step) and closed again.
//! A touch while a page is open for another thread is not seen, nor one by
//! the kernel (a call given such a page fails instead: a file read into one
//! fails for the run). The counts are scaled by [`EVERY`] to whole pools, per
//! frame. With them, per pool, the title buffers registered in it and the
//! resources it placed there (buffers, textures).
#![cfg(windows)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, Once, RwLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, VirtualProtect, VirtualQuery,
};

const PAGE: usize = 4096;
/// Protections that allow stores: a page is sampled only with one, and is
/// given back only one (a read-only one is the guards', set while it was open).
const WRITABLE: PAGE_PROTECTION_FLAGS = 0x04 | 0x08 | 0x40 | 0x80;
/// One page sampled in this many.
const EVERY: usize = 64;
/// Seconds after the first large placed buffer before the first window.
const FIRST: u64 = 60;
/// [`FIRST`], or `VICTORY_POOL_PROBE_FIRST=<s>`.
fn first() -> u64 {
    std::env::var("VICTORY_POOL_PROBE_FIRST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(FIRST)
}
const PERIOD: u64 = 15;
const WINDOW: u64 = 3;
/// Pools told apart (the rest share the last).
const POOLS: usize = 16;

pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_POOL_PROBE")
}

/// Kinds of touch, and whose code.
const KINDS: [&str; 4] = ["loads", "stores", "read-modify-writes", "locked"];
const WHO: [&str; 4] = ["title", "C runtime copies", "ours", "other"];

static COUNTS: [[[AtomicU64; 4]; 4]; POOLS] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 4] }; POOLS];
/// Sampled pages: pool, protection before.
static SAMPLED: RwLock<Option<HashMap<usize, (usize, PAGE_PROTECTION_FLAGS)>>> = RwLock::new(None);
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The pools of the current window.
static POOL_SPANS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Load sites: (return place, count).
static LOAD_SITES: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
/// Resources the title placed at an address: (address, bytes, texture).
static PLACED: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());

thread_local! {
    /// Pages opened for the instruction being stepped.
    static OPEN: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// The title placed a resource of `bytes` at `address`; starts the probe at
/// the first.
#[allow(dead_code)]
pub(crate) fn placed(address: u64, bytes: u64, texture: bool) {
    if !on() {
        return;
    }
    PLACED.lock().unwrap_or_else(|e| e.into_inner()).push((address, bytes, texture));
    start();
}

/// Starts the probe's thread, once.
fn start() {
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-pool-probe".into()).spawn(run);
    });
}

fn run() {
    std::thread::sleep(std::time::Duration::from_secs(first()));
    // SAFETY: a handler of ours, first in line, for the process's life.
    unsafe { AddVectoredExceptionHandler(1, Some(on_exception)) };
    tracing::info!("pool probe: windows of {WINDOW} s every {PERIOD} s, one page in {EVERY} (VICTORY_POOL_PROBE)");
    loop {
        let pools = pools();
        let pages = open(&pools);
        let frame = crate::frame::current();
        std::thread::sleep(std::time::Duration::from_secs(WINDOW));
        close(&pages);
        let frames = crate::frame::current().saturating_sub(frame).max(1);
        report(&pools, pages.len(), frames);
        std::thread::sleep(std::time::Duration::from_secs(PERIOD - WINDOW));
    }
}

/// The write-combined pools of 64 KiB and more, joined.
/// Every GPU allocation of the title's from 64 KiB to [`LARGEST`], each a
/// pool of its own (cached or not: each part of a reservation it split
/// apart is one), as `victory-hle`'s `xmem` tells them ([`gpu_pool`]).
fn pools() -> Vec<(u64, u64)> {
    let mut all: Vec<(u64, u64)> =
        GPU_POOLS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|&(a, n, _)| (a, a + n)).collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// Pools larger than this are left out (each touch of ours there faults too:
/// the window would hold a frame or two).
const LARGEST: u64 = 512 << 20;
/// [`LARGEST`], or `VICTORY_POOL_PROBE_LARGEST_MB=<MiB>`.
fn largest() -> u64 {
    std::env::var("VICTORY_POOL_PROBE_LARGEST_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(LARGEST, |m| m << 20)
}

/// The title's GPU allocations: start, bytes, protection asked.
static GPU_POOLS: Mutex<Vec<(u64, u64, u32)>> = Mutex::new(Vec::new());

/// The title allocated `[at, at + len)` with `protect` (`victory-hle`'s
/// `xmem`): kept if it is GPU memory of a size looked at.
pub fn gpu_pool(at: u64, len: u64, protect: u32) {
    if on() && protect & 0xf000 != 0 && (64 << 10..=largest()).contains(&len) && at != 0 {
        GPU_POOLS.lock().unwrap_or_else(|e| e.into_inner()).push((at, len, protect));
        start();
    }
}

/// The protection a pool was asked with.
fn protection(lo: u64) -> u32 {
    GPU_POOLS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|p| p.0 == lo).map_or(0, |p| p.2)
}

fn open(pools: &[(u64, u64)]) -> Vec<usize> {
    let mut chosen: Vec<(usize, usize, PAGE_PROTECTION_FLAGS)> = Vec::new();
    for (i, &(lo, hi)) in pools.iter().enumerate() {
        // The sixth page of every fourth 64 KiB block.
        let mut at = ((lo as usize + 0xffff) & !0xffff) + 5 * PAGE;
        while at + PAGE <= hi as usize {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let ok = unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0;
            if ok && m.State == MEM_COMMIT && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && m.Protect & WRITABLE != 0 {
                chosen.push((at, i.min(POOLS - 1), m.Protect));
            }
            at += PAGE * EVERY;
        }
    }
    *POOL_SPANS.lock().unwrap_or_else(|e| e.into_inner()) = pools.to_vec();
    // Known before any is closed: a touch of one finds it. Never let go: a
    // page left closed by a step that ended after the window (or by
    // anything else) is opened again at its next touch.
    SAMPLED.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).extend(chosen.iter().map(|&(p, i, prot)| (p, (i, prot))));
    ACTIVE.store(true, Relaxed);
    for &(p, _, _) in &chosen {
        let mut was = 0;
        // SAFETY: a committed page of the title's; closed for the window.
        unsafe { VirtualProtect(p as *const _, PAGE, PAGE_NOACCESS, &mut was) };
    }
    chosen.into_iter().map(|c| c.0).collect()
}

fn close(pages: &[usize]) {
    ACTIVE.store(false, Relaxed);
    // (Steps under way end first: a step that read the window open closes
    // its page again.)
    std::thread::sleep(std::time::Duration::from_millis(200));
    let sampled = SAMPLED.read().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
    for &p in pages {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(p as *const _, &mut m, size_of_val(&m)) } != 0
            && m.Protect == PAGE_NOACCESS
            && let Some(&(_, prot)) = sampled.get(&p)
        {
            let mut was = 0;
            // SAFETY: a page we closed, given its protection back.
            unsafe { VirtualProtect(p as *const _, PAGE, prot, &mut was) };
        }
    }
}

/// Whether the instruction at `rip` is `lock`ed, and whether it reads and
/// writes memory in one (read-modify-write).
fn decode(rip: usize) -> (bool, bool) {
    let mut b = [0u8; 15];
    if !crate::host::read_into(rip as *const u8, &mut b) {
        return (false, false);
    }
    let mut i = 0;
    let mut lock = false;
    while i < 14 {
        match b[i] {
            0xf0 => lock = true,
            0x66 | 0x67 | 0xf2 | 0xf3 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 | 0x40..=0x4f => {}
            _ => break,
        }
        i += 1;
    }
    let op = b[i];
    if matches!(op, 0xc4 | 0xc5 | 0x62) {
        return (lock, false);
    }
    let memory = |m: u8| m >> 6 != 3;
    let reg = |m: u8| m >> 3 & 7;
    let rmw = if op == 0x0f {
        let (op2, m) = (b[i + 1], b[(i + 2).min(14)]);
        memory(m) && (matches!(op2, 0xb0 | 0xb1 | 0xc0 | 0xc1 | 0xab | 0xb3 | 0xbb) || op2 == 0xba && reg(m) >= 5)
    } else {
        let m = b[(i + 1).min(14)];
        memory(m)
            && (matches!(op, 0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29 | 0x30 | 0x31 | 0x86 | 0x87)
                || matches!(op, 0x80 | 0x81 | 0x83) && reg(m) != 7
                || matches!(op, 0xfe | 0xff) && reg(m) <= 1
                || matches!(op, 0xd0..=0xd3 | 0xc0 | 0xc1)
                || matches!(op, 0xf6 | 0xf7) && matches!(reg(m), 2 | 3))
    };
    (lock, rmw)
}

/// Whose code `rip` is: 0 the title's, 1 the C runtime's, 2 ours, 3 other.
fn who(rip: usize) -> usize {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: looks up the module holding the address, no reference.
    if unsafe {
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, rip as *const u16, &mut module)
    } == 0
    {
        return 3;
    }
    let mut name = [0u16; 260];
    // SAFETY: a loaded module; room for the name.
    let n = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let name = String::from_utf16_lossy(&name[..n]).to_ascii_lowercase();
    if name.contains("victory-image") {
        0
    } else if name.contains("vcruntime") || name.contains("ucrtbase") {
        1
    } else if name.ends_with("victory.exe") {
        2
    } else {
        3
    }
}

unsafe extern "system" fn on_exception(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system's pointers for this exception.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode == EXCEPTION_SINGLE_STEP as NTSTATUS {
        let pages = OPEN.with_borrow_mut(std::mem::take);
        if pages.is_empty() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if ACTIVE.load(Relaxed) {
            for p in pages {
                let mut was = 0;
                // SAFETY: a sampled page, closed again after its instruction.
                unsafe { VirtualProtect(p as *const _, PAGE, PAGE_NOACCESS, &mut was) };
                // (What it had meanwhile, for giving back: the guards may
                // have opened it.)
                if let Some(map) = SAMPLED.write().unwrap_or_else(|e| e.into_inner()).as_mut()
                    && let Some(e) = map.get_mut(&p)
                {
                    if was & WRITABLE != 0 {
                        e.1 = was;
                    }
                }
            }
        }
        context.EFlags &= !0x100;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || record.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let (kind, at) = (record.ExceptionInformation[0], record.ExceptionInformation[1]);
    let page = at & !(PAGE - 1);
    let Some((pool, prot)) = SAMPLED.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&page).copied()) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // What the page is now decides, not what this thread opened: a step of
    // its may never have come back (another handler can take it).
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    unsafe { VirtualQuery(page as *const _, &mut m, size_of_val(&m)) };
    if m.Protect != PAGE_NOACCESS {
        // Open: a store into a page the guards hold read-only is theirs;
        // anything else was opened by another thread's step meanwhile, and
        // runs again.
        let writable = m.Protect & (0x04 | 0x08 | 0x40 | 0x80) != 0;
        return if kind == 1 && !writable { EXCEPTION_CONTINUE_SEARCH } else { EXCEPTION_CONTINUE_EXECUTION };
    }
    if !ACTIVE.load(Relaxed) {
        // Left closed after its window: opened, not counted.
        let mut was = 0;
        // SAFETY: a page of ours to give back.
        unsafe { VirtualProtect(page as *const _, PAGE, prot, &mut was) };
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    let rip = context.Rip as usize;
    let (lock, rmw) = decode(rip);
    let k = if lock {
        3
    } else if rmw {
        2
    } else if kind == 1 {
        1
    } else {
        0
    };
    let w = who(rip);
    COUNTS[pool][k][w].fetch_add(1, Relaxed);
    if k == 0
        && let Ok(mut sites) = LOAD_SITES.try_lock()
    {
        *sites.get_or_insert_with(HashMap::new).entry(rip).or_default() += 1;
    }
    let mut was = 0;
    // SAFETY: a sampled page, opened for this one instruction.
    unsafe { VirtualProtect(page as *const _, PAGE, prot, &mut was) };
    OPEN.with_borrow_mut(|o| {
        if !o.contains(&page) {
            o.push(page);
        }
    });
    context.EFlags |= 0x100;
    EXCEPTION_CONTINUE_EXECUTION
}

fn report(pools: &[(u64, u64)], pages: usize, frames: u64) {
    let f = frames as f64 / EVERY as f64;
    let placed = PLACED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    tracing::info!("pool probe: a window of {frames} frames, {pages} pages sampled; per frame, scaled to whole pools:");
    for (i, &(lo, hi)) in pools.iter().enumerate().take(POOLS) {
        let c: Vec<Vec<u64>> = COUNTS[i].iter().map(|k| k.iter().map(|w| w.swap(0, Relaxed)).collect()).collect();
        let parts: Vec<String> = (0..4)
            .map(|k| {
                let by: Vec<String> =
                    (0..4).filter(|&w| c[k][w] > 0).map(|w| format!("{} {:.0}", WHO[w], c[k][w] as f64 / f)).collect();
                format!("{} {:.0} ({})", KINDS[k], c[k].iter().sum::<u64>() as f64 / f, if by.is_empty() { "-".into() } else { by.join(", ") })
            })
            .collect();
        let (buffers, with_copy) = (0u64, 0u64);
        let (mut pb, mut pt, mut nb, mut nt) = (0u64, 0u64, 0u64, 0u64);
        for &(a, n, texture) in placed.iter().filter(|p| p.0 >= lo && p.0 < hi) {
            let _ = a;
            if texture {
                pt += n;
                nt += 1;
            } else {
                pb += n;
                nb += 1;
            }
        }
        tracing::info!(
            "  pool {lo:#x}+{:#x} ({} MB, protect {:#x}{}): {}; title buffers registered {} MB ({} MB with a copy of ours); placed there: {nb} buffers {} MB, {nt} textures {} MB",
            hi - lo,
            (hi - lo) >> 20,
            protection(lo),
            if protection(lo) & 0x400 != 0 { ", write-combined" } else { "" },
            parts.join("; "),
            buffers >> 20,
            with_copy >> 20,
            pb >> 20,
            pt >> 20,
        );
    }
    if let Some(sites) = LOAD_SITES.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let mut sites: Vec<_> = sites.into_iter().collect();
        sites.sort_unstable_by_key(|s| std::cmp::Reverse(s.1));
        let top: Vec<String> = sites.iter().take(8).map(|&(rip, n)| format!("{rip:#x} x{n}")).collect();
        tracing::info!("  pool probe: busiest load sites in the window: {}", top.join(", "));
    }
}
