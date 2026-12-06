//! How often the hooks' refused places run at all, against how often they
//! write an aliased arena page (`VICTORY_ARENA_INT3_PROBE=<at s>,<s>,<n>`,
//! off by default; diagnostics).
//!
//! A refused place's guard faults count only its stores that hit an aliased
//! arena page. A breakpoint (`int3`) in its place would be taken at every
//! run of the instruction, whatever it writes. Whether that pays depends on
//! the share of its runs that hit the arena, which nothing counted.
//!
//! So: `<at>` seconds after the start, the `<n>` refused places with the most
//! guard faults over the [`LOOK`] seconds before (not since the start: places
//! that faulted while loading, the C runtime's copy loops among them, run far
//! too often for this) get a one-byte `int3` for `<s>` seconds. Each one taken
//! is counted; the original byte goes back, the thread steps the instruction
//! once (trap flag), and the `int3` is put back after it. Then every byte is
//! as it was and a line per place gives its runs and its guard faults a
//! second over the same window.
//!
//! Counts are low bounds: while one thread steps a place, another one
//! running it finds the original byte and is not counted. A place taken
//! more than [`CAP`] times is given back early (and said so), as it would
//! slow the title down.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, EXCEPTION_SINGLE_STEP, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    FlushInstructionCache, WriteProcessMemory,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Places looked at, at most.
const MOST: usize = 32;
/// Runs after which a place is given back early.
const CAP: u64 = 200_000;
/// Seconds of guard faults the places are chosen by.
const LOOK: f64 = 2.0;
const INT3: u8 = 0xcc;

struct Site {
    at: AtomicUsize,
    /// The byte the `int3` stands on.
    byte: AtomicU8,
    /// The `int3` is to stay (put back after each step).
    armed: AtomicBool,
    runs: AtomicU64,
    faults_before: AtomicU64,
    faults: OnceLock<&'static AtomicU64>,
}

static SITES: [Site; MOST] = [const {
    Site {
        at: AtomicUsize::new(0),
        byte: AtomicU8::new(0),
        armed: AtomicBool::new(false),
        runs: AtomicU64::new(0),
        faults_before: AtomicU64::new(0),
        faults: OnceLock::new(),
    }
}; MOST];
static USED: AtomicUsize = AtomicUsize::new(0);
/// The refused places' guard faults [`LOOK`] seconds before the window.
static BEFORE: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());
/// 0: not begun, 3: faults counted before it, 1: running, 2: done.
static STATE: AtomicU8 = AtomicU8::new(0);
/// Held while a byte is put back or taken out.
static LOCK: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The place this thread steps, to have its `int3` put back after.
    static STEPPING: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// The switch: seconds after the start, seconds, places.
fn asked() -> Option<(f64, f64, usize)> {
    static ASKED: OnceLock<Option<(f64, f64, usize)>> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let v = std::env::var("VICTORY_ARENA_INT3_PROBE").ok()?;
        let mut it = v.split(',').map(str::trim);
        let at = it.next()?.parse().ok()?;
        let secs = it.next().and_then(|s| s.parse().ok()).unwrap_or(2.0);
        let n = it.next().and_then(|s| s.parse().ok()).unwrap_or(12usize).clamp(1, MOST);
        Some((at, secs, n))
    })
}

fn started() -> std::time::Instant {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    *T0.get_or_init(std::time::Instant::now)
}

fn locked<R>(f: impl FnOnce() -> R) -> R {
    while LOCK.compare_exchange_weak(false, true, std::sync::atomic::Ordering::Acquire, Relaxed).is_err() {
        std::hint::spin_loop();
    }
    let r = f();
    LOCK.store(false, std::sync::atomic::Ordering::Release);
    r
}

/// Writes `b` at `at`, the first byte of a place in the title's code (the
/// kernel opens the page for it, whatever the hooks' patching left there).
fn put(at: usize, b: u8) {
    let mut done = 0;
    // SAFETY: one byte of this process's code, at an instruction's start.
    unsafe {
        WriteProcessMemory(GetCurrentProcess(), at as *const _, (&b as *const u8).cast(), 1, &mut done);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, 1);
    }
}

/// At every submission (the hooks' sweep): begins and ends the window.
pub(crate) fn tick() {
    let Some((at, secs, n)) = asked() else {
        return;
    };
    let t0 = started();
    static BEGUN: OnceLock<std::time::Instant> = OnceLock::new();
    match STATE.load(Relaxed) {
        0 if t0.elapsed().as_secs_f64() >= at - LOOK => {
            *BEFORE.lock().unwrap_or_else(|e| e.into_inner()) =
                super::hooks::refused_all().into_iter().map(|(a, f)| (a, f.load(Relaxed))).collect();
            STATE.store(3, Relaxed);
        }
        3 if t0.elapsed().as_secs_f64() >= at => begin(n, &BEGUN),
        1 if BEGUN.get().is_some_and(|b| b.elapsed().as_secs_f64() >= secs) => end(BEGUN.get().map_or(secs, |b| b.elapsed().as_secs_f64())),
        _ => {}
    }
}

fn begin(n: usize, begun: &OnceLock<std::time::Instant>) {
    let before: std::collections::HashMap<usize, u64> =
        std::mem::take(&mut *BEFORE.lock().unwrap_or_else(|e| e.into_inner())).into_iter().collect();
    let mut top: Vec<(u64, usize, &'static AtomicU64)> = super::hooks::refused_all()
        .into_iter()
        .map(|(a, f)| (f.load(Relaxed) - before.get(&a).copied().unwrap_or(0).min(f.load(Relaxed)), a, f))
        .filter(|t| t.0 > 0)
        .collect();
    top.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    let top: Vec<(usize, &'static AtomicU64)> = top.into_iter().take(n).map(|(_, a, f)| (a, f)).collect();
    if top.is_empty() {
        STATE.store(2, Relaxed);
        tracing::info!("arena int3 probe (VICTORY_ARENA_INT3_PROBE): no refused place faulted in the {LOOK} s before");
        return;
    }
    // SAFETY: a handler of our own, first in line, kept for the process.
    unsafe { AddVectoredExceptionHandler(1, Some(on_exception)) };
    let mut used = 0;
    for (at, faults) in top {
        let site = &SITES[used];
        // SAFETY: a byte of the title's code.
        let byte = unsafe { std::ptr::read_volatile(at as *const u8) };
        site.at.store(at, Relaxed);
        site.byte.store(byte, Relaxed);
        let _ = site.faults.set(faults);
        site.faults_before.store(faults.load(Relaxed), Relaxed);
        used += 1;
    }
    USED.store(used, Relaxed);
    let _ = begun.set(std::time::Instant::now());
    STATE.store(1, Relaxed);
    locked(|| {
        for site in &SITES[..used] {
            site.armed.store(true, Relaxed);
            put(site.at.load(Relaxed), INT3);
        }
    });
    tracing::info!("arena int3 probe (VICTORY_ARENA_INT3_PROBE): {used} refused places given an int3");
}

fn end(secs: f64) {
    let used = USED.load(Relaxed);
    locked(|| {
        for site in &SITES[..used] {
            site.armed.store(false, Relaxed);
            put(site.at.load(Relaxed), site.byte.load(Relaxed));
        }
    });
    STATE.store(2, Relaxed);
    let mut all = (0u64, 0u64);
    for (rank, site) in SITES[..used].iter().enumerate() {
        let at = site.at.load(Relaxed);
        let runs = site.runs.load(Relaxed);
        let faults = site.faults.get().map_or(0, |f| f.load(Relaxed)) - site.faults_before.load(Relaxed);
        all.0 += runs;
        all.1 += faults;
        let mut code = [0u8; 8];
        let len = super::hooks::read(at, &mut code);
        let hex: String = code[..len].iter().map(|b| format!("{b:02x}")).collect();
        tracing::info!(
            "arena int3 probe place rank={} module={} runs_s={:.0} faults_s={:.0} share_arena={:.3}{} bytes={}",
            rank + 1,
            module_of(at),
            runs as f64 / secs,
            faults as f64 / secs,
            if runs > 0 { faults as f64 / runs as f64 } else { 0.0 },
            if runs >= CAP { " (given back early)" } else { "" },
            hex
        );
    }
    tracing::info!(
        "arena int3 probe: {:.1} s, {} places: {:.0} runs a second, {:.0} of them guard faults on aliased arena pages",
        secs,
        used,
        all.0 as f64 / secs,
        all.1 as f64 / secs
    );
}

/// The file name of the module holding `at`.
fn module_of(at: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: a look-up by address, with no reference taken.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            at as *const u16,
            &mut module,
        )
    };
    if ok == 0 {
        return "none".into();
    }
    let mut name = [0u16; 260];
    // SAFETY: our buffer and its length.
    let len = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..len]);
    path.rsplit(['\\', '/']).next().unwrap_or("?").to_owned()
}

unsafe extern "system" fn on_exception(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system's pointers for this exception.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let used = USED.load(Relaxed);
    if record.ExceptionCode == EXCEPTION_BREAKPOINT as NTSTATUS {
        let at = record.ExceptionAddress as usize;
        let Some(i) = SITES[..used].iter().position(|s| s.at.load(Relaxed) == at) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let site = &SITES[i];
        let runs = site.runs.fetch_add(1, Relaxed) + 1;
        locked(|| {
            // SAFETY: the place's first byte, readable code.
            if unsafe { std::ptr::read_volatile(at as *const u8) } == INT3 {
                put(at, site.byte.load(Relaxed));
            }
            if runs >= CAP {
                site.armed.store(false, Relaxed);
            }
        });
        // Run the instruction itself, once, then put the int3 back.
        context.Rip = at as u64;
        STEPPING.set(i);
        context.EFlags |= 0x100;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if record.ExceptionCode == EXCEPTION_SINGLE_STEP as NTSTATUS {
        let i = STEPPING.replace(usize::MAX);
        if i == usize::MAX {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let site = &SITES[i];
        locked(|| {
            if site.armed.load(Relaxed) && STATE.load(Relaxed) == 1 {
                put(site.at.load(Relaxed), INT3);
            }
        });
        context.EFlags &= !0x100;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    EXCEPTION_CONTINUE_SEARCH
}
