//! Who touches the arena with the processor (`VICTORY_ARENA_NOACCESS_PROBE=1`,
//! off by default; a measurement, with `VICTORY_ARENA_UPLOAD` implied): the
//! title's views in the arena are made no-access, and every access that
//! faults there is counted by the code that made it, then let through.
//!
//! Why: the arena on tiles (the arena's pages backed by 64 KiB tiles of the
//! card's or upload memory, written by our writers through our own pointers,
//! with no shadow copies over it) needs every processor touch of the arena's
//! title addresses to be one we know of. `crate::arena` says the title's
//! code never wrote there and its guards never faulted (2026-12-01), but
//! guards see writes only, and our own readers (the shadow windows' refreshes,
//! texture detiling, the mirror's sends) read those addresses all the time.
//! This finds every reader and writer, ours included, and how often.
//!
//! How:
//! - When the runtime maps pages into the arena (`crate::watch`'s
//!   `title_memory_remapped`), their 64 KiB pages are made `PAGE_NOACCESS`
//!   ([`mapped`]). An unmapping forgets them ([`unmapped`]).
//! - An access that faults there comes to [`fault`] (from a handler of our
//!   own put first in the process, and from the top of `crate::watch`'s,
//!   whichever runs first): the faulting instruction, read or write, the
//!   page, and a short stack (the images' unwind data) are counted into a
//!   table of sites, and the page is made read-write again, so the access is
//!   made again and goes through. Nothing is locked there and nothing is
//!   allocated: the table is atomics, and a site's stack is kept the first
//!   time it is seen. Whether a page is opened is decided by what Windows
//!   says its protection is, not by our books, so no fault of ours goes
//!   unanswered whatever the books say. Our copies that fail instead of
//!   faulting (`crate::safecopy`) are let through as anything else: this
//!   handler opens the page before `crate::watch`'s would send the copy to
//!   its failing exit.
//! - Pages opened by a touch are made no-access again after
//!   `VICTORY_ARENA_NOACCESS_PROBE_REPROTECT_MS` (1000; `0`: never, only first
//!   touches are seen) by a thread of the probe's, so a code that touches a
//!   page again and again is counted about once a second per page, not at
//!   every access.
//! - What touches the arena without faulting: the kernel (a file read or a
//!   DirectStorage read into a plain title address fails on a no-access page
//!   instead of faulting). Those go through `crate::watch`'s
//!   `kernel_writing`, which holds their range open here until the read is
//!   done ([`hold`]): its pages are opened first, counted by the caller, and
//!   not made no-access again while it lasts. Our own questions to Windows
//!   about the pages (`crate::host`'s sparse reads, ray tracing's look for
//!   readable memory) and the title's `XMemVirtualQuery` open what they ask
//!   about first ([`open`]), also counted. DirectStorage's page writes go
//!   through the section's own view (`xmem`'s `Section::window`), never
//!   through the title's, and are not touched by any of this.
//! - Every 5 s a line says the faults a second by whose code (the title's
//!   images, ours, the C runtime, the system, a driver, other), the pages
//!   touched, and the busiest sites; and a table of every site
//!   (`VICTORY_ARENA_NOACCESS_PROBE_FILE`, else beside the log as
//!   `<log>.arena-noaccess.tsv`) is written every 10 s.
//!
//! `VICTORY_ARENA_NOACCESS_PROBE_AFTER=<s>` (0): the pages are made
//! no-access only from that many seconds after the arena is reserved on (the
//! loading screens' streaming left out); what was mapped before is made so
//! then.
//!
//! Not with switches that make title pages no-access for their own ends, or
//! read title memory through the kernel or in place on the card
//! (`VICTORY_SAFE_COPY=0`, `VICTORY_SOFT_VIEWS`, `VICTORY_LAZY_VIEWS=1`,
//! `VICTORY_LAND_ON_FAULT=1`, `VICTORY_LAND_READS=1`, `VICTORY_GPU_READS=1`,
//! `VICTORY_INPLACE*`): the probe says so and stays off.
//!
//! What it cannot see: the title's own calls to the host that hand the
//! kernel an arena address (none known; such a call would fail on a
//! no-access page, a read cut short), and the title's own `VirtualProtect`
//! there (it would leave our books behind; the handler goes by what Windows
//! says).

use std::panic::Location;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS, RtlLookupFunctionEntry,
    RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_GUARD,
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualProtect, VirtualQuery,
};

/// The unit made no-access: a page of the title's (views are made of them).
const PAGE: usize = 64 << 10;
/// Pages looked after at most (16 GiB, the title's arena).
const MOST: usize = 1 << 18;

/// What the probe knows of a page.
mod state {
    /// Not mapped, as far as it was told.
    pub(super) const NONE: u8 = 0;
    /// Made no-access by the probe.
    pub(super) const SHUT: u8 = 1;
    /// Opened by a touch: made no-access again after the period.
    pub(super) const OPEN: u8 = 2;
    /// Found with another protection than read-write: left as it is.
    pub(super) const LEFT: u8 = 3;
    /// Mapped before the probe began ([`super::after`]): made no-access when
    /// it does.
    pub(super) const WAITING: u8 = 4;
}

/// What made a site's count.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum How {
    /// An access that faulted.
    Fault = 1,
    /// A read through the kernel the runtime was told of: opened first
    /// ([`hold`]).
    Kernel = 2,
    /// Our question to Windows about the pages ([`open`]).
    Asked = 3,
    /// A call of the title's about the pages (`XMemVirtualQuery`).
    TitleCall = 4,
}

/// Counters since the start (the line takes their change).
mod n {
    pub(super) const FAULTS: usize = 0;
    pub(super) const READS: usize = 1;
    pub(super) const WRITES: usize = 2;
    /// Pages touched for the first time since the start.
    pub(super) const FIRST: usize = 3;
    /// Pages touched in the current window of the line.
    pub(super) const TOUCHED: usize = 4;
    /// A fault on a page another thread had opened meanwhile.
    pub(super) const RACED: usize = 5;
    /// A no-access page the books did not have as shut (opened all the same).
    pub(super) const UNEXPECTED: usize = 6;
    /// A no-access page that could not be opened (the fault passed on).
    pub(super) const OPEN_FAILED: usize = 7;
    /// Pages made no-access when mapped, and again after a touch.
    pub(super) const SHUT_MAPPED: usize = 8;
    pub(super) const SHUT_AGAIN: usize = 9;
    /// Pages found with another protection (left).
    pub(super) const LEFT: usize = 10;
    /// Pages that could not be made no-access (gone meanwhile).
    pub(super) const SHUT_FAILED: usize = 11;
    /// Pages opened ahead of a kernel read, our question, the title's call.
    pub(super) const KERNEL: usize = 12;
    pub(super) const ASKED: usize = 13;
    pub(super) const TITLE_CALL: usize = 14;
    /// Pages a kernel read held open when they were due to be shut.
    pub(super) const HELD: usize = 15;
    /// Touches that found the table of sites full.
    pub(super) const OVERFLOW: usize = 16;
    pub(super) const COUNT: usize = 17;
}

static N: [AtomicU64; n::COUNT] = [const { AtomicU64::new(0) }; n::COUNT];

fn add(which: usize, by: u64) {
    N[which].fetch_add(by, Relaxed);
}

/// Frames of a site's stack kept; frames that make its key.
const DEPTH: usize = 12;
const KEY_DEPTH: usize = 6;
/// Sites at most.
const SITES: usize = 8192;
/// Slots looked at for a site's key before the table counts as full.
const PROBES: usize = 64;

/// A place that touched the arena: the faulting instruction and the stack
/// of its first touch (or the code that told of a kernel read, a question).
#[derive(Default)]
struct Site {
    key: AtomicU64,
    /// Its frames are written.
    ready: AtomicBool,
    how: AtomicU8,
    /// For [`How::Kernel`], [`How::Asked`], [`How::TitleCall`]: who told.
    told_by: AtomicPtr<Location<'static>>,
    frames: [AtomicUsize; DEPTH],
    /// Pages opened (each a fault, or a page opened for a kernel read).
    count: AtomicU64,
    reads: AtomicU64,
    writes: AtomicU64,
    /// Of them, pages touched for the first time since the start.
    first: AtomicU64,
    /// A page it touched (its address).
    page: AtomicUsize,
}

/// The arena as the probe sees it.
struct Probe {
    at: usize,
    pages: usize,
    began: Instant,
    /// Milliseconds after the start the pages are first made no-access.
    after_ms: u32,
    /// Milliseconds a touched page stays open (0: for good).
    period_ms: u32,
    state: Box<[AtomicU8]>,
    /// When the page was opened, in milliseconds since the start.
    opened: Box<[AtomicU32]>,
    /// The window of the line it was last touched in.
    seen: Box<[AtomicU32]>,
    /// Touches of the page since the start.
    touches: Box<[AtomicU32]>,
    /// One past the highest page ever mapped (the shutting thread looks no
    /// further).
    high: AtomicUsize,
    sites: Box<[Site]>,
}

static PROBE: OnceLock<Probe> = OnceLock::new();
/// The pages are made no-access when mapped (after [`Probe::after_ms`]).
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The line's window, counted from 1.
static WINDOW: AtomicU32 = AtomicU32::new(1);

/// Kernel reads under way ([`hold`]): page ranges `[from, to)` and their
/// numbers. Taken by the shutting thread for each batch of pages it shuts,
/// and by [`hold`] while it opens its pages: no page is shut under a read
/// that relies on it being open. Never taken by the fault handler.
static HOLDS: Mutex<Vec<(usize, usize, u64)>> = Mutex::new(Vec::new());

/// Whether the probe was asked for (`VICTORY_ARENA_NOACCESS_PROBE=1`).
pub(crate) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ARENA_NOACCESS_PROBE").is_some_and(|v| v == "1" || v == "pagepool"))
}

/// `VICTORY_ARENA_NOACCESS_PROBE=pagepool`: the probe watches the title's
/// page pool instead of the arena (the placeholder of 2-8 GiB the title
/// fills pages in before it maps them into the arena; 3,977 MB on Series S,
/// 6,236 MB on Series X), taken from the guards for it (`crate::watch`'s
/// `own`), so that its pages are read-write as mapped. A measurement: the
/// title's later stores there are then not seen by the guards, and the
/// arena's copies of such pages may be stale.
pub(crate) fn page_pool_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ARENA_NOACCESS_PROBE").is_some_and(|v| v == "pagepool"))
}

/// The title reserved a placeholder `[at, at + len)`: with
/// [`page_pool_asked`], the first of 2-8 GiB is probed.
pub(crate) fn placeholder(at: usize, len: usize) {
    if !page_pool_asked() || at == 0 || !(2usize << 30..=8usize << 30).contains(&len) || PROBE.get().is_some() {
        return;
    }
    if !crate::watch::own(at, len) {
        tracing::warn!(at = format_args!("{at:#x}"), bytes = format_args!("{len:#x}"), "page pool no-access probe: the pool could not be taken from the guards; not probed");
        return;
    }
    tracing::info!(at = format_args!("{at:#x}"), bytes = format_args!("{len:#x}"), "page pool no-access probe (VICTORY_ARENA_NOACCESS_PROBE=pagepool): this placeholder is watched, not the arena");
    start(at, len);
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// What stands in the probe's way, if anything (see the file).
fn refused() -> Option<&'static str> {
    let set = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty() && v != "0");
    if !crate::safecopy::on() {
        return Some("VICTORY_SAFE_COPY=0 (our reads would go through the kernel, which fails on a no-access page)");
    }
    for (name, why) in [
        ("VICTORY_SOFT_VIEWS", "views kept in the books alone"),
        ("VICTORY_LAZY_VIEWS", "views mapped lazily"),
        ("VICTORY_LAND_ON_FAULT", "landing makes pages no-access too"),
        ("VICTORY_LAND_READS", "landed pages made no-access too"),
        ("VICTORY_GPU_READS", "pages made no-access too"),
        ("VICTORY_INPLACE", "the card reads title memory in place"),
        ("VICTORY_INPLACE_VIEW", "the card reads title memory in place"),
        ("VICTORY_INPLACE_VIEW_BIG", "the card reads title memory in place"),
    ] {
        if set(name).is_some() {
            return Some(why);
        }
    }
    None
}

/// The arena `[at, at + len)` was taken (`crate::arena`'s `arena_reserved`):
/// the probe begins, if asked for.
pub(crate) fn start(at: usize, len: usize) {
    if !asked() || PROBE.get().is_some() {
        return;
    }
    if let Some(why) = refused() {
        tracing::warn!(why, "arena no-access probe (VICTORY_ARENA_NOACCESS_PROBE=1): off, it does not go with this setting");
        return;
    }
    let after_ms = number("VICTORY_ARENA_NOACCESS_PROBE_AFTER", 0).saturating_mul(1000).min(u64::from(u32::MAX)) as u32;
    let period_ms = number("VICTORY_ARENA_NOACCESS_PROBE_REPROTECT_MS", 1000).min(u64::from(u32::MAX)) as u32;
    if !begin(at, len, after_ms, period_ms) {
        return;
    }
    let started = std::thread::Builder::new().name("victory-arena-probe".into()).spawn(run);
    tracing::info!(
        at = format_args!("{at:#x}"),
        bytes = format_args!("{len:#x}"),
        after_s = after_ms / 1000,
        reprotect_ms = period_ms,
        thread = started.is_ok(),
        file = %trace_path().display(),
        "arena no-access probe (VICTORY_ARENA_NOACCESS_PROBE=1): the arena's pages are made no-access when mapped; every touch is counted by its code and let through"
    );
}

/// Sets the probe up over `[at, at + len)` and puts its handler first.
fn begin(at: usize, len: usize, after_ms: u32, period_ms: u32) -> bool {
    let pages = (len / PAGE).min(MOST);
    if pages == 0 || !at.is_multiple_of(PAGE) {
        return false;
    }
    let probe = Probe {
        at,
        pages,
        began: Instant::now(),
        after_ms,
        period_ms,
        state: (0..pages).map(|_| AtomicU8::new(state::NONE)).collect(),
        opened: (0..pages).map(|_| AtomicU32::new(0)).collect(),
        seen: (0..pages).map(|_| AtomicU32::new(0)).collect(),
        touches: (0..pages).map(|_| AtomicU32::new(0)).collect(),
        high: AtomicUsize::new(0),
        sites: (0..SITES).map(|_| Site::default()).collect(),
    };
    if PROBE.set(probe).is_err() {
        return false;
    }
    if after_ms == 0 {
        ACTIVE.store(true, Release);
    }
    // `crate::watch`'s handler calls [`fault`] first thing; ours, put first
    // now, goes before it and every handler put in before.
    crate::watch::install();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: the handler only opens pages the probe made no-access.
        unsafe { windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(on_fault)) };
    });
    true
}

unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    if fault(info) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH }
}

impl Probe {
    /// The page `at` lies in, if in the arena.
    fn index(&self, at: usize) -> Option<usize> {
        let i = at.checked_sub(self.at)? / PAGE;
        (i < self.pages).then_some(i)
    }

    /// The pages `[at, at + len)` reaches into, as indices `[from, to)`.
    fn span(&self, at: usize, len: usize) -> Option<(usize, usize)> {
        if len == 0 {
            return None;
        }
        let end = self.at + self.pages * PAGE;
        let (lo, hi) = (at.max(self.at), at.saturating_add(len).min(end));
        (lo < hi).then(|| ((lo - self.at) / PAGE, (hi - self.at).div_ceil(PAGE)))
    }

    fn address(&self, i: usize) -> usize {
        self.at + i * PAGE
    }

    fn ms(&self) -> u32 {
        self.began.elapsed().as_millis().min(u128::from(u32::MAX)) as u32
    }

    /// The site with `key`, made if new (`fill` writes its stack then);
    /// `None` when the table is full.
    fn site(&self, key: u64, fill: impl FnOnce(&Site)) -> Option<&Site> {
        let key = key.max(1);
        let start = (key as usize).wrapping_mul(0x9e37_79b9) % SITES;
        for k in 0..PROBES {
            let site = &self.sites[(start + k) % SITES];
            match site.key.compare_exchange(0, key, AcqRel, Acquire) {
                Ok(_) => {
                    fill(site);
                    site.ready.store(true, Release);
                    return Some(site);
                }
                Err(had) if had == key => return Some(site),
                Err(_) => {}
            }
        }
        add(n::OVERFLOW, 1);
        None
    }

    /// Page `i` was opened by `how` (`write`: a write; `frames` the stack,
    /// or the code that told): counted.
    fn touched(&self, i: usize, write: bool, how: How, frames: &[usize], told_by: Option<&'static Location<'static>>) {
        let window = WINDOW.load(Relaxed);
        if self.seen[i].swap(window, Relaxed) != window {
            add(n::TOUCHED, 1);
        }
        let first = self.touches[i].fetch_add(1, Relaxed) == 0;
        if first {
            add(n::FIRST, 1);
        }
        let mut key = 0xcbf2_9ce4_8422_2325u64 ^ how as u64;
        let mix = |key: &mut u64, word: u64| {
            *key ^= word;
            *key = key.wrapping_mul(0x0100_0000_01b3).rotate_left(29);
        };
        match told_by {
            Some(by) => mix(&mut key, std::ptr::from_ref(by) as u64),
            None => frames.iter().take(KEY_DEPTH).for_each(|&f| mix(&mut key, f as u64)),
        }
        let Some(site) = self.site(key, |site| {
            site.how.store(how as u8, Relaxed);
            if let Some(by) = told_by {
                site.told_by.store(std::ptr::from_ref(by).cast_mut(), Relaxed);
            }
            for (slot, &frame) in site.frames.iter().zip(frames) {
                slot.store(frame, Relaxed);
            }
            site.page.store(self.address(i), Relaxed);
        }) else {
            return;
        };
        site.count.fetch_add(1, Relaxed);
        site.first.fetch_add(u64::from(first), Relaxed);
        if write {
            site.writes.fetch_add(1, Relaxed);
        } else {
            site.reads.fetch_add(1, Relaxed);
        }
    }

    /// Makes page `i` read-write if the probe may have shut it; whether it
    /// was no-access.
    fn open_one(&self, i: usize) -> bool {
        if matches!(self.state[i].load(Acquire), state::NONE | state::LEFT) {
            return false;
        }
        let mut old = 0;
        // SAFETY: a page of a view in the arena, made no-access by the probe
        // (or read-write already); a page that is gone fails the call.
        if unsafe { VirtualProtect(self.address(i) as *const _, PAGE, PAGE_READWRITE, &mut old) } == 0 {
            return false;
        }
        if old != PAGE_NOACCESS {
            return false;
        }
        self.opened[i].store(self.ms(), Relaxed);
        self.state[i].store(state::OPEN, Release);
        true
    }
}

/// The protection of the page at `at`, if it is a committed page of a view.
fn mapped_protection(at: usize) -> Option<u32> {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (got != 0 && info.State == MEM_COMMIT && info.Type == MEM_MAPPED).then_some(info.Protect)
}

/// Whether protection `protect` lets an access through (`write`: a write).
fn lets(protect: u32, write: bool) -> bool {
    if protect & PAGE_GUARD != 0 {
        return false;
    }
    match protect & 0xff {
        PAGE_READWRITE | PAGE_EXECUTE_READWRITE | PAGE_WRITECOPY => true,
        PAGE_READONLY | PAGE_EXECUTE_READ => !write,
        _ => false,
    }
}

/// An exception being dispatched: if it is an access to a no-access page of
/// the arena, the page is opened, the access counted, and `true` said (the
/// access is to be made again). Called first thing by the fault handlers;
/// takes no lock and allocates nothing.
pub(crate) fn fault(info: *mut EXCEPTION_POINTERS) -> bool {
    let Some(p) = PROBE.get() else {
        return false;
    };
    // SAFETY: the system passes the exception being dispatched.
    let (r, context) = unsafe { (&*(*info).ExceptionRecord, (*info).ContextRecord) };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return false;
    }
    let (kind, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
    // Reads and writes; an attempt to run code there is not ours to take.
    if kind > 1 {
        return false;
    }
    let write = kind == 1;
    let Some(i) = p.index(at) else {
        return false;
    };
    let Some(protect) = mapped_protection(at) else {
        // Not a view (unmapped meanwhile): the other handlers' to take.
        return false;
    };
    if protect != PAGE_NOACCESS {
        // Another thread opened it since this one faulted.
        if lets(protect, write) {
            add(n::RACED, 1);
            return true;
        }
        return false;
    }
    if matches!(p.state[i].load(Acquire), state::NONE | state::LEFT) {
        // The books are behind (a mapping and our shutting crossed): it is
        // no-access in the arena all the same, and nothing else here makes
        // such pages so.
        add(n::UNEXPECTED, 1);
    }
    let mut old = 0;
    // SAFETY: a no-access page of a view in the arena; read-write is what
    // the runtime maps views with.
    if unsafe { VirtualProtect(p.address(i) as *const _, PAGE, PAGE_READWRITE, &mut old) } == 0 {
        add(n::OPEN_FAILED, 1);
        return false;
    }
    if old != PAGE_NOACCESS {
        add(n::RACED, 1);
        return true;
    }
    p.opened[i].store(p.ms(), Relaxed);
    p.state[i].store(state::OPEN, Release);
    add(n::FAULTS, 1);
    add(if write { n::WRITES } else { n::READS }, 1);
    let mut frames = [0usize; DEPTH];
    let depth = walk(context, &mut frames);
    p.touched(i, write, How::Fault, &frames[..depth], None);
    true
}

/// The return addresses of the stack of the fault in `context`, from the
/// faulting instruction on, by the images' unwind data (the word at the
/// stack pointer where a function has none), into `out`; how many.
pub(crate) fn walk(context: *const CONTEXT, out: &mut [usize]) -> usize {
    if context.is_null() {
        return 0;
    }
    // SAFETY: the context the system passed for the faulting thread.
    let mut copy = unsafe { *context };
    let mut n = 0;
    while n < out.len() && copy.Rip != 0 {
        out[n] = copy.Rip as usize;
        n += 1;
        let mut base = 0u64;
        // SAFETY: a lookup in the loaded images' tables.
        let entry = unsafe { RtlLookupFunctionEntry(copy.Rip, &mut base, std::ptr::null_mut()) };
        if entry.is_null() {
            let mut back = [0u8; 8];
            if !crate::host::read_into(copy.Rsp as *const u8, &mut back) {
                break;
            }
            copy.Rip = u64::from_le_bytes(back);
            copy.Rsp += 8;
            continue;
        }
        let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
        // SAFETY: the function's own unwind data, over a copy of its context.
        unsafe {
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, copy.Rip, entry, &mut copy, &mut data, &mut frame, std::ptr::null_mut())
        };
    }
    n
}

/// The runtime mapped `[at, at + len)` (`crate::watch`'s
/// `title_memory_remapped`, with the change of mapping held): what of it is
/// in the arena is made no-access, but for pages a kernel read holds open.
pub(crate) fn mapped(at: usize, len: usize) {
    let Some(p) = PROBE.get() else {
        return;
    };
    let Some((from, to)) = p.span(at, len) else {
        return;
    };
    p.high.fetch_max(to, Relaxed);
    if !ACTIVE.load(Acquire) {
        for i in from..to {
            p.state[i].store(state::WAITING, Release);
        }
        return;
    }
    let holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    let held = |i: usize| holds.iter().any(|&(a, b, _)| (a..b).contains(&i));
    let mut i = from;
    while i < to {
        if held(i) {
            p.opened[i].store(p.ms(), Relaxed);
            p.state[i].store(state::OPEN, Release);
            add(n::HELD, 1);
            i += 1;
            continue;
        }
        let end = (i..to).find(|&k| held(k)).unwrap_or(to);
        // One call for the run (one view); page by page if that fails.
        if shut(p, i, end - i, n::SHUT_MAPPED) {
            i = end;
            continue;
        }
        for k in i..end {
            shut(p, k, 1, n::SHUT_MAPPED);
        }
        i = end;
    }
}

/// Makes pages `[i, i + count)` no-access (they are noted shut first: a
/// fault on them finds them so); whether the call went through. Counted
/// under `counter`. Pages found with another protection than read-write are
/// given it back and left.
fn shut(p: &Probe, i: usize, count: usize, counter: usize) -> bool {
    for k in i..i + count {
        p.state[k].store(state::SHUT, Release);
    }
    let mut old = 0;
    // SAFETY: pages of the title's views in the arena, read-write as mapped;
    // every touch of them faults into [`fault`] or is opened first
    // ([`hold`], [`open`]).
    if unsafe { VirtualProtect(p.address(i) as *const _, count * PAGE, PAGE_NOACCESS, &mut old) } == 0 {
        for k in i..i + count {
            p.state[k].store(state::NONE, Release);
        }
        if count == 1 {
            add(n::SHUT_FAILED, 1);
        }
        return false;
    }
    if old != PAGE_READWRITE {
        let mut was = 0;
        // SAFETY: as above: what they had, back.
        unsafe { VirtualProtect(p.address(i) as *const _, count * PAGE, old, &mut was) };
        for k in i..i + count {
            p.state[k].store(state::LEFT, Release);
        }
        add(n::LEFT, count as u64);
        return true;
    }
    add(counter, count as u64);
    true
}

/// The runtime is about to unmap `[at, at + len)`: what of it is in the
/// arena is forgotten.
pub(crate) fn unmapped(at: usize, len: usize) {
    let Some(p) = PROBE.get() else {
        return;
    };
    if let Some((from, to)) = p.span(at, len) {
        for i in from..to {
            p.state[i].store(state::NONE, Release);
        }
    }
}

/// Opens the no-access pages of `[from, to)` for `how`, told by `by`:
/// counted under `counter`.
fn open_for(p: &Probe, from: usize, to: usize, how: How, by: &'static Location<'static>, counter: usize) {
    for i in from..to {
        if p.open_one(i) {
            add(counter, 1);
            p.touched(i, how == How::Kernel, how, &[], Some(by));
        }
    }
}

/// A kernel read into `[at, at + len)` under way: its pages are open until
/// this is dropped ([`hold`]).
pub(crate) struct Hold(u64);

impl Drop for Hold {
    fn drop(&mut self) {
        let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = holds.iter().position(|h| h.2 == self.0) {
            holds.swap_remove(k);
        }
    }
}

/// The kernel is about to write `[at, at + len)` (a file read, a
/// DirectStorage read into a plain address: `crate::watch`'s
/// `kernel_writing`): the no-access pages of it in the arena are opened,
/// counted as the caller's, and none is made no-access again before what
/// this returns is dropped. The kernel does not fault into the handler: it
/// fails on a no-access page.
#[track_caller]
pub(crate) fn hold(at: usize, len: usize) -> Option<Hold> {
    let p = PROBE.get()?;
    let (from, to) = p.span(at, len)?;
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Relaxed);
    let by = Location::caller();
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    holds.push((from, to, id));
    open_for(p, from, to, How::Kernel, by, n::KERNEL);
    Some(Hold(id))
}

/// Our code is about to ask Windows about `[at, at + len)`, or have the
/// kernel read it: its no-access pages in the arena are opened, counted as
/// the caller's (they are made no-access again after the period).
#[track_caller]
pub(crate) fn open(at: usize, len: usize) {
    open_as(at, len, How::Asked, Location::caller());
}

/// [`open`] for a call of the title's about the pages (`XMemVirtualQuery`).
#[track_caller]
pub(crate) fn title_call(at: usize, len: usize) {
    open_as(at, len, How::TitleCall, Location::caller());
}

fn open_as(at: usize, len: usize, how: How, by: &'static Location<'static>) {
    let Some(p) = PROBE.get() else {
        return;
    };
    let Some((from, to)) = p.span(at, len) else {
        return;
    };
    let counter = if how == How::TitleCall { n::TITLE_CALL } else { n::ASKED };
    open_for(p, from, to, how, by, counter);
}

/// Pages shut a batch at a time (the holds' lock is held for a batch).
const BATCH: usize = 256;

/// Shuts the pages that are due: those waiting for the probe to begin, and
/// those opened at least the period ago (if pages are shut again at all).
fn shut_due(p: &Probe) {
    let now = p.ms();
    let high = p.high.load(Relaxed).min(p.pages);
    let due: Vec<usize> = (0..high)
        .filter(|&i| match p.state[i].load(Acquire) {
            state::WAITING => true,
            state::OPEN => p.period_ms != 0 && now.saturating_sub(p.opened[i].load(Relaxed)) >= p.period_ms,
            _ => false,
        })
        .collect();
    for batch in due.chunks(BATCH) {
        let holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        for &i in batch {
            if holds.iter().any(|&(a, b, _)| (a..b).contains(&i)) {
                add(n::HELD, 1);
                continue;
            }
            let was = p.state[i].load(Acquire);
            if !matches!(was, state::WAITING | state::OPEN)
                || p.state[i].compare_exchange(was, state::SHUT, AcqRel, Acquire).is_err()
            {
                continue;
            }
            let counter = if was == state::WAITING { n::SHUT_MAPPED } else { n::SHUT_AGAIN };
            // (A page gone since, unmapped, fails: nothing to shut.)
            shut(p, i, 1, counter);
        }
        drop(holds);
    }
}

/// The probe's thread: shuts what is due every tick, says the line every
/// 5 s and writes the table every 10 s.
fn run() {
    let Some(p) = PROBE.get() else {
        return;
    };
    let tick = Duration::from_millis(u64::from(p.period_ms / 4).clamp(10, 250));
    let mut said = Instant::now();
    let mut written = Instant::now();
    let mut before = Snapshot::default();
    let mut names = Names::new();
    loop {
        std::thread::sleep(tick);
        if !ACTIVE.load(Acquire) && p.ms() >= p.after_ms {
            ACTIVE.store(true, Release);
            tracing::info!(after_s = p.after_ms / 1000, "arena no-access probe: begins (VICTORY_ARENA_NOACCESS_PROBE_AFTER)");
        }
        if ACTIVE.load(Acquire) {
            shut_due(p);
        }
        let seconds = said.elapsed().as_secs_f64();
        if seconds >= 5.0 {
            said = Instant::now();
            before = line(p, &before, seconds, &mut names);
        }
        if written.elapsed() >= Duration::from_secs(10) {
            written = Instant::now();
            write_table(p, &mut names);
        }
    }
}

/// Whose code a place is.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Whose {
    /// The title's images (its executable and the DLLs it ships).
    Title,
    /// Ours (`victory.exe`).
    Ours,
    /// The C runtime (ucrtbase, vcruntime, msvcp).
    Runtime,
    /// The system's (ntdll, kernel32, kernelbase, other system DLLs).
    System,
    /// A driver's (the driver store, D3D12, DXGI).
    Driver,
    /// No image (code made at run time, a hooked store's stub).
    Other,
    /// The kernel, for a read the runtime was told of.
    Kernel,
    /// Our questions to Windows.
    Asked,
    /// The title's calls about the pages.
    TitleCall,
}

const WHOSE: [&str; 9] = ["title", "ours", "c_runtime", "system", "driver", "other", "kernel_reads", "ours_asking", "title_calls"];

/// Names of places: the module and offset, and our own functions by name in
/// builds with diagnostics (whose symbols lie beside the program).
struct Names {
    known: std::collections::HashMap<usize, (Whose, String)>,
    #[cfg(feature = "diagnostics")]
    symbols: crate::timeline::Names,
}

impl Names {
    fn new() -> Names {
        Names {
            known: std::collections::HashMap::new(),
            #[cfg(feature = "diagnostics")]
            symbols: crate::timeline::Names::new(),
        }
    }

    /// Whose code `address` is, and its name.
    fn of(&mut self, address: usize) -> (Whose, String) {
        if let Some(known) = self.known.get(&address) {
            return known.clone();
        }
        let (whose, name) = match module(address) {
            None => (Whose::Other, format!("{address:#x}")),
            Some((file, path, offset, ours)) => {
                let lower = file.to_ascii_lowercase();
                let whose = if ours {
                    Whose::Ours
                } else if ["ucrtbase", "vcruntime", "msvcp"].iter().any(|p| lower.starts_with(p)) {
                    Whose::Runtime
                } else if path.contains("\\driverstore\\") || ["d3d12", "dxgi", "nv", "amd", "igd"].iter().any(|p| lower.starts_with(p)) {
                    Whose::Driver
                } else if path.contains("\\windows\\") {
                    Whose::System
                } else {
                    Whose::Title
                };
                #[cfg(feature = "diagnostics")]
                if ours {
                    let name = self.symbols.of(address);
                    self.known.insert(address, (whose, name.clone()));
                    return (whose, name);
                }
                (whose, format!("{}+{offset:#x}", lower.strip_suffix(".dll").unwrap_or(&lower)))
            }
        };
        self.known.insert(address, (whose, name.clone()));
        (whose, name)
    }
}

/// The module `address` lies in: its file name, its path in lower case,
/// where in it, and whether it is our program.
fn module(address: usize) -> Option<(String, String, usize, bool)> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW, GetModuleHandleW,
    };
    let mut handle = std::ptr::null_mut();
    let mut path = [0u16; 1024];
    // SAFETY: an address, no name; plain queries into room of ours.
    let (n, ours) = unsafe {
        let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if GetModuleHandleExW(flags, address as *const u16, &mut handle) == 0 {
            return None;
        }
        (GetModuleFileNameW(handle, path.as_mut_ptr(), path.len() as u32) as usize, handle == GetModuleHandleW(std::ptr::null()))
    };
    let path = String::from_utf16_lossy(&path[..n]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or("?").to_owned();
    Some((file, path.to_ascii_lowercase(), address - handle as usize, ours))
}

/// Frames of our own plumbing, passed over when a site is named: the copies
/// and reads every reader of ours goes through.
fn plumbing(name: &str) -> bool {
    let plain = name.trim_start_matches('<').trim_start_matches("impl$").trim_start_matches(|c: char| c.is_ascii_digit());
    ["std::", "core::", "alloc::"].iter().any(|p| plain.starts_with(p))
        || ["victory_safe_", "safecopy::", "host::read", "host::read_plain", "host::read_into", "arena::probe::", "ntdll"]
            .iter()
            .any(|p| name.contains(p))
}

/// What one site is, for the line and the table.
struct Row {
    whose: Whose,
    /// Its name: the innermost places that are not plumbing (three at most).
    name: String,
    stack: String,
    count: u64,
    reads: u64,
    writes: u64,
    first: u64,
    page: usize,
}

/// A site's row.
fn row(site: &Site, names: &mut Names) -> Option<Row> {
    if !site.ready.load(Acquire) {
        return None;
    }
    let how = site.how.load(Relaxed);
    let frames: Vec<usize> = site.frames.iter().map(|f| f.load(Relaxed)).take_while(|&f| f != 0).collect();
    let told = site.told_by.load(Relaxed);
    let (whose, name, stack) = if told.is_null() {
        let named: Vec<(Whose, String)> = frames.iter().map(|&f| names.of(f)).collect();
        let whose = named.first().map_or(Whose::Other, |n| n.0);
        let mut parts: Vec<&str> = named.iter().map(|n| n.1.as_str()).filter(|n| !plumbing(n)).take(3).collect();
        if parts.is_empty() {
            parts = named.iter().map(|n| n.1.as_str()).take(1).collect();
        }
        let name = parts.join(" < ");
        let stack = named.iter().map(|n| n.1.as_str()).collect::<Vec<_>>().join(" < ");
        (whose, name, stack)
    } else {
        // SAFETY: only `&'static Location`s are stored.
        let by = unsafe { &*told };
        let file = by.file().rsplit(['/', '\\']).next().unwrap_or(by.file());
        let whose = match how {
            h if h == How::Kernel as u8 => Whose::Kernel,
            h if h == How::TitleCall as u8 => Whose::TitleCall,
            _ => Whose::Asked,
        };
        let name = format!("{file}:{}", by.line());
        (whose, name.clone(), name)
    };
    Some(Row {
        whose,
        name,
        stack,
        count: site.count.load(Relaxed),
        reads: site.reads.load(Relaxed),
        writes: site.writes.load(Relaxed),
        first: site.first.load(Relaxed),
        page: site.page.load(Relaxed),
    })
}

/// The counts at the last line: the counters and each site's count.
#[derive(Default)]
struct Snapshot {
    n: [u64; n::COUNT],
    sites: Vec<u64>,
}

/// The line over the last `seconds` (since `before`); the counts now.
fn line(p: &Probe, before: &Snapshot, seconds: f64, names: &mut Names) -> Snapshot {
    let now: [u64; n::COUNT] = std::array::from_fn(|i| N[i].load(Relaxed));
    let d = |i: usize| now[i] - before.n.get(i).copied().unwrap_or(0);
    let per = |x: u64| x as f64 / seconds;
    let counts: Vec<u64> = p.sites.iter().map(|s| s.count.load(Relaxed)).collect();
    let mut by_whose = [0u64; WHOSE.len()];
    let mut busy: Vec<(u64, Row)> = Vec::new();
    let mut ours: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for (k, site) in p.sites.iter().enumerate() {
        let delta = counts[k] - before.sites.get(k).copied().unwrap_or(0);
        if delta == 0 {
            continue;
        }
        let Some(row) = row(site, names) else {
            continue;
        };
        by_whose[row.whose as usize] += delta;
        if row.whose == Whose::Ours {
            let function = row.name.split(" < ").next().unwrap_or_default().to_owned();
            *ours.entry(function).or_default() += delta;
        }
        busy.push((delta, row));
    }
    busy.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mut ours: Vec<(u64, String)> = ours.into_iter().map(|(f, n)| (n, f)).collect();
    ours.sort_by_key(|o| std::cmp::Reverse(o.0));
    let (mut shut, mut open, mut left) = (0u64, 0u64, 0u64);
    for s in p.state.iter().take(p.high.load(Relaxed).min(p.pages)) {
        match s.load(Relaxed) {
            state::SHUT => shut += 1,
            state::OPEN => open += 1,
            state::LEFT => left += 1,
            _ => {}
        }
    }
    let whose_line: Vec<String> = WHOSE.iter().zip(by_whose).map(|(name, k)| format!("{name}={:.1}", per(k))).collect();
    tracing::info!(
        faults_per_s = format_args!("{:.1}", per(d(n::FAULTS))),
        reads = d(n::READS),
        writes = d(n::WRITES),
        by_whose = %whose_line.join(" "),
        pages_touched = d(n::TOUCHED),
        first_touches = d(n::FIRST),
        kernel_opened = d(n::KERNEL),
        asked_opened = d(n::ASKED),
        title_calls_opened = d(n::TITLE_CALL),
        shut_now = shut,
        open_now = open,
        left = left,
        shut_mapped = d(n::SHUT_MAPPED),
        shut_again = d(n::SHUT_AGAIN),
        held = d(n::HELD),
        raced = d(n::RACED),
        unexpected = d(n::UNEXPECTED),
        open_failed = d(n::OPEN_FAILED),
        shut_failed = d(n::SHUT_FAILED),
        overflow = d(n::OVERFLOW),
        seconds = format_args!("{seconds:.1}"),
        "arena no-access probe (VICTORY_ARENA_NOACCESS_PROBE=1): touches of the arena by whose code, a second (pages opened: a fault each; kernel reads, questions and title calls opened first)"
    );
    let top: Vec<String> = busy
        .iter()
        .take(10)
        .map(|(k, r)| format!("[{}] {} {:.1}/s (r{} w{} first{})", WHOSE[r.whose as usize], r.name, per(*k), r.reads, r.writes, r.first))
        .collect();
    let ours: Vec<String> = ours.iter().take(8).map(|(k, f)| format!("{f} {:.1}/s", per(*k))).collect();
    tracing::info!(
        top = %top.join("; "),
        ours = %ours.join("; "),
        "arena no-access probe: the busiest sites of the last window (whose code, the innermost places past our copies, touches a second; reads, writes and first touches since the start), and ours by function"
    );
    WINDOW.fetch_add(1, Relaxed);
    Snapshot { n: now, sites: counts }
}

/// Where the table goes: `VICTORY_ARENA_NOACCESS_PROBE_FILE`, else beside
/// the log (`VICTORY_LOG_FILE`), else the temporary folder.
fn trace_path() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("VICTORY_ARENA_NOACCESS_PROBE_FILE").filter(|v| !v.is_empty()) {
        return path.into();
    }
    match std::env::var_os("VICTORY_LOG_FILE").filter(|v| !v.is_empty()) {
        Some(log) => std::path::PathBuf::from(log).with_extension("arena-noaccess.tsv"),
        None => std::env::temp_dir().join("victory-arena-noaccess.tsv"),
    }
}

/// The table of every site, busiest first.
fn write_table(p: &Probe, names: &mut Names) {
    let mut rows: Vec<Row> = p.sites.iter().filter_map(|s| row(s, names)).collect();
    if rows.is_empty() {
        return;
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.count));
    let mut out = String::from("whose\tsite\tcount\treads\twrites\tfirst_touches\texample_page\tstack\n");
    for r in rows {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{:#x}\t{}\n",
            WHOSE[r.whose as usize], r.name, r.count, r.reads, r.writes, r.first, r.page, r.stack
        ));
    }
    let path = trace_path();
    if let Err(e) = std::fs::write(&path, out) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(path = %path.display(), %e, "arena no-access probe: the table could not be written"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    fn protection(at: usize) -> u32 {
        mapped_protection(at).expect("a view")
    }

    /// The whole probe on a view of our own (the probe is one per process:
    /// one test). Mapped pages are made no-access; a read and a write by
    /// plain code, and a safe copy, go through and are counted by their
    /// site; a kernel read fails on a shut page and goes through under a
    /// hold, which keeps the page from being shut again; a page opened is
    /// shut again after the period; an unmapped page is forgotten.
    #[test]
    fn touches_of_shut_pages_are_counted_and_let_through() {
        const PAGES: usize = 4;
        // SAFETY: a pagefile section of our own, mapped whole, never let go.
        let at = unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, (PAGES * PAGE) as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
            CloseHandle(section);
            view
        };
        assert_ne!(at, 0);
        // SAFETY: the view, read-write.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x5a, PAGES * PAGE) };
        assert!(begin(at, PAGES * PAGE, 0, 1));
        let p = PROBE.get().expect("begun");
        mapped(at, PAGES * PAGE);
        for i in 0..PAGES {
            assert_eq!(protection(at + i * PAGE), PAGE_NOACCESS);
            assert_eq!(p.state[i].load(Relaxed), state::SHUT);
        }
        let faults = N[n::FAULTS].load(Relaxed);
        // A read by plain code.
        // SAFETY: a page of the view; the fault is taken and the read made again.
        let byte = unsafe { ((at + 100) as *const u8).read_volatile() };
        assert_eq!(byte, 0x5a);
        assert_eq!(p.state[0].load(Relaxed), state::OPEN);
        // A write.
        // SAFETY: as above.
        unsafe { ((at + PAGE + 7) as *mut u8).write_volatile(0x11) };
        assert_eq!(protection(at + PAGE), PAGE_READWRITE);
        // A safe copy (which `crate::watch`'s handler would fail).
        let mut into = [0u8; 64];
        assert!(crate::host::read_into((at + 2 * PAGE) as *const u8, &mut into));
        assert!(into.iter().all(|&b| b == 0x5a));
        assert_eq!(N[n::FAULTS].load(Relaxed) - faults, 3);
        let sites = p.sites.iter().filter(|s| s.ready.load(Relaxed) && s.how.load(Relaxed) == How::Fault as u8).count();
        assert!(sites >= 2, "{sites} sites");
        // The kernel fails on a shut page, and reads it under a hold.
        let mut got = 0usize;
        let mut buffer = [0u8; 16];
        // SAFETY: our own process; the buffer takes what is read.
        let read = |buffer: &mut [u8; 16], got: &mut usize| unsafe {
            ReadProcessMemory(GetCurrentProcess(), (at + 3 * PAGE) as *const _, buffer.as_mut_ptr().cast(), 16, got) != 0
        };
        assert!(!read(&mut buffer, &mut got));
        let kernel = N[n::KERNEL].load(Relaxed);
        {
            let _hold = hold(at + 3 * PAGE, 16).expect("in the probe's range");
            assert!(read(&mut buffer, &mut got));
            assert_eq!(buffer, [0x5a; 16]);
            assert_eq!(N[n::KERNEL].load(Relaxed) - kernel, 1);
            // Held: not shut again, however long ago it was opened.
            std::thread::sleep(Duration::from_millis(5));
            shut_due(p);
            assert_eq!(protection(at + 3 * PAGE), PAGE_READWRITE);
        }
        // Opened pages are shut again after the period (1 ms here).
        std::thread::sleep(Duration::from_millis(5));
        shut_due(p);
        for i in 0..PAGES {
            assert_eq!(protection(at + i * PAGE), PAGE_NOACCESS, "page {i}");
        }
        // SAFETY: as above; the byte written stays.
        assert_eq!(unsafe { ((at + PAGE + 7) as *const u8).read_volatile() }, 0x11);
        // Our question opens what it asks about, counted.
        let asked = N[n::ASKED].load(Relaxed);
        open(at, 1);
        assert_eq!(protection(at), PAGE_READWRITE);
        assert_eq!(N[n::ASKED].load(Relaxed) - asked, 1);
        // Unmapped: forgotten, and not shut again.
        unmapped(at, PAGE);
        assert_eq!(p.state[0].load(Relaxed), state::NONE);
        std::thread::sleep(Duration::from_millis(5));
        shut_due(p);
        assert_eq!(protection(at), PAGE_READWRITE);
        // A fault outside the probe's range is not its own.
        assert_eq!(p.index(at + PAGES * PAGE), None);
        // Names: whose code the sites are.
        let mut names = Names::new();
        let rows: Vec<Row> = p.sites.iter().filter_map(|s| row(s, &mut names)).collect();
        assert!(rows.iter().any(|r| r.whose == Whose::Ours), "{:?}", rows.iter().map(|r| (r.whose, r.name.clone())).collect::<Vec<_>>());
        assert!(rows.iter().any(|r| r.whose == Whose::Kernel && r.name.contains("probe.rs")));
    }

    #[test]
    fn protections_let_what_they_should() {
        assert!(lets(PAGE_READWRITE, true));
        assert!(lets(PAGE_READONLY, false));
        assert!(!lets(PAGE_READONLY, true));
        assert!(!lets(PAGE_NOACCESS, false));
        assert!(!lets(PAGE_READWRITE | PAGE_GUARD, false));
    }

    #[test]
    fn plumbing_is_passed_over_in_names() {
        assert!(plumbing("victory_gpu::host::read_plain"));
        assert!(plumbing("victory_safe_copy_at"));
        assert!(plumbing("core::ptr::copy"));
        assert!(!plumbing("victory_gpu::shadow::Shadow::refresh"));
        assert!(!plumbing("title+0x1234"));
    }
}
