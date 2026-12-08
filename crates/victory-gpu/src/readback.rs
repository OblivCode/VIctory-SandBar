//! Who reads what shaders' writes put back into title memory, and copying
//! back only that.
//!
//! What shaders write into a host copy is brought back into title memory
//! after each flight. Copies on the card are hashed in pieces before the
//! lists and compared after them, and the pieces that differ are fetched
//! and merged ([`crate::land`]). Copies in the PC's memory are snapshotted
//! and compared on the CPU. All of it is for the title's CPU, which on the
//! console reads the GPU's writes in place. Most of those bytes may never
//! be read by it.
//!
//! **The census** (`VICTORY_READBACK_CENSUS=1`, diagnostics builds; off by
//! default). Per copy-back destination (a host copy, by its title range)
//! it counts:
//! - the bytes declared written ([`declared`], `Shadow::writing`: what the
//!   card hashes and compares, or a copy in the PC's memory snapshots);
//! - the bytes of the pieces landed (fetched), the bytes they changed, and
//!   the merge's time ([`landed`], `crate::land`'s `piece`);
//! - a sample of the pages landed into is made no-access at the title's own
//!   address, after the landing (VICTORY_READBACK_STRIDE: one 64 KiB block
//!   in that many, turning with the frame, 4 by default;
//!   VICTORY_READBACK_PAGES: at most that many pages a frame, 1024 by
//!   default). The first touch faults here, is let through, and is counted
//!   by who touched: the title's CPU reading or writing, our own code (by
//!   the faulting instruction, or by the calls that read or write title
//!   memory through the kernel, which open the pages first and make them
//!   no-access again after: [`ours`]),
//!   the kernel on the title's behalf (a file read into it), or nobody
//!   before the next landing ("unread").
//!
//! Every 5 s one line per kind of memory: write-combined or cached, view or
//! private, a copy on the card or in the PC's memory, and size. Every 60 s
//! the 20 destinations whose landings cost most, each with the title's
//! reads a frame, the CPU's writes seen, and its declared against changed
//! bytes. A destination the title reads whose declared bytes are far more
//! than the changed ones is flagged as a candidate for exact write ranges
//! (`docs/write-range-recipes.md`): only with those can its compare go.
//! Also the total landed that nobody was ever seen to touch.
//!
//! Not seen: reads through another view of the same physical pages, and
//! through the card (copies of the same memory). Not counted in time: the
//! card's hash and compare passes (their bytes are the declared bytes).
//! shortcut: a kernel call given a sampled page (a file written from it)
//! fails instead of faulting. Calls of ours open the pages first, the
//! title's own do not. The sample keeps such pages few and short-lived.
//!
//! **Targeted copy-back** (`VICTORY_BACK_TARGETED=1`, off by default; with
//! `VICTORY_NO_GUARDS=1` and card inputs for all shader writes,
//! `VICTORY_CARD_INPUTS_ALL`, on by default with `VICTORY_HW_RT=1`; else it does nothing). The same sample
//! learns which destinations the title reads. Until it is known, a
//! destination is copied back as before. One that was sampled unread
//! [`learn`] times (pages landed again untouched) and never touched by the
//! title or the kernel is left on the card from its next declared write on,
//! as `VICTORY_WC_NO_BACK` leaves write-combined memory. No hash, compare,
//! fetch or merge, and card inputs keep refreshes from writing title bytes
//! over what shaders wrote. Destinations eligible: copies on the card, not
//! mapped by a card pool, no block guarded, no page shown at another
//! address. All of its pages are made no-access at the title's address (a
//! trip-wire). When the title's CPU or the kernel touches one, the
//! destination is copied back as before from the next flight on, for good.
//! A write is also noted in the journal (`crate::watch`), so the next
//! refresh takes it to the card. Our own reads and writes, which open
//! pages, re-arm them at the destination's next declared write.
//!
//! The risk: the title's first touch of a destination left on the card sees
//! the bytes of its last landing, not what shaders wrote since. The touch
//! cannot wait for a fetch here, because the fault handler runs on the
//! title's thread and a fetch needs the relay and a fence. Each such touch
//! is counted ("stale") with the frames since it was left. Learning only
//! from destinations seen unread many times and never touched keeps them
//! rare. Destinations the title reads are copied back as today (hash and
//! compare): a direct fetch of the declared range would bring back the
//! declared bytes, often thousands of times what changed (the pool mirror
//! line: ~12-14 GB a frame declared in the 1277 MB pool, ~2.8 MB changed).
//! Dropping their compare needs exact write ranges first.
//!
//! The writer census (`crate::writers`, `VICTORY_WRITER_CENSUS=1`) keeps its
//! sampled pages here too, marked as its own: the same handler, and the same
//! opening around our own reads and writes, the kernel's and the guards';
//! this census does not count them.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_NOACCESS,
    PAGE_READWRITE, PAGE_WRITECOPY, VirtualProtect, VirtualQuery,
};

const PAGE: usize = 4096;
const BLOCK: usize = 64 << 10;

/// `VICTORY_READBACK_CENSUS=1` (diagnostics builds).
pub(crate) fn census_on() -> bool {
    cfg!(feature = "diagnostics") && crate::asked_for!("VICTORY_READBACK_CENSUS")
}

/// `VICTORY_BACK_TARGETED=1`, with what it needs.
pub(crate) fn targeted_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::asked_for!("VICTORY_BACK_TARGETED");
        let can = crate::watch::no_guards() && crate::rtcard::all();
        if asked && !can {
            tracing::warn!(
                "VICTORY_BACK_TARGETED: needs VICTORY_NO_GUARDS=1 and card inputs for all shader writes \
                 (VICTORY_CARD_INPUTS_ALL, on by default with VICTORY_HW_RT=1): everything is copied back as before"
            );
        }
        asked && can
    })
}

thread_local! {
    /// The pages the piece being landed on this thread put new bytes into.
    static PUT: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The piece being landed put new bytes into 4 KiB page `page`.
#[inline]
pub(crate) fn page_put(page: usize) {
    PUT.with_borrow_mut(|put| {
        if put.last() != Some(&page) {
            put.push(page);
        }
    });
}

thread_local! {
    /// Whether the piece being landed on this thread goes through a view of ours.
    static BESIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The piece being landed goes through a view of ours (`beside`) or the
/// title's own address.
#[inline]
pub(crate) fn piece_beside(beside: bool) {
    BESIDE.set(beside);
}

/// Whether the last piece landed on this thread went through a view of ours.
pub(crate) fn was_beside() -> bool {
    BESIDE.get()
}

/// The pages [`page_put`] since the last call, taken.
pub(crate) fn pages_put() -> Vec<usize> {
    PUT.with_borrow_mut(std::mem::take)
}

/// Whether anything here runs.
#[inline]
pub(crate) fn on() -> bool {
    census_on() || targeted_on()
}

/// Times a destination was sampled unread before it is left on the card
/// (`VICTORY_BACK_TARGETED_LEARN`, 32 by default).
fn learn() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_number("VICTORY_BACK_TARGETED_LEARN", 32).max(1))
}

fn stride() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_number("VICTORY_READBACK_STRIDE", 4).max(1))
}

fn budget() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_number("VICTORY_READBACK_PAGES", 1024))
}

fn env_number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// A destination's state for targeted copy-back.
pub(crate) mod state {
    /// Copied back as before, sampled.
    pub(crate) const LEARNING: u8 = 0;
    /// Found unread: left on the card from its next declared write on.
    pub(crate) const LEAVING: u8 = 1;
    /// Left on the card, its pages a trip-wire.
    pub(crate) const LEFT: u8 = 2;
    /// Read by the title (or not to be left): copied back as before, for good.
    pub(crate) const BACK: u8 = 3;
}

/// What a destination is, found when it is first seen.
#[derive(Clone, Copy)]
pub(crate) struct Facts {
    pub(crate) wc: bool,
    pub(crate) view: bool,
    pub(crate) card: bool,
    /// Whether it could be left on the card ([`targeted_on`]'s rules but
    /// the guards, looked at when it is left).
    pub(crate) may_leave: bool,
}

/// A destination: a host copy's title range.
pub(crate) type Key = (u64, u64);

/// Counts since the start.
#[derive(Clone, Copy, Default)]
struct Counts {
    declared: u64,
    declared_left: u64,
    landings: u64,
    fetched: u64,
    changed: u64,
    merge_ns: u64,
    trapped: u64,
    unread: u64,
    reads: u64,
    writes: u64,
    ours: u64,
    kernel: u64,
    stale: u64,
    /// Frames from a sampled landing to the title's first touch, summed.
    touch_frames: u64,
}

impl Counts {
    fn since(&self, m: &Counts) -> Counts {
        Counts {
            declared: self.declared - m.declared,
            declared_left: self.declared_left - m.declared_left,
            landings: self.landings - m.landings,
            fetched: self.fetched - m.fetched,
            changed: self.changed - m.changed,
            merge_ns: self.merge_ns - m.merge_ns,
            trapped: self.trapped - m.trapped,
            unread: self.unread - m.unread,
            reads: self.reads - m.reads,
            writes: self.writes - m.writes,
            ours: self.ours - m.ours,
            kernel: self.kernel - m.kernel,
            stale: self.stale - m.stale,
            touch_frames: self.touch_frames - m.touch_frames,
        }
    }

    fn add(&mut self, o: &Counts) {
        self.declared += o.declared;
        self.declared_left += o.declared_left;
        self.landings += o.landings;
        self.fetched += o.fetched;
        self.changed += o.changed;
        self.merge_ns += o.merge_ns;
        self.trapped += o.trapped;
        self.unread += o.unread;
        self.reads += o.reads;
        self.writes += o.writes;
        self.ours += o.ours;
        self.kernel += o.kernel;
        self.stale += o.stale;
        self.touch_frames += o.touch_frames;
    }

    /// Touched by the title: its CPU, or the kernel for it.
    fn touched(&self) -> bool {
        self.reads + self.writes + self.kernel != 0
    }
}

struct Range {
    facts: Facts,
    state: Arc<AtomicU8>,
    all: Counts,
    mark: Counts,
    born: u64,
    /// The frame it was left on the card (0: not).
    left_at: u64,
    /// Pages of its trip-wire our own code opened: armed again at its next
    /// declared write.
    rearm: Vec<usize>,
}

static RANGES: Mutex<Option<HashMap<Key, Range>>> = Mutex::new(None);

/// Locked after [`TRAPS`] where both are.
fn ranges() -> MutexGuard<'static, Option<HashMap<Key, Range>>> {
    RANGES.lock().unwrap_or_else(|e| e.into_inner())
}

fn with_range<T>(key: Key, facts: impl FnOnce() -> Facts, f: impl FnOnce(&mut Range) -> T) -> T {
    let known = ranges().as_ref().is_some_and(|m| m.contains_key(&key));
    // (Found outside the lock: it asks Windows and the copy.)
    let made = (!known).then(facts);
    let mut all = ranges();
    let map = all.get_or_insert_with(HashMap::new);
    let r = map.entry(key).or_insert_with(|| Range {
        facts: made.unwrap_or(Facts { wc: false, view: false, card: false, may_leave: false }),
        state: Arc::new(AtomicU8::new(state::LEARNING)),
        all: Counts::default(),
        mark: Counts::default(),
        born: crate::frame::current(),
        left_at: 0,
        rearm: Vec::new(),
    });
    f(r)
}

/// The state cell of destination `key` (kept by the copy, read with no lock).
pub(crate) fn state_cell(key: Key, facts: impl FnOnce() -> Facts) -> Arc<AtomicU8> {
    with_range(key, facts, |r| r.state.clone())
}

/// A sampled page: the protection it had, the frame it was made no-access
/// in, its destination, whether it is a trip-wire of one left on the card.
/// `writer`: a page of the writer census (`crate::writers`, its key the
/// copy's range), which this census does not count; `armed`: the
/// protection it has while it is here (no-access, or, for the writer
/// census's page the title read, read-only: its writes still fault).
#[derive(Clone, Copy)]
pub(crate) struct Trap {
    old: u32,
    frame: u64,
    pub(crate) key: Key,
    left: bool,
    writer: bool,
    armed: u32,
}

static TRAPS: Mutex<BTreeMap<usize, Trap>> = Mutex::new(BTreeMap::new());
/// How many pages are no-access here (to pass by quickly when none).
static TRAPPED: AtomicUsize = AtomicUsize::new(0);

fn traps() -> MutexGuard<'static, BTreeMap<usize, Trap>> {
    TRAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The protection of the pages from `at` and how many bytes from `at` have
/// it; none if not committed.
fn query(at: usize) -> Option<(u32, usize)> {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if got == 0 || info.State != MEM_COMMIT {
        return None;
    }
    Some((info.Protect, info.BaseAddress as usize + info.RegionSize - at))
}

/// Page `page` gets `old` back if it is no-access still; whether it was.
/// A writer census page is given it back unasked: such pages are taken
/// only with no guards about, so none but this file changes them while
/// they are kept here (memory that changes forgets them first).
fn open(page: usize, trap: &Trap) -> bool {
    let at = page * PAGE;
    if !trap.writer && query(at).is_none_or(|q| q.0 != PAGE_NOACCESS) {
        return false;
    }
    let mut was = 0;
    // SAFETY: a committed page of title memory, given back what it had.
    unsafe { VirtualProtect(at as *const _, PAGE, trap.old, &mut was) != 0 }
}

/// Whether page `page` may be made no-access: no guard holds its block,
/// and, with guards about, not the first page of a block (the guards take
/// that page's protection for the whole block).
fn may_trap(page: usize) -> bool {
    let at = page * PAGE;
    if crate::watch::guarded(at, at + PAGE) {
        return false;
    }
    crate::watch::no_guards() || !page.is_multiple_of(BLOCK / PAGE)
}

/// Makes `pages` (in order) no-access for `key`; how many it made so.
/// Pages trapped already are stamped anew.
fn trap(pages: &[usize], key: Key, left: bool) -> u64 {
    if pages.is_empty() {
        return 0;
    }
    install();
    let frame = crate::frame::current();
    let mut t = traps();
    let mut made = 0;
    let mut i = 0;
    while i < pages.len() {
        let first = pages[i];
        if let Some(had) = t.get_mut(&first) {
            had.frame = frame;
            had.left |= left;
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < pages.len() && pages[end] == pages[end - 1] + 1 && !t.contains_key(&pages[end]) {
            end += 1;
        }
        // One call for pages with one protection now.
        let Some((old, len)) = query(first * PAGE) else {
            i = end;
            continue;
        };
        let end = end.min(i + len / PAGE).max(i + 1);
        let n = end - i;
        let mut was = 0;
        // SAFETY: committed pages of title memory; the handler below gives
        // each its protection back at its first touch.
        if old != PAGE_NOACCESS && unsafe { VirtualProtect((first * PAGE) as *const _, n * PAGE, PAGE_NOACCESS, &mut was) } != 0 {
            for page in first..first + n {
                t.insert(page, Trap { old, frame, key, left, writer: false, armed: PAGE_NOACCESS });
            }
            made += n as u64;
        }
        i = end;
    }
    TRAPPED.store(t.len(), Ordering::Release);
    made
}

/// Who touched a page first.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Who {
    /// The title's CPU.
    Read,
    Write,
    /// Our own code (its instruction, or a call of ours through the kernel).
    Ours,
    /// The kernel for the title (a file read into it).
    Kernel,
    /// The guards are about to protect it: opened, not a touch.
    Guards,
    /// The memory changed under it (freed, mapped anew): forgotten, not a touch.
    Gone,
}

/// Pages opened by `who`: counted to their destinations. A destination
/// left on the card that the title or the kernel touched is copied back
/// from now on, and the rest of its trip-wire is taken away.
fn touched(opened: Vec<(usize, Trap)>, who: Who) {
    let opened = writers_apart(opened, who);
    if opened.is_empty() {
        return;
    }
    let now = crate::frame::current();
    let mut back: Vec<Key> = Vec::new();
    {
        let mut all = ranges();
        let Some(map) = all.as_mut() else {
            return;
        };
        for (page, trap) in opened {
            let Some(r) = map.get_mut(&trap.key) else {
                continue;
            };
            match who {
                Who::Read => r.all.reads += 1,
                Who::Write => r.all.writes += 1,
                Who::Ours => r.all.ours += 1,
                Who::Kernel => r.all.kernel += 1,
                Who::Guards | Who::Gone => {}
            }
            if matches!(who, Who::Read | Who::Write | Who::Kernel) {
                r.all.touch_frames += now.saturating_sub(trap.frame);
            }
            let s = r.state.load(Ordering::Acquire);
            if !matches!(s, state::LEFT | state::LEAVING) {
                continue;
            }
            match who {
                Who::Ours => r.rearm.push(page),
                _ => {
                    if !matches!(who, Who::Guards | Who::Gone) {
                        r.all.stale += 1;
                        #[cfg(feature = "diagnostics")]
                        tracing::info!(
                            address = format_args!("{:#x}", trap.key.0),
                            bytes = trap.key.1,
                            page = format_args!("{:#x}", page * PAGE),
                            write = who == Who::Write,
                            kernel = who == Who::Kernel,
                            frames_left = now.saturating_sub(r.left_at),
                            "targeted copy-back (VICTORY_BACK_TARGETED): the title touched a range left on the card; \
                             copied back from now on"
                        );
                    }
                    r.state.store(state::BACK, Ordering::Release);
                    r.rearm.clear();
                    back.push(trap.key);
                }
            }
        }
    }
    if !back.is_empty() {
        let mut t = traps();
        let pages: Vec<(usize, Trap)> = t.iter().filter(|(_, tr)| back.contains(&tr.key)).map(|(&p, &tr)| (p, tr)).collect();
        for (page, tr) in pages {
            t.remove(&page);
            open(page, &tr);
        }
        TRAPPED.store(t.len(), Ordering::Release);
    }
}

/// Of pages opened, those of the writer census go to it (by `who`); the
/// rest are returned.
fn writers_apart(opened: Vec<(usize, Trap)>, who: Who) -> Vec<(usize, Trap)> {
    if !opened.iter().any(|(_, tr)| tr.writer) {
        return opened;
    }
    let (writer, rest): (Vec<_>, Vec<_>) = opened.into_iter().partition(|(_, tr)| tr.writer);
    #[cfg(feature = "diagnostics")]
    crate::writers::opened(&writer.iter().map(|&(p, _)| p).collect::<Vec<_>>(), who);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (writer, who);
    rest
}

/// Opens the pages of `[at, at + len)` that are no-access here, before
/// the kernel writes them for the title (which fails on such a page instead
/// of faulting), or the guards protect them; `Gone`: the memory changed,
/// the pages are forgotten.
pub(crate) fn settle(at: usize, len: usize, who: Who) {
    if TRAPPED.load(Ordering::Acquire) == 0 || len == 0 {
        return;
    }
    let opened: Vec<(usize, Trap)> = {
        let mut t = traps();
        let pages: Vec<(usize, Trap)> = t.range(at / PAGE..at.saturating_add(len).div_ceil(PAGE)).map(|(&p, &tr)| (p, tr)).collect();
        for &(page, tr) in &pages {
            t.remove(&page);
            if who != Who::Gone {
                open(page, &tr);
            }
        }
        TRAPPED.store(t.len(), Ordering::Release);
        pages
    };
    touched(opened, who);
}

/// Our own read or write of `[at, at + len)` through the kernel is about
/// to begin: its pages no-access here are opened, and made no-access again
/// when what this returns is dropped, once it is done. So our refreshes,
/// which read landed pages, do not hide the title's touches that come
/// after them.
pub(crate) fn ours(at: usize, len: usize) -> Ours {
    if TRAPPED.load(Ordering::Acquire) == 0 || len == 0 {
        return Ours(Vec::new());
    }
    let opened: Vec<(usize, Trap)> = {
        let mut t = traps();
        let pages: Vec<(usize, Trap)> = t.range(at / PAGE..at.saturating_add(len).div_ceil(PAGE)).map(|(&p, &tr)| (p, tr)).collect();
        for &(page, tr) in &pages {
            t.remove(&page);
            open(page, &tr);
        }
        TRAPPED.store(t.len(), Ordering::Release);
        pages
    };
    {
        let mut all = ranges();
        if let Some(map) = all.as_mut() {
            for (_, tr) in opened.iter().filter(|(_, tr)| !tr.writer) {
                if let Some(r) = map.get_mut(&tr.key) {
                    r.all.ours += 1;
                }
            }
        }
    }
    Ours(opened)
}

/// Pages [`ours`] opened, made no-access again when dropped (those whose
/// destination is not copied back for good by then), keeping the frame
/// they were landed in.
pub(crate) struct Ours(Vec<(usize, Trap)>);

impl Drop for Ours {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let back: Vec<Key> = {
            let all = ranges();
            let none = HashMap::new();
            let map = all.as_ref().unwrap_or(&none);
            self.0
                .iter()
                .filter(|(_, tr)| !tr.writer && map.get(&tr.key).is_none_or(|r| r.state.load(Ordering::Acquire) == state::BACK))
                .map(|(_, tr)| tr.key)
                .collect()
        };
        // Writer census pages whose watch ended meanwhile stay open.
        #[cfg(feature = "diagnostics")]
        let ended: Vec<usize> = self.0.iter().filter(|(p, tr)| tr.writer && !crate::writers::watching(*p)).map(|&(p, _)| p).collect();
        #[cfg(not(feature = "diagnostics"))]
        let ended: Vec<usize> = Vec::new();
        let mut t = traps();
        for &(page, tr) in &self.0 {
            if !tr.writer && back.contains(&tr.key) || tr.writer && ended.contains(&page) || t.contains_key(&page) {
                continue;
            }
            let at = page * PAGE;
            // (A writer census page unasked, as in `open`: asking Windows
            // walks the view's region, milliseconds in the title's big ones.)
            let now = if tr.writer {
                Some(tr.old)
            } else {
                query(at).map(|q| q.0)
            };
            let Some(now) = now else {
                continue;
            };
            // (As it was given back; else something else changed it since.)
            let mut was = 0;
            // SAFETY: a committed page of title memory, as before our call
            // (one that is not there any more fails the call).
            if now == tr.old && unsafe { VirtualProtect(at as *const _, PAGE, tr.armed, &mut was) } != 0 {
                t.insert(page, tr);
            }
        }
        TRAPPED.store(t.len(), Ordering::Release);
    }
}

/// A landing is about to write `[at, at + len)` through the title's own
/// address: its pages no-access here are opened, as landed again unread
/// (or, of a destination left on the card, opened by us).
pub(crate) fn again(at: usize, len: usize) {
    if TRAPPED.load(Ordering::Acquire) == 0 || len == 0 {
        return;
    }
    let opened: Vec<(usize, Trap)> = {
        let mut t = traps();
        let pages: Vec<(usize, Trap)> = t.range(at / PAGE..at.saturating_add(len).div_ceil(PAGE)).map(|(&p, &tr)| (p, tr)).collect();
        for &(page, tr) in &pages {
            t.remove(&page);
            open(page, &tr);
        }
        TRAPPED.store(t.len(), Ordering::Release);
        pages
    };
    let opened = writers_apart(opened, Who::Ours);
    let (left, unread): (Vec<_>, Vec<_>) = opened.into_iter().partition(|(_, tr)| tr.left);
    touched(left, Who::Ours);
    unread_by(unread.iter().map(|(_, tr)| tr.key));
}

fn unread_by(keys: impl Iterator<Item = Key>) {
    let mut all = ranges();
    let Some(map) = all.as_mut() else {
        return;
    };
    for key in keys {
        if let Some(r) = map.get_mut(&key) {
            r.all.unread += 1;
        }
    }
}

/// Destination `key` was declared written: `len` bytes (hashed and compared
/// on the card, or snapshotted).
pub(crate) fn declared(key: Key, facts: impl FnOnce() -> Facts, len: u64) {
    with_range(key, facts, |r| r.all.declared += len);
    tick();
}

/// Pages a landing may sample this frame: whether `block` is one of this
/// frame's, and room in the frame's budget for `n` pages.
fn sampled(block: usize, n: u64) -> bool {
    static FRAME: AtomicU64 = AtomicU64::new(0);
    static USED: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    if !(block as u64).wrapping_add(frame).is_multiple_of(stride()) {
        return false;
    }
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        USED.store(0, Ordering::Relaxed);
    }
    USED.fetch_add(n, Ordering::Relaxed) + n <= budget()
}

/// A piece landed into destination `key`: `fetched` bytes of it came from
/// the card (or the PC copy's compare), `changed` bytes went into title
/// memory, the merge took `ns`. `pages` are the 4 KiB pages it put new
/// bytes into; `beside`: through a view of ours (the title's address was
/// not touched, its pages no-access here stay so).
pub(crate) fn landed(key: Key, facts: impl FnOnce() -> Facts, fetched: u64, changed: u64, ns: u64, pages: &[usize], beside: bool) {
    // Landed again untouched, through a view of ours: still no-access.
    if beside && TRAPPED.load(Ordering::Acquire) != 0 && !pages.is_empty() {
        let frame = crate::frame::current();
        let mut again = 0u64;
        {
            let mut t = traps();
            for p in pages {
                if let Some(tr) = t.get_mut(p)
                    && !tr.left
                    && !tr.writer
                {
                    tr.frame = frame;
                    again += 1;
                }
            }
        }
        if again != 0 {
            with_range(key, facts_none, |r| r.all.unread += again);
        }
    }
    let (state, may_leave) = with_range(key, facts, |r| {
        r.all.landings += 1;
        r.all.fetched += fetched;
        r.all.changed += changed;
        r.all.merge_ns += ns;
        (r.state.clone(), r.facts.may_leave)
    });
    let s = state.load(Ordering::Acquire);
    // (Not with the other users of no-access landed pages.)
    let lands = !pages.is_empty() && s == state::LEARNING && !crate::land::lazy::on() && !crate::land::reads_on();
    if lands && sampled(pages[0] * PAGE / BLOCK, pages.len() as u64) {
        let pages: Vec<usize> = pages.iter().copied().filter(|&p| may_trap(p)).collect();
        let made = trap(&pages, key, false);
        if made != 0 {
            with_range(key, facts_none, |r| r.all.trapped += made);
        }
    }
    // Learned: unread often enough, never touched.
    if targeted_on() && may_leave && s == state::LEARNING {
        with_range(key, facts_none, |r| {
            if r.all.unread >= learn() && !r.all.touched() {
                r.state.store(state::LEAVING, Ordering::Release);
            }
        });
    }
    tick();
}

fn facts_none() -> Facts {
    Facts { wc: false, view: false, card: false, may_leave: false }
}

/// Destination `key`, declared written `len` bytes, whose state is `cell`:
/// whether what shaders write is left on the card. Leaving, its pages are
/// made a trip-wire first (none can be: copied back as before, for good).
pub(crate) fn leaves(key: Key, cell: &AtomicU8, len: u64) -> bool {
    match cell.load(Ordering::Acquire) {
        state::LEFT => {
            let rearm = with_range(key, facts_none, |r| {
                r.all.declared_left += len;
                std::mem::take(&mut r.rearm)
            });
            if !rearm.is_empty() {
                let mut pages = rearm;
                pages.sort_unstable();
                pages.dedup();
                pages.retain(|&p| may_trap(p));
                trap(&pages, key, true);
            }
            true
        }
        state::LEAVING => {
            let (start, end) = (key.0 as usize, (key.0 + key.1) as usize);
            // (Looked at again now: a block may have been guarded since.)
            if crate::watch::guarded(start, end) || !crate::inplace::shown_elsewhere(start, end).is_empty() {
                cell.store(state::BACK, Ordering::Release);
                return false;
            }
            let pages: Vec<usize> = (start / PAGE..end.div_ceil(PAGE)).filter(|&p| may_trap(p)).collect();
            trap(&pages, key, true);
            cell.store(state::LEFT, Ordering::Release);
            let frame = crate::frame::current();
            with_range(key, facts_none, |r| {
                r.left_at = frame;
                r.all.declared_left += len;
            });
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                address = format_args!("{start:#x}"),
                bytes = end - start,
                frame,
                "targeted copy-back (VICTORY_BACK_TARGETED): a range the title was never seen to touch is left on the card"
            );
            true
        }
        _ => false,
    }
}

/// Where our own code lies: from, to.
fn our_code() -> (usize, usize) {
    static OURS: OnceLock<(usize, usize)> = OnceLock::new();
    *OURS.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
        };
        const FLAGS: u32 = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        let mut module = std::ptr::null_mut();
        // SAFETY: an address of ours, and room for the answer.
        if unsafe { GetModuleHandleExW(FLAGS, our_code as *const u16, &mut module) } == 0 {
            return (0, 0);
        }
        let base = module as usize;
        // SAFETY: a loaded image's headers: e_lfanew at 0x3c, and in the
        // optional header (24 bytes after the signature) SizeOfImage at 56.
        let size = unsafe {
            let nt = base + std::ptr::read_unaligned((base + 0x3c) as *const u32) as usize;
            std::ptr::read_unaligned((nt + 24 + 56) as *const u32) as usize
        };
        (base, base + size)
    })
}

fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        our_code();
        // SAFETY: the handler only looks at the pages kept here.
        unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    });
}

/// Whether protection `p` lets a write (or, `!write`, a read) through.
fn allows(p: u32, write: bool) -> bool {
    if p == PAGE_NOACCESS || p == 0 {
        return false;
    }
    !write || matches!(p & 0xff, PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
}

unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    if TRAPPED.load(Ordering::Acquire) == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let (write, at) = (r.ExceptionInformation[0] == 1, r.ExceptionInformation[1]);
    let page = at / PAGE;
    let mut t = traps();
    #[cfg(feature = "diagnostics")]
    if t.get(&page).is_some_and(|tr| tr.writer) {
        // SAFETY: the system passes the exception being dispatched.
        return writer_fault(t, page, at, write, unsafe { &*(*info).ContextRecord });
    }
    let Some(trap) = t.remove(&page) else {
        drop(t);
        // Another thread opened it first: the access goes on if it can now.
        // Else it is another handler's (the guards', on a write).
        return if query(at).is_some_and(|q| allows(q.0, write)) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
    };
    let opened = open(page, &trap);
    TRAPPED.store(t.len(), Ordering::Release);
    drop(t);
    if !opened {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let (from, to) = our_code();
    let who = if (from..to).contains(&(r.ExceptionAddress as usize)) {
        Who::Ours
    } else if write {
        Who::Write
    } else {
        Who::Read
    };
    // A write by the title into a range left on the card: noted, so that the
    // next refresh takes it to the card (no guard or write watch sees it).
    if who == Who::Write && trap.left {
        crate::watch::title_wrote(page * PAGE, PAGE);
    }
    touched(vec![(page, trap)], who);
    EXCEPTION_CONTINUE_EXECUTION
}

/// A touch of a writer census page (`crate::writers`), `t` holding it. The
/// title's read makes it read-only (its writes still fault; the trap
/// stays); a write, a read that cannot be made so, or our own code's touch
/// gives it back what it had. What touched is told to the census after the
/// lock is let go (its own lock is never held around this file's).
#[cfg(feature = "diagnostics")]
fn writer_fault(
    mut t: MutexGuard<'static, BTreeMap<usize, Trap>>,
    page: usize,
    at: usize,
    write: bool,
    c: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
) -> i32 {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    let Some(&trap) = t.get(&page) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let rip = c.Rip as usize;
    let (from, to) = our_code();
    let ours = (from..to).contains(&rip);
    if !write && !ours && trap.armed == PAGE_NOACCESS {
        // (The caching modifiers kept: write-combined stays so.)
        let ro = PAGE_READONLY | (trap.old & !0xff);
        let mut was = 0;
        // SAFETY: a committed page of title memory kept here, made readable.
        if unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, ro, &mut was) } != 0 {
            if let Some(tr) = t.get_mut(&page) {
                tr.armed = ro;
            }
            drop(t);
            crate::writers::fault(page, at, false, rip, c.Rcx);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    t.remove(&page);
    let opened = open(page, &trap);
    TRAPPED.store(t.len(), Ordering::Release);
    drop(t);
    if !opened {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if ours {
        crate::writers::opened(&[page], Who::Ours);
    } else {
        crate::writers::fault(page, at, write, rip, c.Rcx);
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// Makes `pages` (in order) no-access for the writer census, `key` the
/// copy compared; the pages made so. Pages kept here already (by either
/// census) are left as they are, and not returned.
#[cfg(feature = "diagnostics")]
pub(crate) fn trap_writer(pages: &[usize], key: Key) -> Vec<usize> {
    let mut made = Vec::new();
    if pages.is_empty() {
        return made;
    }
    install();
    let frame = crate::frame::current();
    let mut t = traps();
    let mut i = 0;
    while i < pages.len() {
        let first = pages[i];
        if t.contains_key(&first) || !may_trap(first) {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < pages.len() && pages[end] == pages[end - 1] + 1 && !t.contains_key(&pages[end]) && may_trap(pages[end]) {
            end += 1;
        }
        let Some((old, len)) = query(first * PAGE) else {
            i = end;
            continue;
        };
        let end = end.min(i + len / PAGE).max(i + 1);
        let n = end - i;
        let mut was = 0;
        // SAFETY: committed pages of title memory; the handler gives each its
        // protection back at its first write (or our own code's touch).
        if old != PAGE_NOACCESS && unsafe { VirtualProtect((first * PAGE) as *const _, n * PAGE, PAGE_NOACCESS, &mut was) } != 0 {
            for page in first..first + n {
                t.insert(page, Trap { old, frame, key, left: false, writer: true, armed: PAGE_NOACCESS });
                made.push(page);
            }
        }
        i = end;
    }
    TRAPPED.store(t.len(), Ordering::Release);
    made
}

/// The writer census's `pages` kept here are given back what they had.
#[cfg(feature = "diagnostics")]
pub(crate) fn disarm_writer(pages: &[usize]) {
    if pages.is_empty() || TRAPPED.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut t = traps();
    for &page in pages {
        if t.get(&page).is_some_and(|tr| tr.writer)
            && let Some(tr) = t.remove(&page)
        {
            open(page, &tr);
        }
    }
    TRAPPED.store(t.len(), Ordering::Release);
}

/// The kind of a destination, for the 5 s line.
const KINDS: usize = 32;

fn kind_of(f: &Facts, len: u64) -> usize {
    let size = match len {
        0..0x1_0000 => 0,
        0x1_0000..0x10_0000 => 1,
        0x10_0000..0x100_0000 => 2,
        _ => 3,
    };
    usize::from(f.wc) + 2 * usize::from(f.view) + 4 * usize::from(f.card) + 8 * size
}

fn kind_name(k: usize) -> String {
    const SIZES: [&str; 4] = ["<64K", "<1M", "<16M", ">=16M"];
    format!(
        "{}/{}/{}/{}",
        if k & 1 != 0 { "wc" } else { "cached" },
        if k & 2 != 0 { "view" } else { "private" },
        if k & 4 != 0 { "card" } else { "pc" },
        SIZES[k >> 3]
    )
}

/// Every 5 s the kinds' line; every 60 s the top list.
fn tick() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(5);
    static NEXT_TOP: AtomicU64 = AtomicU64::new(60);
    static LINE_FRAME: AtomicU64 = AtomicU64::new(0);
    let secs = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let next = NEXT.load(Ordering::Relaxed);
    if secs < next || NEXT.compare_exchange(next, secs + 5, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(LINE_FRAME.swap(frame, Ordering::Relaxed)).max(1);
    let top = NEXT_TOP.load(Ordering::Relaxed);
    let top = secs >= top && NEXT_TOP.compare_exchange(top, secs + 60, Ordering::Relaxed, Ordering::Relaxed).is_ok();
    say(secs, frames, frame, top);
}

fn say(secs: u64, frames: u64, frame: u64, top: bool) {
    let mut kinds = [(0u64, Counts::default()); KINDS];
    let (mut left, mut left_bytes, mut learned) = (0u64, 0u64, 0u64);
    let mut interval_all = Counts::default();
    let mut rows: Vec<(Key, Facts, Counts, u64, u8)> = Vec::new();
    {
        let mut all = ranges();
        let Some(map) = all.as_mut() else {
            return;
        };
        for (&key, r) in map.iter_mut() {
            let i = r.all.since(&r.mark);
            r.mark = r.all;
            let s = r.state.load(Ordering::Relaxed);
            if s == state::LEFT {
                left += 1;
                left_bytes += key.1;
            }
            learned += u64::from(s == state::BACK);
            if i.landings + i.declared + i.declared_left == 0 {
                continue;
            }
            let k = &mut kinds[kind_of(&r.facts, key.1)];
            k.0 += 1;
            k.1.add(&i);
            interval_all.add(&i);
            if top {
                rows.push((key, r.facts, r.all, r.born, s));
            }
        }
    }
    let per = |n: u64| format!("{:.1}", n as f64 / frames as f64);
    let mbf = |b: u64| format!("{:.2}", b as f64 / frames as f64 / 1e6);
    let msf = |ns: u64| format!("{:.2}", ns as f64 / frames as f64 / 1e6);
    let line = |c: &Counts| {
        format!(
            "declared {} MB, left on card {} MB, landings {}, fetched {} MB, changed {} MB, merge {} ms, sampled pages {}, \
             unread {}, title reads {}, title writes {}, ours {}, kernel {}, stale {}",
            mbf(c.declared),
            mbf(c.declared_left),
            per(c.landings),
            mbf(c.fetched),
            mbf(c.changed),
            msf(c.merge_ns),
            per(c.trapped),
            per(c.unread),
            per(c.reads),
            per(c.writes),
            per(c.ours),
            per(c.kernel),
            per(c.stale),
        )
    };
    if census_on() {
        let parts: Vec<String> = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| k.0 != 0)
            .map(|(i, (n, c))| format!("{} [{n}]: {}", kind_name(i), line(c)))
            .collect();
        tracing::info!(
            secs,
            frames,
            all = line(&interval_all),
            kinds = parts.join("; "),
            "read-back census (VICTORY_READBACK_CENSUS): copy-back destinations by kind (wc/cached, view/private, \
             copy on the card/in the PC, size), a frame's average since the last line: bytes declared written (what \
             the card hashes and compares), fetched, changed, merge time; sampled pages and their first touch"
        );
    }
    if targeted_on() {
        tracing::info!(
            secs,
            left_now = left,
            left_mb = format!("{:.1}", left_bytes as f64 / 1e6),
            copied_back_for_good = learned,
            declared_left_mb_frame = mbf(interval_all.declared_left),
            stale_touches = interval_all.stale,
            "targeted copy-back (VICTORY_BACK_TARGETED): ranges left on the card (never seen touched by the title), \
             their declared writes a frame not hashed, compared or landed; stale = the title touched one left (it read \
             the last landing's bytes), copied back from then on"
        );
    }
    if top && census_on() {
        say_top(rows, frame);
    }
}

/// The 20 destinations whose landings cost most since the start; and what
/// was landed that nobody was seen to touch.
fn say_top(mut rows: Vec<(Key, Facts, Counts, u64, u8)>, frame: u64) {
    // Destinations sampled, never touched: what landing them cost.
    let (mut n, mut fetched, mut changed, mut ns) = (0u64, 0f64, 0f64, 0f64);
    for (_, _, c, born, _) in &rows {
        if c.trapped != 0 && !c.touched() {
            let f = frame.saturating_sub(*born).max(1) as f64;
            n += 1;
            fetched += c.fetched as f64 / f;
            changed += c.changed as f64 / f;
            ns += c.merge_ns as f64 / f;
        }
    }
    tracing::info!(
        destinations = rows.len(),
        never_touched = n,
        never_touched_fetched_mb_frame = format!("{:.2}", fetched / 1e6),
        never_touched_changed_mb_frame = format!("{:.2}", changed / 1e6),
        never_touched_merge_ms_frame = format!("{:.2}", ns / 1e6),
        "read-back census top: destinations sampled and never touched by the title (its CPU, or the kernel for it) and \
         what landing them costs a frame (over the frames since each was first seen); then the 20 whose landings \
         fetched most"
    );
    rows.sort_by_key(|(k, _, c, _, _)| (std::cmp::Reverse(c.fetched), k.0));
    for (rank, ((start, len), f, c, born, s)) in rows.into_iter().take(20).enumerate() {
        let frames = frame.saturating_sub(born).max(1) as f64;
        let ratio = c.declared as f64 / c.changed.max(1) as f64;
        tracing::info!(
            rank = rank + 1,
            address = format_args!("{start:#x}"),
            size_mb = format!("{:.2}", len as f64 / 1e6),
            kind = kind_name(kind_of(&f, len)),
            state = ["learning", "leaving", "left", "copied back"][usize::from(s.min(3))],
            declared_mb_frame = format!("{:.2}", c.declared as f64 / frames / 1e6),
            fetched_mb_frame = format!("{:.3}", c.fetched as f64 / frames / 1e6),
            changed_mb_frame = format!("{:.3}", c.changed as f64 / frames / 1e6),
            declared_per_changed = format!("{ratio:.0}"),
            merge_ms_frame = format!("{:.3}", c.merge_ns as f64 / frames / 1e6),
            sampled_pages = c.trapped,
            unread = c.unread,
            title_reads_frame = format!("{:.2}", c.reads as f64 / frames),
            title_writes = c.writes,
            kernel = c.kernel,
            ours = c.ours,
            frames_to_touch = format!("{:.1}", c.touch_frames as f64 / (c.reads + c.writes + c.kernel).max(1) as f64),
            never_touched = c.trapped != 0 && !c.touched(),
            recipe_candidate = c.reads + c.kernel != 0 && ratio >= 16.0,
            "read-back census top"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_have_names_and_sizes() {
        let f = Facts { wc: true, view: true, card: true, may_leave: false };
        assert_eq!(kind_name(kind_of(&f, 0x1000)), "wc/view/card/<64K");
        let f = Facts { wc: false, view: false, card: false, may_leave: false };
        assert_eq!(kind_name(kind_of(&f, 0x200_0000)), "cached/private/pc/>=16M");
        assert!(kind_of(&f, u64::MAX) < KINDS);
    }

    #[test]
    fn write_protections_are_told_apart() {
        assert!(allows(PAGE_READWRITE, true));
        assert!(allows(windows_sys::Win32::System::Memory::PAGE_READONLY, false));
        assert!(!allows(windows_sys::Win32::System::Memory::PAGE_READONLY, true));
        assert!(!allows(PAGE_NOACCESS, false));
    }
}
