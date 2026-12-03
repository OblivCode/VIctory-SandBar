//! Where the title's processor stores to the arena's pages land, and whether
//! it reads them back there (diagnostics feature only; both off by default;
//! measurements, with `VICTORY_PAGES_ON_CARD=1` and
//! `VICTORY_ARENA_DIRECT_CHECK=<N>`, whose guard faults name the writes).
//!
//! Why (RTX 3080, Series S, 2026-12-03, the writer-use run): the arena is the
//! card's view, one way, processor to card; every page of it is also shown
//! outside it (the title's processor view near 0x100000000), and the title
//! writes 25-42 MB a frame of arena pages through those views, long-lived
//! ones, caught today by `crate::watch`'s guards (`arena_cover`, ~440 faults
//! a frame). To put those stores on the card without guards or copies (the
//! way card pools hold the 185 MB reservation's range on resizable-BAR
//! memory), two things decide the way:
//!
//! - `VICTORY_TITLE_WRITE_PLACES=1`: the pages written so a frame
//!   ([`written`], from `super::homes`'s `outside_write`), grouped by the
//!   title's reservation they lie in (its `XMemVirtualAlloc`, [`reserved`]:
//!   base, size, kind, flags, protection and the title's code that asked).
//!   Every 5 s, a line per reservation: pages and MB a frame, the frames
//!   that wrote there, the distinct pages of the 5 s, how contiguous they are
//!   (runs of consecutive pages: count and largest), whether the physical
//!   pages behind them are one run of one section, the views
//!   (`XMemMapPhysicalPages` runs) they lie in, how much of a frame's pages
//!   the frame before wrote too (a ring rotates: low), and the busiest
//!   writing code. A page is counted once a frame at most (its first write
//!   after the guards closed it again); its MB are 64 KiB pages, an upper
//!   bound of the bytes.
//! - `VICTORY_TITLE_READS=<pages>` (`1`: 256; at most 4096): whether the
//!   title's processor reads those views. From `VICTORY_TITLE_READS_AFTER`
//!   seconds (90) after the start, every `VICTORY_TITLE_READS_EVERY` seconds
//!   (10), for `VICTORY_TITLE_READS_FRAMES` frames (4), a sample of half the
//!   pages written so (in the last 300 frames) and half the other pages
//!   outside the arena that show an arena page has one 4 KiB page each made
//!   no-access: the sixth of the 64 KiB page, never the first, whose
//!   protection `crate::watch` takes for the block's, as
//!   `crate::gpureads` does. Each touch faults ([`fault`]): it is counted as
//!   a load, store, read-modify-write or `lock`ed instruction, by whose code
//!   (the title's images, the C runtime, ours, other), the page is given its
//!   protection back for that one instruction (single step) and closed
//!   again. Counts are scaled by the 16 pages of a 64 KiB page. A line per
//!   window says the touches a frame by kind and group, how many sampled
//!   pages were read only, written only, both or neither, and the busiest
//!   reading code.
//!
//! The guards stay as they are: they protect whole 64 KiB blocks, so a
//! guard set or opened over a sampled page takes the probe's no-access with
//! it. Only a page read-write now is closed (when the window begins, after
//! each step, and every 2 ms of the window); a page the guards hold
//! read-only is left alone, so touches of written pages while guarded are
//! not seen. A store into a page that became read-only meanwhile faults
//! again once given its protection back, and is theirs (`crate::watch`'s
//! handler, after this one); a page closed under their handler's feet by
//! another thread's step is given back ([`rescue`]): the first run
//! (2026-12-03) closed read-only pages too, and three threads storing into
//! one such page died there. A kernel write into a sampled page
//! (`crate::watch::kernel_writing`), and our own or the title's questions
//! to Windows about one, open it and leave it out of the sample for good
//! ([`open_range`]).
//!
//! Not seen: a touch while the page is open for another thread's
//! instruction, the other 15 pages of each 64 KiB page (scaled), and loads
//! the kernel makes for the title.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, Once, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery,
};

/// A page of the title's.
const PAGE: usize = 64 << 10;
/// The unit made no-access, and which of a page's.
const SUB: usize = 4 << 10;
const SUB_INDEX: usize = 5;
const SCALE: f64 = (PAGE / SUB) as f64;
/// Sampled pages at most.
const MOST: usize = 4096;
/// Pages noted written between two looks at most.
const NOTED_MOST: usize = 1 << 16;

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// `VICTORY_TITLE_WRITE_PLACES=1` (diagnostics only).
fn places_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_TITLE_WRITE_PLACES").is_some_and(|v| v == "1"))
}

/// `VICTORY_TITLE_READS=<pages>` (diagnostics only): pages sampled, 0 off.
fn reads_pages() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if !cfg!(feature = "diagnostics") {
            return 0;
        }
        match number("VICTORY_TITLE_READS", 0) {
            0 => 0,
            1 => 256,
            n => (n as usize).min(MOST),
        }
    })
}

/// Either of the two.
pub(crate) fn on() -> bool {
    places_on() || reads_pages() != 0 || sites_on()
}

/// `VICTORY_TITLE_WRITE_SITES=1` (diagnostics only): the census of the
/// title's writing code ([`census`]).
fn sites_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_TITLE_WRITE_SITES").is_some_and(|v| v == "1"))
}

/// The thread that looks at each frame, started with the first note.
fn start() {
    static START: Once = Once::new();
    START.call_once(|| {
        if !super::homes::outside_writes_on() {
            tracing::warn!(
                "title views (VICTORY_TITLE_WRITE_PLACES, VICTORY_TITLE_READS): the title's writes outside the arena are named only with VICTORY_PAGES_ON_CARD=1 and VICTORY_ARENA_DIRECT_CHECK=<N>: nothing to say"
            );
        }
        let _ = std::thread::Builder::new().name("victory-title-views".into()).spawn(run);
    });
}

/// A reservation of the title's (`XMemVirtualAlloc`).
struct Reservation {
    kind: u32,
    flags: u64,
    protect: u32,
    /// The stack of the call, ours first.
    frames: [usize; 8],
}

/// By (base, bytes); nested ones (a placeholder split) apart.
static RESERVED: Mutex<BTreeMap<(usize, usize), Reservation>> = Mutex::new(BTreeMap::new());

/// The title's `XMemVirtualAlloc` gave it `[at, at + len)`.
pub(crate) fn reserved(at: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if !on() || len < PAGE {
        return;
    }
    start();
    let mut frames = [0usize; 8];
    // SAFETY: room for 8 frames; this thread's own stack.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            0,
            frames.len() as u32,
            frames.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        )
    };
    RESERVED.lock().unwrap_or_else(|e| e.into_inner()).insert((at, len), Reservation { kind, flags, protect, frames });
}

/// The innermost reservation that holds `at`.
fn reservation_of(r: &BTreeMap<(usize, usize), Reservation>, at: usize) -> Option<(usize, usize)> {
    r.range(..=(at, usize::MAX)).filter(|&(&(b, n), _)| at < b + n).map(|(&k, _)| k).min_by_key(|k| k.1)
}

/// The title's code that asked for a reservation: its first frame in an
/// image of the title's, else the first outside ours.
fn caller(frames: &[usize; 8]) -> String {
    let named: Vec<(usize, String)> = frames.iter().filter(|&&f| f != 0).map(|&f| (f, crate::copycount::code_at(f as u64))).collect();
    named
        .iter()
        .find(|(_, n)| n.starts_with("victory-image"))
        .or_else(|| named.iter().find(|(_, n)| !n.starts_with("victory.exe")))
        .map_or_else(|| "?".into(), |(_, n)| n.clone())
}

/// The pages written outside the arena since the last look: (page, code).
static NOTED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static NOTED_DROPPED: AtomicU64 = AtomicU64::new(0);

/// The title's code at `rip` wrote `at`, outside the arena, of a page the
/// card reads in it (`super::homes`'s `outside_write`, from the guards'
/// fault handler).
pub(crate) fn written(at: usize, rip: usize) {
    if !on() {
        return;
    }
    start();
    let mut n = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if n.len() < NOTED_MOST {
        n.push((at & !(PAGE - 1), rip));
    } else {
        NOTED_DROPPED.fetch_add(1, Relaxed);
    }
}

/// The frames of a 5 s line of [`places_on`].
#[derive(Default)]
struct Places {
    /// Frames begun in it (some may have written nothing).
    frames: u64,
    /// The pages each frame that wrote wrote, in order.
    sets: Vec<Vec<usize>>,
    /// Faults by (page, code).
    sites: HashMap<(usize, usize), u64>,
}

fn run() {
    let began = Instant::now();
    let mut last = crate::frame::current();
    let mut places = Places::default();
    let mut line_at = Instant::now();
    let mut reads = Reads::new(began);
    let mut census = Census::default();
    let mut census_at = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(1));
        let now = crate::frame::current();
        if now != last {
            let batch = std::mem::take(&mut *NOTED.lock().unwrap_or_else(|e| e.into_inner()));
            let mut set: Vec<usize> = batch.iter().map(|b| b.0).collect();
            set.sort_unstable();
            set.dedup();
            if places_on() {
                places.frames += now.saturating_sub(last);
                for &(page, rip) in &batch {
                    *places.sites.entry((page, rip)).or_default() += 1;
                }
                places.sets.push(set.clone());
            }
            reads.frame(now, &set);
            if sites_on() {
                census.frame(now.saturating_sub(last), &batch);
            }
            last = now;
        }
        if sites_on() && census_at.elapsed() >= Duration::from_secs(number("VICTORY_TITLE_WRITE_SITES_EVERY", 10)) {
            census_at = Instant::now();
            census.report();
        }
        reads.tick();
        if places_on() && line_at.elapsed() >= Duration::from_secs(5) {
            line_at = Instant::now();
            report_places(&std::mem::take(&mut places));
        }
    }
}

/// One reservation's part of a [`Places`].
#[derive(Default)]
struct Group {
    /// Per frame that wrote anywhere: its pages here.
    per_frame: Vec<Vec<usize>>,
    sites: HashMap<usize, u64>,
}

fn report_places(p: &Places) {
    let frames = p.frames.max(1) as f64;
    let mb = |pages: f64| pages * PAGE as f64 / 1e6;
    let union: BTreeSet<usize> = p.sets.iter().flatten().copied().collect();
    let reserved = RESERVED.lock().unwrap_or_else(|e| e.into_inner());
    let of: HashMap<usize, Option<(usize, usize)>> = union.iter().map(|&page| (page, reservation_of(&reserved, page))).collect();
    let mut groups: HashMap<Option<(usize, usize)>, Group> = HashMap::new();
    for (i, set) in p.sets.iter().enumerate() {
        for &page in set {
            let g = groups.entry(of[&page]).or_default();
            if g.per_frame.len() < i + 1 {
                g.per_frame.resize(i + 1, Vec::new());
            }
            g.per_frame[i].push(page);
        }
    }
    for (&(page, rip), &n) in &p.sites {
        if let Some(g) = groups.get_mut(&of[&page]) {
            *g.sites.entry(rip).or_default() += n;
        }
    }
    for g in groups.values_mut() {
        g.per_frame.resize(p.sets.len(), Vec::new());
    }
    let total: usize = p.sets.iter().map(Vec::len).sum();
    let mut order: Vec<(Option<(usize, usize)>, usize)> =
        groups.iter().map(|(k, g)| (*k, g.per_frame.iter().map(Vec::len).sum())).collect();
    order.sort_by_key(|o| std::cmp::Reverse(o.1));
    tracing::info!(
        "title write places (VICTORY_TITLE_WRITE_PLACES): {} frames, {:.1} pages written outside the arena a frame ({:.2} MB as 64 KiB pages), {} distinct pages ({:.1} MB) in {} reservations{}; by reservation, most first:",
        p.frames,
        total as f64 / frames,
        mb(total as f64 / frames),
        union.len(),
        mb(union.len() as f64),
        groups.len(),
        match NOTED_DROPPED.swap(0, Relaxed) {
            0 => String::new(),
            n => format!(" ({n} faults past the table)"),
        }
    );
    for (i, &(key, pages)) in order.iter().enumerate().take(12) {
        let g = &groups[&key];
        let what = match key.and_then(|k| reserved.get(&k).map(|r| (k, r))) {
            Some(((base, len), r)) => format!(
                "{base:#x}+{:#x} ({:.1} MiB) kind {:#x} flags {:#x} protect {:#x} by {}",
                len,
                len as f64 / f64::from(1 << 20),
                r.kind,
                r.flags,
                r.protect,
                caller(&r.frames)
            ),
            None => "in no reservation noted".into(),
        };
        let distinct: Vec<usize> = g.per_frame.iter().flatten().copied().collect::<BTreeSet<_>>().into_iter().collect();
        // Runs of consecutive pages; and runs whose physical pages follow
        // each other in one section too.
        let (mut runs, mut longest, mut run, mut section_runs, mut sections, mut views) =
            (0usize, 0usize, 0usize, 0usize, HashSet::new(), HashMap::new());
        let mut before: Option<(usize, Option<(usize, u64)>)> = None;
        for &page in &distinct {
            let shown = crate::inplace::page_at(page);
            if let Some((section, _)) = shown {
                sections.insert(section);
            }
            if let Some((start, len, _, _)) = crate::inplace::view_of(page) {
                views.insert(start, len);
            }
            let next = before.is_some_and(|(b, _)| b + PAGE == page);
            let follows = next
                && matches!((before.and_then(|b| b.1), shown), (Some((s0, o0)), Some((s1, o1))) if s0 == s1 && o0 + PAGE as u64 == o1);
            if next {
                run += 1;
            } else {
                runs += 1;
                run = 1;
            }
            if !follows {
                section_runs += 1;
            }
            longest = longest.max(run);
            before = Some((page, shown));
        }
        let wrote = g.per_frame.iter().filter(|f| !f.is_empty()).count();
        // Of a frame's pages, those the frame before wrote too.
        let (mut again, mut of_all) = (0usize, 0usize);
        for w in g.per_frame.windows(2) {
            let prev: HashSet<usize> = w[0].iter().copied().collect();
            again += w[1].iter().filter(|p| prev.contains(p)).count();
            of_all += w[1].len();
        }
        let mut seen: HashMap<usize, usize> = HashMap::new();
        for &page in g.per_frame.iter().flatten() {
            *seen.entry(page).or_default() += 1;
        }
        let steady = seen.values().filter(|&&n| n * 2 >= g.per_frame.len().max(1)).count();
        let once = seen.values().filter(|&&n| n == 1).count();
        let mut sites: Vec<(usize, u64)> = g.sites.iter().map(|(&r, &n)| (r, n)).collect();
        sites.sort_by_key(|s| std::cmp::Reverse(s.1));
        let sites: Vec<String> = sites.iter().take(3).map(|&(rip, n)| format!("{} x{n}", crate::copycount::code_at(rip as u64))).collect();
        let largest_view = views.values().copied().max().unwrap_or(0);
        tracing::info!(
            "  [{i}] {what}: {:.1} pages a frame ({:.2} MB), written in {wrote} of {} frames; {} distinct pages ({:.1} MB), {runs} runs of consecutive pages (largest {longest}, {:.1} MB), {section_runs} runs of one section's consecutive pages over {} sections, in {} views (largest {:.1} MB); of a frame's pages {:.0}% written the frame before too; {steady} pages written in half the frames or more, {once} once; by {}",
            pages as f64 / frames,
            mb(pages as f64 / frames),
            g.per_frame.len(),
            distinct.len(),
            mb(distinct.len() as f64),
            mb(longest as f64),
            sections.len(),
            views.len(),
            largest_view as f64 / 1e6,
            100.0 * again as f64 / of_all.max(1) as f64,
            sites.join(", ")
        );
        // A large reservation (the title's 16 GiB processor view, 2026-12-03)
        // by 256 MiB parts: whether the writes keep to a few.
        if key.is_some_and(|k| k.1 > 1 << 30) {
            const PART: usize = 256 << 20;
            let mut parts: BTreeMap<usize, (usize, HashSet<usize>, HashMap<usize, u64>)> = BTreeMap::new();
            for &page in g.per_frame.iter().flatten() {
                let e = parts.entry(page / PART).or_default();
                e.0 += 1;
                e.1.insert(page);
            }
            for (&(page, rip), &n) in &p.sites {
                if of[&page] == key
                    && let Some(e) = parts.get_mut(&(page / PART))
                {
                    *e.2.entry(rip).or_default() += n;
                }
            }
            let mut parts: Vec<_> = parts.into_iter().collect();
            parts.sort_by_key(|e| std::cmp::Reverse(e.1.0));
            let named: Vec<String> = parts
                .iter()
                .take(10)
                .map(|(part, (n, distinct, rips))| {
                    let top = rips.iter().max_by_key(|e| *e.1).map_or_else(|| "?".into(), |(&rip, _)| crate::copycount::code_at(rip as u64));
                    format!("{:#x}: {:.1} pages a frame, {} distinct, mostly {top}", part * PART, *n as f64 / frames, distinct.len())
                })
                .collect();
            tracing::info!("  [{i}] by 256 MiB parts ({} written), most first: [{}]", parts.len(), named.join("; "));
        }
    }
}

/// A sampled 4 KiB page ([`reads_pages`]).
struct Slot {
    /// 0: written outside the arena lately; 1: not.
    group: u8,
    /// Its protection to give back (the guards' may change it meanwhile).
    prot: AtomicU32,
    /// Its counters' index, and the window it was sampled for.
    index: u32,
    window: u32,
}

/// By address of the 4 KiB page. Kept after their window: a page left
/// closed by a step that ended after it is opened at its next touch.
static SAMPLE: RwLock<BTreeMap<usize, Slot>> = RwLock::new(BTreeMap::new());
/// Whether any page was ever sampled (fast way out of [`open_range`]).
static ANY: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static WINDOW: AtomicU32 = AtomicU32::new(0);
/// Per sampled page of the window: loads, stores (a read-modify-write both).
static PAGE_N: [[AtomicU32; 2]; MOST] = [const { [const { AtomicU32::new(0) }; 2] }; MOST];
const KINDS: [&str; 4] = ["loads", "stores", "read-modify-writes", "locked"];
const WHO: [&str; 4] = ["title", "C runtime", "ours", "other"];
/// By group, kind, whose code.
static COUNTS: [[[AtomicU64; 4]; 4]; 2] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 4] }; 2];
/// Reading instructions (loads, read-modify-writes, locked): by code, per group.
static READ_SITES: Mutex<Option<HashMap<usize, [u64; 2]>>> = Mutex::new(None);
/// Sampled pages left out for good (a kernel write, a question to Windows).
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Pages opened for the instruction being stepped.
    static OPEN: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

fn protect(at: usize, prot: u32) -> Option<u32> {
    let mut was = 0;
    // SAFETY: a committed 4 KiB page of the title's, sampled by us.
    (unsafe { VirtualProtect(at as *const _, SUB, prot, &mut was) } != 0).then_some(was)
}

/// The probe's part of an exception: `true` if it was ours (the access is
/// made again). From our own handler, first in line, and from the top of
/// `crate::watch`'s, whichever runs first.
pub(crate) fn fault(info: *mut EXCEPTION_POINTERS) -> bool {
    if !ANY.load(Relaxed) {
        return false;
    }
    // SAFETY: the system's pointers for this exception.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode == EXCEPTION_SINGLE_STEP as NTSTATUS {
        let pages = OPEN.with_borrow_mut(std::mem::take);
        if pages.is_empty() {
            return false;
        }
        if ACTIVE.load(Relaxed) {
            let window = WINDOW.load(Relaxed);
            let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
            for p in pages {
                // (Not if the guards took it meanwhile: theirs then.)
                if let Some(slot) = sample.get(&p).filter(|s| s.window == window) {
                    close_open(p, slot);
                }
            }
        }
        context.EFlags &= !0x100;
        return true;
    }
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || record.NumberParameters < 2 {
        return false;
    }
    let (kind, at) = (record.ExceptionInformation[0], record.ExceptionInformation[1]);
    let page = at & !(SUB - 1);
    let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
    let Some(slot) = sample.get(&page) else {
        return false;
    };
    let Some(m) = query(page).filter(|m| m.State == MEM_COMMIT) else {
        return false;
    };
    if m.Protect != PAGE_NOACCESS {
        // Open: a store into a page the guards hold read-only is theirs;
        // else another thread's step opened it meanwhile.
        return !(kind == 1 && m.Protect != PAGE_READWRITE);
    }
    let prot = slot.prot.load(Relaxed);
    if !ACTIVE.load(Relaxed) || slot.window != WINDOW.load(Relaxed) {
        // Left closed after its window: opened, not counted.
        let _ = protect(page, prot);
        return true;
    }
    let rip = context.Rip as usize;
    let (lock, rmw) = crate::gpureads::decode(rip);
    let k = if lock {
        3
    } else if rmw {
        2
    } else if kind == 1 {
        1
    } else {
        0
    };
    let w = crate::gpureads::who(rip);
    let group = usize::from(slot.group);
    COUNTS[group][k][w].fetch_add(1, Relaxed);
    let n = &PAGE_N[slot.index as usize];
    if k != 1 {
        n[0].fetch_add(1, Relaxed);
        if let Ok(mut sites) = READ_SITES.try_lock() {
            sites.get_or_insert_with(HashMap::new).entry(rip).or_default()[group] += 1;
        }
    }
    if k != 0 {
        n[1].fetch_add(1, Relaxed);
    }
    let _ = protect(page, prot);
    OPEN.with_borrow_mut(|o| {
        if !o.contains(&page) {
            o.push(page);
        }
    });
    context.EFlags |= 0x100;
    true
}

/// Closes sampled page `p` if it is read-write now (the guards' read-only
/// pages are left alone: a store there is theirs to take, and a no-access
/// page under their handler's feet would be a fault nobody takes). The
/// protection is looked at first, and given back if the guards changed it
/// between the look and the change.
fn close_open(p: usize, slot: &Slot) -> bool {
    if !query(p).is_some_and(|m| m.State == MEM_COMMIT && m.Protect == PAGE_READWRITE) {
        return false;
    }
    match protect(p, PAGE_NOACCESS) {
        Some(PAGE_READWRITE) => {
            slot.prot.store(PAGE_READWRITE, Relaxed);
            true
        }
        Some(was) => {
            let _ = protect(p, was);
            false
        }
        None => false,
    }
}

/// `crate::watch`'s handler is about to give up on a store at `at` it
/// found neither guarded nor writable: if that is a sampled page the probe
/// closed meanwhile (another thread's step closed it again while this one
/// was in the guards' handler), it is given its protection back and the
/// store made again.
pub(crate) fn rescue(at: usize) -> bool {
    if !ANY.load(Relaxed) {
        return false;
    }
    let page = at & !(SUB - 1);
    let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
    let Some(slot) = sample.get(&page) else {
        return false;
    };
    if !query(page).is_some_and(|m| m.State == MEM_COMMIT && m.Protect == PAGE_NOACCESS) {
        return false;
    }
    RESCUED.fetch_add(1, Relaxed);
    protect(page, slot.prot.load(Relaxed)).is_some()
}

/// [`rescue`]s since the start.
static RESCUED: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn on_exception(info: *mut EXCEPTION_POINTERS) -> i32 {
    if fault(info) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH }
}

/// The kernel is about to write `[at, at + len)`, or we or the title ask
/// Windows about it: sampled pages there are opened and left out for good.
pub(crate) fn open_range(at: usize, len: usize) {
    if !ANY.load(Relaxed) || len == 0 {
        return;
    }
    let (from, to) = (at & !(SUB - 1), at.saturating_add(len));
    if SAMPLE.read().unwrap_or_else(|e| e.into_inner()).range(from..to).next().is_none() {
        return;
    }
    let mut sample = SAMPLE.write().unwrap_or_else(|e| e.into_inner());
    let pages: Vec<usize> = sample.range(from..to).map(|(&p, _)| p).collect();
    for p in pages {
        if let Some(slot) = sample.remove(&p)
            && query(p).is_some_and(|m| m.State == MEM_COMMIT && m.Protect == PAGE_NOACCESS)
        {
            let _ = protect(p, slot.prot.load(Relaxed));
        }
        LEFT_OUT.fetch_add(1, Relaxed);
    }
}

/// [`reads_pages`]'s windows, driven by [`run`].
struct Reads {
    /// Pages written outside the arena: the frame they last were.
    recent: HashMap<usize, u64>,
    /// Ever written so.
    ever: HashSet<usize>,
    next: Instant,
    /// The window open: its first frame, the pages closed (address, group),
    /// candidates per group, when last closed again.
    open: Option<(u64, Vec<(usize, u8)>, [usize; 2], Instant)>,
    /// Closed again after the guards took the no-access (since the window began).
    lost: u64,
}

impl Reads {
    fn new(began: Instant) -> Reads {
        Reads {
            recent: HashMap::new(),
            ever: HashSet::new(),
            next: began + Duration::from_secs(number("VICTORY_TITLE_READS_AFTER", 90)),
            open: None,
            lost: 0,
        }
    }

    fn frame(&mut self, now: u64, written: &[usize]) {
        if reads_pages() == 0 {
            return;
        }
        for &p in written {
            self.recent.insert(p, now);
            self.ever.insert(p);
        }
        self.recent.retain(|_, &mut f| f + 300 >= now);
        if let Some((first, ..)) = &self.open
            && now >= first + number("VICTORY_TITLE_READS_FRAMES", 4).max(1)
        {
            self.close(now);
        } else if self.open.is_none() && Instant::now() >= self.next {
            self.begin(now);
        }
    }

    /// Between frames: pages whose no-access the guards took are closed again.
    fn tick(&mut self) {
        let Some((_, pages, _, at)) = &mut self.open else {
            return;
        };
        if at.elapsed() < Duration::from_millis(2) {
            return;
        }
        *at = Instant::now();
        let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
        let window = WINDOW.load(Relaxed);
        for &(p, _) in pages.iter() {
            if let Some(slot) = sample.get(&p).filter(|s| s.window == window)
                && close_open(p, slot)
            {
                self.lost += 1;
            }
        }
    }

    fn begin(&mut self, now: u64) {
        let Some((lo, hi)) = super::range() else {
            self.next = Instant::now() + Duration::from_secs(1);
            return;
        };
        let written: Vec<usize> = {
            let mut w: Vec<usize> = self.recent.keys().copied().collect();
            w.sort_unstable();
            w
        };
        let other: Vec<usize> = crate::inplace::shown_outside_of(lo, hi).into_iter().filter(|p| !self.ever.contains(p)).collect();
        let window = WINDOW.fetch_add(1, Relaxed) + 1;
        let half = reads_pages().div_ceil(2);
        // Evenly through each group, from a place that moves with the window.
        let pick = |all: &[usize]| -> Vec<usize> {
            if all.len() <= half {
                return all.to_vec();
            }
            let step = all.len() / half;
            let from = window as usize % step.max(1);
            all.iter().skip(from).step_by(step).take(half).copied().collect()
        };
        let mut chosen: Vec<(usize, u8, u32)> = Vec::new();
        for (group, pages) in [(0u8, pick(&written)), (1u8, pick(&other))] {
            for page in pages {
                let p = page + SUB_INDEX * SUB;
                if let Some(m) = query(p)
                    && m.State == MEM_COMMIT
                    && matches!(m.Protect, PAGE_READONLY | PAGE_READWRITE)
                {
                    chosen.push((p, group, m.Protect));
                }
            }
        }
        for n in PAGE_N.iter().take(chosen.len()) {
            n[0].store(0, Relaxed);
            n[1].store(0, Relaxed);
        }
        for g in &COUNTS {
            for k in g {
                for w in k {
                    w.store(0, Relaxed);
                }
            }
        }
        READ_SITES.lock().unwrap_or_else(|e| e.into_inner()).take();
        {
            let mut sample = SAMPLE.write().unwrap_or_else(|e| e.into_inner());
            for (i, &(p, group, prot)) in chosen.iter().enumerate() {
                sample.insert(p, Slot { group, prot: AtomicU32::new(prot), index: i as u32, window });
            }
        }
        static HANDLER: Once = Once::new();
        // SAFETY: a handler of ours, first in line, for the process's life.
        HANDLER.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(on_exception));
        });
        ANY.store(true, Relaxed);
        ACTIVE.store(true, Relaxed);
        {
            let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
            for &(p, _, _) in &chosen {
                if let Some(slot) = sample.get(&p) {
                    close_open(p, slot);
                }
            }
        }
        self.lost = 0;
        self.open = Some((now, chosen.iter().map(|c| (c.0, c.1)).collect(), [written.len(), other.len()], Instant::now()));
    }

    fn close(&mut self, now: u64) {
        let Some((first, pages, candidates, _)) = self.open.take() else {
            return;
        };
        ACTIVE.store(false, Relaxed);
        // (Steps under way end first.)
        std::thread::sleep(Duration::from_millis(50));
        let window = WINDOW.load(Relaxed);
        {
            let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
            for &(p, _) in &pages {
                if let Some(slot) = sample.get(&p).filter(|s| s.window == window)
                    && query(p).is_some_and(|m| m.State == MEM_COMMIT && m.Protect == PAGE_NOACCESS)
                {
                    let _ = protect(p, slot.prot.load(Relaxed));
                }
            }
        }
        let frames = now.saturating_sub(first).max(1) as f64;
        // Per group: pages sampled, read only, written only, both, neither.
        let mut pages_by = [[0usize; 5]; 2];
        {
            let sample = SAMPLE.read().unwrap_or_else(|e| e.into_inner());
            for &(p, group) in &pages {
                let g = &mut pages_by[usize::from(group)];
                g[0] += 1;
                let Some(slot) = sample.get(&p).filter(|s| s.window == window) else {
                    continue;
                };
                let n = &PAGE_N[slot.index as usize];
                let (r, w) = (n[0].load(Relaxed), n[1].load(Relaxed));
                g[match (r > 0, w > 0) {
                    (true, false) => 1,
                    (false, true) => 2,
                    (true, true) => 3,
                    (false, false) => 4,
                }] += 1;
            }
        }
        let names = ["written outside the arena lately", "not written so"];
        let groups: Vec<String> = (0..2)
            .map(|g| {
                let c: Vec<Vec<u64>> = COUNTS[g].iter().map(|k| k.iter().map(|w| w.load(Relaxed)).collect()).collect();
                let parts: Vec<String> = (0..4)
                    .map(|k| {
                        let by: Vec<String> = (0..4)
                            .filter(|&w| c[k][w] > 0)
                            .map(|w| format!("{} {:.0}", WHO[w], c[k][w] as f64 * SCALE / frames))
                            .collect();
                        format!(
                            "{} {:.0} ({})",
                            KINDS[k],
                            c[k].iter().sum::<u64>() as f64 * SCALE / frames,
                            if by.is_empty() { "-".into() } else { by.join(", ") }
                        )
                    })
                    .collect();
                let [sampled, read, wrote, both, neither] = pages_by[g];
                // Of the group's pages (all candidates), those read in the window.
                let share = (read + both) as f64 / sampled.max(1) as f64;
                format!(
                    "{}: {sampled} of {} pages sampled, {read} read only, {wrote} written only, {both} both, {neither} untouched (so ~{:.0} pages, {:.1} MB, of the group read in the window); touches a frame, scaled to 64 KiB pages: {}",
                    names[g],
                    candidates[g],
                    share * candidates[g] as f64,
                    share * candidates[g] as f64 * PAGE as f64 / 1e6,
                    parts.join("; ")
                )
            })
            .collect();
        let sites = READ_SITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut sites: Vec<(usize, [u64; 2])> = sites.into_iter().collect();
        sites.sort_by_key(|s| std::cmp::Reverse(s.1[0] + s.1[1]));
        let top: Vec<String> = sites
            .iter()
            .take(12)
            .map(|&(rip, [a, b])| format!("{} ({}) {a}/{b}", crate::copycount::code_at(rip as u64), WHO[crate::gpureads::who(rip)]))
            .collect();
        tracing::info!(
            "title reads (VICTORY_TITLE_READS): window {window}, {frames:.0} frames, a 4 KiB page of each 64 KiB page sampled made no-access; {} closed again when read-write (the guards' read-only pages are left alone), {} left out (kernel writes, questions to Windows) and {} given back to a store the guards' handler gave up on since the start; {}; busiest reading code (written lately / not): [{}]",
            self.lost,
            LEFT_OUT.load(Relaxed),
            RESCUED.load(Relaxed),
            groups.join("; "),
            top.join(", ")
        );
        self.next = Instant::now() + Duration::from_secs(number("VICTORY_TITLE_READS_EVERY", 10));
    }
}

// The census of the title's writing code (`VICTORY_TITLE_WRITE_SITES=1`).
//
// Whether hooking the title's writers is practical: at each place in its
// code that stores into an arena page through a view outside the arena, the
// store would also put the bytes into the page's home on the card. Practical
// only if few places make nearly all the bytes. For each place that faults
// so (the guards' first store into a page after it was closed again,
// `super::homes`'s `outside_write`): its faults and distinct pages a frame;
// what the instruction is and how many bytes one store writes (decoded where
// it faulted: `crate::titlewrite`'s decoder, `rep movs`/`stos` with the count
// left in `rcx`, EVEX by its length bits); the code one call up (the
// return address, by the images' unwind data), to name the callers of copy
// routines; and the faults at the same place on other guarded memory (code
// that also writes elsewhere). The bytes: a sample of the pages a place
// opens (`VICTORY_TITLE_WRITE_SITES_SNAPS` a frame at most, 64; two per
// place) is copied before its store, and compared a full frame later: the
// bytes and 64-byte lines that changed, over the faults on that page
// meanwhile, give bytes per fault; times the place's faults, its bytes a
// frame. Bytes stored with the value already there are not seen, and other
// places' stores into the same page in that time count for the one that
// opened it. Every `VICTORY_TITLE_WRITE_SITES_EVERY` seconds (10): the
// places by faults, and how much the first 1, 3, 5, 10 and 20 cover.

/// A place in the code that wrote arena pages outside the arena.
#[derive(Default)]
struct Site {
    /// Since the start: what it is, and the bytes one store writes (0: not known).
    kind: &'static str,
    size: usize,
    /// Since the last line.
    faults: u64,
    /// `rep` string stores: the bytes the copy had left at the fault.
    rep_bytes: u64,
    callers: HashMap<usize, u64>,
    snaps: u64,
    changed: u64,
    lines: u64,
    span_faults: u64,
}

static SITES: Mutex<Option<HashMap<usize, Site>>> = Mutex::new(None);
/// Faults on other guarded memory, by code.
static OTHER: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// A page as it was before a place's store.
struct Snap {
    page: usize,
    rip: usize,
    shown: Option<(usize, u64)>,
    frame: u64,
    data: Box<[u8]>,
    /// Faults on the page since (this one included).
    faults: u64,
}

static SNAPS: Mutex<Vec<Snap>> = Mutex::new(Vec::new());

/// What the store at the start of `code` is, and the bytes one writes.
fn kind_of(code: &[u8], c: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> (&'static str, usize) {
    let mut i = 0;
    let (mut rep, mut narrow, mut wide) = (false, false, false);
    while i < code.len() {
        match code[i] {
            0xf2 | 0xf3 => rep = true,
            0x66 => narrow = true,
            0x67 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 | 0xf0 => {}
            _ => break,
        }
        i += 1;
    }
    if code.get(i).is_some_and(|b| b & 0xf0 == 0x40) {
        wide = code[i] & 8 != 0;
        i += 1;
    }
    let Some(&op) = code.get(i) else {
        return ("unknown", 0);
    };
    let words = if wide {
        8
    } else if narrow {
        2
    } else {
        4
    };
    match op {
        0xa4 => return (if rep { "rep movsb" } else { "movsb" }, 1),
        0xa5 => return (if rep { "rep movs" } else { "movs" }, words),
        0xaa => return (if rep { "rep stosb" } else { "stosb" }, 1),
        0xab => return (if rep { "rep stos" } else { "stos" }, words),
        0x62 => return ("vector store (evex)", 16 << code.get(i + 3).map_or(0, |b| b >> 5 & 3)),
        _ => {}
    }
    let Some(size) = crate::titlewrite::store_size(code, c) else {
        return ("other", 0);
    };
    let kind = match op {
        0xc4 | 0xc5 => "vector store (vex)",
        0x0f => match code.get(i + 1) {
            Some(0x11 | 0x29 | 0x7f | 0xe7 | 0x13 | 0x17 | 0xd6 | 0x7e) => "vector store (sse)",
            Some(0xc3) => "movnti",
            _ => "read-modify-write",
        },
        0x88 | 0x89 | 0xc6 | 0xc7 => "mov",
        _ => "read-modify-write",
    };
    (kind, size)
}

/// Snapshots pending at most.
fn snaps_most() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| number("VICTORY_TITLE_WRITE_SITES_SNAPS", 64) as usize)
}

/// The guards' handler: the title's store in `context` at `at` faulted on a
/// view outside the arena of a page the card reads (`super::homes`'s
/// `outside_write` counted it).
pub(crate) fn census(context: *const windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, at: usize) {
    if !sites_on() || context.is_null() {
        return;
    }
    // SAFETY: the context the system passed for the faulting thread.
    let c = unsafe { &*context };
    let rip = c.Rip as usize;
    let page = at & !(PAGE - 1);
    let mut frames = [0usize; 2];
    let n = super::probe::walk(context, &mut frames);
    let caller = if n == 2 { frames[1] } else { 0 };
    {
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let site = sites.get_or_insert_with(HashMap::new).entry(rip).or_default();
        if site.kind.is_empty() {
            let mut code = [0u8; 15];
            (site.kind, site.size) = if crate::host::read_into(rip as *const u8, &mut code) { kind_of(&code, c) } else { ("not read", 0) };
        }
        site.faults += 1;
        if site.kind.starts_with("rep") {
            site.rep_bytes += c.Rcx.saturating_mul(site.size as u64);
        }
        if caller != 0 && (site.callers.len() < 16 || site.callers.contains_key(&caller)) {
            *site.callers.entry(caller).or_default() += 1;
        }
    }
    let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = snaps.iter_mut().find(|s| s.page == page) {
        s.faults += 1;
        return;
    }
    if snaps.len() < snaps_most() && snaps.iter().filter(|s| s.rip == rip).count() < 2 {
        let mut data = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into(page as *const u8, &mut data) {
            snaps.push(Snap { page, rip, shown: crate::inplace::page_at(page), frame: crate::frame::current(), data, faults: 1 });
        }
    }
}

/// The guards' handler: the title's code at `rip` faulted on other guarded
/// memory.
pub(crate) fn other_write(rip: usize) {
    if !sites_on() {
        return;
    }
    if let Ok(mut o) = OTHER.try_lock() {
        *o.get_or_insert_with(HashMap::new).entry(rip).or_default() += 1;
    }
}

/// The census between two lines, in [`run`].
#[derive(Default)]
struct Census {
    frames: u64,
    /// By code: the sum over frames of its distinct pages.
    pages: HashMap<usize, u64>,
}

impl Census {
    fn frame(&mut self, frames: u64, batch: &[(usize, usize)]) {
        self.frames += frames;
        let set: HashSet<(usize, usize)> = batch.iter().map(|&(page, rip)| (rip, page)).collect();
        for (rip, _) in set {
            *self.pages.entry(rip).or_default() += 1;
        }
        // Snapshots a full frame old are compared.
        let now = crate::frame::current();
        let due: Vec<Snap> = {
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (due, keep): (Vec<Snap>, Vec<Snap>) = std::mem::take(&mut *snaps).into_iter().partition(|s| s.frame + 2 <= now);
            *snaps = keep;
            due
        };
        let mut now_bytes = vec![0u8; PAGE];
        let mut results = Vec::with_capacity(due.len());
        for s in due {
            if crate::inplace::page_at(s.page) != s.shown || !crate::host::read_into(s.page as *const u8, &mut now_bytes) {
                continue;
            }
            let changed = now_bytes.iter().zip(s.data.iter()).filter(|(a, b)| a != b).count() as u64;
            let lines = now_bytes.chunks(64).zip(s.data.chunks(64)).filter(|(a, b)| a != b).count() as u64;
            results.push((s.rip, changed, lines, s.faults));
        }
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let sites = sites.get_or_insert_with(HashMap::new);
        for (rip, changed, lines, faults) in results {
            let s = sites.entry(rip).or_default();
            s.snaps += 1;
            s.changed += changed;
            s.lines += lines;
            s.span_faults += faults;
        }
    }

    fn report(&mut self) {
        let frames = self.frames.max(1) as f64;
        let other = OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut guard = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let sites = guard.get_or_insert_with(HashMap::new);
        let (all_changed, all_span) = sites.values().fold((0u64, 0u64), |a, s| (a.0 + s.changed, a.1 + s.span_faults));
        let mean = all_changed as f64 / all_span.max(1) as f64;
        // Bytes per fault: the place's own sample, else the mean of all.
        let per_fault = |s: &Site| if s.span_faults > 0 { s.changed as f64 / s.span_faults as f64 } else { mean };
        let mut rows: Vec<(usize, &Site)> = sites.iter().filter(|(_, s)| s.faults > 0).map(|(&r, s)| (r, s)).collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.faults));
        let faults: u64 = rows.iter().map(|r| r.1.faults).sum();
        let bytes: Vec<f64> = rows.iter().map(|r| r.1.faults as f64 * per_fault(r.1)).collect();
        let all_bytes: f64 = bytes.iter().sum();
        let cover: Vec<String> = [1usize, 3, 5, 10, 20]
            .iter()
            .map(|&n| {
                let f: u64 = rows.iter().take(n).map(|r| r.1.faults).sum();
                let b: f64 = bytes.iter().take(n).sum();
                format!("top {n}: {:.1}% of faults, ~{:.1}% of bytes", 100.0 * f as f64 / faults.max(1) as f64, 100.0 * b / all_bytes.max(1.0))
            })
            .collect();
        tracing::info!(
            "title write sites (VICTORY_TITLE_WRITE_SITES): {} frames, {:.1} faults a frame on arena pages outside the arena by {} places ({} seen since the start), ~{:.2} MB changed a frame (pages compared a frame after the fault: {:.0} bytes, {:.0} lines of 64 a fault); {}",
            self.frames,
            faults as f64 / frames,
            rows.len(),
            sites.len(),
            all_bytes / frames / 1e6,
            mean,
            sites.values().map(|s| s.lines).sum::<u64>() as f64 / all_span.max(1) as f64,
            cover.join("; ")
        );
        for (i, (rip, s)) in rows.iter().take(20).enumerate() {
            let mut callers: Vec<(usize, u64)> = s.callers.iter().map(|(&c, &n)| (c, n)).collect();
            callers.sort_by_key(|c| std::cmp::Reverse(c.1));
            let callers: Vec<String> = callers
                .iter()
                .take(3)
                .map(|&(c, n)| format!("{} {:.0}%", crate::copycount::code_at(c as u64), 100.0 * n as f64 / s.faults.max(1) as f64))
                .collect();
            tracing::info!(
                "  [{}] {} ({}): {} of {} bytes{}; {:.1} faults a frame ({:.1}%), {:.1} pages a frame; {:.0} bytes changed a fault ({}), ~{:.3} MB a frame; called from [{}]; on other guarded memory {:.1} faults a frame",
                i + 1,
                crate::copycount::code_at(*rip as u64),
                WHO[crate::gpureads::who(*rip)],
                s.kind,
                s.size,
                if s.kind.starts_with("rep") { format!(", {:.0} bytes left in the copy at a fault", s.rep_bytes as f64 / s.faults as f64) } else { String::new() },
                s.faults as f64 / frames,
                100.0 * s.faults as f64 / faults.max(1) as f64,
                *self.pages.get(rip).unwrap_or(&0) as f64 / frames,
                per_fault(s),
                if s.span_faults > 0 {
                    format!("{} pages compared over {} faults, {:.0} lines of 64", s.snaps, s.span_faults, s.lines as f64 / s.span_faults as f64)
                } else {
                    "none compared: the mean".into()
                },
                bytes[i] / frames / 1e6,
                callers.join(", "),
                *other.get(rip).unwrap_or(&0) as f64 / frames,
            );
        }
        for s in sites.values_mut() {
            (s.faults, s.rep_bytes, s.snaps, s.changed, s.lines, s.span_faults) = (0, 0, 0, 0, 0, 0);
            s.callers.clear();
        }
        self.frames = 0;
        self.pages.clear();
    }
}
