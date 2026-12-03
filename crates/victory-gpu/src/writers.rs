//! Diagnostic (`VICTORY_WRITER_CENSUS=1`, diagnostics builds; off by
//! default, and nothing of it runs when off): which of the title's
//! instructions write the write-combined title memory whose CPU writes
//! refreshes now find by comparing.
//!
//! With card inputs for every shader-written range (`crate::rtcard`,
//! `VICTORY_CARD_INPUTS_ALL`, on by default with `VICTORY_HW_RT=1`), a
//! refresh of a copy in the card's memory keeps title memory off what
//! shaders wrote, and finds what the CPU rewrote there since by reading
//! those ranges and comparing them dword by dword with the copy's CPU side
//! (`Shadow::take_cpu_newer`): about 14 MB a frame compared in the city
//! save (the unwatch census's "cpu_newer top" names the copies). With
//! `VICTORY_NO_GUARDS=1` (`victory play` sets it) xmem's views of physical
//! pages are neither guarded nor write-watched, so nothing else tells those
//! writes. To drop the compare, the title's own writing instructions would
//! have to note what they write, as the arena's write sites do
//! (`VICTORY_WRITE_SITES`). This finds them; it changes nothing the run does.
//!
//! **Sampling.** At each `take_cpu_newer` of a copy in the card's memory
//! over write-combined title memory in views (`MEM_MAPPED`; not a card
//! pool, a `VICTORY_WC_BAR` copy, the arena or owned memory: the unwatch
//! census's `wc_view` home), the 4 KiB pages of the compared range that lie
//! in this frame's 64 KiB blocks (one block in `VICTORY_WRITER_CENSUS_STRIDE`,
//! 8 by default, turning with the frame) are made no-access at the title's
//! address, at most `VICTORY_WRITER_CENSUS_PAGES` (256 by default) a frame,
//! through `crate::readback`'s trip-wire (its handler, and its re-arming
//! around our own reads and writes through the kernel: refreshes and
//! landings do not count, nor open the pages for good).
//!
//! **A touch.** The title's first touch of such a page faults. A read makes
//! the page read-only (its next write still faults); a write gives it back
//! what it had. Each is counted at its instruction: the image and offset,
//! read or write, the access's size and kind as its bytes say ([`classify`]:
//! a plain move, arithmetic on memory, a string instruction with or without
//! `rep`, a vector move, a non-temporal one), and where in the copy. The
//! kernel's writes for the title (a file read) open the pages first
//! (`watch::kernel_writing`) and are counted apart, as are our own code's
//! touches and memory that changed under a page.
//!
//! **Against the compare.** A page's watch ends at the copy's next compare
//! over it: the bytes the compare found differing in it are counted to the
//! site that wrote it (`explained`), to no site when it was not seen
//! written (`missed`: written where no trap was, as through another view of
//! the same pages, or before it was armed), or apart when our code, the
//! kernel or a change opened it (`other`). Then it is given back what it
//! had, or watched anew if its block is this frame's. A page watched for
//! 120 frames with no compare is given back. Also, of all the bytes the
//! compares found differing in such copies, the share in pages any site
//! was ever seen writing (`known_pages`).
//!
//! shortcut: only the first write to a page in a watch is seen; another
//! instruction writing the same page after it is not, and the compare's
//! bytes there are counted to the first. The `explained` share is an upper
//! bound so; `missed` is a lower bound of what the census cannot see.
//!
//! Every 5 s one line ("writer census"): pages armed, faults by who, the
//! compare's bytes and the share explained, a frame's average. Every 60 s
//! ("writer census top", then 40 "writer census site" lines): the sites
//! that wrote most, since the start.
//!
//! Risks: a title thread faults here holding whatever it holds; the handler
//! takes only this file's and `crate::readback`'s locks, which our code
//! never holds while touching title memory, and changes one page's
//! protection (some 5 us). A kernel call of the title's own (not through
//! the runtime) given a no-access page fails instead of faulting, as with
//! the read-back census; the pages are few and short-lived.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::readback::{Key, Who};

const PAGE: usize = 4096;
const BLOCK: usize = 64 << 10;
/// Frames a page may stay watched with no compare over it.
const EXPIRE: u64 = 120;
/// Sites in the 60 s list.
const TOP: usize = 40;
/// Copies and pages kept per site, and pages any site wrote.
const SITE_KEYS: usize = 64;
const SITE_PAGES: usize = 4096;
const KNOWN_PAGES: usize = 1 << 20;

/// `VICTORY_WRITER_CENSUS=1` (diagnostics builds), with what it needs: no
/// guards (`VICTORY_NO_GUARDS=1`), card inputs for all shader writes, and
/// none of the other users of no-access landed pages.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = cfg!(feature = "diagnostics") && crate::asked_for!("VICTORY_WRITER_CENSUS");
        if !asked {
            return false;
        }
        let can = crate::watch::no_guards()
            && crate::rtcard::all()
            && !crate::land::lazy::on()
            && !crate::land::reads_on()
            && !crate::readback::targeted_on();
        if !can {
            tracing::warn!(
                "VICTORY_WRITER_CENSUS: needs VICTORY_NO_GUARDS=1, card inputs for all shader writes \
                 (VICTORY_CARD_INPUTS_ALL, on by default with VICTORY_HW_RT=1), and none of VICTORY_LAND_ON_FAULT, \
                 VICTORY_LAND_READS and VICTORY_BACK_TARGETED (their trip-wires): off"
            );
        }
        can
    })
}

fn stride() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_number("VICTORY_WRITER_CENSUS_STRIDE", 8).max(1))
}

fn budget() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_number("VICTORY_WRITER_CENSUS_PAGES", 256))
}

fn env_number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// What an instruction's access is, by its bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A move of a general register or a constant (`mov`, `movzx`, `cmov`, `setcc`).
    Plain,
    /// Arithmetic on memory, exchanges, bit tests (`add [m], r`, `inc`, `xchg`, `cmpxchg`).
    Alu,
    /// A string instruction once (`movs`, `stos`, ...), and with `rep`.
    String,
    RepString,
    /// A vector move or operation (SSE, AVX, AVX-512), and a non-temporal store.
    Simd,
    SimdNt,
    /// `movnti`: a general register's non-temporal store.
    Nt,
    /// Anything else (x87, prefetch, cache control, not understood).
    Other,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Plain => "plain",
            Kind::Alu => "alu",
            Kind::String => "string",
            Kind::RepString => "rep_string",
            Kind::Simd => "simd",
            Kind::SimdNt => "simd_nt",
            Kind::Nt => "nt",
            Kind::Other => "other",
        }
    }
}

/// An instruction's access: its kind and the bytes of one access (an
/// element of a string instruction; 0 not known).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Access {
    pub(crate) kind: Kind,
    pub(crate) size: u32,
}

/// The access of the x86-64 instruction at the start of `code`: enough of
/// its prefixes and opcode to tell its kind and size (not its operands).
pub(crate) fn classify(code: &[u8]) -> Access {
    classify_or(code).unwrap_or(Access { kind: Kind::Other, size: 0 })
}

fn classify_or(code: &[u8]) -> Option<Access> {
    let mut i = 0;
    let (mut narrow, mut repeat) = (false, 0u8);
    loop {
        match *code.get(i)? {
            0x66 => narrow = true,
            b @ (0xf2 | 0xf3) => repeat = b,
            0xf0 | 0x67 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 => {}
            _ => break,
        }
        i += 1;
    }
    let mut wide = false;
    let b = *code.get(i)?;
    if b & 0xf0 == 0x40 {
        wide = b & 8 != 0;
        i += 1;
    }
    let words = if wide {
        8
    } else if narrow {
        2
    } else {
        4
    };
    let of = |kind: Kind, size: u32| Some(Access { kind, size });
    let b = *code.get(i)?;
    // The vector prefixes: map, W, vector length, implied prefix, opcode.
    let vector = match b {
        0xc5 => {
            let p = *code.get(i + 1)?;
            Some((1, false, 16u32 << (p >> 2 & 1), p & 3, *code.get(i + 2)?))
        }
        0xc4 => {
            let (p1, p2) = (*code.get(i + 1)?, *code.get(i + 2)?);
            Some((p1 & 0x1f, p2 & 0x80 != 0, 16u32 << (p2 >> 2 & 1), p2 & 3, *code.get(i + 3)?))
        }
        0x62 => {
            let (p0, p1, p2) = (*code.get(i + 1)?, *code.get(i + 2)?, *code.get(i + 3)?);
            Some((p0 & 7, p1 & 0x80 != 0, 16u32 << (p2 >> 5 & 3).min(2), p1 & 3, *code.get(i + 4)?))
        }
        _ => None,
    };
    if let Some((map, w, length, pp, op)) = vector {
        let nt = map == 1 && matches!(op, 0x2b | 0xe7) || map == 2 && op == 0x2a;
        let size = match (map, op, pp) {
            (1, 0x10 | 0x11, 2) => 4,
            (1, 0x10 | 0x11, 3) => 8,
            (1, 0x12 | 0x13 | 0x16 | 0x17 | 0xd6, _) => 8,
            (1, 0x7e, 2) => 8,
            (1, 0x6e | 0x7e, _) => {
                if w {
                    8
                } else {
                    4
                }
            }
            _ => length,
        };
        return of(if nt { Kind::SimdNt } else { Kind::Simd }, size);
    }
    let unit = |b: u8| if b & 1 == 0 { 1 } else { words };
    if b == 0x0f {
        let op = *code.get(i + 1)?;
        return match op {
            0x38 if matches!(code.get(i + 2), Some(0xf0 | 0xf1)) => of(Kind::Plain, words),
            0x38 | 0x3a => of(Kind::Simd, 16),
            0x2b | 0xe7 => of(Kind::SimdNt, 16),
            0xc3 => of(Kind::Nt, words),
            0x10 | 0x11 if repeat == 0xf3 => of(Kind::Simd, 4),
            0x10 | 0x11 if repeat == 0xf2 => of(Kind::Simd, 8),
            0x12 | 0x13 | 0x16 | 0x17 | 0xd6 => of(Kind::Simd, 8),
            0x7e if repeat == 0xf3 => of(Kind::Simd, 8),
            0x6e | 0x7e => of(Kind::Simd, if wide { 8 } else { 4 }),
            0x10..=0x17 | 0x28..=0x2f | 0x50..=0x7f | 0xc2 | 0xc4..=0xc6 | 0xd0..=0xff => of(Kind::Simd, 16),
            0xb0 | 0xb1 | 0xc0 | 0xc1 => of(Kind::Alu, unit(op)),
            0xc7 => of(Kind::Alu, if wide { 16 } else { 8 }),
            0xa3 | 0xab | 0xb3 | 0xbb | 0xba => of(Kind::Alu, words),
            0xb6 | 0xbe => of(Kind::Plain, 1),
            0xb7 | 0xbf => of(Kind::Plain, 2),
            0x40..=0x4f => of(Kind::Plain, words),
            0x90..=0x9f => of(Kind::Plain, 1),
            _ => of(Kind::Other, 0),
        };
    }
    match b {
        0xa4..=0xa7 | 0xaa..=0xaf => of(if repeat != 0 { Kind::RepString } else { Kind::String }, unit(b)),
        0x88..=0x8b | 0xc6 | 0xc7 | 0xa0..=0xa3 => of(Kind::Plain, unit(b)),
        0x00..=0x3f if b & 7 < 4 => of(Kind::Alu, unit(b)),
        0x80..=0x87 | 0xc0 | 0xc1 | 0xd0..=0xd3 | 0xf6 | 0xf7 | 0xfe | 0xff => of(Kind::Alu, unit(b)),
        _ => of(Kind::Other, 0),
    }
}

/// A watched page's state since it was armed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Seen {
    /// Not touched.
    Armed,
    /// Read by the title at this instruction (read-only now).
    Read(usize),
    /// Written by the title at this instruction (opened).
    Wrote(usize),
    /// Opened by our own code, the kernel, or memory that changed.
    Opened,
}

/// A watched page: the copy whose compare armed it, the frame, the part of
/// the page the compared (kept) ranges cover, what was seen.
struct Rec {
    key: Key,
    frame: u64,
    lo: u16,
    hi: u16,
    seen: Seen,
}

#[derive(Default)]
struct Site {
    access: Option<Access>,
    writes: u64,
    reads: u64,
    /// Touches outside the compared ranges of the page (beside them).
    outside: u64,
    /// The bytes of the touches (a `rep` string instruction's remaining count).
    bytes: u64,
    keys: Vec<Key>,
    more_keys: bool,
    pages: HashSet<usize>,
    /// Pages it wrote whose next compare found bytes differing, those bytes,
    /// and pages it wrote where the compare found none.
    diff_pages: u64,
    diff_bytes: u64,
    same_pages: u64,
    /// The last touch: the copy's start and where in it.
    last: (u64, u64),
}

#[derive(Clone, Copy, Default)]
struct Totals {
    armed: u64,
    faults: u64,
    writes: u64,
    reads: u64,
    ours: u64,
    kernel: u64,
    gone: u64,
    expired: u64,
    compared: u64,
    differing: u64,
    /// Differing bytes in pages any site was seen writing (ever).
    known: u64,
    /// Differing bytes in watched pages at their compare: explained by a
    /// site's write, missed (no write seen), other (opened by us, the
    /// kernel, a change).
    sampled: u64,
    explained: u64,
    missed: u64,
    other: u64,
}

impl Totals {
    fn since(&self, m: &Totals) -> Totals {
        Totals {
            armed: self.armed - m.armed,
            faults: self.faults - m.faults,
            writes: self.writes - m.writes,
            reads: self.reads - m.reads,
            ours: self.ours - m.ours,
            kernel: self.kernel - m.kernel,
            gone: self.gone - m.gone,
            expired: self.expired - m.expired,
            compared: self.compared - m.compared,
            differing: self.differing - m.differing,
            known: self.known - m.known,
            sampled: self.sampled - m.sampled,
            explained: self.explained - m.explained,
            missed: self.missed - m.missed,
            other: self.other - m.other,
        }
    }
}

#[derive(Default)]
struct State {
    /// Copies (by range) whether they are of the census's kind.
    eligible: HashMap<Key, bool>,
    recs: BTreeMap<usize, Rec>,
    sites: HashMap<usize, Site>,
    known: HashSet<usize>,
    all: Totals,
    mark: Totals,
    /// The frame of the budget, and the pages armed in it.
    frame: u64,
    used: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Never held around `crate::readback`'s calls (its handler takes this
/// after letting its own lock go).
fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes of `runs` (title address, length) inside page `page`.
fn bytes_in(runs: &[(usize, usize)], page: usize) -> u64 {
    let (a, b) = (page * PAGE, (page + 1) * PAGE);
    // (Runs are in order: from the first that may reach the page.)
    let first = runs.partition_point(|&(at, n)| at + n <= a);
    runs[first..].iter().take_while(|&&(at, _)| at < b).map(|&(at, n)| (at + n).min(b).saturating_sub(at.max(a)) as u64).sum()
}

/// `Shadow::take_cpu_newer` of copy `key` compared title memory
/// `[from, to)` with its CPU side and found `runs` differing (offsets from
/// `from`, lengths). `eligible`: whether the copy is of the census's kind,
/// asked once.
pub(crate) fn compared(key: Key, from: usize, to: usize, runs: &[(usize, usize)], eligible: impl FnOnce() -> bool) {
    if from >= to {
        return;
    }
    let known = state().as_ref().and_then(|s| s.eligible.get(&key).copied());
    let ok = match known {
        Some(ok) => ok,
        None => {
            // (Asked outside the lock: it asks Windows and the copy.)
            let ok = eligible();
            state().get_or_insert_with(State::default).eligible.insert(key, ok);
            ok
        }
    };
    if !ok {
        return;
    }
    let runs: Vec<(usize, usize)> = runs.iter().map(|&(a, n)| (from + a, n)).collect();
    let frame = crate::frame::current();
    let (first, last) = (from / PAGE, (to - 1) / PAGE);
    let mut disarm = Vec::new();
    let mut arm = Vec::new();
    {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.all.compared += (to - from) as u64;
        let differing: u64 = runs.iter().map(|r| r.1 as u64).sum();
        s.all.differing += differing;
        if differing != 0 && !s.known.is_empty() {
            let mut pages: Vec<usize> = runs.iter().flat_map(|&(a, n)| a / PAGE..(a + n).div_ceil(PAGE)).collect();
            pages.dedup();
            let known: u64 = pages.iter().filter(|p| s.known.contains(p)).map(|&p| bytes_in(&runs, p)).sum();
            s.all.known += known;
        }
        // Watches this compare ends.
        let ended: Vec<usize> = s.recs.range(first..=last).filter(|(_, r)| r.key == key).map(|(&p, _)| p).collect();
        for page in ended {
            let Some(rec) = s.recs.remove(&page) else {
                continue;
            };
            let d = bytes_in(&runs, page);
            s.all.sampled += d;
            match rec.seen {
                Seen::Wrote(rip) => {
                    s.all.explained += d;
                    if let Some(site) = s.sites.get_mut(&rip) {
                        if d != 0 {
                            site.diff_pages += 1;
                            site.diff_bytes += d;
                        } else {
                            site.same_pages += 1;
                        }
                    }
                }
                Seen::Armed | Seen::Read(_) => {
                    s.all.missed += d;
                    disarm.push((page, rec.seen == Seen::Armed));
                }
                Seen::Opened => s.all.other += d,
            }
        }
        // Pages watched too long with no compare.
        if s.frame != frame {
            s.frame = frame;
            s.used = 0;
            let old: Vec<usize> = s.recs.iter().filter(|(_, r)| r.frame + EXPIRE < frame).map(|(&p, _)| p).collect();
            for page in old {
                if let Some(rec) = s.recs.remove(&page) {
                    s.all.expired += 1;
                    if matches!(rec.seen, Seen::Armed | Seen::Read(_)) {
                        disarm.push((page, false));
                    }
                }
            }
        }
        // This frame's blocks of the range, in the budget.
        let stride = stride();
        let mut page = first;
        while page <= last && s.used < budget() {
            let block = page * PAGE / BLOCK;
            if !(block as u64).wrapping_add(frame).is_multiple_of(stride) {
                page = (block + 1) * BLOCK / PAGE;
                continue;
            }
            if let std::collections::btree_map::Entry::Vacant(e) = s.recs.entry(page) {
                let (a, b) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                let (lo, hi) = ((a - page * PAGE) as u16, (b - page * PAGE - 1) as u16);
                e.insert(Rec { key, frame, lo, hi, seen: Seen::Armed });
                s.used += 1;
                arm.push(page);
            }
            page += 1;
        }
    }
    // Pages watched anew that are no-access still stay so.
    let kept: HashSet<usize> = disarm.iter().filter(|&&(p, armed)| armed && arm.contains(&p)).map(|&(p, _)| p).collect();
    let disarm: Vec<usize> = disarm.into_iter().map(|(p, _)| p).filter(|p| !kept.contains(p)).collect();
    crate::readback::disarm_writer(&disarm);
    let fresh: Vec<usize> = arm.iter().copied().filter(|p| !kept.contains(p)).collect();
    let made = crate::readback::trap_writer(&fresh, key);
    {
        let mut g = state();
        if let Some(s) = g.as_mut() {
            s.all.armed += (made.len() + kept.len()) as u64;
            if made.len() != fresh.len() {
                let made: HashSet<usize> = made.into_iter().collect();
                for p in fresh.iter().filter(|p| !made.contains(p)) {
                    // (Not armed: kept by the other census, or not committed.)
                    if s.recs.get(p).is_some_and(|r| r.key == key && r.frame == frame && r.seen == Seen::Armed) {
                        s.recs.remove(p);
                    }
                }
            }
        }
    }
    tick();
}

/// The title's first touch of watched page `page` (since armed, or the
/// first write after a read): at `at`, a write or a read, by the
/// instruction at `rip` (`rcx` its count register). Run in the fault
/// handler, on the title's thread.
pub(crate) fn fault(page: usize, at: usize, write: bool, rip: usize, rcx: u64) {
    let (code, len) = code_bytes(rip);
    let access = classify(&code[..len]);
    let bytes = if access.kind == Kind::RepString { rcx.saturating_mul(u64::from(access.size)) } else { u64::from(access.size) };
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    s.all.faults += 1;
    if write {
        s.all.writes += 1;
    } else {
        s.all.reads += 1;
    }
    let (mut key, mut outside) = ((0, 0), false);
    if let Some(rec) = s.recs.get_mut(&page) {
        key = rec.key;
        let off = at - page * PAGE;
        outside = off < usize::from(rec.lo) || off > usize::from(rec.hi);
        rec.seen = if write { Seen::Wrote(rip) } else { Seen::Read(rip) };
    }
    if write && s.known.len() < KNOWN_PAGES {
        s.known.insert(page);
    }
    let site = s.sites.entry(rip).or_default();
    site.access = Some(access);
    if write {
        site.writes += 1;
    } else {
        site.reads += 1;
    }
    site.outside += u64::from(outside);
    site.bytes += bytes;
    if key != (0, 0) {
        if !site.keys.contains(&key) {
            if site.keys.len() < SITE_KEYS {
                site.keys.push(key);
            } else {
                site.more_keys = true;
            }
        }
        site.last = (key.0, (at as u64).wrapping_sub(key.0));
    }
    if site.pages.len() < SITE_PAGES {
        site.pages.insert(page);
    }
}

/// Up to 16 bytes of code at `rip` (fewer where the next page cannot be
/// read), and how many. Nothing allocated: run in the fault handler.
fn code_bytes(rip: usize) -> ([u8; 16], usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut code = [0u8; 16];
    for len in [16, PAGE - rip % PAGE] {
        let len = len.min(16);
        let mut done = 0;
        // SAFETY: room for `len` bytes; the kernel checks the source.
        if unsafe { ReadProcessMemory(GetCurrentProcess(), rip as *const _, code.as_mut_ptr().cast(), len, &mut done) } != 0 {
            return (code, len);
        }
    }
    (code, 0)
}

/// Whether page `page` is watched still (armed, or read-only after a read).
pub(crate) fn watching(page: usize) -> bool {
    state().as_ref().and_then(|s| s.recs.get(&page)).is_some_and(|r| matches!(r.seen, Seen::Armed | Seen::Read(_)))
}

/// Watched `pages` opened by `who`: our own code, the kernel for the
/// title, the guards, or memory that changed (forgotten).
pub(crate) fn opened(pages: &[usize], who: Who) {
    let mut g = state();
    let Some(s) = g.as_mut() else {
        return;
    };
    match who {
        Who::Ours => s.all.ours += pages.len() as u64,
        Who::Kernel => s.all.kernel += pages.len() as u64,
        _ => s.all.gone += pages.len() as u64,
    }
    for p in pages {
        if let Some(rec) = s.recs.get_mut(p)
            && !matches!(rec.seen, Seen::Wrote(_))
        {
            rec.seen = Seen::Opened;
        }
    }
}

/// Every 5 s the line; every 60 s the sites.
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
    say(secs, frames, top);
}

fn pct(n: u64, of: u64) -> String {
    if of == 0 { "-".into() } else { format!("{:.1}", n as f64 * 100.0 / of as f64) }
}

fn say(secs: u64, frames: u64, top: bool) {
    let (i, all, watched, mut sites) = {
        let mut g = state();
        let Some(s) = g.as_mut() else {
            return;
        };
        let i = s.all.since(&s.mark);
        s.mark = s.all;
        let sites: Vec<(usize, SiteRow)> = if top {
            s.sites.iter().map(|(&rip, site)| (rip, SiteRow::of(site))).collect()
        } else {
            Vec::new()
        };
        (i, s.all, s.recs.len(), sites)
    };
    let per = |n: u64| format!("{:.1}", n as f64 / frames as f64);
    let kbf = |b: u64| format!("{:.1}", b as f64 / frames as f64 / 1e3);
    tracing::info!(
        secs,
        frames,
        watched_now = watched,
        armed_frame = per(i.armed),
        faults_frame = per(i.faults),
        writes_frame = per(i.writes),
        reads_frame = per(i.reads),
        ours_frame = per(i.ours),
        kernel_frame = per(i.kernel),
        gone_frame = per(i.gone),
        expired_frame = per(i.expired),
        compared_mb_frame = format!("{:.2}", i.compared as f64 / frames as f64 / 1e6),
        differing_kb_frame = kbf(i.differing),
        known_pages_pct = pct(i.known, i.differing),
        sampled_differing_kb_frame = kbf(i.sampled),
        explained_pct = pct(i.explained, i.sampled),
        missed_pct = pct(i.missed, i.sampled),
        other_pct = pct(i.other, i.sampled),
        "writer census (VICTORY_WRITER_CENSUS): a frame's average since the last line: pages armed (no-access at the \
         title's address), first touches by the title's CPU (writes, reads), ours, the kernel's, gone (memory changed), \
         watches expired; take_cpu_newer's MB compared and KB differing, known_pages = share of the differing bytes in \
         pages a site was ever seen writing; of the differing bytes in watched pages at their compare, the share a \
         site's write explains, missed (no write seen) and other (opened by us, the kernel or a change)"
    );
    if !top {
        return;
    }
    let (writers, readers) = sites.iter().fold((0, 0), |(w, r), (_, s)| (w + usize::from(s.writes != 0), r + usize::from(s.writes == 0)));
    tracing::info!(
        secs,
        sites = sites.len(),
        writing_sites = writers,
        reading_only_sites = readers,
        faults = all.faults,
        writes = all.writes,
        reads = all.reads,
        ours = all.ours,
        kernel = all.kernel,
        gone = all.gone,
        differing_mb = format!("{:.2}", all.differing as f64 / 1e6),
        known_pages_pct = pct(all.known, all.differing),
        sampled_differing_mb = format!("{:.3}", all.sampled as f64 / 1e6),
        explained_pct = pct(all.explained, all.sampled),
        missed_pct = pct(all.missed, all.sampled),
        other_pct = pct(all.other, all.sampled),
        "writer census top (VICTORY_WRITER_CENSUS): since the start; then the {TOP} sites that wrote most"
    );
    sites.sort_by_key(|(rip, s)| (std::cmp::Reverse(s.writes), std::cmp::Reverse(s.bytes), *rip));
    for (rank, (rip, s)) in sites.into_iter().filter(|(_, s)| s.writes != 0).take(TOP).enumerate() {
        tracing::info!(
            rank = rank + 1,
            site = crate::copycount::code_at(rip as u64),
            kind = s.kind,
            size = s.size,
            writes = s.writes,
            reads = s.reads,
            outside = s.outside,
            bytes = s.bytes,
            copies = format!("{}{}", s.copies, if s.more { "+" } else { "" }),
            pages = s.pages,
            diff_pages = s.diff_pages,
            same_pages = s.same_pages,
            diff_kb = format!("{:.1}", s.diff_bytes as f64 / 1e3),
            last = format_args!("{:#x}+{:#x}", s.last.0, s.last.1),
            "writer census site"
        );
    }
}

/// A site's line, taken under the lock.
struct SiteRow {
    kind: &'static str,
    size: u32,
    writes: u64,
    reads: u64,
    outside: u64,
    bytes: u64,
    copies: usize,
    more: bool,
    pages: usize,
    diff_pages: u64,
    same_pages: u64,
    diff_bytes: u64,
    last: (u64, u64),
}

impl SiteRow {
    fn of(s: &Site) -> SiteRow {
        let access = s.access.unwrap_or(Access { kind: Kind::Other, size: 0 });
        SiteRow {
            kind: access.kind.name(),
            size: access.size,
            writes: s.writes,
            reads: s.reads,
            outside: s.outside,
            bytes: s.bytes,
            copies: s.keys.len(),
            more: s.more_keys,
            pages: s.pages.len(),
            diff_pages: s.diff_pages,
            same_pages: s.same_pages,
            diff_bytes: s.diff_bytes,
            last: s.last,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is(code: &[u8], kind: Kind, size: u32) {
        assert_eq!(classify(code), Access { kind, size }, "{code:02x?}");
    }

    #[test]
    fn plain_moves_and_arithmetic_are_told_with_their_sizes() {
        is(&[0x89, 0x01], Kind::Plain, 4); // mov [rcx], eax
        is(&[0x48, 0x89, 0x01], Kind::Plain, 8); // mov [rcx], rax
        is(&[0x66, 0x89, 0x01], Kind::Plain, 2); // mov [rcx], ax
        is(&[0x88, 0x01], Kind::Plain, 1); // mov [rcx], al
        is(&[0xc7, 0x01, 1, 0, 0, 0], Kind::Plain, 4); // mov dword [rcx], 1
        is(&[0x48, 0x8b, 0x01], Kind::Plain, 8); // mov rax, [rcx]
        is(&[0x0f, 0xb6, 0x01], Kind::Plain, 1); // movzx eax, byte [rcx]
        is(&[0xf0, 0x48, 0x0f, 0xc1, 0x01], Kind::Alu, 8); // lock xadd [rcx], rax
        is(&[0xf0, 0xff, 0x01], Kind::Alu, 4); // lock inc dword [rcx]
        is(&[0x80, 0x49, 0x09, 0x04], Kind::Alu, 1); // or byte [rcx+9], 4
        is(&[0x48, 0x01, 0x01], Kind::Alu, 8); // add [rcx], rax
        is(&[0x48, 0x0f, 0xc3, 0x01], Kind::Nt, 8); // movnti [rcx], rax
    }

    #[test]
    fn string_instructions_are_told_with_and_without_rep() {
        is(&[0xf3, 0xa4], Kind::RepString, 1); // rep movsb
        is(&[0xf3, 0x48, 0xa5], Kind::RepString, 8); // rep movsq
        is(&[0xf3, 0xab], Kind::RepString, 4); // rep stosd
        is(&[0xa5], Kind::String, 4); // movsd
    }

    #[test]
    fn vector_moves_are_told_with_their_widths() {
        is(&[0x0f, 0x11, 0x01], Kind::Simd, 16); // movups [rcx], xmm0
        is(&[0x66, 0x0f, 0x7f, 0x01], Kind::Simd, 16); // movdqa [rcx], xmm0
        is(&[0xf3, 0x0f, 0x11, 0x01], Kind::Simd, 4); // movss [rcx], xmm0
        is(&[0xf2, 0x0f, 0x11, 0x01], Kind::Simd, 8); // movsd [rcx], xmm0
        is(&[0x66, 0x0f, 0xd6, 0x01], Kind::Simd, 8); // movq [rcx], xmm0
        is(&[0x0f, 0x2b, 0x01], Kind::SimdNt, 16); // movntps [rcx], xmm0
        is(&[0x66, 0x0f, 0xe7, 0x01], Kind::SimdNt, 16); // movntdq [rcx], xmm0
        is(&[0xc5, 0xfc, 0x11, 0x01], Kind::Simd, 32); // vmovups [rcx], ymm0
        is(&[0xc5, 0xf8, 0x11, 0x01], Kind::Simd, 16); // vmovups [rcx], xmm0
        is(&[0xc5, 0xfa, 0x11, 0x01], Kind::Simd, 4); // vmovss [rcx], xmm0
        is(&[0xc5, 0xfd, 0xe7, 0x01], Kind::SimdNt, 32); // vmovntdq [rcx], ymm0
        is(&[0xc4, 0xe1, 0xf9, 0x7e, 0x01], Kind::Simd, 8); // vmovq [rcx], xmm0
        is(&[0x62, 0xf1, 0x7c, 0x48, 0x11, 0x01], Kind::Simd, 64); // vmovups [rcx], zmm0
    }

    #[test]
    fn what_is_not_understood_is_other() {
        is(&[], Kind::Other, 0);
        is(&[0xf3], Kind::Other, 0);
        is(&[0xd9, 0x01], Kind::Other, 0); // fld dword [rcx]
        is(&[0x0f, 0x18, 0x09], Kind::Other, 0); // prefetcht0 [rcx]
    }

    #[test]
    fn a_read_then_a_write_from_outside_our_image_are_counted_at_their_instructions() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: fresh memory of the test's own: data, and code outside our
        // image (as the title's is) that reads and writes it.
        unsafe {
            let data = VirtualAlloc(std::ptr::null(), 2 * BLOCK, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            let code = VirtualAlloc(std::ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
            assert!(data != 0 && !code.is_null());
            // mov eax, [rcx]; ret -- and at +16: mov [rcx], edx; ret
            std::ptr::copy_nonoverlapping([0x8b, 0x01, 0xc3].as_ptr(), code, 3);
            std::ptr::copy_nonoverlapping([0x89, 0x11, 0xc3].as_ptr(), code.add(16), 3);
            let load: extern "C" fn(usize) -> u32 = std::mem::transmute(code);
            let store: extern "C" fn(usize, u32) = std::mem::transmute(code.add(16));
            // (Not a block's first page.)
            let page = data / PAGE + 1;
            assert_eq!(crate::readback::trap_writer(&[page], (1, 2)), vec![page]);
            let at = page * PAGE + 8;
            assert_eq!(load(at), 0);
            store(at, 7);
            assert_eq!((at as *const u32).read_volatile(), 7);
            {
                let g = state();
                let s = g.as_ref().expect("the census saw the touches");
                let read = &s.sites[&(code as usize)];
                assert_eq!((read.reads, read.writes, read.access), (1, 0, Some(Access { kind: Kind::Plain, size: 4 })));
                let wrote = &s.sites[&(code as usize + 16)];
                assert_eq!((wrote.reads, wrote.writes, wrote.bytes), (0, 1, 4));
                assert!(s.known.contains(&page));
            }
            VirtualFree(code.cast(), 0, MEM_RELEASE);
            VirtualFree(data as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn differing_bytes_are_counted_by_page() {
        let runs = [(0x1ff0, 0x20), (0x2100, 4), (0x5000, 0x2000)];
        assert_eq!(bytes_in(&runs, 1), 0x10);
        assert_eq!(bytes_in(&runs, 2), 0x14);
        assert_eq!(bytes_in(&runs, 3), 0);
        assert_eq!(bytes_in(&runs, 5), 0x1000);
        assert_eq!(bytes_in(&runs, 6), 0x1000);
        assert_eq!(bytes_in(&runs, 7), 0);
    }
}
