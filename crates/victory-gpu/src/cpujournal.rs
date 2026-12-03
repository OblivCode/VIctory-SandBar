//! `VICTORY_CPU_NEWER_JOURNAL=1` (off by default; off, nothing here runs and
//! `Shadow::take_cpu_newer` compares as before): the dwords the CPU wrote in
//! the shader-written ranges a copy in the card's memory keeps from its
//! refreshes are found from the write journal, not by reading all of them.
//!
//! With card inputs (`crate::rtcard`) `take_cpu_newer` read the kept ranges
//! of title memory whole and compared them with the copy's CPU side dword by
//! dword: ~19-20 MB a frame, mostly write-combined memory, ~14 ms (city
//! save, RT on, card pools on, `VICTORY_NO_GUARDS=1`, `VICTORY_WC_NO_BACK=1`,
//! 2026-12-03). Of ~5.3 MB a frame found differing, the attribution
//! (`crate::cpunewer`, fb28f1f6) had ~1.0 MB put by a landing since the copy
//! last looked (0.8 MB of it exactly the landed bytes) and ~0.1 MB equal to an
//! older landing, ~1.7 MB noted by the heap hooks and ~2.4 MB by the guards in
//! the journal, and nothing unexplained.
//!
//! **The take.** Per 4 KiB part of title memory a copy keeps when it last
//! looked (`Part`: the asking number before that look, and the bytes of the
//! part it looked at). A take reads only the parts the journal noted after
//! that number (`crate::watch::noted_parts`: the journal's 4 KiB parts where
//! it keeps them, else its 64 KiB page; at every address the title shows the
//! page at; and the writers it does not hear of, raised in
//! `crate::watch::raise`: DirectStorage, the kernel's file reads, Bink, our
//! writes at submission, the heap hooks' whole blocks), and parts it never
//! looked at in that span. Within those, still the dword compare against the
//! CPU side: taking whole parts would put title bytes over what shaders wrote
//! on the card, which is what keeping the range is for. Parts with nothing
//! noted are not read at all.
//!
//! **Landings.** A landing (`crate::land::piece`, `Shadow::put_landed`: the
//! card's merges, the relay's, the copy-back) puts the card's bytes into
//! title memory; over the range another copy in the card's memory keeps,
//! that copy's CPU side does not hold them, and the compare took them for the
//! CPU's. Bringing that CPU side in line would make it differ from its card
//! side, and its next landing would take the difference for its shaders'
//! writes. So the landed bytes are kept instead (`Landings`, a small exact
//! copy: only landings over a range another card copy kept in the last two
//! frames, `keep`; at most two generations of
//! `VICTORY_CPU_NEWER_JOURNAL_LANDED_PAGES` 4 KiB pages, 256, 2 MiB in all),
//! and a differing dword title memory holds as a landing put it is left out
//! of the take. One a landing put that is gone from the copy (a generation
//! dropped) is taken as before.
//!
//! **Check** (`VICTORY_CPU_NEWER_JOURNAL_CHECK=1`, diagnostics builds): the
//! old compare runs first, without taking, and the bytes it would take in
//! parts the new take did not read (but for those title memory holds as a
//! landing put them) are counted as missed, by the copy's home
//! (`crate::unwatch::home`), with the 10 copies that missed most.
//!
//! Every 5 s a "cpu newer journal" line, a frame's average since the last.
//!
//! shortcut: a writer noted before its bytes are in (the guards' faults, the
//! kernel's file reads, DirectStorage) can be read old by a take that comes
//! between the note and the bytes; the after-note (`KernelWrite`'s drop,
//! `crate::watch::stream_written`, `title_memory_written`) or the next
//! asking that notes the block brings it. A CPU write of the very value a
//! landing put there is left out. With the check the old compare and the
//! take read title memory one after the other: a write between them is not
//! a miss.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

/// The journal's part, and the unit a copy keeps when it looked.
pub(crate) const PART: usize = 4096;
/// The journal's page.
pub(crate) const PAGE: usize = 64 << 10;
/// Parts to a page.
pub(crate) const PARTS: usize = PAGE / PART;

/// `VICTORY_CPU_NEWER_JOURNAL=1`, with card inputs on (without them
/// `take_cpu_newer` never runs).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::asked_for!("VICTORY_CPU_NEWER_JOURNAL");
        let on = asked && crate::rtcard::tracking();
        if asked && !on {
            tracing::warn!(
                "VICTORY_CPU_NEWER_JOURNAL: card inputs are off (VICTORY_CARD_INPUTS_ALL / VICTORY_HWRT_CARD_INPUTS, on by \
                 default with VICTORY_HW_RT=1), so take_cpu_newer never runs"
            );
        }
        if on {
            tracing::info!(
                landed_pages = landed_cap(),
                check = check_on(),
                "VICTORY_CPU_NEWER_JOURNAL: take_cpu_newer reads only the parts the journal noted since a copy last looked, \
                 and leaves out what landings put"
            );
        }
        on
    })
}

/// `VICTORY_CPU_NEWER_JOURNAL_CHECK=1` (diagnostics builds, with the switch).
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::asked_for!("VICTORY_CPU_NEWER_JOURNAL") && crate::asked_for!("VICTORY_CPU_NEWER_JOURNAL_CHECK"))
}

fn landed_cap() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_CPU_NEWER_JOURNAL_LANDED_PAGES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1))
}

/// What a copy holds of a 4 KiB part as of a look: title memory `[lo, hi)`
/// of the part (offsets) was as the CPU side holds it, but for what was noted
/// after asking `stamp` (and landed bytes left out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    stamp: u64,
    lo: u16,
    hi: u16,
}

/// A copy's [`Part`]s, by part number (title address / [`PART`]).
#[derive(Default)]
pub(crate) struct Seen(Mutex<HashMap<usize, Part>>);

impl Seen {
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<usize, Part>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What a take reads, in title addresses (in order, joined), and why.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) read: Vec<(usize, usize)>,
    /// Parts read because the journal noted them since the copy looked.
    pub(crate) noted: u64,
    /// Parts read because the copy had not looked at those bytes.
    pub(crate) first: u64,
    /// Bytes not read.
    pub(crate) skipped: u64,
}

/// The parts of title memory `[from, to)` to read, with `now` the asking
/// number read before the journal (`epoch(part)`: its last note), and the
/// copy's notes `seen` brought up to the look.
pub(crate) fn plan(seen: &mut HashMap<usize, Part>, from: usize, to: usize, now: u64, epoch: impl Fn(usize) -> u64) -> Plan {
    let mut out = Plan::default();
    for part in from / PART..to.div_ceil(PART) {
        let (a, b) = (from.max(part * PART), to.min((part + 1) * PART));
        if a >= b {
            continue;
        }
        let (lo, hi) = ((a - part * PART) as u16, (b - part * PART) as u16);
        let noted = epoch(part);
        let next = match seen.get(&part) {
            Some(p) if p.lo <= lo && hi <= p.hi && noted <= p.stamp => {
                out.skipped += (b - a) as u64;
                continue;
            }
            Some(p) if p.lo <= lo && hi <= p.hi => {
                out.noted += 1;
                Part { stamp: now, lo, hi }
            }
            // Nothing noted since: what the copy looked at holds still, and
            // joins what it looks at now.
            Some(p) if noted <= p.stamp && lo <= p.hi && p.lo <= hi => {
                out.first += 1;
                Part { stamp: now, lo: lo.min(p.lo), hi: hi.max(p.hi) }
            }
            _ => {
                out.first += 1;
                Part { stamp: now, lo, hi }
            }
        };
        seen.insert(part, next);
        match out.read.last_mut() {
            Some(last) if last.1 == a => last.1 = b,
            _ => out.read.push((a, b)),
        }
    }
    out
}

/// The bytes landings put into 4 KiB pages of title memory, the latest for
/// each byte.
struct Landed {
    bytes: Box<[u8]>,
    /// A bit for each byte a landing put.
    valid: [u64; PART / 64],
}

impl Landed {
    fn new() -> Landed {
        Landed { bytes: vec![0; PART].into_boxed_slice(), valid: [0; PART / 64] }
    }

    fn put(&mut self, at: usize, bytes: &[u8]) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        for i in at..at + bytes.len() {
            self.valid[i / 64] |= 1 << (i % 64);
        }
    }

    /// Whether every byte of `title` (from offset `at`) is as a landing put it.
    fn holds(&self, at: usize, title: &[u8]) -> bool {
        title.iter().enumerate().all(|(k, &b)| self.valid[(at + k) / 64] >> ((at + k) % 64) & 1 != 0 && self.bytes[at + k] == b)
    }
}

/// Landed pages, two generations: when the new one is full it becomes the
/// old one, and the old one is dropped.
pub(crate) struct Landings {
    now: HashMap<usize, Landed>,
    old: HashMap<usize, Landed>,
    cap: usize,
}

impl Landings {
    fn new(cap: usize) -> Landings {
        Landings { now: HashMap::new(), old: HashMap::new(), cap }
    }

    fn get(&self, page: usize) -> Option<&Landed> {
        self.now.get(&page).or_else(|| self.old.get(&page))
    }

    fn put(&mut self, at: usize, bytes: &[u8]) {
        let mut k = 0;
        while k < bytes.len() {
            let a = at + k;
            let page = a / PART;
            let n = ((page + 1) * PART - a).min(bytes.len() - k);
            if !self.now.contains_key(&page) && self.now.len() >= self.cap {
                self.old = std::mem::take(&mut self.now);
            }
            let slot = match self.old.remove(&page) {
                Some(l) => self.now.entry(page).or_insert(l),
                None => self.now.entry(page).or_insert_with(Landed::new),
            };
            slot.put(a % PART, &bytes[k..k + n]);
            k += n;
        }
    }

    fn pages(&self) -> usize {
        self.now.len() + self.old.len()
    }

    /// Of `runs` (offsets from `at`, lengths, whole dwords of title memory)
    /// where title memory `title` (from `at`) differs from the CPU side: the
    /// runs to take, and the bytes left out as a landing put them.
    fn not_landed(&self, at: usize, title: &[u8], runs: &[(usize, usize)]) -> (Vec<(usize, usize)>, u64) {
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        let mut left = 0u64;
        for &(a, n) in runs {
            let mut x = a;
            while x < a + n {
                // A dword of title memory (by address), cut to the run.
                let next = (((at + x) & !3) + 4 - at).min(a + n);
                let address = at + x;
                let landed = self.get(address / PART).is_some_and(|l| l.holds(address % PART, &title[x..next]));
                if landed {
                    left += (next - x) as u64;
                } else {
                    match out.last_mut() {
                        Some((p, m)) if *p + *m == x => *m += next - x,
                        _ => out.push((x, next - x)),
                    }
                }
                x = next;
            }
        }
        (out, left)
    }
}

static LANDINGS: Mutex<Option<Landings>> = Mutex::new(None);

fn with_landings<T>(f: impl FnOnce(&mut Landings) -> T) -> T {
    let mut g = LANDINGS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(|| Landings::new(landed_cap())))
}

/// Copies in the card's memory that kept a range from refreshes, by 64 KiB
/// page of title memory: (copy, frame).
type Keepers = HashMap<usize, Vec<(u64, u64)>>;

static KEEPERS: RwLock<Option<Keepers>> = RwLock::new(None);

/// Frames a keeper stands for after its take (as `crate::rtcard` keeps).
const KEEP_FRAMES: u64 = 2;

fn keep_into(k: &mut Keepers, copy: u64, from: usize, to: usize, frame: u64) {
    for page in from / PAGE..to.div_ceil(PAGE) {
        let v = k.entry(page).or_default();
        v.retain(|&(c, f)| c != copy && f + KEEP_FRAMES >= frame);
        v.push((copy, frame));
    }
}

fn kept_by_other_in(k: &Keepers, copy: u64, from: usize, to: usize, frame: u64) -> bool {
    (from / PAGE..to.div_ceil(PAGE)).any(|page| k.get(&page).is_some_and(|v| v.iter().any(|&(c, f)| c != copy && f + KEEP_FRAMES >= frame)))
}

/// Copy `copy` keeps title memory `[from, to)` from its refreshes (a take).
pub(crate) fn keep(copy: u64, from: usize, to: usize) {
    let frame = crate::frame::current();
    {
        let k = KEEPERS.read().unwrap_or_else(|e| e.into_inner());
        let known = k.as_ref().is_some_and(|k| {
            (from / PAGE..to.div_ceil(PAGE)).all(|page| k.get(&page).is_some_and(|v| v.iter().any(|&(c, f)| c == copy && f == frame)))
        });
        if known {
            return;
        }
    }
    let mut k = KEEPERS.write().unwrap_or_else(|e| e.into_inner());
    keep_into(k.get_or_insert_with(HashMap::new), copy, from, to, frame);
}

/// Whether a copy other than `copy` (0: none) kept some of title memory
/// `[from, to)` lately: what a landing puts there is to be kept.
pub(crate) fn kept_by_other(copy: u64, from: usize, to: usize) -> bool {
    let frame = crate::frame::current();
    let k = KEEPERS.read().unwrap_or_else(|e| e.into_inner());
    k.as_ref().is_some_and(|k| kept_by_other_in(k, copy, from, to, frame))
}

/// A landing put `bytes` into title memory at `at` (any path), through copy
/// `copy` (0: not known): kept where another copy keeps the memory.
pub(crate) fn landed(at: usize, bytes: &[u8], copy: u64) {
    if bytes.is_empty() || !kept_by_other(copy, at, at + bytes.len()) {
        return;
    }
    record(at, bytes);
}

/// [`landed`] once the caller knows another copy keeps the memory
/// ([`kept_by_other`]).
pub(crate) fn record(at: usize, bytes: &[u8]) {
    count(stat::RECORDED, bytes.len() as u64);
    with_landings(|l| l.put(at, bytes));
}

/// [`Landings::not_landed`] of what a take read at `at`.
pub(crate) fn not_landed(at: usize, title: &[u8], runs: &[(usize, usize)]) -> (Vec<(usize, usize)>, u64) {
    if runs.is_empty() {
        return (Vec::new(), 0);
    }
    let g = LANDINGS.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref() {
        Some(l) if (at / PART..(at + title.len()).div_ceil(PART)).any(|p| l.get(p).is_some()) => l.not_landed(at, title, runs),
        _ => (runs.to_vec(), 0),
    }
}

/// Of `runs` (title addresses, `[a, b)`): the bytes outside `read` (in
/// order, apart), what the check counts as missed.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn outside(runs: &[(usize, usize)], read: &[(usize, usize)]) -> u64 {
    let mut out = 0u64;
    for &(a, b) in runs {
        let inside: usize = read.iter().map(|&(p, q)| q.min(b).saturating_sub(p.max(a))).sum();
        out += (b - a - inside) as u64;
    }
    out
}

/// Counters since the start.
pub(crate) mod stat {
    pub(crate) const TAKES: usize = 0;
    pub(crate) const KEPT: usize = 1;
    pub(crate) const READ: usize = 2;
    pub(crate) const TAKEN: usize = 3;
    pub(crate) const NOTED: usize = 4;
    pub(crate) const FIRST: usize = 5;
    pub(crate) const LANDED_LEFT: usize = 6;
    pub(crate) const NS: usize = 7;
    pub(crate) const RECORDED: usize = 8;
    pub(crate) const OLD_COMPARED: usize = 9;
    pub(crate) const OLD_NS: usize = 10;
    pub(crate) const OLD_WOULD: usize = 11;
    pub(crate) const MISSED: usize = 12;
    pub(crate) const OLD_LANDED: usize = 13;
    pub(crate) const COUNT: usize = 14;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

fn count(which: usize, n: u64) {
    if n != 0 {
        STATS[which].fetch_add(n, Ordering::Relaxed);
    }
}

/// One take: the bytes of the kept range, the plan, the bytes taken and
/// left out as landed, the time.
pub(crate) fn took(kept: usize, plan: &Plan, taken: usize, landed_left: u64, ns: u64) {
    count(stat::TAKES, 1);
    count(stat::KEPT, kept as u64);
    count(stat::READ, plan.read.iter().map(|r| (r.1 - r.0) as u64).sum());
    count(stat::TAKEN, taken as u64);
    count(stat::NOTED, plan.noted);
    count(stat::FIRST, plan.first);
    count(stat::LANDED_LEFT, landed_left);
    count(stat::NS, ns);
    tick();
}

/// Homes, as `crate::unwatch::home` names them.
#[cfg(feature = "diagnostics")]
const HOMES: usize = crate::unwatch::home::COUNT;
#[cfg(feature = "diagnostics")]
static MISSED_HOME: [AtomicU64; HOMES] = [const { AtomicU64::new(0) }; HOMES];

/// A copy the check saw miss.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct CopyRow {
    key: (u64, u64),
    home: usize,
    missed: u64,
    /// `missed` at the last line.
    mark: u64,
}

#[cfg(feature = "diagnostics")]
static COPIES: Mutex<Option<HashMap<u64, CopyRow>>> = Mutex::new(None);

/// The check of one take: the old compare read `compared` bytes in `ns` and
/// would take `would`, of which `landed` title memory held as a landing put
/// them; of the rest, `missed` lie outside what the take read.
#[cfg(feature = "diagnostics")]
pub(crate) struct Checked {
    pub(crate) compared: usize,
    pub(crate) ns: u64,
    pub(crate) would: u64,
    pub(crate) landed: u64,
    pub(crate) missed: u64,
}

/// [`Checked`] of a take of copy `id` (title range `key`); `home` asked once
/// per copy.
#[cfg(feature = "diagnostics")]
pub(crate) fn checked(id: u64, key: (u64, u64), c: Checked, home: impl FnOnce() -> usize) {
    count(stat::OLD_COMPARED, c.compared as u64);
    count(stat::OLD_NS, c.ns);
    count(stat::OLD_WOULD, c.would);
    count(stat::OLD_LANDED, c.landed);
    let missed = c.missed;
    if missed == 0 {
        return;
    }
    count(stat::MISSED, missed);
    let known = COPIES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|c| c.get(&id).map(|r| r.home));
    // (Asked outside the lock: it asks Windows and the copy.)
    let home = known.unwrap_or_else(home).min(HOMES - 1);
    MISSED_HOME[home].fetch_add(missed, Ordering::Relaxed);
    let mut g = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let row = g.get_or_insert_with(HashMap::new).entry(id).or_insert(CopyRow { key, home, missed: 0, mark: 0 });
    row.missed += missed;
}

fn tick() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(5);
    static LINE_FRAME: AtomicU64 = AtomicU64::new(0);
    let secs = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let next = NEXT.load(Ordering::Relaxed);
    if secs < next || NEXT.compare_exchange(next, secs + 5, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(LINE_FRAME.swap(frame, Ordering::Relaxed)).max(1);
    // Keepers no longer standing go.
    if let Some(k) = KEEPERS.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        k.retain(|_, v| {
            v.retain(|&(_, f)| f + KEEP_FRAMES >= frame);
            !v.is_empty()
        });
    }
    say(secs, frames);
}

fn say(secs: u64, frames: u64) {
    static MARK: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];
    let mut d = [0u64; stat::COUNT];
    for (k, v) in d.iter_mut().enumerate() {
        let now = STATS[k].load(Ordering::Relaxed);
        *v = now - MARK[k].swap(now, Ordering::Relaxed);
    }
    let per = |b: u64, unit: f64| format!("{:.2}", b as f64 / frames as f64 / unit);
    let landed_pages = LANDINGS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, Landings::pages);
    let keepers = KEEPERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, HashMap::len);
    let check = check_on();
    tracing::info!(
        secs,
        frames,
        takes_frame = per(d[stat::TAKES], 1.0),
        kept_mb_frame = per(d[stat::KEPT], 1e6),
        read_mb_frame = per(d[stat::READ], 1e6),
        taken_kb_frame = per(d[stat::TAKEN], 1e3),
        parts_noted_frame = per(d[stat::NOTED], 1.0),
        parts_first_frame = per(d[stat::FIRST], 1.0),
        landed_left_kb_frame = per(d[stat::LANDED_LEFT], 1e3),
        landed_kept_kb_frame = per(d[stat::RECORDED], 1e3),
        landed_pages_kept = landed_pages,
        keeper_pages = keepers,
        ms_frame = per(d[stat::NS], 1e6),
        old_compared_mb_frame = if check { per(d[stat::OLD_COMPARED], 1e6) } else { "-".into() },
        old_ms_frame = if check { per(d[stat::OLD_NS], 1e6) } else { "-".into() },
        old_would_take_kb_frame = if check { per(d[stat::OLD_WOULD], 1e3) } else { "-".into() },
        old_would_take_landed_kb_frame = if check { per(d[stat::OLD_LANDED], 1e3) } else { "-".into() },
        missed_kb_frame = if check { per(d[stat::MISSED], 1e3) } else { "-".into() },
        missed_by_home = if check { missed_by_home(frames) } else { "-".into() },
        "cpu newer journal (VICTORY_CPU_NEWER_JOURNAL): a frame's average since the last line of take_cpu_newer: takes, \
         MB kept from refreshes, MB read (parts the journal noted since the copy looked, or it never looked at), KB taken \
         and sent, 4 KiB parts read as noted and as not looked at, KB left out as landings put them, KB of landings kept \
         (pages kept), ms; with VICTORY_CPU_NEWER_JOURNAL_CHECK the old full compare's MB and ms, the KB it would take \
         (of it, as landings put them), and of the rest the KB in parts not read (missed), by the copy's home"
    );
    #[cfg(feature = "diagnostics")]
    if check {
        top(frames);
    }
}

#[cfg(feature = "diagnostics")]
fn missed_by_home(frames: u64) -> String {
    static MARK: [AtomicU64; HOMES] = [const { AtomicU64::new(0) }; HOMES];
    let parts: Vec<String> = (0..HOMES)
        .filter_map(|h| {
            let now = MISSED_HOME[h].load(Ordering::Relaxed);
            let d = now - MARK[h].swap(now, Ordering::Relaxed);
            (d != 0).then(|| format!("{}:{:.2}", crate::unwatch::home::NAMES[h], d as f64 / frames as f64 / 1e3))
        })
        .collect();
    if parts.is_empty() { "-".into() } else { parts.join(" ") }
}

#[cfg(not(feature = "diagnostics"))]
fn missed_by_home(_: u64) -> String {
    "-".into()
}

/// The 10 copies that missed most since the last line.
#[cfg(feature = "diagnostics")]
fn top(frames: u64) {
    let mut rows: Vec<(CopyRow, u64)> = {
        let mut g = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = g.as_mut() else {
            return;
        };
        c.values_mut()
            .filter_map(|r| {
                let d = r.missed - r.mark;
                r.mark = r.missed;
                (d != 0).then_some((*r, d))
            })
            .collect()
    };
    rows.sort_by_key(|(r, d)| (std::cmp::Reverse(*d), r.key));
    for (rank, (r, d)) in rows.into_iter().take(10).enumerate() {
        tracing::info!(
            rank = rank + 1,
            copy = format_args!("{:#x}+{:#x}", r.key.0, r.key.1),
            home = crate::unwatch::home::NAMES[r.home],
            missed_kb_frame = format!("{:.2}", d as f64 / frames as f64 / 1e3),
            missed_kb_total = format!("{:.1}", r.missed as f64 / 1e3),
            "cpu newer journal missed copy"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_take_reads_only_what_was_noted_since_or_never_looked_at() {
        let mut seen = HashMap::new();
        let at = 0x100_0000;
        // First look: every part, nothing noted.
        let p = plan(&mut seen, at + 100, at + 3 * PART, 5, |_| 0);
        assert_eq!(p.read, [(at + 100, at + 3 * PART)]);
        assert_eq!((p.first, p.noted, p.skipped), (3, 0, 0));
        // Nothing noted since: nothing read.
        let p = plan(&mut seen, at + 100, at + 3 * PART, 9, |_| 5);
        assert!(p.read.is_empty());
        assert_eq!(p.skipped as usize, 3 * PART - 100);
        // The middle part noted after the look.
        let p = plan(&mut seen, at + 100, at + 3 * PART, 12, |part| if part == at / PART + 1 { 10 } else { 3 });
        assert_eq!(p.read, [(at + PART, at + 2 * PART)]);
        assert_eq!((p.first, p.noted), (0, 1));
        // Looked at again at 12: the same note is old now.
        let p = plan(&mut seen, at + 100, at + 3 * PART, 13, |part| if part == at / PART + 1 { 10 } else { 3 });
        assert!(p.read.is_empty());
        // More of the first part than was looked at: those bytes read, and
        // with nothing noted the part's look grows.
        let p = plan(&mut seen, at, at + PART, 14, |_| 3);
        assert_eq!(p.read, [(at, at + PART)]);
        assert_eq!(p.first, 1);
        assert!(plan(&mut seen, at, at + PART, 15, |_| 3).read.is_empty());
        // Noted after: all of it again.
        assert_eq!(plan(&mut seen, at, at + PART, 16, |_| 15).read, [(at, at + PART)]);
        // A part apart from what was looked at in it: read, and that is what
        // the part holds then.
        let mut seen = HashMap::new();
        plan(&mut seen, at, at + 64, 1, |_| 0);
        let p = plan(&mut seen, at + 128, at + 192, 2, |_| 0);
        assert_eq!(p.read, [(at + 128, at + 192)]);
        assert_eq!(seen[&(at / PART)], Part { stamp: 2, lo: 128, hi: 192 });
    }

    #[test]
    fn landed_dwords_are_left_out_and_others_taken() {
        let mut l = Landings::new(4);
        let at = 0x20_0000 + PART - 8;
        // A landing over the end of one page and the start of the next.
        l.put(at, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(l.pages(), 2);
        let mut title = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0];
        // The CPU wrote one byte of the third dword since.
        title[9] = 99;
        let (take, left) = l.not_landed(at, &title, &[(0, 20)]);
        assert_eq!(take, [(8, 4), (16, 4)]);
        assert_eq!(left, 12);
        // Unaligned run ends: a dword cut to the run.
        let (take, left) = l.not_landed(at, &title, &[(2, 4)]);
        assert!(take.is_empty());
        assert_eq!(left, 4);
    }

    #[test]
    fn landings_keep_two_generations() {
        let mut l = Landings::new(2);
        for page in 0..3 {
            l.put(page * PART, &[7]);
        }
        // Page 0 is in the old generation, still there.
        assert!(l.get(0).is_some());
        l.put(0, &[8]);
        l.put(3 * PART, &[7]);
        l.put(4 * PART, &[7]);
        assert!(l.get(1).is_none());
        assert_eq!(l.get(0).map(|p| p.bytes[0]), Some(8));
        assert_eq!(l.pages(), 4);
    }

    #[test]
    fn a_landing_is_kept_only_over_another_copys_range() {
        let mut k = Keepers::new();
        keep_into(&mut k, 7, 0x10_0000, 0x10_0100, 10);
        assert!(!kept_by_other_in(&k, 7, 0x10_0000, 0x10_0100, 10));
        assert!(kept_by_other_in(&k, 8, 0x10_0000, 0x10_0100, 10));
        assert!(kept_by_other_in(&k, 0, 0x10_8000, 0x10_9000, 12));
        // Stood two frames.
        assert!(!kept_by_other_in(&k, 0, 0x10_8000, 0x10_9000, 13));
        assert!(!kept_by_other_in(&k, 0, 0x20_0000, 0x20_0100, 10));
    }

    #[test]
    fn the_check_counts_what_lies_outside_the_reads() {
        let read = [(100, 200), (300, 400)];
        assert_eq!(outside(&[(150, 250)], &read), 50);
        assert_eq!(outside(&[(0, 50), (180, 320)], &read), 50 + 100);
        assert_eq!(outside(&[(100, 200)], &read), 0);
    }
}
