//! Diagnostic (`VICTORY_CPU_NEWER_WHY=1`, diagnostics builds; off by
//! default, and nothing of it runs when off): who put the bytes that
//! `Shadow::take_cpu_newer` finds differing.
//!
//! With card inputs for every shader-written range (`crate::rtcard`), a
//! refresh of a copy in the card's memory compares the shader-written
//! ranges of title memory with the copy's CPU side dword by dword and takes
//! the dwords that differ as "the CPU wrote them since". In the city save
//! (RT on, card pools on, `VICTORY_NO_GUARDS=1`, `VICTORY_WC_NO_BACK=1`,
//! 2026-12-03) that was ~11 MB compared and ~850 KB found differing a
//! frame, yet the writer census (`crate::writers`), with ~230 sampled pages
//! a frame no-access at the title's address, saw no touch of the title's
//! CPU there at all: every differing byte in a watched page was "missed".
//! So those bytes come through other addresses, or from no write at all.
//! This sorts them.
//!
//! **What is kept** (all by title address, while the switch is on):
//! - every landing (`land::piece`: a card copy's fetched pieces and a PC
//!   copy's copy-back; `Shadow::put_landed`: the relay's and the card's
//!   merges) keeps, per 4 KiB page it put bytes in, the bytes it landed
//!   there (the card's bytes) and when (a number counted up with every
//!   event here, and the frame); at most `VICTORY_CPU_NEWER_WHY_PAGES`
//!   pages (8192, 32 MiB) a generation, two generations;
//! - the writers the runtime serves, per 4 KiB page: DirectStorage (into
//!   pages through our view, or at an address), the kernel's file reads
//!   (`watch::kernel_writing`, DirectStorage's too), Bink frames, and our
//!   own writes at submission (`watch::wrote`);
//! - who noted each 64 KiB block in the journal last (`watch::noting`'s
//!   source: kernel, guards, landing beside the guards, owner, ours, arena,
//!   heap hooks), and when;
//! - the in-place buffers (`Shadow::placed`), which the card writes title
//!   memory through directly.
//!
//! **At a compare.** Each differing run is cut at 4 KiB pages; for each
//! piece, with "since" meaning after this copy last compared that page
//! (or ever, if it never did), the first that holds:
//! 1. `landing_since`: a landing put bytes in the page since; of it
//!    `equal`, the bytes title memory now holds as that landing put them
//!    (the card's bytes: a landing through another copy of the same
//!    memory, which the copy's CPU side never saw: our own data);
//! 2. `equal_to_card`: title memory holds what an older landing put there
//!    (those bytes; the rest of the piece goes on down the list);
//! 3. `hle`: a writer the runtime serves wrote the page since, by writer;
//! 4. `heap_hooks`: the journal's last note of the block since is the heap
//!    hooks';
//! 5. `journal`: another note of the journal since, by who noted it;
//! 6. `card_direct`: the card writes the memory directly: the copy lies in
//!    front of a card pool or is a `VICTORY_WC_BAR` copy, or the page is in
//!    a card pool's front or under an in-place buffer;
//! 7. `alias_view`: the title shows the page at other addresses too
//!    (`inplace::shown_elsewhere`), where it may have written it;
//! 8. `unexplained`; of it `zero` (title memory reads zero there: a page
//!    not there reads as zeros) and `old` (a landing, writer or note was
//!    seen there, but before the copy last compared the page).
//!
//! Landings and writers are also looked for at the other addresses the
//! title shows the page at.
//!
//! Every 5 s one line ("cpu newer why"), a frame's average since the last
//! line, and the 10 copies with most unexplained bytes in that time ("cpu
//! newer why copy", with their home as the unwatch census names it).
//!
//! shortcut: "since" is per page and per copy (by its number), so a
//! landing in the same frame before the compare counts as since, as it
//! should; a refresh that took a page whole in between is not seen, which
//! only makes fewer bytes differ.

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

const PAGE: usize = 4096;
const BLOCK: usize = 64 << 10;
/// Copies in the 5 s list.
const TOP: usize = 10;

/// `VICTORY_CPU_NEWER_WHY=1` (diagnostics builds).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(feature = "diagnostics") && crate::asked_for!("VICTORY_CPU_NEWER_WHY");
        if on && !crate::rtcard::tracking() {
            tracing::warn!(
                "VICTORY_CPU_NEWER_WHY: card inputs are off (VICTORY_CARD_INPUTS_ALL / VICTORY_HWRT_CARD_INPUTS, on by \
                 default with VICTORY_HW_RT=1), so take_cpu_newer never runs and there is nothing to sort"
            );
        }
        on
    })
}

fn landed_cap() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_CPU_NEWER_WHY_PAGES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8192).max(16))
}

/// Who wrote, besides the journal's sources (`crate::watch::source`).
pub(crate) mod who {
    /// A landing of a copy in the card's memory.
    pub(crate) const LANDED_CARD: u8 = 0;
    /// A landing of a copy in the PC's memory (the copy-back, the relay's merge).
    pub(crate) const LANDED_PC: u8 = 1;
    pub(crate) const LANDINGS: usize = 2;
    /// Writers the runtime serves.
    pub(crate) const DS_PAGES: u8 = 0;
    pub(crate) const DS_WRITTEN: u8 = 1;
    pub(crate) const FILES: u8 = 2;
    pub(crate) const BINK: u8 = 3;
    pub(crate) const OURS: u8 = 4;
    pub(crate) const HLE: usize = 5;
    pub(crate) const HLE_NAMES: [&str; HLE] = ["dstorage_pages", "dstorage_written", "files_kernel", "bink", "ours_at_submission"];
}

/// A journal's source of heap hooks (`crate::watch::source::HEAP_HOOKS`).
const HEAP_HOOKS: u8 = 7;
/// The journal's sources (`crate::watch::source::NAMES`).
const SOURCES: usize = 8;

/// Numbers events here, in order; 0 is "never".
static SEQ: AtomicU64 = AtomicU64::new(0);

fn next_seq() -> u64 {
    SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

/// When something happened, and who did it.
#[derive(Clone, Copy, Default)]
struct Mark {
    seq: u64,
    frame: u64,
    who: u8,
}

/// The bytes landings put in a 4 KiB page, the latest for each byte.
struct Landed {
    mark: Mark,
    bytes: Box<[u8]>,
    /// A bit for each byte a landing put.
    valid: [u64; PAGE / 64],
}

impl Landed {
    fn new() -> Landed {
        Landed { mark: Mark::default(), bytes: vec![0; PAGE].into_boxed_slice(), valid: [0; PAGE / 64] }
    }

    fn put(&mut self, at: usize, bytes: &[u8]) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        for i in at..at + bytes.len() {
            self.valid[i / 64] |= 1 << (i % 64);
        }
    }

    /// Of `title` (bytes from offset `at` in the page): how many are as a
    /// landing put them.
    fn equal(&self, at: usize, title: &[u8]) -> u64 {
        title.iter().enumerate().filter(|&(k, &b)| self.valid[(at + k) / 64] >> ((at + k) % 64) & 1 != 0 && self.bytes[at + k] == b).count()
            as u64
    }
}

/// Two generations of a map: when the new one is full it becomes the old,
/// and the old is dropped.
struct Gen<K, V> {
    now: HashMap<K, V>,
    old: HashMap<K, V>,
    cap: usize,
}

impl<K: Hash + Eq + Copy, V> Gen<K, V> {
    fn new(cap: usize) -> Self {
        Gen { now: HashMap::new(), old: HashMap::new(), cap }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.now.get(key).or_else(|| self.old.get(key))
    }

    fn slot(&mut self, key: K, make: impl FnOnce() -> V) -> &mut V {
        if !self.now.contains_key(&key) && self.now.len() >= self.cap {
            self.old = std::mem::take(&mut self.now);
        }
        match self.old.remove(&key) {
            Some(v) => self.now.entry(key).or_insert(v),
            None => self.now.entry(key).or_insert_with(make),
        }
    }

    fn len(&self) -> usize {
        self.now.len() + self.old.len()
    }
}

/// Bytes counted, since the start.
#[derive(Clone, Copy, Default)]
struct Tally {
    compared: u64,
    differing: u64,
    landing_since: [u64; who::LANDINGS],
    landing_equal: u64,
    equal_to_card: u64,
    hle: [u64; who::HLE],
    heap_hooks: u64,
    journal: [u64; SOURCES],
    card_direct: u64,
    alias_view: u64,
    unexplained: u64,
    unexplained_zero: u64,
    unexplained_old: u64,
    /// Bytes x frames since the write, for the averages.
    landing_age: u64,
    hle_age: u64,
    journal_age: u64,
    /// What the hooks saw: bytes landed, bytes the writers wrote.
    landed: u64,
    written: u64,
    /// By part of the card pools' reservation ([`part::NAMES`]): bytes
    /// compared, differing, and of these by who ([`part::LANDING`] ..).
    parts: [[u64; part::KINDS]; part::PARTS],
}

/// The per-part split of [`Tally`]: which part of the card pools'
/// reservation (`VICTORY_CARD_POOLS`) a page lies in, and what is counted
/// there.
pub(crate) mod part {
    /// The PC lead before the card part (the descriptor heap; its last
    /// 27 MiB the 174 MiB buffer's part before the card part).
    pub(crate) const LEAD: usize = 0;
    /// The 100 MiB cached back behind the card part.
    pub(crate) const BACK: usize = 1;
    /// Anywhere else (the card part itself counts as card_direct).
    pub(crate) const ELSEWHERE: usize = 2;
    pub(crate) const PARTS: usize = 3;
    pub(crate) const NAMES: [&str; PARTS] = ["lead", "back", "elsewhere"];
    pub(crate) const COMPARED: usize = 0;
    pub(crate) const DIFFERING: usize = 1;
    pub(crate) const LANDING: usize = 2;
    pub(crate) const HEAP_HOOKS: usize = 3;
    pub(crate) const GUARDS: usize = 4;
    /// Writers the runtime serves, other journal notes, card direct, alias,
    /// unexplained.
    pub(crate) const OTHER: usize = 5;
    pub(crate) const KINDS: usize = 6;
    pub(crate) const KIND_NAMES: [&str; KINDS] = ["compared", "differing", "landing", "heap_hooks", "guards", "other"];

    /// The part title address `at` lies in, of a reservation whose lead is
    /// `[lead, front)` and back `[front_end, end)` (`lead` 0: none made).
    pub(crate) fn of(at: usize, lead: usize, front: usize, front_end: usize, end: usize) -> usize {
        if lead != 0 && (lead..front).contains(&at) {
            LEAD
        } else if lead != 0 && (front_end..end).contains(&at) {
            BACK
        } else {
            ELSEWHERE
        }
    }
}

impl Tally {
    fn since(&self, o: &Tally) -> Tally {
        let sub = |a: &[u64], b: &[u64], out: &mut [u64]| {
            for ((x, y), z) in a.iter().zip(b).zip(out.iter_mut()) {
                *z = x - y;
            }
        };
        let mut t = Tally {
            compared: self.compared - o.compared,
            differing: self.differing - o.differing,
            landing_equal: self.landing_equal - o.landing_equal,
            equal_to_card: self.equal_to_card - o.equal_to_card,
            heap_hooks: self.heap_hooks - o.heap_hooks,
            card_direct: self.card_direct - o.card_direct,
            alias_view: self.alias_view - o.alias_view,
            unexplained: self.unexplained - o.unexplained,
            unexplained_zero: self.unexplained_zero - o.unexplained_zero,
            unexplained_old: self.unexplained_old - o.unexplained_old,
            landing_age: self.landing_age - o.landing_age,
            hle_age: self.hle_age - o.hle_age,
            journal_age: self.journal_age - o.journal_age,
            landed: self.landed - o.landed,
            written: self.written - o.written,
            ..Tally::default()
        };
        sub(&self.landing_since, &o.landing_since, &mut t.landing_since);
        sub(&self.hle, &o.hle, &mut t.hle);
        sub(&self.journal, &o.journal, &mut t.journal);
        for (p, (a, b)) in t.parts.iter_mut().zip(self.parts.iter().zip(&o.parts)) {
            sub(a, b, p);
        }
        t
    }
}

/// A copy compared, by its number.
#[derive(Clone, Copy)]
struct CopyRow {
    key: (u64, u64),
    home: usize,
    compared: u64,
    differing: u64,
    unexplained: u64,
    /// The same at the last line.
    mark: [u64; 3],
}

struct State {
    landed: Gen<usize, Landed>,
    hle: Gen<usize, Mark>,
    journal: Gen<usize, Mark>,
    /// (copy, 4 KiB page): when the copy last compared it.
    compared_at: Gen<(u64, usize), u64>,
    /// In-place buffers: start to end.
    placed: BTreeMap<usize, usize>,
    copies: HashMap<u64, CopyRow>,
    all: Tally,
    mark: Tally,
}

impl State {
    fn new() -> State {
        State {
            landed: Gen::new(landed_cap()),
            hle: Gen::new(1 << 20),
            journal: Gen::new(1 << 18),
            compared_at: Gen::new(1 << 20),
            placed: BTreeMap::new(),
            copies: HashMap::new(),
            all: Tally::default(),
            mark: Tally::default(),
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn with_state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    f(state().get_or_insert_with(State::new))
}

/// Cuts `[at, at + len)` at 4 KiB pages: (page, offset in it, bytes).
fn pages(at: usize, len: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let end = at.saturating_add(len);
    let mut a = at;
    std::iter::from_fn(move || {
        if a >= end {
            return None;
        }
        let page = a / PAGE;
        let next = ((page + 1) * PAGE).min(end);
        let out = (page, a - page * PAGE, next - a);
        a = next;
        Some(out)
    })
}

/// A landing put `bytes` (the card's, as landed) into title memory at `at`.
pub(crate) fn landed(at: usize, bytes: &[u8], who: u8) {
    let (seq, frame) = (next_seq(), crate::frame::current());
    with_state(|s| landed_into(s, at, bytes, Mark { seq, frame, who }));
}

fn landed_into(s: &mut State, at: usize, bytes: &[u8], mark: Mark) {
    s.all.landed += bytes.len() as u64;
    let mut k = 0;
    for (page, off, n) in pages(at, bytes.len()) {
        let slot = s.landed.slot(page, Landed::new);
        slot.put(off, &bytes[k..k + n]);
        slot.mark = mark;
        k += n;
    }
}

/// A writer the runtime serves (`who::DS_PAGES` and on) wrote, or is about
/// to write, title memory `[at, at + len)`.
pub(crate) fn hle_wrote(at: usize, len: usize, who: u8) {
    if len == 0 {
        return;
    }
    let (seq, frame) = (next_seq(), crate::frame::current());
    with_state(|s| hle_into(s, at, len, Mark { seq, frame, who }));
}

fn hle_into(s: &mut State, at: usize, len: usize, mark: Mark) {
    s.all.written += len as u64;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        *s.hle.slot(page, Mark::default) = mark;
    }
}

/// The journal noted the 64 KiB block `block` (an index), by `source`
/// (`crate::watch::source`). Called with the journal held: takes only this
/// file's lock.
pub(crate) fn journal_noted(block: usize, source: u8) {
    let (seq, frame) = (next_seq(), crate::frame::current());
    with_state(|s| *s.journal.slot(block, Mark::default) = Mark { seq, frame, who: source });
}

/// An in-place buffer over title memory `[start, end)` was made.
pub(crate) fn placed(start: usize, end: usize) {
    with_state(|s| {
        s.placed.insert(start, end);
    });
}

/// The in-place buffer at `start` went.
pub(crate) fn placed_gone(start: usize) {
    with_state(|s| {
        s.placed.remove(&start);
    });
}

fn under_placed(s: &State, at: usize, end: usize) -> bool {
    s.placed.range(..end).next_back().is_some_and(|(_, &e)| e > at)
}

/// `Shadow::take_cpu_newer` of copy `id` (title range `key`) compared title
/// memory from `from` (`title`, as read) with the copy's CPU side and found
/// `runs` differing (offsets from `from`, lengths). `home`: the copy's home
/// in the unwatch census's terms (`crate::unwatch::home`), asked once.
pub(crate) fn compared(id: u64, key: (u64, u64), from: usize, title: &[u8], runs: &[(usize, usize)], home: impl FnOnce() -> usize) {
    let to = from + title.len();
    if from >= to {
        return;
    }
    let known = state().as_ref().and_then(|s| s.copies.get(&id).map(|c| c.home));
    // (Asked outside the lock: it asks Windows and the copy.)
    let home = known.unwrap_or_else(home);
    let differing = runs.iter().any(|r| r.1 != 0);
    let aliases = if differing { crate::inplace::shown_elsewhere(from, to) } else { Vec::new() };
    let copy_direct = matches!(home, crate::unwatch::home::CARD_POOL | crate::unwatch::home::WC_BAR);
    let (seq, frame) = (next_seq(), crate::frame::current());
    with_state(|s| {
        let copy = s.copies.entry(id).or_insert(CopyRow { key, home, compared: 0, differing: 0, unexplained: 0, mark: [0; 3] });
        copy.compared += title.len() as u64;
        let before = s.all.unexplained;
        let (lead, front, front_end, end) = crate::cardpool::parts();
        sort(s, &Compare { id, from, title, runs, aliases: &aliases, copy_direct, seq, frame }, |at| {
            (crate::cardpool::in_front(at as u64, PAGE as u64), part::of(at, lead, front, front_end, end))
        });
        let unexplained = s.all.unexplained - before;
        let differing: u64 = runs.iter().map(|r| r.1 as u64).sum();
        if let Some(copy) = s.copies.get_mut(&id) {
            copy.differing += differing;
            copy.unexplained += unexplained;
        }
    });
    tick();
}

/// One compare, as [`sort`] takes it.
struct Compare<'a> {
    id: u64,
    from: usize,
    title: &'a [u8],
    runs: &'a [(usize, usize)],
    /// `inplace::shown_elsewhere` of the range.
    aliases: &'a [(usize, Vec<usize>)],
    copy_direct: bool,
    seq: u64,
    frame: u64,
}

/// The addresses the title shows title address `at` at, besides `at`.
fn alias_addresses(aliases: &[(usize, Vec<usize>)], at: usize) -> impl Iterator<Item = usize> + '_ {
    let block = at / BLOCK * BLOCK;
    aliases.iter().filter(move |(b, _)| *b == block).flat_map(move |(_, others)| others.iter().filter(move |&&o| o != block).map(move |&o| o + at % BLOCK))
}

/// Counts the differing bytes of compare `c` by who put them, and notes the
/// compared pages compared now. `pool(at)`: whether the 4 KiB page at `at`
/// lies in front of a card pool, and which part of the reservation it lies
/// in ([`part`]).
fn sort(s: &mut State, c: &Compare, pool: impl Fn(usize) -> (bool, usize)) {
    let to = c.from + c.title.len();
    s.all.compared += c.title.len() as u64;
    for (page, _, len) in pages(c.from, c.title.len()) {
        s.all.parts[pool(page * PAGE).1][part::COMPARED] += len as u64;
    }
    for &(a, n) in c.runs {
        let at = c.from + a;
        for (page, off, len) in pages(at, n) {
            let here = page * PAGE + off;
            let t = &c.title[here - c.from..here - c.from + len];
            s.all.differing += len as u64;
            let (pool_front, within) = pool(page * PAGE);
            let by = &mut s.all.parts[within];
            by[part::DIFFERING] += len as u64;
            // (Whoever is found below; the landing's equal bytes left out
            // when it is older are counted with it.)
            let kind = |landing: bool, hooks: bool, guards: bool| {
                if landing {
                    part::LANDING
                } else if hooks {
                    part::HEAP_HOOKS
                } else if guards {
                    part::GUARDS
                } else {
                    part::OTHER
                }
            };
            let last = s.compared_at.get(&(c.id, page)).copied().unwrap_or(0);
            let mut addresses = vec![here];
            addresses.extend(alias_addresses(c.aliases, here));
            // The latest landing at any of them, and its equal bytes.
            let landing = addresses
                .iter()
                .filter_map(|&x| s.landed.get(&(x / PAGE)).map(|l| (l.mark, l.equal(x % PAGE, t))))
                .max_by_key(|(m, _)| m.seq);
            let hle = addresses.iter().filter_map(|&x| s.hle.get(&(x / PAGE)).copied()).max_by_key(|m| m.seq);
            let journal = addresses.iter().filter_map(|&x| s.journal.get(&(x / BLOCK)).copied()).max_by_key(|m| m.seq);
            let age = |m: Mark| c.frame.saturating_sub(m.frame) * len as u64;
            let mut left = len as u64;
            if let Some((m, equal)) = landing {
                if m.seq > last {
                    s.all.parts[within][kind(true, false, false)] += left;
                    s.all.landing_since[usize::from(m.who).min(who::LANDINGS - 1)] += left;
                    s.all.landing_equal += equal;
                    s.all.landing_age += age(m);
                    continue;
                }
                s.all.parts[within][part::LANDING] += equal;
                s.all.equal_to_card += equal;
                left -= equal;
                if left == 0 {
                    continue;
                }
            }
            let since = |m: &Option<Mark>| m.filter(|m| m.seq > last);
            if let Some(m) = since(&hle) {
                s.all.parts[within][part::OTHER] += left;
                s.all.hle[usize::from(m.who).min(who::HLE - 1)] += left;
                s.all.hle_age += c.frame.saturating_sub(m.frame) * left;
                continue;
            }
            if let Some(m) = since(&journal) {
                s.all.parts[within][kind(false, m.who == HEAP_HOOKS, m.who == crate::watch::source::GUARDS)] += left;
                if m.who == HEAP_HOOKS {
                    s.all.heap_hooks += left;
                } else {
                    s.all.journal[usize::from(m.who).min(SOURCES - 1)] += left;
                }
                s.all.journal_age += c.frame.saturating_sub(m.frame) * left;
                continue;
            }
            s.all.parts[within][part::OTHER] += left;
            if c.copy_direct || pool_front || under_placed(s, page * PAGE, (page + 1) * PAGE) {
                s.all.card_direct += left;
                continue;
            }
            if addresses.len() > 1 {
                s.all.alias_view += left;
                continue;
            }
            s.all.unexplained += left;
            s.all.unexplained_zero += t.iter().filter(|&&b| b == 0).count() as u64;
            if landing.is_some() || hle.is_some() || journal.is_some() {
                s.all.unexplained_old += left;
            }
        }
    }
    for page in c.from / PAGE..to.div_ceil(PAGE) {
        *s.compared_at.slot((c.id, page), || 0) = c.seq;
    }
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
    say(secs, frames);
}

/// [`Tally::parts`] for the line: `part:kind=KB ..;` a frame.
fn by_part(t: &Tally, frames: u64) -> String {
    let mut out = Vec::new();
    for (p, kinds) in t.parts.iter().enumerate() {
        let v: Vec<String> = kinds.iter().zip(part::KIND_NAMES).map(|(&b, n)| format!("{n}={:.1}", b as f64 / frames as f64 / 1e3)).collect();
        out.push(format!("{}:{}", part::NAMES[p], v.join(",")));
    }
    out.join(" ")
}

fn say(secs: u64, frames: u64) {
    let (i, kept, mut top) = {
        let mut g = state();
        let Some(s) = g.as_mut() else {
            return;
        };
        let i = s.all.since(&s.mark);
        s.mark = s.all;
        let mut top: Vec<(CopyRow, [u64; 3])> = Vec::new();
        for c in s.copies.values_mut() {
            let now = [c.compared, c.differing, c.unexplained];
            let d = [now[0] - c.mark[0], now[1] - c.mark[1], now[2] - c.mark[2]];
            c.mark = now;
            if d[2] != 0 {
                top.push((*c, d));
            }
        }
        (i, [s.landed.len(), s.hle.len(), s.journal.len(), s.placed.len()], top)
    };
    let kb = |b: u64| format!("{:.1}", b as f64 / frames as f64 / 1e3);
    let ages = |sum: u64, of: u64| if of == 0 { "-".to_string() } else { format!("{:.1}", sum as f64 / of as f64) };
    let named = |names: &[&str], v: &[u64]| -> String {
        let parts: Vec<String> = names.iter().zip(v).filter(|(_, b)| **b != 0).map(|(n, &b)| format!("{n}:{}", kb(b))).collect();
        if parts.is_empty() { "-".into() } else { parts.join(" ") }
    };
    let landing: u64 = i.landing_since.iter().sum();
    let hle: u64 = i.hle.iter().sum();
    let journal: u64 = i.journal.iter().sum();
    tracing::info!(
        secs,
        frames,
        compared_mb_frame = format!("{:.2}", i.compared as f64 / frames as f64 / 1e6),
        differing_kb_frame = kb(i.differing),
        landing_since_kb = kb(landing),
        landing_since_card_kb = kb(i.landing_since[who::LANDED_CARD as usize]),
        landing_since_pc_kb = kb(i.landing_since[who::LANDED_PC as usize]),
        landing_since_equal_to_card_kb = kb(i.landing_equal),
        equal_to_card_no_landing_since_kb = kb(i.equal_to_card),
        hle_writer_kb = kb(hle),
        hle_writer = named(&who::HLE_NAMES, &i.hle),
        heap_hooks_kb = kb(i.heap_hooks),
        card_direct_kb = kb(i.card_direct),
        journal_other_kb = kb(journal),
        journal_other = named(&crate::watch::source::NAMES, &i.journal),
        alias_view_kb = kb(i.alias_view),
        unexplained_kb = kb(i.unexplained),
        unexplained_title_zero_kb = kb(i.unexplained_zero),
        unexplained_old_writer_kb = kb(i.unexplained_old),
        landing_frames_ago = ages(i.landing_age, landing),
        hle_frames_ago = ages(i.hle_age, hle),
        journal_frames_ago = ages(i.journal_age, journal + i.heap_hooks),
        landed_kb_frame = kb(i.landed),
        hle_written_kb_frame = kb(i.written),
        landed_pages_kept = kept[0],
        hle_pages_kept = kept[1],
        journal_blocks_kept = kept[2],
        in_place_buffers = kept[3],
        by_part = %by_part(&i, frames),
        "cpu newer why (VICTORY_CPU_NEWER_WHY): a frame's average since the last line of take_cpu_newer's MB compared and \
         KB differing, the differing KB by who put them: a landing since the copy last compared the page (card or PC copy; \
         of it, bytes equal to what it landed), bytes equal to an older landing's, a writer the runtime serves, the heap \
         hooks, the journal's other notes, memory the card writes directly, a page the title shows elsewhere too, and \
         unexplained (of it, title bytes zero; a writer seen before the last compare); by_part: the same KB a frame by \
         part of the card pools' reservation (lead: the PC part before the card part, its descriptor heap; back: the cached \
         part behind it), compared, differing, and of it landing, heap hooks, guards and the rest"
    );
    top.sort_by_key(|(c, d)| (std::cmp::Reverse(d[2]), c.key));
    for (rank, (c, d)) in top.into_iter().take(TOP).enumerate() {
        tracing::info!(
            rank = rank + 1,
            copy = format_args!("{:#x}+{:#x}", c.key.0, c.key.1),
            home = crate::unwatch::home::NAMES[c.home.min(crate::unwatch::home::COUNT - 1)],
            compared_mb_frame = format!("{:.2}", d[0] as f64 / frames as f64 / 1e6),
            differing_kb_frame = kb(d[1]),
            unexplained_kb_frame = kb(d[2]),
            unexplained_kb_total = format!("{:.1}", c.unexplained as f64 / 1e3),
            "cpu newer why copy"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(s: &mut State, id: u64, from: usize, title: &[u8], runs: &[(usize, usize)], seq: u64) {
        sort(s, &Compare { id, from, title, runs, aliases: &[], copy_direct: false, seq, frame: 10 }, |_| (false, part::ELSEWHERE));
    }

    fn mark(seq: u64, who: u8) -> Mark {
        Mark { seq, frame: 8, who }
    }

    #[test]
    fn a_landing_since_with_its_own_bytes_is_ours() {
        let mut s = State::new();
        let at = 0x10_0000;
        landed_into(&mut s, at + 16, &[1, 2, 3, 4, 5, 6, 7, 8], mark(1, who::LANDED_CARD));
        let mut title = vec![0u8; 64];
        title[16..24].copy_from_slice(&[1, 2, 3, 4, 9, 9, 9, 9]);
        compare(&mut s, 7, at, &title, &[(16, 8)], 2);
        assert_eq!(s.all.differing, 8);
        assert_eq!(s.all.landing_since[0], 8);
        assert_eq!(s.all.landing_equal, 4);
        assert_eq!(s.all.landing_age, 2 * 8);
        // Compared since: the same bytes again are an older landing's.
        compare(&mut s, 7, at, &title, &[(16, 8)], 3);
        assert_eq!(s.all.equal_to_card, 4);
        assert_eq!(s.all.unexplained, 4);
        assert_eq!(s.all.unexplained_old, 4);
    }

    #[test]
    fn writers_and_the_journal_since_the_last_compare() {
        let mut s = State::new();
        let at = 0x20_0000;
        hle_into(&mut s, at, PAGE, mark(1, who::BINK));
        *s.journal.slot((at + PAGE) / BLOCK, Mark::default) = mark(2, HEAP_HOOKS);
        let title = vec![1u8; 3 * PAGE];
        compare(&mut s, 1, at, &title, &[(PAGE - 4, 8)], 3);
        // 4 bytes in the page Bink wrote, 4 in the next, which only the
        // journal's block holds.
        assert_eq!(s.all.hle[who::BINK as usize], 4);
        assert_eq!(s.all.heap_hooks, 4);
        // Another copy never compared these pages: still since for it.
        compare(&mut s, 2, at, &title, &[(0, 4)], 4);
        assert_eq!(s.all.hle[who::BINK as usize], 8);
        // The first copy compared them after: nothing new.
        compare(&mut s, 1, at, &title, &[(0, 4)], 5);
        assert_eq!(s.all.unexplained, 4);
        assert_eq!(s.all.unexplained_old, 4);
        assert_eq!(s.all.unexplained_zero, 0);
    }

    /// The split by part of the card pools' reservation: the lead, the back,
    /// anywhere else; what is compared and differs, by who.
    #[test]
    fn differing_bytes_are_split_by_part_of_the_reservation() {
        let (lead, front, front_end, end) = (0x1000_0000, 0x1260_0000, 0x1550_0000, 0x1b90_0000);
        assert_eq!(part::of(0x1000_0000, lead, front, front_end, end), part::LEAD);
        assert_eq!(part::of(0x125f_ffff, lead, front, front_end, end), part::LEAD);
        assert_eq!(part::of(0x1260_0000, lead, front, front_end, end), part::ELSEWHERE, "the card part");
        assert_eq!(part::of(0x1550_0000, lead, front, front_end, end), part::BACK);
        assert_eq!(part::of(0x1b90_0000, lead, front, front_end, end), part::ELSEWHERE);
        assert_eq!(part::of(0x1000_0000, 0, 0, 0, 0), part::ELSEWHERE, "no reservation made");
        let mut s = State::new();
        // Page 0 in the lead, noted by the heap hooks; page 1 in the back,
        // noted by the guards; page 2 elsewhere, nothing noted.
        let at = 0x20_0000;
        *s.journal.slot(at / BLOCK, Mark::default) = mark(1, HEAP_HOOKS);
        *s.journal.slot((at + BLOCK) / BLOCK, Mark::default) = mark(2, crate::watch::source::GUARDS);
        let title = vec![1u8; 2 * BLOCK + PAGE];
        let pool = |x: usize| (false, [part::LEAD, part::BACK, part::ELSEWHERE][(x - at) / BLOCK]);
        sort(&mut s, &Compare { id: 1, from: at, title: &title, runs: &[(0, 8), (BLOCK, 16), (2 * BLOCK, 4)], aliases: &[], copy_direct: false, seq: 3, frame: 10 }, pool);
        let p = s.all.parts;
        assert_eq!(p[part::LEAD][part::COMPARED], BLOCK as u64);
        assert_eq!(p[part::BACK][part::COMPARED], BLOCK as u64);
        assert_eq!(p[part::ELSEWHERE][part::COMPARED], PAGE as u64);
        assert_eq!((p[part::LEAD][part::DIFFERING], p[part::LEAD][part::HEAP_HOOKS]), (8, 8));
        assert_eq!((p[part::BACK][part::DIFFERING], p[part::BACK][part::GUARDS]), (16, 16));
        assert_eq!((p[part::ELSEWHERE][part::DIFFERING], p[part::ELSEWHERE][part::OTHER]), (4, 4));
        assert!(by_part(&s.all, 1).starts_with("lead:compared=65.5,differing=0.0"));
    }

    #[test]
    fn card_direct_alias_and_zero() {
        let mut s = State::new();
        let at = 0x40_0000;
        s.placed.insert(at, at + PAGE);
        let title = vec![0u8; 2 * PAGE];
        compare(&mut s, 1, at, &title, &[(0, 8), (PAGE, 8)], 1);
        assert_eq!(s.all.card_direct, 8);
        assert_eq!(s.all.unexplained, 8);
        assert_eq!(s.all.unexplained_zero, 8);
        // Shown at another address too, where a landing went.
        let other = 0x80_0000;
        landed_into(&mut s, other + PAGE, &[0; 8], mark(2, who::LANDED_PC));
        let aliases = vec![(at / BLOCK * BLOCK, vec![at / BLOCK * BLOCK, other])];
        sort(&mut s, &Compare { id: 1, from: at, title: &title, runs: &[(PAGE, 8)], aliases: &aliases, copy_direct: false, seq: 3, frame: 10 }, |_| (false, part::ELSEWHERE));
        assert_eq!(s.all.landing_since[who::LANDED_PC as usize], 8);
        assert_eq!(s.all.landing_equal, 8);
        sort(&mut s, &Compare { id: 1, from: at, title: &title, runs: &[(PAGE + 8, 8)], aliases: &aliases, copy_direct: false, seq: 4, frame: 10 }, |_| (false, part::ELSEWHERE));
        assert_eq!(s.all.alias_view, 8);
    }

    #[test]
    fn generations_keep_the_newest() {
        let mut g: Gen<usize, u32> = Gen::new(2);
        *g.slot(1, || 0) = 1;
        *g.slot(2, || 0) = 2;
        *g.slot(3, || 0) = 3;
        assert_eq!(g.get(&1), Some(&1));
        *g.slot(1, || 0) += 10;
        assert_eq!(g.get(&1), Some(&11));
        *g.slot(4, || 0) = 4;
        *g.slot(5, || 0) = 5;
        assert_eq!(g.get(&2), None);
        assert_eq!(g.get(&4), Some(&4));
    }
}
