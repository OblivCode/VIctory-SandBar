//! `VICTORY_ARENA_LINE_REFRESH=1` (off by default; with the arena uploaded on
//! write, `crate::arena`): the copies of the arena's title memory
//! (`crate::shadow`) are brought up to date by the 64-byte lines written
//! since, with nothing compared, and a list that uses one marks it with no
//! refresh step for the flushes to walk.
//!
//! Why, measured (city save, RTX 3080, Series S, RT on, diagnostics build,
//! with `VICTORY_STORE_BESIDE`, `VICTORY_ARENA_LINE_NOTES`, `VICTORY_ARENA_HOT`
//! and `VICTORY_ARENA_HOOKS`): the hooks caught some 95% of the title's
//! stores through its other views of the arena's pages, ~38,000 lines a
//! frame, ~2.4 MB told the arena. Yet the refreshes of copies over the arena
//! copied 16-19 MB a frame (330-410 refreshes, 18-28 ms of all threads), and
//! the submitting thread walked ~16,000 refresh steps a frame, ~97% of them
//! known to copy nothing (~22 ms). The journal (`crate::watch`) keeps a write
//! by its 4 KiB part: a line told takes its whole part at the next refresh of
//! every copy over it (64 times a lone line's bytes); a block made due by a
//! fault at a refused place is noted whole, 64 KiB; and each copy over the
//! same bytes takes them again by itself.
//!
//! How:
//! - **Lines.** What the journal notes in a block of the arena that a copy
//!   here holds is kept here too, by line ([`PENDING`]): a writer's own bytes
//!   (`crate::watch`'s `owner_wrote`, which every writer of the arena tells
//!   through `crate::arena::wrote`: the hooks' lines, DirectStorage, remaps,
//!   our own copies), and whatever else the journal notes there, by its 4 KiB
//!   parts or whole blocks (blocks made due by faults, landings). Both are
//!   noted together, under the journal's lock: nothing the old path would
//!   copy for such a block is missed here.
//! - **Copies.** A copy wholly in the arena, of 16 MiB or less, one copy of
//!   one range, is registered by block at its first use ([`at_record`]); from
//!   then on every line noted in its blocks goes into it. It is *ready* once
//!   the old path brought all of it up to date after that (its refresh is
//!   widened to the whole copy until the journal has nothing new for it,
//!   `Shadow::nothing_new`).
//! - **Drains.** Where the steps would refresh copies (in front of a
//!   submission's steps, at each flush of refreshes, and before shaders are
//!   given a registered copy), [`drain`] takes the lines noted: per block,
//!   title memory under them is read once, and every registered copy over the
//!   block takes those lines' runs (`Shadow::put_lines`), written into its
//!   memory and never read back. Lines in ranges shaders of a submission not
//!   yet copied back may write are left, as a refresh leaves them, and kept
//!   for a later drain. With `VICTORY_HWRT_CARD_INPUTS` what shaders wrote
//!   lately for RT is kept out as a refresh keeps it (`Shadow::card_inputs`:
//!   in a copy in the card's memory only the dwords the CPU rewrote are
//!   taken, in one in the PC's memory none). At each submission the due blocks of registered
//!   blocks are noted first, as an asking would note them
//!   (`crate::watch::arena_sweep`; [`submission_began`]).
//! - **Steps.** A use of a ready copy that no shader was declared to write is
//!   recorded as a mark (`crate::host`'s `Step::Lines`), not a refresh: no
//!   flush, sift, asking or no-op check sees it. After a step of the
//!   submission that may write the arena (a buffer copy into it, a copy at
//!   its place there, work of ours that writes anywhere) the drains stop for
//!   that submission, and the marks after it are refreshes as before: a list
//!   ahead of that step reads the copy as it was then, one behind it as it is
//!   after. A flight's copy done on the card into a marked range is waited
//!   for, as for a refresh step.
//!
//! What stays as before (refresh steps, the journal, compares where they
//! were): copies across the arena's edge or over 16 MiB, in place or split,
//! copies shaders were declared to write (registered still: the drains keep
//! them current too, around their writes), the first uses of a copy until it
//! is ready, and everything with a switch the lines do not go with
//! (`VICTORY_UNWATCH_SHADER_ONLY`, `VICTORY_HEAP_CLASSES`, the upload
//! checks). With `VICTORY_HWRT_CARD_INPUTS` the copies whose refreshes keep
//! what shaders wrote lately (all of them copies shaders write, so on their
//! refresh steps anyway) are counted apart.
//!
//! A line at each frame-rate line ([`line`]) counts the drains, the copies
//! and lines and bytes they put, what was noted and how, the marks recorded,
//! the uses left to the old path by why, and the old path's refreshes in the
//! arena.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use crate::host::AddressHash;
use crate::shadow::Shadow;

const BLOCK: usize = crate::watch::PAGE;
const LINE: usize = 64;
/// Words of line bits a 64 KiB block: one a 4 KiB part, the journal's.
const WORDS: usize = BLOCK / LINE / 64;
/// The biggest copy registered: its first whole refresh copies it all.
const LARGEST: u64 = 16 << 20;

/// Whether the arena's copies are refreshed by lines
/// (`VICTORY_ARENA_LINE_REFRESH=1`). Read once, and not through
/// `VICTORY_AB`: a copy registered stays so.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ARENA_LINE_REFRESH").is_some_and(|v| v == "1"))
}

/// A switch the lines do not go with, if one is on (said once): it changes
/// what a refresh does in ways a line put in does not.
fn refused_by_switch() -> Option<&'static str> {
    static WHY: OnceLock<Option<&'static str>> = OnceLock::new();
    *WHY.get_or_init(|| {
        let why = if crate::shaderonly::on() {
            Some("VICTORY_UNWATCH_SHADER_ONLY")
        } else if crate::heapclass::arms() {
            Some("VICTORY_HEAP_CLASSES")
        } else if crate::host::upcheck::on() {
            Some("the upload check")
        } else if super::check_on() {
            Some("VICTORY_ARENA_UPLOAD_CHECK")
        } else {
            None
        };
        if let Some(why) = why {
            tracing::info!(switch = why, "arena line refresh: left off, the copies refreshed as before (VICTORY_ARENA_LINE_REFRESH=1)");
        }
        why
    })
}

// ---------------------------------------------------------------------------
// Where a copy stands (`Shadow::line_state`).

/// Not looked at yet.
const UNSEEN: u8 = 0;
/// Being registered: as before until it is.
const REGISTERING: u8 = 1;
/// Registered, not ready: its refreshes are widened to the whole copy.
const REGISTERED: u8 = 2;
/// Registered and up to date as of its registration: marked, not refreshed.
const READY: u8 = 3;
/// Not the line refresh's at all (in place, split, outside the arena): not
/// counted.
const NOT_OURS: u8 = 4;
/// Refused for a reason ([`Why`]): this plus the reason.
const REFUSED: u8 = 8;

/// Why a use of a copy over the arena was left to the old path.
#[derive(Clone, Copy)]
enum Why {
    /// Registered, not up to date as of that yet: refreshed whole.
    NotReady,
    /// Shaders were declared to write it.
    Written,
    /// Shaders wrote it lately, and `VICTORY_HWRT_CARD_INPUTS` keeps what
    /// they wrote out of its refreshes (`crate::rtcard`).
    RtInputs,
    /// It reaches past the arena's edge.
    Edge,
    /// Over [`LARGEST`].
    TooBig,
    /// A switch the lines do not go with ([`refused_by_switch`]).
    Switch,
    /// Another arena was taken than the one the registered blocks are of.
    ArenaChanged,
}

const WHYS: usize = Why::ArenaChanged as usize + 1;
const WHY_NAMES: [&str; WHYS] =
    ["not ready (refreshed whole)", "shaders write it", "shaders wrote it lately (RT inputs kept)", "across the arena's edge", "over 16 MiB", "a switch the lines do not go with", "another arena"];

/// What a list records for a use of a copy ([`at_record`]).
pub(crate) enum Record {
    /// A mark, no refresh step: the drains keep the copy up to date.
    Lines,
    /// A refresh of the whole copy (registered, not ready yet).
    Whole,
    /// A refresh step as before.
    AsBefore,
}

// ---------------------------------------------------------------------------
// Counts, since the last line.

const DRAINS: usize = 0;
const DRAIN_US: usize = 1;
/// A copy taking a block's lines.
const PUTS: usize = 2;
const PUT_LINES: usize = 3;
const PUT_BYTES: usize = 4;
/// Title bytes read for them (once a block).
const READ_BYTES: usize = 5;
/// Bytes noted in registered blocks: by their writers, by 4 KiB parts, by
/// whole blocks.
const NOTED_EXACT: usize = 6;
const NOTED_PARTS: usize = 7;
const NOTED_WHOLE: usize = 8;
/// Lines left under shaders' writes, kept for a later drain.
const LEFT_LINES: usize = 9;
/// Due blocks of registered blocks noted at a submission's start.
const SWEPT: usize = 10;
/// Uses recorded as marks; marks taken as refreshes after a write of the
/// arena in their submission; submissions whose drains stopped so.
const MARKS: usize = 11;
const MARKS_REFRESHED: usize = 12;
const CLOSED: usize = 13;
/// Copies registered, and made ready.
const REGISTERED_N: usize = 14;
const READY_N: usize = 15;
/// The old path's refreshes of copies in the arena: how many, bytes,
/// microseconds (`super::mirror::refreshed`).
const OLD_N: usize = 16;
const OLD_BYTES: usize = 17;
const OLD_US: usize = 18;
/// Bytes of lines kept out of copies for RT (`Shadow::put_lines`).
const RT_KEPT: usize = 19;
const FALLBACK: usize = 20;
const COUNTS: usize = FALLBACK + WHYS;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn count(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

fn fell_back(why: Why) -> Record {
    count(FALLBACK + why as usize, 1);
    Record::AsBefore
}

// ---------------------------------------------------------------------------
// Registered blocks.

/// A bit per block of the arena (as it was when first asked for): set while
/// a registered copy lies over it. A note of a block without it is dropped.
struct Blocks {
    first: usize,
    bits: Box<[AtomicU64]>,
}

impl Blocks {
    fn has(&self, block: usize) -> bool {
        let Some(i) = block.checked_sub(self.first) else {
            return false;
        };
        self.bits.get(i / 64).is_some_and(|w| w.load(Acquire) >> (i % 64) & 1 != 0)
    }

    /// Whether `[first, last)` lies in the arena the bits are of.
    fn covers(&self, first: usize, last: usize) -> bool {
        first >= self.first && last <= self.first + self.bits.len() * 64
    }

    fn set(&self, block: usize, on: bool) {
        let i = block - self.first;
        if on {
            self.bits[i / 64].fetch_or(1 << (i % 64), AcqRel);
        } else {
            self.bits[i / 64].fetch_and(!(1 << (i % 64)), AcqRel);
        }
    }
}

static BLOCKS: OnceLock<Option<Blocks>> = OnceLock::new();

/// The registered blocks' bits, made for the arena taken now (none without
/// one: asked again later).
fn blocks() -> Option<&'static Blocks> {
    if let Some(made) = BLOCKS.get() {
        return made.as_ref();
    }
    let (lo, hi) = super::range()?;
    BLOCKS
        .get_or_init(|| {
            let (first, last) = (lo / BLOCK, hi.div_ceil(BLOCK));
            Some(Blocks { first, bits: (0..(last - first).div_ceil(64)).map(|_| AtomicU64::new(0)).collect() })
        })
        .as_ref()
}

type ByBlock<T> = HashMap<usize, T, BuildHasherDefault<AddressHash>>;

/// The registered copies over each block.
static COPIES: RwLock<ByBlock<Vec<Weak<Shadow>>>> = RwLock::new(HashMap::with_hasher(BuildHasherDefault::new()));

/// The lines noted in registered blocks since the last drain.
static PENDING: Mutex<ByBlock<[u64; WORDS]>> = Mutex::new(HashMap::with_hasher(BuildHasherDefault::new()));
/// Whether [`PENDING`] may hold any.
static ANY: AtomicBool = AtomicBool::new(false);

/// The line bits of `[from, to)`, offsets in a block.
fn line_mask(from: usize, to: usize) -> [u64; WORDS] {
    let mut lines = [0u64; WORDS];
    if from >= to {
        return lines;
    }
    let (a, b) = (from / LINE, to.div_ceil(LINE).min(WORDS * 64));
    for line in a..b {
        lines[line / 64] |= 1 << (line % 64);
    }
    lines
}

fn or_into(into: &mut [u64; WORDS], lines: &[u64; WORDS]) {
    for (a, b) in into.iter_mut().zip(lines) {
        *a |= b;
    }
}

fn pending() -> std::sync::MutexGuard<'static, ByBlock<[u64; WORDS]>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

/// A writer's bytes `[at, at + len)` were noted in the journal (its owner
/// told them, `crate::watch`'s `owner_wrote`): their lines in registered
/// blocks are kept.
pub(crate) fn noted(at: usize, len: usize) {
    let Some(b) = blocks() else {
        return;
    };
    // The journal's numbers are set; then the bits looked at (registration
    // sets a bit, then looks at the numbers: one of the two sees the other).
    std::sync::atomic::fence(SeqCst);
    let mut held = None;
    let end = at.saturating_add(len);
    for block in at / BLOCK..end.div_ceil(BLOCK) {
        if !b.has(block) {
            continue;
        }
        let (from, to) = (at.max(block * BLOCK) - block * BLOCK, end.min((block + 1) * BLOCK) - block * BLOCK);
        let p = held.get_or_insert_with(pending);
        or_into(p.entry(block).or_insert([0; WORDS]), &line_mask(from, to));
        count(NOTED_EXACT, (to - from) as u64);
    }
    if held.is_some() {
        ANY.store(true, Release);
    }
}

/// The journal noted the 4 KiB `parts` of block `block` (a bit each, a word
/// of line bits each): kept, if the block is registered.
pub(crate) fn noted_parts(block: usize, parts: u16) {
    let Some(b) = blocks() else {
        return;
    };
    std::sync::atomic::fence(SeqCst);
    if parts == 0 || !b.has(block) {
        return;
    }
    let mut lines = [0u64; WORDS];
    for (k, word) in lines.iter_mut().enumerate() {
        if parts >> k & 1 != 0 {
            *word = u64::MAX;
        }
    }
    or_into(pending().entry(block).or_insert([0; WORDS]), &lines);
    ANY.store(true, Release);
    let bytes = u64::from(parts.count_ones()) * (BLOCK / WORDS) as u64;
    count(if parts == u16::MAX { NOTED_WHOLE } else { NOTED_PARTS }, bytes);
}

// ---------------------------------------------------------------------------
// Copies.

/// A list uses `shadow` (`crate::host`'s `defer_refresh`): what it records.
pub(crate) fn at_record(shadow: &Arc<Shadow>) -> Record {
    match shadow.line_state() {
        READY => {
            if shadow.written() {
                return fell_back(written_why(shadow));
            }
            count(MARKS, 1);
            Record::Lines
        }
        REGISTERED => ready_now(shadow),
        UNSEEN => first_look(shadow),
        REGISTERING | NOT_OURS => Record::AsBefore,
        refused => fell_back(WHYS_BY_NUMBER[usize::from(refused.saturating_sub(REFUSED)).min(WHYS - 1)]),
    }
}

const WHYS_BY_NUMBER: [Why; WHYS] = [Why::NotReady, Why::Written, Why::RtInputs, Why::Edge, Why::TooBig, Why::Switch, Why::ArenaChanged];

fn refuse(shadow: &Shadow, why: Why) -> Record {
    shadow.set_line_state(REFUSED + why as u8);
    fell_back(why)
}

/// What becomes of a copy, judged by its place and size: `None` to register.
fn judged(start: u64, len: u64, arena: (usize, usize)) -> Option<Result<(), Why>> {
    let (start, len) = (start as usize, len as usize);
    let (lo, hi) = arena;
    let end = start.saturating_add(len);
    if len == 0 || end <= lo || start >= hi {
        return Some(Ok(()));
    }
    if start < lo || end > hi {
        return Some(Err(Why::Edge));
    }
    if len as u64 > LARGEST {
        return Some(Err(Why::TooBig));
    }
    None
}

/// The first use of `shadow` looked at: registered if it can be.
fn first_look(shadow: &Arc<Shadow>) -> Record {
    if !shadow.one_copy() {
        shadow.set_line_state(NOT_OURS);
        return Record::AsBefore;
    }
    // (No arena yet: looked at again at a later use.)
    let Some(arena) = super::range() else {
        return Record::AsBefore;
    };
    let (start, len) = shadow.span();
    match judged(start, len, arena) {
        Some(Ok(())) => {
            shadow.set_line_state(NOT_OURS);
            return Record::AsBefore;
        }
        Some(Err(why)) => return refuse(shadow, why),
        None => {}
    }
    if refused_by_switch().is_some() {
        return refuse(shadow, Why::Switch);
    }
    let Some(b) = blocks() else {
        return Record::AsBefore;
    };
    let (first, last) = (start as usize / BLOCK, ((start + len) as usize).div_ceil(BLOCK));
    if !b.covers(first, last) {
        return refuse(shadow, Why::ArenaChanged);
    }
    if !shadow.move_line_state(UNSEEN, REGISTERING) {
        return Record::AsBefore;
    }
    {
        let mut copies = COPIES.write().unwrap_or_else(|e| e.into_inner());
        for block in first..last {
            copies.entry(block).or_default().push(Arc::downgrade(shadow));
            b.set(block, true);
        }
    }
    // The bits set; then the journal looked at ([`noted`]'s fence).
    std::sync::atomic::fence(SeqCst);
    shadow.set_line_state(REGISTERED);
    count(REGISTERED_N, 1);
    ready_now(shadow)
}

/// A registered copy: ready if the journal has nothing new for any of it
/// (every line noted since its registration is in [`PENDING`], or was put
/// in), else refreshed whole by the old path.
fn ready_now(shadow: &Arc<Shadow>) -> Record {
    let (start, len) = shadow.span();
    if !shadow.written() && shadow.nothing_new(start as usize, len as usize) {
        shadow.set_line_state(READY);
        count(READY_N, 1);
        count(MARKS, 1);
        return Record::Lines;
    }
    if shadow.written() {
        return fell_back(written_why(shadow));
    }
    count(FALLBACK + Why::NotReady as usize, 1);
    Record::Whole
}

/// Why a copy shaders were declared to write is left to its refresh steps:
/// counted apart where `VICTORY_HWRT_CARD_INPUTS` keeps what they wrote
/// lately out of its refreshes (the drains keep it out too,
/// `Shadow::put_lines`).
fn written_why(shadow: &Shadow) -> Why {
    if crate::rtcard::tracking() && shadow.rt_marked() { Why::RtInputs } else { Why::Written }
}

/// Whether `shadow` is registered: [`drain`] keeps it up to date.
pub(crate) fn registered(shadow: &Shadow) -> bool {
    matches!(shadow.line_state(), REGISTERED | READY)
}

// ---------------------------------------------------------------------------
// Drains.

/// The parts of `runs` (in order, apart) outside `busy` (in order), and
/// those inside it.
pub(crate) fn around(runs: &[(usize, usize)], busy: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    if busy.is_empty() {
        return (runs.to_vec(), Vec::new());
    }
    let (mut free, mut left) = (Vec::with_capacity(runs.len()), Vec::new());
    for &(a, b) in runs {
        let mut at = a;
        for &(p, q) in busy {
            let (p, q) = (p.max(a), q.min(b));
            if p >= q || q <= at {
                continue;
            }
            if at < p {
                free.push((at, p));
            }
            left.push((p.max(at), q));
            at = q;
        }
        if at < b {
            free.push((at, b));
        }
    }
    (free, left)
}

/// A submission begins (after the hooks told their lines): the due blocks of
/// registered blocks are noted, as an asking of them would note them (their
/// other views made read-only, and noted whole while one stays writable).
/// The rest of the arena is the old path's askings', as before.
pub(crate) fn submission_began() {
    if !on() || super::sync_skipped() {
        return;
    }
    let (Some(b), Some((lo, hi))) = (BLOCKS.get().and_then(Option::as_ref), super::range()) else {
        return;
    };
    let mut run: Option<(usize, usize)> = None;
    let mut swept = 0;
    for block in crate::watch::arena_flagged(lo, hi) {
        if !b.has(block) {
            continue;
        }
        swept += 1;
        run = match run {
            Some((a, e)) if e == block => Some((a, block + 1)),
            Some((a, e)) => {
                crate::watch::arena_sweep(a * BLOCK, e * BLOCK);
                Some((block, block + 1))
            }
            None => Some((block, block + 1)),
        };
    }
    if let Some((a, e)) = run {
        crate::watch::arena_sweep(a * BLOCK, e * BLOCK);
    }
    count(SWEPT, swept);
}

/// A submission's drains stop at a step that may write the arena
/// (`crate::host`'s `Batch`): counted.
pub(crate) fn closed() {
    count(CLOSED, 1);
}

/// A mark after such a step taken as a refresh.
pub(crate) fn mark_refreshed() {
    count(MARKS_REFRESHED, 1);
}

/// The lines noted so far go into every registered copy over them.
pub(crate) fn drain() {
    if !on() || !ANY.load(Acquire) {
        return;
    }
    // One at a time: a drain's title bytes are never put in over a later
    // drain's.
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    if !ANY.swap(false, AcqRel) {
        return;
    }
    let began = std::time::Instant::now();
    let taken = std::mem::take(&mut *pending());
    let mut jobs: Vec<(usize, [u64; WORDS], Vec<Arc<Shadow>>)> = Vec::with_capacity(taken.len());
    {
        let copies = COPIES.read().unwrap_or_else(|e| e.into_inner());
        for (block, lines) in taken {
            let live: Vec<Arc<Shadow>> = copies.get(&block).into_iter().flatten().filter_map(Weak::upgrade).collect();
            if !live.is_empty() {
                jobs.push((block, lines, live));
            }
        }
    }
    let left: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    crate::shadow::wide_each_scoped(jobs.len(), 16, &|lo, hi| {
        for (block, lines, copies) in &jobs[lo..hi] {
            put_block(*block, lines, copies, &left);
        }
    });
    // Left under shaders' writes: for a later drain.
    let left = left.into_inner().unwrap_or_else(|e| e.into_inner());
    if !left.is_empty() {
        let mut p = pending();
        for (a, b) in left {
            let block = a / BLOCK;
            count(LEFT_LINES, (b.div_ceil(LINE) - a / LINE) as u64);
            or_into(p.entry(block).or_insert([0; WORDS]), &line_mask(a - block * BLOCK, b - block * BLOCK));
        }
        ANY.store(true, Release);
    }
    count(DRAINS, 1);
    count(DRAIN_US, began.elapsed().as_micros() as u64);
}

/// Block `block`'s `lines` into `copies`: title memory under them read once.
fn put_block(block: usize, lines: &[u64; WORDS], copies: &[Arc<Shadow>], left: &Mutex<Vec<(usize, usize)>>) {
    thread_local! {
        static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let runs = super::hooks::runs(lines);
    let (Some(&(first, _)), Some(&(_, last))) = (runs.first(), runs.last()) else {
        return;
    };
    let base = block * BLOCK;
    let at = base + first * LINE;
    let n = (last - first) * LINE;
    let runs: Vec<(usize, usize)> = runs.iter().map(|&(a, b)| (base + a * LINE, base + b * LINE)).collect();
    TITLE.with_borrow_mut(|title| {
        title.resize(n, 0);
        // (Pages that are not there read as zeros, as in a refresh.)
        crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
        count(READ_BYTES, n as u64);
        for copy in copies {
            let (bytes, kept) = copy.put_lines(at, &title[..n], &runs);
            if bytes != 0 {
                count(PUTS, 1);
                count(PUT_BYTES, bytes as u64);
                count(PUT_LINES, (bytes / LINE) as u64);
            }
            if !kept.is_empty() {
                left.lock().unwrap_or_else(|e| e.into_inner()).extend(kept);
            }
        }
    });
}

/// A drain kept `bytes` of lines out of a copy, as its refresh keeps what
/// shaders wrote lately for RT (`VICTORY_HWRT_CARD_INPUTS`).
pub(crate) fn rt_kept(bytes: u64) {
    count(RT_KEPT, bytes);
}

/// The old path refreshed a copy in the arena: `bytes` copied in `us`
/// (`super::mirror::refreshed`).
pub(crate) fn old_path(bytes: u64, us: u64) {
    if on() {
        count(OLD_N, 1);
        count(OLD_BYTES, bytes);
        count(OLD_US, us);
    }
}

/// Registered copies gone are taken off their blocks, and blocks with none
/// left unregistered.
fn forget_gone() {
    let Some(b) = BLOCKS.get().and_then(Option::as_ref) else {
        return;
    };
    let mut copies = COPIES.write().unwrap_or_else(|e| e.into_inner());
    copies.retain(|&block, list| {
        list.retain(|copy| copy.strong_count() != 0);
        if list.is_empty() {
            b.set(block, false);
        }
        !list.is_empty()
    });
}

/// The frame line (`super::mirror::line`).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    forget_gone();
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames;
    let blocks = COPIES.read().unwrap_or_else(|e| e.into_inner()).len();
    let fallbacks: Vec<String> = WHY_NAMES.iter().enumerate().map(|(i, name)| format!("{name} {:.1}", per(c[FALLBACK + i]))).collect();
    tracing::info!(
        "arena line refresh (VICTORY_ARENA_LINE_REFRESH=1), a frame: {:.1} drains, {:.2} ms; refreshed by lines {:.0} (a copy and \
         a block each), {:.0} lines, {:.2} MB ({:.2} MB of title memory read); noted in registered blocks {:.2} MB by their writers, \
         {:.2} MB by 4 KiB parts, {:.2} MB by whole blocks; {:.1} due blocks noted at submissions; {:.0} lines left under shaders' \
         writes for later, {:.3} MB kept out for RT inputs; uses marked, no refresh step, {:.0}, marks taken as refreshes after a write of the arena {:.0} ({:.1} \
         submissions); left to the old path: [{}]; the old path in the arena: {:.0} refreshes, {:.2} MB, {:.2} ms; copies \
         registered {:.1}, made ready {:.1}; {blocks} blocks registered",
        per(c[DRAINS]),
        per(c[DRAIN_US]) / 1e3,
        per(c[PUTS]),
        per(c[PUT_LINES]),
        per(c[PUT_BYTES]) / 1e6,
        per(c[READ_BYTES]) / 1e6,
        per(c[NOTED_EXACT]) / 1e6,
        per(c[NOTED_PARTS]) / 1e6,
        per(c[NOTED_WHOLE]) / 1e6,
        per(c[SWEPT]),
        per(c[LEFT_LINES]),
        per(c[RT_KEPT]) / 1e6,
        per(c[MARKS]),
        per(c[MARKS_REFRESHED]),
        per(c[CLOSED]),
        fallbacks.join(", "),
        per(c[OLD_N]),
        per(c[OLD_BYTES]) / 1e6,
        per(c[OLD_US]) / 1e3,
        per(c[REGISTERED_N]),
        per(c[READY_N]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_writes_lines_are_the_64_byte_lines_it_touches() {
        let m = line_mask(0, 1);
        assert_eq!(m[0], 1);
        assert!(m[1..].iter().all(|&w| w == 0));
        // 60..130 touches lines 0, 1 and 2.
        assert_eq!(line_mask(60, 130)[0], 0b111);
        // Across a 4 KiB part: the last line of the first, the first of the next.
        let m = line_mask(4096 - 1, 4096 + 1);
        assert_eq!((m[0], m[1]), (1 << 63, 1));
        // The whole block, and nothing past it.
        assert!(line_mask(0, BLOCK).iter().all(|&w| w == u64::MAX));
        assert!(line_mask(5, 5).iter().all(|&w| w == 0));
    }

    #[test]
    fn line_runs_join_across_words() {
        let mut lines = [0u64; WORDS];
        lines[0] = 1 << 63;
        lines[1] = 0b11;
        lines[3] = 1 << 5;
        assert_eq!(super::super::hooks::runs(&lines), vec![(63, 66), (197, 198)]);
    }

    #[test]
    fn runs_are_cut_around_what_shaders_write() {
        let runs = [(0, 64), (128, 320), (512, 576)];
        // Nothing busy: all of it.
        assert_eq!(around(&runs, &[]), (runs.to_vec(), Vec::new()));
        // A busy range inside one run, one over another's end, one past all.
        let (free, left) = around(&runs, &[(192, 256), (300, 540), (1000, 2000)]);
        assert_eq!(free, vec![(0, 64), (128, 192), (256, 300), (540, 576)]);
        assert_eq!(left, vec![(192, 256), (300, 320), (512, 540)]);
        // Busy ranges that overlap each other leave nothing twice.
        let (free, left) = around(&[(0, 100)], &[(10, 50), (40, 60)]);
        assert_eq!(free, vec![(0, 10), (60, 100)]);
        assert_eq!(left, vec![(10, 50), (50, 60)]);
    }

    #[test]
    fn only_copies_wholly_in_the_arena_and_small_enough_are_registered() {
        let arena = (1 << 30, 2 << 30);
        let at = 1 << 30;
        // Outside it: not the line refresh's.
        assert!(matches!(judged(0, 4096, arena), Some(Ok(()))));
        assert!(matches!(judged(2 << 30, 4096, arena), Some(Ok(()))));
        // Across an edge.
        assert!(matches!(judged(at as u64 - 4096, 8192, arena), Some(Err(Why::Edge))));
        assert!(matches!(judged((2 << 30) - 4096, 8192, arena), Some(Err(Why::Edge))));
        // Too big.
        assert!(matches!(judged(at as u64, LARGEST + 1, arena), Some(Err(Why::TooBig))));
        // Registered.
        assert!(judged(at as u64, LARGEST, arena).is_none());
        assert!(judged(at as u64 + 100, 256 << 10, arena).is_none());
    }

    #[test]
    fn refusals_are_numbered_back_to_their_reasons() {
        for why in [Why::NotReady, Why::Written, Why::RtInputs, Why::Edge, Why::TooBig, Why::Switch, Why::ArenaChanged] {
            assert_eq!(WHYS_BY_NUMBER[why as usize] as usize, why as usize);
            assert!(REFUSED as usize + why as usize <= u8::MAX as usize);
        }
    }
}
