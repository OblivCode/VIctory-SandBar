//! `VICTORY_ARENA_HOOKS=1` (off by default): the title's stores into the
//! arena's pages through its views outside the arena are done through our
//! own view of the page, and the 64-byte lines they wrote are noted, so the
//! arena's refresh sends those lines and not the whole 64 KiB block.
//!
//! - **Find.** A guard fault on a view outside the arena of an arena page
//!   ([`fault`], from `crate::watch`'s fault path) is counted by the address
//!   of the instruction that faulted. One that faults 4 times within a second
//!   is queued. Nothing of the title is known before it runs and nothing is
//!   kept on disk: the places are found while the title runs.
//! - **Stub.** For a queued instruction in a form taken here ([`parse`]):
//!   `mov` to memory from a register or a constant (1, 2, 4, 8 bytes), the
//!   read-modify-writes `add`/`sub`/`and`/`or`/`xor` (register or constant),
//!   `inc`/`dec` and `xadd`, locked or not (1, 2, 4, 8 bytes), and the
//!   16-byte vector stores (`movups`/`movupd`/`movaps`/`movapd`, `movdqa`,
//!   `movdqu`, `movntdq`, legacy or VEX). A stub ([`stub`]) computes the
//!   instruction's address, looks the 64 KiB block up in a table of deltas to
//!   our own writable view of its page, and with none runs the instruction as
//!   it was. With one it does the same operation at address + delta (same
//!   registers, flags and memory as the instruction would leave) and sets the
//!   bits of the lines written. All of that is machine code: no call per
//!   store. Everything else stays with the guards: string stores, RIP-relative
//!   destinations, EVEX, 32-byte stores, `fs`/`gs`, an operand register that is
//!   the stack pointer, any other form.
//! - **Delta table.** Two levels: a word per 4 GiB of address, pointing to a
//!   `u32` per 64 KiB block naming a slot (0: none). A slot holds the delta
//!   (0: none) and a bit per 64-byte line. A delta is set by the first fault of
//!   a stub's own run of the instruction on a guarded block ([`fault`]), and
//!   cleared before the title's view there changes ([`views_gone`]) or our view
//!   of the section goes ([`section_gone`]); a slot stays with its block.
//! - **Live patch.** At a submission ([`sweep`]): the stubs are written, the
//!   title's code made writable, every other thread of the process suspended,
//!   and no thread may be inside the bytes changed (else it is tried again at
//!   a later submission) and the bytes must be as they were when decoded.
//!   Then a 5-byte `jmp` to the stub (the rest `nop`s); an instruction of 2 to
//!   4 bytes gets a 2-byte `jmp` to 5 bytes of `int3` padding nearby that is in
//!   no function (`RtlLookupFunctionEntry`), which jumps to the stub. With
//!   no such padding, the instruction and those after it, at least 5 bytes,
//!   are patched as one span (`super::spans`, `VICTORY_ARENA_HOOK_SPANS`, on
//!   with the hooks unless `0`): a `jmp` to a stub that runs them all, each
//!   store hooked, then `int3` over the rest of the span. Resumed, then the
//!   instruction cache flushed and the protection put back.
//! - **Consume.** At the same sweep, before the arena's: each slot's noted lines
//!   are taken and told at every address the title shows the page at
//!   (`crate::watch::hooked_lines`): the arena's addresses with exactly those
//!   bytes (`crate::arena::wrote`), the other views' copies by the 4 KiB parts
//!   holding them. No block is made due whole by them.
//!
//! `VICTORY_ARENA_HOOKS_STATS=1` (or `VICTORY_ARENA_COVER_STATS=1`): a line a
//! frame with the places queued, patched, refused and tried again, the deltas
//! set, and the lines and bytes told.
#![cfg(windows)]

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock};

const BLOCK: usize = crate::watch::PAGE;
/// Words of line bits a 64 KiB block: a bit per 64 bytes.
const WORDS: usize = BLOCK / 64 / 64;
/// Entries of the first level, a 4 GiB each: addresses below 2^47.
const TOP: usize = 1 << 15;
/// Blocks a second-level table holds.
const LEAF: usize = 1 << 16;
/// Slots (0 is none): blocks a stub may write beside.
const SLOTS: usize = 1 << 15;
/// Where a slot's line bits begin.
const LINES_AT: u8 = 64;

/// A block's way beside: the delta to our view (0: none), the block, the
/// section its page was of, and the lines written since the last sweep.
#[repr(C, align(64))]
struct Slot {
    delta: AtomicUsize,
    block: AtomicUsize,
    section: AtomicUsize,
    /// `VICTORY_ARENA_HOOK_DIRECT`: from our view of the page to its home on
    /// the card (0: none), and the home's number plus one.
    home: AtomicUsize,
    home_n: AtomicUsize,
    _rest: [u64; 3],
    lines: [AtomicU64; WORDS],
}
const SLOT: usize = size_of::<Slot>();
const _: () = assert!(SLOT == 192 && std::mem::offset_of!(Slot, lines) == LINES_AT as usize);
const HOME_AT: u8 = 24;
const _: () = assert!(std::mem::offset_of!(Slot, home) == HOME_AT as usize);

/// `VICTORY_ARENA_HOOK_DIRECT=1` (off by default, with homes): the stubs also
/// put the bytes a store left into the page's home on the card, so the
/// sweep has nothing to copy into the homes for their lines.
pub(crate) fn direct_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if tests::DIRECT.load(Relaxed) {
        return true;
    }
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_HOOK_DIRECT"))
}

/// Slots given a home, by the home's number ([`home_gone`]).
static HOME_SLOTS: Mutex<Option<std::collections::HashMap<u32, Vec<u32>>>> = Mutex::new(None);

/// [`direct_on`]: home `n` is given back: no stub puts bytes there from now on.
pub(crate) fn home_gone(n: u32) {
    if !direct_on() {
        return;
    }
    let Some(t) = tables() else {
        return;
    };
    let slots = HOME_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(&n)).unwrap_or_default();
    for i in slots {
        let slot = &t.slots[i as usize];
        if slot.home_n.load(Relaxed) == n as usize + 1 {
            slot.home.store(0, Release);
            slot.home_n.store(0, Relaxed);
        }
    }
}

/// [`direct_on`]: slot `i` given the home of its page if it has none and the
/// page has one. Whether it had one already (the stubs put its bytes there).
fn home_for(t: &Tables, i: usize) -> bool {
    let slot = &t.slots[i];
    if slot.home.load(Acquire) != 0 {
        return true;
    }
    let delta = slot.delta.load(Acquire);
    if delta == 0 {
        return false;
    }
    let block = slot.block.load(Relaxed) * BLOCK;
    let Some((n, cpu)) = super::homes::home_at(block) else {
        return false;
    };
    HOME_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(n).or_default().push(i as u32);
    slot.home_n.store(n as usize + 1, Relaxed);
    slot.home.store(cpu.wrapping_sub(block.wrapping_add(delta)), Release);
    false
}

/// Whether the hooks are on (`VICTORY_ARENA_HOOKS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_HOOKS"))
}

/// Store-beside's writes on arena pages noted by their 64-byte lines in the
/// slots the stubs fill (`VICTORY_ARENA_LINE_NOTES=1`; off unless asked for;
/// with `VICTORY_STORE_BESIDE=1`), told at the sweep as the stubs' are, in
/// place of the whole 64 KiB block made due.
pub(crate) fn line_notes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_LINE_NOTES"))
}

/// The slots are kept: by the hooks or the line notes.
fn active() -> bool {
    on() || line_notes()
}

/// The lines of `[at, at + len)` (the title's address it stored to) noted in
/// their blocks' slots, told at the next sweep; `false`: a block had no slot
/// (all taken), its write must be told another way.
pub(crate) fn note_store(at: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let end = at + len;
    let mut a = at;
    while a < end {
        let block = a / BLOCK;
        let to = end.min((block + 1) * BLOCK);
        let Some(slot) = slot_for(block) else {
            return false;
        };
        let (first, last) = ((a % BLOCK) / 64, ((to - 1) % BLOCK) / 64);
        for line in first..=last {
            slot.lines[line / 64].fetch_or(1 << (line % 64), Release);
        }
        a = to;
    }
    true
}

/// Their line ([`line`]): `VICTORY_ARENA_HOOKS_STATS=1` or the arena cover's.
fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_HOOKS_STATS")) || super::mirror::stats_on()
}

// ---------------------------------------------------------------------------
// The delta table.

struct Tables {
    top: &'static [AtomicUsize],
    slots: &'static [Slot],
}

/// Committed, zeroed memory of ours, never given back.
fn alloc(bytes: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: new memory of our own.
    let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    (at != 0).then_some(at)
}

fn tables() -> Option<&'static Tables> {
    static TABLES: OnceLock<Option<Tables>> = OnceLock::new();
    TABLES
        .get_or_init(|| {
            let top = alloc(TOP * size_of::<usize>())?;
            let slots = alloc(SLOTS * SLOT)?;
            // SAFETY: zeroed memory that stays, page aligned; all zero is a
            // valid atomic and a valid slot.
            Some(Tables {
                top: unsafe { std::slice::from_raw_parts(top as *const AtomicUsize, TOP) },
                slots: unsafe { std::slice::from_raw_parts(slots as *const Slot, SLOTS) },
            })
        })
        .as_ref()
}

/// Slots given out (slot 0 is none).
static USED: AtomicU32 = AtomicU32::new(1);
/// Taken to give out slots and second-level tables.
static META: Mutex<()> = Mutex::new(());

fn leaf(t: &Tables, block: usize) -> Option<&'static [AtomicU32]> {
    let hi = block / LEAF;
    let at = t.top.get(hi)?.load(Acquire);
    // SAFETY: a second-level table of ours, which stays.
    (at != 0).then(|| unsafe { std::slice::from_raw_parts(at as *const AtomicU32, LEAF) })
}

/// The slot of `block`, if it has one.
fn slot_of(block: usize) -> Option<&'static Slot> {
    let t = tables()?;
    let n = leaf(t, block)?[block % LEAF].load(Acquire) as usize;
    (n != 0).then(|| &t.slots[n])
}

/// The slot of `block`, given one now if it has none (`None`: all are taken,
/// or the block is above the table).
fn slot_for(block: usize) -> Option<&'static Slot> {
    if let Some(slot) = slot_of(block) {
        return Some(slot);
    }
    let t = tables()?;
    let hi = block / LEAF;
    if hi >= TOP {
        return None;
    }
    let _meta = META.lock().unwrap_or_else(|e| e.into_inner());
    let leaf = match leaf(t, block) {
        Some(leaf) => leaf,
        None => {
            let at = alloc(LEAF * size_of::<u32>())?;
            t.top[hi].store(at, Release);
            // SAFETY: as in `leaf`.
            unsafe { std::slice::from_raw_parts(at as *const AtomicU32, LEAF) }
        }
    };
    let n = leaf[block % LEAF].load(Acquire) as usize;
    if n != 0 {
        return Some(&t.slots[n]);
    }
    let n = USED.load(Acquire) as usize;
    if n >= SLOTS {
        count(FULL, 1);
        return None;
    }
    t.slots[n].block.store(block, Relaxed);
    USED.store(n as u32 + 1, Release);
    leaf[block % LEAF].store(n as u32, Release);
    Some(&t.slots[n])
}

/// The delta of `block` to our own view of its page is known: stores of the
/// stubs there go beside from now on. Under the title's mapping lock, so the
/// view is there until a change of it clears this ([`views_gone`]).
fn fill(block: usize) -> bool {
    let Some(_reading) = crate::watch::title_memory_reading_now() else {
        return false;
    };
    let Some((page, _)) = crate::inplace::beside_page(block * BLOCK) else {
        return false;
    };
    let Some(section) = crate::inplace::page_at(block * BLOCK).map(|p| p.0) else {
        return false;
    };
    let Some(slot) = slot_for(block) else {
        return false;
    };
    slot.section.store(section, Relaxed);
    slot.delta.store(page.wrapping_sub(block * BLOCK), Release);
    true
}

/// Lines taken from slots whose view changed, with the addresses that showed
/// their page then: told at the next sweep.
static PENDING: Mutex<Vec<(Vec<usize>, [u64; WORDS])>> = Mutex::new(Vec::new());

/// The lines noted in `slot`, taken (all zero: none).
fn take_lines(slot: &Slot) -> [u64; WORDS] {
    let mut lines = [0; WORDS];
    for (word, bits) in slot.lines.iter().zip(&mut lines) {
        if word.load(Relaxed) != 0 {
            *bits = word.swap(0, AcqRel);
        }
    }
    lines
}

/// No more stores beside through `slot`; what it noted is told at the next
/// sweep at the addresses that show its page now (`keep`), or dropped.
fn clear(slot: &Slot, keep: bool) {
    slot.home.store(0, Release);
    slot.home_n.store(0, Relaxed);
    slot.delta.store(0, Release);
    let lines = take_lines(slot);
    if keep && lines.iter().any(|&w| w != 0) {
        let views = crate::inplace::pages_of(slot.block.load(Relaxed) * BLOCK);
        if !views.is_empty() {
            PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((views, lines));
        }
    }
}

/// The title's view of `[at, at + len)` changes (before the view map does):
/// stubs store there as the title does until the next fault tells the delta.
pub(crate) fn views_gone(at: usize, len: usize) {
    if !active() || len == 0 {
        return;
    }
    let Some(t) = tables() else {
        return;
    };
    let (mut block, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    while block < last {
        let Some(leaf) = leaf(t, block) else {
            block = (block / LEAF + 1) * LEAF;
            continue;
        };
        let n = leaf[block % LEAF].load(Acquire) as usize;
        if n != 0
            && (t.slots[n].delta.load(Relaxed) != 0
                || t.slots[n].home.load(Relaxed) != 0
                || t.slots[n].lines.iter().any(|w| w.load(Relaxed) != 0))
        {
            clear(&t.slots[n], true);
        }
        block += 1;
    }
}

/// Our view of `section` goes (or its handle is given to another): no store
/// beside into it from now on, and what was noted of it is dropped with it.
pub(crate) fn section_gone(section: usize) {
    if !on() {
        return;
    }
    let Some(t) = tables() else {
        return;
    };
    for slot in &t.slots[1..USED.load(Acquire) as usize] {
        if slot.delta.load(Relaxed) != 0 && slot.section.load(Relaxed) == section {
            clear(slot, false);
        }
    }
}

// ---------------------------------------------------------------------------
// Counters.

const QUEUED: usize = 0;
const PATCHED: usize = 1;
const REFUSED_FORM: usize = 2;
const REFUSED_ROOM: usize = 3;
const REFUSED_CHANGED: usize = 4;
const RETRIED: usize = 5;
const FILLS: usize = 6;
const FILLS_FAILED: usize = 7;
const FULL: usize = 8;
const LINES: usize = 9;
const BYTES: usize = 10;
const SWEEP_US: usize = 11;
const PATCH_US: usize = 12;
/// Places queued from the site file (`super::sitecache`).
const CACHED: usize = 13;
/// Guard faults by where they came from: a place not patched yet (seen or
/// queued), one refused, one patched (a thread was inside its old bytes), an
/// instruction with no room in the place table; and faults on an aliased
/// arena page not given to the hooks: ours, or at the arena's own address.
const F_NEW: usize = 14;
const F_REFUSED: usize = 15;
const F_DONE: usize = 16;
const F_NO_PLACE: usize = 17;
const F_OURS: usize = 18;
const F_OWN: usize = 19;
/// Spans patched (`super::spans`), and those refused by why (`spans::Why`).
const SPAN_PATCHED: usize = 20;
const SPAN_DECODE: usize = 21;
const SPAN_INSIDE: usize = 22;
const SPAN_NO_FUNCTION: usize = 23;
const SPAN_INDIRECT: usize = 24;
const SPAN_TOO_LONG: usize = 25;
const SPAN_FORM: usize = 26;
/// Microseconds of the sweeps: telling the arena what was taken (its copies
/// into the homes among it), and finding the views of a slot's block.
const SWEEP_TELL_US: usize = 27;
const SWEEP_VIEWS_US: usize = 28;
/// Sweeps.
const SWEEPS: usize = 29;
/// Slots told with their home holding their bytes already (`VICTORY_ARENA_HOOK_DIRECT`).
const DIRECT_SLOTS: usize = 30;
/// Places given an `int3` ([`int3_on`]), and the runs it sent to their stubs.
const INT3_PLACES: usize = 31;
const INT3_RUNS: usize = 32;
const N_COUNTS: usize = 33;
static COUNTS: [AtomicU64; N_COUNTS] = [const { AtomicU64::new(0) }; N_COUNTS];
static SPANS_ALL: AtomicU64 = AtomicU64::new(0);
/// Places patched since the start.
static PATCHED_ALL: AtomicU64 = AtomicU64::new(0);
static CACHED_ALL: AtomicU64 = AtomicU64::new(0);

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The frame line (`crate::arena::mirror`'s `line`).
pub(crate) fn line(frames: f64) {
    if !on() || !stats_on() {
        return;
    }
    refused_census(frames);
    {
        let ns: Vec<f64> = crate::arena::RUNS_NS.iter().map(|n| n.swap(0, Relaxed) as f64 / frames / 1e6).collect();
        tracing::info!(
            "arena hooks: telling a page at a time (VICTORY_ARENA_HOOK_BATCH), ms a frame: homes' copies {:.3}, mirror's marks {:.3}, card pools {:.3}, heap classes {:.3}, the journal {:.3}",
            ns[0], ns[1], ns[2], ns[3], ns[4]
        );
    }
    let c: [u64; N_COUNTS] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames;
    if int3_on() {
        tracing::info!(
            "arena hooks: places too short for a jump given an int3 that sends them to their stubs (VICTORY_ARENA_HOOK_INT3): {} in all, a frame {:.2} given and {:.1} runs sent",
            INT3_ALL.load(Relaxed),
            per(c[INT3_PLACES]),
            per(c[INT3_RUNS])
        );
    }
    if direct_on() {
        tracing::info!(
            "arena hooks: stores put into the pages' homes by the stubs (VICTORY_ARENA_HOOK_DIRECT): a frame {:.1} slots told with their home holding their bytes",
            per(c[DIRECT_SLOTS])
        );
    }
    tracing::info!(
        "arena hooks (VICTORY_ARENA_HOOKS=1): {} places patched in all, {} slots; a frame: {:.2} places queued, {:.2} patched, \
         refused {:.2} for their form, {:.2} with no room for a jump (too short with no padding near, or no stub in reach), \
         {:.2} changed; {:.2} tried again (a thread inside); {:.1} deltas set, {:.1} not ({:.2} with no slot left); \
         {:.1} lines noted, {:.3} MB told the arena; {:.3} ms taking them in {:.1} sweeps ({:.3} telling the arena, {:.3} finding the views), {:.3} ms patching;          {} queued from the site files in all, {} added to them; guard faults a frame: {:.1} from stubs (patched places),          {:.1} at places not patched yet, {:.1} at refused places, {:.1} at patched places (a thread inside), {:.1} with no place,          {:.1} ours, {:.1} at the arena's own address; spans (VICTORY_ARENA_HOOK_SPANS): {} patched in all, a frame {:.2} patched,          refused {:.2} not decoded, {:.2} a target inside, {:.2} no function, {:.2} an indirect jump, {:.2} too long, {:.2} a form not taken",
        PATCHED_ALL.load(Relaxed),
        USED.load(Relaxed) - 1,
        per(c[QUEUED]),
        per(c[PATCHED]),
        per(c[REFUSED_FORM]),
        per(c[REFUSED_ROOM]),
        per(c[REFUSED_CHANGED]),
        per(c[RETRIED]),
        per(c[FILLS]),
        per(c[FILLS_FAILED]),
        per(c[FULL]),
        per(c[LINES]),
        per(c[BYTES]) / 1e6,
        per(c[SWEEP_US]) / 1e3,
        per(c[SWEEPS]),
        per(c[SWEEP_TELL_US]) / 1e3,
        per(c[SWEEP_VIEWS_US]) / 1e3,
        per(c[PATCH_US]) / 1e3,
        CACHED_ALL.fetch_add(c[CACHED], Relaxed) + c[CACHED],
        super::sitecache::saved(),
        per(c[FILLS] + c[FILLS_FAILED]),
        per(c[F_NEW]),
        per(c[F_REFUSED]),
        per(c[F_DONE]),
        per(c[F_NO_PLACE]),
        per(c[F_OURS]),
        per(c[F_OWN]),
        SPANS_ALL.load(Relaxed),
        per(c[SPAN_PATCHED]),
        per(c[SPAN_DECODE]),
        per(c[SPAN_INSIDE]),
        per(c[SPAN_NO_FUNCTION]),
        per(c[SPAN_INDIRECT]),
        per(c[SPAN_TOO_LONG]),
        per(c[SPAN_FORM]),
    );
}

// ---------------------------------------------------------------------------
// Find.

const SEEN: u8 = 0;
const QUEUE: u8 = 1;
const DONE: u8 = 2;
const REFUSED: u8 = 3;
/// Faults within a second that queue a place: the first (4 before: places
/// that fault rarely stayed with the guards, 122 blocks a frame made due).
const OFTEN: u32 = 1;
/// Submissions a place is tried at with a thread inside it, at most.
const TRIES: u8 = 16;

struct Place {
    at: AtomicUsize,
    count: AtomicU32,
    since: AtomicU32,
    state: AtomicU8,
    tries: AtomicU8,
    /// Why it was refused (`Refusal as u8 + 1`; 0: not refused).
    why: AtomicU8,
    /// Why a span was refused there (`spans::Why as u8 + 1`; 0: none tried).
    span_why: AtomicU8,
    /// Guard faults since the last line, once refused (the census of what is left).
    faults: AtomicU64,
    /// Guard faults once refused, since the start (`super::int3probe`).
    all_faults: AtomicU64,
    /// The stub an `int3` at the place sends it to ([`int3_on`]; 0: none).
    int3: AtomicUsize,
}

const PLACES: usize = 4096;
static PLACE: [Place; PLACES] = [const {
    Place { at: AtomicUsize::new(0), count: AtomicU32::new(0), since: AtomicU32::new(0), state: AtomicU8::new(SEEN), tries: AtomicU8::new(0), why: AtomicU8::new(0), span_why: AtomicU8::new(0), faults: AtomicU64::new(0), all_faults: AtomicU64::new(0), int3: AtomicUsize::new(0) }
}; PLACES];
/// Places queued and not yet tried.
static QUEUED_NOW: AtomicU32 = AtomicU32::new(0);

/// The refused places that faulted most since the last line: their reason,
/// faults a frame and instruction bytes (what the stubs would have to take).
fn refused_census(frames: f64) {
    const NAMES: [&str; 9] = ["form", "rip-relative", "evex", "wide", "string", "stack register", "room", "changed", "busy"];
    let mut top: Vec<(u64, usize, u8, u8)> = PLACE
        .iter()
        .filter(|p| p.state.load(Relaxed) == REFUSED)
        .map(|p| (p.faults.swap(0, Relaxed), p.at.load(Relaxed), p.why.load(Relaxed), p.span_why.load(Relaxed)))
        .filter(|&(n, _, _, _)| n > 0)
        .collect();
    if top.is_empty() {
        return;
    }
    let all: u64 = top.iter().map(|t| t.0).sum();
    let mut by_why = [0u64; 10];
    for &(n, _, why, _) in &top {
        by_why[usize::from(why).min(9)] += n;
    }
    let reasons: Vec<String> = (1..=NAMES.len())
        .filter(|&i| by_why[i] > 0)
        .map(|i| format!("{} {:.1}", NAMES[i - 1], by_why[i] as f64 / frames))
        .collect();
    tracing::info!(
        "arena hooks refused (VICTORY_ARENA_HOOKS_STATS): {} places faulted, {:.1} faults a frame; by reason: {}",
        top.len(),
        all as f64 / frames,
        reasons.join(", ")
    );
    top.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    const SPAN_NAMES: [&str; 6] = ["not decoded", "a target inside", "no function", "an indirect jump", "too long", "a form not taken"];
    for (rank, &(n, at, why, span_why)) in top.iter().take(12).enumerate() {
        let mut code = [0u8; 15];
        let len = read(at, &mut code);
        let hex: String = code[..len].iter().map(|b| format!("{b:02x}")).collect();
        tracing::info!(
            "arena hooks refused place rank={} faults_frame={:.1} why={} span={} bytes={}",
            rank + 1,
            n as f64 / frames,
            NAMES.get(usize::from(why).wrapping_sub(1)).copied().unwrap_or("?"),
            SPAN_NAMES.get(usize::from(span_why).wrapping_sub(1)).copied().unwrap_or("-"),
            hex
        );
    }
}

/// The refused places and their guard faults since the start: the
/// instruction's address and its count of them (`super::int3probe`).
pub(super) fn refused_all() -> Vec<(usize, &'static AtomicU64)> {
    PLACE
        .iter()
        .filter(|p| p.state.load(Relaxed) == REFUSED && p.at.load(Relaxed) != 0)
        .map(|p| (p.at.load(Relaxed), &p.all_faults))
        .collect()
}

/// A guard fault on an aliased arena page not given to [`fault`]: by a
/// thread of ours (`ours`), or at the arena's own address.
pub(crate) fn not_given(ours: bool) {
    if on() && stats_on() {
        count(if ours { F_OURS } else { F_OWN }, 1);
    }
}

/// The place of instruction `at` if it has one (none taken).
fn place_of(at: usize) -> Option<&'static Place> {
    let h = (at.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) % PLACES;
    for k in 0..32 {
        let p = &PLACE[(h + k) % PLACES];
        match p.at.load(Acquire) {
            0 => return None,
            had if had == at => return Some(p),
            _ => {}
        }
    }
    None
}

/// Whether a store too short for a jump, with no padding in reach and no
/// span (`super::spans`), gets a one-byte `int3` that our handler turns into
/// the jump to its stub (`VICTORY_ARENA_HOOK_INT3=1`, off by default):
/// an exception per run of the instruction, against a guard fault, a block
/// guarded again and sent whole per write to an aliased arena page.
///
/// `VICTORY_ARENA_INT3_PROBE` (City save, spin, Series S, 2026-12-05): of the
/// busiest refused places, the title's six hit the arena in 55-100% of
/// their runs, a few hundred runs a second each; the sixteen busiest ran
/// some 2,700 times a second in all. The C runtime's copy loops run tens of
/// thousands of times a second: they are no place for it ([`int3_wanted`]).
pub(crate) fn int3_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if tests::INT3.get() {
        return true;
    }
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_HOOK_INT3"))
}

/// Places given an `int3`, since the start.
static INT3_ALL: AtomicU64 = AtomicU64::new(0);

/// Whether the instruction at `at` may have an `int3`: in the title's own
/// code, not the C runtime's or a system library's (their copy loops run
/// for everyone, far too often).
fn int3_wanted(at: usize) -> bool {
    #[cfg(test)]
    if tests::INT3.get() {
        return true;
    }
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
        return false;
    }
    let mut name = [0u16; 260];
    // SAFETY: our buffer and its length.
    let len = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..len]).to_ascii_lowercase();
    // The title's image, as the loader names it.
    path.rsplit(['\\', '/']).next().is_some_and(|f| f.starts_with("victory-image"))
}

/// Our handler for the `int3`s ([`int3_on`]): first in line, for the process.
fn int3_handler() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: a handler of our own, kept for the process.
        unsafe { windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(on_int3)) };
    });
}

unsafe extern "system" fn on_int3(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};
    // SAFETY: the system's pointers for this exception.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT as NTSTATUS {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = record.ExceptionAddress as usize;
    let Some(stub) = place_of(at).map(|p| p.int3.load(Acquire)).filter(|&s| s != 0) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // The stub does the instruction (the store through our view of an
    // aliased page, its lines noted) and jumps to the one after it.
    context.Rip = stub as u64;
    count(INT3_RUNS, 1);
    EXCEPTION_CONTINUE_EXECUTION
}

/// The place of instruction `at` (taken now if new; `None`: no room near).
fn place(at: usize) -> Option<&'static Place> {
    let h = (at.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) % PLACES;
    for k in 0..32 {
        let p = &PLACE[(h + k) % PLACES];
        let had = p.at.load(Acquire);
        if had == at {
            return Some(p);
        }
        if had == 0 {
            match p.at.compare_exchange(0, at, AcqRel, Acquire) {
                Ok(_) => return Some(p),
                Err(now) if now == at => return Some(p),
                Err(_) => {}
            }
        }
    }
    None
}

fn now_ms() -> u32 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u32
}

/// A guard fault of the title's at `at`, by the instruction at `rip`, on a
/// view outside the arena of an arena page (`crate::watch`). A stub's own
/// run of an instruction there tells the block's delta; another instruction
/// is queued at its first fault ([`OFTEN`]).
pub(crate) fn fault(rip: usize, at: usize) {
    if !on() {
        return;
    }
    if in_stubs(rip) {
        count(if fill(at / BLOCK) { FILLS } else { FILLS_FAILED }, 1);
        return;
    }
    let Some(p) = place(rip) else {
        count(F_NO_PLACE, 1);
        return;
    };
    match p.state.load(Relaxed) {
        SEEN => count(F_NEW, 1),
        QUEUE => {
            count(F_NEW, 1);
            return;
        }
        DONE => {
            count(F_DONE, 1);
            return;
        }
        _ => {
            count(F_REFUSED, 1);
            p.faults.fetch_add(1, Relaxed);
            p.all_faults.fetch_add(1, Relaxed);
            return;
        }
    }
    // Queued at its first fault: a place that faults again within a second
    // is caught as soon as one that faults once (patched in a batch with the
    // others found since the last submission; a few short stalls while
    // loading, when most places are first seen, are the price).
    let now = now_ms();
    if now.wrapping_sub(p.since.load(Relaxed)) > 1000 {
        p.since.store(now, Relaxed);
        p.count.store(0, Relaxed);
    }
    if p.count.fetch_add(1, Relaxed) + 1 >= OFTEN && p.state.compare_exchange(SEEN, QUEUE, AcqRel, Relaxed).is_ok() {
        QUEUED_NOW.fetch_add(1, Relaxed);
        count(QUEUED, 1);
        super::sitecache::note(rip);
    }
}

/// A place an earlier run patched (`super::sitecache`), queued if its bytes
/// are still `bytes` and it is not taken yet.
pub(crate) fn queue_cached(at: usize, bytes: &[u8]) -> bool {
    let mut now = [0u8; 16];
    if bytes.len() > now.len() || read(at, &mut now[..bytes.len()]) != bytes.len() || now[..bytes.len()] != *bytes {
        return false;
    }
    let Some(p) = place(at) else {
        return false;
    };
    if p.state.compare_exchange(SEEN, QUEUE, AcqRel, Relaxed).is_err() {
        return false;
    }
    QUEUED_NOW.fetch_add(1, Relaxed);
    count(CACHED, 1);
    true
}

// ---------------------------------------------------------------------------
// The forms.

/// Why an instruction is left to the guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Not a form taken here.
    Form,
    /// The destination is RIP-relative.
    RipRelative,
    Evex,
    /// A 32-byte store.
    Wide,
    /// A string store (`movs`, `stos`).
    String,
    /// Its register operand is the stack pointer.
    StackRegister,
    /// No room for a jump there, or no stub in reach.
    Room,
    /// Its bytes changed since they were decoded.
    Changed,
    /// A thread is inside its bytes.
    Busy,
}

/// A store taken apart (offsets into its bytes).
#[derive(Clone, Debug)]
pub(crate) struct Insn {
    pub(crate) len: usize,
    /// Legacy prefixes, `[0, prefixes)`.
    prefixes: usize,
    rex: Option<u8>,
    /// The VEX prefix's bytes (2 or 3 of them).
    vex: Option<([u8; 3], usize)>,
    opcode: (usize, usize),
    modrm: u8,
    sib: Option<u8>,
    disp: (usize, usize),
    imm: (usize, usize),
    /// The address's index and base extension bits.
    x: u8,
    b: u8,
    /// Bytes stored.
    pub(crate) size: usize,
    /// The general register the instruction reads or writes besides memory.
    reg: Option<usize>,
    /// Whether the base is the stack pointer.
    rsp_base: bool,
}

/// The store at the start of `code`, if it is in a form taken here.
pub(crate) fn parse(code: &[u8]) -> Result<Insn, Refusal> {
    use Refusal::*;
    let get = |i: usize| code.get(i).copied().ok_or(Form);
    let mut i = 0;
    let (mut lock, mut narrow, mut rep) = (false, false, 0u8);
    loop {
        match get(i)? {
            0xf0 => lock = true,
            0x66 => narrow = true,
            0xf2 | 0xf3 => rep = code[i],
            0x2e | 0x3e | 0x26 | 0x36 => {}
            // `fs`/`gs` bases, 32-bit addresses.
            0x64 | 0x65 | 0x67 => return Err(Form),
            _ => break,
        }
        i += 1;
        if i >= 15 {
            return Err(Form);
        }
    }
    let prefixes = i;
    let mut rex = None;
    if get(i)? & 0xf0 == 0x40 {
        rex = Some(code[i]);
        i += 1;
    }
    let bits = rex.unwrap_or(0);
    let (mut w, mut r, mut x, mut b) = (bits >> 3 & 1, bits >> 2 & 1, bits >> 1 & 1, bits & 1);
    let first = get(i)?;
    if first == 0x62 {
        return Err(Evex);
    }
    let mut vex = None;
    let (mut long, mut pp) = (false, 0u8);
    if first == 0xc4 || first == 0xc5 {
        if rex.is_some() || lock || narrow || rep != 0 {
            return Err(Form);
        }
        let (map, vvvv, last);
        if first == 0xc5 {
            let b1 = get(i + 1)?;
            (r, x, b, w, map, vvvv, last) = (!b1 >> 7 & 1, 0, 0, 0, 1, b1 >> 3 & 15, b1);
            vex = Some(([first, b1, 0], 2));
        } else {
            let (b1, b2) = (get(i + 1)?, get(i + 2)?);
            (r, x, b, w, map, vvvv, last) = (!b1 >> 7 & 1, !b1 >> 6 & 1, !b1 >> 5 & 1, b2 >> 7, b1 & 31, b2 >> 3 & 15, b2);
            vex = Some(([first, b1, b2], 3));
        }
        if map != 1 || vvvv != 15 {
            return Err(Form);
        }
        (long, pp) = (last >> 2 & 1 != 0, last & 3);
        i += vex.map_or(0, |v| v.1);
    }
    let words = if w != 0 {
        8
    } else if narrow {
        2
    } else {
        4
    };
    // The opcode: its bytes, bytes stored, whether its register field is a
    // general register operand, and the bytes of a constant after the address.
    enum Kind {
        Vector,
        Reg,
        /// With a constant of these bytes; the register field must be one of these.
        Imm(usize, &'static [u8]),
        /// `inc`/`dec`.
        Ext,
    }
    let opcode_at = i;
    let (kind, size);
    if vex.is_some() {
        let op = get(i)?;
        i += 1;
        if !matches!((op, pp), (0x11 | 0x29, 0 | 1) | (0x7f, 1 | 2) | (0xe7, 1)) {
            return Err(Form);
        }
        if long {
            return Err(Wide);
        }
        (kind, size) = (Kind::Vector, 16);
    } else if first == 0x0f {
        let op = get(i + 1)?;
        i += 2;
        (kind, size) = match op {
            0x11 | 0x29 if rep == 0 && !lock => (Kind::Vector, 16),
            0x7f if !lock && ((narrow && rep == 0) || (rep == 0xf3 && !narrow)) => (Kind::Vector, 16),
            0xe7 if !lock && narrow && rep == 0 => (Kind::Vector, 16),
            0xc0 if rep == 0 => (Kind::Reg, 1),
            0xc1 if rep == 0 => (Kind::Reg, words),
            _ => return Err(Form),
        };
    } else {
        i += 1;
        if matches!(first, 0xa4 | 0xa5 | 0xaa | 0xab) {
            return Err(String);
        }
        if rep != 0 {
            return Err(Form);
        }
        let size_of_op = if first & 1 == 0 { 1 } else { words };
        const ALU: &[u8] = &[0, 1, 4, 5, 6];
        (kind, size) = match first {
            0x88 | 0x89 if !lock => (Kind::Reg, size_of_op),
            0xc6 if !lock => (Kind::Imm(1, &[0]), 1),
            0xc7 if !lock => (Kind::Imm(if narrow && w == 0 { 2 } else { 4 }, &[0]), words),
            0x00 | 0x01 | 0x08 | 0x09 | 0x20 | 0x21 | 0x28 | 0x29 | 0x30 | 0x31 => (Kind::Reg, size_of_op),
            0x80 => (Kind::Imm(1, ALU), 1),
            0x81 => (Kind::Imm(if narrow && w == 0 { 2 } else { 4 }, ALU), words),
            0x83 => (Kind::Imm(1, ALU), words),
            0xfe => (Kind::Ext, 1),
            0xff => (Kind::Ext, words),
            _ => return Err(Form),
        };
    }
    let opcode = (opcode_at, i);
    let modrm = get(i)?;
    i += 1;
    let (mode, field, rm) = (modrm >> 6, (modrm >> 3 & 7) | r << 3, modrm & 7);
    if mode == 3 {
        return Err(Form);
    }
    let reg = match kind {
        Kind::Reg => {
            // Without REX, byte registers 4-7 are the second bytes of the first four.
            let full = if size == 1 && rex.is_none() && (4..8).contains(&field) { field - 4 } else { field };
            if full == 4 && !(size == 1 && rex.is_none()) {
                return Err(StackRegister);
            }
            Some(full as usize)
        }
        Kind::Imm(_, fields) if !fields.contains(&(field & 7)) => return Err(Form),
        Kind::Ext if field & 7 > 1 => return Err(Form),
        _ => None,
    };
    let mut sib = None;
    if rm == 4 {
        sib = Some(get(i)?);
        i += 1;
    } else if mode == 0 && rm == 5 {
        return Err(RipRelative);
    }
    let disp_len = match mode {
        1 => 1,
        2 => 4,
        _ if sib.is_some_and(|s| s & 7 == 5) => 4,
        _ => 0,
    };
    let disp = (i, i + disp_len);
    i += disp_len;
    let imm_len = match kind {
        Kind::Imm(n, _) => n,
        _ => 0,
    };
    let imm = (i, i + imm_len);
    i += imm_len;
    if i > 15 || i > code.len() {
        return Err(Form);
    }
    let rsp_base = sib.is_some_and(|s| s & 7 == 4) && b == 0;
    Ok(Insn { len: i, prefixes, rex, vex, opcode, modrm, sib, disp, imm, x, b, size, reg, rsp_base })
}

/// The registers a stub may use as scratch: none the instruction names
/// besides its address (those it reads before any is changed).
fn scratch(insn: &Insn) -> [u8; 3] {
    let mut out = [0; 3];
    let mut n = 0;
    for r in [0u8, 1, 2, 3, 6, 7] {
        if insn.reg != Some(r as usize) && n < 3 {
            out[n] = r;
            n += 1;
        }
    }
    out
}

/// `lea s, [the instruction's address]`, with `extra` added where the base is
/// the stack pointer (what the stub pushed).
fn lea(code: &[u8], insn: &Insn, s: u8, extra: i64) -> Option<Vec<u8>> {
    let mut mode = insn.modrm >> 6;
    let rm = insn.modrm & 7;
    let mut disp = code[insn.disp.0..insn.disp.1].to_vec();
    if insn.rsp_base {
        let was = match disp.len() {
            0 => 0,
            1 => i64::from(disp[0] as i8),
            _ => i64::from(i32::from_le_bytes(disp[..4].try_into().ok()?)),
        };
        disp = i32::try_from(was + extra).ok()?.to_le_bytes().to_vec();
        mode = 2;
    }
    let mut v = vec![0x48 | insn.x << 1 | insn.b, 0x8d, mode << 6 | s << 3 | rm];
    v.extend(insn.sib);
    v.extend(disp);
    Some(v)
}

/// The instruction again with its memory operand `[s]`.
fn replay(code: &[u8], insn: &Insn, s: u8) -> Vec<u8> {
    let mut v = code[..insn.prefixes].to_vec();
    if let Some(rex) = insn.rex {
        v.push(rex & !3);
    }
    if let Some((vex, n)) = insn.vex {
        if n == 2 {
            v.extend(&vex[..2]);
        } else {
            v.extend([vex[0], vex[1] | 0x60, vex[2]]);
        }
    }
    v.extend(&code[insn.opcode.0..insn.opcode.1]);
    v.push(insn.modrm & 0x38 | s);
    v.extend(&code[insn.imm.0..insn.imm.1]);
    v
}

/// Machine code put together at `at`, with jumps to a label of its own.
struct Asm {
    at: usize,
    v: Vec<u8>,
    to_orig: Vec<usize>,
}

impl Asm {
    fn b(&mut self, bytes: &[u8]) {
        self.v.extend_from_slice(bytes);
    }

    /// A jump on condition `cc` (the second opcode byte) to the label.
    fn jcc_orig(&mut self, cc: u8) {
        self.b(&[0x0f, cc]);
        self.to_orig.push(self.v.len());
        self.b(&[0; 4]);
    }

    fn orig_here(&mut self) {
        let here = self.v.len();
        for &f in &self.to_orig {
            let rel = (here - (f + 4)) as i32;
            self.v[f..f + 4].copy_from_slice(&rel.to_le_bytes());
        }
    }

    fn jmp(&mut self, to: usize) -> Option<()> {
        let from = (self.at + self.v.len() + 5) as i64;
        let rel = i32::try_from(to as i64 - from).ok()?;
        self.b(&[0xe9]);
        self.b(&rel.to_le_bytes());
        Some(())
    }

    /// The line of `[a + off]` noted in the slot at `s` (with `t` scratch):
    /// its bit looked at, set if it was not.
    fn note(&mut self, a: u8, s: u8, t: u8, off: u8) {
        if off == 0 {
            self.b(&[0x48, 0x89, 0xc0 | a << 3 | t]);
        } else {
            self.b(&[0x48, 0x8d, 0x40 | t << 3 | a, off]);
        }
        self.b(&[0x48, 0xc1, 0xe8 | t, 6]);
        self.b(&[0x81, 0xe0 | t]);
        self.b(&((WORDS * 64 - 1) as u32).to_le_bytes());
        self.b(&[0x48, 0x0f, 0xa3, 0x40 | t << 3 | s, LINES_AT]);
        self.b(&[0x72, 6]);
        self.b(&[0xf0, 0x48, 0x0f, 0xab, 0x40 | t << 3 | s, LINES_AT]);
    }
}

/// The stub of the instruction `code` (taken apart as `insn`) placed at `at`,
/// going on at `back`: `None` if out of reach.
pub(crate) fn stub(code: &[u8], insn: &Insn, at: usize, back: usize) -> Option<Vec<u8>> {
    let t = tables()?;
    let [a, s, c] = scratch(insn);
    let mut m = Asm { at, v: Vec::with_capacity(256), to_orig: Vec::new() };
    // Pushed: a, s, c and the flags (32 bytes).
    m.b(&[0x50 + a, 0x50 + s, 0x50 + c, 0x9c]);
    m.b(&lea(code, insn, a, 32)?);
    // Within one block: (a & 0xffff) + size <= 0x10000.
    m.b(&[0x0f, 0xb7, 0xc0 | s << 3 | a]);
    m.b(&[0x81, 0xf8 | s]);
    m.b(&((BLOCK - insn.size) as u32).to_le_bytes());
    m.jcc_orig(0x87);
    // The 4 GiB's table.
    m.b(&[0x48, 0x89, 0xc0 | a << 3 | s]);
    m.b(&[0x48, 0xc1, 0xe8 | s, 32]);
    m.b(&[0x48, 0x81, 0xf8 | s]);
    m.b(&(TOP as u32).to_le_bytes());
    m.jcc_orig(0x83);
    m.b(&[0x48, 0xb8 + c]);
    m.b(&(t.top.as_ptr() as u64).to_le_bytes());
    m.b(&[0x48, 0x8b, s << 3 | 4, 3 << 6 | s << 3 | c]);
    m.b(&[0x48, 0x85, 0xc0 | s << 3 | s]);
    m.jcc_orig(0x84);
    // The block's slot.
    m.b(&[0x48, 0x89, 0xc0 | a << 3 | c]);
    m.b(&[0x48, 0xc1, 0xe8 | c, 16]);
    m.b(&[0x0f, 0xb7, 0xc0 | c << 3 | c]);
    m.b(&[0x8b, c << 3 | 4, 2 << 6 | c << 3 | s]);
    m.b(&[0x85, 0xc0 | c << 3 | c]);
    m.jcc_orig(0x84);
    m.b(&[0x48, 0x69, 0xc0 | c << 3 | c]);
    m.b(&(SLOT as u32).to_le_bytes());
    m.b(&[0x48, 0xb8 + s]);
    m.b(&(t.slots.as_ptr() as u64).to_le_bytes());
    m.b(&[0x48, 0x01, 0xc0 | c << 3 | s]);
    // Its delta.
    m.b(&[0x48, 0x8b, c << 3 | s]);
    m.b(&[0x48, 0x85, 0xc0 | c << 3 | c]);
    m.jcc_orig(0x84);
    m.b(&[0x48, 0x01, 0xc0 | c << 3 | a]);
    // The store, beside, with the title's flags; then its lines.
    m.b(&[0x9d]);
    m.b(&replay(code, insn, a));
    m.b(&[0x9c]);
    m.note(a, s, c, 0);
    if insn.size > 1 {
        m.note(a, s, c, insn.size as u8 - 1);
    }
    if direct_on() {
        // The bytes the store left (read back from our view), put into the
        // page's home on the card if it has one: c = home - our view.
        m.b(&[0x48, 0x8b, 0x40 | c << 3 | s, HOME_AT]);
        m.b(&[0x48, 0x85, 0xc0 | c << 3 | c]);
        let mut put = vec![0x48, 0x01, 0xc0 | a << 3 | c];
        match insn.size {
            1 => put.extend([0x40, 0x8a, s << 3 | a, 0x40, 0x88, s << 3 | c]),
            2 => put.extend([0x66, 0x8b, s << 3 | a, 0x66, 0x89, s << 3 | c]),
            4 => put.extend([0x8b, s << 3 | a, 0x89, s << 3 | c]),
            8 => put.extend([0x48, 0x8b, s << 3 | a, 0x48, 0x89, s << 3 | c]),
            16 => put.extend([
                0x48, 0x8b, s << 3 | a, 0x48, 0x89, s << 3 | c,
                0x48, 0x8b, 0x40 | s << 3 | a, 8, 0x48, 0x89, 0x40 | s << 3 | c, 8,
            ]),
            _ => return None,
        }
        m.b(&[0x74, put.len() as u8]);
        m.b(&put);
    }
    m.b(&[0x9d, 0x58 + c, 0x58 + s, 0x58 + a]);
    m.jmp(back)?;
    // As the title would.
    m.orig_here();
    m.b(&[0x9d, 0x58 + c, 0x58 + s, 0x58 + a]);
    m.b(&code[..insn.len]);
    m.jmp(back)?;
    Some(m.v)
}

// ---------------------------------------------------------------------------
// Room for stubs.

const REGION: usize = 64 << 10;
/// Within this of an instruction, a region of stubs is in reach.
const REACH: usize = (1 << 31) - (16 << 20);
static REGIONS: [AtomicUsize; 256] = [const { AtomicUsize::new(0) }; 256];
static REGION_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Regions of stubs and the bytes used of each.
static CODE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Whether `rip` is in a stub of ours.
fn in_stubs(rip: usize) -> bool {
    let n = REGION_COUNT.load(Acquire).min(REGIONS.len());
    REGIONS[..n].iter().any(|r| rip.wrapping_sub(r.load(Relaxed)) < REGION)
}

/// A 64 KiB executable region of ours within [`REACH`] of `near`.
fn region_near(near: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualQuery,
    };
    let span = 1usize << 30;
    let query = |at: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        (n != 0).then_some(info)
    };
    let take = |at: usize| {
        // SAFETY: free address space, taken for our own code.
        let got = unsafe { VirtualAlloc(at as *const _, REGION, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as usize;
        (got != 0).then_some(got)
    };
    let fits = |info: &MEMORY_BASIC_INFORMATION, at: usize| {
        info.State == MEM_FREE && at + REGION <= info.BaseAddress as usize + info.RegionSize
    };
    let start = near & !(REGION - 1);
    let mut at = start;
    for _ in 0..100_000 {
        if at < 0x10000 || near - at > span {
            break;
        }
        let info = query(at)?;
        if fits(&info, at) && let Some(got) = take(at) {
            return Some(got);
        }
        at = if info.State == MEM_FREE { at - REGION } else { (info.BaseAddress as usize & !(REGION - 1)).wrapping_sub(REGION) };
    }
    let mut at = start + REGION;
    for _ in 0..100_000 {
        if at - near > span {
            break;
        }
        let info = query(at)?;
        if fits(&info, at) && let Some(got) = take(at) {
            return Some(got);
        }
        at = (info.BaseAddress as usize + info.RegionSize).next_multiple_of(REGION).max(at + REGION);
    }
    None
}

/// `len` bytes for a stub in reach of `near` (and of `near + len`).
fn room(near: usize, len: usize) -> Option<usize> {
    let mut code = CODE.lock().unwrap_or_else(|e| e.into_inner());
    let close = |base: usize| base.abs_diff(near) < REACH && (base + REGION).abs_diff(near) < REACH;
    if let Some(r) = code.iter_mut().find(|r| close(r.0) && r.1 + len <= REGION) {
        let at = r.0 + r.1;
        r.1 = (r.1 + len).next_multiple_of(16);
        return Some(at);
    }
    let n = REGION_COUNT.load(Acquire);
    if n >= REGIONS.len() {
        return None;
    }
    let base = region_near(near).filter(|&b| close(b))?;
    REGIONS[n].store(base, Relaxed);
    REGION_COUNT.store(n + 1, Release);
    code.push((base, len.next_multiple_of(16)));
    Some(base)
}

// ---------------------------------------------------------------------------
// The live patch.

/// Bytes of our own process at `at`, as many as can be read (up to `out`'s).
pub(super) fn read(at: usize, out: &mut [u8]) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut n = 0;
    // SAFETY: reads our own memory where it can, into `out`.
    unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, out.as_mut_ptr().cast(), out.len(), &mut n) };
    if n == 0 {
        // A partial read is told as none: one byte at a time.
        for (i, byte) in out.iter_mut().enumerate() {
            let mut one = 0;
            // SAFETY: as above, a byte.
            if unsafe { ReadProcessMemory(GetCurrentProcess(), (at + i) as *const _, std::ptr::from_mut(byte).cast(), 1, &mut one) } == 0 {
                return i;
            }
        }
        return out.len();
    }
    n
}

/// Whether `at` is in no function the process's unwind tables know.
fn in_no_function(at: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
    let mut base = 0u64;
    // SAFETY: looks the address up in the loaded images' tables.
    unsafe { RtlLookupFunctionEntry(at as u64, &mut base, std::ptr::null_mut()) }.is_null()
}

/// 5 bytes of `int3` padding in reach of a 2-byte jump at `at` (instruction of
/// `len` bytes), in no function and none of `taken`.
fn cave(at: usize, len: usize, taken: &[usize]) -> Option<usize> {
    let lo = at + 2 - 128;
    let mut bytes = [0u8; 256 + 8];
    let n = read(lo, &mut bytes);
    // Nearest first; `k` is the jump's reach from -128 on.
    let mut best: Option<usize> = None;
    for k in (0..256).take_while(|k| k + 5 <= n) {
        let t = lo + k;
        if t < at + len && t + 5 > at {
            continue;
        }
        if bytes[k..k + 5].iter().any(|&b| b != 0xcc) || taken.iter().any(|&c| t < c + 5 && c < t + 5) {
            continue;
        }
        if !(in_no_function(t) && in_no_function(t + 4)) {
            continue;
        }
        if best.is_none_or(|b| t.abs_diff(at) < b.abs_diff(at)) {
            best = Some(t);
        }
    }
    best
}

/// A place made ready to patch: the stub is written, the bytes to change known.
struct Ready {
    place: Option<&'static Place>,
    at: usize,
    len: usize,
    old: [u8; 16],
    stub: usize,
    cave: Option<usize>,
    /// A span of instructions (`super::spans`): `int3` after the jump.
    span: bool,
    /// An `int3` in place of the jump ([`int3_on`]): one byte.
    int3: bool,
}

/// The stub for the instruction at `at`, written; its jump's way.
fn prepare(at: usize, taken: &[usize]) -> Result<Ready, Refusal> {
    let mut code = [0u8; 32];
    let n = read(at, &mut code);
    let mut old = [0u8; 16];
    old.copy_from_slice(&code[..16]);
    let insn = parse(&code[..n.min(16)])?;
    let len = insn.len;
    let (cave, from) = if len >= 5 {
        (None, at)
    } else if let Some(c) = (len >= 2).then(|| cave(at, len, taken)).flatten() {
        (Some(c), c)
    } else if super::spans::on() {
        return match prepare_span(at, &code[..n]) {
            Err(_) if int3_on() && int3_wanted(at) => prepare_int3(at, &old, &insn),
            r => r,
        };
    } else if int3_on() && int3_wanted(at) {
        return prepare_int3(at, &old, &insn);
    } else {
        return Err(Refusal::Room);
    };
    let size = stub(&old, &insn, 0, 0).map_or(256, |v| v.len());
    let place = room(from, size).ok_or(Refusal::Room)?;
    let code = stub(&old, &insn, place, at + len).ok_or(Refusal::Room)?;
    if i32::try_from(place as i64 - (from + 5) as i64).is_err() {
        return Err(Refusal::Room);
    }
    // SAFETY: room of ours for this stub, not yet reachable.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), place as *mut u8, code.len()) };
    Ok(Ready { place: None, at, len, old, stub: place, cave, span: false, int3: false })
}

/// The stub for the instruction at `at`, written, to be reached by an
/// `int3` ([`int3_on`]) in place of a jump.
fn prepare_int3(at: usize, old: &[u8; 16], insn: &Insn) -> Result<Ready, Refusal> {
    let size = stub(old, insn, 0, 0).ok_or(Refusal::Room)?.len();
    let place = room(at, size).ok_or(Refusal::Room)?;
    let code = stub(old, insn, place, at + insn.len).ok_or(Refusal::Room)?;
    if code.len() != size || i32::try_from(place as i64 - (at + insn.len) as i64).is_err() {
        return Err(Refusal::Room);
    }
    // SAFETY: room of ours for this stub, not yet reachable.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), place as *mut u8, code.len()) };
    // (A span refused on the way: the place is taken, nothing to keep.)
    SPAN_WHY.set(0);
    int3_handler();
    Ok(Ready { place: None, at, len: 1, old: *old, stub: place, cave: None, span: false, int3: true })
}

thread_local! {
    /// Why [`prepare_span`] last refused a span on this thread (for the place's record).
    static SPAN_WHY: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// A store too short for a jump, with no padding in reach: the span of it
/// and the instructions after it (`super::spans`), its stub written.
fn prepare_span(at: usize, code: &[u8]) -> Result<Ready, Refusal> {
    use super::spans::Why;
    let span = super::spans::find(at, code).map_err(|why| {
        SPAN_WHY.set(why as u8 + 1);
        count(
            match why {
                Why::Decode => SPAN_DECODE,
                Why::Inside => SPAN_INSIDE,
                Why::NoFunction => SPAN_NO_FUNCTION,
                Why::Indirect => SPAN_INDIRECT,
                Why::TooLong => SPAN_TOO_LONG,
                Why::Form => SPAN_FORM,
            },
            1,
        );
        Refusal::Room
    })?;
    let size = super::spans::stub(code, &span, at).ok_or(Refusal::Room)?.len();
    let place = room(at, size).ok_or(Refusal::Room)?;
    let stub = super::spans::stub(code, &span, place).ok_or(Refusal::Room)?;
    if stub.len() != size || i32::try_from(place as i64 - (at + 5) as i64).is_err() {
        return Err(Refusal::Room);
    }
    // SAFETY: room of ours for this stub, not yet reachable.
    unsafe { std::ptr::copy_nonoverlapping(stub.as_ptr(), place as *mut u8, stub.len()) };
    let mut old = [0u8; 16];
    old[..span.len].copy_from_slice(&code[..span.len]);
    Ok(Ready { place: None, at, len: span.len, old, stub: place, cave: None, span: true, int3: false })
}

/// Whether a place may be patched now: no thread's next instruction inside
/// the bytes that change (`rips`), and the bytes as they were decoded.
pub(crate) fn window_ok(at: usize, len: usize, cave: Option<usize>, rips: &[u64], old: &[u8], now: &[u8], cave_now: &[u8]) -> Result<(), Refusal> {
    let inside = |r: usize| (r > at && r < at + len) || cave.is_some_and(|c| r >= c && r < c + 5);
    if rips.iter().any(|&r| inside(r as usize)) {
        return Err(Refusal::Busy);
    }
    if old[..len] != now[..len] || (cave.is_some() && cave_now.iter().any(|&b| b != 0xcc)) {
        return Err(Refusal::Changed);
    }
    Ok(())
}

/// The jump's bytes at a place, and at its cave.
fn jumps(r: &Ready) -> ([u8; 16], Option<[u8; 5]>) {
    let mut at = [if r.span { 0xcc } else { 0x90 }; 16];
    if r.int3 {
        return ([0xcc; 16], None);
    }
    let rel32 = |from: usize| ((r.stub as i64 - (from + 5) as i64) as i32).to_le_bytes();
    match r.cave {
        Some(c) => {
            at[0] = 0xeb;
            at[1] = (c as i64 - (r.at + 2) as i64) as i8 as u8;
            let mut j = [0xe9, 0, 0, 0, 0];
            j[1..].copy_from_slice(&rel32(c));
            (at, Some(j))
        }
        None => {
            at[0] = 0xe9;
            at[1..5].copy_from_slice(&rel32(r.at));
            (at, None)
        }
    }
}

/// The places patched, with every other thread of the process suspended
/// while their bytes change.
fn apply(ready: &[Ready]) -> Vec<Result<(), Refusal>> {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, CONTEXT_CONTROL_AMD64, FlushInstructionCache, GetThreadContext};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
        THREAD_SUSPEND_RESUME,
    };
    #[repr(C, align(16))]
    struct Aligned(CONTEXT);

    let mut out = vec![Err(Refusal::Changed); ready.len()];
    // Writable first (each range, the cave after its place; put back in the
    // other order).
    let mut kept: Vec<(usize, usize, u32)> = Vec::with_capacity(ready.len() * 2);
    for r in ready {
        for (at, len) in std::iter::once((r.at, r.len)).chain(r.cave.map(|c| (c, 5))) {
            let mut was = 0;
            // SAFETY: the title's code (or its padding), made writable a moment.
            if unsafe { VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut was) } != 0 {
                kept.push((at, len, was));
            }
        }
    }
    // The threads, opened before any is suspended.
    let mut threads: Vec<HANDLE> = Vec::new();
    // SAFETY: a snapshot of the system's threads, walked and closed.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap != INVALID_HANDLE_VALUE {
            let (me, us) = (GetCurrentThreadId(), GetCurrentProcessId());
            let mut e: THREADENTRY32 = std::mem::zeroed();
            e.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut more = Thread32First(snap, &mut e) != 0;
            while more {
                if e.th32OwnerProcessID == us && e.th32ThreadID != me {
                    let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, e.th32ThreadID);
                    if !h.is_null() {
                        threads.push(h);
                    }
                }
                more = Thread32Next(snap, &mut e) != 0;
            }
            CloseHandle(snap);
        }
    }
    let mut suspended: Vec<HANDLE> = Vec::with_capacity(threads.len());
    let mut rips: Vec<u64> = Vec::with_capacity(threads.len());
    let mut context = Box::new(Aligned(
        // SAFETY: all zero is a valid context.
        unsafe { std::mem::zeroed() },
    ));
    let mut now = [0u8; 16];
    let mut cave_now = [0u8; 5];
    // Nothing from here to the resume allocates or takes a lock: a suspended
    // thread may hold the heap's.
    // SAFETY: threads of our own process, each resumed below; the bytes
    // written are the title's code made writable above, at instructions no
    // thread is inside.
    unsafe {
        for &h in &threads {
            if SuspendThread(h) != u32::MAX {
                suspended.push(h);
            }
        }
        for &h in &suspended {
            context.0.ContextFlags = CONTEXT_CONTROL_AMD64;
            if GetThreadContext(h, &mut context.0) != 0 {
                rips.push(context.0.Rip);
            }
        }
        for (r, out) in ready.iter().zip(out.iter_mut()) {
            std::ptr::copy_nonoverlapping(r.at as *const u8, now.as_mut_ptr(), r.len);
            if let Some(c) = r.cave {
                std::ptr::copy_nonoverlapping(c as *const u8, cave_now.as_mut_ptr(), 5);
            }
            *out = window_ok(r.at, r.len, r.cave, &rips, &r.old, &now, &cave_now);
            if r.span && *out == Err(Refusal::Changed) {
                CHANGED_SPAN.store(r.at, Relaxed);
                // (No allocation here: the bytes are kept, logged after the resume.)
                CHANGED_BYTES[0].store(u64::from_le_bytes(r.old[..8].try_into().unwrap()), Relaxed);
                CHANGED_BYTES[1].store(u64::from_le_bytes(now[..8].try_into().unwrap()), Relaxed);
            }
            if out.is_err() {
                continue;
            }
            let (at, cave) = jumps(r);
            if let (Some(c), Some(j)) = (r.cave, cave) {
                std::ptr::copy_nonoverlapping(j.as_ptr(), c as *mut u8, 5);
            }
            std::ptr::copy_nonoverlapping(at.as_ptr(), r.at as *mut u8, r.len);
        }
        for &h in &suspended {
            ResumeThread(h);
        }
        for h in threads {
            CloseHandle(h);
        }
        for r in ready {
            FlushInstructionCache(GetCurrentProcess(), r.at as *const _, r.len);
            if let Some(c) = r.cave {
                FlushInstructionCache(GetCurrentProcess(), c as *const _, 5);
            }
        }
        for &(at, len, was) in kept.iter().rev() {
            let mut now = 0;
            VirtualProtect(at as *const _, len, was, &mut now);
        }
    }
    if CHANGED_SPAN.swap(0, Relaxed) != 0 {
        tracing::info!(
            old = format_args!("{:016x}", CHANGED_BYTES[0].load(Relaxed).swap_bytes()),
            now = format_args!("{:016x}", CHANGED_BYTES[1].load(Relaxed).swap_bytes()),
            ready = ready.len(),
            "arena hooks: a span's bytes changed between its look and its patch"
        );
    }
    out
}

static CHANGED_SPAN: AtomicUsize = AtomicUsize::new(0);
static CHANGED_BYTES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The queued places patched where they can be.
fn patch_queued() {
    super::sitecache::take_new();
    if QUEUED_NOW.swap(0, AcqRel) == 0 {
        return;
    }
    let began = std::time::Instant::now();
    let mut ready: Vec<Ready> = Vec::new();
    let mut taken: Vec<usize> = Vec::new();
    for p in &PLACE {
        if p.state.load(Acquire) != QUEUE {
            continue;
        }
        match prepare(p.at.load(Relaxed), &taken) {
            Ok(mut r) => {
                taken.extend(r.cave);
                r.place = Some(p);
                // Before the byte is written: a thread may take it at once.
                if r.int3 {
                    p.int3.store(r.stub, Release);
                }
                ready.push(r);
            }
            Err(why) => {
                p.why.store(why as u8 + 1, Relaxed);
                p.span_why.store(SPAN_WHY.take(), Relaxed);
                p.state.store(REFUSED, Release);
                count(if why == Refusal::Room { REFUSED_ROOM } else { REFUSED_FORM }, 1);
            }
        }
    }
    if ready.is_empty() {
        return;
    }
    let done = apply(&ready);
    let mut kept = Vec::new();
    for (r, done) in ready.iter().zip(done) {
        let Some(p) = r.place else {
            continue;
        };
        // Not written: no thread can take an int3 there.
        if r.int3 && done.is_err() {
            p.int3.store(0, Release);
        }
        match done {
            Ok(()) => {
                p.state.store(DONE, Release);
                kept.push((r.at, r.old[..r.len].to_vec()));
                count(PATCHED, 1);
                if r.int3 {
                    count(INT3_PLACES, 1);
                    INT3_ALL.fetch_add(1, Relaxed);
                }
                PATCHED_ALL.fetch_add(1, Relaxed);
                if r.span {
                    count(SPAN_PATCHED, 1);
                    SPANS_ALL.fetch_add(1, Relaxed);
                }
            }
            Err(Refusal::Busy) if p.tries.fetch_add(1, Relaxed) < TRIES => {
                count(RETRIED, 1);
                QUEUED_NOW.fetch_add(1, Relaxed);
            }
            Err(why) => {
                p.why.store(why as u8 + 1, Relaxed);
                p.state.store(REFUSED, Release);
                count(REFUSED_CHANGED, 1);
            }
        }
    }
    super::sitecache::patched(&kept);
    count(PATCH_US, began.elapsed().as_micros() as u64);
}

// ---------------------------------------------------------------------------
// Consume.

/// The runs of set bits of `lines`, as `[first, last)` line numbers.
pub(crate) fn runs(lines: &[u64; WORDS]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (w, &word) in lines.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let lo = bits.trailing_zeros() as usize;
            let ones = (!(bits >> lo)).trailing_zeros() as usize;
            let (a, b) = (w * 64 + lo, w * 64 + lo + ones);
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
            bits = if lo + ones >= 64 { 0 } else { bits & !(((1u64 << ones) - 1) << lo) };
        }
    }
    out
}

/// Whether the hooks' lines are told on the `victory-wide` helpers too
/// (`VICTORY_ARENA_HOOK_WIDE=1`, off by default): the sweep is on the
/// submitting thread, which the frame waits for.
fn wide_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_HOOK_WIDE"))
}

/// At a submission, before the arena's sweep (`crate::arena::mirror`'s
/// `sweep`): queued places patched, and the lines the stubs noted told.
pub(crate) fn sweep() {
    if !active() {
        return;
    }
    if on() {
        patch_queued();
    }
    super::int3probe::tick();
    super::pagecensus::note_hot();
    let Some(t) = tables() else {
        return;
    };
    // `VICTORY_ARENA_SYNC_SKIP`: nothing told (lines kept from slots given
    // away are dropped; the slots' own stay set).
    if super::sync_skipped() {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).clear();
        return;
    }
    let began = std::time::Instant::now();
    let (mut lines, mut bytes) = (0u64, 0u64);
    let (mut tell_ns, mut views_ns) = (0u64, 0u64);
    let mut tell = |views: &[usize], taken: &[u64; WORDS]| {
        let at = std::time::Instant::now();
        lines += taken.iter().map(|w| u64::from(w.count_ones())).sum::<u64>();
        bytes += crate::watch::hooked_lines(views, taken);
        tell_ns += at.elapsed().as_nanos() as u64;
    };
    let pending = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    if wide_on() && !direct_on() {
        // The slots' lines taken here, then told on the helpers too: each
        // block's telling is apart from the others' (the arena's notices are
        // made from any thread, the title's writers' included).
        let mut work: Vec<(Option<&[usize]>, usize, [u64; WORDS])> =
            pending.iter().map(|(views, taken)| (Some(&views[..]), 0, *taken)).collect();
        for slot in &t.slots[1..USED.load(Acquire) as usize] {
            if slot.lines.iter().all(|w| w.load(Relaxed) == 0) {
                continue;
            }
            work.push((None, slot.block.load(Relaxed), take_lines(slot)));
        }
        let sums: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        crate::shadow::wide_each_scoped(work.len(), 8, &|lo, hi| {
            let (mut n, mut b, mut tn, mut vn) = (0u64, 0u64, 0u64, 0u64);
            crate::arena::owner_later(|| for (views, block, taken) in &work[lo..hi] {
                let at = std::time::Instant::now();
                let found;
                let views = match views {
                    Some(v) => *v,
                    None => {
                        found = crate::inplace::pages_of(block * BLOCK);
                        vn += at.elapsed().as_nanos() as u64;
                        &found[..]
                    }
                };
                if views.is_empty() {
                    continue;
                }
                let at = std::time::Instant::now();
                n += taken.iter().map(|w| u64::from(w.count_ones())).sum::<u64>();
                b += crate::watch::hooked_lines(views, taken);
                tn += at.elapsed().as_nanos() as u64;
            });
            for (sum, v) in sums.iter().zip([n, b, tn, vn]) {
                sum.fetch_add(v, Relaxed);
            }
        });
        count(LINES, sums[0].load(Relaxed));
        count(BYTES, sums[1].load(Relaxed));
        count(SWEEP_US, began.elapsed().as_micros() as u64);
        count(SWEEP_TELL_US, sums[2].load(Relaxed) / 1000);
        count(SWEEP_VIEWS_US, sums[3].load(Relaxed) / 1000);
        count(SWEEPS, 1);
        return;
    }
    for (views, taken) in &pending {
        tell(views, taken);
    }
    let direct = direct_on();
    for (i, slot) in t.slots[..USED.load(Acquire) as usize].iter().enumerate().skip(1) {
        if slot.lines.iter().all(|w| w.load(Relaxed) == 0) {
            continue;
        }
        // (Its home given before its lines are taken: a store after that
        // puts its bytes there itself, one before is among the lines.)
        let had_home = direct && home_for(t, i);
        let taken = take_lines(slot);
        let at = std::time::Instant::now();
        let views = crate::inplace::pages_of(slot.block.load(Relaxed) * BLOCK);
        views_ns += at.elapsed().as_nanos() as u64;
        if !views.is_empty() {
            if had_home {
                count(DIRECT_SLOTS, 1);
                crate::arena::homes_had_it(|| tell(&views, &taken));
            } else {
                tell(&views, &taken);
            }
        }
    }
    count(LINES, lines);
    count(BYTES, bytes);
    count(SWEEP_US, began.elapsed().as_micros() as u64);
    count(SWEEP_TELL_US, tell_ns / 1000);
    count(SWEEP_VIEWS_US, views_ns / 1000);
    count(SWEEPS, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The registers a run starts and ends with (`rsp` included), the flags,
    /// and two vector registers.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct State {
        gpr: [u64; 16],
        flags: u64,
        xmm1: [u8; 16],
        xmm9: [u8; 16],
    }

    /// 128 KiB shown twice: the "title's" view and ours.
    struct Mem {
        title: usize,
        ours: usize,
    }

    const MEM: usize = 2 * BLOCK;

    fn mem() -> Mem {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE};
        // SAFETY: a new section of our own, shown twice; never unmapped.
        unsafe {
            let h = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, MEM as u32, std::ptr::null());
            assert!(!h.is_null());
            let title = MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, MEM).Value as usize;
            let ours = MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, MEM).Value as usize;
            assert!(title != 0 && ours != 0);
            Mem { title, ours }
        }
    }

    fn exec_page() -> usize {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        // SAFETY: new memory of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), REGION, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as usize;
        assert!(at != 0);
        at
    }

    const STUB_AT: usize = 0x800;
    const DATA_AT: usize = 0xf00;
    const ORDER: [u8; 14] = [0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    /// A function at `page` that loads `State` (its `rsp` too), runs `body`
    /// (the instruction, or a jump to the stub at `STUB_AT` if `None`), and
    /// stores the state back. Returns where the body goes on.
    fn runner(page: usize, body: Option<&[u8]>) -> usize {
        let data = (page + DATA_AT) as u64;
        let mut v: Vec<u8> = vec![0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57];
        v.extend([0x48, 0x83, 0xec, 0x18, 0xf3, 0x44, 0x0f, 0x7f, 0x0c, 0x24]);
        v.extend([0x48, 0xb8]);
        v.extend(data.to_le_bytes());
        v.extend([0x48, 0x89, 0x08, 0x48, 0x89, 0x60, 0x08]);
        let d32 = |v: &mut Vec<u8>, d: u32| v.extend(d.to_le_bytes());
        v.extend([0x48, 0x8b, 0xa1]);
        d32(&mut v, 32);
        v.extend([0xff, 0xb1]);
        d32(&mut v, 128);
        v.push(0x9d);
        v.extend([0xf3, 0x0f, 0x6f, 0x89]);
        d32(&mut v, 136);
        v.extend([0xf3, 0x44, 0x0f, 0x6f, 0x89]);
        d32(&mut v, 152);
        for n in ORDER {
            v.extend([0x48 | (n >> 3) << 2, 0x8b, 0x80 | (n & 7) << 3 | 1]);
            d32(&mut v, u32::from(n) * 8);
        }
        v.extend([0x48, 0x8b, 0x89]);
        d32(&mut v, 8);
        match body {
            Some(b) => v.extend(b),
            None => {
                let from = page + v.len() + 5;
                v.push(0xe9);
                v.extend(((page + STUB_AT) as i64 - from as i64).to_le_bytes()[..4].iter());
            }
        }
        let after = page + v.len();
        v.push(0x51);
        v.extend([0x48, 0xb9]);
        v.extend(data.to_le_bytes());
        v.extend([0x48, 0x8b, 0x09]);
        for n in ORDER {
            v.extend([0x48 | (n >> 3) << 2, 0x89, 0x80 | (n & 7) << 3 | 1]);
            d32(&mut v, u32::from(n) * 8);
        }
        v.extend([0x58, 0x48, 0x89, 0x81]);
        d32(&mut v, 8);
        v.extend([0x48, 0x89, 0xa1]);
        d32(&mut v, 32);
        v.extend([0x9c, 0x58, 0x48, 0x89, 0x81]);
        d32(&mut v, 128);
        v.extend([0x48, 0xb8]);
        v.extend(data.to_le_bytes());
        v.extend([0x48, 0x8b, 0x60, 0x08]);
        v.extend([0xf3, 0x44, 0x0f, 0x6f, 0x0c, 0x24, 0x48, 0x83, 0xc4, 0x18]);
        v.extend([0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5d, 0x5b, 0xc3]);
        assert!(v.len() < STUB_AT);
        // SAFETY: our own executable page.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), page as *mut u8, v.len()) };
        after
    }

    fn call(page: usize, state: &mut State) {
        // SAFETY: the runner written above, which keeps the ABI's registers.
        let f: extern "win64" fn(*mut State) = unsafe { std::mem::transmute(page) };
        f(state);
    }

    fn fill_pattern(m: &Mem) {
        for i in 0..MEM {
            // SAFETY: our own view.
            unsafe { *((m.title + i) as *mut u8) = (i * 7 + 3) as u8 };
        }
    }

    fn snapshot(m: &Mem) -> Vec<u8> {
        // SAFETY: our own view.
        unsafe { std::slice::from_raw_parts(m.title as *const u8, MEM) }.to_vec()
    }

    /// The run's memory with what the stack under `rsp` was used for left out.
    fn same_memory(a: &[u8], b: &[u8], m: &Mem, rsp: u64, name: &str) {
        let hole = (rsp as usize - m.title - 64)..(rsp as usize - m.title);
        for i in 0..MEM {
            if !hole.contains(&i) {
                assert_eq!(a[i], b[i], "{name}: byte {i:#x} of memory differs");
            }
        }
    }

    fn set_delta(m: &Mem, delta: bool) {
        for k in 0..2 {
            let slot = slot_for(m.title / BLOCK + k).unwrap();
            slot.delta.store(if delta { m.ours.wrapping_sub(m.title) } else { 0 }, Release);
            let _ = take_lines(slot);
        }
    }

    fn lines_of(m: &Mem) -> Vec<usize> {
        let mut out = Vec::new();
        for k in 0..2 {
            let slot = slot_of(m.title / BLOCK + k).unwrap();
            for (a, b) in runs(&take_lines(slot)) {
                out.extend((a..b).map(|l| k * BLOCK + l * 64));
            }
        }
        out
    }

    /// `code` run as it is and through its stub (beside, and with no delta):
    /// registers, flags and memory the same each way; the lines noted those
    /// of `[stored, stored + size)` (offsets in the memory), none if `None`.
    fn check(name: &str, code: &[u8], setup: impl Fn(&mut State, &Mem), flags: &[u64], stored: Option<usize>) {
        let m = mem();
        let page = exec_page();
        let insn = parse(code).unwrap_or_else(|e| panic!("{name}: refused {e:?}"));
        assert_eq!(insn.len, code.len(), "{name}: length");
        for &f in flags {
            let mut start = State { gpr: [0; 16], flags: 0x202 | f, xmm1: [0; 16], xmm9: [0; 16] };
            for (i, g) in start.gpr.iter_mut().enumerate() {
                *g = 0x1111_1111_1111_1111u64.wrapping_mul(i as u64 + 1) ^ 0x0102_0304_0506_0708;
            }
            start.gpr[4] = (m.title + MEM - 0x1000) as u64;
            start.xmm1 = std::array::from_fn(|i| (i * 13 + 1) as u8);
            start.xmm9 = std::array::from_fn(|i| (i * 29 + 5) as u8);
            setup(&mut start, &m);

            fill_pattern(&m);
            runner(page, Some(code));
            let mut plain = start;
            call(page, &mut plain);
            let plain_mem = snapshot(&m);

            for delta in [true, false] {
                fill_pattern(&m);
                set_delta(&m, delta);
                let after = runner(page, None);
                let s = stub(code, &insn, page + STUB_AT, after).unwrap();
                // SAFETY: our own page.
                unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), (page + STUB_AT) as *mut u8, s.len()) };
                let mut hooked = start;
                call(page, &mut hooked);
                let tag = format!("{name} (flags {f:#x}, beside {delta})");
                assert_eq!(plain, hooked, "{tag}: registers or flags differ");
                same_memory(&plain_mem, &snapshot(&m), &m, start.gpr[4], &tag);
                let lines = lines_of(&m);
                match stored.filter(|_| delta) {
                    Some(at) => {
                        let want: Vec<usize> = ((at / 64 * 64)..at + insn.size).step_by(64).collect();
                        assert_eq!(lines, want, "{tag}: lines noted");
                    }
                    None => assert!(lines.is_empty(), "{tag}: lines noted {lines:?}"),
                }
            }
        }
    }

    const RBX_AT: usize = 0x4000;
    fn rbx(s: &mut State, m: &Mem) {
        s.gpr[3] = (m.title + RBX_AT) as u64;
    }

    const ARITH: &[u64] = &[0, 1, 0x8d5];

    #[test]
    fn moves_from_registers() {
        check("mov [rbx+0x100], rax", &[0x48, 0x89, 0x83, 0, 1, 0, 0], rbx, &[0], Some(RBX_AT + 0x100));
        check("mov [rcx], edx", &[0x89, 0x11], |s, m| s.gpr[1] = (m.title + 0x204) as u64, &[0], Some(0x204));
        check("mov [rbx+0x3e], dx", &[0x66, 0x89, 0x53, 0x3e], rbx, &[0], Some(RBX_AT + 0x3e));
        check("mov [rbx+5], ah", &[0x88, 0x63, 0x05], rbx, &[0], Some(RBX_AT + 5));
        check("mov [rbx+7], sil", &[0x40, 0x88, 0x73, 0x07], rbx, &[0], Some(RBX_AT + 7));
        check(
            "mov [rbx+rcx*4+8], r8",
            &[0x4c, 0x89, 0x44, 0x8b, 0x08],
            |s, m| {
                rbx(s, m);
                s.gpr[1] = 3;
            },
            &[0],
            Some(RBX_AT + 20),
        );
        check("mov [r12], rax", &[0x49, 0x89, 0x04, 0x24], |s, m| s.gpr[12] = (m.title + 0x5000) as u64, &[0], Some(0x5000));
        check("mov [r13+0], rax", &[0x49, 0x89, 0x45, 0x00], |s, m| s.gpr[13] = (m.title + 0x5100) as u64, &[0], Some(0x5100));
        // A store over two 64-byte lines.
        check("mov [rbx+0x3c], rdx", &[0x48, 0x89, 0x53, 0x3c], rbx, &[0], Some(RBX_AT + 0x3c));
    }

    #[test]
    fn moves_on_the_stack() {
        let rsp = MEM - 0x1000;
        check("mov [rsp+0x10], dx", &[0x66, 0x89, 0x54, 0x24, 0x10], |_, _| {}, &[0], Some(rsp + 0x10));
        check("mov [rsp], rax", &[0x48, 0x89, 0x04, 0x24], |_, _| {}, &[0], Some(rsp));
        check("mov [rsp+rcx*8+0x40], rdi", &[0x48, 0x89, 0x7c, 0xcc, 0x40], |s, _| s.gpr[1] = 2, &[0], Some(rsp + 0x50));
    }

    #[test]
    fn moves_of_constants() {
        check("mov byte [rbx+9], 0x7f", &[0xc6, 0x43, 0x09, 0x7f], rbx, &[0], Some(RBX_AT + 9));
        check("mov word [rbx+0xa], 0x1234", &[0x66, 0xc7, 0x43, 0x0a, 0x34, 0x12], rbx, &[0], Some(RBX_AT + 0xa));
        check("mov dword [rbx+0xc], imm", &[0xc7, 0x43, 0x0c, 0x78, 0x56, 0x34, 0x12], rbx, &[0], Some(RBX_AT + 0xc));
        check("mov qword [rbx+0x10], -16", &[0x48, 0xc7, 0x43, 0x10, 0xf0, 0xff, 0xff, 0xff], rbx, &[0], Some(RBX_AT + 0x10));
    }

    #[test]
    fn arithmetic_with_registers() {
        check("add [rbx+0x18], rax", &[0x48, 0x01, 0x43, 0x18], rbx, ARITH, Some(RBX_AT + 0x18));
        check("lock add [rbx+0x18], rax", &[0xf0, 0x48, 0x01, 0x43, 0x18], rbx, ARITH, Some(RBX_AT + 0x18));
        check("sub [rbx+0x1c], edx", &[0x29, 0x53, 0x1c], rbx, ARITH, Some(RBX_AT + 0x1c));
        check("and [rbx+0x1d], cl", &[0x20, 0x4b, 0x1d], rbx, ARITH, Some(RBX_AT + 0x1d));
        check("or [rbx+0x20], edx", &[0x09, 0x53, 0x20], rbx, ARITH, Some(RBX_AT + 0x20));
        check("xor [rbx+0x28], rdx", &[0x48, 0x31, 0x53, 0x28], rbx, ARITH, Some(RBX_AT + 0x28));
        check("lock sub [rbx+0x2a], cx", &[0xf0, 0x66, 0x29, 0x4b, 0x2a], rbx, ARITH, Some(RBX_AT + 0x2a));
    }

    #[test]
    fn arithmetic_with_constants() {
        check("add dword [rbx+0x30], 5", &[0x83, 0x43, 0x30, 0x05], rbx, ARITH, Some(RBX_AT + 0x30));
        check("sub byte [rbx+0x31], 0x7f", &[0x80, 0x6b, 0x31, 0x7f], rbx, ARITH, Some(RBX_AT + 0x31));
        check("and qword [rbx+0x38], imm", &[0x48, 0x81, 0x63, 0x38, 0x0f, 0xf0, 0xff, 0xff], rbx, ARITH, Some(RBX_AT + 0x38));
        check("or word [rbx+0x40], -128", &[0x66, 0x83, 0x4b, 0x40, 0x80], rbx, ARITH, Some(RBX_AT + 0x40));
        check("or word [rbx+0x42], 0x1234", &[0x66, 0x81, 0x4b, 0x42, 0x34, 0x12], rbx, ARITH, Some(RBX_AT + 0x42));
        check("lock xor dword [rbx+0x44], 1", &[0xf0, 0x83, 0x73, 0x44, 0x01], rbx, ARITH, Some(RBX_AT + 0x44));
    }

    #[test]
    fn increments_keep_carry() {
        check("inc dword [rbx+0x48]", &[0xff, 0x43, 0x48], rbx, ARITH, Some(RBX_AT + 0x48));
        check("lock dec dword [rbx+0x4c]", &[0xf0, 0xff, 0x4b, 0x4c], rbx, ARITH, Some(RBX_AT + 0x4c));
        check("inc byte [rbx+0x50]", &[0xfe, 0x43, 0x50], rbx, ARITH, Some(RBX_AT + 0x50));
        check("dec qword [rbx+0x58]", &[0x48, 0xff, 0x4b, 0x58], rbx, ARITH, Some(RBX_AT + 0x58));
        check("lock inc qword [r14]", &[0xf0, 0x49, 0xff, 0x06], |s, m| s.gpr[14] = (m.title + 0x6008) as u64, ARITH, Some(0x6008));
    }

    #[test]
    fn exchanges_and_adds() {
        check("lock xadd [rbx+0x60], eax", &[0xf0, 0x0f, 0xc1, 0x43, 0x60], rbx, ARITH, Some(RBX_AT + 0x60));
        check("lock xadd [rbx+0x68], rdx", &[0xf0, 0x48, 0x0f, 0xc1, 0x53, 0x68], rbx, ARITH, Some(RBX_AT + 0x68));
        check("xadd [rbx+0x70], cl", &[0x0f, 0xc0, 0x4b, 0x70], rbx, ARITH, Some(RBX_AT + 0x70));
        check("lock xadd [rax+8], r9", &[0xf0, 0x4c, 0x0f, 0xc1, 0x48, 0x08], |s, m| s.gpr[0] = (m.title + 0x7000) as u64, ARITH, Some(0x7008));
    }

    #[test]
    fn vector_stores() {
        let base = |s: &mut State, m: &Mem| s.gpr[3] = (m.title + 0x8000) as u64;
        check("movups [rbx+0x200], xmm1", &[0x0f, 0x11, 0x8b, 0, 2, 0, 0], base, &[0], Some(0x8200));
        check("movdqa [rbx+0x10], xmm1", &[0x66, 0x0f, 0x7f, 0x4b, 0x10], base, &[0], Some(0x8010));
        check("movdqu [rbx+0x21], xmm1", &[0xf3, 0x0f, 0x7f, 0x4b, 0x21], base, &[0], Some(0x8021));
        check("movaps [rbx+0x30], xmm1", &[0x0f, 0x29, 0x4b, 0x30], base, &[0], Some(0x8030));
        check("movntdq [rbx+0x40], xmm1", &[0x66, 0x0f, 0xe7, 0x4b, 0x40], base, &[0], Some(0x8040));
        check("movdqu [rbx+0x7f], xmm9", &[0xf3, 0x44, 0x0f, 0x7f, 0x4b, 0x7f], base, &[0], Some(0x807f));
        check("vmovups [rbx+0x51], xmm1", &[0xc5, 0xf8, 0x11, 0x4b, 0x51], base, &[0], Some(0x8051));
        check("vmovdqa [rbx+0x60], xmm9", &[0xc5, 0x79, 0x7f, 0x4b, 0x60], base, &[0], Some(0x8060));
        check(
            "vmovdqu [r9+rax*2+7], xmm9",
            &[0xc4, 0x41, 0x7a, 0x7f, 0x4c, 0x41, 0x07],
            |s, m| {
                s.gpr[9] = (m.title + 0x8800) as u64;
                s.gpr[0] = 4;
            },
            &[0],
            Some(0x880f),
        );
    }

    /// Stubs made with [`direct_on`] (`VICTORY_ARENA_HOOK_DIRECT`).
    pub(super) static DIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    #[test]
    fn direct_puts_the_bytes_into_the_home() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        DIRECT.store(true, Relaxed);
        // With no home: as before (registers, flags, memory, lines).
        check("mov [rbx+0x100], rax (direct, no home)", &[0x48, 0x89, 0x83, 0, 1, 0, 0], rbx, &[0], Some(RBX_AT + 0x100));
        check("lock xadd [rbx+0x60], eax (direct, no home)", &[0xf0, 0x0f, 0xc1, 0x43, 0x60], rbx, ARITH, Some(RBX_AT + 0x60));
        let cases: &[(&str, &[u8], usize, usize)] = &[
            ("mov [rbx+0x100], rax", &[0x48, 0x89, 0x83, 0, 1, 0, 0], RBX_AT + 0x100, 8),
            ("mov [rbx+0x3e], dx", &[0x66, 0x89, 0x53, 0x3e], RBX_AT + 0x3e, 2),
            ("mov [rbx+7], sil", &[0x40, 0x88, 0x73, 0x07], RBX_AT + 7, 1),
            ("mov [rbx+5], ah", &[0x88, 0x63, 0x05], RBX_AT + 5, 1),
            ("add [rbx+0x40], ecx", &[0x01, 0x4b, 0x40], RBX_AT + 0x40, 4),
            ("lock xadd [rbx+0x68], rdx", &[0xf0, 0x48, 0x0f, 0xc1, 0x53, 0x68], RBX_AT + 0x68, 8),
            ("movdqu [rbx+0x21], xmm1", &[0xf3, 0x0f, 0x7f, 0x4b, 0x21], RBX_AT + 0x21, 16),
            ("movdqu [rbx+0x7f], xmm9", &[0xf3, 0x44, 0x0f, 0x7f, 0x4b, 0x7f], RBX_AT + 0x7f, 16),
        ];
        for &(name, code, at, size) in cases {
            let m = mem();
            let page = exec_page();
            // SAFETY: new memory of our own, standing for the page's home.
            let home = unsafe { VirtualAlloc(std::ptr::null(), MEM, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_ne!(home, 0);
            let insn = parse(code).unwrap();
            let mut start = State { gpr: [0; 16], flags: 0x202, xmm1: [0; 16], xmm9: [0; 16] };
            for (i, g) in start.gpr.iter_mut().enumerate() {
                *g = 0x1111_1111_1111_1111u64.wrapping_mul(i as u64 + 1) ^ 0x0102_0304_0506_0708;
            }
            start.gpr[4] = (m.title + MEM - 0x1000) as u64;
            start.xmm1 = std::array::from_fn(|i| (i * 13 + 1) as u8);
            start.xmm9 = std::array::from_fn(|i| (i * 29 + 5) as u8);
            rbx(&mut start, &m);
            fill_pattern(&m);
            set_delta(&m, true);
            for k in 0..2 {
                slot_of(m.title / BLOCK + k).unwrap().home.store(home.wrapping_sub(m.ours), Release);
            }
            let after = runner(page, None);
            let s = stub(code, &insn, page + STUB_AT, after).unwrap();
            // SAFETY: our own page.
            unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), (page + STUB_AT) as *mut u8, s.len()) };
            let mut hooked = start;
            call(page, &mut hooked);
            let title = snapshot(&m);
            // SAFETY: our own memory, MEM bytes.
            let homed = unsafe { std::slice::from_raw_parts(home as *const u8, MEM) };
            assert_eq!(&homed[at..at + size], &title[at..at + size], "{name}: the home holds the bytes stored");
            assert!(homed[..at].iter().chain(&homed[at + size..]).all(|&b| b == 0), "{name}: nothing else put into the home");
            for k in 0..2 {
                slot_of(m.title / BLOCK + k).unwrap().home.store(0, Release);
            }
        }
    }

    #[test]
    fn stores_elsewhere_go_as_they_were() {
        // Over the end of a block: the instruction as it was.
        check("mov [rbx+0xfffc], rax (two blocks)", &[0x48, 0x89, 0x83, 0xfc, 0xff, 0, 0], |s, m| s.gpr[3] = m.title as u64, &[0], None);
        // Memory with no slot.
        let other = Box::leak(vec![0u8; 256].into_boxed_slice()).as_ptr() as u64;
        check("mov [rbx+8], rax (no slot)", &[0x48, 0x89, 0x43, 0x08], move |s, _| s.gpr[3] = other, &[0], None);
    }

    #[test]
    fn forms_left_to_the_guards() {
        let refused = |code: &[u8]| parse(code).err();
        assert_eq!(refused(&[0x48, 0x89, 0x05, 0, 0, 0, 0]), Some(Refusal::RipRelative));
        assert_eq!(refused(&[0xf3, 0x48, 0xab]), Some(Refusal::String));
        assert_eq!(refused(&[0xf3, 0xa4]), Some(Refusal::String));
        assert_eq!(refused(&[0x62, 0xf1, 0x7c, 0x48, 0x11, 0x03]), Some(Refusal::Evex));
        assert_eq!(refused(&[0xc5, 0xfc, 0x11, 0x03]), Some(Refusal::Wide));
        assert_eq!(refused(&[0x40, 0x88, 0x23]), Some(Refusal::StackRegister));
        assert_eq!(refused(&[0x48, 0x89, 0x23]), Some(Refusal::StackRegister));
        assert_eq!(refused(&[0x48, 0x89, 0xd8]), Some(Refusal::Form));
        assert_eq!(refused(&[0x48, 0x0f, 0xb1, 0x0b]), Some(Refusal::Form));
        assert_eq!(refused(&[0x48, 0x87, 0x0b]), Some(Refusal::Form));
        assert_eq!(refused(&[0x65, 0x48, 0x89, 0x03]), Some(Refusal::Form));
        assert_eq!(refused(&[0x48, 0x8b, 0x03]), Some(Refusal::Form));
        assert_eq!(refused(&[0xf2, 0x0f, 0x11, 0x03]), Some(Refusal::Form));
        assert_eq!(refused(&[0x83, 0x7b, 0x08, 0x01]), Some(Refusal::Form), "cmp stores nothing");
        // `mov [rbx], ah` names rax, not the stack pointer.
        assert_eq!(parse(&[0x88, 0x23]).map(|i| i.reg), Ok(Some(0)));
    }

    #[test]
    fn the_window_is_checked() {
        let old = [0x48, 0x89, 0x83, 0, 1, 0, 0];
        let at = 0x1000;
        assert_eq!(window_ok(at, 7, None, &[0x2000, at as u64], &old, &old, &[]), Ok(()));
        assert_eq!(window_ok(at, 7, None, &[at as u64 + 3], &old, &old, &[]), Err(Refusal::Busy));
        let mut changed = old;
        changed[3] = 2;
        assert_eq!(window_ok(at, 7, None, &[], &old, &changed, &[]), Err(Refusal::Changed));
        // A cave: no thread there, all `int3`.
        assert_eq!(window_ok(at, 2, Some(0x1040), &[0x1042], &old, &old, &[0xcc; 5]), Err(Refusal::Busy));
        assert_eq!(window_ok(at, 2, Some(0x1040), &[], &old, &old, &[0xcc, 0xcc, 0x90, 0xcc, 0xcc]), Err(Refusal::Changed));
        assert_eq!(window_ok(at, 2, Some(0x1040), &[0x1045], &old, &old, &[0xcc; 5]), Ok(()));
    }

    #[test]
    fn runs_of_lines() {
        let mut lines = [0u64; WORDS];
        lines[0] = 0b1110_0001;
        lines[0] |= 1 << 63;
        lines[1] = 0b11;
        lines[15] = u64::MAX;
        assert_eq!(runs(&lines), vec![(0, 1), (5, 8), (63, 66), (960, 1024)]);
    }

    /// Live: a function's store patched while it is not running, then called;
    /// its bytes reach the memory through our view and its lines are noted.
    #[test]
    fn patched_live() {
        let m = mem();
        let page = exec_page();
        // mov [rcx+0x100], rdx; ret
        let long: &[u8] = &[0x48, 0x89, 0x91, 0x00, 0x01, 0x00, 0x00, 0xc3];
        // mov [rcx], edx; ret; padding
        let short: &[u8] = &[0x89, 0x11, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc];
        let (f1, f2) = (page + 0x100, page + 0x200);
        // SAFETY: our own page.
        unsafe {
            std::ptr::copy_nonoverlapping(long.as_ptr(), f1 as *mut u8, long.len());
            std::ptr::copy_nonoverlapping(short.as_ptr(), f2 as *mut u8, short.len());
        }
        set_delta(&m, true);
        let r1 = prepare(f1, &[]).unwrap();
        let r2 = prepare(f2, &[]).unwrap();
        assert!(r1.cave.is_none() && r2.cave.is_some());
        assert_eq!(apply(&[r1, r2]), vec![Ok(()), Ok(())]);
        // SAFETY: the functions above.
        let g1 = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize, u64)>(f1) };
        // SAFETY: as above.
        let g2 = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize, u32)>(f2) };
        g1(m.title + 0x40, 0x1122_3344_5566_7788);
        g2(m.title + 0x1000, 0xdead_beef);
        // SAFETY: our own view.
        unsafe {
            assert_eq!(*((m.title + 0x140) as *const u64), 0x1122_3344_5566_7788);
            assert_eq!(*((m.title + 0x1000) as *const u32), 0xdead_beef);
            assert_eq!(*(f1 as *const u8), 0xe9);
            assert_eq!(*(f2 as *const u8), 0xeb);
        }
        assert_eq!(lines_of(&m), vec![0x140, 0x1000]);
    }

    thread_local! {
        /// Places given an `int3` ([`int3_on`], [`int3_wanted`]), on this
        /// test's thread only.
        pub(super) static INT3: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Live: a store too short for a jump, with no padding near, given an
    /// `int3`; called, its bytes reach the memory through our view and its
    /// lines are noted, and a call with memory of no arena's is as before.
    #[test]
    fn patched_with_an_int3() {
        INT3.set(true);
        let m = mem();
        let page = exec_page();
        // mov [rcx], edx; ret; then no padding a short jump could reach.
        let mut code = vec![0x89, 0x11, 0xc3];
        code.extend([0x90; 300]);
        let f = page + 0x300;
        // SAFETY: our own page.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), f as *mut u8, code.len().min(0x500)) };
        set_delta(&m, true);
        let r = prepare(f, &[]).unwrap();
        assert!(r.int3 && r.cave.is_none() && r.len == 1);
        place(f).unwrap().int3.store(r.stub, Release);
        assert_eq!(apply(&[r]), vec![Ok(())]);
        // SAFETY: the function above.
        let g: extern "win64" fn(usize, u32) = unsafe { std::mem::transmute(f) };
        g(m.title + 0x2000, 0xcafe_babe);
        let mut plain = 0u32;
        g(&mut plain as *mut u32 as usize, 0x1234_5678);
        // SAFETY: our own view and the function's first byte.
        unsafe {
            assert_eq!(*((m.title + 0x2000) as *const u32), 0xcafe_babe);
            assert_eq!(*(f as *const u8), 0xcc);
        }
        assert_eq!(plain, 0x1234_5678);
        assert_eq!(lines_of(&m), vec![0x2000]);
    }

    /// Where the span tests put their function, its unwind data and a cell
    /// it reads.
    const F_AT: usize = 0x900;
    const UNWIND_AT: usize = 0xe00;
    const CELL_AT: usize = 0xd00;

    /// `code` written at `page + F_AT` and known to the unwind tables as a
    /// function of its own.
    fn function_at(page: usize, code: &[u8]) -> usize {
        use windows_sys::Win32::System::Diagnostics::Debug::{IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0, RtlAddFunctionTable};
        let f = page + F_AT;
        let entry = Box::leak(Box::new(IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: F_AT as u32,
            EndAddress: (F_AT + code.len()) as u32,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindData: UNWIND_AT as u32 },
        }));
        // SAFETY: our own page; unwind data of version 1 with no codes; the
        // entry stays (leaked) as long as the table is added.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), f as *mut u8, code.len());
            std::ptr::copy_nonoverlapping([1u8, 0, 0, 0].as_ptr(), (page + UNWIND_AT) as *mut u8, 4);
            assert!(RtlAddFunctionTable(entry, 1, page as u64));
        }
        f
    }

    /// The run's memory with 256 bytes under `rsp` left out (the function's
    /// frame and the stub's pushes below it).
    fn same_memory_deep(a: &[u8], b: &[u8], m: &Mem, rsp: u64, name: &str) {
        let hole = (rsp as usize - m.title - 256)..(rsp as usize - m.title);
        for i in 0..MEM {
            if !hole.contains(&i) {
                assert_eq!(a[i], b[i], "{name}: byte {i:#x} of memory differs");
            }
        }
    }

    /// The function `code` called (its store at `place`) as it is, then
    /// patched as a span of `len` bytes and called again (beside, and with no
    /// delta): registers, flags and memory the same each way, the lines noted
    /// `lines` (offsets in the memory) beside, none without. `prep` sets the
    /// memory up after the pattern, for each of `cases`.
    #[allow(clippy::too_many_arguments)]
    fn check_span(
        name: &str,
        code: &[u8],
        place: usize,
        len: usize,
        setup: impl Fn(&mut State, &Mem),
        prep: impl Fn(&Mem, usize),
        cases: usize,
        flags: &[u64],
        lines: &[usize],
    ) {
        let m = mem();
        let page = exec_page();
        let f = function_at(page, code);
        // SAFETY: our own page: the cell the function may read.
        unsafe { *((page + CELL_AT) as *mut u32) = 0x1357_9bdf };
        let at_call = runner(page, Some(&[0x90; 5])) - 5;
        let mut to_f = vec![0xe8];
        to_f.extend(((f as i64 - (at_call + 5) as i64) as i32).to_le_bytes());
        runner(page, Some(&to_f));
        let start = |flag: u64| {
            let mut s = State { gpr: [0; 16], flags: 0x202 | flag, xmm1: [0; 16], xmm9: [0; 16] };
            for (i, g) in s.gpr.iter_mut().enumerate() {
                *g = 0x1111_1111_1111_1111u64.wrapping_mul(i as u64 + 1) ^ 0x0102_0304_0506_0708;
            }
            s.gpr[4] = (m.title + MEM - 0x1000) as u64;
            setup(&mut s, &m);
            s
        };
        let mut plain = Vec::new();
        for case in 0..cases {
            for &flag in flags {
                fill_pattern(&m);
                prep(&m, case);
                let mut s = start(flag);
                call(page, &mut s);
                plain.push((s, snapshot(&m)));
            }
        }
        set_delta(&m, true);
        let r = prepare(f + place, &[]).unwrap_or_else(|e| panic!("{name}: refused {e:?}"));
        assert!(r.span && r.cave.is_none(), "{name}: not a span");
        assert_eq!(r.len, len, "{name}: the span's length");
        assert_eq!(apply(&[r]), vec![Ok(())], "{name}: not patched");
        // SAFETY: our own page.
        let now = unsafe { std::slice::from_raw_parts((f + place) as *const u8, len) };
        assert_eq!(now[0], 0xe9, "{name}: no jump");
        assert!(now[5..].iter().all(|&b| b == 0xcc), "{name}: the rest not int3: {now:x?}");
        let mut k = 0;
        for case in 0..cases {
            for &flag in flags {
                let (want, want_mem) = &plain[k];
                k += 1;
                for delta in [true, false] {
                    fill_pattern(&m);
                    prep(&m, case);
                    set_delta(&m, delta);
                    let mut s = start(flag);
                    call(page, &mut s);
                    let tag = format!("{name} (case {case}, flags {flag:#x}, beside {delta})");
                    assert_eq!(*want, s, "{tag}: registers or flags differ");
                    same_memory_deep(want_mem, &snapshot(&m), &m, s.gpr[4], &tag);
                    let noted = lines_of(&m);
                    if delta {
                        assert_eq!(noted, lines, "{tag}: lines noted");
                    } else {
                        assert!(noted.is_empty(), "{tag}: lines noted {noted:?}");
                    }
                }
            }
        }
    }

    fn no_prep(_: &Mem, _: usize) {}

    /// `mov [rsi], rax` before an epilogue: the span takes `add rsp, 28h`
    /// and goes on at `pop rdi`.
    #[test]
    fn span_before_an_epilogue() {
        let code = [
            0x56, 0x57, 0x48, 0x83, 0xec, 0x28, // push rsi; push rdi; sub rsp, 28h
            0x48, 0x89, 0x06, // mov [rsi], rax
            0x48, 0x83, 0xc4, 0x28, // add rsp, 28h
            0x5f, 0x5e, 0xc3, 0xcc, // pop rdi; pop rsi; ret; int3
        ];
        check_span("mov [rsi], rax; add rsp, 28h", &code, 6, 7, |s, m| s.gpr[6] = (m.title + 0x3008) as u64, no_prep, 1, ARITH, &[0x3000]);
    }

    /// A counter brought down in a loop: the span is the store and the `jmp
    /// short` back to the loop's head, outside it; the loop runs three times.
    #[test]
    fn span_with_a_jump_back() {
        let code = [
            0xc7, 0x02, 0xff, 0xff, 0xff, 0xff, // mov dword [rdx], -1
            0x83, 0x7e, 0x1c, 0x00, // head: cmp dword [rsi+1Ch], 0
            0x74, 0x0a, // je done
            0x8b, 0x46, 0x1c, // mov eax, [rsi+1Ch]
            0xff, 0xc8, // dec eax
            0x89, 0x46, 0x1c, // mov [rsi+1Ch], eax
            0xeb, 0xf0, // jmp short head
            0xc3, // done: ret
        ];
        check_span(
            "mov [rsi+1Ch], eax; jmp short",
            &code,
            17,
            5,
            |s, m| {
                s.gpr[6] = (m.title + 0x3000) as u64;
                s.gpr[2] = (m.title + 0x3100) as u64;
            },
            // SAFETY: our own view.
            |m, _| unsafe { *((m.title + 0x301c) as *mut u32) = 3 },
            1,
            ARITH,
            &[0x3000],
        );
    }

    /// `mov [rax], rdx` then a RIP-relative load re-aimed from the stub.
    #[test]
    fn span_with_a_rip_relative_load() {
        let page_cell = CELL_AT as i64 - (F_AT as i64 + 9);
        let mut code = vec![0x48, 0x89, 0x10, 0x8b, 0x0d]; // mov [rax], rdx; mov ecx, [rip+disp]
        code.extend((page_cell as i32).to_le_bytes());
        // mov rdx, gs:[30h]; ret (the title's loads gs:[58h], the TLS array,
        // which another test loading a DLL may move between the runs).
        code.extend([0x65, 0x48, 0x8b, 0x14, 0x25, 0x30, 0, 0, 0, 0xc3]);
        check_span("mov [rax], rdx; mov ecx, [rip+disp]", &code, 0, 9, |s, m| s.gpr[0] = (m.title + 0x3040) as u64, no_prep, 1, &[0], &[0x3040]);
    }

    /// `lock dec` then `jne short`: both ways of the branch, the flags of the
    /// decrement.
    #[test]
    fn span_with_a_conditional_branch() {
        let code = [
            0xf0, 0xff, 0x49, 0x10, // lock dec dword [rcx+10h]
            0x75, 0x05, // jne skip
            0xbb, 0x55, 0, 0, 0, // mov ebx, 55h
            0xc3, // skip: ret
        ];
        check_span(
            "lock dec dword [rcx+10h]; jne short",
            &code,
            0,
            6,
            |s, m| s.gpr[1] = (m.title + 0x3ff0) as u64,
            // SAFETY: our own view.
            |m, case| unsafe { *((m.title + 0x4000) as *mut u32) = case as u32 + 1 },
            2,
            ARITH,
            &[0x4000],
        );
    }

    /// A `call` last in the span: the callee comes back to the title's
    /// code after it, with the same return address on the stack.
    #[test]
    fn span_ending_with_a_call() {
        let code = [
            0x89, 0x11, // mov [rcx], edx
            0xe8, 0x01, 0, 0, 0, // call g
            0xc3, // ret
            0xb8, 0x07, 0, 0, 0, 0xc3, // g: mov eax, 7; ret
        ];
        check_span("mov [rcx], edx; call", &code, 0, 7, |s, m| s.gpr[1] = (m.title + 0x3080) as u64, no_prep, 1, &[0], &[0x3080]);
    }

    /// A jump into the span's middle refuses it; so does no function.
    #[test]
    fn spans_refused_for_a_target_inside() {
        let page = exec_page();
        let code = [
            0x89, 0x11, // mov [rcx], edx
            0x90, 0x90, 0x90, 0x90, // nop x4 (the third byte a target)
            0xeb, 0xfb, // jmp short to the second nop
            0xc3,
        ];
        let f = function_at(page, &code);
        let mut bytes = [0u8; 32];
        bytes[..code.len()].copy_from_slice(&code);
        assert_eq!(super::super::spans::find(f, &bytes).err(), Some(super::super::spans::Why::Inside));
        assert_eq!(prepare(f, &[]).err(), Some(Refusal::Room));
        // The same code where no unwind table knows it.
        let other = exec_page();
        // SAFETY: our own page.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (other + F_AT) as *mut u8, code.len()) };
        assert_eq!(super::super::spans::find(other + F_AT, &bytes).err(), Some(super::super::spans::Why::NoFunction));
    }
}
