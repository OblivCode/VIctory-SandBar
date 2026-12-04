//! `VICTORY_CPU_NEWER_DIRECT=1` (off by default; off, nothing here runs and
//! `Shadow::take_cpu_newer` compares as before): what the CPU wrote in the
//! shader-written ranges a copy in the card's memory keeps from its
//! refreshes is told here directly by each writer, and the take reads only
//! that.
//!
//! With card inputs (`crate::rtcard`) `take_cpu_newer` read the kept ranges
//! of title memory whole and compared them with the copy's CPU side dword by
//! dword: ~19-20 MB a frame, mostly write-combined, ~14 ms (city save, RT on,
//! card pools on, `VICTORY_NO_GUARDS=1`, `VICTORY_WC_NO_BACK=1`,
//! 2026-12-03). Reading only what the write journal noted (7cf64c24) read the
//! same 20-24 MB: its notes are of 64 KiB pages, whole blocks, everyone's,
//! our own landings among them (bench 20261203-222203-city-cpu-newer-journal-b,
//! fps 14.4 against 15.4).
//!
//! **Notes.** A writer that knows where it wrote tells it here once the
//! bytes are in ([`note`], [`note_pages`], [`note_slots`]), but only where a
//! copy keeps the memory lately ([`keep`]: a copy's take registers its 64 KiB
//! pages, standing [`KEEP_FRAMES`] frames); each note gets a number of its
//! own. By 4 KiB part: the kernel's file reads (when the read is done),
//! DirectStorage, Bink, our writes at submission, an owner's writes, the
//! readback trip-wire, the write watch's and the guards' askings (what they
//! report, by part), and a guard's write fault (its page, before the write:
//! the asking that guards it again tells it after). By 32-byte slot: the
//! descriptor heap hooks, whose stubs note every store's slots (taken by the
//! sync's round, `crate::heap_hooks::take`, and those not taken yet read at
//! the take, `crate::heap_hooks::noted_slots`). Our landings tell nothing.
//!
//! **The take.** A copy keeps per 4 KiB part what it last looked at, the
//! note number before the look, and the frame. It reads, and compares dword
//! by dword with its CPU side: a part noted after its look; the slots noted
//! after it; and what it has not looked at, or looked at too long ago for
//! the notes to have been kept for it (its own registration lapsed). Nothing
//! else. Slots are compared too: a store notes 32 bytes, and taking those
//! whole would put title bytes over what shaders wrote on the card beside it.
//!
//! **Landings.** A landing puts the card's bytes into title memory; over a
//! range another copy in the card's memory keeps, that copy's CPU side does
//! not hold them. Bringing it in line would make it differ from its card
//! side (its next landing would take that for its shaders' writes), so the
//! landed bytes are kept instead (two generations of
//! `VICTORY_CPU_NEWER_DIRECT_LANDED_PAGES` 4 KiB pages, 256: 2 MiB at most)
//! where another copy keeps the memory, and a differing dword title memory
//! holds as landed is left out. Landings over memory only the landing copy
//! keeps (its CPU side takes the same bytes) or no copy keeps are counted.
//!
//! **Check** (`VICTORY_CPU_NEWER_DIRECT_CHECK=1`, diagnostics builds): the
//! old compare runs first, taking nothing; what it would take (but for
//! landed bytes) outside what the take read is missed, by the copy's home,
//! with the 10 copies that missed most. With `VICTORY_CPU_NEWER_WHY=1` the
//! missed bytes go to `crate::cpunewer`'s sorting as well ("cpu newer why":
//! who should have told them).
//!
//! **Views** (`VICTORY_CPU_NEWER_DIRECT_VIEWS=1`, with the switch; off by
//! default, off: exactly as before). Notes are by title address, and a copy
//! keeps a range at its own addresses; but the title shows `xmem`'s pages at
//! several addresses, and remaps them (~25 `XMemMapPhysicalPages` a frame).
//! With card inputs and direct notes the city save flickered, half the
//! screen black, where the full compare was clean (RT on or off,
//! 2026-12-03); the copies the take compared were mostly write-combined
//! views (the unwatch census' `wc_view`), at whose own addresses the writer
//! census saw no title CPU touch at all in 3 minutes. So what changes the
//! bytes there comes through another address showing the same pages, or is
//! a remap showing other pages: neither told at the kept address. With the
//! switch:
//! - a note at one address is told at every other address the title shows
//!   the same 64 KiB pages at (`crate::inplace::shown_elsewhere`, the
//!   runtime's own book of views; pages shown in very many views,
//!   `crate::watch::MANY_VIEWS`, are left out as there), heap slots too;
//!   a guard's fault is not (it is told again, with its aliases, by the
//!   asking that guards it again: the fault handler takes no further locks);
//! - a remap (`crate::watch::title_memory_remapped`: the title's mapping
//!   calls and the runtime's page-mapping copies) notes the range it shows
//!   anew: everything there is new, at that address alone.
//!
//! No copy, no write watching: only notes, and the take compares as before.
//!
//! Why not the views in the card's memory, mapped for the CPU (as card
//! pools put the title's reservation there): a heap's CPU mapping is the
//! driver's to place, once per heap; card pools work because the title asks
//! for their reservation with no address, so it can be given the heap's.
//! A view's address is the title's (`XMemMapPhysicalPages` into its own
//! reservation), the same pages are shown at several addresses, and card
//! memory is no section `MapViewOfFile3` can show anywhere: none of it can
//! be the card's memory without a copy kept in step with the pages.
//!
//! Every 5 s a "cpu newer direct" line, a frame's average since the last.
//!
//! shortcut: a guard's fault is told before the write; a take between the
//! two reads the old bytes, and the guards' next asking tells the page again.
//! A heap slot is noted by its stub before the store; the sync's round takes
//! it afterwards and tells it again. A CPU write of the very value a landing
//! put is left out. Memory the card writes directly, and a CPU write no
//! writer tells, is not seen: the check counts it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

/// The unit of page notes, and of what a copy keeps when it looked.
pub(crate) const PART: usize = 4096;
/// The unit copies register as keepers in.
pub(crate) const PAGE: usize = 64 << 10;
/// The unit of the heap hooks' notes.
pub(crate) const SLOT: usize = 32;
const SLOTS: usize = PART / SLOT;
/// Frames a keeper's registration stands after its take (as `crate::rtcard`
/// keeps ranges), and a copy's look is trusted for.
const KEEP_FRAMES: u64 = 2;

/// `VICTORY_POOL_LEAD_HOOKED=1` (off by default; needs the heap hooks,
/// `VICTORY_HEAP_HOOKS=1`): the take of the copy of the card pools' lead
/// part (`crate::cardpool`: the 27 MiB of the title's descriptor heap in
/// the 174 MiB buffer before the card part, write-combined memory the
/// title's CPU writes and does not read) goes as with
/// `VICTORY_CPU_NEWER_DIRECT`, the other copies' as before: it reads the
/// slots the heap hooks noted since the copy looked (and a guard's or
/// another writer's 4 KiB parts there, and what it has not looked at
/// lately), not the kept ranges whole (~5.4 MB a frame). Why that is
/// enough: in the city save with the guards on (bench
/// 20261203-214413-city-cpu-newer-why) the heap's guards took no write a
/// hook did not ("writes no hook took": no line in the run; "0.00 blocks
/// guarded again, 0.0 ranges changed by others" in every heap hooks line).
/// `VICTORY_POOL_LEAD_HOOKED_CHECK=1` (diagnostics builds): the full compare
/// first, as `VICTORY_CPU_NEWER_DIRECT_CHECK`, and what it would take
/// outside what the take read is counted as missed ("cpu newer direct"
/// line, `missed_kb_frame`).
pub(crate) fn lead_hooked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::asked_for!("VICTORY_POOL_LEAD_HOOKED");
        if asked && !crate::heap_hooks::on() {
            tracing::warn!("VICTORY_POOL_LEAD_HOOKED: the heap hooks are off (VICTORY_HEAP_HOOKS=1), so the lead's copy is compared whole as before");
        }
        asked && crate::heap_hooks::on()
    })
}

/// Whether the take of the copy of title memory `[start, start + len)`
/// goes by the notes: every copy's with `VICTORY_CPU_NEWER_DIRECT=1`, the
/// card pools' lead copy's with [`lead_hooked`].
pub(crate) fn for_copy(start: u64, len: u64) -> bool {
    on() && (crate::asked_for!("VICTORY_CPU_NEWER_DIRECT") || crate::cardpool::in_lead(start, len))
}

/// `VICTORY_CPU_NEWER_DIRECT=1` or [`lead_hooked`], with card inputs on
/// (without them `take_cpu_newer` never runs): the notes are kept.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::asked_for!("VICTORY_CPU_NEWER_DIRECT") || lead_hooked();
        let on = asked && crate::rtcard::tracking();
        if asked && !on {
            tracing::warn!(
                "VICTORY_CPU_NEWER_DIRECT: card inputs are off (VICTORY_CARD_INPUTS_ALL / VICTORY_HWRT_CARD_INPUTS, on by \
                 default with VICTORY_HW_RT=1), so take_cpu_newer never runs"
            );
        }
        if on {
            tracing::info!(
                landed_pages = landed_cap(),
                check = check_on(),
                heap_hooks = crate::heap_hooks::on(),
                only_the_card_pools_lead = !crate::asked_for!("VICTORY_CPU_NEWER_DIRECT"),
                "VICTORY_CPU_NEWER_DIRECT: take_cpu_newer reads only what writers told of the ranges copies keep, and leaves \
                 out what landings put"
            );
        }
        on
    })
}

/// `VICTORY_CPU_NEWER_DIRECT_CHECK=1` (diagnostics builds, with the switch).
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics")
            && (crate::asked_for!("VICTORY_CPU_NEWER_DIRECT") && crate::asked_for!("VICTORY_CPU_NEWER_DIRECT_CHECK")
                || lead_hooked() && crate::asked_for!("VICTORY_POOL_LEAD_HOOKED_CHECK"))
    })
}

fn landed_cap() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_CPU_NEWER_DIRECT_LANDED_PAGES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1))
}

/// Who told a note.
pub(crate) mod source {
    pub(crate) const GUARD_FAULT: u8 = 0;
    pub(crate) const GUARD_ASKED: u8 = 1;
    pub(crate) const KERNEL_WATCH: u8 = 2;
    pub(crate) const DSTORAGE: u8 = 3;
    pub(crate) const FILES: u8 = 4;
    pub(crate) const BINK: u8 = 5;
    pub(crate) const SUBMISSION: u8 = 6;
    pub(crate) const OWNER: u8 = 7;
    pub(crate) const TRIP_WIRE: u8 = 8;
    /// A remap: the range shows other pages (`VICTORY_CPU_NEWER_DIRECT_VIEWS`).
    pub(crate) const REMAP: u8 = 9;
    /// Another source's note, told at another address showing the same
    /// pages (`VICTORY_CPU_NEWER_DIRECT_VIEWS`).
    pub(crate) const ALIAS: u8 = 10;
    pub(crate) const COUNT: usize = 11;
}

/// `VICTORY_CPU_NEWER_DIRECT_VIEWS=1`, with the direct notes on: notes told
/// at the other addresses showing the same pages, and remaps noted (the
/// module's "Views").
pub(crate) fn views_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::asked_for!("VICTORY_CPU_NEWER_DIRECT_VIEWS");
        let on = asked && on();
        if asked && !on {
            tracing::warn!("VICTORY_CPU_NEWER_DIRECT_VIEWS: needs VICTORY_CPU_NEWER_DIRECT=1 (and card inputs); nothing done");
        }
        if on {
            tracing::info!(
                "VICTORY_CPU_NEWER_DIRECT_VIEWS: a note is told at every other address showing the same pages, and a remap \
                 notes what it shows anew"
            );
        }
        on
    })
}

/// `[at, at + len)` at the other addresses `shown` gives for its 64 KiB
/// pages (`crate::inplace::shown_elsewhere`'s (page, other addresses)): the
/// same bytes of the same pages, as `(address, len)`.
fn at_aliases(at: usize, len: usize, shown: &[(usize, Vec<usize>)]) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let first = shown.partition_point(|(page, _)| page + PAGE <= at);
    let mut out = Vec::new();
    for (page, others) in shown[first..].iter().take_while(|(page, _)| *page < end) {
        let (a, b) = (at.max(*page), end.min(page + PAGE));
        if a >= b {
            continue;
        }
        out.extend(others.iter().map(|&o| (o + (a - page), b - a)));
    }
    out
}

/// What the title's book of views gives for `spans`, sorted by page (for
/// [`at_aliases`]); nothing without [`views_on`].
fn shown_for(spans: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, Vec<usize>)> {
    if !views_on() {
        return Vec::new();
    }
    let mut shown = crate::inplace::shown_elsewhere_in(spans);
    shown.sort_by_key(|s| s.0);
    shown.dedup_by_key(|s| s.0);
    shown
}

// ---------------------------------------------------------------- keepers

/// Copies in the card's memory that kept a range from refreshes, by 64 KiB
/// page of title memory: (copy, frame of its take).
type Keepers = HashMap<usize, Vec<(u64, u64)>>;

static KEEPERS: RwLock<Option<Keepers>> = RwLock::new(None);

fn keep_into(k: &mut Keepers, copy: u64, from: usize, to: usize, frame: u64) {
    for page in from / PAGE..to.div_ceil(PAGE) {
        let v = k.entry(page).or_default();
        v.retain(|&(c, f)| c != copy && f + KEEP_FRAMES >= frame);
        v.push((copy, frame));
    }
}

/// Of the keepers of `page` standing in `frame`: any but `copy` (0: any),
/// and `copy` itself.
fn keepers_in(k: &Keepers, copy: u64, page: usize, frame: u64) -> (bool, bool) {
    k.get(&page).map_or((false, false), |v| {
        let mut out = (false, false);
        for &(c, _) in v.iter().filter(|e| e.1 + KEEP_FRAMES >= frame) {
            if c == copy {
                out.1 = true;
            } else {
                out.0 = true;
            }
        }
        out
    })
}

/// Copy `copy` keeps title memory `[from, to)` from its refreshes: notes
/// there are kept for it from now on. Before its take looks.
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

/// The 4 KiB parts of `[at, at + len)` in pages a copy keeps lately.
fn kept_parts(at: usize, len: usize) -> Vec<usize> {
    let frame = crate::frame::current();
    let k = KEEPERS.read().unwrap_or_else(|e| e.into_inner());
    let Some(k) = k.as_ref() else {
        return Vec::new();
    };
    let end = at.saturating_add(len);
    let mut out = Vec::new();
    for page in at / PAGE..end.div_ceil(PAGE) {
        if keepers_in(k, 0, page, frame).0 {
            let (a, b) = (at.max(page * PAGE), end.min((page + 1) * PAGE));
            out.extend(a / PART..b.div_ceil(PART));
        }
    }
    out
}

// ------------------------------------------------------------------ notes

/// The notes kept: per 4 KiB part its last note's number, and per part with
/// slots noted each slot's.
#[derive(Default)]
struct Noted {
    parts: HashMap<usize, u64>,
    slots: HashMap<usize, Box<[u64; SLOTS]>>,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);
/// Numbers notes; 0 is "never". Given and read with [`NOTED`] held: every
/// note numbered up to what a take reads is in it.
static SEQ: AtomicU64 = AtomicU64::new(0);

fn with_noted<T>(f: impl FnOnce(&mut Noted) -> T) -> T {
    let mut g = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Noted::default))
}

fn note_into(n: &mut Noted, parts: &[usize], seq: u64) {
    for &part in parts {
        let at = n.parts.entry(part).or_insert(0);
        *at = (*at).max(seq);
    }
}

fn slots_into(n: &mut Noted, at: usize, len: usize, seq: u64) {
    let end = at.saturating_add(len);
    let mut a = at;
    while a < end {
        let part = a / PART;
        let b = end.min((part + 1) * PART);
        let slots = n.slots.entry(part).or_insert_with(|| Box::new([0; SLOTS]));
        for slot in &mut slots[(a % PART) / SLOT..=((b - 1) % PART) / SLOT] {
            *slot = seq;
        }
        a = b;
    }
}

/// A writer `src` ([`source`]) wrote title memory `[at, at + len)`, the
/// bytes in. Nothing when the switch is off.
pub(crate) fn note(at: usize, len: usize, src: u8) {
    if len == 0 || !on() {
        return;
    }
    let mut parts = kept_parts(at, len);
    let own = parts.len();
    // The same pages at other addresses ([`views_on`]); not from a guard's
    // fault handler, nor for a remap (what it shows is new at its address alone).
    if src != source::GUARD_FAULT && src != source::REMAP {
        let shown = shown_for([(at, at.saturating_add(len))]);
        for (a, n) in at_aliases(at, len, &shown) {
            parts.extend(kept_parts(a, n));
        }
    }
    if parts.is_empty() {
        return;
    }
    count_source(src, own as u64);
    count_source(source::ALIAS, (parts.len() - own) as u64);
    with_noted(|n| {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        note_into(n, &parts, seq);
    });
}

/// [`note`] for tests, the switch as it may be: the parts of `[at, at +
/// len)`, kept or not.
#[cfg(test)]
pub(crate) fn note_for_test(at: usize, len: usize) {
    let parts: Vec<usize> = (at / PART..(at + len).div_ceil(PART)).collect();
    with_noted(|n| {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        note_into(n, &parts, seq);
    });
}

/// [`note`] of the 4 KiB parts `bits` (a bit each) of 64 KiB pages `page`
/// (by number), as the write watch and the guards report them.
pub(crate) fn note_pages(pages: impl IntoIterator<Item = (usize, u16)>, src: u8) {
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    let pages: Vec<(usize, u16)> = pages.into_iter().filter(|p| p.1 != 0).collect();
    // The same pages at other addresses ([`views_on`]), asked before the
    // keepers' lock is taken.
    let shown = if src == source::GUARD_FAULT { Vec::new() } else { shown_for(pages.iter().map(|&(p, _)| (p * PAGE, (p + 1) * PAGE))) };
    let mut parts = Vec::new();
    let mut alias = 0;
    {
        let k = KEEPERS.read().unwrap_or_else(|e| e.into_inner());
        let Some(k) = k.as_ref() else {
            return;
        };
        let bits_of = |page: usize, bits: u16| (0..PAGE / PART).filter(move |i| bits >> i & 1 != 0).map(move |i| page * (PAGE / PART) + i);
        for &(page, bits) in &pages {
            if keepers_in(k, 0, page, frame).0 {
                parts.extend(bits_of(page, bits));
            }
            if shown.is_empty() {
                continue;
            }
            // (Views are 64 KiB aligned: a page shows whole at each other address.)
            for (other, _) in at_aliases(page * PAGE, PAGE, &shown) {
                if keepers_in(k, 0, other / PAGE, frame).0 {
                    let before = parts.len();
                    parts.extend(bits_of(other / PAGE, bits));
                    alias += parts.len() - before;
                }
            }
        }
    }
    if parts.is_empty() {
        return;
    }
    count_source(src, (parts.len() - alias) as u64);
    count_source(source::ALIAS, alias as u64);
    with_noted(|n| {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        note_into(n, &parts, seq);
    });
}

/// The heap hooks' stubs noted slots `runs` (title addresses, `[a, b)`)
/// written.
pub(crate) fn note_slots(runs: &[(usize, usize)]) {
    if runs.is_empty() || !on() {
        return;
    }
    let frame = crate::frame::current();
    // The same slots at other addresses showing their pages ([`views_on`]).
    let shown = shown_for(runs.iter().copied().filter(|&(a, b)| a < b));
    let elsewhere: Vec<(usize, usize)> =
        runs.iter().filter(|&&(a, b)| a < b).flat_map(|&(a, b)| at_aliases(a, b - a, &shown)).map(|(a, n)| (a, a + n)).collect();
    let (kept, alias): (Vec<(usize, usize)>, Vec<(usize, usize)>) = {
        let k = KEEPERS.read().unwrap_or_else(|e| e.into_inner());
        let Some(k) = k.as_ref() else {
            return;
        };
        let kept_run = |&(a, b): &(usize, usize)| a < b && (a / PAGE..b.div_ceil(PAGE)).any(|p| keepers_in(k, 0, p, frame).0);
        (runs.iter().copied().filter(kept_run).collect(), elsewhere.into_iter().filter(kept_run).collect())
    };
    if kept.is_empty() && alias.is_empty() {
        return;
    }
    count(stat::HEAP_EXACT, kept.iter().map(|r| (r.1 - r.0) as u64).sum());
    count(stat::ALIAS_SLOTS, alias.iter().map(|r| (r.1 - r.0) as u64).sum());
    let kept: Vec<(usize, usize)> = kept.into_iter().chain(alias).collect();
    with_noted(|n| {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        for &(a, b) in &kept {
            slots_into(n, a, b - a, seq);
        }
    });
}

// ---------------------------------------------------------------- a take

/// What a copy holds of a 4 KiB part as of a look: title memory `[lo, hi)`
/// of the part (offsets) was as the CPU side holds it, but for what was
/// noted after `stamp` (and landed bytes left out); looked at in `frame`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    stamp: u64,
    frame: u64,
    lo: u16,
    hi: u16,
}

/// A copy's [`Part`]s, by part number (title address / [`PART`]).
#[derive(Default)]
pub(crate) struct Seen(Mutex<HashMap<usize, Part>>);

/// What a take reads, in title addresses (in order, joined), and why.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// All that is read and compared: parts and slots.
    pub(crate) read: Vec<(usize, usize)>,
    /// Bytes of it read for noted slots.
    pub(crate) slot_bytes: u64,
    /// Parts read because a note came after the copy looked.
    pub(crate) noted: u64,
    /// Parts read because the copy had not looked at those bytes lately.
    pub(crate) first: u64,
}

fn push_run(runs: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    if a >= b {
        return;
    }
    match runs.last_mut() {
        Some(last) if last.1 >= a => last.1 = last.1.max(b),
        _ => runs.push((a, b)),
    }
}

/// The parts of title memory `[from, to)` to read, with `now` the last note
/// number, in frame `frame`; `live` the heap slots noted but not taken yet
/// (in order). The copy's looks `seen` brought up to this one.
fn plan_with(seen: &mut HashMap<usize, Part>, n: &Noted, from: usize, to: usize, now: u64, frame: u64, live: &[(usize, usize)]) -> Plan {
    let mut out = Plan::default();
    let mut live = live.iter().copied().filter(|r| r.1 > from && r.0 < to).peekable();
    for part in from / PART..to.div_ceil(PART) {
        let (a, b) = (from.max(part * PART), to.min((part + 1) * PART));
        if a >= b {
            continue;
        }
        let (lo, hi) = ((a - part * PART) as u16, (b - part * PART) as u16);
        let noted = n.parts.get(&part).copied().unwrap_or(0);
        let fresh = seen.get(&part).copied().filter(|p| p.frame + KEEP_FRAMES >= frame);
        let covers = fresh.is_some_and(|p| p.lo <= lo && hi <= p.hi);
        let next = match fresh {
            Some(p) if covers && noted <= p.stamp => {
                // Only the slots noted since, and those not taken yet.
                let mut slots = Vec::new();
                if let Some(s) = n.slots.get(&part) {
                    for k in lo as usize / SLOT..(hi as usize).div_ceil(SLOT) {
                        if s[k] > p.stamp {
                            let at = part * PART + k * SLOT;
                            slots.push((at.max(a), (at + SLOT).min(b)));
                        }
                    }
                }
                while let Some(&(x, y)) = live.peek() {
                    if x >= b {
                        break;
                    }
                    if y > a {
                        slots.push((x.max(a), y.min(b)));
                    }
                    if y > b {
                        break;
                    }
                    live.next();
                }
                slots.sort_unstable();
                let mut joined: Vec<(usize, usize)> = Vec::with_capacity(slots.len());
                for (x, y) in slots {
                    push_run(&mut joined, x, y);
                }
                for (x, y) in joined {
                    out.slot_bytes += (y - x) as u64;
                    push_run(&mut out.read, x, y);
                }
                Part { stamp: now, frame, ..p }
            }
            Some(_) if covers => {
                out.noted += 1;
                push_run(&mut out.read, a, b);
                Part { stamp: now, frame, lo, hi }
            }
            // Nothing noted since: what the copy looked at holds still, and
            // joins what it looks at now.
            Some(p) if noted <= p.stamp && lo <= p.hi && p.lo <= hi => {
                out.first += 1;
                push_run(&mut out.read, a, b);
                Part { stamp: now, frame, lo: lo.min(p.lo), hi: hi.max(p.hi) }
            }
            _ => {
                out.first += 1;
                push_run(&mut out.read, a, b);
                Part { stamp: now, frame, lo, hi }
            }
        };
        seen.insert(part, next);
        // Slots not taken yet that lie in a part read whole were read with it.
        while live.peek().is_some_and(|r| r.1 <= b) {
            live.next();
        }
    }
    out
}

/// The take of the copy with looks `seen` of title memory `[from, to)`:
/// what to read ([`plan_with`]), `live` the heap slots noted and not taken
/// yet.
pub(crate) fn plan(seen: &Seen, from: usize, to: usize, live: &[(usize, usize)]) -> Plan {
    let frame = crate::frame::current();
    // (The notes' lock, then the copy's: notes never take the copy's.)
    let g = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let now = SEQ.load(Ordering::Relaxed);
    let empty = Noted::default();
    let n = g.as_ref().unwrap_or(&empty);
    let mut s = seen.0.lock().unwrap_or_else(|e| e.into_inner());
    plan_with(&mut s, n, from, to, now, frame, live)
}

// --------------------------------------------------------------- landings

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
struct Landings {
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

    /// Of `runs` (offsets from `at`, lengths) where title memory `title`
    /// (from `at`) differs from the CPU side: the runs to take, and the bytes
    /// left out as a landing put them. By dword of title memory.
    fn not_landed(&self, at: usize, title: &[u8], runs: &[(usize, usize)]) -> (Vec<(usize, usize)>, u64) {
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        let mut left = 0u64;
        for &(a, n) in runs {
            let mut x = a;
            while x < a + n {
                let next = (((at + x) & !3) + 4 - at).min(a + n);
                let address = at + x;
                if self.get(address / PART).is_some_and(|l| l.holds(address % PART, &title[x..next])) {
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

/// Whose memory a landing lies over: another copy keeps it (the bytes are
/// kept here), only the landing copy does (its CPU side takes the same
/// bytes), none does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Over {
    Other,
    OwnOnly,
    Unkept,
}

/// What a landing through copy `copy` (0: not known) into title memory
/// `[from, to)` lies over.
pub(crate) fn over(copy: u64, from: usize, to: usize) -> Over {
    let frame = crate::frame::current();
    let k = KEEPERS.read().unwrap_or_else(|e| e.into_inner());
    let Some(k) = k.as_ref() else {
        return Over::Unkept;
    };
    let mut own = false;
    for page in from / PAGE..to.div_ceil(PAGE) {
        let (other, mine) = keepers_in(k, copy, page, frame);
        if other {
            return Over::Other;
        }
        own |= mine;
    }
    if own { Over::OwnOnly } else { Over::Unkept }
}

/// A landing put `bytes` into title memory at `at`, over `over`.
pub(crate) fn landed_over(over: Over, at: usize, bytes: &[u8]) {
    let n = bytes.len() as u64;
    match over {
        Over::Other => {
            count(stat::LANDED_MARKED, n);
            let mut g = LANDINGS.lock().unwrap_or_else(|e| e.into_inner());
            g.get_or_insert_with(|| Landings::new(landed_cap())).put(at, bytes);
        }
        Over::OwnOnly => count(stat::LANDED_OWN, n),
        Over::Unkept => count(stat::LANDED_UNKEPT, n),
    }
}

/// A landing through copy `copy` put `bytes` into title memory at `at` (a
/// merge, `Shadow::put_landed`).
pub(crate) fn landed(at: usize, bytes: &[u8], copy: u64) {
    if !bytes.is_empty() {
        landed_over(over(copy, at, at + bytes.len()), at, bytes);
    }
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

/// Of `runs` (title addresses, `[a, b)`, in order): the pieces outside `read`
/// (in order, apart), what the check counts as missed.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn outside(runs: &[(usize, usize)], read: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for &(a, b) in runs {
        let mut at = a;
        for &(p, q) in read.iter().filter(|r| r.1 > a && r.0 < b) {
            if at < p {
                out.push((at, p.min(b)));
            }
            at = at.max(q);
        }
        if at < b {
            out.push((at, b));
        }
    }
    out
}

// ------------------------------------------------------------- the counts

/// Counters since the start.
pub(crate) mod stat {
    pub(crate) const TAKES: usize = 0;
    pub(crate) const KEPT: usize = 1;
    pub(crate) const READ: usize = 2;
    pub(crate) const TAKEN: usize = 3;
    pub(crate) const NOTED: usize = 4;
    pub(crate) const FIRST: usize = 5;
    pub(crate) const SLOT_READ: usize = 6;
    pub(crate) const LANDED_LEFT: usize = 7;
    pub(crate) const NS: usize = 8;
    pub(crate) const HEAP_EXACT: usize = 9;
    pub(crate) const LANDED_MARKED: usize = 10;
    pub(crate) const LANDED_OWN: usize = 11;
    pub(crate) const LANDED_UNKEPT: usize = 12;
    pub(crate) const OLD_COMPARED: usize = 13;
    pub(crate) const OLD_NS: usize = 14;
    pub(crate) const OLD_WOULD: usize = 15;
    pub(crate) const OLD_LANDED: usize = 16;
    pub(crate) const MISSED: usize = 17;
    /// Heap slot bytes told at another address showing their pages.
    pub(crate) const ALIAS_SLOTS: usize = 18;
    /// Then the 4 KiB parts noted, by source.
    pub(crate) const SOURCES: usize = 19;
    pub(crate) const COUNT: usize = SOURCES + super::source::COUNT;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

fn count(which: usize, n: u64) {
    if n != 0 {
        STATS[which].fetch_add(n, Ordering::Relaxed);
    }
}

fn count_source(src: u8, parts: u64) {
    count(stat::SOURCES + usize::from(src).min(source::COUNT - 1), parts);
}

/// One take: the bytes of the kept range, the plan, the bytes taken and
/// left out as landed, the time.
pub(crate) fn took(kept: usize, plan: &Plan, taken: usize, landed_left: u64, ns: u64) {
    count(stat::TAKES, 1);
    count(stat::KEPT, kept as u64);
    count(stat::READ, plan.read.iter().map(|r| (r.1 - r.0) as u64).sum());
    count(stat::SLOT_READ, plan.slot_bytes);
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
    // Keepers no longer standing go, and the notes no copy can ask for.
    let pages: std::collections::HashSet<usize> = {
        let mut k = KEEPERS.write().unwrap_or_else(|e| e.into_inner());
        let k = k.get_or_insert_with(HashMap::new);
        k.retain(|_, v| {
            v.retain(|&(_, f)| f + KEEP_FRAMES >= frame);
            !v.is_empty()
        });
        k.keys().copied().collect()
    };
    let notes_kept = with_noted(|n| {
        n.parts.retain(|part, _| pages.contains(&(part * PART / PAGE)));
        n.slots.retain(|part, _| pages.contains(&(part * PART / PAGE)));
        n.parts.len() + n.slots.len()
    });
    say(secs, frames, pages.len(), notes_kept);
}

fn say(secs: u64, frames: u64, keeper_pages: usize, notes_kept: usize) {
    use source::*;
    static MARK: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];
    let mut d = [0u64; stat::COUNT];
    for (k, v) in d.iter_mut().enumerate() {
        let now = STATS[k].load(Ordering::Relaxed);
        *v = now - MARK[k].swap(now, Ordering::Relaxed);
    }
    let per = |b: u64, unit: f64| format!("{:.2}", b as f64 / frames as f64 / unit);
    let src = |s: u8| d[stat::SOURCES + usize::from(s)];
    let landed_pages = LANDINGS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, Landings::pages);
    let check = check_on();
    let checked = |k: usize, unit: f64| if check { per(d[k], unit) } else { "-".into() };
    tracing::info!(
        secs,
        frames,
        takes_frame = per(d[stat::TAKES], 1.0),
        kept_mb_frame = per(d[stat::KEPT], 1e6),
        read_mb_frame = per(d[stat::READ], 1e6),
        slots_read_kb_frame = per(d[stat::SLOT_READ], 1e3),
        taken_kb_frame = per(d[stat::TAKEN], 1e3),
        ms_frame = per(d[stat::NS], 1e6),
        parts_noted_frame = per(d[stat::NOTED], 1.0),
        parts_first_frame = per(d[stat::FIRST], 1.0),
        heap_exact_kb = per(d[stat::HEAP_EXACT], 1e3),
        guard_pages = per(src(GUARD_FAULT) + src(GUARD_ASKED), 1.0),
        guard_fault_pages = per(src(GUARD_FAULT), 1.0),
        guard_asked_pages = per(src(GUARD_ASKED), 1.0),
        kernel_watch_pages = per(src(KERNEL_WATCH), 1.0),
        dstorage_pages = per(src(DSTORAGE), 1.0),
        files_pages = per(src(FILES), 1.0),
        bink_pages = per(src(BINK), 1.0),
        submission_pages = per(src(SUBMISSION), 1.0),
        owner_pages = per(src(OWNER), 1.0),
        trip_wire_pages = per(src(TRIP_WIRE), 1.0),
        remap_pages = per(src(REMAP), 1.0),
        alias_pages = per(src(ALIAS), 1.0),
        alias_slots_kb = per(d[stat::ALIAS_SLOTS], 1e3),
        landed_marked_kb = per(d[stat::LANDED_MARKED], 1e3),
        landed_own_only_kb = per(d[stat::LANDED_OWN], 1e3),
        landed_unkept_kb = per(d[stat::LANDED_UNKEPT], 1e3),
        landed_left_kb = per(d[stat::LANDED_LEFT], 1e3),
        landed_pages_kept = landed_pages,
        keeper_pages,
        notes_kept,
        old_compared_mb_frame = checked(stat::OLD_COMPARED, 1e6),
        old_ms_frame = checked(stat::OLD_NS, 1e6),
        old_would_take_kb_frame = checked(stat::OLD_WOULD, 1e3),
        old_would_take_landed_kb_frame = checked(stat::OLD_LANDED, 1e3),
        missed_kb_frame = checked(stat::MISSED, 1e3),
        missed_by_home = if check { missed_by_home(frames) } else { "-".into() },
        "cpu newer direct (VICTORY_CPU_NEWER_DIRECT): a frame's average since the last line of take_cpu_newer: takes, MB \
         kept from refreshes, MB read (of it KB for noted heap slots), KB taken and sent, ms; 4 KiB parts read as noted \
         and as not looked at lately; notes by source (heap slot KB, 4 KiB parts of the others; with \
         VICTORY_CPU_NEWER_DIRECT_VIEWS remaps, and parts and heap slot KB told at other addresses of the same pages); KB landed where another \
         copy keeps the memory (kept), where only the landing copy does, where none does, and KB a take left out as \
         landed; with VICTORY_CPU_NEWER_DIRECT_CHECK the old full compare's MB and ms, the KB it would take (of it, as \
         landings put them), and of the rest the KB outside what the take read (missed), by the copy's home"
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
            "cpu newer direct missed copy"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noted(parts: &[(usize, u64)]) -> Noted {
        let mut n = Noted::default();
        for &(part, seq) in parts {
            n.parts.insert(part, seq);
        }
        n
    }

    #[test]
    fn a_take_reads_only_what_was_told_or_not_looked_at_lately() {
        let mut seen = HashMap::new();
        let at = 0x100_0000;
        let p0 = at / PART;
        // First look: every part.
        let p = plan_with(&mut seen, &Noted::default(), at + 100, at + 3 * PART, 5, 10, &[]);
        assert_eq!(p.read, [(at + 100, at + 3 * PART)]);
        assert_eq!((p.first, p.noted), (3, 0));
        // Nothing told since: nothing read.
        let n = noted(&[(p0, 4), (p0 + 1, 5)]);
        assert!(plan_with(&mut seen, &n, at + 100, at + 3 * PART, 9, 10, &[]).read.is_empty());
        // The middle part told after the look.
        let n = noted(&[(p0 + 1, 10)]);
        let p = plan_with(&mut seen, &n, at + 100, at + 3 * PART, 12, 11, &[]);
        assert_eq!(p.read, [(at + PART, at + 2 * PART)]);
        assert_eq!((p.first, p.noted), (0, 1));
        assert!(plan_with(&mut seen, &n, at + 100, at + 3 * PART, 13, 12, &[]).read.is_empty());
        // Not looked at for longer than notes are kept for it: read again.
        let f = 12 + KEEP_FRAMES + 1;
        let p = plan_with(&mut seen, &n, at + 100, at + 3 * PART, 14, f, &[]);
        assert_eq!(p.first, 3);
        // More of the first part than was looked at, nothing told: read, and
        // the look grows.
        assert_eq!(plan_with(&mut seen, &n, at, at + PART, 15, f, &[]).read, [(at, at + PART)]);
        assert!(plan_with(&mut seen, &n, at, at + PART, 16, f, &[]).read.is_empty());
    }

    #[test]
    fn heap_slots_told_or_not_taken_yet_are_read_alone() {
        let mut seen = HashMap::new();
        let at = 0x200_0000;
        let mut n = Noted::default();
        plan_with(&mut seen, &n, at, at + 2 * PART, 1, 1, &[]);
        slots_into(&mut n, at + 64, 40, 2);
        let live = [(at + PART + 32, at + PART + 64), (at + 3 * PART, at + 3 * PART + 32)];
        let p = plan_with(&mut seen, &n, at, at + 2 * PART, 3, 1, &live);
        // Slots 2 and 3 of the first part (told), slot 1 of the second (not
        // taken yet); nothing else.
        assert_eq!(p.read, [(at + 64, at + 128), (at + PART + 32, at + PART + 64)]);
        assert_eq!(p.slot_bytes, 96);
        // Told before this look: not again.
        assert!(plan_with(&mut seen, &n, at, at + 2 * PART, 4, 1, &[]).read.is_empty());
    }

    #[test]
    fn landed_dwords_are_left_out_and_others_taken() {
        let mut l = Landings::new(4);
        let at = 0x20_0000 + PART - 8;
        l.put(at, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(l.pages(), 2);
        let mut title = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0];
        // The CPU wrote one byte of the third dword since.
        title[9] = 99;
        let (take, left) = l.not_landed(at, &title, &[(0, 20)]);
        assert_eq!(take, [(8, 4), (16, 4)]);
        assert_eq!(left, 12);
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
        assert!(l.get(0).is_some());
        l.put(0, &[8]);
        l.put(3 * PART, &[7]);
        l.put(4 * PART, &[7]);
        assert!(l.get(1).is_none());
        assert_eq!(l.get(0).map(|p| p.bytes[0]), Some(8));
        assert_eq!(l.pages(), 4);
    }

    #[test]
    fn keepers_say_whose_memory_a_landing_lies_over() {
        let mut k = Keepers::new();
        keep_into(&mut k, 7, 0x10_0000, 0x10_0100, 10);
        let page = 0x10_0000 / PAGE;
        assert_eq!(keepers_in(&k, 7, page, 10), (false, true));
        assert_eq!(keepers_in(&k, 8, page, 10), (true, false));
        assert_eq!(keepers_in(&k, 0, page, 12), (true, false));
        // Stood two frames.
        assert_eq!(keepers_in(&k, 0, page, 13), (false, false));
        assert_eq!(keepers_in(&k, 0, page + 1, 10), (false, false));
    }

    #[test]
    fn the_check_counts_what_lies_outside_the_reads() {
        let read = [(100, 200), (300, 400)];
        assert_eq!(outside(&[(150, 250)], &read), [(200, 250)]);
        assert_eq!(outside(&[(0, 50), (180, 320)], &read), [(0, 50), (200, 300)]);
        assert!(outside(&[(100, 200)], &read).is_empty());
        assert_eq!(outside(&[(50, 450)], &read), [(50, 100), (200, 300), (400, 450)]);
    }
    #[test]
    fn a_note_is_told_at_the_other_addresses_of_its_pages() {
        let p = 0x50_0000;
        // Page p is shown at q and r too; page p + PAGE nowhere else.
        let (q, r) = (0x90_0000, 0xa0_0000);
        let shown = vec![(p, vec![q, r])];
        assert_eq!(at_aliases(p + 0x100, 0x20, &shown), [(q + 0x100, 0x20), (r + 0x100, 0x20)]);
        // Across into a page shown nowhere else: only its first part.
        assert_eq!(at_aliases(p + PAGE - 0x10, 0x30, &shown), [(q + PAGE - 0x10, 0x10), (r + PAGE - 0x10, 0x10)]);
        assert!(at_aliases(p + PAGE, 0x30, &shown).is_empty());
        assert!(at_aliases(p - 0x30, 0x30, &shown).is_empty());
        // Two pages, each with its own other address.
        let shown = vec![(p, vec![q]), (p + PAGE, vec![r])];
        assert_eq!(at_aliases(p + PAGE - 8, 16, &shown), [(q + PAGE - 8, 8), (r, 8)]);
    }
}
