//! Diagnostic (`VICTORY_UNWATCH_CENSUS=1`, diagnostics builds; off by
//! default): which watched host copies of title memory could stop being
//! watched, sized. Changes nothing the run does.
//!
//! Every refresh of a watched copy asks what the title's CPU wrote of it
//! (`crate::watch::writes`: the journal, the kernel's write watch or the
//! guards) and copies what that says. Memory already outside those askings:
//! the arena and `crate::memory`'s (their owner tells its writes,
//! `watch::own`), card pools (the driver's mapping), copies in place
//! (`Shadow::placed`) and Bink's planes. A copy that shaders write and the
//! CPU never does needs neither the asking nor the copy its answers make:
//! this counts how many megabytes of copies are like that, and what their
//! refreshes cost.
//!
//! Per copy, by its title range (a parted copy by part; a copy let go and
//! made again over the same range goes on in the same entry), since the run
//! began:
//! - the bytes shaders were declared to write (`Shadow::shader_writes`,
//!   `Shadow::gpu_writes`, the ranges `crate::rtcard` notes), their union;
//! - the 64 KiB pages the CPU was seen writing: a page the asking reports
//!   written with an asking number other than the one it had at the copy's
//!   last look. Pages written before the copy's first asking are not
//!   counted (the title filled the buffer before anything used it).
//! - the refreshes' bytes copied and time, the askings and their time.
//!
//! What our copy-back puts into title memory (a landing, `crate::land`) is
//! reported by the asking as a write too. Each landing stamps its 4 KiB
//! pages with the frame (`watch::landed_direct`, `watch::landed_beside`);
//! a page whose reported write is new since the copy last looked at it, and
//! that a landing stamped since then, is counted as landed, not as the
//! CPU's.
//!
//! shortcut: a CPU write to a page that a landing also wrote since the last
//! look is counted as the landing's (`landed` in the lines says how many
//! copies have such pages: their "no CPU write" is less sure). The pages are
//! 64 KiB and may reach past the copy's ends, so a write beside the copy in
//! the same page counts as the copy's. Copies of the same memory (windows
//! over buffers) are each counted, so the totals may count memory twice.
//!
//! Every 5 s one line ("unwatch census"): the copies refreshed since the
//! last line that are watched, by class: shaders write and the CPU does not
//! ("could go unwatched"), both, the CPU alone, neither; with the refresh
//! bytes and askings a frame the first set caused. At 60 s, and every 60 s
//! after (runs are stopped by killing the process, so the last one is the
//! one at exit), the 20 "could go unwatched" copies whose refreshes copied
//! most ("unwatch census top").

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::rtcard::Spans;
use crate::watch::PAGE;

/// Shadow's watch states (`Shadow::watched`).
const WATCHED: u8 = 1;
const NOT_WATCHED: u8 = 2;
const GUARDED: u8 = 3;

/// Seconds between lines, and between lists of the top copies.
const LINE_SECS: u64 = 5;
const TOP_SECS: u64 = 60;
const TOP: usize = 20;

/// `VICTORY_UNWATCH_CENSUS=1`.
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_UNWATCH_CENSUS")
}

/// What a copy is, found once, when it is first seen.
pub(crate) struct Facts {
    /// The copy counter's kind (`Shadow::landing_class`).
    pub(crate) kind: &'static str,
    pub(crate) wc: bool,
    /// The memory class most of it is in (`crate::shadow::mem_class`).
    pub(crate) class: usize,
    /// Title memory in a card pool (`crate::cardpool::in_front`).
    pub(crate) pool: bool,
    /// Memory its owner tells the writes of (`crate::watch::own`).
    pub(crate) owned: bool,
    /// What shaders write in it stays on the card (`VICTORY_WC_NO_BACK`'s
    /// rule): it is not landed from this copy.
    pub(crate) left: bool,
    /// Title memory in views (`MEM_MAPPED`, xmem's physical pages).
    pub(crate) view: bool,
    /// Where its memory lives ([`home`]).
    pub(crate) home: usize,
    /// The start of the allocation (or view) its first byte lies in.
    pub(crate) alloc: usize,
}

/// Where a copy's title memory lives, for the "unwatch census where" line:
/// in front of a card pool (the card's memory at the title's addresses),
/// a `VICTORY_WC_BAR` copy (one buffer in card memory the CPU maps), the
/// arena or memory whose owner tells its writes, write-combined title memory
/// in xmem's views of physical pages (`MEM_MAPPED`), write-combined title
/// memory xmem allocated as private memory (`XMemVirtualAlloc`), memory the
/// CPU reaches cached (coherent, non-coherent, CPU-only), GPU read-only
/// memory, and the rest (no protection known).
pub(crate) mod home {
    pub(crate) const CARD_POOL: usize = 0;
    pub(crate) const WC_BAR: usize = 1;
    pub(crate) const ARENA_OWNED: usize = 2;
    pub(crate) const WC_VIEW: usize = 3;
    pub(crate) const WC_PRIVATE: usize = 4;
    pub(crate) const CACHED: usize = 5;
    pub(crate) const GPU_READONLY: usize = 6;
    pub(crate) const OTHER: usize = 7;
    pub(crate) const COUNT: usize = 8;
    pub(crate) const NAMES: [&str; COUNT] =
        ["card_pool", "wc_bar", "arena_owned", "wc_view", "wc_private", "cached", "gpu_readonly", "other"];
}

impl Facts {
    fn card(&self) -> bool {
        self.pool || matches!(self.kind, "carded copy" | "carded window" | "window in card memory mapped")
    }
}

/// A 64 KiB page's writes as judged.
#[derive(Clone, Copy, Default)]
struct Judged {
    /// The asking that last found it written, as last seen.
    asking: u64,
    /// The frame it was last looked at in.
    frame: u64,
    /// A write was judged the CPU's.
    cpu: bool,
    /// A write was judged a landing's.
    landed: bool,
}

/// Ways an asking was answered (`crate::watch::path`), and who noted pages
/// (`crate::watch::source`).
const PATHS: usize = 9;
const SOURCES: usize = 8;

/// A refresh's steps ([`step`]), counted per copy: nanoseconds and bytes.
pub(crate) mod step {
    /// `Rtcard::at_refresh`: the shader-written ranges in the refresh's span.
    pub(crate) const AT_REFRESH_NS: usize = 0;
    /// `Shadow::take_cpu_newer`: title memory read and compared dword by
    /// dword with the CPU's side over kept (shader-written) ranges.
    pub(crate) const CPU_NEWER_NS: usize = 1;
    pub(crate) const CPU_NEWER_COMPARED: usize = 2;
    /// Of those, the bytes found differing (the CPU rewrote them) and taken.
    pub(crate) const CPU_NEWER_DIFFERING: usize = 3;
    /// `Shadow::take_all` (or a whole copy's `copy`): title memory read into
    /// the copy, the bytes, and the bytes of it noted to go to the card.
    pub(crate) const TAKE_NS: usize = 4;
    pub(crate) const TAKE_BYTES: usize = 5;
    pub(crate) const SENT_BYTES: usize = 6;
    /// Of the taking, `Shadow::take_landed` (pages a landing went into).
    pub(crate) const TAKE_LANDED_NS: usize = 7;
    pub(crate) const TAKE_LANDED_BYTES: usize = 8;
    pub(crate) const STEPS: usize = 9;
}
use step::STEPS;

#[derive(Default, Clone, Copy)]
struct Cost {
    copied: u64,
    refreshes: u64,
    refresh_us: u64,
    askings: u64,
    ask_us: u64,
    /// Askings by the way they were answered.
    paths: [u64; PATHS],
    /// Nanoseconds of the askings holding their range, in the kernel's
    /// asking, publishing.
    ask_ns: [u64; 3],
    /// Pages found newly written, by who noted them last; and of those,
    /// the ones judged a landing's.
    noted: [u64; SOURCES],
    noted_landed: [u64; SOURCES],
    /// Bytes refreshes copied of pages the copy never took whole before
    /// (first takings, pages the range holds in part), and of pages written
    /// since it took them.
    fresh: u64,
    again: u64,
    /// The refreshes' steps ([`step`]).
    steps: [u64; STEPS],
}

impl Cost {
    fn since(&self, mark: &Cost) -> Cost {
        let mut out = *self;
        out.copied -= mark.copied;
        out.refreshes -= mark.refreshes;
        out.refresh_us -= mark.refresh_us;
        out.askings -= mark.askings;
        out.ask_us -= mark.ask_us;
        (0..PATHS).for_each(|k| out.paths[k] -= mark.paths[k]);
        (0..3).for_each(|k| out.ask_ns[k] -= mark.ask_ns[k]);
        (0..SOURCES).for_each(|k| {
            out.noted[k] -= mark.noted[k];
            out.noted_landed[k] -= mark.noted_landed[k];
        });
        out.fresh -= mark.fresh;
        out.again -= mark.again;
        (0..STEPS).for_each(|k| out.steps[k] -= mark.steps[k]);
        out
    }

    fn add(&mut self, other: &Cost) {
        self.copied += other.copied;
        self.refreshes += other.refreshes;
        self.refresh_us += other.refresh_us;
        self.askings += other.askings;
        self.ask_us += other.ask_us;
        (0..PATHS).for_each(|k| self.paths[k] += other.paths[k]);
        (0..3).for_each(|k| self.ask_ns[k] += other.ask_ns[k]);
        (0..SOURCES).for_each(|k| {
            self.noted[k] += other.noted[k];
            self.noted_landed[k] += other.noted_landed[k];
        });
        self.fresh += other.fresh;
        self.again += other.again;
        (0..STEPS).for_each(|k| self.steps[k] += other.steps[k]);
    }
}

thread_local! {
    /// Bytes this thread's refresh copied: of pages never taken whole, of
    /// pages written since taken ([`copied`]).
    static COPIED: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// This thread's refresh's steps ([`step`]).
    static STEPS_NOW: std::cell::Cell<[u64; STEPS]> = const { std::cell::Cell::new([0; STEPS]) };
}

/// A step of this thread's refresh: `n` (nanoseconds or bytes) to `k` ([`step`]).
#[inline]
pub(crate) fn step(k: usize, n: u64) {
    let mut all = STEPS_NOW.get();
    all[k] += n;
    STEPS_NOW.set(all);
}

/// This thread's steps, taken (left at zero): for parts of a refresh done on
/// other threads, whose steps are added to the refresh's with [`steps_add`].
pub(crate) fn steps_take() -> [u64; STEPS] {
    STEPS_NOW.replace([0; STEPS])
}

/// Steps done elsewhere, to this thread's refresh.
pub(crate) fn steps_add(other: [u64; STEPS]) {
    let mut all = STEPS_NOW.get();
    (0..STEPS).for_each(|k| all[k] += other[k]);
    STEPS_NOW.set(all);
}

/// A refresh copies `runs` (from, to, whether the pages were taken before).
pub(crate) fn copied(runs: &[(usize, usize, bool)]) {
    let (mut fresh, mut again) = COPIED.get();
    for &(a, b, known) in runs {
        if known {
            again += (b - a) as u64;
        } else {
            fresh += (b - a) as u64;
        }
    }
    COPIED.set((fresh, again));
}

/// A refresh begins on this thread.
pub(crate) fn refresh_began() {
    COPIED.set((0, 0));
    STEPS_NOW.set([0; STEPS]);
}

struct Entry {
    facts: Facts,
    /// The watch state at the last refresh (0: none yet).
    watched: u8,
    /// Declared shader-written, title addresses.
    shader: Spans<()>,
    /// Pages (by number) reported written after the first asking.
    pages: HashMap<usize, Judged>,
    /// The first asking's number (0: not asked yet).
    base: u64,
    /// The frame of the last asking.
    looked: u64,
    cost: Cost,
    /// `cost` at the last line.
    mark: Cost,
    /// The line it was last refreshed or written in.
    seen: u64,
    /// The frame it was first seen in: its costs a frame in the top list
    /// are over the frames since. (Over all frames since the census began,
    /// the menu's and the loading screen's ~50,000 at ~900 fps came before
    /// any of these copies was made, and made their costs ~50 times too
    /// small: the 20 top copies' 0.2 MB a frame against 12 MB for the class,
    /// 2026-12-03.)
    born: u64,
}

impl Entry {
    fn new(facts: Facts, born: u64) -> Self {
        Entry {
            facts,
            born,
            watched: 0,
            shader: Spans::default(),
            pages: HashMap::new(),
            base: 0,
            looked: 0,
            cost: Cost::default(),
            mark: Cost::default(),
            seen: 0,
        }
    }

    /// An asking's answer (`now`, `written`) in `frame`: each page reported
    /// with a newer asking than last seen is the CPU's write, or a
    /// landing's where `landed(page, since)` says a landing went into it
    /// since frame `since` (when the copy last looked at it). Pages written
    /// before the first asking are not counted.
    fn judge(&mut self, now: u64, written: &[(usize, u64)], frame: u64, landed: impl Fn(usize, u64) -> bool, new: &mut Vec<(usize, bool)>) {
        if self.base == 0 {
            self.base = now.max(1);
        }
        let (base, looked) = (self.base, self.looked);
        for &(page, asking) in written {
            if asking <= base {
                continue;
            }
            let judged = self.pages.entry(page).or_insert(Judged { asking: 0, frame: looked, cpu: false, landed: false });
            if judged.asking == asking {
                continue;
            }
            let by_landing = landed(page, judged.frame);
            if by_landing {
                judged.landed = true;
            } else {
                judged.cpu = true;
            }
            new.push((page, by_landing));
            judged.asking = asking;
            judged.frame = frame;
        }
        self.looked = frame;
    }

    fn shader_bytes(&self) -> u64 {
        self.shader.within(0, usize::MAX).map(|(a, b, ())| (b - a) as u64).sum()
    }

    fn cpu(&self) -> bool {
        self.pages.values().any(|j| j.cpu)
    }

    fn landed(&self) -> bool {
        self.pages.values().any(|j| j.landed)
    }

    fn watched(&self) -> bool {
        matches!(self.watched, WATCHED | GUARDED) && !self.facts.owned
    }

    /// Of the shader-written bytes, those in pages the CPU wrote.
    fn shader_on_cpu(&self) -> u64 {
        self.pages
            .iter()
            .filter(|(_, j)| j.cpu)
            .map(|(&p, _)| self.shader.within(p * PAGE, (p + 1) * PAGE).map(|(a, b, ())| (b - a) as u64).sum::<u64>())
            .sum()
    }
}

/// Copies by `(start, len)`.
type Key = (u64, u64);

struct Census {
    entries: HashMap<Key, Entry>,
    /// The line being gathered (counts up from 1).
    line: u64,
    /// The frame of the last line.
    line_frame: u64,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Census) -> T) -> T {
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let census = census.get_or_insert_with(|| {
        let frame = crate::frame::current();
        Census { entries: HashMap::new(), line: 1, line_frame: frame }
    });
    f(census)
}

/// The entry of `key`, made with `facts` if new. `facts` is found outside
/// the census's lock (it takes locks of `crate::shadow`'s).
fn entry<T>(key: Key, facts: impl FnOnce() -> Facts, f: impl FnOnce(&mut Entry, u64) -> T) -> T {
    let known = with(|c| c.entries.contains_key(&key));
    let made = (!known).then(facts);
    with(|c| {
        let line = c.line;
        // (`made` is `None` only for an entry already there: none is removed.)
        let entry = c.entries.entry(key).or_insert_with(|| Entry::new(made.unwrap_or_else(no_facts), crate::frame::current()));
        entry.seen = line;
        f(entry, line)
    })
}

/// Facts for an entry made without them (not reached: see [`entry`]).
fn no_facts() -> Facts {
    Facts { kind: "?", wc: false, class: 0, pool: false, owned: false, left: false, view: false, home: home::OTHER, alloc: 0 }
}

/// Shaders are declared to write `[from, to)` of the copy `key`.
pub(crate) fn shader_wrote(key: Key, from: u64, to: u64, facts: impl FnOnce() -> Facts) {
    if from >= to {
        return;
    }
    entry(key, facts, |e, _| e.shader.assign(from as usize, to as usize, ()));
}

/// The copy `key` asked what was written of `[from, to)`: `now` and
/// `written` as `crate::watch::writes` gave them, `us` the asking's time.
pub(crate) fn asked(key: Key, now: u64, written: &[(usize, u64)], us: u64, facts: impl FnOnce() -> Facts) {
    let frame = crate::frame::current();
    let (how, ns) = crate::watch::asked_how();
    let mut new = Vec::new();
    entry(key, facts, |e, _| {
        e.cost.askings += 1;
        e.cost.ask_us += us;
        e.cost.paths[usize::from(how).min(PATHS - 1)] += 1;
        (0..3).for_each(|k| e.cost.ask_ns[k] += ns[k]);
        e.judge(
            now,
            written,
            frame,
            |page, since| crate::watch::landed_lately(page * PAGE, PAGE, frame.saturating_sub(since) + 1),
            &mut new,
        );
    });
    if new.is_empty() {
        return;
    }
    // (The journal's lock, outside the census's.)
    let pages: Vec<usize> = new.iter().map(|&(page, _)| page).collect();
    let by = crate::watch::noted_by(&pages);
    entry(key, no_facts, |e, _| {
        for (&(_, landed), &by) in new.iter().zip(&by) {
            let k = usize::from(by).min(SOURCES - 1);
            e.cost.noted[k] += 1;
            e.cost.noted_landed[k] += u64::from(landed);
        }
    });
}

/// The copy `key` was refreshed, its watch state `watched`: `copied` bytes
/// in `us`.
pub(crate) fn refreshed(key: Key, watched: u8, copied: u64, us: u64, facts: impl FnOnce() -> Facts) {
    let (fresh, again) = COPIED.get();
    let steps = steps_take();
    entry(key, facts, |e, _| {
        e.watched = watched;
        (0..STEPS).for_each(|k| e.cost.steps[k] += steps[k]);
        e.cost.fresh += fresh;
        e.cost.again += again;
        e.cost.copied += copied;
        e.cost.refreshes += 1;
        e.cost.refresh_us += us;
    });
    tick();
}

/// Seconds since the census began, for the lines' turns.
fn tick() {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    static NEXT_LINE: AtomicU64 = AtomicU64::new(LINE_SECS);
    static NEXT_TOP: AtomicU64 = AtomicU64::new(TOP_SECS);
    let secs = START.get_or_init(Instant::now).elapsed().as_secs();
    let line = NEXT_LINE.load(Ordering::Relaxed);
    if secs < line || NEXT_LINE.compare_exchange(line, secs + LINE_SECS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let top = NEXT_TOP.load(Ordering::Relaxed);
    let top = secs >= top && NEXT_TOP.compare_exchange(top, secs + TOP_SECS, Ordering::Relaxed, Ordering::Relaxed).is_ok();
    with(|c| say(c, secs, top));
}

/// MB.
fn mb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e6)
}

/// The class of a watched copy by what wrote it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    ShaderOnly,
    Both,
    CpuOnly,
    Neither,
}

fn class_of(shader: u64, cpu: bool) -> Class {
    match (shader != 0, cpu) {
        (true, false) => Class::ShaderOnly,
        (true, true) => Class::Both,
        (false, true) => Class::CpuOnly,
        (false, false) => Class::Neither,
    }
}

fn say(c: &mut Census, secs: u64, top: bool) {
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(c.line_frame).max(1);
    let line = c.line;
    // By class: copies, bytes, shader-written bytes, interval's cost; and
    // copies with landed pages.
    let mut count = [0u64; 4];
    let mut bytes = [0u64; 4];
    let mut shader = [0u64; 4];
    let mut cost = [Cost::default(); 4];
    let mut landed = [0u64; 4];
    let (mut not_watched, mut owned, mut unknown) = (0u64, 0u64, 0u64);
    let mut not_watched_cost = Cost::default();
    // Shader-written bytes of "both" copies in pages the CPU never wrote.
    let mut both_shader_free = 0u64;
    // Of the could-unwatch copies, by (left on the card) + 2 (view memory):
    // copies, bytes, bytes refreshes copied this interval.
    let (mut split_count, mut split_bytes, mut split_copied) = ([0u64; 4], [0u64; 4], [0u64; 4]);
    // Every copy refreshed this interval, by group ([`group_of`]): its steps.
    let mut groups = [(0u64, Cost::default()); GROUPS];
    // And by where its memory lives ([`home`]): copies, bytes, cost.
    let mut homes = [(0u64, 0u64, Cost::default()); home::COUNT];
    for (&(_, len), e) in c.entries.iter_mut() {
        let interval = e.cost.since(&e.mark);
        e.mark = e.cost;
        if e.seen != line {
            continue;
        }
        let g = &mut groups[group_of(e)];
        g.0 += u64::from(interval.refreshes != 0);
        g.1.add(&interval);
        let h = &mut homes[e.facts.home.min(home::COUNT - 1)];
        h.0 += 1;
        h.1 += len;
        h.2.add(&interval);
        if e.facts.owned {
            owned += len;
            continue;
        }
        if e.watched == NOT_WATCHED {
            not_watched += len;
            not_watched_cost.add(&interval);
            continue;
        }
        if !e.watched() {
            unknown += len;
            continue;
        }
        let s = e.shader_bytes();
        let k = class_of(s, e.cpu()) as usize;
        if k == Class::ShaderOnly as usize {
            let i = usize::from(e.facts.left) + 2 * usize::from(e.facts.view);
            split_count[i] += 1;
            split_bytes[i] += len;
            split_copied[i] += interval.copied;
        }
        count[k] += 1;
        bytes[k] += len;
        shader[k] += s;
        cost[k].add(&interval);
        landed[k] += u64::from(e.landed());
        if k == Class::Both as usize {
            both_shader_free += s - e.shader_on_cpu().min(s);
        }
    }
    let per_frame = |b: u64| format!("{:.2}", b as f64 / frames as f64 / 1e6);
    let per = |n: u64| format!("{:.1}", n as f64 / frames as f64);
    let total: u64 = bytes.iter().sum();
    let (so, bo, co, no) = (Class::ShaderOnly as usize, Class::Both as usize, Class::CpuOnly as usize, Class::Neither as usize);
    let all_cost = cost.iter().fold(Cost::default(), |mut a, b| {
        a.add(b);
        a
    });
    tracing::info!(
        secs,
        frames,
        watched_mb = mb(total),
        watched_copies = count.iter().sum::<u64>(),
        could_unwatch_mb = mb(bytes[so]),
        could_unwatch_copies = count[so],
        could_unwatch_shader_mb = mb(shader[so]),
        could_unwatch_landed = landed[so],
        both_mb = mb(bytes[bo]),
        both_copies = count[bo],
        both_shader_mb = mb(shader[bo]),
        both_shader_on_clean_pages_mb = mb(both_shader_free),
        cpu_only_mb = mb(bytes[co]),
        cpu_only_copies = count[co],
        neither_mb = mb(bytes[no]),
        neither_copies = count[no],
        could_unwatch_refresh_mb_frame = per_frame(cost[so].copied),
        could_unwatch_refreshes_frame = per(cost[so].refreshes),
        could_unwatch_refresh_ms_frame = format!("{:.2}", cost[so].refresh_us as f64 / frames as f64 / 1e3),
        could_unwatch_askings_frame = per(cost[so].askings),
        could_unwatch_ask_ms_frame = format!("{:.2}", cost[so].ask_us as f64 / frames as f64 / 1e3),
        watched_refresh_mb_frame = per_frame(all_cost.copied),
        watched_refresh_ms_frame = format!("{:.2}", all_cost.refresh_us as f64 / frames as f64 / 1e3),
        watched_askings_frame = per(all_cost.askings),
        watched_ask_ms_frame = format!("{:.2}", all_cost.ask_us as f64 / frames as f64 / 1e3),
        not_watched_mb = mb(not_watched),
        not_watched_refresh_mb_frame = per_frame(not_watched_cost.copied),
        owned_mb = mb(owned),
        unknown_mb = mb(unknown),
        "unwatch census (VICTORY_UNWATCH_CENSUS): watched copies refreshed since the last line, by who wrote them since \
         the run began: could_unwatch = shaders wrote, the CPU never seen to; costs are this interval's, a frame's \
         average"
    );
    // Of the could-unwatch set: how its askings were answered and what they
    // cost, who noted the pages they found newly written, and what its
    // refreshes copied.
    let so_cost = &cost[so];
    let paths: Vec<String> = (1..PATHS)
        .filter(|&k| so_cost.paths[k] != 0)
        .map(|k| format!("{} {:.1}", crate::watch::path::NAMES[k], so_cost.paths[k] as f64 / frames as f64))
        .collect();
    let noted: Vec<String> = (0..SOURCES)
        .filter(|&k| so_cost.noted[k] != 0)
        .map(|k| {
            format!(
                "{} {:.1} ({:.1} landed)",
                crate::watch::source::NAMES[k],
                so_cost.noted[k] as f64 / frames as f64,
                so_cost.noted_landed[k] as f64 / frames as f64
            )
        })
        .collect();
    let ms = |ns: u64| format!("{:.2}", ns as f64 / frames as f64 / 1e6);
    let split = |i: usize| format!("{} copies {} MB, {} MB/frame refreshed", split_count[i], mb(split_bytes[i]), per_frame(split_copied[i]));
    tracing::info!(
        secs,
        frames,
        askings_by_way_frame = paths.join(", "),
        ask_holding_ms_frame = ms(so_cost.ask_ns[0]),
        ask_kernel_ms_frame = ms(so_cost.ask_ns[1]),
        ask_publishing_ms_frame = ms(so_cost.ask_ns[2]),
        new_pages_by_noter_frame = noted.join(", "),
        refresh_fresh_mb_frame = per_frame(so_cost.fresh),
        refresh_again_mb_frame = per_frame(so_cost.again),
        private_landed_back = split(0),
        private_left_on_card = split(1),
        view_landed_back = split(2),
        view_left_on_card = split(3),
        "unwatch census why (VICTORY_UNWATCH_CENSUS): the could_unwatch copies' askings by how they were answered, \
         their time holding the range, in the kernel, publishing; the pages they found newly written by who noted \
         them last (kernel, guards, landed beside, owner, ours = our writes at submission, arena, heap hooks) and how \
         many the census took for a landing's; refresh bytes of pages never taken whole (fresh) and written since \
         taken (again); the set by memory (private/view) and whether this copy's shader writes are landed back"
    );
    say_steps(secs, frames, &groups);
    say_where(secs, frames, &homes);
    if top {
        say_top(c, secs, frame);
        say_cpu_newer_top(c, secs, frame);
        say_wc_regions(c, secs, frame);
    }
    c.line += 1;
    c.line_frame = frame;
}

/// Groups of copies for the steps line: memory (private, view) by where the
/// copy is (the card's memory, the PC's) by who wrote it (shader-only,
/// both, CPU only, neither, and not watched or owned).
const GROUPS: usize = 20;
const GROUP_WRITERS: [&str; 5] = ["shader_only", "both", "cpu_only", "neither", "unwatched"];

fn group_of(e: &Entry) -> usize {
    let writers = if e.facts.owned || !e.watched() { 4 } else { class_of(e.shader_bytes(), e.cpu()) as usize };
    writers + 5 * usize::from(e.facts.card()) + 10 * usize::from(e.facts.view)
}

fn group_name(g: usize) -> String {
    let memory = if g >= 10 { "view" } else { "private" };
    let place = if g % 10 >= 5 { "card" } else { "pc" };
    format!("{memory}/{place}/{}", GROUP_WRITERS[g % 5])
}

/// One line: where the refreshes' time went this interval, a frame's
/// average, per group of copies ([`group_of`]) with refreshes.
fn say_steps(secs: u64, frames: u64, groups: &[(u64, Cost); GROUPS]) {
    let ms = |ns: u64| format!("{:.2}", ns as f64 / frames as f64 / 1e6);
    let mbf = |b: u64| format!("{:.2}", b as f64 / frames as f64 / 1e6);
    let mut parts = Vec::new();
    let mut all = Cost::default();
    for (g, (copies, cost)) in groups.iter().enumerate() {
        if cost.refreshes == 0 {
            continue;
        }
        all.add(cost);
        parts.push(format!("{} [{copies} copies]: {}", group_name(g), steps_of(cost, frames, &ms, &mbf)));
    }
    if parts.is_empty() {
        return;
    }
    tracing::info!(
        secs,
        frames,
        all = steps_of(&all, frames, &ms, &mbf),
        groups = parts.join("; "),
        "unwatch census steps (VICTORY_UNWATCH_CENSUS): the refreshes' time a frame by step, per group \
         (memory/place/writers): refreshes, total ms, asking ms (holding+kernel+publishing; the asking's whole), \
         at_refresh ms, cpu_newer ms with MB compared and MB found differing, take ms with MB taken and MB noted to \
         go to the card (of it take_landed ms and MB), rest = what is left of the refreshes' time (count x mean us)"
    );
}

/// A group's steps, a frame's average.
fn steps_of(c: &Cost, frames: u64, ms: &impl Fn(u64) -> String, mbf: &impl Fn(u64) -> String) -> String {
    use step::*;
    let s = &c.steps;
    let ask_ns = c.ask_us * 1000;
    let counted = ask_ns + s[AT_REFRESH_NS] + s[CPU_NEWER_NS] + s[TAKE_NS];
    let rest_ns = (c.refresh_us * 1000).saturating_sub(counted);
    format!(
        "{:.1} refreshes {} ms, asking {} ({}+{}+{}), at_refresh {}, cpu_newer {} ({} MB compared, {} MB differing), \
         take {} ({} MB, {} MB sent; take_landed {} ms {} MB), rest {} ({:.1} us mean)",
        c.refreshes as f64 / frames as f64,
        ms(c.refresh_us * 1000),
        ms(ask_ns),
        ms(c.ask_ns[0]),
        ms(c.ask_ns[1]),
        ms(c.ask_ns[2]),
        ms(s[AT_REFRESH_NS]),
        ms(s[CPU_NEWER_NS]),
        mbf(s[CPU_NEWER_COMPARED]),
        mbf(s[CPU_NEWER_DIFFERING]),
        ms(s[TAKE_NS]),
        mbf(s[TAKE_BYTES]),
        mbf(s[SENT_BYTES]),
        ms(s[TAKE_LANDED_NS]),
        mbf(s[TAKE_LANDED_BYTES]),
        ms(rest_ns),
        rest_ns as f64 / c.refreshes.max(1) as f64 / 1e3,
    )
}

/// One line: the copies refreshed or asked about this interval by where
/// their memory lives ([`home`]): copies, MB, and their refreshes' cost a
/// frame (refreshes, MB copied, ms in all, of it asking, the card inputs'
/// look and compare, taking).
fn say_where(secs: u64, frames: u64, homes: &[(u64, u64, Cost); home::COUNT]) {
    use step::*;
    let ms = |ns: u64| format!("{:.2}", ns as f64 / frames as f64 / 1e6);
    let parts: Vec<String> = homes
        .iter()
        .enumerate()
        .filter(|(_, h)| h.0 != 0)
        .map(|(k, (copies, bytes, c))| {
            format!(
                "{} [{copies} copies {} MB]: {:.1} refreshes {:.2} MB {} ms (asking {}, at_refresh {}, cpu_newer {} over {:.2} MB, {:.3} MB differing, take {})",
                home::NAMES[k],
                mb(*bytes),
                c.refreshes as f64 / frames as f64,
                c.copied as f64 / frames as f64 / 1e6,
                ms(c.refresh_us * 1000),
                ms(c.ask_us * 1000),
                ms(c.steps[AT_REFRESH_NS]),
                ms(c.steps[CPU_NEWER_NS]),
                c.steps[CPU_NEWER_COMPARED] as f64 / frames as f64 / 1e6,
                c.steps[CPU_NEWER_DIFFERING] as f64 / frames as f64 / 1e6,
                ms(c.steps[TAKE_NS]),
            )
        })
        .collect();
    if parts.is_empty() {
        return;
    }
    tracing::info!(
        secs,
        frames,
        homes = parts.join("; "),
        "unwatch census where (VICTORY_UNWATCH_CENSUS): copies refreshed or asked about since the last line by where \
         their title memory lives (card_pool, wc_bar, arena_owned, wc_view = write-combined in xmem's views of \
         physical pages, wc_private = write-combined XMemVirtualAlloc memory, cached, gpu_readonly, other), a frame's \
         average; copies in place and parted copies are not in the census"
    );
}

/// Write-combined title memory no card pool, `VICTORY_WC_BAR` copy or
/// arena holds ([`home::WC_VIEW`], [`home::WC_PRIVATE`]), by allocation
/// (or view): its size, what kind of memory it is and how it could be put
/// in card memory the CPU maps, and what its copies cost since the run
/// began. The 20 that cost most; with the card memory all of them would
/// take.
fn say_wc_regions(c: &Census, secs: u64, frame: u64) {
    struct Region {
        view: bool,
        copies: u64,
        bytes: u64,
        cost: Cost,
        born: u64,
    }
    let mut regions: HashMap<usize, Region> = HashMap::new();
    for (&(_, len), e) in &c.entries {
        if !matches!(e.facts.home, home::WC_VIEW | home::WC_PRIVATE) {
            continue;
        }
        let r = regions.entry(e.facts.alloc).or_insert(Region {
            view: e.facts.view,
            copies: 0,
            bytes: 0,
            cost: Cost::default(),
            born: e.born,
        });
        r.copies += 1;
        r.bytes += len;
        r.cost.add(&e.cost);
        r.born = r.born.min(e.born);
    }
    let mut all: Vec<(usize, Region, u64)> = regions
        .into_iter()
        .map(|(at, r)| {
            let size = crate::watch::allocation_size(at) as u64;
            (at, r, size)
        })
        .collect();
    let (views, privates) = all.iter().fold((0u64, 0u64), |(v, p), (_, r, size)| if r.view { (v + size, p) } else { (v, p + size) });
    all.sort_by_key(|(at, r, _)| (std::cmp::Reverse(r.cost.refresh_us), *at));
    tracing::info!(
        secs,
        regions = all.len(),
        view_mb = mb(views),
        private_mb = mb(privates),
        card_mb_for_all = mb(views + privates),
        "unwatch census wc regions: write-combined title memory outside card pools, VICTORY_WC_BAR copies and the \
         arena, by allocation (view of xmem physical pages: MEM_MAPPED, XMemMapPhysicalPages; private: \
         XMemVirtualAlloc), the {TOP} whose copies' refreshes took most time since the run began; card_mb_for_all = \
         card memory to back all of them whole"
    );
    for (rank, (at, r, size)) in all.into_iter().take(TOP).enumerate() {
        let frames = frame.saturating_sub(r.born).max(1);
        tracing::info!(
            rank = rank + 1,
            allocation = format_args!("{at:#x}"),
            allocation_mb = mb(size),
            memory = if r.view { "view of xmem physical pages (MEM_MAPPED)" } else { "private (XMemVirtualAlloc)" },
            way_to_card = if r.view {
                "the section's pages: every view of them would map the same card memory (a GPU_UPLOAD heap mapped at each view's address; D3D12 maps a heap once, so views need the host's own mapping of it)"
            } else {
                "a card pool: GPU_UPLOAD heap mapped at the reservation's address (crate::cardpool)"
            },
            copies = r.copies,
            copies_mb = mb(r.bytes),
            refresh_ms_frame = format!("{:.3}", r.cost.refresh_us as f64 / frames as f64 / 1e3),
            refresh_mb_frame = format!("{:.3}", r.cost.copied as f64 / frames as f64 / 1e6),
            refreshes_frame = format!("{:.2}", r.cost.refreshes as f64 / frames as f64),
            cpu_newer_differing_kb_frame = format!("{:.1}", r.cost.steps[step::CPU_NEWER_DIFFERING] as f64 / frames as f64 / 1e3),
            frames,
            "unwatch census wc region"
        );
    }
}

/// The 20 copies whose kept (shader-written) ranges `take_cpu_newer` found
/// most bytes differing in since the run began: where the CPU rewrites
/// what shaders write.
fn say_cpu_newer_top(c: &Census, secs: u64, frame: u64) {
    use step::*;
    let mut all: Vec<(&Key, &Entry)> = c.entries.iter().filter(|(_, e)| e.cost.steps[CPU_NEWER_COMPARED] != 0).collect();
    let total = all.len();
    let differing: u64 = all.iter().map(|(_, e)| e.cost.steps[CPU_NEWER_DIFFERING]).sum();
    all.sort_by_key(|(k, e)| (std::cmp::Reverse(e.cost.steps[CPU_NEWER_DIFFERING]), std::cmp::Reverse(e.cost.steps[CPU_NEWER_NS]), k.0));
    tracing::info!(
        secs,
        copies_compared = total,
        differing_mb_since_start = mb(differing),
        "unwatch census cpu_newer top: the {TOP} copies take_cpu_newer found most bytes differing in (the CPU \
         rewrote shader-written ranges), and the compare's cost (a frame: over the frames since each was first seen)"
    );
    for (rank, (&(start, len), e)) in all.into_iter().take(TOP).enumerate() {
        let frames = frame.saturating_sub(e.born).max(1);
        let s = &e.cost.steps;
        tracing::info!(
            rank = rank + 1,
            address = format_args!("{start:#x}"),
            size_mb = mb(len),
            group = group_name(group_of(e)),
            kind = e.facts.kind,
            wc = e.facts.wc,
            left_on_card = e.facts.left,
            shader_mb = mb(e.shader_bytes()),
            compared_mb_frame = format!("{:.3}", s[CPU_NEWER_COMPARED] as f64 / frames as f64 / 1e6),
            differing_kb_frame = format!("{:.1}", s[CPU_NEWER_DIFFERING] as f64 / frames as f64 / 1e3),
            differing_mb_since_start = mb(s[CPU_NEWER_DIFFERING]),
            cpu_newer_ms_frame = format!("{:.3}", s[CPU_NEWER_NS] as f64 / frames as f64 / 1e6),
            frames,
            "unwatch census cpu_newer top"
        );
    }
}

/// The 20 watched copies shaders write and the CPU does not whose
/// refreshes copied most since the run began.
fn say_top(c: &Census, secs: u64, frame: u64) {
    let mut all: Vec<(&Key, &Entry)> = c
        .entries
        .iter()
        .filter(|(_, e)| e.watched() && class_of(e.shader_bytes(), e.cpu()) == Class::ShaderOnly)
        .collect();
    let total = all.len();
    all.sort_by_key(|(k, e)| (std::cmp::Reverse(e.cost.copied), std::cmp::Reverse(k.1)));
    tracing::info!(secs, copies = total, "unwatch census top: the {TOP} watched copies shaders write and the CPU was never seen to, by bytes refreshes copied since the run began (costs a frame: over the frames since each was first seen)");
    for (rank, (&(start, len), e)) in all.into_iter().take(TOP).enumerate() {
        let frames = frame.saturating_sub(e.born).max(1);
        tracing::info!(
            rank = rank + 1,
            address = format_args!("{start:#x}"),
            size_mb = mb(len),
            kind = e.facts.kind,
            class = crate::shadow::mem_class::NAMES.get(e.facts.class).copied().unwrap_or("?"),
            wc = e.facts.wc,
            card = e.facts.card(),
            pool = e.facts.pool,
            guarded = e.watched == GUARDED,
            shader_mb = mb(e.shader_bytes()),
            landed = e.landed(),
            refresh_mb_frame = format!("{:.3}", e.cost.copied as f64 / frames as f64 / 1e6),
            refreshes_frame = format!("{:.2}", e.cost.refreshes as f64 / frames as f64),
            askings_frame = format!("{:.2}", e.cost.askings as f64 / frames as f64),
            ask_us_frame = format!("{:.1}", e.cost.ask_us as f64 / frames as f64),
            frames,
            "unwatch census top"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry() -> Entry {
        Entry::new(no_facts(), 0)
    }

    #[test]
    fn writes_before_the_first_asking_and_seen_ones_are_not_counted_again() {
        let mut e = entry();
        // First asking (number 10): pages 1 and 2 written before it.
        e.judge(10, &[(1, 4), (2, 10)], 100, |_, _| false, &mut Vec::new());
        assert!(e.pages.is_empty() && !e.cpu());
        // Page 3 written since, no landing: the CPU's.
        e.judge(12, &[(1, 4), (2, 10), (3, 12)], 101, |_, _| false, &mut Vec::new());
        assert!(e.cpu() && !e.landed());
        assert_eq!(e.pages[&3].asking, 12);
    }

    #[test]
    fn a_write_with_a_landing_since_the_last_look_is_the_landings() {
        let mut e = entry();
        e.judge(10, &[], 100, |_, _| panic!("nothing to judge"), &mut Vec::new());
        // Page 5 written with a landing in it since frame 100 (the last look).
        e.judge(11, &[(5, 11)], 102, |page, since| {
            assert_eq!((page, since), (5, 100));
            true
        }, &mut Vec::new());
        assert!(e.landed() && !e.cpu());
        // The same write reported again later is not judged again (the
        // landing is long gone by then).
        e.judge(20, &[(5, 11)], 200, |_, _| panic!("judged again"), &mut Vec::new());
        assert!(!e.cpu());
        // A newer write with no landing since frame 102: the CPU's.
        e.judge(21, &[(5, 21)], 201, |_, since| {
            assert_eq!(since, 102);
            false
        }, &mut Vec::new());
        assert!(e.cpu());
    }

    #[test]
    fn shader_bytes_on_cpu_pages_and_classes() {
        let mut e = entry();
        e.shader.assign(0, PAGE + 16, ());
        e.shader.assign(8, 32, ());
        e.shader.assign(3 * PAGE, 3 * PAGE + 100, ());
        assert_eq!(e.shader_bytes(), (PAGE + 16 + 100) as u64);
        assert_eq!(class_of(e.shader_bytes(), e.cpu()) as usize, Class::ShaderOnly as usize);
        e.judge(1, &[], 0, |_, _| false, &mut Vec::new());
        e.judge(2, &[(1, 2)], 1, |_, _| false, &mut Vec::new());
        assert_eq!(e.shader_on_cpu(), 16);
        assert_eq!(class_of(e.shader_bytes(), e.cpu()) as usize, Class::Both as usize);
    }
}
