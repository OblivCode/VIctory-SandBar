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

#[derive(Default, Clone, Copy)]
struct Cost {
    copied: u64,
    refreshes: u64,
    refresh_us: u64,
    askings: u64,
    ask_us: u64,
}

impl Cost {
    fn since(&self, mark: &Cost) -> Cost {
        Cost {
            copied: self.copied - mark.copied,
            refreshes: self.refreshes - mark.refreshes,
            refresh_us: self.refresh_us - mark.refresh_us,
            askings: self.askings - mark.askings,
            ask_us: self.ask_us - mark.ask_us,
        }
    }

    fn add(&mut self, other: &Cost) {
        self.copied += other.copied;
        self.refreshes += other.refreshes;
        self.refresh_us += other.refresh_us;
        self.askings += other.askings;
        self.ask_us += other.ask_us;
    }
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
    fn judge(&mut self, now: u64, written: &[(usize, u64)], frame: u64, landed: impl Fn(usize, u64) -> bool) {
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
            if landed(page, judged.frame) {
                judged.landed = true;
            } else {
                judged.cpu = true;
            }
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
    Facts { kind: "?", wc: false, class: 0, pool: false, owned: false }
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
    entry(key, facts, |e, _| {
        e.cost.askings += 1;
        e.cost.ask_us += us;
        e.judge(now, written, frame, |page, since| {
            crate::watch::landed_lately(page * PAGE, PAGE, frame.saturating_sub(since) + 1)
        });
    });
}

/// The copy `key` was refreshed, its watch state `watched`: `copied` bytes
/// in `us`.
pub(crate) fn refreshed(key: Key, watched: u8, copied: u64, us: u64, facts: impl FnOnce() -> Facts) {
    entry(key, facts, |e, _| {
        e.watched = watched;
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
    for (&(_, len), e) in c.entries.iter_mut() {
        let interval = e.cost.since(&e.mark);
        e.mark = e.cost;
        if e.seen != line {
            continue;
        }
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
    if top {
        say_top(c, secs, frame);
    }
    c.line += 1;
    c.line_frame = frame;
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
        e.judge(10, &[(1, 4), (2, 10)], 100, |_, _| false);
        assert!(e.pages.is_empty() && !e.cpu());
        // Page 3 written since, no landing: the CPU's.
        e.judge(12, &[(1, 4), (2, 10), (3, 12)], 101, |_, _| false);
        assert!(e.cpu() && !e.landed());
        assert_eq!(e.pages[&3].asking, 12);
    }

    #[test]
    fn a_write_with_a_landing_since_the_last_look_is_the_landings() {
        let mut e = entry();
        e.judge(10, &[], 100, |_, _| panic!("nothing to judge"));
        // Page 5 written with a landing in it since frame 100 (the last look).
        e.judge(11, &[(5, 11)], 102, |page, since| {
            assert_eq!((page, since), (5, 100));
            true
        });
        assert!(e.landed() && !e.cpu());
        // The same write reported again later is not judged again (the
        // landing is long gone by then).
        e.judge(20, &[(5, 11)], 200, |_, _| panic!("judged again"));
        assert!(!e.cpu());
        // A newer write with no landing since frame 102: the CPU's.
        e.judge(21, &[(5, 21)], 201, |_, since| {
            assert_eq!(since, 102);
            false
        });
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
        e.judge(1, &[], 0, |_, _| false);
        e.judge(2, &[(1, 2)], 1, |_, _| false);
        assert_eq!(e.shader_on_cpu(), 16);
        assert_eq!(class_of(e.shader_bytes(), e.cpu()) as usize, Class::Both as usize);
    }
}
