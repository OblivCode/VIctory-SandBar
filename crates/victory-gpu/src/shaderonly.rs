//! Host copies that only shaders write, no longer asked about
//! (`VICTORY_UNWATCH_SHADER_ONLY=1`; off by default, and then nothing here
//! runs).
//!
//! Every refresh of a watched copy asks what the title's CPU wrote of it
//! (`crate::watch::writes`) and copies what that says. The unwatch census
//! (`crate::unwatch`, city save, RT on, `VICTORY_WC_NO_BACK=1`, 2026-12-03)
//! found 114 watched copies, 294.6 MB, that shaders write and the CPU was
//! never seen to write after the copy's first asking, all of them copies in
//! the card's memory of write-combined title memory outside the card pools:
//! ~450 refreshes (12 MB, 14 ms) and ~305 askings (9.5 ms) a frame went to
//! them.
//!
//! Such a copy, once it has been so for [`after`] frames (counted from the
//! later of the first shader write declared and the copy's first asking,
//! `VICTORY_UNWATCH_SHADER_ONLY_AFTER`, 120 by default), stops being asked
//! about and refreshed: what the card holds is the truth. Which copies, as
//! the census judges them ([`Seen::judge`]):
//! - no copy in place, not parted, in the card's memory (`Shadow::card`),
//!   not mapped, of write-combined title memory, not over a card pool's
//!   front, not memory its owner tells the writes of (`crate::watch::own`);
//! - its memory is write-watched (the kernel answers for it, not the guards);
//! - shaders were declared to write it (`Shadow::note_shader_wrote`);
//! - every page the copy's askings found written after its first asking was
//!   one a landing went into since the copy last looked (the census's rule:
//!   our copy-back is reported as a write too), none the CPU's.
//!
//! A trip-wire keeps that safe: the copy's blocks (64 KiB, the whole ones
//! its range touches) are made read-only by the guards' own means
//! (`crate::watch::trip_arm`), so the first write to them faults into the
//! guards' handler, which opens the block and notes the trip-wire sprung;
//! our own writes there (landings, file reads, frees) open the block as they
//! open any guarded one, and are noted so too. The copy looks at its
//! trip-wire (bits, no lock) wherever a refresh would have begun; sprung,
//! it is taken away, and the copy is asked about and refreshed as before,
//! for good. Nothing written in between is lost: the kernel's write watch
//! goes on keeping the written pages, and the journal what other copies'
//! askings found, so the next asking reports every page written since the
//! copy last took it, and the refresh copies those, as any refresh does.
//! (Not the whole copy: with `VICTORY_WC_NO_BACK` what shaders wrote is on
//! the card alone, and taking the rest from title memory would put older
//! bytes over it.)
//!
//! Before the trip-wire is armed the copy is refreshed whole, after the
//! blocks are read-only: what the CPU wrote before is taken, and what it
//! writes after faults.
//!
//! shortcut: a trip-wire covers whole 64 KiB blocks, so a write next to the
//! copy in its first or last block springs it too. Memory the title makes
//! writable again itself (its own `VirtualProtect`) is not seen; view guards
//! have the same blind spot.
//!
//! Every 5 s, once a copy was let go, one line: the copies and MB let go
//! now, how many were let go and sprung since the start, and the trips since
//! the last line (address and bytes). Diagnostics builds also say each copy
//! let go.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

/// `VICTORY_UNWATCH_SHADER_ONLY=1`.
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_UNWATCH_SHADER_ONLY")
}

/// Frames a copy is looked at before it is let go
/// (`VICTORY_UNWATCH_SHADER_ONLY_AFTER`; [`AFTER`] by default).
pub(crate) fn after() -> u64 {
    static AFTER_FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *AFTER_FRAMES.get_or_init(|| {
        std::env::var("VICTORY_UNWATCH_SHADER_ONLY_AFTER").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AFTER)
    })
}

/// Two seconds at 60 fps, some six in the city at ~20.
const AFTER: u64 = 120;

/// Looked at: asked about and refreshed as ever.
const WATCHING: u8 = 0;
/// Its trip-wire being armed (by one thread; refreshed as ever).
const ARMING: u8 = 1;
/// Let go: not asked about, not refreshed, while the trip-wire stands.
const ARMED: u8 = 2;
/// Asked about and refreshed as ever, for good: not such a copy, the CPU was
/// seen writing it, or its trip-wire sprung.
const NEVER: u8 = 3;

/// What a copy's askings found, as the census judges it
/// (`crate::unwatch`'s `Entry::judge`), by page of the copy.
struct Seen {
    /// The first asking's number: what was written before it is not
    /// counted (the title filled the buffer before anything used it).
    base: u64,
    /// The frames of the first asking and of the last.
    first: u64,
    looked: u64,
    /// The copy's first page.
    page0: usize,
    /// For each page, the asking that last found it written, as judged.
    pages: Vec<u64>,
    /// A write was judged the CPU's.
    cpu: bool,
}

impl Seen {
    fn new(page0: usize, pages: usize, now: u64, frame: u64) -> Seen {
        Seen { base: now.max(1), first: frame, looked: frame, page0, pages: vec![0; pages], cpu: false }
    }

    /// An asking's answer (`written`) in `frame`: each page of the copy
    /// reported with a newer asking than last seen is the CPU's write, or a
    /// landing's where `landed(page, since)` says a landing went into it
    /// since frame `since` (when the copy last looked). Pages written before
    /// the first asking are not counted.
    fn judge(&mut self, written: &[(usize, u64)], frame: u64, landed: impl Fn(usize, u64) -> bool) {
        for &(page, asking) in written {
            if asking <= self.base {
                continue;
            }
            let Some(seen) = page.checked_sub(self.page0).and_then(|at| self.pages.get_mut(at)) else {
                continue;
            };
            if *seen == asking {
                continue;
            }
            *seen = asking;
            if !landed(page, self.looked) {
                self.cpu = true;
            }
        }
        self.looked = frame;
    }
}

/// Whether a copy shaders first wrote in frame `shader` (0: not yet) and
/// that was first asked about in frame `first` has been looked at for
/// `after` frames by frame `now`.
fn settled(now: u64, shader: u64, first: u64, after: u64) -> bool {
    shader != 0 && now.saturating_sub(shader.max(first)) >= after
}

/// A copy's state here (`Shadow::unwatch`).
#[derive(Default)]
pub(crate) struct Track {
    state: AtomicU8,
    /// The frame shaders were first declared to write the copy (0: not yet).
    shader: AtomicU64,
    /// Made at the first asking looked at.
    seen: Mutex<Option<Box<Seen>>>,
    /// Let go as a view copy (no trip-wire; the journal says when it must be
    /// refreshed). Set before [`ARMED`], never cleared.
    view: AtomicBool,
}

impl Track {
    /// Whether the copy is let go: not asked about, not refreshed.
    #[inline]
    pub(crate) fn armed(&self) -> bool {
        self.state.load(Ordering::Acquire) == ARMED
    }

    /// Shaders are declared to write the copy.
    pub(crate) fn shader_wrote(&self) {
        if self.state.load(Ordering::Relaxed) == WATCHING && self.shader.load(Ordering::Relaxed) == 0 {
            let _ = self.shader.compare_exchange(0, crate::frame::current().max(1), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// The copy (pages `page0` on, `pages` of them) asked: `now` and
    /// `written` as `crate::watch::writes` gave them. `candidate` says,
    /// at the first asking, whether it is a copy that could be let go at all.
    pub(crate) fn asked(&self, page0: usize, pages: usize, now: u64, written: &[(usize, u64)], candidate: impl FnOnce() -> bool) {
        if !matches!(self.state.load(Ordering::Relaxed), WATCHING | ARMING) {
            return;
        }
        let frame = crate::frame::current();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let Some(seen) = seen.as_mut() else {
            if candidate() {
                *seen = Some(Box::new(Seen::new(page0, pages, now, frame)));
            } else {
                self.state.store(NEVER, Ordering::Release);
            }
            return;
        };
        seen.judge(written, frame, |page, since| {
            crate::watch::landed_lately(page * crate::watch::PAGE, crate::watch::PAGE, frame.saturating_sub(since) + 1)
        });
        if seen.cpu {
            // (An arming thread finds it so itself.)
            let _ = self.state.compare_exchange(WATCHING, NEVER, Ordering::AcqRel, Ordering::Relaxed);
        }
    }

    /// Whether the copy has been looked at long enough, with nothing but
    /// shaders seen writing it.
    pub(crate) fn ready(&self) -> bool {
        if self.state.load(Ordering::Relaxed) != WATCHING {
            return false;
        }
        let shader = self.shader.load(Ordering::Relaxed);
        if shader == 0 {
            return false;
        }
        let seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.as_ref().is_some_and(|seen| !seen.cpu && settled(crate::frame::current(), shader, seen.first, after()))
    }

    /// Whether the CPU was seen writing the copy.
    pub(crate) fn cpu_seen(&self) -> bool {
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|seen| seen.cpu)
    }

    /// This thread arms the copy's trip-wire (no other does).
    pub(crate) fn begin_arm(&self) -> bool {
        self.state.compare_exchange(WATCHING, ARMING, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }

    /// Armed: let go.
    pub(crate) fn arm_done(&self) {
        self.state.store(ARMED, Ordering::Release);
        // (Nothing more is judged.)
        *self.seen.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Armed as a view copy: let go while the journal notes nothing in it.
    pub(crate) fn arm_view(&self) {
        self.view.store(true, Ordering::Relaxed);
        self.arm_done();
    }

    /// Whether the copy was let go as a view copy.
    #[inline]
    pub(crate) fn view(&self) -> bool {
        self.view.load(Ordering::Relaxed)
    }

    /// Asked about and refreshed as ever, for good.
    pub(crate) fn never(&self) {
        self.state.store(NEVER, Ordering::Release);
        *self.seen.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// The trip-wire sprung: whether this thread is the one to take it away.
    pub(crate) fn trip(&self) -> bool {
        self.state.compare_exchange(ARMED, NEVER, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }
}

/// Copies let go now and their bytes; let go since the start, sprung since
/// the start, let go when the copy went; view copies let go since the start;
/// since the last line, refreshes of view copies let go that were left out
/// and that went on (the journal noted something in them).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Trips since the last line: address, bytes (the first [`TRIPS_KEPT`]).
static TRIPS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
const TRIPS_KEPT: usize = 16;

/// `[start, start + len)`'s copy was let go (`view`: a view copy, without
/// a trip-wire).
pub(crate) fn armed(start: u64, len: u64, view: bool) {
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(len, Ordering::Relaxed);
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    if view {
        COUNTS[5].fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    tracing::info!(
        address = format_args!("{start:#x}"),
        bytes = len,
        frame = crate::frame::current(),
        view,
        "unwatch shader-only (VICTORY_UNWATCH_SHADER_ONLY): a copy shaders alone write is no longer asked about or \
         refreshed; its blocks are a trip-wire (a view copy: refreshed only where the journal notes a write)"
    );
    #[cfg(not(feature = "diagnostics"))]
    let _ = (start, view);
    tick();
}

/// A refresh of a view copy let go: left out (`held`), or gone on with.
#[inline]
pub(crate) fn view_refresh(held: bool) {
    COUNTS[if held { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
}

/// `[start, start + len)`'s trip-wire sprung: it is asked about again.
pub(crate) fn tripped(start: u64, len: u64) {
    COUNTS[0].fetch_sub(1, Ordering::Relaxed);
    COUNTS[1].fetch_sub(len, Ordering::Relaxed);
    COUNTS[3].fetch_add(1, Ordering::Relaxed);
    let mut trips = TRIPS.lock().unwrap_or_else(|e| e.into_inner());
    if trips.len() < TRIPS_KEPT {
        trips.push((start, len));
    }
}

/// A copy let go went.
pub(crate) fn gone(len: u64) {
    COUNTS[0].fetch_sub(1, Ordering::Relaxed);
    COUNTS[1].fetch_sub(len, Ordering::Relaxed);
    COUNTS[4].fetch_add(1, Ordering::Relaxed);
}

/// Every 5 s, once a copy was let go: the line.
pub(crate) fn tick() {
    const SECS: u64 = 5;
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(SECS);
    if COUNTS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let secs = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let next = NEXT.load(Ordering::Relaxed);
    if secs < next || NEXT.compare_exchange(next, secs + SECS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let trips = std::mem::take(&mut *TRIPS.lock().unwrap_or_else(|e| e.into_inner()));
    let trips_lately: Vec<String> = trips.iter().map(|&(at, n)| format!("{at:#x}+{n:#x}")).collect();
    let n = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    tracing::info!(
        let_go_copies = n(0),
        let_go_mb = format!("{:.1}", n(1) as f64 / 1e6),
        let_go_since_start = n(2),
        sprung_since_start = n(3),
        went_while_let_go = n(4),
        view_copies_since_start = n(5),
        view_refreshes_left_out = COUNTS[6].swap(0, Ordering::Relaxed),
        view_refreshes_taken = COUNTS[7].swap(0, Ordering::Relaxed),
        trips_lately = trips_lately.join(", "),
        "unwatch shader-only (VICTORY_UNWATCH_SHADER_ONLY): copies only shaders write, not asked about or refreshed \
         while their trip-wire stands (view copies: while the journal notes nothing in them; refreshes since the \
         last line)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_before_the_first_asking_and_seen_ones_are_not_judged_again() {
        // Pages 10..14; first asking number 10, pages 11 and 12 written before it.
        let mut seen = Seen::new(10, 4, 10, 100);
        seen.judge(&[(11, 4), (12, 10)], 100, |_, _| false);
        assert!(!seen.cpu);
        // The same write reported again with a landing in it: not judged.
        seen.judge(&[(11, 4), (12, 10)], 101, |_, _| panic!("judged again"));
        // Page 13 written since, a landing there since the last look: not the CPU's.
        seen.judge(&[(13, 12)], 102, |page, since| {
            assert_eq!((page, since), (13, 101));
            true
        });
        assert!(!seen.cpu);
        seen.judge(&[(13, 12)], 103, |_, _| panic!("judged again"));
        // Pages outside the copy are not its.
        seen.judge(&[(9, 20), (14, 20)], 104, |_, _| panic!("not the copy's"));
        // A newer write to page 13 with no landing: the CPU's.
        seen.judge(&[(13, 21)], 105, |_, since| {
            assert_eq!(since, 104);
            false
        });
        assert!(seen.cpu);
    }

    #[test]
    fn settles_after_the_later_of_shader_write_and_first_asking() {
        assert!(!settled(1000, 0, 1, 120), "no shader write yet");
        assert!(!settled(219, 100, 50, 120));
        assert!(settled(220, 100, 50, 120));
        assert!(!settled(320, 100, 201, 120), "counted from the first asking");
        assert!(settled(321, 100, 201, 120));
        assert!(settled(5, 5, 1, 0));
    }

    #[test]
    fn states_go_one_way() {
        let t = Track::default();
        assert!(!t.armed() && !t.ready(), "nothing seen yet");
        t.shader_wrote();
        assert_ne!(t.shader.load(Ordering::Relaxed), 0);
        // Not a candidate: never.
        t.asked(0, 1, 1, &[], || false);
        assert_eq!(t.state.load(Ordering::Relaxed), NEVER);
        assert!(!t.begin_arm() && !t.trip());

        let t = Track::default();
        t.shader_wrote();
        t.asked(0, 2, 5, &[], || true);
        assert!(t.seen.lock().unwrap().is_some() && !t.cpu_seen());
        assert!(t.begin_arm());
        assert!(!t.begin_arm(), "one thread arms");
        assert!(!t.armed());
        t.arm_done();
        assert!(t.armed());
        // Not looked at while let go.
        t.asked(0, 2, 9, &[(1, 9)], || panic!("not asked"));
        assert!(t.trip() && !t.armed());
        assert!(!t.trip(), "taken away once");
        assert!(!t.begin_arm(), "never again");
    }

    #[test]
    fn a_cpu_write_while_watching_is_for_good() {
        let t = Track::default();
        t.shader_wrote();
        t.asked(4, 2, 5, &[], || true);
        crate::frame::test_advance();
        // Page 5 written after the first asking; the landing look says no
        // landing went there (no landing is noted in tests).
        t.asked(4, 2, 7, &[(5, 7)], || panic!("made already"));
        assert!(t.cpu_seen());
        assert_eq!(t.state.load(Ordering::Relaxed), NEVER);
        assert!(!t.begin_arm());
    }
}
