//! What the title's mappings into the arena show (`VICTORY_ARENA_REMAP_STATS=1`,
//! off by default; a measurement): for each 64 KiB page mapped there, whether
//! its physical page (section, offset) was shown in the arena before, at the
//! same address or another, or never. A page the arena showed before needs no
//! bytes sent if the card's copy of it is keyed by the physical page and
//! nothing wrote it meanwhile; one never shown does.
//!
//! Every 5 s a line: pages a second by kind, with their MB a second, and how
//! many of the pages mapped were also shown outside the arena at that moment
//! (the title's other views of the same memory, whose CPU stores would have to
//! reach the card's copy).
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const PAGE: usize = 64 << 10;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ARENA_REMAP_STATS").is_some_and(|v| v == "1"))
}

/// The arena as these stats see it, `(at, end)`: the first big placeholder
/// with GPU protection, as `super::arena_reserved` takes it, but kept here so
/// that counting does not take the arena from the guards.
static RANGE: OnceLock<(usize, usize)> = OnceLock::new();

/// The title reserved a placeholder (`super::arena_reserved`'s arguments).
pub(crate) fn reserved(at: usize, len: usize, protect: u32) {
    if on() && at != 0 && len >= super::SMALLEST && protect & 0xf800 != 0 {
        let _ = RANGE.set((at, at + len));
    }
    if on() && at != 0 && (2usize << 30..=8usize << 30).contains(&len) {
        let _ = POOL_RANGE.set((at, at + len));
    }
}

/// The title's page pool (the first placeholder of 2-8 GiB): whether a page
/// it maps there was there before at the same address, at another, or never.
static POOL_RANGE: OnceLock<(usize, usize)> = OnceLock::new();
static POOL_LAST: Mutex<Option<HashMap<(usize, u64), usize>>> = Mutex::new(None);
const POOL_NAMES: [&str; 3] = ["new", "same_address", "other_address"];
static POOL_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn pool_range() -> Option<(usize, usize)> {
    POOL_RANGE.get().copied()
}

/// The title mapped `[at, at + len)` of its page pool as `section` from `offset`.
pub(crate) fn pool_mapped(at: usize, len: usize, section: usize, offset: u64) {
    let mut last = POOL_LAST.lock().unwrap();
    let last = last.get_or_insert_with(HashMap::new);
    for k in 0..len.div_ceil(PAGE) {
        let (here, off) = (at + k * PAGE, offset + (k * PAGE) as u64);
        let kind = match last.insert((section, off), here) {
            None => 0,
            Some(was) if was == here => 1,
            Some(_) => 2,
        };
        POOL_COUNTS[kind].fetch_add(1, Relaxed);
    }
}

pub(crate) fn range() -> Option<(usize, usize)> {
    RANGE.get().copied()
}

/// Kinds of pages counted.
const NEW: usize = 0;
const SAME_PLACE: usize = 1;
const MOVED: usize = 2;
const ALSO_OUTSIDE: usize = 3;
/// Of the pages back: their bytes the same as when last mapped into the
/// arena, or changed (an upper bound on what a card copy kept by the
/// physical page would have to be sent again: it also counts writes the
/// writers' notices send anyway while the page is in the arena).
const BACK_SAME_BYTES: usize = 4;
const BACK_CHANGED: usize = 5;
const UNREADABLE: usize = 6;
/// Of the pages also shown outside: in the title's pool that is mirrored on
/// the card (`VICTORY_POOL_MIRROR`), and of those, in tiles of the pool's
/// mirror that have card memory.
const OUTSIDE_IN_POOL: usize = 7;
const OUTSIDE_POOL_ON_CARD: usize = 8;
const NAMES: [&str; 9] = [
    "never_in_arena",
    "back_same_address",
    "back_other_address",
    "also_shown_outside",
    "back_same_bytes",
    "back_bytes_changed",
    "unreadable",
    "outside_in_pool",
    "outside_in_pool_on_card",
];

static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static TOTAL: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// The arena address each physical page was last shown at, and a hash of
/// its bytes then.
static LAST: Mutex<Option<HashMap<(usize, u64), (usize, Option<[u8; 16]>)>>> = Mutex::new(None);
static SINCE: Mutex<Option<Instant>> = Mutex::new(None);
/// Where the outside views lie: pages by the 256 MiB around their address.
static WHERE: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// The title mapped `[at, at + len)` of the arena as `section` from `offset`;
/// `outside(offset)` gives an address outside the arena that shows that page too.
pub(crate) fn mapped(at: usize, len: usize, section: usize, offset: u64, outside: impl Fn(u64) -> Option<usize>) {
    {
        let mut last = LAST.lock().unwrap();
        let last = last.get_or_insert_with(HashMap::new);
        let mut bytes = vec![0u8; PAGE];
        for k in 0..len.div_ceil(PAGE) {
            let (here, off) = (at + k * PAGE, offset + (k * PAGE) as u64);
            let hash = crate::host::read_into(here as *const u8, &mut bytes)
                .then(|| blake3::hash(&bytes).as_bytes()[..16].try_into().expect("16 of 32 bytes"));
            if hash.is_none() {
                COUNTS[UNREADABLE].fetch_add(1, Relaxed);
            }
            let kind = match last.insert((section, off), (here, hash)) {
                None => NEW,
                Some((was, before)) => {
                    match (before, hash) {
                        (Some(a), Some(b)) if a == b => COUNTS[BACK_SAME_BYTES].fetch_add(1, Relaxed),
                        _ => COUNTS[BACK_CHANGED].fetch_add(1, Relaxed),
                    };
                    if was == here { SAME_PLACE } else { MOVED }
                }
            };
            COUNTS[kind].fetch_add(1, Relaxed);
            if let Some(there) = outside(off) {
                COUNTS[ALSO_OUTSIDE].fetch_add(1, Relaxed);
                *WHERE.lock().unwrap().get_or_insert_with(HashMap::new).entry(there >> 28).or_default() += 1;
                if super::mirror::in_pool(there) {
                    COUNTS[OUTSIDE_IN_POOL].fetch_add(1, Relaxed);
                    if super::mirror::pool_on_card(there) {
                        COUNTS[OUTSIDE_POOL_ON_CARD].fetch_add(1, Relaxed);
                    }
                }
            }
        }
    }
    line();
}

fn line() {
    let mut since = SINCE.lock().unwrap();
    let now = Instant::now();
    let start = *since.get_or_insert(now);
    let secs = now.duration_since(start).as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *since = Some(now);
    drop(since);
    let mut parts = String::new();
    for (i, name) in NAMES.iter().enumerate() {
        let n = COUNTS[i].swap(0, Relaxed);
        let all = TOTAL[i].fetch_add(n, Relaxed) + n;
        let per = n as f64 / secs;
        parts += &format!(" {name}={per:.1}/s ({:.2} MB/s; {all} since the start)", per * PAGE as f64 / 1e6);
    }
    let mut places: Vec<(usize, u64)> = WHERE.lock().unwrap().take().unwrap_or_default().into_iter().collect();
    places.sort_by_key(|p| std::cmp::Reverse(p.1));
    parts += " outside_views_at=[";
    for (base, n) in places.iter().take(6) {
        parts += &format!(" {:#x}: {n}", base << 28);
    }
    parts += " ]; page pool mappings by the page's address there before:";
    for (i, name) in POOL_NAMES.iter().enumerate() {
        let per = POOL_COUNTS[i].swap(0, Relaxed) as f64 / secs;
        parts += &format!(" {name}={per:.1}/s");
    }
    tracing::info!("arena remaps (VICTORY_ARENA_REMAP_STATS=1): 64 KiB pages the title mapped into the arena, by whether the physical page was shown there before;{parts}");
}
