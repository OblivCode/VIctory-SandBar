//! The title's write-combined GPU memory in the card's own memory, mapped
//! for the CPU (`VICTORY_CARD_POOLS=<reservation MiB>:<front MiB>`, off by
//! default): the title's stores there are the upload, as a PC game's are
//! into an upload heap on a card with a resizable BAR, and none of our
//! copying stands between them and the card.
//!
//! Why, measured on an RTX 3080 (Series S profile, 2026-12-01): the title
//! makes all its GPU memory while it loads and none after (two drives of
//! several minutes, Series X at three resolutions too). One reservation of
//! 185 MiB holds the 174 MiB buffer the instance-culling programs, the
//! constant ring and the indirect arguments live in; the title splits it at
//! fixed offsets into a GPU-read-only part (10 MiB), three write-combined
//! parts (1, 27 and 47 MiB: memory its CPU writes and does not read) and a
//! cached part (100 MiB). Every byte of it goes through the guards, the
//! write watch, refreshes and sends, and what shaders write there through
//! the compare and the landing. A store into the card's memory through a
//! mapping costs ~10 ns against ~3 in the PC's; a load ~540 ns against 0.2:
//! only memory the title's CPU writes and does not read belongs there. The
//! title's loads of its write-combined pools, sampled: ~0 a frame in the
//! reservation's parts. The read-only part's ~300 (most of them `memcpy`)
//! cost ~0.15 ms, so it goes with them; the cached part stays in the PC's
//! memory with a copy of ours as before.
//!
//! How: the first `front` bytes are a heap of the card's memory mapped for
//! the CPU (`D3D12_HEAP_TYPE_GPU_UPLOAD`); the driver gives each heap its
//! address range when it is made, from the bottom up, so the range right
//! behind is free when nothing else is made first. Its address is the
//! reservation's: the title's own offsets then fall on the card's memory for
//! the front parts and, behind them, on the PC's memory `victory-hle`'s
//! `xmem` reserves there at once, as it would have reserved the whole. A
//! second heap of the card's own memory holds the back part's copy. Both
//! need high-entropy address randomisation off (`/HIGHENTROPYVA:NO`):
//! with it the driver's ranges lie above 2^40, outside the title's window
//! and the by-address directory's reach, and nothing is done.
//!
//! This is the memory's half; the copies' half (buffers in the front in
//! place, the 174 MiB buffer's front tiles from the first heap and its back
//! from the second) is `crate::shadow`'s.
#![cfg(windows)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// The by-address directory's reach (`victory_shader::emit::MEMORY_PAGES`
/// pages of 64 KiB): title memory above it is read as 0 by shaders.
const TOP: u64 = 1 << 37;
/// Heaps made before one has room behind it.
const TRIES: usize = 8;

/// The reservation asked for, the bytes at its start that stay in the PC's
/// memory, and the bytes after them that go in the card's memory mapped for
/// the CPU (`<reservation MiB>:<PC MiB>:<card MiB>`, or
/// `<reservation MiB>:<card MiB>` with none in the PC's first).
///
/// The title's 185 MiB reservation: `185:11:74`. Its first 11 MiB (the
/// GPU-read-only part and the 1 MiB after it) hold its descriptor heap,
/// whose slots our list recording reads at every draw (`crate::draw`'s table
/// hashes, `crate::descriptor::record_at`): in the card's memory each read
/// is ~540 ns, and with them there the game ran at 4 fps (Series S,
/// 2026-12-01, the list workers at 70% each).
fn asked() -> Option<(u64, u64, u64)> {
    // Kept once found, not while absent: `victory play` clears the
    // `VICTORY_...` variables and sets its own while it prepares, and the
    // memory model's default may only be there after that (a "none" kept
    // from before left card pools off in every `play` start, 2026-12-01).
    static ASKED: std::sync::OnceLock<(u64, u64, u64)> = std::sync::OnceLock::new();
    if let Some(found) = ASKED.get() {
        return Some(*found);
    }
    let parsed = parse_pools(&std::env::var("VICTORY_CARD_POOLS").ok()?)?;
    Some(*ASKED.get_or_init(|| parsed))
}

/// [`asked`]'s reading of `VICTORY_CARD_POOLS`, without the environment:
/// `<reservation MiB>:<PC MiB>:<card MiB>` or `<reservation MiB>:<card MiB>`
/// as (total, lead, card) bytes, `None` if it is not one of those.
fn parse_pools(v: &str) -> Option<(u64, u64, u64)> {
    let n: Vec<u64> = v.split(':').map(|p| p.trim().parse::<u64>().ok().map(|m| m << 20)).collect::<Option<_>>()?;
    let (total, lead, card) = match n[..] {
        [total, card] => (total, 0, card),
        [total, lead, card] => (total, lead, card),
        _ => return None,
    };
    (card > 0 && lead + card <= total && lead % (64 << 10) == 0 && card % (64 << 10) == 0).then_some((total, lead, card))
}

/// What `VICTORY_CARD_POOLS` asks for (total, lead, front bytes), and
/// whether a pool is made already: for the log.
pub fn asked_for() -> String {
    format!(
        "{:?}, made {}, env {:?}",
        asked(),
        POOL.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
        std::env::var("VICTORY_CARD_POOLS").ok()
    )
}

/// Diagnostics: what lies in the card part (and, for comparison, the PC
/// lead before it), logged every 10 s when it changed: the heaps of
/// descriptors, the hooked heap, the title buffers and their host copies.
pub(crate) fn census() {
    static LAST: Mutex<(Option<std::time::Instant>, String)> = Mutex::new((None, String::new()));
    let Some((front, end)) = front() else {
        return;
    };
    {
        let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.0.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(10)) {
            return;
        }
    }
    let lead = asked().map_or(0, |a| a.1);
    let base = front.saturating_sub(lead);
    let mut out = format!("reservation {base:#x}, lead {base:#x}..{front:#x} (PC), card part {front:#x}..{end:#x}");
    let off = |a: u64| a.wrapping_sub(base);
    for (a, b) in crate::descriptor::shader_heaps().into_iter().filter(|&(a, b)| a < end && b > base) {
        out.push_str(&format!("; DESCRIPTOR HEAP +{:#x}..+{:#x}{}", off(a), off(b), if a < end && b > front { " IN THE CARD PART" } else { "" }));
    }
    let (hb, hl) = crate::heap_hooks::hooked_heap();
    if hl != 0 && (hb as u64) < end && (hb + hl) as u64 > base {
        out.push_str(&format!("; HOOKED HEAP +{:#x}..+{:#x}", off(hb as u64), off((hb + hl) as u64)));
    }
    let buffers = crate::shadow::buffers_overlapping(base, end);
    out.push_str(&format!("; {} title buffers:", buffers.len()));
    for (a, b, copy) in buffers.iter().take(40) {
        let part = if *b <= front { "lead" } else if *a >= front { "card" } else { "ACROSS" };
        let copy = match copy {
            None => "no copy".to_owned(),
            Some((place, card)) => format!("copy{}{}", if *place { " in place" } else { "" }, if *card { " +card side" } else { "" }),
        };
        out.push_str(&format!(" [+{:#x}..+{:#x} {part}, {copy}]", off(*a), off(*b)));
    }
    let copies = FRONT_COPIES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut copies: Vec<_> = copies.into_iter().collect();
    copies.sort_by_key(|c| std::cmp::Reverse(c.1.1));
    out.push_str(&format!("; copies refreshed over the front since the last census: {}", copies.len()));
    for ((s, l, window, place, card, parts), (n, bytes)) in copies.iter().take(12) {
        out.push_str(&format!(
            " [{} +{:#x}..+{:#x} ({:.1} MiB){}{}{}: {n} refreshes, {:.1} MB]",
            if *window { "window" } else { "buffer" },
            off(*s),
            off(*s + *l),
            *l as f64 / 1048576.0,
            if *place { " in place" } else { "" },
            if *card { " +card side" } else { "" },
            if *parts > 0 { format!(" {parts} parts") } else { String::new() },
            *bytes as f64 / 1e6
        ));
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    last.0 = Some(std::time::Instant::now());
    if last.1 != out {
        tracing::info!("card pools census: {out}");
        last.1 = out;
    }
}

/// Copies whose refreshes copied bytes from a range touching the front,
/// by copy: (start, len, window, in place, card, parts) -> refreshes, bytes.
static FRONT_COPIES: Mutex<Option<std::collections::HashMap<(u64, u64, bool, bool, bool, usize), (u64, u64)>>> = Mutex::new(None);

/// A refresh of `[from, to)` of `shadow` copied `bytes` and touches the
/// front: noted for [`census`].
pub(crate) fn front_refreshed(shadow: &crate::shadow::Shadow, from: usize, to: usize, bytes: u64) {
    let _ = (from, to);
    let key = crate::shadow::describe(shadow);
    let mut m = FRONT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.get_or_insert_with(std::collections::HashMap::new).entry(key).or_insert((0, 0));
    e.0 += 1;
    e.1 += bytes;
}

/// Why card pools last gave up making the reservation (for [`report_if_unmade`]).
static FAILURE: Mutex<Option<String>> = Mutex::new(None);

fn failed(why: &str) {
    *FAILURE.lock().unwrap_or_else(|e| e.into_inner()) = Some(why.to_owned());
}

/// The device said it offers no GPU upload heaps: card pools cannot be made
/// on this PC as it is (Windows 10, resizable BAR off, an older driver), a
/// known limit and not a fault to report.
static UNSUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the device offers GPU upload heaps (`D3D12_OPTIONS16`'s
/// `GPUUploadHeapSupported`); `None` when the runtime does not answer the
/// question at all.
fn upload_heaps_offered(device: &ID3D12Device) -> Option<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: writes `options` of the given size.
    let answered = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut options).cast(), size_of_val(&options) as u32).is_ok()
    };
    answered.then(|| options.GPUUploadHeapSupported.as_bool())
}

/// Card pools give up before a try only when the device said no: a runtime
/// that does not answer is tried as before (the heap's creation then says).
fn gives_up_before_trying(offered: Option<bool>) -> bool {
    offered == Some(false)
}

/// The issue form for memory-model problems, with a title filled in.
const REPORT_URL: &str = "https://github.com/SandBar-developer/VIctory-SandBar/issues/new?template=0-memory.yml&title=%5Bmemory%5D%20Card%20pools%20(resizable%20BAR)%20not%20made";

/// The title's reservation of `size` bytes is made: if it is the one card
/// pools were asked for and they were not made (every try failed), the
/// player is told once, in a message box on a thread of its own (the game
/// goes on without card pools), with what failed and a way to report it:
/// the resizable BAR placement is new and may be unstable on other cards
/// and drivers. `VICTORY_CARD_POOLS_POPUP=0`: the log only.
pub fn report_if_unmade(size: u64) {
    use std::sync::atomic::AtomicBool;
    static SHOWN: AtomicBool = AtomicBool::new(false);
    let made = POOL.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let popup = std::env::var_os("VICTORY_CARD_POOLS_POPUP").is_none_or(|v| v != "0");
    if !should_report(asked().map(|a| a.0), size, made, popup, SHOWN.load(Relaxed)) || SHOWN.swap(true, Relaxed) {
        return;
    }
    let why = FAILURE.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_else(|| "unknown (see the log)".to_owned());
    tracing::warn!(why, "card pools: not made; the game goes on without them (told in a message box; VICTORY_CARD_POOLS_POPUP=0: not)");
    let log = std::env::var("VICTORY_LOG_FILE").unwrap_or_else(|_| r"%LOCALAPPDATA%\victory\logs (the newest victory-sandbar-play-*.log)".to_owned());
    // Not offered on this PC: told what it needs, with no report form.
    let unsupported = UNSUPPORTED.load(Relaxed);
    let gpu = crate::host::adapter_name();
    let text = if unsupported { unsupported_text(&gpu) } else { report_text(&why, &gpu, &log) };
    let _ = std::thread::Builder::new().name("victory-card-pools-report".into()).spawn(move || {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            IDYES, MB_ICONINFORMATION, MB_ICONWARNING, MB_OK, MB_SETFOREGROUND, MB_TOPMOST, MB_YESNO, MessageBoxW,
        };
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (text, caption) = (wide(&text), wide(REPORT_CAPTION));
        let style = if unsupported { MB_OK | MB_ICONINFORMATION } else { MB_YESNO | MB_ICONWARNING };
        // SAFETY: NUL-terminated strings; no owner window.
        let choice = unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), style | MB_TOPMOST | MB_SETFOREGROUND) };
        if !unsupported && choice == IDYES {
            let _ = std::process::Command::new("cmd").args(["/c", "start", "", REPORT_URL]).spawn();
        }
    });
}

/// The message box's caption.
const REPORT_CAPTION: &str = "VIctory-SandBar: card pools not made";

/// Whether the player is told card pools were not made: card pools were asked
/// for a reservation of `asked` bytes, the title's reservation of `size` bytes
/// is that one, it was not `made`, the `popup` is wanted and not `shown` yet.
fn should_report(asked: Option<u64>, size: u64, made: bool, popup: bool, shown: bool) -> bool {
    asked == Some(size) && !made && popup && !shown
}

/// The message box's text: what failed (`why`), the card (`gpu`) and the log
/// to attach (`log`), and how to report it.
fn report_text(why: &str, gpu: &str, log: &str) -> String {
    format!(
        "VIctory-SandBar could not put the game's write-combined memory in the graphics card's memory \
         through resizable BAR (card pools).\n\n\
         What failed: {why}\n\
         Graphics card: {gpu}\n\n\
         The game keeps running without card pools (a little slower). This placement is new and may be \
         unstable on some cards and drivers, so a report helps.\n\n\
         Press Ctrl+C now to copy this text, then choose Yes to open the report form and paste it there, \
         with the log file:\n{log}\n\n\
         Open the report form now?"
    )
}

/// The message box's text when the device offers no GPU upload heaps: what
/// card pools need, on which card (`gpu`), and how to stop the message.
fn unsupported_text(gpu: &str) -> String {
    format!(
        "Card pools are off on this PC: its Windows and graphics driver do not offer GPU upload heaps \
         (the graphics card's memory mapped for the CPU through resizable BAR), which card pools need.\n\n\
         Graphics card: {gpu}\n\n\
         They need a recent Windows 11 (24H2 or newer; Windows 10 does not have them), resizable BAR on in \
         the BIOS, and a current graphics driver. Resizable BAR shown as on in the driver's control panel \
         is not enough on Windows 10.\n\n\
         The game keeps running without card pools (a little slower), and there is nothing to report. To \
         stop this message, add the line VICTORY_CARD_POOLS=0 to %LOCALAPPDATA%\\victory\\sandbar-settings.txt."
    )
}

/// One reservation made so.
#[allow(dead_code)] // (the heaps are held for the process's life; the copies' half reads them)
pub struct Pool {
    /// The title's address of its first byte.
    pub base: u64,
    pub front: u64,
    pub back: u64,
    front_heap: ID3D12Heap,
    /// A buffer over all of the front heap, mapped for the CPU.
    front_buffer: ID3D12Resource,
    /// The card's side of the back's copy; made once the back is reserved
    /// ([`behind_reserved`]): a heap made earlier would take the range
    /// behind the front.
    back_heap: Option<ID3D12Heap>,
    /// With [`back_in_place_asked`]: the back itself, a heap of the PC's
    /// memory cached for the CPU whose mapping is the title's back, and a
    /// buffer over all of it ([`back_in_place`]). The card reads and writes
    /// the title's bytes there; no copy.
    back_in_place: Option<(ID3D12Heap, ID3D12Resource)>,
    /// With [`lead_in_place_asked`]: the lead itself, as the back in place
    /// ([`lead_in_place`]).
    lead_in_place: Option<(ID3D12Heap, ID3D12Resource)>,
    /// The card's side of the copy of the part of the title's buffer before
    /// the card part (in the PC's memory there), made with the buffer.
    lead_heap: Option<ID3D12Heap>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pool {}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
/// The front's title addresses, for asking without the lock.
static FRONT: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// The whole reservation's title addresses (for the calls `xmem` tells).
static WHOLE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether `[at, at + len)` touches a reservation made so, front or back:
/// `xmem` tells each call of the title's there (its setup, while this is
/// new).
pub fn in_reservation(at: u64, len: u64) -> bool {
    touches(WHOLE[0].load(Relaxed), WHOLE[1].load(Relaxed), at, len) || in_whole(at, len)
}

/// Whether `[at, at + len)` touches a title allocation made whole in the
/// card's memory ([`allocate`]): the title's later calls there (commits,
/// splits, frees, protections, page mappings) leave the heap's mapping as
/// it is; nothing there is guarded, watched or copied.
pub fn whole_holds(at: u64, len: u64) -> bool {
    in_whole(at, len)
}

/// Whether `[at, at + len)` (an empty range as its first byte) touches
/// `[lo, hi)`; nothing does while `lo` is 0 (none made).
fn touches(lo: u64, hi: u64, at: u64, len: u64) -> bool {
    lo != 0 && at < hi && at.saturating_add(len.max(1)) > lo
}

/// Whether `[at, at + len)` lies whole in `[lo, hi)`; nothing does while
/// `lo` is 0 (none made).
fn lies_within(lo: u64, hi: u64, at: u64, len: u64) -> bool {
    lo != 0 && at >= lo && at.saturating_add(len) <= hi
}

/// The 64 KiB blocks [`card_written`] counts `[at, at + len)` in (an empty
/// range: its first byte's).
fn card_blocks(at: u64, len: u64) -> std::ops::Range<u64> {
    const BLOCK: u64 = 64 << 10;
    at / BLOCK..(at + len.max(1)).div_ceil(BLOCK)
}

/// Whether `[at, at + len)` touches the front of a reservation made so, or
/// a whole allocation in the card's memory ([`allocate`]).
pub fn in_front(at: u64, len: u64) -> bool {
    touches(FRONT[0].load(Relaxed), FRONT[1].load(Relaxed), at, len) || in_whole(at, len)
}

/// Writes into title memory in the card's memory, as told (`crate::arena`'s
/// `wrote`, which every channel we see reaches: DirectStorage, file reads,
/// remaps, Bink frames, our own copies and landings; and the card's own
/// writes once a flight is done, `Shadow::copy_back_done`): a count per
/// 64 KiB block, the latest notice's. What lies there cannot be watched (the
/// driver's mapping takes no protection) and must not be read by the CPU
/// (~540 ns a load): a texture there is detiled again on the card when its
/// blocks' count is past the one it last saw ([`card_generation`]).
static CARD_WRITES: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
static CARD_NOTICES: AtomicU64 = AtomicU64::new(0);

/// `[at, at + len)` of title memory was written: if it lies in the card's
/// memory, or in the arena mirrored on the card (`crate::arena::mirror`,
/// whose textures are detiled on the card the same way), its blocks' count
/// goes up.
pub(crate) fn card_written(at: u64, len: u64) {
    if len == 0 || !(in_front(at, len) || crate::arena::mirror::counts(at, len)) {
        return;
    }
    let n = CARD_NOTICES.fetch_add(1, Relaxed) + 1;
    let mut writes = CARD_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let writes = writes.get_or_insert_with(std::collections::HashMap::new);
    for b in card_blocks(at, len) {
        writes.insert(b, n);
    }
}

/// The latest write notice's count over `[at, at + len)` (0: none since the
/// start); [`card_written`].
pub(crate) fn card_generation(at: u64, len: u64) -> u64 {
    let writes = CARD_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    writes.as_ref().map_or(0, |w| card_blocks(at, len).filter_map(|b| w.get(&b)).copied().max().unwrap_or(0))
}

/// Whether `[at, at + len)` lies whole in the card's memory (a front or a
/// whole allocation): ours, mapped whole for as long as the process runs.
pub(crate) fn holds(at: u64, len: u64) -> bool {
    if lies_within(FRONT[0].load(Relaxed), FRONT[1].load(Relaxed), at, len) {
        return true;
    }
    in_whole(at, len) && WHOLES.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|w| at >= w.base && at + len <= w.base + w.len)
}

/// Whether any title memory is in the card's memory mapped for the CPU (a
/// front or a whole allocation): the title's stores there must be seen by
/// the card when it is given work (`crate::queue`'s fence).
pub fn any() -> bool {
    front().is_some() || WHOLE_SPAN[0].load(Relaxed) != 0
}

/// The title's allocations made whole in the card's memory mapped for the
/// CPU ([`allocate`]): their addresses, the heap and a buffer over each.
struct Whole {
    base: u64,
    len: u64,
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
}

static WHOLES: Mutex<Vec<Whole>> = Mutex::new(Vec::new());
/// The lowest start and highest end of [`WHOLES`], for asking without the
/// lock (0: none).
static WHOLE_SPAN: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn in_whole(at: u64, len: u64) -> bool {
    if !touches(WHOLE_SPAN[0].load(Relaxed), WHOLE_SPAN[1].load(Relaxed), at, len) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    WHOLES.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|w| at < w.base + w.len && end > w.base)
}

/// A test (`VICTORY_CARD_DUMMY_MB=<MiB>`, off by default): a heap of that
/// size in the card's memory mapped for the CPU, made once (at the title's
/// first committed allocation, the device being there) and never used. Does
/// such a mapping alone slow the process's address-space calls? With the
/// title's 1277 MiB pool in the card's memory every thread stalled 110-140
/// ms at a time, even with 1.8 GB of the budget free (2026-12-01).
fn dummy() {
    static MADE: std::sync::OnceLock<Option<(ID3D12Heap, ID3D12Resource)>> = std::sync::OnceLock::new();
    let Some(mib) = std::env::var("VICTORY_CARD_DUMMY_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&m| m > 0) else {
        return;
    };
    if MADE.get().is_some() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    MADE.get_or_init(|| match front_heap(&host.device, mib << 20) {
        Ok((heap, buffer, at)) => {
            tracing::info!(at = format_args!("{at:#x}"), mib, "card pools: a heap in the card's memory mapped for the CPU, never used (VICTORY_CARD_DUMMY_MB)");
            Some((heap, buffer))
        }
        Err(e) => {
            tracing::warn!(%e, mib, "card pools: no dummy heap (VICTORY_CARD_DUMMY_MB)");
            None
        }
    });
}

/// Sizes of the title's committed write-combined allocations made whole in
/// the card's memory (`VICTORY_CARD_WC_POOL=<MiB>[,<MiB>..]`, off by
/// default). The title's 1277 MiB GPU pool (kind 0x20003000, protect 0x2404,
/// asked once at load with no address): its CPU writes, ~200 copies a frame
/// landed back out of it and the guards over it go; the title's own reads
/// there (600-860 a frame, measured 2026-12-01) cost ~540 ns each. All of it
/// in the card's memory at once: a heap's CPU mapping is the driver's to
/// place, so it cannot grow later at the title's addresses.
fn asked_wholes() -> &'static [u64] {
    static ASKED: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| {
        std::env::var("VICTORY_CARD_WC_POOL")
            .ok()
            // (0: none, so `=0` turns it off over a launcher's default.)
            .map(|v| v.split(',').filter_map(|m| m.trim().parse::<u64>().ok()).filter(|m| *m != 0).map(|m| m << 20).collect())
            .unwrap_or_default()
    })
}

/// The title asks for a committed allocation, or a placeholder reservation
/// it fills later, of `size` bytes, protection `protect`, with no address:
/// if it is one asked for (`VICTORY_CARD_WC_POOL`, its MiB rounded down or
/// up: the title's 1795 MiB reservation is 0x703b0000) and write-combined,
/// it is made whole in the card's memory mapped for the CPU and its address
/// is returned (`None`: made as always). Zeroed, as committed memory is.
pub fn allocate(size: u64, protect: u32) -> Option<u64> {
    dummy();
    let (down, up) = (size >> 20 << 20, size.div_ceil(1 << 20) << 20);
    if !(asked_wholes().contains(&down) || asked_wholes().contains(&up)) || protect & 0x400 == 0 {
        return None;
    }
    let host = crate::host::host()?;
    let (heap, buffer, at) = match front_heap(&host.device, size.next_multiple_of(64 << 10)) {
        Ok(made) => made,
        Err(e) => {
            tracing::warn!(%e, size, "card pools: no heap in the card's memory for a whole allocation; made as always (VICTORY_CARD_WC_POOL)");
            return None;
        }
    };
    if at + size > TOP {
        tracing::warn!(at = format_args!("{at:#x}"), size, "card pools: the card's memory is mapped above the title's window; made as always (VICTORY_CARD_WC_POOL)");
        return None;
    }
    crate::host::name(&buffer, || format!("title allocation {at:#x}+{size:#x} in the card's memory, mapped"));
    let mut wholes = WHOLES.lock().unwrap_or_else(|e| e.into_inner());
    wholes.push(Whole { base: at, len: size, heap, buffer });
    let lo = wholes.iter().map(|w| w.base).min().unwrap_or(0);
    let hi = wholes.iter().map(|w| w.base + w.len).max().unwrap_or(0);
    WHOLE_SPAN[1].store(hi, Relaxed);
    WHOLE_SPAN[0].store(lo, Relaxed);
    tracing::info!(
        at = format_args!("{at:#x}"),
        size = format_args!("{size:#x}"),
        protect = format_args!("{protect:#x}"),
        "card pools: the title's allocation made whole in the card's memory mapped for the CPU (VICTORY_CARD_WC_POOL)"
    );
    Some(at)
}

/// Whether `[at, at + len)` lies whole in the PC lead before the card part
/// (the descriptor heap).
pub(crate) fn in_lead(at: u64, len: u64) -> bool {
    lies_within(WHOLE[0].load(Relaxed), FRONT[0].load(Relaxed), at, len)
}

/// The reservation's parts' title addresses: the lead's start, the front's
/// start and end, the back's end (all 0 when none was made).
#[cfg(feature = "diagnostics")]
pub(crate) fn parts() -> (usize, usize, usize, usize) {
    (WHOLE[0].load(Relaxed) as usize, FRONT[0].load(Relaxed) as usize, FRONT[1].load(Relaxed) as usize, WHOLE[1].load(Relaxed) as usize)
}

/// The front's title addresses, if a reservation was made so.
pub fn front() -> Option<(u64, u64)> {
    let lo = FRONT[0].load(Relaxed);
    (lo != 0).then(|| (lo, FRONT[1].load(Relaxed)))
}

/// The title asks for a reservation of `size` bytes with no address: if it is
/// the one asked for, its card part is made in the card's memory, with room
/// for the PC part before it and the rest behind it, and the reservation's
/// address, the PC part's bytes and the card part's are returned. The caller
/// reserves the two PC parts at once. `None`: not this one, or it could not
/// be made so (said), and the reservation is made as always.
///
/// Room before: each heap takes its range when it is made, from the bottom
/// up, so a heap of the PC part's size made first lies right before the card
/// part's; let go, its range is the PC part's.
///
/// Room behind: hoped for, it was taken behind each of 8 heaps with full
/// crash tracing on (VICTORY_D3D12_DRED=1, 2026-12-03). So the whole range is
/// held first ([`hold_a_range`]): the parts before and behind reserved at
/// their addresses, the gaps below the heap would fit in held while it is
/// made, so its range is the one left between them (a free range just too
/// small for it left below, for small allocations made meanwhile); the part
/// behind is let go when the caller reserves it
/// ([`let_go_of_the_room_behind`]). If the heap lies elsewhere, the tries go
/// on as before.
pub fn reserve(size: u64) -> Option<(u64, u64, u64)> {
    let (total, lead, front) = asked()?;
    if size != total {
        return None;
    }
    if POOL.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return None;
    }
    let Some(host) = crate::host::host() else {
        tracing::warn!("card pools: no device yet when the title asked for its reservation; made as always (VICTORY_CARD_POOLS)");
        failed("no D3D12 device yet when the title asked for its reservation");
        return None;
    };
    let device = &host.device;
    // Asked first: on Windows 10 the heap's creation only says "the parameter
    // is incorrect" (0x80070057, issue #1), resizable BAR on or not.
    if gives_up_before_trying(upload_heaps_offered(device)) {
        tracing::warn!(
            "card pools: the device offers no GPU upload heaps (D3D12_OPTIONS16 GPUUploadHeapSupported is false: they need a recent \
             Windows 11, resizable BAR on and a current driver); made as always"
        );
        UNSUPPORTED.store(true, Relaxed);
        failed("this PC's Windows and driver offer no GPU upload heaps (they need a recent Windows 11, resizable BAR on and a current driver)");
        return None;
    }
    let back = total - lead - front;
    let mut fillers = Vec::new();
    // Holds of tries that failed: kept, as the heaps are, so the next try's
    // hold and heap lie further on; let go at the end.
    let mut holds: Vec<u64> = Vec::new();
    let release = |hold: u64| {
        if hold != 0 {
            // SAFETY: our own reservation.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
    };
    // The range held whole before the heap is made ([`hold_a_range`]); on by
    // default, VICTORY_CARD_POOLS_HELD=0: each try hopes for room behind, as
    // before. Off under Wine (=1: on): host mappings it does not track show
    // as free there, as for VICTORY_XMEM_OWN_SEARCH. Off after a heap was
    // mapped outside the range held for it, or no free range was there for
    // it: the tries go on as before.
    let mut placing = match std::env::var("VICTORY_CARD_POOLS_HELD").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => !crate::window::on_wine(),
    };
    for attempt in 1..=TRIES {
        // (Taken while held: the next try holds again, further up; it made
        // card pools with VICTORY_D3D12_DRED=1, 2026-12-03. No free range:
        // not held again.)
        let held = if placing {
            hold_a_range(lead, front, back).map_err(|nothing_free| placing = !nothing_free).ok()
        } else {
            None
        };
        // The PC part's room: an address reservation of ours, from the bottom
        // up as the heap's range will be, so that range lies right behind it.
        // Let go just before `xmem` reserves it for the title.
        let hold = match &held {
            Some(held) => held.before,
            None if lead > 0 => {
                // SAFETY: a fresh reservation of address space only.
                let at = unsafe {
                    windows_sys::Win32::System::Memory::VirtualAlloc(
                        std::ptr::null(),
                        lead as usize,
                        windows_sys::Win32::System::Memory::MEM_RESERVE,
                        windows_sys::Win32::System::Memory::PAGE_NOACCESS,
                    )
                };
                at as u64
            }
            None => 0,
        };
        let was_held = held.is_some();
        let (hole, decoy_at) = held.as_ref().map_or((0, 0), |held| (held.hole, held.decoy));
        let made = front_heap(device, front);
        // The gaps below were held only while the heap took its range.
        let mut behind_hold = held.map_or(0, |held| {
            held.fillers.into_iter().for_each(release);
            held.behind
        });
        let (heap, buffer, at) = match made {
            Ok(made) => made,
            Err(e) => {
                release(hold);
                release(behind_hold);
                holds.into_iter().for_each(release);
                tracing::warn!(
                    %e,
                    "card pools: no heap in the card's memory mapped for the CPU (GPU upload heaps need resizable BAR on, a recent Windows 11 \
                     and a current driver); made as always"
                );
                failed(&format!(
                    "no heap in the card's memory mapped for the CPU (GPU upload heaps need resizable BAR on, a recent Windows 11 and a current driver): {e}"
                ));
                return None;
            }
        };
        if at + front + back > TOP || at < lead {
            release(hold);
            release(behind_hold);
            holds.into_iter().for_each(release);
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "card pools: the card's memory is mapped above the title's window (high-entropy address randomisation is on: \
                 /HIGHENTROPYVA:NO turns it off); made as always"
            );
            failed(&format!("the card's memory was mapped at {at:#x}, above the title's address window"));
            return None;
        }
        let room_before = lead == 0 || hold == at - lead;
        // (Nothing behind: the card part runs to the reservation's end. Held:
        // the hold lies right behind the heap; a heap mapped elsewhere may
        // still have room behind it, as before.)
        let behind_held = behind_hold != 0 && behind_hold == at + front;
        if !behind_held {
            release(behind_hold);
            behind_hold = 0;
        }
        let room_behind = back == 0 || behind_held || free(at + front, back);
        tracing::info!(
            attempt,
            held = was_held,
            hold = format_args!("{hold:#x}"),
            at = format_args!("{at:#x}"),
            room_before,
            room_behind,
            "card pools: a try"
        );
        if !(room_before && room_behind) {
            // Who took the range: the next failure says.
            tracing::info!(attempt, behind = %occupants(at + front, back), before = %occupants(at - lead, lead), "card pools: a try failed; the ranges around the heap");
            if was_held {
                // What took the range left for the heap.
                tracing::info!(
                    attempt,
                    hole = format_args!("{hole:#x}"),
                    there = %occupants(hole, front),
                    below = %occupants(decoy_at, decoy(front)),
                    "card pools: a held try failed; the range left for the heap and the free range below the reservation"
                );
            }
        }
        // (The room before stays held till `xmem` reserves it:
        // [`let_go_of_the_room_before`]. Let go here, another thread took it
        // in the moment before the reservation: error 487, 2026-12-01. The
        // same for the room behind held: [`let_go_of_the_room_behind`].)
        if room_before && room_behind {
            HOLD.store(hold, Relaxed);
            HOLD_BEHIND.store(behind_hold, Relaxed);
            crate::host::name(&buffer, || format!("title memory {at:#x}+{front:#x} in the card's memory, mapped"));
            tracing::info!(
                attempt,
                "card pools: the title's reservation of {total:#x} bytes at {:#x}: its first {lead:#x} in the PC's memory, the {front:#x} \
                 at {at:#x} in the card's memory mapped for the CPU, the {back:#x} behind in the PC's (VICTORY_CARD_POOLS)",
                at - lead
            );
            *POOL.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(Pool { base: at, front, back, front_heap: heap, front_buffer: buffer, back_heap: None, back_in_place: None, lead_in_place: None, lead_heap: None });
            FRONT[1].store(at + front, Relaxed);
            FRONT[0].store(at, Relaxed);
            WHOLE[1].store(at + front + back, Relaxed);
            WHOLE[0].store(at - lead, Relaxed);
            // (The fillers let go: their ranges lie below, out of the way.)
            drop(fillers);
            holds.into_iter().for_each(release);
            return Some((at - lead, lead, front));
        }
        // Taken behind: held so the next heap's range lies further on.
        fillers.push((heap, buffer));
        if was_held {
            // The heap was not mapped into the range held for it. Its hold
            // before let go too: kept, the next try's hold would lie in the
            // free range below it and its heap in the range left for this
            // one, a try lost.
            tracing::warn!(attempt, at = format_args!("{at:#x}"), "card pools: the heap was not mapped in the range held for it; the next tries as before");
            placing = false;
            release(hold);
        } else {
            holds.push(hold);
        }
        release(behind_hold);
    }
    holds.into_iter().for_each(release);
    tracing::warn!("card pools: no range with room behind in {TRIES} heaps; made as always");
    failed(&format!("no address range with room behind it in {TRIES} tries"));
    None
}

/// Allocation granularity: every reservation starts on it.
const GRANULE: u64 = 64 << 10;
/// Gaps held at most while the heap takes its range (more: not held so).
const MOST_FILLERS: usize = 256;

/// Where to hold the title's reservation of `lead + front + back` bytes so the
/// heap's range can only be the one between `lead` and `back`: the lowest
/// free range below `top` it fits in, and below it each free range the heap
/// (`front` bytes) would fit in, to be held while the heap is made. `free`:
/// the free ranges (start, end), lowest first. `None`: no such range, or too
/// many gaps below it. Ranges starting below `floor` are not chosen (one
/// was taken while held), only held if the heap fits in them.
///
/// The heap's range is taken from the bottom up, the first that fits
/// (heaps made one after another lay right behind each other and behind a
/// hold made just before, 2026-12-03 logs): with the gaps it fits in held, the
/// first that fits is the one left between the two holds. Gaps it does not
/// fit in stay free for any other allocation in the meantime.
///
/// Below the reservation a free range just too small for the heap is left
/// free: the start's small allocations made while the heap is made take the
/// lowest free range they fit in, and with no free range below that was the
/// heap's own (2026-12-03, VICTORY_D3D12_DRED=1: 128 KiB at the start of the
/// range left for the heap before it was mapped, the heap then mapped behind
/// the held part behind; 2 of 64 KiB right behind the heap in the next try,
/// nothing free below). The returned address is the reservation's, behind
/// that free range.
fn placement(free: &[(u64, u64)], lead: u64, front: u64, back: u64, top: u64, floor: u64) -> Option<(u64, Vec<(u64, u64)>)> {
    let total = whole(lead, front, back);
    let decoy = decoy(front);
    let separator = separator(lead);
    let mut fillers = Vec::new();
    for &(start, end) in free {
        let start = start.next_multiple_of(GRANULE);
        let end = end.min(top) / GRANULE * GRANULE;
        if end <= start {
            continue;
        }
        // (Below `floor`: a range taken while held, only held as a gap.)
        if start >= floor && end - start >= total {
            if separator > 0 {
                // (Held while the heap is made, as the gaps are.)
                fillers.push((start + decoy, start + decoy + separator));
            }
            return Some((start + decoy + separator, fillers));
        }
        if end - start >= front {
            if fillers.len() == MOST_FILLERS {
                return None;
            }
            fillers.push((start, end));
        }
    }
    None
}

/// The bytes [`placement`] looks for: the reservation's and the free range
/// below it, and what is held between them.
fn whole(lead: u64, front: u64, back: u64) -> u64 {
    decoy(front) + separator(lead) + lead + front + back
}

/// The free range left below the reservation ([`placement`]): just too
/// small for the heap.
fn decoy(front: u64) -> u64 {
    front.saturating_sub(GRANULE) / GRANULE * GRANULE
}

/// What is held between the free range below the reservation and the heap's
/// range when there is no part before ([`placement`]): without it they are one
/// free range, and the heap lies at its start.
fn separator(lead: u64) -> u64 {
    if lead == 0 { GRANULE } else { 0 }
}

/// The free ranges of the address space below `top` (start, end), lowest
/// first, up to the first from `floor` on of at least `need` bytes (on the
/// granularity): the rest is not needed, and the walk to the window's top took
/// tens of milliseconds.
fn free_ranges(top: u64, need: u64, floor: u64) -> Vec<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut ranges = Vec::new();
    let mut at = GRANULE;
    while at < top {
        // SAFETY: plain data filled in by the query.
        let mut q: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size; any address may be asked.
        if unsafe { VirtualQuery(at as *const _, &mut q, size_of_val(&q)) } == 0 {
            break;
        }
        let end = q.BaseAddress as u64 + q.RegionSize as u64;
        if end <= at {
            break;
        }
        if q.State == MEM_FREE {
            ranges.push((at, end));
            let from = at.next_multiple_of(GRANULE);
            if from >= floor && end.min(top) / GRANULE * GRANULE >= from + need {
                break;
            }
        }
        at = end;
    }
    ranges
}

/// A reservation of ours of exactly `[at, at + len)`: its address, or 0 if
/// that range is no longer free.
/// Where the free range that ends at `target` begins (on the granularity),
/// if the address right below `target` is free.
fn free_right_below(target: u64) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if target < GRANULE {
        return None;
    }
    // SAFETY: plain data the query fills in.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own process's address space.
    if unsafe { VirtualQuery((target - 1) as *const _, &mut m, std::mem::size_of_val(&m)) } == 0 || m.State != MEM_FREE {
        return None;
    }
    let start = (m.BaseAddress as u64).next_multiple_of(GRANULE);
    (start < target).then_some(start)
}

fn hold_at(at: u64, len: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
    // SAFETY: a reservation of address space only, at a free range's address.
    let got = unsafe { VirtualAlloc(at as *const _, len as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
    if got != 0 && got != at {
        // SAFETY: ours, just made.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(got as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        return 0;
    }
    got
}

/// The title's reservation's range, held before the heap is made: its PC
/// parts before and behind the card part, and the gaps below the heap would
/// otherwise take. No other allocation can land behind the heap in between
/// (with full crash tracing on, VICTORY_D3D12_DRED=1, a 32 MiB allocation
/// lay right behind each of 8 heaps, 2026-12-03).
struct Held {
    /// Where the heap's range is left free.
    hole: u64,
    /// Where the free range below the reservation begins.
    decoy: u64,
    before: u64,
    behind: u64,
    fillers: Vec<u64>,
}

/// Holds the range for [`reserve`]'s heap ([`placement`]); a range taken by
/// another thread while held is said (what took it) and looked for again
/// above it, a few times. `Err(true)`: no free range for it; `Err(false)`:
/// taken each time (said). The try is then made as before.
fn hold_a_range(lead: u64, front: u64, back: u64) -> Result<Held, bool> {
    let release = |hold: u64| {
        if hold != 0 {
            // SAFETY: our own reservation.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
    };
    let need = whole(lead, front, back);
    let mut floor = 0;
    for _ in 0..4 {
        let Some((start, gaps)) = placement(&free_ranges(TOP, need, floor), lead, front, back, TOP, floor) else {
            tracing::warn!("card pools: no free range to hold for the title's reservation; the tries as before");
            return Err(true);
        };
        let mut held = Held { hole: start + lead, decoy: start - separator(lead) - decoy(front), before: 0, behind: 0, fillers: Vec::new() };
        // The part not held, if one was not.
        let mut lost = None;
        if lead > 0 {
            held.before = hold_at(start, lead);
            if held.before == 0 {
                lost = Some(("before", start, lead));
            }
        }
        if lost.is_none() && back > 0 {
            held.behind = hold_at(start + lead + front, back);
            if held.behind == 0 {
                lost = Some(("behind", start + lead + front, back));
            }
        }
        for (at, end) in gaps {
            if lost.is_some() {
                break;
            }
            let hold = hold_at(at, end - at);
            if hold == 0 {
                lost = Some(("a gap below", at, end - at));
            }
            held.fillers.push(hold);
        }
        // (The heap's own range still free between the two holds.)
        if lost.is_none() && !free(start + lead, front) {
            lost = Some(("the heap's", start + lead, front));
        }
        let Some((part, at, len)) = lost else {
            return Ok(held);
        };
        tracing::info!(
            reservation = format_args!("{start:#x}"),
            part,
            there = %occupants(at, len),
            "card pools: the range for the title's reservation was taken while held; looked for again above it"
        );
        release(held.before);
        release(held.behind);
        held.fillers.into_iter().for_each(release);
        // Not this range again, nor one below it.
        floor = held.decoy + GRANULE;
    }
    tracing::warn!("card pools: the range for the title's reservation was taken while held, 4 times; this try as before");
    Err(false)
}

/// What lies in `[at, at + len)`: each region's address and size, its
/// allocation's address, state, type and protection, and the file mapped
/// there (at most 4 regions).
fn occupants(at: u64, len: u64) -> String {
    use std::fmt::Write;
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut out = String::new();
    let end = at + len;
    let mut p = at;
    for _ in 0..4 {
        if p >= end {
            break;
        }
        // SAFETY: plain data filled in by the query.
        let mut q: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size; any address may be asked.
        if unsafe { VirtualQuery(p as *const _, &mut q, size_of_val(&q)) } == 0 {
            break;
        }
        let base = q.BaseAddress as u64;
        let size = q.RegionSize as u64;
        let state = match q.State {
            0x1000 => "committed",
            0x2000 => "reserved",
            0x10000 => "free",
            _ => "?",
        };
        let kind = match q.Type {
            0x20000 => "private",
            0x40000 => "mapped",
            0x100_0000 => "image",
            _ => "-",
        };
        let _ = write!(
            out,
            "[{base:#x}+{size:#x} allocation {:#x} {state} {kind} protect {:#x}{}] ",
            q.AllocationBase as u64,
            q.Protect,
            mapped_file(base).map(|f| format!(" {f}")).unwrap_or_default()
        );
        if base + size <= p {
            break;
        }
        p = base + size;
    }
    out
}

/// The file mapped at `at`, if any.
fn mapped_file(at: u64) -> Option<String> {
    let mut name = [0u16; 260];
    // SAFETY: our own process; the buffer and its length are ours.
    let n = unsafe {
        windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            at as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    (n > 0).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// The room before the card part, held by [`reserve`] till the caller
/// reserves it for the title (0: none).
static HOLD: AtomicU64 = AtomicU64::new(0);

/// The caller of [`reserve`] reserves the room before the card part now: our
/// hold of it let go, as late as can be (any thread's allocation could take
/// a free range in between).
pub fn let_go_of_the_room_before() {
    let hold = HOLD.swap(0, Relaxed);
    if hold != 0 {
        // SAFETY: our own reservation of address space, made by `reserve`.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
}

/// The room behind the card part, held by [`reserve`] when it held the
/// range whole ([`hold_a_range`]) till the caller reserves it for the title
/// (0: none).
static HOLD_BEHIND: AtomicU64 = AtomicU64::new(0);

/// The caller of [`reserve`] reserves the room behind the card part now: our
/// hold of it let go, as late as can be.
pub fn let_go_of_the_room_behind() {
    let hold = HOLD_BEHIND.swap(0, Relaxed);
    if hold != 0 {
        // SAFETY: our own reservation of address space, made by `reserve`.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
}

/// Whether `[at, at + len)` is free address space, all of it.
fn free(at: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut q: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size; any address may be asked.
    let asked = unsafe { VirtualQuery(at as *const _, &mut q, size_of_val(&q)) } != 0;
    asked && q.State == MEM_FREE && q.BaseAddress as u64 + q.RegionSize as u64 >= at + len
}

/// Gives `object` (a heap or committed resource) residency `priority`;
/// said once if the system refuses (nothing else changes).
pub(crate) fn set_priority(device: &ID3D12Device, object: &impl windows::core::Interface, priority: D3D12_RESIDENCY_PRIORITY) {
    use windows::core::Interface;
    let (Ok(device), Ok(object)) = (device.cast::<ID3D12Device1>(), object.cast::<ID3D12Pageable>()) else {
        return;
    };
    // SAFETY: a live heap or resource of the device's, one object and one priority.
    if let Err(e) = unsafe { device.SetResidencyPriority(1, &Some(object), &priority) } {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(%e, priority = priority.0, "card pools: a residency priority was refused"));
    }
}

fn make_heap(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64) -> windows::core::Result<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: a valid description; the out pointer is ours.
    unsafe { device.CreateHeap(&desc, &mut heap)? };
    heap.ok_or_else(windows::core::Error::empty)
}

pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

/// A heap of `size` bytes of the card's memory mapped for the CPU, a buffer
/// over all of it, and the title address it is mapped at.
fn front_heap(device: &ID3D12Device, size: u64) -> windows::core::Result<(ID3D12Heap, ID3D12Resource, u64)> {
    let heap = make_heap(device, D3D12_HEAP_TYPE_GPU_UPLOAD, size)?;
    // Kept on the card before anything else: near the budget the system
    // moves allocations, and moving one the CPU has mapped stalled the whole
    // process 110-140 ms at a time, every thread and the title's own mapping
    // calls (timeline-wcpool, 2026-12-01). No flag pins such a heap; the
    // residency priority is the only lever an application has.
    set_priority(device, &heap, D3D12_RESIDENCY_PRIORITY_MAXIMUM);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer over the whole heap; the out pointer is ours.
    unsafe { device.CreatePlacedResource(&heap, 0, &buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
    let mut at = std::ptr::null_mut();
    // SAFETY: our buffer, mapped whole for the process's life.
    unsafe { buffer.Map(0, None, Some(&mut at))? };
    Ok((heap, buffer, at as u64))
}

/// The caller reserved the back behind the front ([`reserve`]): the heap for
/// its copy's card side is made now. Without it the title's buffer across
/// the front is copied as always (its front part read over the bus).
pub fn behind_reserved() {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool.as_mut() else { return };
    let Some(host) = crate::host::host() else { return };
    if pool.back == 0 || pool.back_in_place.is_some() {
        return;
    }
    match make_heap(&host.device, D3D12_HEAP_TYPE_DEFAULT, pool.back) {
        Ok(h) => pool.back_heap = Some(h),
        Err(e) => tracing::warn!(%e, "card pools: no heap for the back's copy; the title's buffer across the front is copied as always"),
    }
}

/// Undoes [`reserve`] when the back could not be reserved behind the front:
/// the reservation is then made as always.
pub fn abandon() {
    let_go_of_the_room_before();
    let_go_of_the_room_behind();
    FRONT[0].store(0, Relaxed);
    FRONT[1].store(0, Relaxed);
    WHOLE[0].store(0, Relaxed);
    WHOLE[1].store(0, Relaxed);
    if let Some(pool) = POOL.lock().unwrap_or_else(|e| e.into_inner()).take() {
        // SAFETY: mapped when made.
        unsafe { pool.front_buffer.Unmap(0, None) };
        tracing::warn!(base = format_args!("{:#x}", pool.base), "card pools: the back could not be reserved behind the front; made as always");
        failed("the reservation's part behind the card memory could not be reserved (another allocation took the range)");
    }
}

/// The front heap, for a copy in place over a buffer in it.
pub(crate) fn the_front_heap() -> Option<ID3D12Heap> {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| p.front_heap.clone())
}

/// `VICTORY_POOL_BACK_IN_PLACE=1` (off by default; on in `victory play`'s
/// memory model): the card pools' back
/// (100 MiB of cached memory behind the card part, where the title keeps
/// culling data, its constant ring and indirect arguments, and which its CPU
/// reads, so it cannot go in the card's memory: 6-7 fps there) is no longer
/// a copy. It is a heap of ours in the PC's memory, cached for the CPU
/// (custom, pool L0, write-back), whose CPU mapping the driver puts at the
/// back's address as it puts the front's, made right after the front
/// ([`back_in_place`]). The title's pages mapped there are left out, as the
/// front's are (`victory-hle`'s `xmem`), and the 174 MiB buffer's tiles
/// behind the card part are that heap's ([`reserved_for`]); buffers and
/// windows whole in the back are placed over it ([`placed_in_front`]). The
/// card reads the title's bytes over the bus and writes them in place: no
/// copy on the card, no refresh, no compare (`take_cpu_newer`), no landing.
///
/// Measured on the RTX 3080 (adapter test
/// `inplace::tests::tiles_onto_a_heap_opened_from_private_memory`,
/// 2026-12-04): such a heap is made and mapped (a 100 MiB one at its own
/// allocation's base, 64 KiB aligned, private read-write memory; two made
/// one after another lie back to back), its tiles go into a reserved buffer
/// beside tiles on a GPU upload heap and a default heap, the card reads and
/// writes through them (copies and a shader's stores, seen at the CPU's
/// address) while four CPU threads write and read the memory, and the device
/// stands. A heap opened on title memory instead
/// (`OpenExistingHeapFromAddress`) is cross-adapter, and tiles onto such a
/// heap remove the device.
pub fn back_in_place_asked() -> bool {
    crate::asked_for!("VICTORY_POOL_BACK_IN_PLACE")
}

/// Whether the back is in place ([`back_in_place_asked`], and made so).
pub fn back_is_in_place() -> bool {
    BACK_IN_PLACE.load(Relaxed)
}

static BACK_IN_PLACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `[at, at + len)` touches the back while it is in place
/// ([`back_is_in_place`]).
pub fn in_back_in_place(at: u64, len: u64) -> bool {
    back_is_in_place() && touches(FRONT[1].load(Relaxed), WHOLE[1].load(Relaxed), at, len)
}

/// `VICTORY_POOL_LEAD_IN_PLACE=1` (off by default): the lead (the 38 MiB
/// before the card part: the title's descriptor heap and the 27 MiB of its
/// 174 MiB buffer the constant views are filled from) a heap of the PC's
/// memory cached for the CPU at the lead's address, as the back in place
/// ([`back_in_place`]): our reads of its records stay as fast as from the
/// title's own memory, and the card reads it there. No copy of the lead on
/// the card, no refresh, and constant views over it filled by the card
/// (`crate::host::card_fills`), not copied by the CPU at submission (~10,000
/// fills a frame, 2.25 ms, city save, RTX 3080, 2026-12-05).
pub fn lead_in_place_asked() -> bool {
    crate::asked_for!("VICTORY_POOL_LEAD_IN_PLACE")
}

static LEAD_IN_PLACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the lead is in place ([`lead_in_place`]).
pub fn lead_is_in_place() -> bool {
    LEAD_IN_PLACE.load(Relaxed)
}

/// Whether `[at, at + len)` touches the lead while it is in place.
pub fn in_lead_in_place(at: u64, len: u64) -> bool {
    lead_is_in_place() && touches(WHOLE[0].load(Relaxed), FRONT[0].load(Relaxed), at, len)
}

/// Called by `xmem` in place of reserving the lead for the title, with
/// [`lead_in_place_asked`], before the room before is let go: the lead made
/// a heap of ours whose mapping lies at the lead's address (the free ranges
/// below it the heap would fit in held while it is made, the room before let
/// go right before). True: made, committed and zeroed. False: not made
/// (said); the room before is let go, free for the lead's reservation as
/// always.
pub fn lead_in_place() -> bool {
    if !lead_in_place_asked() {
        return false;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool.as_mut() else { return false };
    let Some(host) = crate::host::host() else { return false };
    let target = WHOLE[0].load(Relaxed);
    let lead = pool.base.saturating_sub(target);
    if target == 0 || lead == 0 {
        return false;
    }
    let mut fillers = hold_below(target, lead);
    // (A free range right below the lead too small for it alone joins the
    // room before once that is let go, and the heap would land there over
    // the lead's start: held as well, 2026-12-05.)
    if let Some(below) = free_right_below(target) {
        let hold = hold_at(below, target - below);
        if hold != 0 {
            fillers.push(hold);
        }
    }
    let_go_of_the_room_before();
    let made = cached_heap(&host.device, lead);
    let held = fillers.len();
    for hold in fillers {
        // SAFETY: our own reservation.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
    match made {
        Ok((heap, buffer, at)) if at == target => {
            crate::host::name(&buffer, || format!("title memory {at:#x}+{lead:#x} before the card's memory, in place"));
            pool.lead_in_place = Some((heap, buffer));
            LEAD_IN_PLACE.store(true, Relaxed);
            tracing::info!(
                at = format_args!("{at:#x}"),
                lead = format_args!("{lead:#x}"),
                held,
                "card pools: the lead in place: a heap of the PC's memory cached for the CPU at the lead's address; the card reads it there, no copy (VICTORY_POOL_LEAD_IN_PLACE)"
            );
            true
        }
        Ok((_, buffer, at)) => {
            // SAFETY: mapped when made; the heap goes with the buffer.
            unsafe { buffer.Unmap(0, None) };
            tracing::warn!(
                at = format_args!("{at:#x}"),
                wanted = format_args!("{target:#x}"),
                held,
                there = %occupants(target, lead),
                "card pools: the lead's heap was not mapped at the lead's address; the lead is copied as always (VICTORY_POOL_LEAD_IN_PLACE)"
            );
            false
        }
        Err(e) => {
            tracing::warn!(%e, "card pools: no heap of the PC's memory for the lead; the lead is copied as always (VICTORY_POOL_LEAD_IN_PLACE)");
            false
        }
    }
}

/// A heap of the PC's memory cached for the CPU, `size` bytes, a buffer over
/// it mapped for the CPU, and where it is mapped.
fn cached_heap(device: &ID3D12Device, size: u64) -> windows::core::Result<(ID3D12Heap, ID3D12Resource, u64)> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: a valid description; the out pointer is ours.
    unsafe { device.CreateHeap(&desc, &mut heap)? };
    let heap = heap.ok_or_else(windows::core::Error::empty)?;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer over the whole heap; the out pointer is ours.
    unsafe { device.CreatePlacedResource(&heap, 0, &buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
    let mut at = std::ptr::null_mut();
    // SAFETY: our buffer, mapped whole for the process's life.
    unsafe { buffer.Map(0, None, Some(&mut at))? };
    Ok((heap, buffer, at as u64))
}

/// The free ranges below `target` that `len` bytes would fit in (on the
/// granularity), each held by a reservation of ours: the driver's mapping,
/// taken from the bottom up, then has only `target` left. Their holds.
fn hold_below(target: u64, len: u64) -> Vec<u64> {
    let mut holds = Vec::new();
    for (start, end) in free_ranges(target, u64::MAX, u64::MAX) {
        let start = start.next_multiple_of(GRANULE);
        let end = end.min(target) / GRANULE * GRANULE;
        if end > start && end - start >= len {
            if holds.len() == MOST_FILLERS {
                break;
            }
            let hold = hold_at(start, end - start);
            if hold != 0 {
                holds.push(hold);
            }
        }
    }
    holds
}

/// Called by `xmem` in place of reserving the back for the title, with
/// [`back_in_place_asked`]: the back made a heap of ours whose mapping lies
/// at the back's address (the room behind the front, held till now, let go
/// right before; the free ranges below it the heap would fit in held while it
/// is made). True: made, the back's address is the heap's memory, committed
/// and zeroed. False: not made (said), and the room behind is free again for
/// the back's reservation as always.
pub fn back_in_place() -> bool {
    if !back_in_place_asked() {
        return false;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pool) = pool.as_mut() else { return false };
    let Some(host) = crate::host::host() else { return false };
    let target = pool.base + pool.front;
    if pool.back == 0 {
        return false;
    }
    let fillers = hold_below(target, pool.back);
    let_go_of_the_room_behind();
    let made = cached_heap(&host.device, pool.back);
    let release = |hold: u64| {
        // SAFETY: our own reservation.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    };
    let held = fillers.len();
    fillers.into_iter().for_each(release);
    match made {
        Ok((heap, buffer, at)) if at == target => {
            crate::host::name(&buffer, || format!("title memory {at:#x}+{:#x} behind the card's memory, in place", pool.back));
            pool.back_in_place = Some((heap, buffer));
            BACK_IN_PLACE.store(true, Relaxed);
            tracing::info!(
                at = format_args!("{at:#x}"),
                back = format_args!("{:#x}", pool.back),
                held,
                "card pools: the back in place: a heap of the PC's memory cached for the CPU at the back's address; the card reads it there, no copy (VICTORY_POOL_BACK_IN_PLACE)"
            );
            true
        }
        Ok((_, buffer, at)) => {
            // SAFETY: mapped when made; the heap goes with the buffer.
            unsafe { buffer.Unmap(0, None) };
            tracing::warn!(
                at = format_args!("{at:#x}"),
                wanted = format_args!("{target:#x}"),
                held,
                there = %occupants(target, pool.back),
                "card pools: the back's heap was not mapped at the back's address; the back is copied as always (VICTORY_POOL_BACK_IN_PLACE)"
            );
            false
        }
        Err(e) => {
            tracing::warn!(%e, "card pools: no heap of the PC's memory for the back; the back is copied as always (VICTORY_POOL_BACK_IN_PLACE)");
            false
        }
    }
}

/// A buffer of `size` bytes over the back heap from its start: the card's
/// side of the copy of the part behind the front (the same memory the
/// buffer across the front shows behind its front tiles).
pub(crate) fn back_buffer(size: u64) -> Option<ID3D12Resource> {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = pool.as_ref()?;
    let heap = pool.back_heap.as_ref()?;
    if size > pool.back {
        return None;
    }
    let host = crate::host::host()?;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer at the heap's start, within it; the out pointer is ours.
    if let Err(e) = unsafe { host.device.CreatePlacedResource(heap, 0, &buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) } {
        tracing::warn!(%e, "card pools: no buffer over the back heap");
        return None;
    }
    buffer
}

/// A buffer of `size` bytes over the heap of the copy before the card part.
pub(crate) fn lead_buffer(size: u64) -> Option<ID3D12Resource> {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let heap = pool.as_ref()?.lead_heap.as_ref()?.clone();
    drop(pool);
    let host = crate::host::host()?;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a buffer at the heap's start, within it; the out pointer is ours.
    if let Err(e) = unsafe { host.device.CreatePlacedResource(&heap, 0, &buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) } {
        tracing::warn!(%e, "card pools: no buffer over the heap before the card part");
        return None;
    }
    buffer
}

/// Title memory `[start, start + len)`, if it lies whole in the front: the
/// front heap's buffer, at the title memory's place in it (a copy in place,
/// `crate::shadow`'s: the title's bytes are the card's).
pub(crate) fn placed_in_front(start: u64, len: u64) -> Option<crate::inplace::Placed> {
    if in_whole(start, len) {
        let wholes = WHOLES.lock().unwrap_or_else(|e| e.into_inner());
        let w = wholes.iter().find(|w| start >= w.base && start + len.max(1) <= w.base + w.len)?;
        let bias = start - w.base;
        // SAFETY: a live buffer.
        let gpu = unsafe { w.buffer.GetGPUVirtualAddress() } + bias;
        return Some(crate::inplace::Placed { buffer: w.buffer.clone(), heap: w.heap.clone(), gpu, bias, keep: None });
    }
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = pool.as_ref()?;
    let lead_at = WHOLE[0].load(Relaxed);
    if let Some((heap, buffer)) = &pool.lead_in_place
        && let Some(bias) = front_bias(lead_at, pool.base - lead_at, start, len)
    {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + bias;
        return Some(crate::inplace::Placed { buffer: buffer.clone(), heap: heap.clone(), gpu, bias, keep: None });
    }
    if let Some((heap, buffer)) = &pool.back_in_place
        && let Some(bias) = front_bias(pool.base + pool.front, pool.back, start, len)
    {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + bias;
        return Some(crate::inplace::Placed { buffer: buffer.clone(), heap: heap.clone(), gpu, bias, keep: None });
    }
    let bias = front_bias(pool.base, pool.front, start, len)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.front_buffer.GetGPUVirtualAddress() } + bias;
    Some(crate::inplace::Placed { buffer: pool.front_buffer.clone(), heap: pool.front_heap.clone(), gpu, bias, keep: None })
}

/// Where title memory `[start, start + len)` lies in a front of `front` bytes
/// at `base` (an empty range as its first byte), if it lies there whole: the
/// offset in the front's buffer.
fn front_bias(base: u64, front: u64, start: u64, len: u64) -> Option<u64> {
    (start >= base && start + len.max(1) <= base + front).then(|| start - base)
}

/// How [`reserved_for`] maps a title buffer of `size` bytes from `start`
/// over a reservation whose card part of `front` bytes lies at `base` with
/// `back` bytes behind it, in 64 KiB tiles: the tiles before the card part
/// (the lead's copy), in it, and behind it (the back's copy), and the card
/// part's first tile the buffer's front tiles take. `None`: not a buffer
/// across the card part's edge, as [`reserved_for`] takes, or not on tiles.
#[derive(Debug, PartialEq, Eq)]
struct Across {
    /// The bytes before the card part (the lead's copy's heap).
    lead: u64,
    lead_tiles: u32,
    front_tiles: u32,
    back_tiles: u32,
    front_offset: u32,
}

fn across(base: u64, front: u64, back: u64, start: u64, size: u64) -> Option<Across> {
    const TILE: u64 = 64 << 10;
    let (front_end, end) = (base + front, base + front + back);
    // (A part before the card part: in the PC's memory, a copy of its own.)
    let lead = base.saturating_sub(start);
    // (A buffer whole in the card part is placed there as it is; one that
    // ends at the card part's end, with nothing behind it, is taken here.)
    let crosses = start < base && start + size > base || start + size > front_end;
    if start >= front_end || !crosses || start + size > end || !lead.is_multiple_of(TILE) || !(start.max(base) - base).is_multiple_of(TILE) {
        return None;
    }
    let lead_tiles = (lead / TILE) as u32;
    // (Up to the card part's end, or the buffer's if that comes first.)
    let front_tiles = (((start + size).min(front_end) - start.max(base)).div_ceil(TILE)) as u32;
    let back_tiles = (size.div_ceil(TILE) as u32).saturating_sub(lead_tiles + front_tiles);
    Some(Across { lead, lead_tiles, front_tiles, back_tiles, front_offset: ((start.max(base) - base) / TILE) as u32 })
}

/// A title buffer of `size` bytes from `start` that begins in the front and
/// reaches behind it: one buffer for the card whose tiles from `start` to the
/// front's end are the front heap's (the title's bytes, nothing to copy) and
/// whose tiles behind are the back heap's (the card's side of the copy of the
/// cached part, kept as any copy's). With the title address where the front
/// ends. Mapped on the host's queue, and waited for (once, while the title
/// loads).
pub(crate) fn reserved_for(start: u64, size: u64) -> Option<(ID3D12Resource, u64, u64)> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = pool.as_mut()?;
    let front_end = pool.base + pool.front;
    let Across { lead, lead_tiles, front_tiles, back_tiles, front_offset } = across(pool.base, pool.front, pool.back, start, size)?;
    let host = crate::host::host()?;
    if lead > 0 && pool.lead_heap.is_none() && pool.lead_in_place.is_none() {
        match make_heap(&host.device, D3D12_HEAP_TYPE_DEFAULT, lead) {
            Ok(h) => pool.lead_heap = Some(h),
            Err(e) => {
                tracing::warn!(%e, "card pools: no heap for the copy before the card part; copied as always");
                return None;
            }
        }
    }
    let device = &host.device;
    let mut reserved: Option<ID3D12Resource> = None;
    // SAFETY: a valid description; the out pointer is ours.
    if let Err(e) = unsafe { device.CreateReservedResource(&buffer_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved) } {
        tracing::warn!(%e, "card pools: no reserved buffer for the title's buffer across the front; copied as always");
        return None;
    }
    let reserved = reserved?;
    let queue = host.queue();
    let map = |at: u32, tiles: u32, heap: &ID3D12Heap, offset: u32| {
        let coordinate = D3D12_TILED_RESOURCE_COORDINATE { X: at, Y: 0, Z: 0, Subresource: 0 };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), Width: tiles, Height: 1, Depth: 1 };
        let flags = D3D12_TILE_RANGE_FLAG_NONE;
        // SAFETY: one region and one range, inside the buffer and the heap.
        unsafe {
            queue.UpdateTileMappings(&reserved, 1, Some(&coordinate), Some(&region), heap, 1, Some(&flags), Some(&offset), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE)
        };
    };
    // (The back in place: its tiles are the title's own memory.)
    let back_heap = pool.back_in_place.as_ref().map(|(h, _)| h).or(pool.back_heap.as_ref());
    if back_tiles > 0 && back_heap.is_none() {
        return None;
    }
    // (The lead in place: its tiles are the title's own memory, from the
    // buffer's start's place in it.)
    if let Some((lead_heap, _)) = pool.lead_in_place.as_ref().filter(|_| lead_tiles > 0) {
        map(0, lead_tiles, lead_heap, ((start - WHOLE[0].load(Relaxed)) / GRANULE) as u32);
    } else if let Some(lead_heap) = pool.lead_heap.as_ref().filter(|_| lead_tiles > 0) {
        map(0, lead_tiles, lead_heap, 0);
    }
    map(lead_tiles, front_tiles, &pool.front_heap, front_offset);
    if let Some(back_heap) = back_heap.filter(|_| back_tiles > 0) {
        map(lead_tiles + front_tiles, back_tiles, back_heap, 0);
    }
    // (Before any list uses it, on whichever queue: waited for here.)
    // SAFETY: a fence of ours on the host's queue; waited for once.
    let waited = unsafe {
        device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).and_then(|fence| {
            queue.Signal(&fence, 1)?;
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None)?;
            fence.SetEventOnCompletion(1, event)?;
            windows::Win32::System::Threading::WaitForSingleObject(event, 10_000);
            let _ = windows::Win32::Foundation::CloseHandle(event);
            Ok(())
        })
    };
    if let Err(e) = waited {
        tracing::warn!(%e, "card pools: the reserved buffer's mapping could not be waited for; copied as always");
        return None;
    }
    crate::host::name(&reserved, || format!("title buffer {start:#x}+{size:#x}: front in the card's memory mapped, the rest a copy"));
    tracing::info!(
        start = format_args!("{start:#x}"),
        size,
        lead_tiles,
        front_tiles,
        back_tiles,
        back_in_place = pool.back_in_place.is_some(),
        "card pools: the title's buffer across the card part: that part the title's own bytes on the card, before and behind it copies (behind it the title's own memory with the back in place)"
    );
    Some((reserved, pool.base, front_end))
}

/// The isolation test of the combination that hung the PC on 2026-12-01: CPU
/// stores into a heap of the card's memory mapped for the CPU while the card
/// works on it, alone, and with that heap also tile-mapped into a reserved
/// buffer (as [`reserved_for`] does). Its own device on the card with the most
/// memory of its own; no title. Run one stage a process:
///
/// `VICTORY_ISOLATION_STAGE=<1..4> cargo test -p victory-gpu --profile diag --features diagnostics --lib cardpool::tests::upload_heap_under_load -- --ignored --nocapture`
///
/// Stages: 1 the mapped heap alone; 2 the same heap also tile-mapped into a
/// reserved buffer the card reads and writes through; 3 as 2, the writers at
/// time-critical priority, each pinned to a core (as console titles run
/// theirs); 4 as 2, the writers loading now and then too. Each step is told on
/// stderr and appended to `VICTORY_ISOLATION_LOG` (`F:\gta\bench\isolation.log`
/// without it), flushed to the disk before the step runs: after a hang, its
/// last line names the step.
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};

    const TILE: u64 = 64 << 10;
    const FRONT: u64 = 85 << 20;
    const BACK: u64 = 100 << 20;
    /// The title's buffer starts this far into the front.
    const SKIP: u64 = 11 << 20;
    const SECONDS: u64 = 5;

    fn say(line: &str) {
        eprintln!("isolation: {line}");
        let path = std::env::var("VICTORY_ISOLATION_LOG").unwrap_or_else(|_| r"F:\gta\bench\isolation.log".into());
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
            let _ = writeln!(f, "{ms} {line}");
            let _ = f.sync_data();
        }
    }

    /// A device on the adapter with the most memory of its own.
    fn device() -> Option<ID3D12Device> {
        // SAFETY: plain DXGI and D3D12 calls; out pointers are ours.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let mut best: Option<(usize, IDXGIAdapter1, String)> = None;
            for i in 0.. {
                let Ok(a) = factory.EnumAdapters1(i) else { break };
                let Ok(d) = a.GetDesc1() else { continue };
                let name = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_string();
                if best.as_ref().is_none_or(|b| d.DedicatedVideoMemory > b.0) {
                    best = Some((d.DedicatedVideoMemory, a, name));
                }
            }
            let (_, adapter, name) = best?;
            say(&format!("adapter: {name}"));
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev).ok()?;
            dev
        }
    }

    struct Gpu {
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        value: u64,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
    }

    impl Gpu {
        fn new(device: &ID3D12Device) -> windows::core::Result<Gpu> {
            // SAFETY: valid descriptions.
            unsafe {
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
                let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok(Gpu { queue, fence, value: 0, allocator, list })
            }
        }

        /// Records `f` and runs it; false if the card has not finished in 5 s.
        fn run(&mut self, f: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
            // SAFETY: our list, allocator, queue and fence; waited for before reuse.
            unsafe {
                if self.allocator.Reset().is_err() || self.list.Reset(&self.allocator, None).is_err() {
                    return false;
                }
                f(&self.list);
                if self.list.Close().is_err() {
                    return false;
                }
                let Ok(list) = self.list.cast::<ID3D12CommandList>() else { return false };
                self.queue.ExecuteCommandLists(&[Some(list)]);
                self.value += 1;
                if self.queue.Signal(&self.fence, self.value).is_err() {
                    return false;
                }
                let Ok(event) = windows::Win32::System::Threading::CreateEventW(None, false, false, None) else { return false };
                let _ = self.fence.SetEventOnCompletion(self.value, event);
                let waited = windows::Win32::System::Threading::WaitForSingleObject(event, 5_000);
                let _ = windows::Win32::Foundation::CloseHandle(event);
                waited == windows::Win32::Foundation::WAIT_OBJECT_0
            }
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let mut r: Option<ID3D12Resource> = None;
        let props = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut desc = buffer_desc(size);
        if kind != D3D12_HEAP_TYPE_DEFAULT {
            desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        }
        // SAFETY: valid descriptions; the out pointer is ours.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)? };
        r.ok_or_else(windows::core::Error::empty)
    }

    /// CPU writers into `[at, at + len)` until `stop`: scattered stores, and a
    /// load every `load_every` stores when not 0. Time-critical and pinned with
    /// `pinned`.
    fn writers(at: usize, len: usize, pinned: bool, load_every: u64, stop: Arc<AtomicBool>, stores: Arc<AtomicU64>) -> Vec<std::thread::JoinHandle<()>> {
        (0..4)
            .map(|t| {
                let (stop, stores) = (stop.clone(), stores.clone());
                std::thread::spawn(move || {
                    if pinned {
                        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
                        // SAFETY: this thread.
                        unsafe {
                            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
                            SetThreadAffinityMask(GetCurrentThread(), 1 << (2 + t * 2));
                        }
                    }
                    let mut k: usize = t * 4096;
                    let mut n = 0u64;
                    let mut sum = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..4096 {
                            k = (k + 64 * 97) % (len - 4);
                            let p = (at + (k & !3)) as *mut u32;
                            // SAFETY: inside the mapping the test holds for the writers' life.
                            unsafe { p.write_volatile(n as u32) };
                            if load_every != 0 && n.is_multiple_of(load_every) {
                                // SAFETY: as above.
                                sum = sum.wrapping_add(unsafe { p.read_volatile() });
                            }
                            n += 1;
                        }
                        stores.fetch_add(4096, Ordering::Relaxed);
                    }
                    std::hint::black_box(sum);
                })
            })
            .collect()
    }

    /// `VICTORY_POOL_BACK_IN_PLACE`'s placement, on the card: a front heap
    /// (GPU upload, 47 MiB), the room behind it held, then let go and the
    /// back's heap (PC memory cached for the CPU, 100 MiB) made with the free
    /// ranges below held, as [`back_in_place`] does: its mapping must lie
    /// right behind the front's. Then the card reads and writes through a
    /// reserved buffer over both while the CPU writes the back.
    ///
    /// `cargo test -p victory-gpu --lib cardpool::tests::the_back_in_place_lies_behind_the_front -- --ignored --nocapture`
    /// (a test binary is linked with high-entropy randomisation on, so the
    /// mappings lie above the title's window there; only where they lie
    /// relative to each other is checked).
    #[test]
    #[ignore = "on the card: run alone, never beside the game"]
    fn the_back_in_place_lies_behind_the_front() {
        const FRONT_47: u64 = 47 << 20;
        let Some(device) = device() else {
            say("no device");
            return;
        };
        let (_fh, front_buffer, at) = front_heap(&device, FRONT_47).expect("a front heap");
        let behind = hold_at(at + FRONT_47, BACK);
        say(&format!("front mapped at {at:#x}, the room behind held: {}", behind != 0));
        let fillers = hold_below(at + FRONT_47, BACK);
        if behind != 0 {
            // SAFETY: our own reservation.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(behind as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
        let made = cached_heap(&device, BACK);
        for hold in &fillers {
            // SAFETY: our own reservations.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(*hold as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
        let (back_heap, back_buffer, back_at) = made.expect("a heap of the PC's memory cached for the CPU");
        say(&format!("back mapped at {back_at:#x} ({} ranges below held), wanted {:#x}: {}", fillers.len(), at + FRONT_47, occupants(back_at, BACK)));
        assert_eq!(back_at, at + FRONT_47, "the back's heap right behind the front's");
        // The card through one reserved buffer: front tiles, then back tiles.
        let mut gpu = Gpu::new(&device).expect("a queue");
        let len = FRONT_47 + BACK;
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a valid description; the out pointer is ours.
        unsafe { device.CreateReservedResource(&buffer_desc(len), D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.expect("a reserved buffer");
        let r = r.expect("a reserved buffer");
        let (front_tiles, back_tiles) = ((FRONT_47 / TILE) as u32, (BACK / TILE) as u32);
        for (x, tiles, heap) in [(0, front_tiles, &_fh), (front_tiles, back_tiles, &back_heap)] {
            let coordinate = D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: 0, Z: 0, Subresource: 0 };
            let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), Width: tiles, Height: 1, Depth: 1 };
            // SAFETY: one region and one range, inside the buffer and the heap.
            unsafe {
                gpu.queue.UpdateTileMappings(&r, 1, Some(&coordinate), Some(&region), heap, 1, Some(&D3D12_TILE_RANGE_FLAG_NONE), Some(&0), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE)
            };
        }
        assert!(gpu.run(|_| {}), "the tile mappings were not done in 5 s");
        let sink = committed(&device, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_STATE_COMMON).expect("a sink");
        let stop = Arc::new(AtomicBool::new(false));
        let stores = Arc::new(AtomicU64::new(0));
        let handles = writers(back_at as usize, BACK as usize, false, 1000, stop.clone(), stores.clone());
        let began = std::time::Instant::now();
        let mut rounds = 0;
        while began.elapsed().as_secs() < SECONDS {
            // SAFETY: an open list of ours; ranges inside the buffers.
            let ok = gpu.run(|l| unsafe {
                l.CopyBufferRegion(&sink, 0, &r, 0, len);
                l.CopyBufferRegion(&r, FRONT_47 + TILE, &sink, 0, TILE);
            });
            assert!(ok, "the card did not finish round {rounds}");
            rounds += 1;
        }
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
        // SAFETY: a plain query.
        let removed = unsafe { device.GetDeviceRemovedReason() };
        say(&format!("{rounds} rounds, {} M stores, the device: {removed:?}", stores.load(Ordering::Relaxed) >> 20));
        assert!(removed.is_ok());
        // SAFETY: mapped when made.
        unsafe {
            back_buffer.Unmap(0, None);
            front_buffer.Unmap(0, None);
        }
    }

    #[test]
    #[ignore = "needs a card with a resizable BAR; the game's version of this hung a PC (2026-12-01): one stage a process, and only when a hang is acceptable"]
    fn upload_heap_under_load() {
        let stage: u32 = std::env::var("VICTORY_ISOLATION_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        say(&format!("---- stage {stage} starts"));
        let Some(device) = device() else {
            say("no device");
            return;
        };
        let mut gpu = Gpu::new(&device).expect("a queue");
        say("making the mapped heap");
        let up = make_heap(&device, D3D12_HEAP_TYPE_GPU_UPLOAD, FRONT).expect("a GPU upload heap");
        let mut cpu: Option<ID3D12Resource> = None;
        // SAFETY: a buffer over the whole heap; the out pointer is ours.
        unsafe { device.CreatePlacedResource(&up, 0, &buffer_desc(FRONT), D3D12_RESOURCE_STATE_COMMON, None, &mut cpu) }.expect("a placed buffer");
        let cpu = cpu.expect("a placed buffer");
        let mut at = std::ptr::null_mut();
        // SAFETY: our buffer, mapped whole while the test runs.
        unsafe { cpu.Map(0, None, Some(&mut at)) }.expect("mapped");
        say(&format!("mapped at {:#x}", at as usize));
        let sink = committed(&device, D3D12_HEAP_TYPE_DEFAULT, FRONT + BACK, D3D12_RESOURCE_STATE_COMMON).expect("a sink");
        let source = committed(&device, D3D12_HEAP_TYPE_UPLOAD, 1 << 20, D3D12_RESOURCE_STATE_GENERIC_READ).expect("a source");
        // The card's buffer: the mapped buffer itself (1), or a reserved one over both heaps (2+).
        let target = if stage == 1 {
            cpu.clone()
        } else {
            say("making the back heap and the reserved buffer, mapping its tiles");
            let own = make_heap(&device, D3D12_HEAP_TYPE_DEFAULT, BACK).expect("a default heap");
            let len = FRONT - SKIP + BACK;
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: a valid description; the out pointer is ours.
            unsafe { device.CreateReservedResource(&buffer_desc(len), D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.expect("a reserved buffer");
            let r = r.expect("a reserved buffer");
            let (front_tiles, back_tiles) = (((FRONT - SKIP) / TILE) as u32, (BACK / TILE) as u32);
            for (x, tiles, heap, offset) in [(0, front_tiles, &up, (SKIP / TILE) as u32), (front_tiles, back_tiles, &own, 0)] {
                let coordinate = D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: 0, Z: 0, Subresource: 0 };
                let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), Width: tiles, Height: 1, Depth: 1 };
                let flags = D3D12_TILE_RANGE_FLAG_NONE;
                // SAFETY: one region and one range, inside the buffer and the heap.
                unsafe {
                    gpu.queue.UpdateTileMappings(&r, 1, Some(&coordinate), Some(&region), heap, 1, Some(&flags), Some(&offset), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE)
                };
            }
            assert!(gpu.run(|_| {}), "the tile mappings were not done in 5 s");
            std::mem::forget(own);
            r
        };
        let span = if stage == 1 { FRONT } else { FRONT - SKIP + BACK };
        let stop = Arc::new(AtomicBool::new(false));
        let stores = Arc::new(AtomicU64::new(0));
        say(&format!("writers start (pinned and time-critical: {}, loads: {})", stage == 3, stage == 4));
        let handles = writers(at as usize, FRONT as usize, stage == 3, if stage == 4 { 1000 } else { 0 }, stop.clone(), stores.clone());
        let began = std::time::Instant::now();
        let mut rounds = 0u64;
        let mut ok = true;
        while began.elapsed().as_secs() < SECONDS {
            // The card reads all of it and writes into its first part and (2+) its back.
            ok = gpu.run(|l| {
                // SAFETY: an open list of ours; ranges inside the buffers.
                unsafe {
                    l.CopyBufferRegion(&sink, 0, &target, 0, span);
                    l.CopyBufferRegion(&target, TILE, &source, 0, 1 << 20);
                    if stage >= 2 {
                        l.CopyBufferRegion(&target, FRONT - SKIP + TILE, &source, 0, 1 << 20);
                    }
                }
            });
            if !ok {
                say(&format!("the card did not finish round {rounds} in 5 s"));
                break;
            }
            rounds += 1;
            if rounds.is_multiple_of(50) {
                say(&format!("{rounds} rounds, {} M stores", stores.load(Ordering::Relaxed) >> 20));
            }
        }
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
        say(&format!(
            "---- stage {stage} done: {rounds} rounds in {:.1} s, {} M stores, card ok {ok}",
            began.elapsed().as_secs_f64(),
            stores.load(Ordering::Relaxed) >> 20
        ));
        // SAFETY: mapped above.
        unsafe { cpu.Unmap(0, None) };
    }
}

/// The card pools' report to the player ([`report_if_unmade`]), without a
/// device, a window or the environment: when it is made, what it says, and
/// where it sends the player.
#[cfg(test)]
mod report_tests {
    use super::{REPORT_CAPTION, REPORT_URL, gives_up_before_trying, report_text, should_report, unsupported_text};

    const SIZE: u64 = 185 << 20;

    #[test]
    fn told_only_when_the_asked_reservation_was_not_made() {
        assert!(should_report(Some(SIZE), SIZE, false, true, false));
        // made after all: nothing to tell
        assert!(!should_report(Some(SIZE), SIZE, true, true, false));
        // another reservation of the title's, or card pools not asked for
        assert!(!should_report(Some(SIZE), 100 << 20, false, true, false));
        assert!(!should_report(None, SIZE, false, true, false));
    }

    #[test]
    fn told_once_and_not_when_switched_off() {
        // VICTORY_CARD_POOLS_POPUP=0
        assert!(!should_report(Some(SIZE), SIZE, false, false, false));
        // already shown this run
        assert!(!should_report(Some(SIZE), SIZE, false, true, true));
    }

    #[test]
    fn the_text_says_what_failed_on_which_card_and_where_the_log_is() {
        let text = report_text("no heap in the card's memory", "NVIDIA GeForce RTX 3080 (10052 MB of its own memory)", r"C:\logs\victory-sandbar-play-1.log");
        assert!(text.contains("What failed: no heap in the card's memory\n"));
        assert!(text.contains("Graphics card: NVIDIA GeForce RTX 3080 (10052 MB of its own memory)\n"));
        assert!(text.contains(concat!("\n", r"C:\logs\victory-sandbar-play-1.log", "\n")));
        assert!(text.contains("resizable BAR"));
        assert!(text.contains("Ctrl+C"));
        assert!(text.ends_with("Open the report form now?"));
    }

    #[test]
    fn the_text_has_no_stray_indentation_or_line_breaks() {
        let text = report_text("x", "y", "z");
        // (A string continued with `\` drops the next line's spaces; a broken
        // one keeps them in the middle of a sentence.)
        assert!(!text.contains("  "), "double spaces: {text:?}");
        assert!(!text.lines().any(|l| l.starts_with(' ')), "an indented line: {text:?}");
        // the paragraphs: intro, what failed + card, what happens, how to report with the log, the question
        assert_eq!(text.split("\n\n").count(), 5, "{text:?}");
    }

    #[test]
    fn given_up_before_a_try_only_when_the_device_says_no() {
        // Windows 10, resizable BAR off or an older driver: no heap tried (issue #1)
        assert!(gives_up_before_trying(Some(false)));
        assert!(!gives_up_before_trying(Some(true)));
        // a runtime that does not answer: tried as before
        assert!(!gives_up_before_trying(None));
    }

    #[test]
    fn the_unsupported_text_says_what_is_needed_and_asks_for_no_report() {
        let text = unsupported_text("NVIDIA GeForce RTX 3060 Ti (8024 MB of its own memory)");
        assert!(text.contains("Graphics card: NVIDIA GeForce RTX 3060 Ti (8024 MB of its own memory)\n"));
        assert!(text.contains("Windows 11") && text.contains("Windows 10") && text.contains("resizable BAR"));
        assert!(text.contains(r"VICTORY_CARD_POOLS=0 to %LOCALAPPDATA%\victory\sandbar-settings.txt"));
        assert!(text.contains("nothing to report"));
        assert!(!text.contains("report form") && !text.contains('?'));
        assert!(!text.contains("  "), "double spaces: {text:?}");
        assert!(!text.lines().any(|l| l.starts_with(' ')), "an indented line: {text:?}");
        assert_eq!(text.split("\n\n").count(), 4, "{text:?}");
    }

    #[test]
    fn the_report_goes_to_sandbars_memory_form() {
        assert!(REPORT_URL.starts_with("https://github.com/SandBar-developer/VIctory-SandBar/issues/new?"));
        assert!(REPORT_URL.contains("template=0-memory.yml"));
        // a URL a browser takes as it is: no spaces or raw brackets
        assert!(!REPORT_URL.contains(' ') && !REPORT_URL.contains('[') && !REPORT_URL.contains(']'));
        assert!(REPORT_CAPTION.contains("card pools"));
    }
}

/// The card pools' arithmetic, without a device or the environment: what
/// `VICTORY_CARD_POOLS` asks for, which ranges touch or lie in the parts
/// made, and how a title buffer is laid over the card part.
#[cfg(test)]
mod mapping_tests {
    use super::{Across, across, card_blocks, front_bias, lies_within, parse_pools, touches};

    const MIB: u64 = 1 << 20;
    const TILE: u64 = 64 << 10;

    #[test]
    fn the_pools_asked_for_are_read_in_mib() {
        // the memory model's default: lead in the PC's memory, then the card part
        assert_eq!(parse_pools("185:38:47"), Some((185 * MIB, 38 * MIB, 47 * MIB)));
        // two numbers: no lead
        assert_eq!(parse_pools("185:47"), Some((185 * MIB, 0, 47 * MIB)));
        // each number trimmed
        assert_eq!(parse_pools(" 185 : 38 :47 "), Some((185 * MIB, 38 * MIB, 47 * MIB)));
        // lead and card part fill it whole: nothing behind
        assert_eq!(parse_pools("185:138:47"), Some((185 * MIB, 138 * MIB, 47 * MIB)));
        // MiB are whole 64 KiB tiles, so any sizes that fit are on tiles
        let (_, lead, card) = parse_pools("3:1:1").unwrap();
        assert!(lead % TILE == 0 && card % TILE == 0);
    }

    #[test]
    fn pools_that_cannot_be_made_are_not_asked_for() {
        for v in [
            "",
            "185",
            "185:1:2:3",
            "185:0",
            "185:38:0",
            "185:150:47",
            "185:139:47",
            "47:48",
            "185:-1:47",
            "185:38.5:47",
            "185:x:47",
            "185::47",
            "on",
        ] {
            assert_eq!(parse_pools(v), None, "{v:?}");
        }
    }

    #[test]
    fn a_range_touches_a_part_by_any_byte() {
        let (lo, hi) = (0x1000, 0x2000);
        assert!(touches(lo, hi, lo, 1));
        assert!(touches(lo, hi, hi - 1, 1));
        assert!(touches(lo, hi, lo - 1, 2));
        assert!(!touches(0, u64::MAX, 0x10, 0x10), "none made");
        assert!(!touches(lo, hi, lo - 1, 1), "ends where it begins");
        assert!(!touches(lo, hi, hi, 1), "begins where it ends");
        // an empty range is its first byte
        assert!(touches(lo, hi, lo, 0));
        assert!(!touches(lo, hi, lo - 1, 0));
        assert!(!touches(lo, hi, hi, 0));
        // reaching past the top of the address space: no overflow
        assert!(touches(lo, u64::MAX, u64::MAX - 1, u64::MAX));
    }

    #[test]
    fn a_range_lies_in_a_part_only_whole() {
        let (lo, hi) = (0x1000, 0x2000);
        assert!(lies_within(lo, hi, lo, hi - lo));
        assert!(lies_within(lo, hi, lo + 0x10, 0x10));
        assert!(!lies_within(lo, hi, lo, hi - lo + 1));
        assert!(!lies_within(lo, hi, lo - 1, 2));
        assert!(!lies_within(0, hi, 0, 0x10), "none made");
        assert!(!lies_within(lo, hi, lo, u64::MAX), "no overflow");
    }

    #[test]
    fn writes_are_counted_by_the_64_kib_blocks_they_touch() {
        assert_eq!(card_blocks(0, 1), 0..1);
        assert_eq!(card_blocks(0, 0), 0..1, "an empty range is its first byte's block");
        assert_eq!(card_blocks(TILE - 1, 2), 0..2);
        assert_eq!(card_blocks(TILE, TILE), 1..2);
        assert_eq!(card_blocks(TILE, TILE + 1), 1..3);
        assert_eq!(card_blocks(5 * TILE + 3, 0), 5..6);
    }

    #[test]
    fn memory_whole_in_the_front_is_placed_at_its_offset() {
        let (base, front) = (0x1_0000_0000, 47 * MIB);
        assert_eq!(front_bias(base, front, base, front), Some(0));
        assert_eq!(front_bias(base, front, base + 0x100, 0), Some(0x100));
        assert_eq!(front_bias(base, front, base + front - 1, 1), Some(front - 1));
        assert_eq!(front_bias(base, front, base + front - 1, 2), None, "past the front's end");
        assert_eq!(front_bias(base, front, base + front, 0), None, "an empty range at the end is its first byte, behind");
        assert_eq!(front_bias(base, front, base - 1, 2), None, "begins before the front");
    }

    /// The card part at `BASE`, as `VICTORY_CARD_POOLS=185:38:47` makes it.
    const BASE: u64 = 0x1_0000_0000;
    const FRONT: u64 = 47 * MIB;
    const BACK: u64 = 100 * MIB;

    fn plan(start: u64, size: u64) -> Option<Across> {
        across(BASE, FRONT, BACK, start, size)
    }

    #[test]
    fn a_buffer_from_the_lead_through_the_card_part_to_the_back_is_three_mappings() {
        let a = plan(BASE - 37 * MIB, 174 * MIB).unwrap();
        assert_eq!(a, Across { lead: 37 * MIB, lead_tiles: 37 * 16, front_tiles: 47 * 16, back_tiles: 90 * 16, front_offset: 0 });
        assert_eq!(u64::from(a.lead_tiles + a.front_tiles + a.back_tiles), (174 * MIB).div_ceil(TILE));
        // from the lead to the card part's end, nothing behind
        let a = plan(BASE - MIB, 48 * MIB).unwrap();
        assert_eq!((a.lead_tiles, a.front_tiles, a.back_tiles), (16, 47 * 16, 0));
        // from the lead into the card part, ending in it (and not on a tile)
        let a = plan(BASE - MIB, MIB + 1).unwrap();
        assert_eq!((a.lead_tiles, a.front_tiles, a.back_tiles), (16, 1, 0));
    }

    #[test]
    fn a_buffer_from_inside_the_card_part_takes_its_tiles_from_there() {
        let a = plan(BASE + 10 * MIB, 50 * MIB).unwrap();
        assert_eq!(a, Across { lead: 0, lead_tiles: 0, front_tiles: 37 * 16, back_tiles: 13 * 16, front_offset: 10 * 16 });
        // a size not on tiles: its last tile behind
        let a = plan(BASE + 46 * MIB, MIB + 1).unwrap();
        assert_eq!((a.lead_tiles, a.front_tiles, a.back_tiles, a.front_offset), (0, 16, 1, 46 * 16));
        // to the reservation's very end
        let a = plan(BASE, FRONT + BACK).unwrap();
        assert_eq!((a.front_tiles, a.back_tiles), (47 * 16, 100 * 16));
    }

    #[test]
    fn buffers_not_across_the_card_parts_edge_are_left_as_they_are() {
        // whole in the card part, or ending at its end: placed as they are
        assert_eq!(plan(BASE + MIB, MIB), None);
        assert_eq!(plan(BASE + MIB, 46 * MIB), None);
        assert_eq!(plan(BASE, FRONT), None);
        // whole in the lead, or ending where the card part begins
        assert_eq!(plan(BASE - 2 * MIB, MIB), None);
        assert_eq!(plan(BASE - MIB, MIB), None);
        // beginning at the card part's end or behind
        assert_eq!(plan(BASE + FRONT, MIB), None);
        assert_eq!(plan(BASE + FRONT + MIB, MIB), None);
        // reaching past the reservation's end
        assert_eq!(plan(BASE + 10 * MIB, 200 * MIB), None);
        assert_eq!(plan(BASE, FRONT + BACK + 1), None);
        // not on a tile: in the lead, or in the card part
        assert_eq!(plan(BASE - TILE / 2, 100 * MIB), None);
        assert_eq!(plan(BASE + TILE / 2, 100 * MIB), None);
    }
}

#[cfg(test)]
mod placement_tests {
    use super::{GRANULE, decoy, placement, separator};

    const MIB: u64 = 1 << 20;
    const LEAD: u64 = 38 * MIB;
    const FRONT: u64 = 47 * MIB;
    const BACK: u64 = 100 * MIB;
    const TOP: u64 = 1 << 37;
    /// The free range left below the reservation.
    const DECOY: u64 = FRONT - GRANULE;

    #[test]
    fn a_free_range_just_too_small_for_the_heap_is_left_below_the_reservation() {
        assert_eq!(decoy(FRONT), DECOY);
        assert_eq!(decoy(FRONT + 100), DECOY);
        assert_eq!(decoy(GRANULE), 0);
        // fits the whole but not with the free range below: not this one
        let free = [(0x5000_0000, 0x5000_0000 + LEAD + FRONT + BACK), (0x9000_0000, 0x9000_0000 + DECOY + LEAD + FRONT + BACK)];
        let (start, _) = placement(&free, LEAD, FRONT, BACK, TOP, 0).unwrap();
        assert_eq!(start, 0x9000_0000 + DECOY);
    }

    #[test]
    fn with_no_part_before_a_granule_is_held_between_the_free_range_below_and_the_heaps() {
        assert_eq!(separator(0), GRANULE);
        assert_eq!(separator(LEAD), 0);
        let free = [(0x5000_0000, 0x5000_0000 + 400 * MIB)];
        let (start, fillers) = placement(&free, 0, FRONT, BACK, TOP, 0).unwrap();
        // the free range below, then the granule held, then the heap's range
        assert_eq!(start, 0x5000_0000 + DECOY + GRANULE);
        assert_eq!(fillers, vec![(0x5000_0000 + DECOY, 0x5000_0000 + DECOY + GRANULE)]);
        // the free range below stays too small for the heap
        assert!(start - GRANULE - 0x5000_0000 < FRONT);
        // with a part before, nothing between: its hold parts them
        let (start, fillers) = placement(&free, LEAD, FRONT, BACK, TOP, 0).unwrap();
        assert_eq!(start, 0x5000_0000 + DECOY);
        assert!(fillers.is_empty());
    }

    #[test]
    fn a_range_taken_while_held_is_passed_over_but_held_if_the_heap_fits_in_it() {
        let free = [(0x5000_0000, 0x5000_0000 + 400 * MIB), (0x9000_0000, 0x9000_0000 + 400 * MIB)];
        let (first, _) = placement(&free, LEAD, FRONT, BACK, TOP, 0).unwrap();
        assert_eq!(first, 0x5000_0000 + DECOY);
        // the first taken: from just past its start on
        let (start, fillers) = placement(&free, LEAD, FRONT, BACK, TOP, 0x5000_0000 + GRANULE).unwrap();
        assert_eq!(start, 0x9000_0000 + DECOY);
        assert_eq!(fillers, vec![(0x5000_0000, 0x5000_0000 + 400 * MIB)]);
        // what is left of it above the taker counts again
        let free = [(0x5000_0000, 0x5010_0000), (0x5100_0000, 0x5000_0000 + 400 * MIB)];
        let (start, fillers) = placement(&free, LEAD, FRONT, BACK, TOP, 0x5000_0000 + GRANULE).unwrap();
        assert_eq!(start, 0x5100_0000 + DECOY);
        assert!(fillers.is_empty());
    }

    #[test]
    fn the_lowest_range_it_fits_in_and_the_gaps_below_the_heap_fits_in() {
        let free = [
            // too small for the heap: left free
            (0x1000_0000, 0x1000_0000 + 10 * MIB),
            // the heap fits, the whole does not: held
            (0x2000_0000, 0x2000_0000 + 60 * MIB),
            // the whole fits
            (0x5000_0000, 0x5000_0000 + 400 * MIB),
            (0x9000_0000, 0x9000_0000 + 400 * MIB),
        ];
        let (start, fillers) = placement(&free, LEAD, FRONT, BACK, TOP, 0).unwrap();
        assert_eq!(start, 0x5000_0000 + DECOY);
        assert_eq!(fillers, vec![(0x2000_0000, 0x2000_0000 + 60 * MIB)]);
    }

    #[test]
    fn ranges_on_the_allocation_granularity_and_below_the_window_top() {
        // starts 4 KiB past a granule: rounded up, and then too small
        let free = [(0x5000_1000, 0x5000_0000 + LEAD + FRONT + BACK), (0x6000_1000, 0x7000_0000)];
        let (start, fillers) = placement(&free, LEAD, FRONT, BACK, TOP, 0).unwrap();
        assert_eq!(start, 0x6000_0000 + GRANULE + DECOY);
        assert_eq!(fillers, vec![(0x5000_0000 + GRANULE, 0x5000_0000 + LEAD + FRONT + BACK)]);
        // a range running over the window's top counts only below it
        let free = [(TOP - 100 * MIB, TOP + (1 << 30))];
        assert!(placement(&free, LEAD, FRONT, BACK, TOP, 0).is_none());
    }

    #[test]
    fn none_without_a_range_or_with_too_many_gaps() {
        assert!(placement(&[], LEAD, FRONT, BACK, TOP, 0).is_none());
        let gaps: Vec<(u64, u64)> = (0..1000u64).map(|i| (0x1_0000_0000 + i * 0x1000_0000, 0x1_0000_0000 + i * 0x1000_0000 + 100 * MIB)).collect();
        let mut free = gaps.clone();
        free.push((0x100_0000_0000, 0x100_4000_0000));
        assert!(placement(&free, LEAD, FRONT, BACK, TOP, 0).is_none());
        // with no part before or behind, the heap's own range
        let (start, fillers) = placement(&gaps, 0, FRONT, 0, TOP, 0).unwrap();
        assert_eq!(start, 0x1_0000_0000 + DECOY + GRANULE);
        assert_eq!(fillers, vec![(0x1_0000_0000 + DECOY, 0x1_0000_0000 + DECOY + GRANULE)]);
    }
}
