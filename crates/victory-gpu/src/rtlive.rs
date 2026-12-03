//! `VICTORY_HWRT_LIVE=1` (off by default): the ray-tracing experiments chosen
//! while the title runs.
//!
//! Each experiment used to be a switch that picked the form of a translation,
//! so trying one meant translating every shader again (about 7 minutes on the
//! city save) and starting again: the running minimum of hit distances
//! (`VICTORY_HWRT_MIN_T`, Darner 33ceb0a), the synthetic triangle's steady
//! normal (`VICTORY_HWRT_SYNTH_UP`), the NaN scrub of colours and image
//! stores (`VICTORY_NAN_SCRUB`) and its infinities held to ±65504
//! (`VICTORY_NAN_SCRUB_INF_CLAMP`). With hardware RT the reflections on the
//! city save "loop over the brightness range" and flicker, not with the
//! title's own RT, and neither the steady normal nor the scrub stopped it
//! (2026-12-03): what is left to try is cheaper to flip than to restart for.
//!
//! With this switch the translator puts them all in, and a scrub of floats
//! stored to buffers besides (`victory_shader::emit::hw_rt_live`); a shader
//! with any of them reads a flags dword from the root UAV
//! `victory_shader::emit::SLOT_LIVE`, which this module keeps: a 44-byte
//! buffer in the card's memory the CPU maps where there is a resizable BAR
//! (else in the PC's), whose first dword is written once a frame from
//! [`FLAGS`]. The flags start from `VICTORY_HWRT_LIVE_FLAGS` (hex), else
//! from the menu's rows (`VICTORY_RTLIVE_*`, saved like the other rows), else
//! from the experiments' own switches; the F1 menu's rows RT MIN T, RT SYNTH
//! UP, SCRUB IMAGES, SCRUB BUFFERS and INF CLAMP change them at once.
//!
//! In diagnostics builds the shaders also count, in the dwords after it, the
//! non-finite values each kind of store meets (colours, image stores, typed
//! buffers, raw and structured buffers, global stores; NaN and infinity
//! apart), whether or not the flags scrub them: the counts say whether there
//! are any without changing the picture. They are read every 60 frames and
//! logged every 5 seconds.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use victory_shader::emit::{
    LIVE_DWORDS, LIVE_FLAGS, LIVE_INF_CLAMP, LIVE_MIN_T, LIVE_SCRUB_BUFFERS, LIVE_SCRUB_IMAGES, LIVE_SYNTH_UP,
};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// The menu's rows: the variable each sets, and its flag.
pub(crate) const ROWS: [(&str, u32); 5] = [
    ("VICTORY_RTLIVE_MIN_T", LIVE_MIN_T),
    ("VICTORY_RTLIVE_SYNTH_UP", LIVE_SYNTH_UP),
    ("VICTORY_RTLIVE_SCRUB_IMAGES", LIVE_SCRUB_IMAGES),
    ("VICTORY_RTLIVE_SCRUB_BUFFERS", LIVE_SCRUB_BUFFERS),
    ("VICTORY_RTLIVE_INF_CLAMP", LIVE_INF_CLAMP),
];

/// The experiments' own switches, which give the flags at the start when
/// neither `VICTORY_HWRT_LIVE_FLAGS` nor the menu's rows say.
const SWITCHES: [(&str, u32); 4] = [
    ("VICTORY_HWRT_MIN_T", LIVE_MIN_T),
    ("VICTORY_HWRT_SYNTH_UP", LIVE_SYNTH_UP),
    ("VICTORY_NAN_SCRUB", LIVE_SCRUB_IMAGES),
    ("VICTORY_NAN_SCRUB_INF_CLAMP", LIVE_INF_CLAMP),
];

/// The flags the shaders read, from the next frame on. `u32::MAX`: not
/// read from the environment yet.
static FLAGS: AtomicU32 = AtomicU32::new(u32::MAX);

/// The flags at the start, from the environment as `get` gives it: the hex
/// value of `VICTORY_HWRT_LIVE_FLAGS`, else the menu's rows if any is set,
/// else the experiments' own switches (`1` each). Pure, for testing.
fn initial(get: impl Fn(&str) -> Option<String>) -> u32 {
    if let Some(v) = get("VICTORY_HWRT_LIVE_FLAGS") {
        let v = v.trim();
        if let Ok(f) = u32::from_str_radix(v.strip_prefix("0x").unwrap_or(v), 16) {
            return f;
        }
    }
    let of = |list: &[(&str, u32)]| list.iter().filter(|(name, _)| get(name).is_some_and(|v| v.trim() == "1")).fold(0, |f, (_, b)| f | b);
    if ROWS.iter().any(|(name, _)| get(name).is_some()) {
        return of(&ROWS);
    }
    of(&SWITCHES)
}

/// The flags now.
pub(crate) fn flags() -> u32 {
    let f = FLAGS.load(Ordering::Relaxed);
    if f != u32::MAX {
        return f;
    }
    let f = initial(|name| std::env::var(name).ok());
    let _ = FLAGS.compare_exchange(u32::MAX, f, Ordering::Relaxed, Ordering::Relaxed);
    FLAGS.load(Ordering::Relaxed)
}

/// A menu row changed: `var` (one of [`ROWS`]) is now `on`.
pub(crate) fn set(var: &str, on: bool) {
    let Some(&(_, bit)) = ROWS.iter().find(|(name, _)| *name == var) else { return };
    let f = flags();
    let f = if on { f | bit } else { f & !bit };
    FLAGS.store(f, Ordering::Relaxed);
}

/// Whether the menu row `var` is on now (what it shows).
pub(crate) fn row_on(var: &str) -> Option<bool> {
    let &(_, bit) = ROWS.iter().find(|(name, _)| *name == var)?;
    Some(flags() & bit != 0)
}

struct Live {
    _buffer: ID3D12Resource,
    data: *mut u32,
    gpu: u64,
    /// The frame the flags were last written in.
    frame: u64,
    #[cfg(feature = "diagnostics")]
    counts: Counts,
}

// SAFETY: the mapping is of a buffer the struct owns; all access is under
// the mutex.
unsafe impl Send for Live {}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// The buffer's GPU address, for a draw or dispatch whose shaders bind
/// `SLOT_LIVE`. The first call of a frame writes the flags (and, every 60
/// frames in diagnostics builds, reads the counts).
pub(crate) fn address() -> Option<u64> {
    let mut guard = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let bytes = u64::from(LIVE_DWORDS) * 4;
        let h = host()?;
        let (buffer, data) = h.mapped_card_buffer(bytes, true).or_else(|| h.shared_buffer(bytes))?;
        crate::host::name(&buffer, || "ray-tracing experiments' flags and counts (VICTORY_HWRT_LIVE)".to_owned());
        // SAFETY: a fresh mapping of that many bytes; written only.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::info!(
            flags = format_args!("{:#x}", flags()),
            "hardware RT experiments chosen while the title runs (VICTORY_HWRT_LIVE=1): {}",
            describe(flags())
        );
        *guard = Some(Live {
            _buffer: buffer,
            data: data.cast::<u32>(),
            gpu,
            frame: u64::MAX,
            #[cfg(feature = "diagnostics")]
            counts: Counts::default(),
        });
    }
    let live = guard.as_mut()?;
    let frame = crate::frame::current();
    if live.frame != frame {
        live.frame = frame;
        // SAFETY: inside the mapping; the card only reads this dword.
        unsafe { live.data.add(LIVE_FLAGS as usize).write_volatile(flags()) };
        #[cfg(feature = "diagnostics")]
        live.counts.look(live.data, frame);
    }
    Some(live.gpu)
}

/// The flags in words, for the log.
fn describe(f: u32) -> String {
    const NAMES: [(u32, &str); 5] = [
        (LIVE_MIN_T, "min_t"),
        (LIVE_SYNTH_UP, "synth_up"),
        (LIVE_SCRUB_IMAGES, "scrub_images"),
        (LIVE_SCRUB_BUFFERS, "scrub_buffers"),
        (LIVE_INF_CLAMP, "inf_clamp"),
    ];
    let on: Vec<&str> = NAMES.iter().filter(|(b, _)| f & b != 0).map(|(_, n)| *n).collect();
    if on.is_empty() { "none on".to_owned() } else { on.join(", ") }
}

/// Diagnostics builds: the non-finite values counted by the shaders.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Counts {
    /// The dwords as last read (the card only adds: the difference is new).
    seen: [u32; 10],
    /// Since the last line.
    sum: [u64; 10],
    read_at: u64,
    said_at: Option<std::time::Instant>,
}

#[cfg(feature = "diagnostics")]
impl Counts {
    /// Every 60 frames: what the card added since; every 5 s a line.
    fn look(&mut self, data: *mut u32, frame: u64) {
        if frame.saturating_sub(self.read_at) < 60 {
            return;
        }
        self.read_at = frame;
        for k in 0..10 {
            // SAFETY: inside the mapping; the card may be adding to it.
            let now = unsafe { data.add(1 + k).read_volatile() };
            self.sum[k] += u64::from(now.wrapping_sub(self.seen[k]));
            self.seen[k] = now;
        }
        let at = std::time::Instant::now();
        let since = *self.said_at.get_or_insert(at);
        let secs = at.duration_since(since).as_secs_f64();
        if secs < 5.0 {
            return;
        }
        self.said_at = Some(at);
        tracing::info!("{}", line(flags(), &self.sum, secs));
        self.sum = [0; 10];
    }
}

/// The 5-second line: the flags, then per kind of store the NaNs and
/// infinities its shaders met. Pure, for testing.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn line(flags: u32, sum: &[u64; 10], secs: f64) -> String {
    const KINDS: [&str; 5] = ["colour", "image", "typed buffer", "raw buffer", "global"];
    let kinds: Vec<String> =
        KINDS.iter().enumerate().map(|(k, name)| format!("{name} {}/{}", sum[2 * k], sum[2 * k + 1])).collect();
    format!(
        "hardware RT live (VICTORY_HWRT_LIVE) flags {flags:#x} ({}): non-finite values stored in {secs:.1} s, NaN/Inf: {} \
         (counted whether or not the flags scrub them; buffers: only words computed as floats)",
        describe(flags),
        kinds.join(", "),
    )
}

#[cfg(test)]
mod tests {
    use super::{LIVE_INF_CLAMP, LIVE_MIN_T, LIVE_SCRUB_BUFFERS, LIVE_SCRUB_IMAGES, LIVE_SYNTH_UP, initial, line};

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned())
    }

    #[test]
    fn the_flags_start_from_the_hex_value_then_the_rows_then_the_switches() {
        assert_eq!(initial(env(&[])), 0);
        assert_eq!(initial(env(&[("VICTORY_HWRT_LIVE_FLAGS", "0x1c"), ("VICTORY_RTLIVE_MIN_T", "1")])), 0x1c);
        assert_eq!(initial(env(&[("VICTORY_HWRT_LIVE_FLAGS", "5")])), LIVE_MIN_T | LIVE_SCRUB_IMAGES);
        // The rows, once one is set, over the switches.
        assert_eq!(
            initial(env(&[("VICTORY_RTLIVE_SCRUB_BUFFERS", "1"), ("VICTORY_RTLIVE_MIN_T", ""), ("VICTORY_HWRT_SYNTH_UP", "1")])),
            LIVE_SCRUB_BUFFERS
        );
        assert_eq!(
            initial(env(&[("VICTORY_HWRT_MIN_T", "1"), ("VICTORY_HWRT_SYNTH_UP", "1"), ("VICTORY_NAN_SCRUB", "1"), ("VICTORY_NAN_SCRUB_INF_CLAMP", "1")])),
            LIVE_MIN_T | LIVE_SYNTH_UP | LIVE_SCRUB_IMAGES | LIVE_INF_CLAMP
        );
        // A value that is not hex: as if unset.
        assert_eq!(initial(env(&[("VICTORY_HWRT_LIVE_FLAGS", "x"), ("VICTORY_NAN_SCRUB", "1")])), LIVE_SCRUB_IMAGES);
    }

    #[test]
    fn the_line_names_the_flags_and_each_kind_of_store() {
        let s = line(LIVE_SCRUB_BUFFERS | LIVE_INF_CLAMP, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5.0);
        assert!(s.contains("flags 0x18 (scrub_buffers, inf_clamp)"), "{s}");
        assert!(s.contains("colour 1/2, image 3/4, typed buffer 5/6, raw buffer 7/8, global 9/10"), "{s}");
        assert!(line(0, &[0; 10], 5.0).contains("(none on)"));
    }
}
