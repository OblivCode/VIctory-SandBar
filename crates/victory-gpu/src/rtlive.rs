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

#[cfg(feature = "diagnostics")]
pub(crate) use sites::{note_program, note_view};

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
        // With the image stores' site table (`VICTORY_HWRT_LIVE_SITES=1`).
        let dwords = if victory_shader::emit::hw_rt_live_sites() { victory_shader::emit::LIVE_DWORDS_SITES } else { LIVE_DWORDS };
        let bytes = u64::from(dwords) * 4;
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
    /// The site table's stores, NaN and infinite channels as last read.
    sites_seen: Vec<[u32; 3]>,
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
        if victory_shader::emit::hw_rt_live_sites() {
            sites::look(data, &mut self.sites_seen, secs);
        }
    }
}

/// `VICTORY_HWRT_LIVE_SITES=1` (diagnostics builds, with `VICTORY_HWRT_LIVE=1`):
/// the image stores that stored NaNs and infinities, by program, site and
/// view, from the table the shaders keep after the counts
/// (`victory_shader::emit::LIVE_SITES_FIRST`): the top 20 every 5 seconds.
///
/// A float store into a view of an integer format (`R32_UINT` and the like)
/// stores bit patterns, which the counts take for NaNs and infinities when
/// they are 0x7F800000 and above: the view's format says which they are,
/// and the sample's bits help (a NaN the card computes is 0x7FFFFFFF or
/// 0xFFFFFFFF on NVIDIA, 0x7FC00000 elsewhere; packed data is anything).
#[cfg(feature = "diagnostics")]
pub(crate) mod sites {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use victory_shader::emit::{LIVE_SITE_DWORDS, LIVE_SITES, LIVE_SITES_FIRST};

    use crate::descriptor::View;

    /// Programs by key ([`victory_shader::emit::program_key`]): their hash
    /// as logged and their stage.
    static PROGRAMS: Mutex<Option<HashMap<u32, (String, &'static str)>>> = Mutex::new(None);
    /// What each view-heap slot holds now, if an unordered access view.
    static VIEWS: Mutex<Option<HashMap<u32, ViewInfo>>> = Mutex::new(None);

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct ViewInfo {
        /// The view's DXGI format (the resource's when it has none) and dimension.
        pub(crate) format: u32,
        pub(crate) dimension: u32,
        /// The host resource's: DXGI format, dimension, size, levels, flags.
        pub(crate) resource_format: u32,
        pub(crate) resource_dimension: u32,
        pub(crate) width: u64,
        pub(crate) height: u32,
        pub(crate) depth: u16,
        pub(crate) levels: u16,
        pub(crate) flags: u32,
        /// The title's resource object.
        pub(crate) resource: usize,
    }

    fn on() -> bool {
        victory_shader::emit::hw_rt_live_sites()
    }

    /// A shader container was first seen: `hash` as logged, `stage`.
    pub(crate) fn note_program(bytes: &[u8], hash: &str, stage: &'static str) {
        if !on() {
            return;
        }
        let key = victory_shader::emit::program_key(bytes);
        PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, (hash.to_owned(), stage));
    }

    /// View-heap slot `index` now holds `view`.
    pub(crate) fn note_view(index: u32, view: &View) {
        if !on() {
            return;
        }
        let info = match view {
            View::Unordered(resource, _, desc) => info(*resource as crate::object::This, desc.as_ref()),
            _ => None,
        };
        let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let views = views.get_or_insert_with(HashMap::new);
        match info {
            Some(i) => views.insert(index, i),
            None => views.remove(&index),
        };
    }

    fn info(resource: crate::object::This, desc: Option<&[u32; 10]>) -> Option<ViewInfo> {
        let mut i = ViewInfo { resource: resource as usize, ..ViewInfo::default() };
        if let Some(d) = desc {
            i.format = crate::resource::pc_format(d[0]);
            i.dimension = d[1];
        }
        if let Some(r) = crate::resource::host_resource(resource) {
            // SAFETY: a plain query of a live resource.
            let d = unsafe { r.GetDesc() };
            i.resource_format = d.Format.0 as u32;
            i.resource_dimension = d.Dimension.0 as u32;
            i.width = d.Width;
            i.height = d.Height;
            i.depth = d.DepthOrArraySize;
            i.levels = d.MipLevels;
            i.flags = d.Flags.0 as u32;
        } else if let Some((_, len)) = crate::resource::buffer_bytes(resource) {
            i.resource_dimension = 1;
            i.width = len;
        } else {
            return None;
        }
        if desc.is_none() {
            i.format = i.resource_format;
        }
        Some(i)
    }

    /// The kind of a DXGI format's channels.
    pub(crate) fn class(format: u32) -> &'static str {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => "uint",
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => "sint",
            2 | 6 | 10 | 16 | 26 | 34 | 40 | 41 | 54 | 67 => "float",
            1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 => "typeless",
            0 => "unknown",
            _ => "unorm/snorm",
        }
    }

    /// A NaN as cards compute it: 0x7FFFFFFF on NVIDIA, the quiet NaN
    /// 0x7FC00000 (either sign) elsewhere. All ones (0xFFFFFFFF) is not one:
    /// it is an integer's -1 or largest value far more often.
    fn canonical(b: u32) -> bool {
        b == 0x7FFF_FFFF || b == 0x7FC0_0000 || b == 0xFFC0_0000
    }

    /// A channel's bits as the line says them.
    pub(crate) fn bits(b: u32) -> String {
        let abs = b & 0x7FFF_FFFF;
        let what = if abs == 0x7F80_0000 {
            "inf"
        } else if b == u32::MAX {
            "all ones"
        } else if abs > 0x7F80_0000 {
            if canonical(b) { "NaN canonical" } else { "NaN other" }
        } else {
            "finite"
        };
        format!("{b:#010x} {what}")
    }

    /// What one entry is, from its view's format and sample: packed
    /// integers through a float store, a computed NaN, or not known.
    pub(crate) fn verdict(view: Option<&ViewInfo>, sample: [u32; 4]) -> &'static str {
        if matches!(view.map(|v| class(v.format)), Some("uint" | "sint")) {
            return "packed integers through a float store (an integer view)";
        }
        let bad: Vec<u32> = sample.into_iter().filter(|b| b & 0x7FFF_FFFF >= 0x7F80_0000).collect();
        if bad.is_empty() {
            return "no sample yet";
        }
        if bad.iter().all(|&b| b == u32::MAX) {
            "all ones in every non-finite channel: an integer's -1 or largest value (a sentinel or a clear), not maths"
        } else if bad.iter().all(|&b| canonical(b) || b & 0x7FFF_FFFF == 0x7F80_0000) {
            "computed (canonical NaN or infinity bits)"
        } else {
            "NaN bits not canonical: likely packed data in a float view"
        }
    }

    /// Reads the table at `data` and logs its top 20 since the last look.
    pub(super) fn look(data: *mut u32, seen: &mut Vec<[u32; 3]>, secs: f64) {
        seen.resize(LIVE_SITES as usize, [0; 3]);
        let word = |slot: u32, k: u32| {
            // SAFETY: inside the mapping (with the site table); the card may be writing it.
            unsafe { data.add((LIVE_SITES_FIRST + slot * LIVE_SITE_DWORDS + k) as usize).read_volatile() }
        };
        let mut rows = Vec::new();
        let (mut nan_all, mut inf_all, mut sites) = (0u64, 0u64, 0u32);
        for slot in 0..LIVE_SITES {
            let now = [word(slot, 3), word(slot, 4), word(slot, 5)];
            let was = std::mem::replace(&mut seen[slot as usize], now);
            let d = [0, 1, 2].map(|k| now[k].wrapping_sub(was[k]));
            if d[0] == 0 {
                continue;
            }
            sites += 1;
            nan_all += u64::from(d[1]);
            inf_all += u64::from(d[2]);
            rows.push((slot, d));
        }
        if rows.is_empty() {
            return;
        }
        rows.sort_by_key(|&(_, d)| std::cmp::Reverse(u64::from(d[1]) + u64::from(d[2])));
        tracing::info!(
            "hardware RT live sites (VICTORY_HWRT_LIVE_SITES) in {secs:.1} s: {sites} image-store sites stored non-finite channels, \
             {nan_all} NaN and {inf_all} infinite channels; the top {}:",
            rows.len().min(20)
        );
        let programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
        let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        for (rank, &(slot, d)) in rows.iter().take(20).enumerate() {
            let key = word(slot, 0);
            let site = word(slot, 1);
            let index = word(slot, 2);
            let sample = [word(slot, 6), word(slot, 7), word(slot, 8), word(slot, 9)];
            let kind = match word(slot, 10) {
                1 => "; the shader's table: an integer view, not scrubbed",
                0 => "; the shader's table: not an integer view",
                _ => "",
            };
            let program = programs.as_ref().and_then(|p| p.get(&key));
            let view = views.as_ref().and_then(|v| v.get(&index));
            let view_text = match view {
                Some(v) => format!(
                    "view format {} ({}) dim {}, resource format {} ({}) dim {} {}x{}x{} levels {} flags {:#x} object {:#x}",
                    v.format,
                    class(v.format),
                    v.dimension,
                    v.resource_format,
                    class(v.resource_format),
                    v.resource_dimension,
                    v.width,
                    v.height,
                    v.depth,
                    v.levels,
                    v.flags,
                    v.resource
                ),
                None if index == u32::MAX => "view not from the heap".to_owned(),
                None => "view not known (not an unordered access view now)".to_owned(),
            };
            tracing::info!(
                "  #{}: shader {} ({}) site {}:{}{}; {} stores, {} NaN / {} Inf channels; heap slot {index}: {view_text}; sample [{}]; {}{kind}",
                rank + 1,
                program.map_or_else(|| format!("key {key:#010x}"), |p| p.0.clone()),
                program.map_or("?", |p| p.1),
                (site >> 16) & 0x7FFF,
                site & 0xFFFF,
                if site & (1 << 31) != 0 { ", ray queries" } else { "" },
                d[0],
                d[1],
                d[2],
                sample.map(bits).join(", "),
                verdict(view, sample),
            );
        }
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

    /// `VICTORY_HWRT_LIVE_SITES=1`: an entry is packed data when its view is
    /// of an integer format, computed when its NaNs are the card's own, and
    /// likely packed when they are any other bits.
    #[test]
    #[cfg(feature = "diagnostics")]
    fn a_site_is_called_packed_or_computed_by_its_view_and_bits() {
        use super::sites::{ViewInfo, bits, class, verdict};
        assert_eq!(class(42), "uint");
        assert_eq!(class(10), "float");
        let uint = ViewInfo { format: 42, ..ViewInfo::default() };
        let float = ViewInfo { format: 10, ..ViewInfo::default() };
        assert!(verdict(Some(&uint), [0x7F9A_3C12, 0, 0, 0]).starts_with("packed integers"));
        assert!(verdict(Some(&float), [0x7FFF_FFFF, 0x3F80_0000, 0x7F80_0000, 0]).starts_with("computed"));
        assert!(verdict(Some(&float), [0x7F9A_3C12, 0, 0, 0]).starts_with("NaN bits not canonical"));
        assert!(verdict(None, [u32::MAX; 4]).starts_with("all ones"));
        assert_eq!(bits(u32::MAX), "0xffffffff all ones");
        assert_eq!(verdict(None, [0; 4]), "no sample yet");
        assert_eq!(bits(0xFF80_0000), "0xff800000 inf");
        assert_eq!(bits(0x7FC0_0000), "0x7fc00000 NaN canonical");
    }

    #[test]
    fn the_line_names_the_flags_and_each_kind_of_store() {
        let s = line(LIVE_SCRUB_BUFFERS | LIVE_INF_CLAMP, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5.0);
        assert!(s.contains("flags 0x18 (scrub_buffers, inf_clamp)"), "{s}");
        assert!(s.contains("colour 1/2, image 3/4, typed buffer 5/6, raw buffer 7/8, global 9/10"), "{s}");
        assert!(line(0, &[0; 10], 5.0).contains("(none on)"));
    }
}
