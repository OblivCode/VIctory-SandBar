//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ahead;
// Thread-locals of the recording threads' hot paths (GNU target: Win32 TLS).
mod hot_local;
#[cfg(windows)]
mod alias_rt;
#[cfg(windows)]
mod barstat;
mod ambient;
#[cfg(windows)]
mod mirror;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
mod spin;
#[cfg(windows)]
mod cardmeter;
#[cfg(windows)]
pub mod cardpool;
pub mod memory_model;
#[cfg(windows)]
mod arena;
mod bink_planes;
#[cfg(windows)]
pub mod copycount;
#[cfg(windows)]
mod gpureads;
#[cfg(windows)]
mod chain;
#[cfg(windows)]
pub mod screenshot;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod cardcensus;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;

/// mimalloc instead of the Windows heap: our threads make and free many
/// small blocks a frame (lists, steps, tables). Diagnostics builds count
/// every block over it (`copystat`'s `Counting`). After HotScarlett (GPL-3.0),
/// which measured it with fat LTO; mimalloc is MIT.
#[cfg(not(all(windows, feature = "diagnostics")))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;
#[cfg(all(windows, feature = "diagnostics"))]
mod memprobe;
#[cfg(windows)]
mod poolprobe;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
pub mod dxr;
pub mod dxgi;
#[cfg(windows)]
mod external;
#[cfg(windows)]
mod fileback;
/// Configure optional file-backed CPU mirrors before the GPU is initialised.
/// The caller must validate this absolute folder with `ensure_outside_repo`.
/// Only submission-owned two-sided copies use it; no file is imported by D3D12.
#[cfg(windows)]
pub fn cpu_mirror_files(folder: std::path::PathBuf) -> std::io::Result<()> {
    shadow::cpu_mirror_files(folder)
}
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod gpudetile;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
pub mod heap_hooks;
#[cfg(windows)]
mod host;
#[cfg(windows)]
pub use host::{settings_pad_capture, settings_pad_key};
/// Controller access to the in-process settings menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsPadMode {
    Off,
    MenuOnly,
    StickShortcut,
}

#[cfg(windows)]
pub fn settings_pad_mode() -> SettingsPadMode {
    static MODE: std::sync::OnceLock<SettingsPadMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_MENU_PAD").as_deref() {
        Ok("menu") => SettingsPadMode::MenuOnly,
        Ok("1") => SettingsPadMode::StickShortcut,
        _ => SettingsPadMode::Off,
    })
}
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Accumulated `WM_MOUSEWHEEL` delta (`WHEEL_DELTA = 120` per notch) while [`SETTINGS_MENU_OPEN`]
/// is true (pushed by the window procedure, drained by `host/menu.rs`).
pub static SETTINGS_MENU_WHEEL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Accumulates a `WM_MOUSEWHEEL` delta for the F1 settings menu when it is open.
pub fn push_settings_menu_wheel(delta: i16) {
    if SETTINGS_MENU_OPEN.load(std::sync::atomic::Ordering::Relaxed) {
        SETTINGS_MENU_WHEEL.fetch_add(i32::from(delta), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Drains whole wheel notches (`delta / 120`, keeping any sub-notch remainder) queued for the F1
/// settings menu. Positive values scroll up (away from the user); negative values scroll down.
pub fn take_settings_menu_wheel_notches() -> i32 {
    const WHEEL_DELTA: i32 = 120;
    let mut cur = SETTINGS_MENU_WHEEL.load(std::sync::atomic::Ordering::Relaxed);
    loop {
        let notches = cur / WHEEL_DELTA;
        if notches == 0 {
            return 0;
        }
        let rem = cur % WHEEL_DELTA;
        match SETTINGS_MENU_WHEEL.compare_exchange_weak(
            cur,
            rem,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        ) {
            Ok(_) => return notches,
            Err(actual) => cur = actual,
        }
    }
}
/// Hardware ray tracing (`VICTORY_HW_RT=1`): DXR 1.1 structures for the
/// title's `XboxBvhBuilder` calls (`victory-hle`'s `xboxbvh` module).
#[cfg(windows)]
pub mod hwrt;
/// Where the hardware ray-tracing path's inputs come from
/// (`VICTORY_HWRT_SOURCES=1`, a measurement).
#[cfg(windows)]
mod rtsources;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod hlsl;
mod mesh_rest;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;

/// Whether renderer port 1 (`VICTORY_PORT_CONSTANTS`) is on, as the GPU side
/// decides it (unset: on, except on Ampere cards). The runtime's memory side
/// asks this, so both halves agree (xmem arranges the 32-bit heap's pages
/// only when the port will open it).
#[cfg(windows)]
pub fn port_constants_on() -> bool {
    port::on()
}
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
pub mod procmem;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
mod fetchmem;
mod memguard;
mod compilemem;
pub mod resource;
pub mod save_share;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
mod sampled;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod pairmiss;
#[cfg(windows)]
mod rtcard;
#[cfg(windows)]
mod rtlive;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod readback;
#[cfg(windows)]
mod shaderonly;
#[cfg(all(windows, feature = "diagnostics"))]
mod unwatch;
#[cfg(all(windows, feature = "diagnostics"))]
mod cpunewer;
#[cfg(windows)]
mod cpudirect;
#[cfg(all(windows, feature = "diagnostics"))]
mod writers;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
pub mod start_notice;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
pub mod upscale_fallback;
mod switch;
mod hot;
// Also in builds with the `ab` feature alone (A/B in a release build).
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
mod ab;

/// Whether `switch` is on now, if `VICTORY_AB` names it (switches another
/// crate reads, as `victory-hle` the title's processors).
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
pub fn ab_pick(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// `hook` is told each change of a switch `VICTORY_AB` names, after it changed.
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
pub fn ab_on_change(hook: fn(&str, bool)) {
    ab::on_change(hook);
}
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
pub mod window;
#[cfg(all(windows, feature = "diagnostics"))]
mod facewatch;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;
/// The title's declared CPU access of its heap 0/2 memory
/// (`VICTORY_HEAP_CLASSES`, off by default), told by `victory-hle`'s hooks.
#[cfg(windows)]
pub mod heapclass;

#[cfg(windows)]
pub use spin::spin_stick;
pub use host::on_failure;
pub use host::log_defrag_counters;

/// Drops spare D3D12 upload scratch buffers to reclaim Windows committed memory.
/// Returns the bytes freed; call before retrying a failed [`VirtualAlloc(MEM_COMMIT)`].
#[cfg(windows)]
pub use host::trim_spare_chunks;
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// For a run of the title, not for the tools: the process on the cores with the larger
/// last-level cache, where a processor has them on one half (`VICTORY_CACHE_CORES`).
#[cfg(windows)]
pub fn place_process() {
    cores::place_process();
}

/// For a thread of another crate below the frame's in priority (DirectStorage's): on the
/// half the process was not placed on ([`place_process`]); nothing where it was not.
#[cfg(windows)]
pub fn keep_off_the_frames_cores(what: &str) {
    cores::keep_off_the_frames_cores(what);
}

/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    #[cfg(windows)]
    {
        cores::off_the_frames_cores()
    }
    #[cfg(not(windows))]
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// When the first frame of 500 draws or more was presented: the world, past
/// the menus and loading screens (the same test as `VICTORY_CAPTURE_WORLD`).
/// Scripted keys count from it with `VICTORY_KEYS_FROM=world`.
pub fn world_since() -> Option<std::time::Instant> {
    WORLD_SINCE.get().copied()
}

static WORLD_SINCE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// At a present: the draws run on the host so far.
#[cfg(windows)]
pub(crate) fn world_frame(drawn: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    // `VICTORY_FRAME_INTERVAL_DRAWS`: the clock by the frame's draws.
    crate::frame::frame_drew(drawn.saturating_sub(before));
    if WORLD_SINCE.get().is_none() && world_reached(before, drawn) && WORLD_SINCE.set(std::time::Instant::now()).is_ok() {
        tracing::info!(frames = frames_begun(), "the world: the first frame of 500 draws or more");
    }
    character_frame(drawn.saturating_sub(before));
}

/// When the player's character was first shown: after the world's first
/// frame the title holds a shot of the surroundings for as long as its
/// loading takes, cuts to black for a second or so, then shows the
/// character. The first frame of 500 draws or more after 0.5 s of frames
/// under 100 draws that came after the world's first frame; or, with no such
/// cut seen, 40 s after the world's first frame. Scripted keys count from it
/// with `VICTORY_KEYS_FROM=character`, so a route starts at the same place
/// whatever the loading took.
pub fn character_since() -> Option<std::time::Instant> {
    CHARACTER_SINCE.get().copied()
}

static CHARACTER_SINCE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// At a present: the draws of the frame.
#[cfg(windows)]
fn character_frame(draws: u64) {
    use std::sync::Mutex;
    if CHARACTER_SINCE.get().is_some() {
        return;
    }
    let Some(world) = world_since() else {
        return;
    };
    // The cut's first frame, and whether it has lasted.
    static CUT: Mutex<(Option<std::time::Instant>, bool)> = Mutex::new((None, false));
    let mut cut = CUT.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if draws < 100 {
        let since = *cut.0.get_or_insert(now);
        if !cut.1 && now.duration_since(since).as_millis() >= 500 {
            cut.1 = true;
            tracing::info!(after_world_s = world.elapsed().as_secs_f32(), draws, "the character: the cut to black after the world's first shot");
        }
    } else if draws >= 500 && cut.1 {
        if CHARACTER_SINCE.set(now).is_ok() {
            let black_s = cut.0.map_or(0.0, |c| now.duration_since(c).as_secs_f32());
            tracing::info!(after_world_s = world.elapsed().as_secs_f32(), black_s, draws, "the character: the first frame of 500 draws or more after the cut");
        }
    } else if !cut.1 {
        cut.0 = None;
        if world.elapsed().as_secs() >= 40 && CHARACTER_SINCE.set(now).is_ok() {
            tracing::warn!("the character: no cut to black seen in 40 s after the world's first frame; counted from here");
        }
    }
}

/// Whether a frame that ran the draws from `before` to `drawn` is one of the world's.
fn world_reached(before: u64, drawn: u64) -> bool {
    drawn.saturating_sub(before) >= 500
}

#[cfg(windows)]
pub use cores::{placing_title, refine_title, submit_free_core, title_affinities_again, title_affinity, title_order};
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use shadow::{
    title_memory_gpu_readonly, title_memory_gpu_writable, title_memory_protection, title_memory_write_combined,
};
#[cfg(windows)]
pub use arena::arena_reserved;
/// What the title's `XMemMapPhysicalPages` costs, by part
/// (`VICTORY_REMAP_STATS=1`, diagnostics builds; `arena::remapcost`).
#[cfg(windows)]
pub use arena::remapcost::{RemapPart, Scope as RemapScope, Timer as RemapTimer, in_remap, on as remap_stats, pages as remap_pages, scope as remap_scope, tick as remap_tick, timer as remap_timer};
/// Whether the mirror's tiles follow the title's remaps from the submitting
/// thread (`VICTORY_REMAP_DEFERRED=1`; `arena::mirror`'s `deferred`).
#[cfg(windows)]
pub fn remap_deferred() -> bool {
    arena::mirror::deferred()
}
/// Whether the title's physical pages the card reads are at home on the card
/// (`VICTORY_PAGES_ON_CARD=1`): their writers copy what they write into the
/// homes too ([`physical_page_written`]).
#[cfg(windows)]
pub fn pages_on_card() -> bool {
    arena::homes::asked()
}
/// A writer wrote `bytes` bytes at `within` of the physical page of
/// `section` at byte `offset`, read from `from`: into its home on the card,
/// if it has one (`VICTORY_PAGES_ON_CARD=1`). `path`: DirectStorage's way
/// ([`DS_PLAIN`], [`DS_WINDOW`], [`DS_SCATTERED`]); `direct`: `from` is the
/// writer's own bytes, not our view of the section; `ram`: the whole page
/// in title memory or our view (null: unknown), for
/// `VICTORY_ARENA_DIRECT_CHECK`. Call [`direct_fence`] after the last, before
/// the notices.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub fn physical_page_written(
    section: usize,
    offset: u64,
    within: usize,
    from: *const u8,
    bytes: usize,
    path: usize,
    direct: bool,
    ram: *const u8,
) {
    arena::homes::written(section, offset, within, from, bytes, path, direct, ram);
}
#[cfg(windows)]
pub use arena::homes::{DS_PLAIN, DS_SCATTERED, DS_WINDOW, DsScope};
/// Whether DirectStorage puts its bytes into the pages' homes itself
/// (`VICTORY_ARENA_DIRECT_WRITES=1`, with `VICTORY_PAGES_ON_CARD=1`).
#[cfg(windows)]
pub fn direct_writes() -> bool {
    arena::homes::direct_on()
}
/// A DirectStorage plain write put `src` at title address `at`: into the
/// homes of its pages from `src` (`VICTORY_ARENA_DIRECT_WRITES=1` or
/// `VICTORY_DSTORAGE_HOMES=1`; nothing without them). `direct`: `src` is the
/// writer's own buffer, not title memory (for the counts). Inside a
/// [`DsScope`], after the bytes are in title memory, before their notice.
#[cfg(windows)]
pub fn dstorage_plain_written(at: usize, src: &[u8], direct: bool) {
    arena::homes::direct_plain(at, src, direct);
}
/// Whether DirectStorage decodes into a scratch and streams it into the
/// homes of the destination's pages (`VICTORY_DSTORAGE_HOMES=1`, with
/// `VICTORY_PAGES_ON_CARD=1`).
#[cfg(windows)]
pub fn dstorage_homes() -> bool {
    arena::homes::ds_homes_on()
}
/// Whether any byte of title memory `[at, at + len)` lies on a physical page
/// with a home on the card now.
#[cfg(windows)]
pub fn homes_under(at: usize, len: usize) -> bool {
    arena::homes::homes_under(at, len)
}
/// Whether the physical page of `section` at byte `offset` has a home on the
/// card now.
#[cfg(windows)]
pub fn physical_page_has_home(section: usize, offset: u64) -> bool {
    arena::homes::has_home(section, offset)
}
/// A DirectStorage request of `bytes` bytes by way `path` went through a
/// scratch into the homes (`scratch`), or the old way
/// (`VICTORY_DSTORAGE_HOMES=1`'s counts).
#[cfg(windows)]
pub fn dstorage_homes_counted(path: usize, scratch: bool, bytes: usize) {
    arena::homes::ds_homes_counted(path, scratch, bytes);
}
/// Whether [`dstorage_wrote`] is wanted (`VICTORY_DSTORAGE_HOMES_STATS=1`).
#[cfg(windows)]
pub fn dstorage_stats() -> bool {
    arena::homes::ds_stats_on()
}
/// A DirectStorage request wrote `len` bytes, `bcpack` if BCPack
/// (`VICTORY_DSTORAGE_HOMES_STATS=1`).
#[cfg(windows)]
pub fn dstorage_request(len: usize, bcpack: bool) {
    arena::homes::ds_request(len, bcpack);
}
/// A DirectStorage plain write put `[at, at + len)` of title memory:
/// counted by what was made over its pages' views in the arena and whether
/// they have a home (`VICTORY_DSTORAGE_HOMES_STATS=1`).
#[cfg(windows)]
pub fn dstorage_wrote(at: usize, len: usize) {
    arena::homes::ds_wrote(at, len);
}
/// DirectStorage wrote `bytes` bytes of the physical page of `section` at
/// byte `offset` through a view of the runtime's: counted as
/// [`dstorage_wrote`]'s.
#[cfg(windows)]
pub fn dstorage_wrote_page(section: usize, offset: u64, bytes: usize) {
    arena::homes::ds_wrote_page(section, offset, bytes);
}
/// A DirectStorage decoder (`bcpack`, else zlib) put out `bytes` bytes in
/// `nanos` nanoseconds (`VICTORY_DSTORAGE_HOMES_STATS=1`).
#[cfg(windows)]
pub fn dstorage_decoded(bcpack: bool, bytes: usize, nanos: u64) {
    arena::homes::ds_decoded(bcpack, bytes, nanos);
}
/// After a writer's [`physical_page_written`]s, before its notices: their
/// stores into the homes are out (`VICTORY_ARENA_DIRECT_WRITES=1`).
#[cfg(windows)]
pub fn direct_fence() {
    arena::homes::direct_fence();
}

/// The title registered a Bink movie's frame planes, `(address, bytes)`
/// each (`victory-hle`'s `bink`): with `VICTORY_BINK_FROM_RAM` the card reads
/// them from the PC's memory (`bink_planes`).
#[cfg(windows)]
pub fn bink_planes_registered(movie: usize, planes: &[(usize, usize)]) {
    bink_planes::registered(movie, planes);
}
/// The title closed a Bink movie: its planes' heaps in the PC's memory go.
#[cfg(windows)]
pub fn bink_planes_closed(movie: usize) {
    bink_planes::closed(movie);
}
/// A frame was decoded into a Bink plane at `at`: whether the card reads it
/// from the PC's memory (nothing to copy); `false`, tell it written
/// ([`bink_frame_written`]) as before.
#[cfg(windows)]
pub fn bink_plane_decoded(movie: usize, at: usize, len: usize) -> bool {
    bink_planes::decoded(movie, at, len)
}

/// The title asks Windows about `[at, at + len)` (`XMemVirtualQuery`): the
/// arena's pages the no-access probe shut there are opened first, counted as
/// the title's call (`VICTORY_ARENA_NOACCESS_PROBE=1`; nothing without it).
#[cfg(windows)]
#[track_caller]
pub fn arena_probe_title_call(at: usize, len: usize) {
    arena::probe::title_call(at, len);
    arena::titleviews::open_range(at, len);
}

/// The title's `XMemVirtualAlloc` gave it `[at, at + len)`: noted with its
/// caller for the title views' lines (`VICTORY_TITLE_WRITE_PLACES`,
/// `VICTORY_TITLE_READS`; nothing without them).
#[cfg(windows)]
pub fn title_reserved(at: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    arena::titleviews::reserved(at, len, kind, flags, protect);
}
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_freed, title_memory_made_real,
    title_memory_by_range, title_memory_notes_gathered, title_memory_reading, title_memory_reading_of, title_memory_reading_of_now,
    title_memory_remapped, title_memory_remapping, title_memory_remapping_of, title_memory_splitting, title_memory_unmapping,
    title_memory_written, bink_frame_written, title_placeholder_reserved, use_lazy_views, use_soft_views,
    stream_written as stream_memory_written, writing as kernel_will_write, Remapping,
};

#[doc(hidden)]
pub use watch::set_range_lock;

#[cfg(test)]
mod world_tests {
    #[test]
    fn a_frame_of_500_draws_is_the_world() {
        assert!(!super::world_reached(0, 499));
        assert!(super::world_reached(0, 500));
        assert!(super::world_reached(10_000, 10_600));
        // A counter that went back (never expected) is not a world frame.
        assert!(!super::world_reached(10_000, 20));
    }
}
