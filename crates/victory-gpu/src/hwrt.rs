//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `VICTORY_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, VIctory intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.
//!
//! Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0 + 5f55bca8 (hwrt branch
//! 7fdb87fa); original by dakisback2/VIctory-Nvidia-Linux ecc49d5b and 72f8316a
//! (GPL-3.0). Adapted to this tree: its descriptor views, residency books and
//! counters.
//!
//! What the card is given is made safe at each build (#3706, a device removal
//! after minutes with no command of the title's among those it stopped):
//! - indices are copied on the card and a triangle naming a vertex at or past
//!   `VertexCount` becomes `0,0,0` (`clamp_ib`), at every build and refit,
//!   whatever the CPU could read of the title's buffer, and a geometry that
//!   cannot be given keeps its place as an inactive one, so `GeometryIndex`
//!   stays the title's (idea from mrvdkpro/VIctory-NativeRT);
//! - positions that are not finite or farther than 1e10 become NaN, which DXR
//!   takes for an inactive triangle (`copy_vb`, and [`sane_position`] for the
//!   vertices decoded here) (idea from mrvdkpro/VIctory-NativeRT);
//! - every build has scratch and instance memory of its own, used again only
//!   once the list that used it has run its last time ([`LeasePool`]), and a
//!   TLAS keeps the BLASes it may name until it is built again or let go
//!   (idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455)).
//!
//! Meshlet index buffers decoded on the CPU are kept by address
//! ([`HwRtManager::cached_meshlet_ib`]), and were let go only when the
//! runtime unmapped their memory: never when the title's own allocators
//! gave the address to another mesh, or the title wrote the buffer again,
//! which it does without freeing anything. With `VICTORY_HWRT_STALE_STATS`
//! (city save, RTX 3080, RT on, 2026-12-03) 97.7 decodes a frame were found
//! against 2.7 made, and of a sample of the memory found, title memory
//! differed from its copy (3.3 KB of 166 KB): RT was built from triangles
//! the title no longer had, a suspect for the speckled self-shadowing on
//! characters and blotchy road shadows. `VICTORY_HWRT_MESHLET_CHECK` (on
//! unless `0`) stamps the bytes a decode reads and uses a decode found only
//! while title memory still has that stamp, looked at once a frame
//! ([`meshlet_still`]); the stamp is also part of a refit's topology, so a
//! buffer written anew is built, not refitted from the old triangles.
//!
//! What the CPU reads of title memory as a BLAS build is recorded (quant24
//! vertices, meshlet indices, transforms not 16-byte aligned on the card) is
//! read before this frame's shaders ran on
//! the card, and never sees what they wrote into a copy in the card's memory
//! (`VICTORY_WC_NO_BACK`). `VICTORY_HWRT_NO_CPU_INPUTS` (diagnostic) leaves
//! such geometries out, to tell by eye whether RT's flicker comes from there.
//! `VICTORY_HWRT_CARD_DECODE` ([`card_decode`]) decodes them on the card
//! from the copy the build reads, as the build runs.

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`victory-hle`'s `xboxbvh` calls them from its exports), as `descriptor.rs`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire, retire_resource};

mod inputs;
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

/// `VICTORY_HW_RT=1` (off by default; being measured): hardware ray tracing.
/// The title's `XboxBvhBuilder` calls (`victory-hle`'s `xboxbvh` module, in
/// place of the title's DLL) become DXR 1.1 structures built by the host, and
/// the translator lifts the console's traversal loops to `RayQuery`
/// (`victory_shader::emit::hw_rt`, the same variable). Not with
/// `VICTORY_BVH_BUILDER=1`: the DLL is replaced, so its builder never runs;
/// with both set hardware ray tracing is kept and `VICTORY_BVH_BUILDER` is
/// made `0` here, at load, before anything reads it.
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1");
        if on && std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                "VICTORY_HW_RT=1 with VICTORY_BVH_BUILDER=1: hardware ray tracing kept, the title's structure builder off"
            );
            // SAFETY: read once at load (the HLE module list), before the
            // threads that read the builder's switch run.
            unsafe { std::env::set_var("VICTORY_BVH_BUILDER", "0") };
        }
        if on && std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v != "1") {
            tracing::warn!(
                "VICTORY_BVH_MISS=0 overridden: with VICTORY_HW_RT=1 the console structures are never written, so loops left on the software walk miss every node"
            );
        }
        if on && !victory_shader::emit::hw_rt_lift() {
            tracing::warn!(
                "VICTORY_HW_RT_LIFT=0 (diagnostic): structures built as usual, no traversal loop lifted, every ray misses"
            );
        }
        on
    })
}

/// `VICTORY_HWRT_FREEZE=1` (diagnostic, off by default): a BLAS built once
/// is never built or updated again, so skinned and animated meshes keep the
/// pose of their first build. Tells a flicker from per-frame BLAS inputs
/// (vertex buffers read mid-write or from the wrong half) apart from one
/// elsewhere: with this on, such a flicker is gone and animated meshes stand
/// still in reflections and shadows. Requests left out: [`FROZEN`], in the
/// five-second line.
fn freeze_on() -> bool {
    crate::asked_for!("VICTORY_HWRT_FREEZE")
}

/// BLAS requests [`freeze_on`] left out.
static FROZEN: AtomicU64 = AtomicU64::new(0);

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are made
/// (`VICTORY_HW_RT_REFIT=1`; off by default: an update request is built
/// whole, as with `=0` before).
///
/// With refits, skinned characters kept their RT lighting and self-shadow
/// from an older pose (shadows stuck to the arms), gone with `=0` (RTX
/// 3080, Jason's house, Series X, 1440, `VICTORY_HWRT_CARD_DECODE=1`,
/// 2026-12-04), with no frame rate seen lost: that session built 186,623
/// update requests whole against 8,360 builds. A likely reason: DXR keeps
/// the triangles a build found inactive (a NaN position, which `copy_vb`
/// makes of a far or non-finite one, as in a skinned buffer not written
/// yet) inactive through every update of it, and an update keeps the
/// build's tree, so a mesh first built in another pose stays wrong.
fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_REFIT").is_some_and(|v| v == "1"))
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (safe across `VICTORY_THIN=1` worker threads)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
        /// The card address of the transform's copy taken when the budget
        /// deferred the build ([`HwRtManager::copy_transforms`], from the
        /// card's copy of title memory, on the card), and the frame the
        /// title recorded it: a build deferred to a later frame reads this
        /// copy ([`tx_copy_on`]). `None` for a build not deferred.
        tx_copy: Option<u64>,
        asked: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

pub(crate) enum HwRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: u32 },
}

/// `VICTORY_HWRT_TX_COPY` (on unless `0`): a BLAS build the per-frame budget
/// defers past the frame the title recorded it in takes the transform as
/// title memory held it as it was deferred, in that frame, copied on the card
/// ([`OwnedGeometry::Triangles::tx_copy`], [`HwRtManager::copy_transforms`]), not
/// as it holds it at the build. In the original VIctory-NVIDIA (6a5f7ee) the title had used that
/// memory for something else by then: 63 of 690 deferred builds read
/// garbage there (2e18 and up), kilometre-wide triangles that shadowed and
/// mirrored what is not there; none of 217 built in their own frame did.
/// `=0`: title memory at the build, as before.
fn tx_copy_on() -> bool {
    crate::toggled!("VICTORY_HWRT_TX_COPY")
}

/// `VICTORY_HWRT_IB_SCAN=1` (off by default): a 16- or 32-bit index buffer
/// is read on the CPU for its largest index, so a vertex count smaller than
/// it is widened where the copy of the vertex buffer reaches. Two city runs
/// (RTX 3080, Series X, hardware RT, 2026-12-04) scanned 2,067 buffers
/// (16 MB of title memory, each behind a `VirtualQuery`) and widened none;
/// the indices are clamped on the card against the count given either way.
fn ib_scan() -> bool {
    crate::asked_for!("VICTORY_HWRT_IB_SCAN")
}

/// Slots of [`HwRtManager::tx_ring`]: 4 MiB of 48-byte transforms.
const TX_SLOTS: u64 = (4 << 20) / 48;

/// What hardware RT's CPU reads of title memory cost, since the start:
/// 0 `readable_len` calls, 1 `VirtualQuery` calls in them, 2 transforms of
/// deferred requests copied on the card ([`HwRtManager::copy_transforms`]),
/// 3 index buffers scanned for their largest index, 4 bytes so scanned, 5
/// of those scans that widened the vertex count, 6 scans answered from the
/// cache, 7 transforms of deferred requests with no copy on the card to
/// take one from (built with the transform as it is then).
static CPU_READS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Inputs of a BLAS build the CPU reads out of title memory as the build is
/// recorded ([`no_cpu_inputs`]): quant24 vertices decoded, meshlet indices
/// decoded (or found decoded), a transform copied (not 16-byte aligned on the
/// card, or a deferred build's copy taken when the title recorded it).
const CPU_Q24: u8 = 1;
const CPU_MIB: u8 = 2;
const CPU_TX: u8 = 4;

/// `VICTORY_HWRT_NO_CPU_INPUTS` (diagnostic, off by default): geometries
/// whose inputs come from a CPU read of title memory at the record are given
/// inactive in their place (`GeometryIndex` kept), so that a run shows by eye
/// whether RT's flicker comes from those reads. The CPU reads title memory
/// before this frame's shaders (skinning, vertex animation) have run on the
/// card, and with the copies in the card's memory and `VICTORY_WC_NO_BACK`
/// what shaders write never comes back to title memory at all; in a copy in
/// place (title memory is the card's) it reads what the card wrote a frame
/// before, or while the card writes it. `1` or `all`: every kind; else a
/// comma list of `q24` (quant24 vertices), `mib` (meshlet indices), `tx`
/// (transforms). Objects of those kinds are then missing from RT (shadows,
/// reflections); the rest stays.
fn no_cpu_inputs() -> u8 {
    static BITS: OnceLock<u8> = OnceLock::new();
    *BITS.get_or_init(|| {
        let bits = cpu_kinds(std::env::var("VICTORY_HWRT_NO_CPU_INPUTS").ok().as_deref());
        if bits != 0 {
            tracing::warn!(
                q24 = bits & CPU_Q24 != 0,
                mib = bits & CPU_MIB != 0,
                tx = bits & CPU_TX != 0,
                "VICTORY_HWRT_NO_CPU_INPUTS (diagnostic): BLAS geometries whose inputs the CPU reads out of title memory \
                 are given inactive; those objects are missing from ray tracing"
            );
        }
        bits
    })
}

/// The kinds [`no_cpu_inputs`] names in `value`.
fn cpu_kinds(value: Option<&str>) -> u8 {
    let Some(value) = value.map(str::trim) else { return 0 };
    if value == "1" || value.eq_ignore_ascii_case("all") {
        return CPU_Q24 | CPU_MIB | CPU_TX;
    }
    value.split(',').fold(0, |bits, kind| {
        bits | match kind.trim().to_ascii_lowercase().as_str() {
            "q24" | "quant24" => CPU_Q24,
            "mib" | "meshlet" => CPU_MIB,
            "tx" | "transform" => CPU_TX,
            _ => 0,
        }
    })
}

/// Whether a geometry with an input of `kind` read by the CPU is left out
/// ([`no_cpu_inputs`]); counted if so.
fn leave_out_cpu(kind: u8) -> bool {
    let out = no_cpu_inputs() & kind != 0;
    if out {
        CPU_INPUTS[kind.trailing_zeros() as usize].fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Since the start: geometries left out by [`no_cpu_inputs`] for quant24
/// vertices, meshlet indices, transforms read by the CPU.
static CPU_INPUTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `VICTORY_HWRT_TX_MISSING_OUT` (on unless `0`): a geometry whose title
/// transform has no copy on the card, or one not 16-byte aligned there that
/// the CPU cannot read, is given inactive in its place; before (`=0`) it was
/// built with no transform, the identity, so it stood at the origin of its
/// BLAS instead of where the title put it. Counted ([`EVENTS`]).
fn tx_missing_out() -> bool {
    let out = crate::toggled!("VICTORY_HWRT_TX_MISSING_OUT");
    if out {
        TX_MISSING.fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Since the start: geometries left out by [`tx_missing_out`].
static TX_MISSING: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_HWRT_NO_DEFER=1` (diagnostic, off by default): every BLAS
/// request is built in the frame it comes in, past the per-frame budget
/// (#3706), so no instance is masked while its build waits and no deferred
/// build takes a transform copied a frame or more before. Big streaming
/// bursts then go in one frame (hitches, and the TDR risk the budget was
/// made for).
fn no_defer() -> bool {
    crate::asked_for!("VICTORY_HWRT_NO_DEFER")
}

/// `VICTORY_HWRT_NO_EVICT=1` (diagnostic, off by default): no BLAS is
/// evicted past the BLAS memory budget (#3706); they go only when the title
/// frees their memory. An evicted one is masked until an instance names it
/// and its build comes round again.
fn no_evict() -> bool {
    crate::asked_for!("VICTORY_HWRT_NO_EVICT")
}

/// `VICTORY_HWRT_MARKS_GATED=1` (off by default): a TLAS build's marks of
/// the BLASes its instances name are copied back and read only while they
/// can matter: live BLAS memory at 75% of the budget or more, or a BLAS
/// evicted, wanted or being built again. Under that, no read-back buffer, no
/// copy and no ages to update for each TLAS build. Nothing is evicted until
/// the marks have been read for [`BLAS_KEEP_FRAMES`] frames again, so no age
/// from before the pause picks a victim.
fn marks_gated() -> bool {
    crate::asked_for!("VICTORY_HWRT_MARKS_GATED")
}

/// `VICTORY_HWRT_UNDER_PRESSURE=1` (off by default): while the card is at
/// its budget, hardware RT gives memory back. The BLAS budget comes down by
/// what the card is over ([`pressed_budget`]; the BLASes named longest ago
/// go, as past the budget at any time), and the spare build pieces are let
/// go and none kept ([`LeasePool`]). A 10 GB card stood 0.1-0.7 GB over its
/// budget with pool A and hardware RT (2026-12-06) while the BLASes held
/// 660 MB of a budget of 874 and the spare pieces 233 MB.
fn under_pressure() -> bool {
    crate::asked_for!("VICTORY_HWRT_UNDER_PRESSURE")
}

/// The card is at its budget now ([`under_pressure`]; looked at with the
/// BLAS budget).
static PRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Frames between two looks at the card's budget with [`under_pressure`].
const PRESSED_LOOK_FRAMES: u64 = 60;
/// The card is at its budget from this share (percent) of it in use...
const PRESSED_FROM: u64 = 95;
/// ...and has room again under this share.
const PRESSED_ROOM: u64 = 85;
/// What the BLAS budget comes back by at each look with room.
const PRESSED_BACK: u64 = 16 << 20;

/// The BLAS budget with [`under_pressure`]: `was` at the last look (`usual`
/// without pressure), the BLASes holding `live` bytes, the card `used` of
/// its `local` budget. At the budget: under what is live by what the card is
/// over [`PRESSED_FROM`], and never up; with room: back by [`PRESSED_BACK`]
/// a look, to `usual`; between: as it was. Never under [`BLAS_BUDGET_LEAST`].
fn pressed_budget(was: u64, usual: u64, live: u64, local: u64, used: u64) -> u64 {
    let was = was.min(usual);
    let from = local / 100 * PRESSED_FROM;
    if local == 0 {
        usual
    } else if used > from {
        was.min(live.saturating_sub(used - from).max(BLAS_BUDGET_LEAST))
    } else if used < local / 100 * PRESSED_ROOM {
        (was + PRESSED_BACK).min(usual)
    } else {
        was
    }
}

/// The frame the marks have been read since ([`marks_gated`]): `u64::MAX`
/// while they are not.
static MARKS_SINCE: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_HWRT_EVENTS=1` (diagnostic, off by default): a log line for every
/// frame with what changed what RT sees since the last: TLAS lookups that
/// found no host TLAS (an empty one taken: every ray misses), TLAS builds,
/// TLAS and BLAS made in a new buffer, BLAS builds and refits, BLAS requests
/// deferred, evicted, removed with the title's memory, built again after
/// eviction, geometries given inactive and those for a missing transform.
/// A spike once a second beside a picture that changes once a second names
/// its cause.
fn events_on() -> bool {
    crate::asked_for!("VICTORY_HWRT_EVENTS")
}

/// For [`events_on`]: TLAS made in a new buffer, BLAS made in a new buffer.
static EVENTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`events_on`]: at the first call of a new frame, the line of the last.
fn events_tick() {
    if !events_on() {
        return;
    }
    const N: usize = 12;
    static LAST: Mutex<(u64, [u64; N], Option<std::time::Instant>)> = Mutex::new((u64::MAX, [0; N], None));
    let frame = crate::frame::current();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.0 == frame {
        return;
    }
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    let deferred = BUDGET[0].load(Ordering::Relaxed) + BUDGET[1].load(Ordering::Relaxed) + BUDGET[2].load(Ordering::Relaxed);
    let now: [u64; N] = [
        s(7),
        s(2),
        EVENTS[0].load(Ordering::Relaxed),
        EVENTS[1].load(Ordering::Relaxed),
        s(0) + s(10),
        s(1),
        deferred,
        LRU[0].load(Ordering::Relaxed),
        s(5),
        LRU[2].load(Ordering::Relaxed),
        SANITY[2].load(Ordering::Relaxed),
        TX_MISSING.load(Ordering::Relaxed),
    ];
    let started = *last.2.get_or_insert_with(std::time::Instant::now);
    if last.0 != u64::MAX {
        let d: [u64; N] = std::array::from_fn(|i| now[i].saturating_sub(last.1[i]));
        tracing::info!(
            frame = last.0,
            ms = started.elapsed().as_millis() as u64,
            "hardware RT events (VICTORY_HWRT_EVENTS): TLAS misses {}, TLAS builds {}, TLAS new buffers {}, BLAS new              buffers {}, BLAS builds {}, refits {}, deferred {}, evicted {}, freed with title memory {}, rebuilt after              eviction {}, geometries inactive {}, transform missing {}",
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11],
        );
    }
    *last = (frame, now, last.2);
}

/// `VICTORY_HWRT_TLAS_FRAMES=1` (diagnostic, off by default): a log line for
/// every frame with each TLAS address built or traced in it: its builds and
/// the host lists they were recorded in; builds in a list that had built the
/// same address before in that frame, of them those with the same instance
/// address (the instances are refreshed once a list, at its submission: every
/// such build sees the last version) and those with a trace recorded in that
/// list between the two; ray-query bindings of it, and of them those in a
/// list before that list built it; heap views made of it. The builds and the
/// bindings are recorded into the host list in the title's order (`record_hwrt`
/// is list work), so "between" is the order on the card within that list.
/// A host list taken again for another of the title's lists in one frame
/// counts as one (a diagnostic). And at submission (`Host::submit`, one host
/// queue, under its lock): each trace by the build of its TLAS submitted
/// last before it, of the frame the trace was recorded in, one before, two,
/// older, or none: traces of one TLAS that see builds of different frames,
/// or flip between them from frame to frame, show the passes seeing the
/// structure of different frames.
fn tlas_frames_on() -> bool {
    crate::asked_for!("VICTORY_HWRT_TLAS_FRAMES")
}

mod tlas_frames {
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// One TLAS address in one frame.
    #[derive(Default)]
    struct Address {
        builds: u32,
        lists: Vec<usize>,
        again: u32,
        again_same_instances: u32,
        traced_between: u32,
        traces: u32,
        traces_before_build: u32,
        views: u32,
        instances: u32,
        /// Traces submitted in this frame by the build they run after, in
        /// submission order (one host queue): of the frame they were recorded
        /// in, of one frame before, two, three or more, none yet.
        seen: [u32; 5],
    }

    /// A build or a trace binding recorded on a host list, not yet submitted.
    struct Event {
        build: bool,
        tlas: u64,
        frame: u64,
    }

    struct Frames {
        frame: u64,
        by: HashMap<u64, Address>,
        /// (host list, TLAS address) -> (instance address of its last build,
        /// a trace recorded in that list since it).
        last: HashMap<(usize, u64), (u64, bool)>,
        /// By host list, in recorded order: kept over frames until submitted.
        pending: HashMap<usize, Vec<Event>>,
        /// TLAS address -> the frame its latest submitted build was recorded in.
        latest: HashMap<u64, u64>,
    }

    static FRAMES: Mutex<Option<Frames>> = Mutex::new(None);

    fn with(f: impl FnOnce(&mut Frames)) {
        let frame = crate::frame::current();
        let mut g = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        let state = g.get_or_insert_with(|| Frames {
            frame,
            by: HashMap::new(),
            last: HashMap::new(),
            pending: HashMap::new(),
            latest: HashMap::new(),
        });
        if state.frame != frame {
            log(state);
            state.frame = frame;
            state.by.clear();
            state.last.clear();
        }
        f(state);
    }

    fn log(state: &Frames) {
        if state.by.is_empty() {
            return;
        }
        let mut rows: Vec<(&u64, &Address)> = state.by.iter().collect();
        rows.sort_by(|a, b| b.1.builds.cmp(&a.1.builds).then(b.1.traces.cmp(&a.1.traces)).then(a.0.cmp(b.0)));
        let text: Vec<String> = rows
            .iter()
            .take(8)
            .map(|(va, a)| {
                format!(
                    "{va:#x}: {} builds in {} lists ({} instances), again in a list {} (same instances {}, traced between {}), traces {} (before the list's build {}), heap views {}; traces submitted after the build of their own frame {}, of one before {}, two {}, older {}, none {}",
                    a.builds,
                    a.lists.len(),
                    a.instances,
                    a.again,
                    a.again_same_instances,
                    a.traced_between,
                    a.traces,
                    a.traces_before_build,
                    a.views,
                    a.seen[0],
                    a.seen[1],
                    a.seen[2],
                    a.seen[3],
                    a.seen[4]
                )
            })
            .collect();
        tracing::info!(
            frame = state.frame,
            addresses = rows.len(),
            "TLAS per frame (VICTORY_HWRT_TLAS_FRAMES): {}",
            text.join("; ")
        );
    }

    /// A TLAS build of `tlas` from the instances at `instances` recorded on `list`.
    pub(super) fn build(list: usize, tlas: u64, instances: u64, n: u32) {
        with(|s| {
            let a = s.by.entry(tlas).or_default();
            a.builds += 1;
            a.instances = n;
            if !a.lists.contains(&list) {
                a.lists.push(list);
            }
            if let Some(&(was, traced)) = s.last.get(&(list, tlas)) {
                a.again += 1;
                if was == instances {
                    a.again_same_instances += 1;
                }
                if traced {
                    a.traced_between += 1;
                }
            }
            s.last.insert((list, tlas), (instances, false));
            let frame = s.frame;
            s.pending.entry(list).or_default().push(Event { build: true, tlas, frame });
        });
    }

    /// `lists` (host lists) go to the card in this order: each trace they
    /// hold runs after the latest build of its TLAS submitted before it.
    pub(super) fn submitted(lists: impl IntoIterator<Item = usize>) {
        with(|s| {
            for list in lists {
                let Some(events) = s.pending.remove(&list) else { continue };
                for e in events {
                    if e.build {
                        s.latest.insert(e.tlas, e.frame);
                        continue;
                    }
                    let age = match s.latest.get(&e.tlas) {
                        Some(&built) => (e.frame.saturating_sub(built) as usize).min(3),
                        None => 4,
                    };
                    s.by.entry(e.tlas).or_default().seen[age] += 1;
                }
            }
        });
    }

    /// A ray-query binding of `tlas` recorded on `list`.
    pub(super) fn trace(list: usize, tlas: u64) {
        with(|s| {
            let a = s.by.entry(tlas).or_default();
            a.traces += 1;
            match s.last.get_mut(&(list, tlas)) {
                Some(last) => last.1 = true,
                None => a.traces_before_build += 1,
            }
            let frame = s.frame;
            s.pending.entry(list).or_default().push(Event { build: false, tlas, frame });
        });
    }

    /// A heap view made of `tlas` (no list: the view is written at once).
    pub(super) fn view(tlas: u64) {
        with(|s| s.by.entry(tlas).or_default().views += 1);
    }
}

/// [`tlas_frames`]: `lists` go to the card in this order.
pub(crate) fn tlas_frames_submitted(lists: impl IntoIterator<Item = usize>) {
    if tlas_frames_on() {
        tlas_frames::submitted(lists);
    }
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    // A null pointer keeps its place (`GeometryIndex`): it becomes an
    // inactive geometry of the kind of the others, given at the end.
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                    tx_copy: None,
                    asked: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            // No transform copy here, on the title's thread as it records:
            // only a request the budget defers takes one ([`copy_transforms`]).
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
                tx_copy: None,
                asked: crate::frame::current(),
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs { flags: 0, count: 0, start_address: 0, stride: 0 };
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    // PC bits: ALLOW_UPDATE(0x1) | ALLOW_COMPACTION(0x2) | PREFER_FAST_TRACE(0x4)
    //        | PREFER_FAST_BUILD(0x8) | MINIMIZE_MEMORY(0x10) | PERFORM_UPDATE(0x20)
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids both PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// The title builder's own geometry formats (worked out from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)`
///   header at `VertexBuffer.StartAddress - 0x20`.
const TITLE_MESHLET_IFMT: u32 = 53;
const TITLE_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        // D3D12 DXR forbids 4-component float32 and typeless vertex formats;
        // XYZ layout is identical to R32G32B32_FLOAT (and XY to R32G32_FLOAT)
        // with the original stride. the title's quant24 (16) is decoded to float3.
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Returns the required byte alignment for a DXR 1.1 supported `VertexFormat`,
/// or `None` if `fmt` is not a valid DXR triangle vertex format.
fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// `VICTORY_HWRT_READABLE_CACHE=0`: [`readable_len`] asks Windows every
/// time, as before. On by default: the 64 KiB blocks found readable are
/// kept ([`READABLE`]) and asked about again only after the title unmaps
/// them ([`title_memory_freed`]).
///
/// Why: `VirtualQuery` waits for the address space's lock, which the
/// title's remaps hold (`XMemMapPhysicalPages`, 20-45 ms a frame on one of
/// its threads). Asked on the list threads as a build's inputs are prepared
/// (`inputs::small_copy`), single calls took 6-43 ms and the card sat idle
/// 12 ms a frame on them (Series S, city, RT on, pages on the card,
/// 2026-12-04, traces alias-trace and slow-query-2).
fn readable_cache() -> bool {
    crate::toggled!("VICTORY_HWRT_READABLE_CACHE")
}

/// Title memory last found committed and readable, by range: start ->
/// (end, whether the end is where readable memory stops, as a look that ran
/// past it found). Cut where the title unmaps or maps ([`readable_forget`]);
/// a look a change overlapped while it looked keeps nothing ([`FORGOTTEN`]).
static READABLE: Mutex<std::collections::BTreeMap<u64, (u64, bool)>> = Mutex::new(std::collections::BTreeMap::new());

/// The ranges forgotten lately, with [`READABLE_EPOCH`] after each.
static FORGOTTEN: Mutex<std::collections::VecDeque<(u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());
const FORGOTTEN_KEPT: usize = 1024;
static READABLE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// [`readable_len`]'s answers from [`READABLE`] (all readable, readable up
/// to a known end), and those asked of Windows (with the cache on).
static READABLE_HITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title unmaps or maps `[lo, hi)`: it is asked about again.
pub(crate) fn readable_forget(lo: u64, hi: u64) {
    if lo >= hi {
        return;
    }
    {
        let mut log = FORGOTTEN.lock().unwrap_or_else(|e| e.into_inner());
        let epoch = READABLE_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
        if log.len() >= FORGOTTEN_KEPT {
            log.pop_front();
        }
        log.push_back((epoch, lo, hi));
    }
    let mut map = READABLE.lock().unwrap_or_else(|e| e.into_inner());
    readable_cut(&mut map, lo, hi);
}

/// The title mapped `[lo, hi)` (`crate::watch::title_memory_remapped`):
/// forgotten as by [`readable_forget`] (a look that began before the change
/// keeps none of what it found there), then known readable, its end not a
/// known stop (`VICTORY_HWRT_READABLE_REMAP`, on unless `0`; off: forgotten
/// only, the next look asks Windows). A remap leaves the range read-write,
/// or a view in the books alone that [`readable_len`] makes a mapping of
/// before it looks. Asking Windows after each remap queued behind the
/// title's next ones for the address space: 1-12 asks a frame of 2-10 ms
/// each, 5.4 ms a frame in BLAS batches on the list threads (city save,
/// RTX 3080, Series S, RT on, 2026-12-04 timeline).
pub(crate) fn readable_mapped(lo: u64, hi: u64) {
    readable_forget(lo, hi);
    if lo >= hi || !readable_cache() || !crate::toggled!("VICTORY_HWRT_READABLE_REMAP") {
        return;
    }
    let mut map = READABLE.lock().unwrap_or_else(|e| e.into_inner());
    readable_put(&mut map, lo, hi, false);
}

/// `[lo, hi)` taken out of `map`: what lay before it ends there, its end no
/// longer known; what lay after keeps its own.
fn readable_cut(map: &mut std::collections::BTreeMap<u64, (u64, bool)>, lo: u64, hi: u64) {
    let hit: Vec<(u64, u64, bool)> = map
        .range(..hi)
        .rev()
        .take_while(|&(_, &(e, _))| e > lo)
        .map(|(&s, &(e, c))| (s, e, c))
        .collect();
    for (s, e, c) in hit {
        map.remove(&s);
        if s < lo {
            map.insert(s, (lo, false));
        }
        if e > hi {
            map.insert(hi, (e, c));
        }
    }
}

/// `[s, e)` readable (`stops`: and not past `e`), joined with what it
/// overlaps.
fn readable_put(map: &mut std::collections::BTreeMap<u64, (u64, bool)>, s: u64, e: u64, stops: bool) {
    let (mut s, mut e, mut stops) = (s, e, stops);
    // The ranges are apart and in order: those that touch `[s, e]` are the
    // last ones that begin at or before `e`, back to the first that ends
    // before `s` (a scan of all before `e` was ~9,600 entries a remap once
    // remaps were put here, under the lock the BLAS batches look up in).
    let over: Vec<(u64, u64, bool)> =
        map.range(..=e).rev().take_while(|&(_, &(b, _))| b >= s).map(|(&a, &(b, c))| (a, b, c)).collect();
    for (a, b, c) in over {
        map.remove(&a);
        s = s.min(a);
        if b > e {
            (e, stops) = (b, c);
        } else if b == e {
            stops |= c;
        }
    }
    map.insert(s, (e, stops));
}

/// What [`READABLE`] says of `[addr, end)`: the readable bytes from `addr`
/// (`end - addr` all of it), or `None` to ask.
fn readable_known(addr: u64, end: u64) -> Option<u64> {
    let map = READABLE.lock().unwrap_or_else(|e| e.into_inner());
    let (_, &(e, stops)) = map.range(..=addr).next_back()?;
    if e >= end {
        Some(end - addr)
    } else if e > addr && stops {
        Some(e - addr)
    } else {
        None
    }
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (capped at `max_bytes`).
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // placeholders to Windows until something touches them: make them
    // mappings of the host's before asking about the pages, as every touch
    // the fault handler does not see must (`watch::materialize`). Without
    // this nearly every the title's quant24 VB and meshlet IB read as not there
    // and the ray-tracing scene had 7 meshes instead of ~950 (nvrt-1).
    crate::watch::materialize(addr as usize, max_bytes as usize);
    // The same for the arena's pages the no-access probe shut
    // (`VICTORY_ARENA_NOACCESS_PROBE=1`): opened, counted, before asking.
    crate::arena::probe::open(addr as usize, max_bytes as usize);
    crate::arena::titleviews::open_range(addr as usize, max_bytes as usize);
    CPU_READS[0].fetch_add(1, Ordering::Relaxed);
    let mut cur = addr;
    let end = addr.saturating_add(max_bytes);
    let cache = readable_cache();
    if let Some(n) = cache.then(|| readable_known(addr, end)).flatten() {
        READABLE_HITS[usize::from(n < max_bytes)].fetch_add(1, Ordering::Relaxed);
        return n;
    }
    let epoch = READABLE_EPOCH.load(Ordering::Acquire);
    // Whether the walk stopped at memory not readable (not at `end`).
    let mut stopped = false;
    while cur < end {
        CPU_READS[1].fetch_add(1, Ordering::Relaxed);
        let mut mbi = MemBasicInfo::default();
        // SAFETY: plain VirtualQuery on a process VA.
        let got = unsafe { VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MemBasicInfo>()) };
        if got == 0 || mbi.state != MEM_COMMIT || (mbi.protect & 0xFF) == PAGE_NOACCESS || (mbi.protect & PAGE_GUARD) != 0 {
            stopped = got != 0;
            break;
        }
        let next = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
        if next <= cur {
            break;
        }
        cur = next.min(end);
    }
    if cache {
        READABLE_HITS[2].fetch_add(1, Ordering::Relaxed);
        // (Nothing kept if a change overlapped it while it looked: what was
        // found there may be gone.)
        let changed = {
            let log = FORGOTTEN.lock().unwrap_or_else(|e| e.into_inner());
            log.front().is_some_and(|&(first, _, _)| first > epoch + 1)
                || log.iter().any(|&(e, lo, hi)| e > epoch && lo < cur.max(addr + 1) && addr < hi)
        };
        if !changed && cur > addr {
            let mut map = READABLE.lock().unwrap_or_else(|e| e.into_inner());
            readable_put(&mut map, addr, cur, stopped);
        }
    }
    cur.saturating_sub(addr)
}

fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// `VICTORY_HWRT_STALE_STATS` ([`crate::rtcard::stale`]): the CPU reads `len`
/// bytes of title memory at `addr` as a build is recorded (`kind`): whether a
/// shader wrote them lately, and if title memory differs from the copy there.
fn stale_read(kind: usize, addr: u64, len: u64) {
    use crate::rtcard::stale::{BYTES, DIFFER, N, NO_COPY, SAMPLED, WROTE, add, on, read};
    if !on() || addr == 0 || len == 0 {
        return;
    }
    add(read(kind, N), 1);
    add(read(kind, BYTES), len);
    match crate::shadow::find(addr, len) {
        Some(sh) => {
            let (wrote, sampled, differ) = sh.stale_probe(addr, len);
            add(read(kind, WROTE), wrote as u64);
            add(read(kind, SAMPLED), sampled as u64);
            add(read(kind, DIFFER), differ as u64);
        }
        None => add(read(kind, NO_COPY), 1),
    }
}

/// The bytes of a meshlet index buffer up to its vertex indices (header,
/// meshlets, packed triangles; [`decode_title_meshlet_ib`]), 0 if unreadable.
fn meshlet_extent(ib_va: u64) -> u64 {
    let ib = ib_va & !3;
    if ib == 0 || !title_readable(ib, 12) {
        return 0;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    12 + u64::from(w0 & 0x1_FFFF) * 16 + u64::from(w1) * 4
}

/// Where the parts of a title meshlet index buffer lie ([`decode_title_meshlet_ib`]).
struct MeshletLayout {
    /// The buffer (4-byte aligned).
    ib: u64,
    num_meshlets: u32,
    /// Triangles decoded: those asked for, at most those packed.
    tris: u32,
    packed_tris_off: u64,
    vertex_indices_off: u64,
    /// `u16` vertex indices readable from `vertex_indices_off` on, as far
    /// as a triangle can reach.
    max_vi_u16s: u64,
}

/// The layout of the meshlet index buffer at `ib_va` for `icount` indices,
/// `None` if it is not readable or holds nothing to decode.
fn meshlet_layout(ib_va: u64, icount: u32) -> Option<MeshletLayout> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    // A triangle reaches at most `base_vi` (17 bits) + a 7-bit local index:
    // no further than that is asked about (and made a mapping of the host's).
    let max_vi_u16s = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) / 2;
    if max_vi_u16s == 0 {
        return None;
    }
    Some(MeshletLayout { ib, num_meshlets, tris, packed_tris_off, vertex_indices_off, max_vi_u16s })
}

/// Of a packed triangle of `l`, the `u16` vertex indices it reads (their
/// index past the start of the vertex indices), `None` if it names a
/// meshlet or a vertex index out of range (decoded as `0,0,0`).
///
/// # Safety
/// `l` is the layout of readable title memory ([`meshlet_layout`]).
#[inline]
unsafe fn meshlet_triangle(l: &MeshletLayout, packed: u32) -> Option<[u64; 3]> {
    let i0_loc = packed & 0x7F;
    let i1_loc = (packed >> 7) & 0x7F;
    let i2_loc = (packed >> 14) & 0x7F;
    let meshlet_id = (packed >> 21) & 0x7FF;
    if meshlet_id >= l.num_meshlets {
        return None;
    }
    let m_off = 12u64 + u64::from(meshlet_id) * 16;
    // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`,
    // readable (the caller).
    let (m0, m1) = unsafe {
        let mp = (l.ib + m_off) as *const u32;
        (mp.read_unaligned(), mp.add(1).read_unaligned())
    };
    let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
    let max_loc = i0_loc.max(i1_loc).max(i2_loc);
    if u64::from(base_vi + max_loc) >= l.max_vi_u16s {
        return None;
    }
    Some([u64::from(base_vi + i0_loc), u64::from(base_vi + i1_loc), u64::from(base_vi + i2_loc)])
}

/// The title memory a decode of the meshlet index buffer at `ib_va`
/// ([`decode_title_meshlet_ib`]) reads, from `ib_va & !3` on: the header,
/// meshlets and packed triangles, and the vertex indices up to the last any
/// decoded triangle names (they follow the packed triangles). `None` where
/// the decode gives nothing.
fn meshlet_source_len(ib_va: u64, icount: u32) -> Option<u64> {
    let l = meshlet_layout(ib_va, icount)?;
    let packed_ptr = (l.ib + l.packed_tris_off) as *const u32;
    let mut vi_end = 0u64;
    for t in 0..l.tris as usize {
        // SAFETY: `meshlet_layout` verified the packed triangles readable.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        // SAFETY: `l` is the layout of readable title memory.
        if let Some(v) = unsafe { meshlet_triangle(&l, packed) } {
            vi_end = vi_end.max(v[0].max(v[1]).max(v[2]) + 1);
        }
    }
    Some(l.vertex_indices_off + vi_end * 2)
}

/// A 64-bit stamp of `len` bytes at `at`: four lanes of 8-byte words, each
/// step a bijection of the lane, so a change within one lane's words always
/// changes the stamp and any other a 2^-64 chance of not. Not for an
/// adversary; to tell whether title memory still holds what a decode read.
///
/// # Safety
/// `len` bytes at `at` are readable.
unsafe fn stamp_bytes(at: *const u8, len: usize) -> u64 {
    const K: [u64; 4] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0xD6E8_FEB8_6659_FD93];
    // SAFETY: `i + 8 <= len` at every read (the caller: `len` readable).
    let word = |i: usize| unsafe { at.add(i).cast::<u64>().read_unaligned() };
    let mut h = K;
    let mut i = 0;
    while i + 32 <= len {
        for (l, h) in h.iter_mut().enumerate() {
            *h = (*h ^ word(i + l * 8)).wrapping_mul(K[l]).rotate_left(31);
        }
        i += 32;
    }
    let mut t = len as u64;
    while i + 8 <= len {
        t = (t ^ word(i)).wrapping_mul(K[0]).rotate_left(27);
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`.
        t = (t ^ u64::from(unsafe { at.add(i).read() })).wrapping_mul(K[1]);
        i += 1;
    }
    for (l, h) in h.iter().enumerate() {
        t = (t ^ h).wrapping_mul(K[(l + 1) & 3]).rotate_left(29);
    }
    t ^ (t >> 32)
}

/// The stamp ([`stamp_bytes`]) of the `len` bytes of title memory a meshlet
/// decode read at `ib_va` ([`meshlet_source_len`]), `None` if they are not
/// all readable now.
fn meshlet_stamp(ib_va: u64, len: u64) -> Option<u64> {
    let ib = ib_va & !3;
    if !title_readable(ib, len) {
        return None;
    }
    // SAFETY: `title_readable(ib, len)` verified.
    Some(unsafe { stamp_bytes(ib as *const u8, len as usize) })
}

/// `VICTORY_HWRT_MESHLET_CHECK` (on unless `0`): a decoded meshlet index
/// buffer found in the cache ([`HwRtManager::cached_meshlet_ib`]) is used
/// only while title memory still holds the bytes it was decoded from (its
/// stamp, [`meshlet_stamp`], looked at once a frame), else decoded again;
/// and a build's refit asks for the same stamp as the build it refits.
/// `=0`: as before, a decode kept until the runtime unmaps its memory.
fn meshlet_check() -> bool {
    crate::toggled!("VICTORY_HWRT_MESHLET_CHECK")
}

/// Decodes the title's meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` indices
/// appended into `stage`.
///
/// Format (verified against `XboxBvhBuilder.dll::LoadTriangles`):
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets*16]`: 16-byte meshlet headers;
///   `base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris*4]`: 4-byte packed
///   triangles `(i0_loc:7, i1_loc:7, i2_loc:7, meshlet_id:11)`
/// - `[vertex_indices_off ..]`: `u16` vertex indices referenced by `base_vi + i_loc`
fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    if vertex_count == 0 {
        return None;
    }
    let l = meshlet_layout(ib_va, icount)?;
    let (ib, num_meshlets, tris) = (l.ib, l.num_meshlets, l.tris);

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let packed_ptr = (ib + l.packed_tris_off) as *const u32;
    let vi_ptr = (ib + l.vertex_indices_off) as *const u16;
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `meshlet_layout` verified all packed triangles readable.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        // SAFETY: `l` is the layout of readable title memory.
        let Some(v) = (unsafe { meshlet_triangle(&l, packed) }) else {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        };
        // SAFETY: each below `max_vi_u16s`, verified by `readable_len`.
        let (mut v0, v1, mut v2) = unsafe {
            (
                vi_ptr.add(v[0] as usize).read_unaligned(),
                vi_ptr.add(v[1] as usize).read_unaligned(),
                vi_ptr.add(v[2] as usize).read_unaligned(),
            )
        };
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3))
}

/// Decodes the title's 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into standard
/// `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
///
/// Quantization header lives at `vb_va - 0x20` (`XboxBvhBuilder.dll` binds
/// `vb_va - 0x80` and reads `+0x60` and `+0x70`):
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32` (`0`, `1`, `2`)
/// - `vb - 0x10`: `scale: [f32; 3]`
fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    if !title_readable(vb_va, vbytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// What the builds are given: indices in range, sane positions, a place for
// every geometry (#3706)
// ---------------------------------------------------------------------------

/// The bits of 1e10 as an `f32`: a position component whose magnitude's bits
/// are above these is farther than 1e10, infinite or NaN (`copy_vb` compares
/// the same bits).
const FAR_BITS: u32 = 0x5015_02F9;
/// A quiet NaN: a vertex DXR is given with it makes its triangle inactive.
const NAN_BITS: u32 = 0x7FC0_0000;

/// A vertex position as the builds are given it: with a component not finite
/// or farther than 1e10, NaN (an inactive triangle, which a build must take;
/// infinities and huge values it need not). The rule of `copy_vb`, for the
/// vertices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// A triangle's indices as the builds are given them: one naming a vertex at
/// or past `vertex_count` becomes `0,0,0` (degenerate: it keeps its place, so
/// `PrimitiveIndex` stays the title's). The rule of `clamp_ib`, for the
/// indices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) { [0; 3] } else { t }
}

/// The copies made on the card before a BLAS build: `clamp_ib` (title
/// indices, 16 or 32 bits, to 32-bit ones in range) and `copy_vb` (float
/// positions to float3 with [`sane_position`]'s rule). Integer work on the
/// bits only, so no compiler folds a NaN test away. Sources are read through
/// a root view 16-byte aligned, `src_bias` bytes in.
const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}

// The title's 24-24-16 quantised positions (`decode_title_quant24_vb`'s
// rule, on the card): the 32-byte header (bias.xyz, swizzle, scale.xyz) at
// the source, `count` vertices of `limit` bytes each behind it, to float3
// with `copy_vb`'s rule for positions not finite or past 1e10.
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void decode_q24(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    float3 bias = asfloat(uint3(g_src.Load(src_bias), g_src.Load(src_bias + 4), g_src.Load(src_bias + 8)));
    uint swizzle = g_src.Load(src_bias + 12);
    float3 scale = asfloat(uint3(g_src.Load(src_bias + 16), g_src.Load(src_bias + 20), g_src.Load(src_bias + 24)));
    uint at = src_bias + 32 + v * limit;
    uint w0 = g_src.Load(at);
    uint w1 = g_src.Load(at + 4);
    float a = mad(scale.x, float(w0 >> 8), bias.x);
    float b = mad(scale.y, float(((w1 & 0xFFFFu) << 8) | (w0 & 0xFFu)), bias.y);
    float c = mad(scale.z, float(w1 >> 16), bias.z);
    float3 pos = swizzle == 0 ? float3(c, b, a) : (swizzle == 1 ? float3(b, c, a) : float3(a, b, c));
    uint3 p = asuint(pos);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

/// The title's meshlet indices decoded on the card
/// (`decode_title_meshlet_ib`'s rule): 32-bit indices, a triangle that names a
/// meshlet past the count, a vertex index past those readable or a vertex at
/// or past the vertex count `0,0,0` in its place. The header's counts come
/// from the CPU's read of its first 8 bytes (what the source's length was
/// asked for with), so no read on the card passes that length.
const MESHLET_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;         // triangles
    uint vertex_count;
    uint src_bias;
    uint flip;          // 1: the winding is flipped (v0 and v2 swapped)
    uint num_meshlets;
    uint packed_off;    // bytes from the header to the packed triangles
    uint vi_off;        // and to the vertex indices
    uint vi_count;      // vertex indices readable
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint u16_at(uint at) {
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void decode_meshlet(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint packed = g_src.Load(src_bias + packed_off + t * 4);
    uint i0 = packed & 0x7Fu;
    uint i1 = (packed >> 7) & 0x7Fu;
    uint i2 = (packed >> 14) & 0x7Fu;
    uint meshlet = (packed >> 21) & 0x7FFu;
    uint3 tri = uint3(0, 0, 0);
    if (meshlet < num_meshlets) {
        uint at = src_bias + 12 + meshlet * 16;
        uint m0 = g_src.Load(at);
        uint m1 = g_src.Load(at + 4);
        uint base = ((m0 << 2) & 0x10000u) | (m1 & 0xFFFFu);
        if (base + max(i0, max(i1, i2)) < vi_count) {
            uint from = src_bias + vi_off;
            uint3 v = uint3(u16_at(from + (base + i0) * 2), u16_at(from + (base + i1) * 2), u16_at(from + (base + i2) * 2));
            if (flip != 0) {
                v = v.zyx;
            }
            if (v.x < vertex_count && v.y < vertex_count && v.z < vertex_count) {
                tri = v;
            }
        }
    }
    g_dst.Store3(t * 12, tri);
}
"#;

/// `VICTORY_HWRT_CARD_DECODE=1` (off by default here; `victory play` sets it): the inputs
/// the CPU decoded out of title memory as a build was recorded are decoded
/// on the card instead, from the copy the build reads, when the build runs:
/// quant24 vertices (`quant24`) and meshlet indices (`meshlet`) by the passes
/// below, a transform not 16-byte aligned in its copy by `copy_vb` (four
/// float3, with its rule). They then see what this frame's shaders wrote
/// there (skinning, vertex animation) and what refreshes sent, as `copy_vb`
/// and `clamp_ib` do, behind a UAV barrier at the start of the batch (as
/// `VICTORY_HWRT_PRE_BARRIER`, which this takes with it). Where the source
/// has no copy, its copy is not 4-byte aligned or the pass is missing, the
/// CPU decodes as before. The CPU still reads the meshlet buffer's header
/// and meshlet records (counts and offsets, to size the pass) and, with
/// `VICTORY_HWRT_MESHLET_CHECK`, stamps the buffer up to its vertex indices
/// (a refit's topology). A deferred build's transform (`VICTORY_HWRT_TX_COPY`)
/// stays the copy taken when the budget deferred it.
fn card_decode() -> bool {
    crate::asked_for!("VICTORY_HWRT_CARD_DECODE")
}

/// [`card_decode`]'s passes: quant24 positions to float3 with
/// [`sane_position`]'s rule (and NaN for a header not finite, which the CPU
/// gave inactive), and meshlet indices to 32-bit ones with
/// [`sane_triangle`]'s rule (and `0,0,0` for a triangle naming a meshlet or a
/// vertex index out of range), as [`decode_title_quant24_vb`] and
/// [`decode_title_meshlet_ib`] do. Every read lies inside the range the CPU
/// sized from the counts and refreshed: the source view is 16-byte aligned,
/// `src_bias` bytes in.
const DECODE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;       // vertices (quant24) or triangles (meshlet)
    uint limit;       // quant24: source stride in bytes; meshlet: vertex count
    uint src_bias;    // quant24: the header (32 bytes before the vertices); meshlet: the buffer
    uint flip;        // meshlet: 1 to flip the winding
    uint meshlets;    // meshlet: meshlet records
    uint packed_off;  // meshlet: packed triangles, from the buffer
    uint vi_off;      // meshlet: vertex indices, from the buffer
    uint vi_count;    // meshlet: vertex indices that may be read
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void quant24(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint3 bias_bits = g_src.Load3(src_bias);
    uint swizzle = g_src.Load(src_bias + 12);
    uint3 scale_bits = g_src.Load3(src_bias + 16);
    uint2 w = g_src.Load2(src_bias + 32 + v * limit);
    uint q0 = w.x >> 8;
    uint q1 = ((w.y & 0xFFFFu) << 8) | (w.x & 0xFFu);
    uint q2 = w.y >> 16;
    float3 bias = asfloat(bias_bits);
    float3 scale = asfloat(scale_bits);
    float a = mad(scale.x, (float)q0, bias.x);
    float b = mad(scale.y, (float)q1, bias.y);
    float c = mad(scale.z, (float)q2, bias.z);
    float3 p = swizzle == 0 ? float3(c, b, a) : (swizzle == 1 ? float3(b, c, a) : float3(a, b, c));
    uint3 bits = asuint(p);
    uint3 m = bits & 0x7FFFFFFFu;
    uint3 hb = bias_bits & 0x7FFFFFFFu;
    uint3 hs = scale_bits & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u
        || hb.x >= 0x7F800000u || hb.y >= 0x7F800000u || hb.z >= 0x7F800000u
        || hs.x >= 0x7F800000u || hs.y >= 0x7F800000u || hs.z >= 0x7F800000u) {
        bits = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, bits);
}

uint u16_at(uint at) {
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void meshlet(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint packed = g_src.Load(src_bias + packed_off + t * 4);
    uint i0 = packed & 0x7Fu;
    uint i1 = (packed >> 7) & 0x7Fu;
    uint i2 = (packed >> 14) & 0x7Fu;
    uint id = (packed >> 21) & 0x7FFu;
    uint3 tri = uint3(0, 0, 0);
    if (id < meshlets) {
        uint2 m = g_src.Load2(src_bias + 12 + id * 16);
        uint base_vi = ((m.x << 2) & 0x10000u) | (m.y & 0xFFFFu);
        if (base_vi + max(i0, max(i1, i2)) < vi_count) {
            uint at = src_bias + vi_off;
            tri = uint3(u16_at(at + (base_vi + i0) * 2), u16_at(at + (base_vi + i1) * 2), u16_at(at + (base_vi + i2) * 2));
            if (flip != 0) {
                tri = tri.zyx;
            }
            if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
                tri = uint3(0, 0, 0);
            }
        }
    }
    g_dst.Store3(t * 12, tri);
}
"#;

/// Since the start ([`card_decode`]): quant24 vertex buffers and meshlet
/// index buffers decoded on the card, transforms copied there; quant24 and
/// meshlet buffers the CPU decoded all the same (no copy, or not aligned).
static CARD_DECODED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `VICTORY_HWRT_GPU_DECODE=1` (off by default): the title's quantised
/// vertices and meshlet indices decoded on the card from where the bytes are,
/// at the build's place in the list, behind the title's writes of them. Off,
/// they are decoded on the CPU from title memory at recording, as before,
/// unless shaders write them ([`inputs::card_written`]): title memory may not
/// have those bytes (with [`writes_copied_back`] off, never), so those are
/// decoded on the card whatever this says. Measured (2026-12-03, RTX 3080):
/// 0.02-1.8 decodes a frame, only for new builds.
fn gpu_decode() -> bool {
    crate::asked_for!("VICTORY_HWRT_GPU_DECODE")
}

/// Whether, with hardware ray tracing, every shader write is copied back
/// into title memory (`crate::shadow`'s `wc_no_back` and `unified_back` off
/// whatever asked for them): `VICTORY_HWRT_CARD_WRITES=0`. On by default,
/// they work as without ray tracing: what shaders write in write-combined
/// copies stays on the card.
///
/// Why: the gate came with "DXR lighting swapped between two states every
/// frame" with writes left on the card (dxr-1..3). The builds read the bytes
/// shaders wrote on the card, in the copy they were written in (measured
/// 2026-12-03, RTX 3080, `VICTORY_HWRT_SOURCES=1`: 1,203 reads a frame
/// (8.7 MB) through the copy their writer wrote, none through another), and
/// their sanitising copies now wait for those writes (the barrier at the
/// start of a BLAS batch, `VICTORY_HWRT_SANITIZE_BARRIER`), which they did
/// not: the likelier cause. The CPU's reads of what shaders write (the
/// largest index's scan, 0.16 MB a frame; the decodes) skip or take those
/// ranges on the card. With ray tracing on, the copy-back was 16-18 ms a
/// frame against 5 without (~60 MB a frame copied back, 0 of it read by the
/// builds).
pub(crate) fn writes_copied_back() -> bool {
    requested() && !crate::toggled!("VICTORY_HWRT_CARD_WRITES")
}

/// The most threads one of the sanitising copies is given (one dimension of
/// 64-thread groups).
const SANITIZE_MOST: u32 = 65_535 * 64;

/// The smallest piece of scratch or instance memory handed out.
const LEASE_MIN: u64 = 64 << 10;
/// The most bytes of pieces given back kept for the next builds; past it a
/// piece given back is let go.
const LEASE_SPARE: u64 = 256 << 20;

/// Pieces of card memory for the structure builds' scratch, instances and
/// sanitised copies, by size (powers of two from [`LEASE_MIN`]). A piece
/// taken is the taker's alone until it is given back, which happens when the
/// list that used it is reset after its last execution ([`HostList::hold`]):
/// two lists, or two executions in flight, never share one. Before, one
/// scratch buffer and one instance buffer served every list. (Idea from
/// akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455).)
struct LeasePool<T> {
    /// Size, piece, when it was given back (ms), whether it was told to be
    /// the first to leave the card since ([`LeasePool::stale`]).
    free: Vec<(u64, T, u64, bool)>,
    free_bytes: u64,
}

impl<T> LeasePool<T> {
    const fn new() -> Self {
        Self { free: Vec::new(), free_bytes: 0 }
    }

    /// The size of the piece that holds `bytes`.
    fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    /// A free piece of size `bucket`, if one was given back.
    fn take(&mut self, bucket: u64) -> Option<T> {
        self.take_told(bucket).map(|(piece, _)| piece)
    }

    /// [`Self::take`], and whether the piece was told to be the first to
    /// leave the card ([`Self::stale`]).
    fn take_told(&mut self, bucket: u64) -> Option<(T, bool)> {
        let i = self.free.iter().rposition(|(b, ..)| *b == bucket)?;
        let (b, piece, _, low) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some((piece, low))
    }

    /// The free pieces given back `age` ms or longer before `now` and not
    /// yet told of: marked as told.
    fn stale(&mut self, now: u64, age: u64) -> Vec<&T> {
        self.free
            .iter_mut()
            .filter(|(_, _, since, low)| !*low && now.saturating_sub(*since) >= age)
            .map(|(_, piece, _, low)| {
                *low = true;
                &*piece
            })
            .collect()
    }

    /// Every free piece, taken, to be let go.
    fn drain(&mut self) -> Vec<T> {
        self.free_bytes = 0;
        self.free.drain(..).map(|(_, piece, ..)| piece).collect()
    }

    /// `piece` (of size `bucket`) given back; returned when the spare
    /// pieces are at their most, to be let go.
    fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        if self.free_bytes + bucket > LEASE_SPARE {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, piece, crate::host::now_ms(), false));
        None
    }
}

/// A piece of [`LeasePool`] that a list holds until it is reset.
struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let over = match manager() {
            Some(mgr) => {
                let mut leases = mgr.leases.lock().unwrap_or_else(|e| e.into_inner());
                // `VICTORY_RESIDENCY_LADDER=1`: spare pieces no build took
                // for 2 s are the first to leave the card when it runs short.
                if crate::host::residency_ladder() {
                    for piece in leases.stale(crate::host::now_ms(), 2000) {
                        crate::cardpool::set_priority(&mgr.device, piece, D3D12_RESIDENCY_PRIORITY_LOW);
                    }
                }
                // `VICTORY_HWRT_UNDER_PRESSURE=1`, the card at its budget:
                // no spare pieces, and those there go too.
                if PRESSED.load(Ordering::Relaxed) {
                    let spare = leases.drain();
                    drop(leases);
                    spare.into_iter().for_each(retire_resource);
                    Some(buffer)
                } else {
                    leases.give(self.bucket, buffer)
                }
            }
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire_resource(buffer);
        }
    }
}

/// The BLAS buffers a TLAS may name (those of the remap table it was built
/// from): kept with it until it is built again or let go, then retired, so
/// that a BLAS built anew elsewhere or evicted is never freed under a TLAS
/// still used. (Idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox
/// #455).)
#[derive(Default)]
struct BlasRefs {
    #[allow(dead_code)]
    held: Vec<ID3D12Resource>,
    /// Their memory ([`BlasMemory`]): counted pinned while a TLAS or a
    /// table in flight holds it.
    #[allow(dead_code)]
    memory: Vec<Arc<BlasMemory>>,
    /// The console BLAS of each slot of the table (0: empty): what the
    /// card's marks of use ([`Feedback`]) name.
    slots: Vec<u64>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

// ---------------------------------------------------------------------------
// BLAS memory budget, least recently used out (#3706)
// ---------------------------------------------------------------------------

// #3706: BLASes went only when the title freed their memory. RTX 4090: AS
// memory 370 MB at 3 min, 1,583 MB at 20 min (10.2k BLAS live); RTX 5070 Ti
// 16 GB: the card's memory grew 1.1-1.2 GB per 3 min, past the budget within
// 4 min, then a device loss. Past a budget, the BLASes no TLAS instance named
// for longest go; one named again is built again from the title's last
// request (through the per-frame budget, its instances masked meanwhile).
// Which BLASes the instances name is known only on the card: the remap marks
// the table slots it finds ([`REMAP_HLSL`], `g_used`), copied back and read
// once the list is reset after its last execution ([`Feedback`]). (Point of
// akimfomin on #3706: never free under a TLAS still in flight.)

/// The BLAS budget: this share (percent) of the card's local budget (DXGI)...
const BLAS_BUDGET_SHARE: u64 = 10;
/// ...at most...
const BLAS_BUDGET_MOST: u64 = 1536 << 20;
/// ...and at least (before the budget is known too).
const BLAS_BUDGET_LEAST: u64 = 256 << 20;
/// Past the budget, BLASes go until live is this share (percent) of it.
const BLAS_EVICT_DOWN_TO: u64 = 90;
/// A BLAS named by an instance (or asked for by the title) in the last this
/// many frames whose TLASes all came back stays.
const BLAS_KEEP_FRAMES: u64 = 120;
/// BLASes evicted per frame, at most.
const BLAS_EVICT_PER_FRAME: usize = 512;
/// A TLAS whose marks have not come back after this many frames (a list
/// never reset) no longer holds the judgement back.
const FEEDBACK_LOST_FRAMES: u64 = 600;
/// Frames between two looks at the card's budget.
const BUDGET_LOOK_FRAMES: u64 = 300;

/// The BLAS budget for a card's local budget of `local` bytes (0: unknown).
fn blas_budget(local: u64) -> u64 {
    (local / 100 * BLAS_BUDGET_SHARE).clamp(BLAS_BUDGET_LEAST, BLAS_BUDGET_MOST)
}

/// BLAS memory since the start: made, and let go after the last fence that
/// could see it (all, and of those evicted).
#[derive(Default)]
struct Ledger {
    alive: AtomicU64,
    freed: AtomicU64,
    freed_evicted: AtomicU64,
}

static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

/// The bytes of one BLAS, from its making until no holder is left: the
/// lookup table ([`HostAs`], retired past the fences at its drop) and every
/// TLAS or table in flight that may name it ([`BlasRefs`], retired likewise).
/// Counted freed at its drop, never before.
struct BlasMemory {
    bytes: u64,
    evicted: std::sync::atomic::AtomicBool,
    ledger: &'static Ledger,
}

impl BlasMemory {
    fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory { bytes, evicted: std::sync::atomic::AtomicBool::new(false), ledger }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger.freed_evicted.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

/// A BLAS of the lookup table as the eviction sees it: its console keys
/// (copies share one structure) and bytes.
struct LiveBlas {
    keys: Vec<u64>,
    bytes: u64,
}

/// When each BLAS was last named or asked for, the title's last request for
/// each (what it is built again from), and those evicted.
struct BlasLru {
    keep: u64,
    last: HashMap<u64, u64>,
    recipes: HashMap<u64, OwnedBuild>,
    evicted: HashMap<u64, OwnedBuild>,
    /// TLAS builds whose marks have not come back: stamp, frame.
    in_flight: std::collections::BTreeMap<u32, u64>,
    stamp: u32,
    /// Evicted BLASes an instance named: to build again.
    wanted: Vec<u64>,
    /// Queued to be built again; counted when given.
    rebuilding: std::collections::HashSet<u64>,
}

impl BlasLru {
    fn new(keep: u64) -> Self {
        BlasLru {
            keep,
            last: HashMap::new(),
            recipes: HashMap::new(),
            evicted: HashMap::new(),
            in_flight: std::collections::BTreeMap::new(),
            stamp: 0,
            wanted: Vec::new(),
            rebuilding: std::collections::HashSet::new(),
        }
    }

    /// The title asked for `b` at `frame`: in use, and its request is what
    /// it is built again from (a full build: no update, no postbuild).
    fn asked(&mut self, b: &OwnedBuild, frame: u64) {
        let key = b.dest_va;
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        let mut recipe = b.clone();
        recipe.flags &= !(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        recipe.source_va = 0;
        recipe.postbuild = Vec::new();
        self.recipes.insert(key, recipe);
    }

    /// `dest` is a copy of `src` at `frame`.
    fn copied(&mut self, dest: u64, src: u64, frame: u64) {
        let recipe = self.recipes.get(&src).or_else(|| self.evicted.get(&src)).cloned();
        self.evicted.remove(&dest);
        match recipe {
            Some(mut r) => {
                r.dest_va = dest;
                self.recipes.insert(dest, r);
            }
            None => {
                self.recipes.remove(&dest);
            }
        }
        self.last.insert(dest, frame);
    }

    /// Forgets the BLASes `gone` names (the title freed their memory).
    fn forget(&mut self, gone: impl Fn(u64) -> bool) {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        self.evicted.retain(|&k, _| !gone(k));
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
    }

    /// A TLAS built at `frame` whose marks will come back: its stamp
    /// (never 0, never one in flight).
    fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    /// The marks of TLAS `stamp` came back: the instances named `used`.
    fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else { return };
        for key in used {
            if key == 0 {
                continue;
            }
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if self.evicted.contains_key(&key) && !self.rebuilding.contains(&key) && !self.wanted.contains(&key) {
                self.wanted.push(key);
            }
        }
    }

    /// The newest frame up to which every TLAS's marks are known: nothing
    /// is judged on a frame whose TLASes are still in flight.
    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight.retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight.values().copied().min().map_or(now, |f| f.min(now))
    }

    /// The BLASes of `live` to evict to free `excess` bytes, least recently
    /// used first: only those with a recipe, not `skip`ped, and named by no
    /// TLAS for [`Self::keep`] frames before the horizon.
    fn victims(&mut self, now: u64, live: &[LiveBlas], excess: u64, most: usize, skip: impl Fn(u64) -> bool) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b.keys.iter().map(|k| self.last.get(k).copied().unwrap_or(0)).max().unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    /// `key` was evicted: kept to be built again when named.
    fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            self.evicted.insert(key, recipe);
        }
    }

    /// The evicted BLASes named since, with what to build them from.
    fn take_wanted(&mut self) -> Vec<(u64, OwnedBuild)> {
        let wanted = std::mem::take(&mut self.wanted);
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(recipe) = self.evicted.remove(&key) {
                self.rebuilding.insert(key);
                self.recipes.insert(key, recipe.clone());
                out.push((key, recipe));
            }
        }
        out
    }
}

/// The eviction, since the start: 0 BLASes evicted, 1 their bytes, 2 built
/// again after eviction, 3 named again after eviction, 4 the budget (bytes),
/// 5 TLAS marks read, 6 lost (a list dropped unread).
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The card's marks of the BLASes a TLAS's instances named
/// ([`REMAP_HLSL`]'s `g_used`, a `u32` per table slot equal to `stamp`
/// where found), copied into `readback`. Held by the list
/// ([`HostList::hold`]): read when it is reset after its last execution.
struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    /// The table the list was given at submission ([`BlasRefs::slots`]).
    table: Arc<Mutex<Option<Arc<BlasRefs>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

/// The slots of `marks` equal to `stamp`, as the keys `slots` names.
fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.slots.len());
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: n * 4 };
            // SAFETY: a readback buffer of at least `cap` words, the list
            // that copied into it reset after its last execution.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped above, `n` words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked(marks, self.stamp, &table.slots);
                // SAFETY: mapped above; nothing written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).complete(self.stamp, used);
        drop(table);
        if let Some(rb) = self.readback.take()
            && let Some(over) = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, rb)
        {
            retire_resource(over);
        }
    }
}

/// The sanitised copies of one BLAS batch: pieces of [`LeasePool`] filled in
/// turn, 16-byte aligned.
#[derive(Default)]
struct Work {
    /// The piece being filled: its buffer, GPU address and size.
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    /// The pieces written since the last flush: made readable by the builds
    /// (`NON_PIXEL_SHADER_RESOURCE`) before them, unordered access again
    /// after.
    touched: Vec<ID3D12Resource>,
}

// ---------------------------------------------------------------------------
// Per-frame budget of BLAS work (#3706)
// ---------------------------------------------------------------------------

// #3706 (RTX 5070 Ti, 235 s): hitches of 0.46-3.7 s walking into newly
// streamed areas, with 14,763 builds and 2,319 rehydrates (11.3 s of CPU
// preparation); a 4070 Ti SUPER lost the device within 120 s. Thousands of
// builds in one submission can pass Windows' 2 s TDR. What a frame gives the
// card is bounded; the rest waits, in order of first request, for the next
// frames, and instances naming a structure that waits are masked (0) in the
// TLAS meanwhile.

/// Builds and rehydrates given per frame, at most. At least one is always
/// given, whatever its size, so nothing waits for ever.
const BUILDS_PER_FRAME: u32 = 256;
/// Bytes of their inputs (indices, vertices, boxes) per frame, at most.
const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
/// Refits per frame, at most: cheap each, but thousands still add up.
const REFITS_PER_FRAME: u32 = 2048;
/// One chunk of BLAS work (its own DRED marker): builds and input bytes.
const CHUNK_BUILDS: usize = 64;
const CHUNK_BYTES: u64 = 16 << 20;

/// What a BLAS request costs: builds and rehydrates share one budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
struct Caps {
    builds: u32,
    bytes: u64,
    refits: u32,
}

const CAPS: Caps = Caps { builds: BUILDS_PER_FRAME, bytes: BUILD_BYTES_PER_FRAME, refits: REFITS_PER_FRAME };

/// What the current frame has given so far.
#[derive(Debug)]
struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
    deferred: u32,
}

impl Budget {
    fn new(caps: Caps) -> Self {
        Budget { caps, frame: u64::MAX, builds: 0, bytes: 0, refits: 0, deferred: 0 }
    }

    /// At `frame`: a new one starts afresh. The builds and deferrals of the
    /// frame that ended.
    fn roll(&mut self, frame: u64) -> Option<(u32, u32)> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some((self.builds, self.deferred));
        *self = Budget { frame, ..Budget::new(self.caps) };
        ended
    }

    /// Whether `job` of `bytes` of inputs fits, counted if so.
    fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    /// Counted whether it fits or not.
    fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
}

/// Requests waiting for a later frame, by destination, in order of first
/// request.
struct Backlog<T> {
    order: std::collections::VecDeque<u64>,
    items: HashMap<u64, Waiting<T>>,
}

impl<T> Backlog<T> {
    fn new() -> Self {
        Backlog { order: std::collections::VecDeque::new(), items: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    fn get(&self, key: u64) -> Option<&T> {
        self.items.get(&key).map(|w| &w.item)
    }

    fn get_mut(&mut self, key: u64) -> Option<&mut T> {
        self.items.get_mut(&key).map(|w| &mut w.item)
    }

    /// How many of `job` wait.
    fn count(&self, job: BlasJob) -> usize {
        self.items.values().filter(|w| w.job == job).count()
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().copied()
    }

    /// `item` waits; a newer request for the same destination replaces what
    /// waits there, at its first place. Whether it is new.
    fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes };
            return false;
        }
        self.order.push_back(key);
        self.items.insert(key, Waiting { item, job, bytes });
        true
    }

    fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        self.order.retain(|&k| k != key);
        Some((w.item, w.job, w.bytes))
    }

    /// Those that `budget` admits, oldest first. Builds (with rehydrates) and
    /// refits each stop at their first refused: none passes one older.
    fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = std::collections::VecDeque::with_capacity(self.order.len());
        while let Some(key) = self.order.pop_front() {
            if builds_stopped && refits_stopped {
                kept.push_back(key);
                continue;
            }
            let (job, bytes) = match self.items.get(&key) {
                Some(w) => (w.job, w.bytes),
                None => continue,
            };
            let stopped = if job == BlasJob::Refit { &mut refits_stopped } else { &mut builds_stopped };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back(key);
            }
        }
        self.order = kept;
        out
    }

    /// Keeps those whose destination `keep` says; how many went.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|k| items.contains_key(k));
        before - self.items.len()
    }
}

/// `items` (their input bytes, in order) cut into chunks of at most `most`
/// and `most_bytes` (one alone may pass `most_bytes`).
fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

/// Bytes a BLAS request reads: its indices, vertices and boxes.
fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles { index_format, index_count, vertex_format, vertex_count, vertex_stride, .. } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let stride = if vertex_format == TITLE_QUANT24_VFMT { 12 } else { (vertex_stride & 0x7FFF).max(12) };
                u64::from(index_count)
                    .saturating_mul(index)
                    .saturating_add(u64::from(vertex_count).saturating_mul(stride))
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.saturating_mul(stride.max(24)),
        })
        .fold(0u64, u64::saturating_add)
}

/// The waiting requests and the frame's budget.
struct BlasQueue {
    budget: Budget,
    waiting: Backlog<OwnedBuild>,
}

/// The budget, since the start: 0 builds deferred, 1 rehydrates deferred,
/// 2 refits deferred, 3 frames that began with requests waiting, 4 chunks,
/// 5 given past the budget (with postbuild info, or a copy's source); since
/// the last line: 6 the most builds and rehydrates a frame gave, 7 the most
/// a frame deferred, 8 the most waiting at once; 9 instances masked for a
/// BLAS not built yet at the last line (the card's count).
static BUDGET: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The remap table ([`REMAP_HLSL`]) of `cap` (a power of two) slots: `live`
/// (console BLAS, host BLAS) by linear probing, those in `waiting` with host
/// address 0 (the shader masks their instances: a brief miss, never a stale
/// structure). The places in `live` of the BLASes the table names.
fn table_entries(cap: u32, live: &[(u64, u64)], waiting: &std::collections::HashSet<u64>) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut entries = vec![[0u64, 0u64]; cap as usize];
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::new();
    let mut put = |entries: &mut Vec<[u64; 2]>, key: u64, host: u64| -> bool {
        if inserted >= limit {
            return false;
        }
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            if entries[slot][0] == 0 {
                entries[slot] = [key, host];
                inserted += 1;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    };
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            put(&mut entries, key, 0);
        } else if put(&mut entries, key, host) {
            named.push(i);
        }
    }
    if !waiting.is_empty() {
        let known: std::collections::HashSet<u64> = live.iter().map(|&(k, _)| k).collect();
        for &key in waiting {
            if key != 0 && !known.contains(&key) {
                put(&mut entries, key, 0);
            }
        }
    }
    (entries, named)
}

/// What [`REMAP_HLSL`] finds for console BLAS `key` in `entries`.
#[cfg(test)]
#[derive(PartialEq, Eq, Debug)]
enum Remap {
    Host(u64),
    NotReady,
    Missing,
}

#[cfg(test)]
fn remap_lookup(entries: &[[u64; 2]], key: u64) -> Remap {
    let mask = entries.len() - 1;
    let slot = (hash_u64(key) as usize) & mask;
    for step in 0..64 {
        let e = entries[(slot + step) & mask];
        if e[0] == 0 {
            break;
        }
        if e[0] == key {
            return if e[1] != 0 { Remap::Host(e[1]) } else { Remap::NotReady };
        }
    }
    Remap::Missing
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    // This build's mark (never 0) in `g_used`, a word per table slot.
    uint stamp;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            // Probe up to 64 slots (table load factor <= 0.5).
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    // Named by an instance (built, waiting or evicted): the
                    // LRU's mark, read back once the list has run.
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    // Host address 0: its build waits for a later frame
                    // (the per-frame budget): masked meanwhile.
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        /// The title's index buffer (0 without one): the topology must be
        /// the same under a DXR 1.1 `PERFORM_UPDATE` refit. The host's copy
        /// moves at every build (`clamp_ib`), the title's buffer does not.
        /// Of a meshlet buffer, xored with the stamp of the bytes decoded
        /// ([`meshlet_check`]).
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

/// `topology`: the title's index buffer of each geometry ([`GeomKey`]).
fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], topology: &[u64]) -> Vec<GeomKey> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs {
                    flags: g.Flags.0,
                    count: aabb.AABBCount,
                }
            }
        })
        .collect()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// The title's index buffer of each geometry ([`GeomKey`]).
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    dest_va: u64,
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

impl HostAs {
    fn shown(&self) -> Shown {
        Shown { gpu_va: self.gpu_va, buffer: self.buffer.clone(), memory: self.memory.clone() }
    }
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
    /// A TLAS: the BLASes its last build may name ([`BlasRefs`]).
    refs: Mutex<Option<Arc<BlasRefs>>>,
    /// A BLAS: its bytes in the budget's ledger ([`BlasMemory`]).
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.size, Ordering::Relaxed);
        // Defer GPU resource release past in-flight submissions; a BLAS's
        // bytes are counted freed then too.
        match self.memory.take() {
            Some(memory) => retire((self.buffer.clone(), memory)),
            None => retire_resource(self.buffer.clone()),
        }
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

/// CPU-cached linear-probing BLAS remap hash table (`console_va -> host_va`).
/// Rebuilt in cached RAM only when `as_map_version` changes, then copied
/// sequentially (write-only) into each TLAS upload buffer with zero WC reads.
#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    entries: Vec<[u64; 2]>,
    /// The buffers of the BLASes in `entries`.
    refs: Option<Arc<BlasRefs>>,
}

/// Whether a decode found in the cache may be used ([`meshlet_still`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Still {
    /// Title memory was found to hold its bytes earlier in this frame.
    Trusted,
    /// Found now to hold them.
    Same,
    /// It holds others, or cannot be read: decoded again.
    Changed,
}

/// Of a decode whose source had `stamp`, last found in title memory at
/// frame `checked_at`: whether title memory still holds it, looked at
/// (`now`: the stamp of what it holds) once a frame. The title writes a
/// meshlet buffer before it records the builds that read it, not between
/// two of a frame, so one look a frame bounds the cost by the buffers a
/// frame builds from, not the builds.
fn meshlet_still(checked_at: &AtomicU64, stamp: u64, frame: u64, now: impl FnOnce() -> Option<u64>) -> Still {
    if checked_at.load(Ordering::Relaxed) == frame {
        return Still::Trusted;
    }
    if now() == Some(stamp) {
        checked_at.store(frame, Ordering::Relaxed);
        Still::Same
    } else {
        Still::Changed
    }
}

struct DecodedIb {
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
    /// The title memory decoded, from the buffer on ([`meshlet_source_len`]),
    /// and its stamp before the decode ([`meshlet_stamp`]; 0 when it could
    /// not be read).
    source: u64,
    stamp: u64,
    /// The frame title memory was last found to hold `stamp` (`u64::MAX`
    /// never).
    checked_at: AtomicU64,
    /// The write notices' count over its title memory when it was decoded
    /// (`VICTORY_HWRT_SOURCES=1`, `crate::rtsources`; 0 otherwise).
    noticed: u64,
}

type MeshletKey = (u64, u32, u32, bool);

/// A separate budget for cached committed upload buffers. The scratch leases
/// and BLAS ledger account for different resources.
const MESHLET_CACHE_BYTES: u64 = 256 << 20;

struct MeshletCacheEntry<T> {
    value: T,
    bytes: u64,
    used_at: AtomicU64,
}

struct MeshletCache<T> {
    entries: HashMap<MeshletKey, MeshletCacheEntry<T>>,
    bytes: u64,
    limit: u64,
    /// Frees may happen while a cache miss is being decoded outside the lock.
    generation: u64,
}

impl<T> MeshletCache<T> {
    fn new(limit: u64) -> Self {
        Self { entries: HashMap::new(), bytes: 0, limit, generation: 0 }
    }

    fn get(&self, key: &MeshletKey, frame: u64) -> Option<&T> {
        let entry = self.entries.get(key)?;
        entry.used_at.fetch_max(frame, Ordering::Relaxed);
        Some(&entry.value)
    }

    /// Keep a new entry and give back anything to release outside the lock.
    /// At the limit, leave room for more misses before another walk.
    fn insert(&mut self, key: MeshletKey, value: T, bytes: u64, frame: u64, generation: u64) -> Vec<T> {
        debug_assert!(!self.entries.contains_key(&key));
        if bytes > self.limit || generation != self.generation {
            return vec![value];
        }
        let mut retired = Vec::new();
        if self.bytes > self.limit - bytes {
            let target = (self.limit - self.limit / 4).min(self.limit - bytes);
            let mut oldest: Vec<_> = self.entries.iter()
                .filter_map(|(&key, entry)| {
                    let used_at = entry.used_at.load(Ordering::Relaxed);
                    (used_at < frame).then_some((used_at, key))
                })
                .collect();
            oldest.sort_unstable();
            for (_, key) in oldest {
                if self.bytes <= target {
                    break;
                }
                if let Some(entry) = self.entries.remove(&key) {
                    self.bytes -= entry.bytes;
                    retired.push(entry.value);
                }
            }
            // A frame whose working set fills the cache uses this buffer
            // for its recording without displacing buffers it already used.
            if self.bytes > self.limit - bytes {
                retired.push(value);
                return retired;
            }
        }
        self.bytes += bytes;
        self.entries.insert(key, MeshletCacheEntry { value, bytes, used_at: AtomicU64::new(frame) });
        retired
    }

    /// Takes out the entry of `key` (title memory there no longer holds
    /// what it was decoded from).
    fn remove(&mut self, key: &MeshletKey) -> Option<T> {
        let entry = self.entries.remove(key)?;
        self.bytes -= entry.bytes;
        Some(entry.value)
    }

    fn forget(&mut self, lo: u64, hi: u64) -> Vec<T> {
        self.generation = self.generation.wrapping_add(1);
        self.entries.extract_if(|&(va, ..), _| lo <= va && va < hi)
            .map(|(_, entry)| {
                self.bytes -= entry.bytes;
                entry.value
            })
            .collect()
    }
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
    }
}

/// A bottom structure as the instances of a top level may name it ([`HwRtManager::shown`]).
#[derive(Clone)]
struct Shown {
    gpu_va: u64,
    buffer: ID3D12Resource,
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Shown {}
// SAFETY: as above.
unsafe impl Sync for Shown {}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    /// `SANITIZE_HLSL`: its root signature, `clamp_ib`, `copy_vb`.
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    /// `DECODE_HLSL` with [`card_decode`]: its root signature, `quant24`,
    /// `meshlet` (`None` without the switch, or if they could not be made).
    decode: Option<(ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState)>,
    /// `SANITIZE_HLSL`'s `decode_q24`.
    decode_q24_pso: ID3D12PipelineState,
    /// `MESHLET_HLSL`: its root signature and `decode_meshlet`.
    meshlet_root: ID3D12RootSignature,
    meshlet_pso: ID3D12PipelineState,
    /// Three NaN vertices (at 0) and a NaN box (at 64): what a geometry that
    /// cannot be given is built from, inactive, in its place.
    inactive: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Monotonically incremented whenever a BLAS `console_va -> host_va`
    /// mapping is inserted, replaced with a new GPU VA, copied, or evicted.
    as_map_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    /// Per console address, the bottom structure whose build or copy lies in lists submitted so
    /// far: what a top level's instances are given. `as_map` is written as lists are recorded,
    /// up to a frame ahead of the submitting thread, and a top level's table is filled as its
    /// list is submitted: filled from `as_map` it named structures the card had not built yet,
    /// whose memory rays then walked (a lost card with no list of ours stopped; RTX 4080, 30 Nov 2026).
    /// Lock order: after `as_map`.
    shown: RwLock<HashMap<u64, Shown>>,
    /// Cache of decoded title meshlet index buffers, bounded in committed upload bytes.
    /// Skinned dynamic BLAS updates reuse the same meshlet IB every frame; the
    /// title's memory there is not immutable ([`meshlet_check`]).
    decoded_ibs: RwLock<MeshletCache<Arc<DecodedIb>>>,
    /// Cache of scanned `max_idx` for standard (non-meshlet) index buffers so
    /// per-frame dynamic BLAS updates skip `VirtualQuery` + linear CPU scans.
    /// Only a hint for widening `VertexCount`: every build's indices are
    /// clamped on the card against the count given (`clamp_ib`).
    validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    /// The transforms of deferred BLAS requests, copied on the card as they
    /// are deferred ([`Self::copy_transforms`]): a ring of [`TX_SLOTS`]
    /// 48-byte slots in the card's memory, made on first use, and the next
    /// slot. A slot is written again only after [`TX_SLOTS`] more deferrals.
    tx_ring: Mutex<Option<(ID3D12Resource, u64)>>,
    tx_next: AtomicU64,
    pool: Mutex<ScratchPool>,
    /// BLAS requests past the frame's budget (#3706). Lock order:
    /// `blas_table`, this, `as_map`.
    queue: Mutex<BlasQueue>,
    /// The BLAS budget's LRU (#3706). Lock order: `blas_table`, `queue`,
    /// this, `as_map`.
    lru: Mutex<BlasLru>,
    /// Readback buffers for the TLASes' marks ([`Feedback`]).
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    /// The BLAS budget in bytes and the frame it was looked at.
    blas_budget: Mutex<(u64, u64)>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
// 0: blas_builds, 1: blas_refits, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs,
// 9: decoded_meshlet_ibs, 10: blas_update_fallbacks, 11: blas_waves,
// 12: blas_prep_us, 13: tlas_prep_us,
// (ours) 14: bytes of host structures alive, 15: bytes decoded (quant24
// vertices, meshlet indices)

/// What the builds were given since the start (#3706): 0 index buffers
/// clamped on the card, 1 vertex buffers sanitised on the card, 2 geometries
/// given inactive in their place, 3 geometries whose `VertexCount` stays
/// below an index the CPU saw (those triangles degenerate), 4 pieces of
/// scratch/instance/copy memory made, 5 their bytes.
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Compute programs with traversal loops, as their translations come (from
/// the translator or the shader cache): all lifted, some, none.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Their dispatches since the last report line: all lifted, some, none.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// 0: every loop lifted, 1: some, 2: none; `None` without loops.
fn lift_class(q: &victory_shader::emit::RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found { 0 } else if lifted > 0 { 1 } else { 2 })
}

/// A compute program's translation is there (`crate::pipeline`): one line
/// for one with traversal loops, how many of them run on the card's ray
/// tracing hardware and why the first that does not.
pub(crate) fn note_program(container: &[u8], q: &victory_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        program = format_args!("{:08x}", victory_shader::emit::program_key(container)),
        "ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// A dispatch of a compute program ([`note_program`]).
pub(crate) fn note_dispatch(q: &victory_shader::emit::RayQueries) {
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// The lines of the log every five seconds, over `frames` frames.
pub(crate) fn report_line(frames: f64) {
    if !requested() {
        return;
    }
    crate::rtsources::line(frames);
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [dw, dp, dn] = DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "ray queries: lifted shaders {whole}, partly {partly}, fell back {none} (software); per frame \
         {dw:.1} dispatches all lifted, {dp:.1} partly, {dn:.1} none"
    );
    let [freed, walks] = FREED_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!("hardware RT, unmapped title memory forgotten per frame: {freed:.1} ranges (joined) in {walks:.1} walks");
    let [known, unreadable, asked] = READABLE_HITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    let blocks = READABLE.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        "hardware RT, title memory's readability per frame: {known:.1} looks answered all readable by the ranges known, {unreadable:.1} readable up to a known end, {asked:.1} asked of Windows; {blocks} ranges known (VICTORY_HWRT_READABLE_CACHE)"
    );
    if freeze_on() {
        tracing::info!(left_out = FROZEN.load(Ordering::Relaxed), "VICTORY_HWRT_FREEZE: BLAS requests left out so far (each BLAS keeps its first build)");
    }
    let Some(mgr) = manager() else {
        tracing::info!("hardware RT: no DXR 1.1 manager (the card lacks tier 1.1, or it failed to start)");
        return;
    };
    let (blas, tlas) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        map.values().fold((0u32, 0u32), |(b, t), e| if e.kind == AsKind::Blas { (b + 1, t) } else { (b, t + 1) })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT: BLAS live {blas} (built {}, refit {}, refit->rebuild {}, rehydrated {}), TLAS live {tlas} \
         (builds {}), TLAS asked {} found / {} misses (console TLAS with no host one), copies {}, evicted {}, \
         quant24 VB {} / meshlet IB {} decoded ({} MB), BLAS prep {} ms, TLAS prep {} ms, AS memory {} MB",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        s(8),
        s(9),
        s(15) >> 20,
        s(12) / 1000,
        s(13) / 1000,
        s(14) >> 20,
    );
    let z = |i: usize| SANITY[i].load(Ordering::Relaxed);
    let spare = mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    tracing::info!(
        "hardware RT inputs: index buffers clamped on the card {}, vertex buffers sanitised {}, geometries \
         given inactive in their place {}, with indices past their vertex count {}; build memory pieces made {} \
         ({} MB), spare {} MB",
        z(0),
        z(1),
        z(2),
        z(3),
        z(4),
        z(5) >> 20,
        spare >> 20,
    );
    if no_cpu_inputs() != 0 {
        let c = |i: usize| CPU_INPUTS[i].load(Ordering::Relaxed);
        tracing::info!(
            "hardware RT inputs read by the CPU, geometries left out (VICTORY_HWRT_NO_CPU_INPUTS): quant24 {}, \
             meshlet {}, transform {}",
            c(0),
            c(1),
            c(2),
        );
    }
    if card_decode() {
        let c = |i: usize| CARD_DECODED[i].load(Ordering::Relaxed);
        tracing::info!(
            "hardware RT inputs decoded on the card (VICTORY_HWRT_CARD_DECODE): quant24 {}, meshlet {}, transforms {}; \
             decoded by the CPU all the same (no copy or not aligned): quant24 {}, meshlet {}; passes made {}",
            c(0),
            c(1),
            c(2),
            c(3),
            c(4),
            mgr.decode.is_some(),
        );
    }
    let (meshlets, meshlet_bytes) = {
        let cache = mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
        (cache.entries.len(), cache.bytes)
    };
    tracing::info!(
        "hardware RT meshlet index cache: {meshlets} buffers, {} MB kept of {} MB",
        meshlet_bytes >> 20,
        MESHLET_CACHE_BYTES >> 20,
    );
    let waiting = mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len();
    // The card's count of instances masked for a BLAS not built yet, as of
    // its last copy back (every TLAS build).
    let masked_total = {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer.
        pool.stats_rb.as_ref().map_or(0, |&(_, ptr)| u64::from(unsafe { ptr.add(4).read_volatile() }))
    };
    let masked = masked_total.saturating_sub(BUDGET[9].swap(masked_total, Ordering::Relaxed));
    let b = |i: usize| BUDGET[i].load(Ordering::Relaxed);
    let most = |i: usize| BUDGET[i].swap(0, Ordering::Relaxed);
    tracing::info!(
        "hardware RT budget (per frame {BUILDS_PER_FRAME} builds+rehydrates / {} MB inputs, {REFITS_PER_FRAME} refits): \
         deferred builds {}, rehydrates {}, refits {}; per frame at most {} given, {} deferred; at most {} waiting, \
         {waiting} now; frames with a backlog {}; chunks {}; past the budget (postbuild/copy) {}; instances masked \
         for a BLAS not built yet {masked}",
        BUILD_BYTES_PER_FRAME >> 20,
        b(0),
        b(1),
        b(2),
        most(6),
        most(7),
        most(8),
        b(3),
        b(4),
        b(5),
    );
    let r = |i: usize| CPU_READS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT CPU reads of title memory, so far: readable checks {} ({} VirtualQuery); transforms of \
         deferred requests copied on the card {} (no copy to take one from {}); index buffers scanned {} ({} MB), \
         vertex count widened {}, from the cache {}",
        r(0),
        r(1),
        r(2),
        r(7),
        r(3),
        r(4) >> 20,
        r(5),
        r(6),
    );
    #[cfg(windows)]
    tracing::info!(
        "address window walks, so far: {} VirtualQuery; walks started above the floor {}, of them walked again          from it {}",
        crate::window::WALK_QUERIES.load(Ordering::Relaxed),
        crate::window::FREE_FROM_SKIPS.load(Ordering::Relaxed),
        crate::window::FREE_FROM_MISSES.load(Ordering::Relaxed),
    );
    // The BLAS budget (#3706): live in the lookup table (each structure
    // once), pinned (out of it, still held by a TLAS or a list in flight),
    // freed only past the last fence that could see them.
    let (live_n, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        map.values()
            .filter(|e| e.kind == AsKind::Blas && seen.insert(Arc::as_ptr(e) as usize))
            .fold((0u64, 0u64), |(n, b), e| (n + 1, b + e.size))
    };
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    let (evicted_now, kept) = {
        let lru = mgr.lru.lock().unwrap_or_else(|e| e.into_inner());
        (lru.evicted.len(), lru.recipes.len())
    };
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT BLAS memory: budget {} MB, live {} MB ({live_n} BLAS), pinned {} MB; evicted {} ({} MB), {evicted_now}          evicted now, named again {}, rebuilt after eviction {}; bytes freed past their fence {} MB (of them evicted {} MB);          requests kept {kept}; TLAS marks read {}, lost {}",
        l(4) >> 20,
        live_bytes >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        l(0),
        l(1) >> 20,
        l(3),
        l(2),
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        LEDGER.freed_evicted.load(Ordering::Relaxed) >> 20,
        l(5),
        l(6),
    );
}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

/// Names one of our structures or their scratch, so that a device-removed
/// page fault (`crate::host::log_removal_context`) says it was inside one.
/// Only with the faulting address kept ([`crate::host::dred_kept`]).
fn name(buffer: &ID3D12Resource, text: impl FnOnce() -> String) {
    if crate::host::dred_kept().0 {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { buffer.SetName(&windows::core::HSTRING::from(text())) };
    }
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let clamp_code = crate::host::compile(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        let q24_code = crate::host::compile(SANITIZE_HLSL, s!("decode_q24"), s!("cs_5_1"))?;
        let meshlet_code = crate::host::compile(MESHLET_HLSL, s!("decode_meshlet"), s!("cs_5_1"))?;
        // SAFETY: a compiled shader carrying its root signature.
        let (meshlet_root, meshlet_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &meshlet_code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: meshlet_code.as_ptr().cast(),
                    BytecodeLength: meshlet_code.len(),
                },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: compiled shaders carrying the same root signature.
        let (sanitize_root, clamp_ib_pso, copy_vb_pso, decode_q24_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
            let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let clamp = pso(&clamp_code)?;
            let copy = pso(&copy_code)?;
            let q24 = pso(&q24_code)?;
            (root, clamp, copy, q24)
        };
        let decode = if card_decode() {
            let made = (|| -> windows::core::Result<_> {
                let q24_code = crate::host::compile(DECODE_HLSL, s!("quant24"), s!("cs_5_1"))?;
                let mib_code = crate::host::compile(DECODE_HLSL, s!("meshlet"), s!("cs_5_1"))?;
                // SAFETY: compiled shaders carrying the same root signature.
                unsafe {
                    let root: ID3D12RootSignature = device.CreateRootSignature(0, &q24_code)?;
                    let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            pRootSignature: std::mem::transmute_copy(&root),
                            CS: D3D12_SHADER_BYTECODE {
                                pShaderBytecode: code.as_ptr().cast(),
                                BytecodeLength: code.len(),
                            },
                            ..Default::default()
                        })
                    };
                    let q24 = pso(&q24_code)?;
                    let mib = pso(&mib_code)?;
                    Ok((root, q24, mib))
                }
            })();
            match made {
                Ok(made) => {
                    tracing::info!("VICTORY_HWRT_CARD_DECODE=1: quant24 vertices, meshlet indices and unaligned transforms decoded on the card");
                    Some(made)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "VICTORY_HWRT_CARD_DECODE=1: the decode passes could not be made; the CPU decodes as before");
                    None
                }
            }
        } else {
            None
        };
        let inactive = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain upload buffer creation, filled once through a map.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )?;
                let buffer = res.ok_or_else(windows::core::Error::empty)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                // NaN everywhere: nine vertex components, then the box.
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(NAN_BITS);
                buffer.Unmap(0, None);
                buffer
            }
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            decode,
            decode_q24_pso,
            meshlet_root,
            meshlet_pso,
            inactive,
            leases: Mutex::new(LeasePool::new()),
            empty_tlas,
            as_map: RwLock::new(HashMap::new()),
            as_map_version: AtomicU64::new(1),
            shown: RwLock::new(HashMap::new()),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(MeshletCache::new(MESHLET_CACHE_BYTES)),
            validated_ibs: RwLock::new(HashMap::new()),
            tx_ring: Mutex::new(None),
            tx_next: AtomicU64::new(0),
            pool: Mutex::new(ScratchPool {
                postbuild,
                stats,
                stats_rb,
            }),
            queue: Mutex::new(BlasQueue { budget: Budget::new(CAPS), waiting: Backlog::new() }),
            lru: Mutex::new(BlasLru::new(BLAS_KEEP_FRAMES)),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((BLAS_BUDGET_LEAST, u64::MAX)),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        name(&buffer, || "hwrt empty TLAS".to_owned());
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
            refs: Mutex::new(None),
            memory: None,
        }))
    }

    /// A piece of card memory of at least `bytes` (unordered access, as a
    /// build's scratch and the instance remap's output need) that only
    /// `list` uses until it is reset after its last execution
    /// ([`LeasePool`]): its buffer and its GPU address.
    fn lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let spare = self.leases.lock().unwrap_or_else(|e| e.into_inner()).take_told(bucket);
        let buffer = match spare {
            Some((buffer, low)) => {
                if low {
                    crate::cardpool::set_priority(&self.device, &buffer, D3D12_RESIDENCY_PRIORITY_HIGH);
                }
                buffer
            }
            None => {
                let made = create_default_buffer(
                    &self.device,
                    bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(bucket, Ordering::Relaxed);
                name(&made, || format!("hwrt scratch/work lease {bucket} bytes"));
                made
            }
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        list.hold(Box::new(Lease { buffer: Some(buffer.clone()), bucket }));
        Some((buffer, gpu_va))
    }

    /// A readback buffer of at least `bytes` (copy destination) for one
    /// [`Feedback`], which gives it back: its buffer and size.
    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if let Some(buffer) = self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((buffer, bucket));
        }
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bucket,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
        }
        .ok()?;
        res.map(|r| (r, bucket))
    }

    /// The BLAS budget (#3706): [`blas_budget`] of the card's local budget,
    /// looked at every [`BUDGET_LOOK_FRAMES`] frames.
    fn blas_budget_now(&self, frame: u64) -> u64 {
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        let pressure = under_pressure();
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= if pressure { PRESSED_LOOK_FRAMES } else { BUDGET_LOOK_FRAMES } {
            if let Some([local, used, ..]) = host().and_then(|h| h.video_memory()) {
                b.0 = if pressure && b.1 != u64::MAX {
                    let pressed = used > local / 100 * PRESSED_FROM;
                    if PRESSED.swap(pressed, Ordering::Relaxed) != pressed {
                        tracing::info!(
                            pressed,
                            used_mb = used >> 20,
                            budget_mb = local >> 20,
                            blas_budget_mb = b.0 >> 20,
                            "hardware RT: the card at its budget or with room again (VICTORY_HWRT_UNDER_PRESSURE)"
                        );
                    }
                    pressed_budget(b.0, blas_budget(local), LEDGER.alive.load(Ordering::Relaxed), local, used)
                } else {
                    blas_budget(local)
                };
            }
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    /// Whether this TLAS build's marks are copied back and read
    /// ([`marks_gated`]): always, unless the switch is on.
    fn marks_read_now(&self, frame: u64) -> bool {
        if !marks_gated() {
            return true;
        }
        let budget = self.blas_budget_now(frame);
        let read = LEDGER.alive.load(Ordering::Relaxed) >= budget / 4 * 3 || {
            let lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            !lru.evicted.is_empty() || !lru.wanted.is_empty() || !lru.rebuilding.is_empty()
        };
        if read {
            let _ = MARKS_SINCE.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed);
        } else {
            MARKS_SINCE.store(u64::MAX, Ordering::Relaxed);
        }
        read
    }

    /// Past the BLAS budget, the least recently named BLASes go from the
    /// lookup table, down to [`BLAS_EVICT_DOWN_TO`] percent of it (#3706).
    /// Their memory stays while a TLAS or a list in flight holds it
    /// ([`BlasMemory`]); named again, they are built again (`blas_work`).
    /// Never one waiting, nor one without a request to build it from.
    fn evict_over_budget(&self, frame: u64, waiting: &std::collections::HashSet<u64>) {
        if no_evict() {
            return;
        }
        let budget = self.blas_budget_now(frame);
        // Every BLAS of the table is counted in the ledger while its memory
        // lives (and those evicted but still held are too): at or under the
        // budget there, the table's own sum is as well, without walking it.
        if LEDGER.alive.load(Ordering::Relaxed) <= budget {
            return;
        }
        if marks_gated() {
            let since = MARKS_SINCE.load(Ordering::Relaxed);
            if since == u64::MAX || frame < since.saturating_add(BLAS_KEEP_FRAMES) {
                return;
            }
        }
        let live: Vec<LiveBlas> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, LiveBlas> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| LiveBlas { keys: Vec::new(), bytes: entry.size })
                    .keys
                    .push(key);
            }
            by_buffer.into_values().collect()
        };
        let total: u64 = live.iter().map(|b| b.bytes).sum();
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
        let victims = lru.victims(frame, &live, excess, BLAS_EVICT_PER_FRAME, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        let mut victim_keys = Vec::new();
        for i in victims {
            let b = &live[i];
            victim_keys.extend(b.keys.iter().copied());
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.size;
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        drop(map);
        let keys: std::collections::HashSet<u64> = victim_keys.into_iter().collect();
        self.hide(|k| keys.contains(&k));
        drop(lru);
        self.as_map_version.fetch_add(1, Ordering::Release);
        // (Dropped out of the locks: each structure retires past the fences.)
        drop(gone);
    }

    /// `bytes` of [`Work`] (16-byte aligned): a new piece when the one being
    /// filled is full. Its GPU address.
    fn work(&self, list: &HostList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used + bytes <= *cap
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va) = self.lease(list, size)?;
        work.piece = Some((buffer.clone(), va, LeasePool::<ID3D12Resource>::bucket(size)));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }
    /// One of `SANITIZE_HLSL`'s copies: `count` threads from `src` (any
    /// 4-byte aligned card address) to `dst` (16-byte aligned).
    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        pso: &ID3D12PipelineState,
        (src_buffer, src): (Option<&ID3D12Resource>, u64),
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
    ) {
        let params: [u32; 4] = [count, limit, (src & 15) as u32, mode];
        // A root view of the source: promoted to a read state, unless a
        // write of ours as a copy destination left it there
        // ([`Self::emit_postbuild`]).
        if let Some(b) = src_buffer {
            list.read_by_us(b);
        }
        // SAFETY: open list; the source is a shadow kept on the list, the
        // destination a lease it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            list4.SetComputeRootSignature(&self.sanitize_root);
            list4.SetPipelineState(pso);
            list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    /// One of `DECODE_HLSL`'s passes ([`card_decode`]): `count` threads from
    /// `src` (a 4-byte aligned card address) to `dst` (16-byte aligned);
    /// `rest` the constants after `count` but `src_bias`.
    #[allow(clippy::too_many_arguments)]
    fn decode(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        root: &ID3D12RootSignature,
        pso: &ID3D12PipelineState,
        (src_buffer, src): (Option<&ID3D12Resource>, u64),
        dst: u64,
        count: u32,
        rest: [u32; 6],
    ) {
        let params: [u32; 8] = [count, rest[0], (src & 15) as u32, rest[1], rest[2], rest[3], rest[4], rest[5]];
        // A root view of the source: promoted to a read state, as the
        // sanitising copies' ([`Self::sanitize`]).
        if let Some(b) = src_buffer {
            list.read_by_us(b);
        }
        // SAFETY: open list; the source is a shadow kept on the list, the
        // destination a lease it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            list4.SetComputeRootSignature(root);
            list4.SetPipelineState(pso);
            list4.SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    /// [`card_decode`]: the title's quant24 vertex buffer at `vb_va`
    /// ([`decode_title_quant24_vb`]) decoded on the card from its copy into a
    /// piece of `work` (float3, stride 12): its address, `None` where the CPU
    /// decodes it.
    #[allow(clippy::too_many_arguments)]
    fn quant24_on_card(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        vb_va: u64,
        vcount: u32,
        stride: u64,
        work: &mut Work,
    ) -> Option<u64> {
        let (root, pso, _) = self.decode.as_ref()?;
        let stride = (stride & 0x7FFF).max(8);
        if vb_va < 0x20 || vcount == 0 || vcount > SANITIZE_MOST || !stride.is_multiple_of(4) {
            CARD_DECODED[3].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let at = vb_va - 0x20;
        let bytes = u64::from(vcount - 1).checked_mul(stride)?.checked_add(0x28)?;
        let found = crate::shadow::find(at, bytes).map(|sh| (sh.gpu(at), sh));
        let Some((src, sh)) = found.filter(|(src, _)| *src != 0 && src.is_multiple_of(4) && (src & 15) + bytes <= u64::from(u32::MAX)) else {
            CARD_DECODED[3].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        sh.refresh_rt(list, at, bytes);
        list.keep(&sh.buffer);
        let dst = self.work(list, work, u64::from(vcount) * 12)?;
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("hardware RT: quant24 decode on the card, {vcount} vertices"));
        self.decode(list, list4, root, pso, (Some(&sh.buffer), src), dst, vcount, [stride as u32, 0, 0, 0, 0, 0]);
        CARD_DECODED[0].fetch_add(1, Ordering::Relaxed);
        Some(dst)
    }

    /// [`card_decode`]: the title's meshlet index buffer at `ib_va`
    /// ([`decode_title_meshlet_ib`]) decoded on the card from its copy into a
    /// piece of `work` (32-bit indices): its address, the indices, and the
    /// stamp of its bytes up to the vertex indices with [`meshlet_check`] (0
    /// without); `None` where the CPU decodes it. The CPU reads the header
    /// and the meshlet records, to size what the pass may read.
    #[allow(clippy::too_many_arguments)]
    fn meshlet_on_card(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
        work: &mut Work,
    ) -> Option<(u64, u32, u64)> {
        let (root, _, pso) = self.decode.as_ref()?;
        let fallback = || {
            CARD_DECODED[4].fetch_add(1, Ordering::Relaxed);
            None
        };
        if vertex_count == 0 {
            return fallback();
        }
        let Some(l) = meshlet_layout(ib_va, icount) else { return fallback() };
        if l.tris > SANITIZE_MOST {
            return fallback();
        }
        // The vertex indices a triangle can name: up to the highest base of
        // a meshlet and 127 past it.
        let mut top = 0u64;
        for m in 0..u64::from(l.num_meshlets) {
            // SAFETY: the meshlet records lie in `[12, packed_tris_off)`,
            // readable (`meshlet_layout`).
            let (m0, m1) = unsafe {
                let mp = (l.ib + 12 + m * 16) as *const u32;
                (mp.read_unaligned(), mp.add(1).read_unaligned())
            };
            top = top.max(u64::from(((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF)) + 0x80);
        }
        let vi_count = top.min(l.max_vi_u16s);
        let bytes = l.vertex_indices_off + vi_count * 2;
        let found = crate::shadow::find(l.ib, bytes).map(|sh| (sh.gpu(l.ib), sh));
        let Some((src, sh)) = found.filter(|(src, _)| *src != 0 && src.is_multiple_of(4) && (src & 15) + bytes <= u64::from(u32::MAX)) else {
            return fallback();
        };
        sh.refresh_rt(list, l.ib, bytes);
        list.keep(&sh.buffer);
        let content = if meshlet_check() { meshlet_stamp(l.ib, l.vertex_indices_off).unwrap_or(0) } else { 0 };
        let dst = self.work(list, work, u64::from(l.tris) * 12)?;
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("hardware RT: meshlet decode on the card, {} triangles", l.tris));
        let rest = [
            vertex_count,
            u32::from(flip_winding),
            l.num_meshlets,
            l.packed_tris_off as u32,
            l.vertex_indices_off as u32,
            vi_count as u32,
        ];
        self.decode(list, list4, root, pso, (Some(&sh.buffer), src), dst, l.tris, rest);
        CARD_DECODED[1].fetch_add(1, Ordering::Relaxed);
        Some((dst, l.tris * 3, content))
    }

    /// The title's quantised vertices at `vb` decoded on the card into a
    /// piece of `work` (`decode_q24`), read from where they are
    /// ([`inputs::resolve`]); `None` with `VICTORY_HWRT_GPU_DECODE=0` or if
    /// they cannot be (decoded on the CPU then, as before).
    #[allow(clippy::too_many_arguments)]
    fn gpu_q24(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        work: &mut Work,
        vb: u64,
        vcount: u32,
        stride: u64,
    ) -> Option<u64> {
        if vcount == 0 || vcount > SANITIZE_MOST {
            return None;
        }
        let stride = (stride & 0x7FFF).max(8);
        let from = vb.checked_sub(0x20)?;
        if !from.is_multiple_of(4) || !stride.is_multiple_of(4) || stride > u64::from(u32::MAX) {
            return None;
        }
        let len = 0x20 + u64::from(vcount - 1).checked_mul(stride)?.checked_add(8)?;
        if !gpu_decode() && !inputs::card_written(from, len) {
            return None;
        }
        let (src, src_buf) = inputs::resolve(list, crate::rtsources::VERTICES, from, len)?;
        if !src.is_multiple_of(4) {
            return None;
        }
        let dst = self.work(list, work, u64::from(vcount) * 12)?;
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("hardware RT: quant24 decode, {vcount} vertices"));
        self.sanitize(list, list4, &self.decode_q24_pso, (src_buf.as_ref(), src), dst, vcount, stride as u32, 0);
        *bound = true;
        STATS[8].fetch_add(1, Ordering::Relaxed);
        Some(dst)
    }

    /// The title's meshlet indices at `ib_va` decoded on the card into a
    /// piece of `work` (`decode_meshlet`), as 32-bit indices: the piece's
    /// address and the index count. The CPU reads the header's first 8 bytes
    /// only (the counts, for the length read). `None` with
    /// `VICTORY_HWRT_GPU_DECODE=0` or if they cannot be.
    #[allow(clippy::too_many_arguments)]
    fn gpu_meshlet(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        work: &mut Work,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let ib = ib_va & !3;
        let wanted = icount / 3;
        // Asked first, before any read of title memory: with the decode on
        // the CPU (the default), only meshlet indices shaders write are
        // decoded here, and the header's read (a `VirtualQuery` too) is not
        // paid for the others (2026-12-03: ~900 a frame, every meshlet
        // geometry of every build, with it asked after).
        if ib == 0 || wanted == 0 || vertex_count == 0 || !gpu_decode() && !inputs::card_written(ib, 12) {
            return None;
        }
        if !title_readable(ib, 8) {
            return None;
        }
        crate::rtsources::cpu(crate::rtsources::CPU_MESHLET, ib, 8);
        // SAFETY: `title_readable(ib, 8)` verified.
        let (w0, w1) = unsafe {
            let p = ib as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let num_meshlets = w0 & 0x1_FFFF;
        let tris = wanted.min(w1);
        if num_meshlets == 0 || tris == 0 || tris > SANITIZE_MOST {
            return None;
        }
        let packed_off = 12 + u64::from(num_meshlets) * 16;
        let vi_off = packed_off + u64::from(w1) * 4;
        // A meshlet's vertices are those its triangles name, so all of them
        // number at most three a triangle; and a triangle reaches no further
        // than `base_vi` (17 bits) and a 7-bit local index.
        let vi_count = (u64::from(w1) * 3).min(0x1_FFFF + 0x7F + 1);
        let len = vi_off + vi_count * 2;
        if len > u64::from(u32::MAX) {
            return None;
        }
        let (src, src_buf) = inputs::resolve(list, crate::rtsources::INDICES, ib, len)?;
        if !src.is_multiple_of(4) {
            return None;
        }
        let dst = self.work(list, work, u64::from(tris) * 12)?;
        let params: [u32; 8] =
            [tris, vertex_count, (src & 15) as u32, u32::from(flip_winding), num_meshlets, packed_off as u32, vi_off as u32, vi_count as u32];
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("hardware RT: meshlet decode, {tris} triangles"));
        if let Some(b) = &src_buf {
            list.read_by_us(b);
        }
        // SAFETY: open list; the source is kept on the list by `resolve`, the
        // destination a lease it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            list4.SetComputeRootSignature(&self.meshlet_root);
            list4.SetPipelineState(&self.meshlet_pso);
            list4.SetComputeRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(tris.div_ceil(64), 1, 1);
        }
        *bound = true;
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some((dst, tris * 3))
    }

    /// A geometry that cannot be given, inactive in its place (NaN vertices
    /// or box), so the geometries after it keep their `GeometryIndex`.
    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at, StrideInBytes: 12 },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at + 64, StrideInBytes: 24 },
                    },
                },
            }
        }
    }

    /// Allocates or reuses a `HostAs` buffer for `console_va`.
    /// Never overwrites a buffer shared with a compacted/cloned copy
    /// (`Arc::strong_count > 1`).
    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        force_new: bool,
    ) -> Option<Arc<HostAs>> {
        let need = size.max(256).next_multiple_of(256);
        if !force_new {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update
                        && existing.base_flags == base_flags
                        && existing.update_scratch == update_scratch
                        && existing.num_descs == num_descs
                        && existing.geom_keys == geom_keys))
                && Arc::strong_count(existing) == 1
            {
                return Some(existing.clone());
            }
        }
        // Round TLAS capacity up to a power of two so per-frame instance count
        // fluctuations reuse the same VRAM buffer and host GPU VA in place.
        let alloc_size = if kind == AsKind::Tlas {
            // (4 MB, some 20,000 instances: one that grows takes a new buffer, and lists in flight
            // may read the slot that names it by then, before it is built.)
            need.next_power_of_two().max(4 << 20)
        } else {
            need
        };
        let buffer = create_default_buffer(
            &self.device,
            alloc_size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        name(&buffer, || format!("hwrt {kind:?} for console {console_va:#x}"));
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        STATS[14].fetch_add(alloc_size, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            refs: Mutex::new(None),
            memory: (kind == AsKind::Blas).then(|| Arc::new(BlasMemory::new(alloc_size, &LEDGER))),
        });
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            map.insert(console_va, entry.clone());
        }
        EVENTS[usize::from(kind == AsKind::Blas)].fetch_add(1, Ordering::Relaxed);
        if kind == AsKind::Blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        } else {
            crate::descriptor::refresh_tlas_views(console_va, entry.gpu_va, &entry.buffer);
        }
        Some(entry)
    }

    /// Populates `dst_ptr` (write-combined `UPLOAD` buffer of `cap` `[u64; 2]`
    /// slots) with a linear-probing `console_blas_va -> host_blas_va` hash
    /// table. Rebuilds the table in cached CPU RAM only when `as_map_version`
    /// changes, then issues one sequential write-only `memcpy` into WC memory.
    /// The BLASes the table names ([`BlasRefs`]).
    fn fill_blas_table(&self, cap: u32, dst_ptr: *mut [u64; 2]) -> Arc<BlasRefs> {
        if crate::rtcard::stale::on() {
            self.stale_table();
        }
        let ver = self.as_map_version.load(Ordering::Acquire);
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        if cached.version != ver
            || cached.cap != cap
            || cached.entries.len() != cap as usize
            || cached.refs.is_none()
        {
            // Those waiting for their build, and those evicted (#3706):
            // host address 0, masked; an evicted one named is marked, and
            // built again.
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut waiting: std::collections::HashSet<u64> = queue.waiting.keys().collect();
            waiting.extend(self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
            drop(queue);
            let map = self.shown.read().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::new();
            let mut entries_of = Vec::new();
            for (&c_va, entry) in map.iter() {
                if c_va != 0 {
                    live.push((c_va, entry.gpu_va));
                    entries_of.push(entry);
                }
            }
            let (entries, named) = table_entries(cap, &live, &waiting);
            let mut held = Vec::with_capacity(named.len());
            let mut memory = Vec::with_capacity(named.len());
            for i in named {
                held.push(entries_of[i].buffer.clone());
                if let Some(m) = &entries_of[i].memory {
                    memory.push(m.clone());
                }
            }
            drop(entries_of);
            drop(map);
            let slots = entries.iter().map(|e| e[0]).collect();
            cached.entries = entries;
            cached.version = ver;
            cached.cap = cap;
            // The snapshot it replaces may still be held by TLASes: retired
            // with them.
            if let Some(old) = cached.refs.replace(Arc::new(BlasRefs { held, memory, slots })) {
                retire(old);
            }
        }
        // SAFETY: `dst_ptr` points to `cap` writable `[u64; 2]` slots from `plane_upload`.
        unsafe {
            std::ptr::copy_nonoverlapping(cached.entries.as_ptr(), dst_ptr, cap as usize);
        }
        cached.refs.clone().unwrap_or_default()
    }

    /// `VICTORY_HWRT_STALE_STATS` ([`crate::rtcard::stale`]): of the BLASes a
    /// table filled now names (shown, as submitted; not waiting nor evicted),
    /// those whose structure in `as_map` (as recorded) is another, and those
    /// not in it.
    fn stale_table(&self) {
        use crate::rtcard::stale::{AHEAD, FILLS, FILLS_REFITS, GONE, NAMED, REFITS_WAITING, add};
        let (mut masked, refits): (std::collections::HashSet<u64>, usize) = {
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            (queue.waiting.keys().collect(), queue.waiting.count(BlasJob::Refit))
        };
        // Refits deferred past `REFITS_PER_FRAME`: masked in this table
        // (`table_entries`), not given their old structure.
        add(REFITS_WAITING, refits as u64);
        add(FILLS_REFITS, u64::from(refits > 0));
        masked.extend(self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
        let shown: Vec<(u64, u64)> = {
            let shown = self.shown.read().unwrap_or_else(|e| e.into_inner());
            shown.iter().filter(|(k, _)| **k != 0 && !masked.contains(k)).map(|(&k, s)| (k, s.gpu_va)).collect()
        };
        let (mut ahead, mut gone) = (0u64, 0u64);
        {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            for &(k, gpu_va) in &shown {
                match map.get(&k) {
                    Some(e) if e.gpu_va != gpu_va => ahead += 1,
                    Some(_) => {}
                    None => gone += 1,
                }
            }
        }
        add(FILLS, 1);
        add(NAMED, shown.len() as u64);
        add(AHEAD, ahead);
        add(GONE, gone);
    }

    /// What top levels submitted from `list` on may name at these console addresses: from when
    /// `list` is submitted, behind what is recorded in it so far.
    fn show(&self, list: &HostList, items: Vec<(u64, Shown)>) {
        if items.is_empty() {
            return;
        }
        list.at_submit(move || {
            let Some(mgr) = manager() else { return };
            let mut old = Vec::new();
            let mut changed = false;
            {
                let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
                for (va, new) in &items {
                    if shown.get(va).is_some_and(|s| s.gpu_va == new.gpu_va) {
                        continue;
                    }
                    changed = true;
                    old.extend(shown.insert(*va, new.clone()));
                }
            }
            if changed {
                mgr.as_map_version.fetch_add(1, Ordering::Release);
            }
            if !old.is_empty() {
                retire(old);
            }
        });
    }

    /// From when `list` is submitted, top levels are given for `dest` what they are for `src`
    /// then.
    fn show_copy(&self, list: &HostList, dest: u64, src: u64) {
        list.at_submit(move || {
            let Some(mgr) = manager() else { return };
            let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
            let Some(new) = shown.get(&src).cloned() else { return };
            if shown.get(&dest).is_some_and(|s| s.gpu_va == new.gpu_va) {
                return;
            }
            let old = shown.insert(dest, new);
            drop(shown);
            mgr.as_map_version.fetch_add(1, Ordering::Release);
            if let Some(old) = old {
                retire(old);
            }
        });
    }

    /// No top level names these addresses any more.
    fn hide(&self, gone: impl Fn(u64) -> bool) {
        let mut shown = self.shown.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = shown.keys().copied().filter(|&k| gone(k)).collect();
        let old: Vec<Shown> = keys.iter().filter_map(|k| shown.remove(k)).collect();
        drop(shown);
        if !old.is_empty() {
            retire(old);
        }
    }

    /// Looks up or decodes a title meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    /// With [`meshlet_check`] a decode found is used only while title memory
    /// holds the bytes it came from ([`meshlet_still`]), else it is decoded
    /// again in its place. Also gives the stamp of the bytes decoded (0
    /// without the check), which a refit must find the same.
    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32, u64)> {
        use crate::rtcard::stale::{self, MIB_CHANGED, MIB_CHECK_BYTES, MIB_CHECK_US, MIB_CHECKED, MIB_TRUSTED};
        let check = meshlet_check();
        let stats = stale::on();
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        let frame = crate::frame::current();
        let (found, generation) = {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            (cache.get(&key, frame).cloned(), cache.generation)
        };
        if let Some(entry) = found {
            // Without the check nor its counts, as before: no title memory read.
            let still = if check || stats {
                let started = stats.then(std::time::Instant::now);
                let still = meshlet_still(&entry.checked_at, entry.stamp, frame, || {
                    stale::add(MIB_CHECK_BYTES, entry.source);
                    meshlet_stamp(ib_va, entry.source)
                });
                if let Some(started) = started {
                    stale::add(MIB_CHECK_US, started.elapsed().as_micros() as u64);
                }
                stale::add(
                    match still {
                        Still::Trusted => MIB_TRUSTED,
                        Still::Same => MIB_CHECKED,
                        Still::Changed => MIB_CHANGED,
                    },
                    1,
                );
                still
            } else {
                Still::Trusted
            };
            if still != Still::Changed || !check {
                list.keep(&entry.buffer);
                stale_read(stale::MIB_HIT, ib_va, meshlet_extent(ib_va));
                crate::rtsources::meshlet_hit(key.0, entry.noticed, u64::from(entry.icount) * 2);
                return Some((entry.gpu_va, entry.icount, if check { entry.stamp } else { 0 }));
            }
        }
        stale_read(stale::MIB, ib_va, meshlet_extent(ib_va));
        // The stamp before the decode: bytes the title writes meanwhile are
        // decoded again at the next look, never kept under a stamp of theirs.
        let source = meshlet_source_len(ib_va, icount)?;
        let stamp = meshlet_stamp(ib_va, source).unwrap_or(0);
        let mut bytes = Vec::new();
        let noticed = crate::rtsources::meshlet_generation(key.0);
        let (_, decoded_icount) =
            decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        crate::rtsources::cpu(crate::rtsources::CPU_MESHLET, key.0, u64::from(decoded_icount) * 2);
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
        let entry = unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            Arc::new(DecodedIb {
                buffer,
                gpu_va,
                icount: decoded_icount,
                source,
                stamp,
                checked_at: AtomicU64::new(frame),
                noticed,
            })
        };
        // A committed buffer uses a whole D3D12 placement unit even when
        // its useful data is only a few hundred bytes.
        let charge = width.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);
        let (entry, retired) = {
            let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            match cache.get(&key, frame) {
                // Another thread decoded the same bytes meanwhile.
                Some(existing) if !check || existing.stamp == stamp => (existing.clone(), vec![entry]),
                // Decoded from bytes title memory no longer holds: ours
                // takes its place.
                _ => {
                    let mut retired: Vec<_> = cache.remove(&key).into_iter().collect();
                    retired.extend(cache.insert(key, entry.clone(), charge, frame, generation));
                    (entry, retired)
                }
            }
        };
        list.keep(&entry.buffer);
        drop(retired);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some((entry.gpu_va, entry.icount, if check { entry.stamp } else { 0 }))
    }

    fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        // The wave's own scratch: no other list, nor another execution of
        // this one in flight, builds in it.
        let Some((_, scratch_base)) = self.lease(list, wave_scratch) else {
            wave.clear();
            return;
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        for r in wave.iter() {
            list.keep(&r.dest_as.buffer);
            if let Some(ref src) = r.src_as {
                list.keep(&src.buffer);
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };


            // SAFETY: open list, live resources kept on `list`, disjoint scratch slices.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        // One UAV barrier completes all concurrent BLAS builds/refits in this wave.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };
        STATS[11].fetch_add(1, Ordering::Relaxed);

        self.show(list, wave.iter().map(|r| (r.dest_va, r.dest_as.shown())).collect());
        // The answers to the title's postbuild requests, all of the wave's
        // together (one barrier in front of their copies, one behind).
        let posts: Vec<(u64, u64, &[(u64, u32)])> = wave
            .iter()
            .filter(|r| !r.postbuild.is_empty())
            .map(|r| (r.dest_as.gpu_va, r.dest_as.size, r.postbuild))
            .collect();
        self.emit_postbuild(list, list4, &posts);
        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        // The sanitised copies, written by `SANITIZE_HLSL` in unordered
        // access, are read by the builds as their inputs: readable for them
        // (the transition waits for the writes), unordered access again after.
        let touched = std::mem::take(&mut work.touched);
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, pieces the list holds.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        self.flush_blas_waves(list, list4, stage, prepared);
        let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect();
        if !to_uav.is_empty() {
            // SAFETY: as above.
            unsafe { list4.ResourceBarrier(&to_uav) };
        }
    }

    fn flush_blas_waves(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            let len = bytes.len() as u64;
            let Some(buf) = list.plane_upload(len, (0, 0), move |dst| {
                // SAFETY: `plane_upload` allocated `len` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                }
            }) else {
                prepared.clear();
                return;
            };
            list.keep(&buf);
            // SAFETY: live upload buffer kept on `list`.
            unsafe { buf.GetGPUVirtualAddress() }
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // Ensure prior skinning/compute writes to VBs/IBs and prior BLAS builds
        // are visible to this batch.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // Cap per-wave scratch at 32 MiB so huge static rehydrate bursts stay
        // VRAM-friendly while per-frame dynamic refit batches run in 1 wave.
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
            // If the title requested PERFORM_UPDATE, ensure ALLOW_UPDATE is set
            // so even a first-time fallback rebuild is refittable on subsequent frames.
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            // Attempt a spec-compliant DXR 1.1 BLAS PERFORM_UPDATE refit when
            // source exists with ALLOW_UPDATE, identical base flags, and exact
            // geometry topology parity (no PrebuildInfo COM call needed!).
            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                enum RefitPlan {
                    Ready(Arc<HostAs>, Arc<HostAs>, i32, u64),
                    AllocDest(Arc<HostAs>),
                    None,
                }
                let plan = {
                    let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(src_entry) = map.get(&pb.source_va)
                        && src_entry.kind == AsKind::Blas
                        && src_entry.allow_update
                        && src_entry.update_scratch > 0
                        && (cur_base_flags & !ALLOW_COMPACT)
                            == (src_entry.base_flags & !ALLOW_COMPACT)
                        && src_entry.geom_keys == geom_keys
                    {
                        let uf = src_entry.base_flags | PERFORM_UPDATE;
                        let us = src_entry.update_scratch;
                        if pb.dest_va == pb.source_va && Arc::strong_count(src_entry) == 1 {
                            let a = src_entry.clone();
                            RefitPlan::Ready(a.clone(), a, uf, us)
                        } else if let Some(dst_entry) = map.get(&pb.dest_va)
                            && dst_entry.kind == AsKind::Blas
                            && dst_entry.gpu_va != src_entry.gpu_va
                            && dst_entry.size >= src_entry.size
                            && dst_entry.allow_update == src_entry.allow_update
                            && dst_entry.base_flags == src_entry.base_flags
                            && dst_entry.update_scratch == src_entry.update_scratch
                            && dst_entry.geom_keys == src_entry.geom_keys
                            && Arc::strong_count(dst_entry) == 1
                        {
                            RefitPlan::Ready(src_entry.clone(), dst_entry.clone(), uf, us)
                        } else {
                            RefitPlan::AllocDest(src_entry.clone())
                        }
                    } else {
                        RefitPlan::None
                    }
                };
                match plan {
                    RefitPlan::Ready(src_as, dest_as, uf, us) => Some((src_as, dest_as, uf, us)),
                    RefitPlan::AllocDest(src_as) => self
                        .alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            src_as.geom_keys.clone(),
                            src_as.num_descs,
                            true,
                        )
                        .map(|dest_as| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        }),
                    RefitPlan::None => None,
                }
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let Some(dest_as) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                        false,
                    ) else {
                        continue;
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                dest_va: pb.dest_va,
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
    }

    /// What a BLAS request costs ([`Budget`]): a refit only when its source
    /// can be refitted.
    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update) {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    /// Takes the transform copies ([`tx_copy_on`]) of a BLAS request the
    /// budget defers, as it is deferred: in the list the title submitted it
    /// in, so the copy is title memory as the console's card would have read
    /// it. Copied on the card (`copy_vb`, four float3) from the card's copy
    /// of title memory into a slot of [`Self::tx_ring`]: no CPU read and no
    /// `VirtualQuery`, which in a loading burst cost 4-16 ms each (2,440
    /// deferred transforms read on the CPU held the list thread ~3 s, city,
    /// RTX 3080). Before, every request's transform was read on the CPU as
    /// the title recorded it, on its own thread ([`read_geometries`]).
    /// `barrier`: whether this list has had the UAV barrier that makes this
    /// frame's shader writes visible to the copies (once per call of
    /// [`Self::blas_work`]).
    fn copy_transforms(&self, list: &HostList, bound: &mut bool, barrier: &mut bool, b: &mut OwnedBuild) {
        if !tx_copy_on() {
            return;
        }
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        for g in &mut b.geometries {
            let OwnedGeometry::Triangles { transform3x4, tx_copy, .. } = g else {
                continue;
            };
            if *transform3x4 == 0 || tx_copy.is_some() {
                continue;
            }
            let Some(sh) = crate::shadow::find(*transform3x4, 48) else {
                CPU_READS[7].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            sh.refresh_rt(list, *transform3x4, 48);
            list.keep(&sh.buffer);
            let src = sh.gpu(*transform3x4);
            if src == 0 || !src.is_multiple_of(4) {
                CPU_READS[7].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let ring = {
                let mut ring = self.tx_ring.lock().unwrap_or_else(|e| e.into_inner());
                if ring.is_none() {
                    *ring = create_default_buffer(
                        &self.device,
                        TX_SLOTS * 48,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )
                    .ok()
                    .map(|r| {
                        name(&r, || "hwrt deferred transforms".to_string());
                        // SAFETY: live resource.
                        let va = unsafe { r.GetGPUVirtualAddress() };
                        (r, va)
                    });
                }
                ring.clone()
            };
            let Some((_, ring_va)) = ring else {
                CPU_READS[7].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            if !*barrier {
                let uav_barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
                // SAFETY: open list.
                unsafe { list4.ResourceBarrier(&[uav_barrier]) };
                *barrier = true;
            }
            let slot = self.tx_next.fetch_add(1, Ordering::Relaxed) % TX_SLOTS;
            let dst = ring_va + slot * 48;
            #[cfg(feature = "diagnostics")]
            list.note_op(|| "hardware RT: deferred transform copy on the card".to_string());
            self.sanitize(list, &list4, &self.copy_vb_pso, (Some(&sh.buffer), src), dst, 4, 12, 3);
            *bound = true;
            *tx_copy = Some(dst);
            CPU_READS[2].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The BLAS requests `new` (in the title's order) within the frame's
    /// budget, after those waiting from earlier frames (oldest first); the
    /// rest waits ([`Backlog`]), its instances masked in the TLAS meanwhile.
    /// A request with postbuild info is never deferred (the title reads it).
    /// Given in chunks, each behind a DRED marker naming its counts.
    fn blas_work(&self, list: &HostList, bound: &mut bool, mut new: Vec<OwnedBuild>) {
        if freeze_on() {
            // Every BLAS built once keeps its first build: a request into one
            // already there (an update or a build again) is left out.
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let before = new.len();
            new.retain(|b| {
                b.is_rehydrate
                    || !b.postbuild.is_empty()
                    || !map.get(&b.dest_va).is_some_and(|e| e.kind == AsKind::Blas)
            });
            FROZEN.fetch_add((before - new.len()) as u64, Ordering::Relaxed);
        }
        let mut go: Vec<(OwnedBuild, BlasJob, u64)> = Vec::new();
        // Requests deferred just now: their transforms are copied once the
        // queue's lock is let go ([`Self::copy_transforms`]).
        let mut tx_keys: Vec<u64> = Vec::new();
        let frame = crate::frame::current();
        let moved = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut moved = false;
            if let Some((given, deferred)) = budget.roll(frame) {
                BUDGET[6].fetch_max(u64::from(given), Ordering::Relaxed);
                BUDGET[7].fetch_max(u64::from(deferred), Ordering::Relaxed);
                if !waiting.is_empty() {
                    BUDGET[3].fetch_add(1, Ordering::Relaxed);
                }
                // Once a frame (#3706): the evicted BLASes an instance named
                // wait for their build again, behind those waiting; then,
                // past the BLAS budget, the least recently named go.
                let wanted = self.lru.lock().unwrap_or_else(|e| e.into_inner()).take_wanted();
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    moved |= waiting.push(key, recipe, job, bytes);
                }
                let held: std::collections::HashSet<u64> = waiting.keys().collect();
                self.evict_over_budget(frame, &held);
            }
            let mut taken: HashMap<u64, usize> = HashMap::new();
            // With `VICTORY_HWRT_NO_DEFER` all of it, past the budget.
            let mut open = Budget::new(Caps { builds: u32::MAX, bytes: u64::MAX, refits: u32::MAX });
            let taking = if no_defer() { &mut open } else { &mut *budget };
            for (key, b, job) in waiting.take(taking) {
                moved = true;
                taken.insert(key, go.len());
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
            }
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    lru.asked(b, frame);
                }
            }
            for b in new {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let (job, bytes) = (self.job_of(&b), input_bytes(&b));
                let key = b.dest_va;
                if let Some(&at) = taken.get(&key) {
                    // Taken from the backlog just now: the newer request
                    // in its place.
                    go[at] = (b, job, bytes);
                    continue;
                }
                if waiting.contains(key) {
                    if b.postbuild.is_empty() {
                        tx_keys.push(key);
                        waiting.push(key, b, job, bytes);
                        continue;
                    }
                    waiting.remove(key);
                    moved = true;
                }
                if !b.postbuild.is_empty() || no_defer() {
                    budget.force(job, bytes);
                    BUDGET[5].fetch_add(1, Ordering::Relaxed);
                    go.push((b, job, bytes));
                } else if budget.admit(job, bytes) {
                    go.push((b, job, bytes));
                } else {
                    let i = match job {
                        BlasJob::Build => 0,
                        BlasJob::Rehydrate => 1,
                        BlasJob::Refit => 2,
                    };
                    BUDGET[i].fetch_add(1, Ordering::Relaxed);
                    crate::rtcard::stale::add(crate::rtcard::stale::DEFERRED, 1);
                    budget.deferred += 1;
                    tx_keys.push(key);
                    moved |= waiting.push(key, b, job, bytes);
                }
            }
            BUDGET[8].fetch_max(waiting.len() as u64, Ordering::Relaxed);
            crate::rtcard::stale::most(crate::rtcard::stale::WAITING, waiting.len() as u64);
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            moved
        };
        // With the queue's lock let go: the copies take the shadows' locks
        // and record on the list, which nothing may do holding it (a game
        // stopped in the city's loading, every thread waiting, with them
        // taken inside it). A request taken or replaced meanwhile keeps
        // what it has.
        if !tx_keys.is_empty() && tx_copy_on() {
            let mut tx_barrier = false;
            for key in tx_keys {
                let Some(mut b) = self.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.get(key).cloned() else {
                    continue;
                };
                self.copy_transforms(list, bound, &mut tx_barrier, &mut b);
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(w) = q.waiting.get_mut(key)
                    && w.geometries.len() == b.geometries.len()
                {
                    for (to, from) in w.geometries.iter_mut().zip(&b.geometries) {
                        if let (
                            OwnedGeometry::Triangles { transform3x4: t, tx_copy: copy, .. },
                            OwnedGeometry::Triangles { transform3x4: f, tx_copy: Some(made), .. },
                        ) = (to, from)
                            && *t == *f
                            && copy.is_none()
                        {
                            *copy = Some(*made);
                        }
                    }
                }
            }
        }
        if moved {
            // The remap table masks those waiting, names those built.
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if go.is_empty() {
            return;
        }
        let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
        let parts = chunks(&bytes, CHUNK_BUILDS, CHUNK_BYTES);
        let count = parts.len();
        let mut go = go.into_iter();
        for (k, r) in parts.into_iter().enumerate() {
            let chunk: Vec<(OwnedBuild, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            // A marker before each chunk (diagnostics, `VICTORY_D3D12_DRED=1`):
            // a device removal among the structure builds names it (#3706).
            #[cfg(feature = "diagnostics")]
            {
                let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                let (builds, rehydrates, refits) = (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                let first = chunk.first().map_or(0, |c| c.0.dest_va);
                list.note_op(|| {
                    format!(
                        "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} \
                         refits, {mb:.1} MB inputs, first {first:#x}",
                        k + 1
                    )
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (k, count);
            let builds: Vec<OwnedBuild> = chunk.into_iter().map(|c| c.0).collect();
            self.execute_blas_batch(list, bound, &builds);
        }
    }

    /// A copy (or compaction) from `src` to `dest`: a build of `src` that
    /// waits is given now, before it; one of `dest` is dropped (the copy
    /// replaces it).
    fn copy_waiting(&self, list: &HostList, bound: &mut bool, dest: u64, src: u64) {
        let (from, dropped) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
            }
            (from, q.waiting.remove(dest).is_some())
        };
        if from.is_some() || dropped {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if let Some((b, _, _)) = from {
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: BLAS chunk for a copy: 1 waiting build {src:#x} (to {dest:#x})"));
            self.execute_blas_batch(list, bound, std::slice::from_ref(&b));
        }
    }

    /// `bound`: set when it bound a pipeline of its own (the sanitising
    /// copies; the title's is set again before its next dispatch).
    fn execute_blas_batch(&self, list: &HostList, bound: &mut bool, builds: &[OwnedBuild]) {
        let _span = crate::timeline::span("hwrt: BLAS batch");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();
        // The sanitising copies (`clamp_ib`, `copy_vb`) read the title's
        // indices and vertices with a dispatch of ours as each geometry is
        // prepared, before the barrier in `flush_blas_waves`: without one
        // here they may run beside the title's dispatches before them that
        // write those bytes (skinning), and the structure is built from
        // vertices of the frame before, or of both. The title's own barrier
        // before a build need not cover them: an enhanced barrier whose
        // `SyncAfter` is the structure build alone does not hold a compute
        // dispatch (2026-12-03, meshes jumping in the ray-traced image).
        // `VICTORY_HWRT_SANITIZE_BARRIER=0`: not (A/B with `VICTORY_AB`).
        // `VICTORY_HWRT_PRE_BARRIER=1` or `VICTORY_HWRT_CARD_DECODE=1`: this
        // barrier for every batch, BLAS builds in it or not.
        if crate::toggled!("VICTORY_HWRT_SANITIZE_BARRIER") && builds.iter().any(|b| b.dest_va != 0 && !b.is_tlas)
            || crate::asked_for!("VICTORY_HWRT_PRE_BARRIER")
            || card_decode()
        {
            // An enhanced global barrier, as the title's own barriers on this
            // list are: a legacy one among them removed the device on
            // ruubie's RTX 3080 (3 in 15 runs, 2026-12-03; none in 11
            // without it). `VICTORY_HWRT_SANITIZE_LEGACY=1`, or a list with
            // no enhanced barriers: the legacy global UAV barrier.
            let list7 = if crate::switch::on("VICTORY_HWRT_SANITIZE_LEGACY") {
                None
            } else {
                list4.cast::<ID3D12GraphicsCommandList7>().ok()
            };
            if let Some(list7) = list7 {
                let global = [D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_ALL,
                    SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                    AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                }];
                let group = [D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: global.as_ptr() },
                }];
                // SAFETY: open list; a global barrier names no resource.
                unsafe { list7.Barrier(&group) };
            } else {
                let uav_barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                };
                // SAFETY: open list; a global UAV barrier names no resource.
                unsafe { list4.ResourceBarrier(&[uav_barrier]) };
            }
        }
        let mut stage: Vec<u8> = Vec::new();
        let mut work = Work::default();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            crate::rtsources::build_call(false);
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            // Clear PERFORM_UPDATE during geometry preparation; `flush_blas_batch`
            // re-enables it only when DXR 1.1 flag/topology parity is verified.
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            // Every geometry of the title's keeps its place (`GeometryIndex`):
            // one that cannot be given is given inactive.
            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles { flags: gflags, index_buffer, .. } => {
                        match self.prepare_triangles(list, &list4, bound, b, g, &mut stage, &mut work, was_update_req) {
                            Some((desc, staged, content)) => {
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                // SAFETY: a `TRIANGLES` descriptor of ours.
                                let indexed = unsafe { desc.Anonymous.Triangles.IndexCount } != 0;
                                host_geoms.push(desc);
                                // A meshlet buffer the title wrote anew at
                                // the same address is another topology:
                                // built again, not refitted.
                                topology.push(if indexed { index_buffer ^ content } else { 0 });
                            }
                            None => {
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs { flags: gflags, count, start_address, stride } => {
                        let desc = self
                            .prepare_aabbs(list, gflags, count, start_address, stride)
                            .unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
                }
            }
        }
        self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// A procedural geometry as the build is given it, `None` if it cannot be.
    fn prepare_aabbs(
        &self,
        list: &HostList,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        if start_address == 0 || count == 0 || stride < 24 {
            return None;
        }
        let bytes = count.saturating_mul(stride);
        let (host_aabb, aabb_buf) = inputs::resolve(list, crate::rtsources::BOXES, start_address, bytes)?;
        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
            return None;
        }
        if let Some(b) = &aabb_buf {
            list.read_by_us(b);
        }
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    /// A triangle geometry as the build is given it, and which of its
    /// addresses are offsets into `stage` (bits: 1 vertices, 2 indices, 4
    /// transform); `None` if it cannot be given. Indices are in range of the
    /// vertex count given and positions sane whatever the title's buffers
    /// hold: decoded on the CPU with [`sane_triangle`] / [`sane_position`],
    /// else copied on the card (`clamp_ib`, `copy_vb`) at every build and
    /// refit.
    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        was_update_req: bool,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8, u64)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
            tx_copy,
            asked,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        // Of a meshlet index buffer, the stamp of the bytes decoded
        // ([`meshlet_check`]; 0 otherwise): part of the topology a refit
        // must find the same ([`GeomKey`]).
        let mut content = 0u64;
        // Bit 15 of StrideInBytes is title's winding-flip flag
        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;

        // Where the vertices come from: decoded into `stage` (sane already),
        // or the title's buffer on the card.
        // The host copy the vertices are read from by address, if any.
        let mut vb_buffer: Option<ID3D12Resource> = None;
        // Decoded on the card from the copy ([`card_decode`]): sane already,
        // and as fixed in count as one decoded into `stage`.
        let q24_card = (vertex_format == TITLE_QUANT24_VFMT && card_decode())
            .then(|| self.quant24_on_card(list, list4, vertex_buffer, vertex_count, actual_stride, work))
            .flatten();
        let (mut vfmt, mut host_vb, mut vstride, vb_staged) = if let Some(dst) = q24_card {
            *bound = true;
            (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12u64, true)
        } else if vertex_format == TITLE_QUANT24_VFMT
            && let Some(dst) = self.gpu_q24(list, list4, bound, work, vertex_buffer, vertex_count, actual_stride)
        {
            // Decoded on the card from where the bytes are (`decode_q24`),
            // sane already.
            (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12u64, true)
        } else if vertex_format == TITLE_QUANT24_VFMT {
            if leave_out_cpu(CPU_Q24) {
                return None;
            }
            let Some((vb_off, bias, scale, swizzle, first_pos)) =
                decode_title_quant24_vb(vertex_buffer, vertex_count, actual_stride, stage)
            else {
                static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        vb = format_args!("{vertex_buffer:#x}"),
                        vertex_count,
                        actual_stride,
                        "hwrt: failed to decode the title's quant24 VB; geometry given inactive"
                    );
                }
                return None;
            };
            STATS[15].fetch_add(u64::from(vertex_count) * 12, Ordering::Relaxed);
            stale_read(
                crate::rtcard::stale::Q24,
                vertex_buffer,
                u64::from(vertex_count.saturating_sub(1)) * actual_stride.max(8) + 8,
            );
            crate::rtsources::cpu(
                crate::rtsources::CPU_QUANT24,
                vertex_buffer - 0x20,
                0x20 + u64::from(vertex_count) * actual_stride.max(8),
            );
            let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
            if qn < 6 {
                tracing::debug!(
                    idx = qn,
                    rehydrate = b.is_rehydrate,
                    dest = format_args!("{:#x}", b.dest_va),
                    vcount = vertex_count,
                    swizzle,
                    bias = ?bias,
                    scale = ?scale,
                    v0 = ?first_pos,
                    "hwrt: decoded the title's quant24 3D vertex buffer"
                );
            }
            staged |= 1;
            (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
        } else {
            let vfmt = pc_vertex_format(vertex_format);
            let Some(valign) = dxr_vertex_align(vfmt) else {
                static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        console_fmt = vertex_format,
                        pc_fmt = vfmt.0,
                        rehydrate = b.is_rehydrate,
                        "hwrt: unsupported BLAS vertex format; geometry given inactive"
                    );
                }
                return None;
            };
            let fmt_sz = format_bytes(vfmt);
            let vstride = if actual_stride != 0 { actual_stride } else { fmt_sz };
            let vbytes = u64::from(vertex_count.saturating_sub(1))
                .saturating_mul(vstride)
                .saturating_add(fmt_sz.max(vstride))
                .max(16);
            let (host_vb, vb_src) = inputs::resolve(list, crate::rtsources::VERTICES, vertex_buffer, vbytes)?;
            if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign) {
                return None;
            }
            vb_buffer = vb_src;
            (vfmt, host_vb, vstride, false)
        };

        let mib_card = (index_format == TITLE_MESHLET_IFMT && index_buffer != 0 && index_count >= 3 && card_decode())
            .then(|| self.meshlet_on_card(list, list4, index_buffer, index_count, vertex_count, flip_winding, work))
            .flatten();
        let (host_ib, icount, ifmt_eff, vcount_eff) = if let Some((dst, n, stamp)) = mib_card {
            // Decoded on the card from the copy ([`card_decode`]).
            content = stamp;
            *bound = true;
            (dst, n, DXGI_FORMAT_R32_UINT, vertex_count)
        } else if index_format == TITLE_MESHLET_IFMT {
            if index_buffer == 0 || index_count < 3 || leave_out_cpu(CPU_MIB) {
                return None;
            }
            // Decoded on the card from where the bytes are
            // (`decode_meshlet`), else on the CPU: triangles out of range
            // are `0,0,0` ([`sane_triangle`]).
            let on_card = self.gpu_meshlet(list, list4, bound, work, index_buffer, index_count, vertex_count, flip_winding);
            let decoded = if on_card.is_some() {
                on_card
            } else if !b.is_rehydrate {
                // Dynamic/skinned BLASes rebuild every frame with the same
                // immutable meshlet IB: cache the decoded buffer once.
                self.cached_meshlet_ib(list, index_buffer, index_count, vertex_count, flip_winding).map(
                    |(ib, n, stamp)| {
                        content = stamp;
                        (ib, n)
                    },
                )
            } else {
                // Static rehydrated BLASes are built once: pack into the
                // shared batch upload chunk without allocating per-mesh buffers.
                // The stamp before the decode, for a refit of this one.
                if meshlet_check() {
                    content = meshlet_source_len(index_buffer, index_count)
                        .and_then(|len| meshlet_stamp(index_buffer, len))
                        .unwrap_or(0);
                }
                decode_title_meshlet_ib(index_buffer, index_count, vertex_count, flip_winding, stage).map(
                    |(off, n)| {
                        stale_read(crate::rtcard::stale::MIB, index_buffer, meshlet_extent(index_buffer));
                        crate::rtsources::cpu(crate::rtsources::CPU_MESHLET, index_buffer & !3, u64::from(n) * 2);
                        STATS[9].fetch_add(1, Ordering::Relaxed);
                        STATS[15].fetch_add(u64::from(n) * 2, Ordering::Relaxed);
                        staged |= 2;
                        (off, n)
                    },
                )
            };
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "hwrt: failed to decode title meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            let ifmt = if on_card.is_some() { DXGI_FORMAT_R32_UINT } else { DXGI_FORMAT_R16_UINT };
            (ib, decoded_icount, ifmt, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                let (host_ib, ib_src) = inputs::resolve(list, crate::rtsources::INDICES, index_buffer, ibytes)?;
                if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                    return None;
                }
                let mut eff_vc = vertex_count;
                // Shared terrain/patch pools sometimes pass a sub-patch
                // `vertex_count` smaller than `max_idx + 1`: widen the vertex
                // count when the same shadow buffer covers it. What the CPU
                // reads is a hint only (a buffer it cannot read, or one the
                // card writes, may hold other indices): the indices the build
                // reads are clamped on the card against the count given.
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_max = if was_update_req {
                    self.validated_ibs.read().unwrap_or_else(|e| e.into_inner()).get(&ib_key).copied()
                } else {
                    None
                };
                let scanned_max = if let Some(m) = cached_max {
                    CPU_READS[6].fetch_add(1, Ordering::Relaxed);
                    Some(m)
                } else if ib_scan() && !inputs::card_written(index_buffer, ibytes) && title_readable(index_buffer, ibytes) {
                    // (Indices shaders write are the card's: title memory
                    // may not have them, and the scan is a hint only.)
                    CPU_READS[3].fetch_add(1, Ordering::Relaxed);
                    CPU_READS[4].fetch_add(ibytes, Ordering::Relaxed);
                    crate::rtsources::cpu(crate::rtsources::CPU_INDEX_SCAN, index_buffer, ibytes);
                    let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                        // SAFETY: `title_readable` verified `ibytes`.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u16, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .map_or(0, u32::from)
                    } else {
                        // SAFETY: `title_readable` verified `ibytes`.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u32, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .unwrap_or(0)
                    };
                    if !b.is_rehydrate {
                        self.validated_ibs.write().unwrap_or_else(|e| e.into_inner()).insert(ib_key, m);
                    }
                    Some(m)
                } else {
                    None
                };
                if let Some(max_idx) = scanned_max
                    && max_idx >= vertex_count
                {
                    let exp_vc = max_idx.saturating_add(1);
                    let exp_bytes = u64::from(max_idx)
                        .saturating_mul(vstride)
                        .saturating_add(format_bytes(vfmt).max(vstride));
                    // The vertices up to the largest index, from where they
                    // are (for a small copy, a longer one in place of the
                    // first).
                    if !vb_staged
                        && let Some((wider, wider_src)) = inputs::resolve(list, crate::rtsources::VERTICES, vertex_buffer, exp_bytes)
                        && wider.is_multiple_of(4)
                    {
                        host_vb = wider;
                        vb_buffer = wider_src;
                        eff_vc = exp_vc;
                        CPU_READS[5].fetch_add(1, Ordering::Relaxed);
                    } else {
                        // Before, the whole geometry was left out (and those
                        // after it took its `GeometryIndex`): now only its
                        // triangles past the vertex count degenerate.
                        SANITY[3].fetch_add(1, Ordering::Relaxed);
                        static OOB_IB: AtomicU64 = AtomicU64::new(0);
                        if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                rehydrate = b.is_rehydrate,
                                dest = format_args!("{:#x}", b.dest_va),
                                console_ifmt = index_format,
                                vertex_count,
                                icount,
                                max_idx,
                                "hwrt: BLAS index past the vertex count; those triangles degenerate"
                            );
                        }
                    }
                }
                // The build's indices: the title's copied on the card, each
                // triangle naming a vertex at or past `eff_vc` made `0,0,0`.
                let tris = icount / 3;
                if tris > SANITIZE_MOST {
                    return None;
                }
                let dst = self.work(list, work, u64::from(tris) * 12)?;
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: index clamp, {tris} triangles, {eff_vc} vertices"));
                self.sanitize(list, list4, &self.clamp_ib_pso, (ib_src.as_ref(), host_ib), dst, tris, eff_vc, u32::from(isize == 4));
                *bound = true;
                SANITY[0].fetch_add(1, Ordering::Relaxed);
                (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        // Float positions from the title's buffer: copied on the card with
        // those not finite or farther than 1e10 made NaN (an inactive
        // triangle). Packed formats cannot hold such values.
        if !vb_staged && matches!(vfmt, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT) {
            if vcount_eff > SANITIZE_MOST {
                return None;
            }
            let vb = vb_buffer.take();
            let dst = self.work(list, work, u64::from(vcount_eff) * 12)?;
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT { 3 } else { 2 };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: vertex copy, {vcount_eff} vertices"));
            self.sanitize(list, list4, &self.copy_vb_pso, (vb.as_ref(), host_vb), dst, vcount_eff, vstride as u32, components);
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            (vfmt, host_vb, vstride) = (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12);
        }

        // A build deferred past the frame the title recorded it in takes the
        // transform as it was then ([`tx_copy_on`]; the original VIctory-NVIDIA 6a5f7ee):
        // the copy made on the card as it was deferred ([`Self::copy_transforms`]),
        // made readable by the build with this batch's work pieces.
        let deferred_tx = (tx_copy_on() && crate::frame::current() != asked).then_some(tx_copy).flatten();
        let ring = deferred_tx.and_then(|_| self.tx_ring.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let host_tx = if let (Some(at), Some((ring, _))) = (deferred_tx, ring) {
            if !work.touched.iter().any(|t| t.as_raw() == ring.as_raw()) {
                work.touched.push(ring);
            }
            at
        } else if transform3x4 != 0 {
            if let Some((tx, tx_src)) = inputs::resolve(list, crate::rtsources::TRANSFORM, transform3x4, 48) {
                if tx.is_multiple_of(16) {
                    // Read by the build where it is.
                    if let Some(b) = &tx_src {
                        list.read_by_us(b);
                    }
                    tx
                } else if card_decode()
                    && tx.is_multiple_of(4)
                    && let Some(dst) = self.work(list, work, 48)
                {
                    // Copied on the card from the copy ([`card_decode`]):
                    // four float3 by `copy_vb`, 16-byte aligned.
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| "hardware RT: transform copy on the card".to_string());
                    self.sanitize(list, list4, &self.copy_vb_pso, (tx_src.as_ref(), tx), dst, 4, 12, 3);
                    *bound = true;
                    CARD_DECODED[2].fetch_add(1, Ordering::Relaxed);
                    dst
                } else if leave_out_cpu(CPU_TX) {
                    return None;
                } else if title_readable(transform3x4, 48) {
                    stale_read(crate::rtcard::stale::TX, transform3x4, 48);
                    let tx_off = align_stage(stage);
                    crate::rtsources::cpu(crate::rtsources::CPU_TRANSFORM, transform3x4, 48);
                    // SAFETY: `title_readable(transform3x4, 48)` verified.
                    let slice = unsafe { std::slice::from_raw_parts(transform3x4 as *const u8, 48) };
                    stage.extend_from_slice(slice);
                    staged |= 4;
                    tx_off
                } else if tx_missing_out() {
                    return None;
                } else {
                    0
                }
            } else if tx_missing_out() {
                return None;
            } else {
                0
            }
        } else {
            0
        };
        // Vertices the build reads where they are (not copied by `copy_vb`).
        if let Some(vb) = &vb_buffer {
            list.read_by_us(vb);
        }

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
            content,
        ))
    }

    /// `bound`: set when it bound a pipeline of its own (the title's are set
    /// again before its next dispatch, `crate::list::external`).
    fn execute_build(&self, list: &HostList, bound: &mut bool, b: &OwnedBuild) {
        if !b.is_tlas {
            self.execute_blas_batch(list, bound, std::slice::from_ref(b));
            return;
        }
        let _span = crate::timeline::span("hwrt: TLAS build");
        crate::rtsources::build_call(true);
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        if tlas_frames_on() {
            tlas_frames::build(list.list.as_raw() as usize, b.dest_va, b.instance_descs_va, b.num_descs);
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            // --- TLAS BUILD ---
            // Always perform full TLAS rebuild (fast on RT cores, avoids stale
            // instance-count / source-mismatch hazards).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let allow_update =
                (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

            let n = b.num_descs;
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            if n > 0 && b.instance_descs_va != 0 {
                let ibytes = u64::from(n) * 64;
                let Some((src_gpu, src_buf)) = inputs::resolve(list, crate::rtsources::INSTANCES, b.instance_descs_va, ibytes) else {
                    tracing::warn!(
                        va = format_args!("{:#x}", b.instance_descs_va),
                        n,
                        "hwrt: TLAS InstanceDescs: no card address for them"
                    );
                    return;
                };
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;

                // Instances of this build's own: another list's remap, or
                // another execution of this one in flight, never writes them.
                let Some((dst_inst_buf, _)) = self.lease(list, ibytes) else {
                    return;
                };
                // Snapshot-at-submit hash table of all currently live BLAS mappings!
                // Rebuilt in cached CPU RAM only when `as_map_version` changes and
                // sequentially copied into the upload chunk (zero WC memory reads).
                let approx_blas = self.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len()
                    + self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.len()
                    + self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
                let table_bytes = u64::from(cap) * 16;
                let tlas_va = b.dest_va;
                // The marks of the BLASes its instances name (#3706): a
                // word per slot, copied back, read when the list is reset.
                let Some((used_buf, used_va)) = self.lease(list, u64::from(cap) * 4) else {
                    return;
                };
                let readback = if self.marks_read_now(crate::frame::current()) {
                    let Some(rb) = self.readback(u64::from(cap) * 4) else {
                        return;
                    };
                    Some(rb)
                } else {
                    None
                };
                let given: Arc<Mutex<Option<Arc<BlasRefs>>>> = Arc::new(Mutex::new(None));
                let given_fill = given.clone();
                let Some(table_buf) = list.plane_upload(table_bytes, (0, 0), move |dst_ptr| {
                    let Some(mgr) = manager() else { return };
                    let t0 = std::time::Instant::now();
                    let refs = mgr.fill_blas_table(cap, dst_ptr as *mut [u64; 2]);
                    *given_fill.lock().unwrap_or_else(|e| e.into_inner()) = Some(refs.clone());
                    // The TLAS keeps the BLASes the table names until its
                    // next build (those its builds in flight name are
                    // retired, past them).
                    // Under the map's read lock, with no clone of the TLAS
                    // held: a clone raised its count, and a build of it
                    // recorded meanwhile on another thread then failed
                    // `alloc_or_reuse_as`'s count of 1, took a new buffer
                    // and named it in the views before it was built (the original VIctory-NVIDIA
                    // a27e063). (`refs` is locked only here.)
                    let old = {
                        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
                        match map.get(&tlas_va).filter(|e| e.kind == AsKind::Tlas) {
                            Some(tlas) => tlas.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs),
                            None => Some(refs),
                        }
                    };
                    if let Some(old) = old {
                        retire(old);
                    }
                    STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }) else {
                    return;
                };
                list.keep(&table_buf);
                // (No marks read: stamp 0, which no read-back ever looks for.)
                let stamp = match &readback {
                    Some((readback, rb_bucket)) => {
                        let stamp = self.lru.lock().unwrap_or_else(|e| e.into_inner()).submit(crate::frame::current());
                        list.keep(readback);
                        list.hold(Box::new(Feedback {
                            stamp,
                            cap,
                            readback: Some(readback.clone()),
                            bucket: *rb_bucket,
                            table: given,
                        }));
                        stamp
                    }
                    None => 0,
                };

                let stats_buf = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    pool.stats.clone()
                };

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                let params: [u32; 4] = [n, cap - 1, src_bias, stamp];
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: instance remap, {n} instances (table {cap})"));
                let inst_to_read = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: unsafe { std::mem::transmute_copy(&dst_inst_buf) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                // The instances, a root view: promoted to a read state, unless
                // a write of ours as a copy destination left it there
                // ([`Self::emit_postbuild`]).
                if let Some(b) = &src_buf {
                    list.read_by_us(b);
                }
                // SAFETY: open list, live buffers kept on list, the title's binding is set again after it (`bound`).
                unsafe {
                    list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                    list4.SetComputeRootSignature(&self.remap_root);
                    list4.SetPipelineState(&self.remap_pso);
                    list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                    list4.SetComputeRootShaderResourceView(1, src_aligned);
                    list4.SetComputeRootShaderResourceView(2, table_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(5, used_va);
                    list4.Dispatch(n.div_ceil(64), 1, 1);
                    if let Some((readback, _)) = &readback {
                        list4.ResourceBarrier(&[
                            inst_to_read,
                            crate::host::transition(
                                &used_buf,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            ),
                        ]);
                        list4.CopyBufferRegion(readback, 0, &used_buf, 0, u64::from(cap) * 4);
                        list4.ResourceBarrier(&[crate::host::transition(
                            &used_buf,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    } else {
                        list4.ResourceBarrier(&[inst_to_read]);
                    }
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                *bound = true;
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if host_inst_va != 0 { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer.
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            let Some((_, scratch_va)) = self.lease(list, info.ScratchDataSizeInBytes) else {
                return;
            };
            let Some(dest_as) = self.alloc_or_reuse_as(
                b.dest_va,
                AsKind::Tlas,
                info.ResultDataMaxSizeInBytes,
                allow_update,
                flags.0,
                0,
                Vec::new(),
                inputs.NumDescs,
                false,
            ) else {
                return;
            };
            list.keep(&dest_as.buffer);

            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch_va,
                    },
                    None,
                );
                if let Some(ref dst_inst_buf) = dst_inst_used {
                    let inst_to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(dst_inst_buf),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                } else {
                    list4.ResourceBarrier(&[uav_barrier]);
                }
            }
            self.emit_postbuild(list, &list4, &[(dest_as.gpu_va, info.ResultDataMaxSizeInBytes, &b.postbuild)]);
            STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            // The card's counts are copied back at every TLAS build (32
            // bytes): the 5 s line reads its instances masked for a BLAS
            // not built yet (`report_line`).
            {
                let (remap_matched, remap_missed, first_missed_blas) = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` for the next log.
                        // SAFETY: persistently mapped 256-byte readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        list.keep(&pool.stats);
                        list.keep(rb);
                        let to_src = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    },
                                ),
                            },
                        };
                        let to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        // SAFETY: open list, buffers kept on list.
                        unsafe {
                            list4.ResourceBarrier(&[to_src]);
                            list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 32);
                            list4.ResourceBarrier(&[to_uav]);
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                if !(tlas_n <= 5 || tlas_n.is_multiple_of(600)) {
                    return;
                }
                let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                tracing::info!(
                    tlas_builds = tlas_n,
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_refits = STATS[1].load(Ordering::Relaxed),
                    blas_update_fb = STATS[10].load(Ordering::Relaxed),
                    blas_waves = STATS[11].load(Ordering::Relaxed),
                    blas_prep_ms = STATS[12].load(Ordering::Relaxed) / 1000,
                    tlas_prep_ms = STATS[13].load(Ordering::Relaxed) / 1000,
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    /// The title's postbuild-info requests of `structures` (each: its host
    /// address, the size told at prebuild, the requests), answered into
    /// title memory by copies (`WriteBufferImmediate`, `CopyBufferRegion`).
    ///
    /// Those copies need their destinations in `COPY_DEST`. A host copy of
    /// title memory is in common, promoted by its first use in the list, or
    /// in `NON_PIXEL_SHADER_RESOURCE` if a pass of ours read it before in
    /// this recording ([`HostList::read_by_us`]): one barrier puts those into
    /// `COPY_DEST`, one after the copies puts every destination back where
    /// it was. Left in `COPY_DEST` (promoted), the next root view of the same
    /// buffer (a pool mirror's window holds many title buffers) was invalid:
    /// the debug layer's "Resource state (0x400: COPY_DEST) ... is invalid
    /// for use as a root shader resource" (`SetComputeRootShaderResourceView`
    /// of the sanitising copies and the instance remap, 138 times on an RTX
    /// 3080, 2026-12-03), with nothing between the write and the read.
    fn emit_postbuild(&self, list: &HostList, list4: &ID3D12GraphicsCommandList4, structures: &[(u64, u64, &[(u64, u32)])]) {
        enum Answer {
            Size(u64, u32),
            Host(u64, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
        }
        let mut writes: Vec<(Arc<crate::shadow::Shadow>, u64, Answer)> = Vec::new();
        for &(as_gpu_va, told, descs) in structures {
            for &(dest_va, info_type) in descs {
                if dest_va == 0 {
                    continue;
                }
                let (answer, bytes) = match postbuild_answer(info_type, told) {
                    PostbuildAnswer::Skip => continue,
                    PostbuildAnswer::Size(size) => (Answer::Size(size, info_type), 8),
                    PostbuildAnswer::Host(t, bytes) => (Answer::Host(as_gpu_va, t, bytes), bytes),
                };
                let sh = crate::shadow::find(dest_va, bytes);
                crate::rtsources::read(crate::rtsources::POSTBUILD, sh.as_deref(), dest_va, bytes);
                let Some(sh) = sh else {
                    continue;
                };
                sh.refresh(list, dest_va, bytes);
                sh.gpu_writes(list, dest_va, bytes);
                list.keep(&sh.buffer);
                writes.push((sh, dest_va, answer));
            }
        }
        if writes.is_empty() {
            return;
        }
        // The destinations, each once, and whether a pass of ours read it
        // in this recording.
        let mut destinations: Vec<(&ID3D12Resource, bool)> = Vec::new();
        for (sh, _, _) in &writes {
            if !destinations.iter().any(|(b, _)| b.as_raw() == sh.buffer.as_raw()) {
                destinations.push((&sh.buffer, list.was_read_by_us(&sh.buffer)));
            }
        }
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let to_write: Vec<D3D12_RESOURCE_BARRIER> = destinations
            .iter()
            .filter(|&&(_, was_read)| was_read)
            .map(|&(b, _)| crate::host::transition(b, read, D3D12_RESOURCE_STATE_COPY_DEST))
            .collect();
        let back: Vec<D3D12_RESOURCE_BARRIER> = destinations
            .iter()
            .map(|&(b, was_read)| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    if was_read { read } else { D3D12_RESOURCE_STATE_COMMON },
                )
            })
            .collect();
        if !to_write.is_empty() {
            // SAFETY: open list; buffers the list keeps, in the state named.
            unsafe { list4.ResourceBarrier(&to_write) };
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        for (sh, dest_va, answer) in &writes {
            let dest_va = *dest_va;
            match *answer {
                Answer::Size(size, _info_type) => {
                    // SAFETY: live buffer.
                    let at = unsafe { sh.buffer.GetGPUVirtualAddress() } + sh.offset(dest_va);
                    let words = [(0u64, size as u32), (4, (size >> 32) as u32)].map(|(k, v)| {
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + k, Value: v }
                    });
                    // SAFETY: open list; the destination is in `COPY_DEST`
                    // (promoted from common, or by the barrier above).
                    unsafe { list4.WriteBufferImmediate(2, words.as_ptr(), None) };
                    #[cfg(feature = "diagnostics")]
                    crate::dxr::note_answer("hardware", if _info_type == 0 { "compacted" } else { "current" }, None, [size, 0, 0]);
                }
                Answer::Host(as_gpu_va, pc_type, bytes) => {
                    let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                        // SAFETY: live resource.
                        DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                        InfoType: pc_type,
                    };
                    let to_src = crate::host::transition(
                        &pb_buf,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    );
                    let to_uav = crate::host::transition(
                        &pb_buf,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    );
                    // SAFETY: open list, live buffers kept on list; the
                    // destination is in `COPY_DEST` as above.
                    unsafe {
                        list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                        list4.ResourceBarrier(&[to_src]);
                        list4.CopyBufferRegion(&sh.buffer, sh.offset(dest_va), &pb_buf, 0, bytes);
                        list4.ResourceBarrier(&[to_uav]);
                    }
                }
            }
        }
        // SAFETY: open list; the destinations are in `COPY_DEST`.
        unsafe { list4.ResourceBarrier(&back) };
    }

    fn execute_copy(&self, list: &HostList, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut is_blas = false;
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&src).cloned() {
                is_blas = existing.kind == AsKind::Blas;
                // Zero-overhead Arc copy; `alloc_or_reuse_as` checks `Arc::strong_count`
                // so a future build/update at `src` allocates a fresh buffer without
                // mutating `dest`!
                if is_blas {
                    self.show_copy(list, dest, src);
                }
                map.insert(dest, existing);
                STATS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        if is_blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if is_blas {
            self.lru.lock().unwrap_or_else(|e| e.into_inner()).copied(dest, src, crate::frame::current());
        }
    }
}

fn manager() -> Option<&'static HwRtManager> {
    static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Public API for `victory-hle` (`XboxBvhBuilder.dll`) and `victory-gpu`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } => {
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                // Only non-zero vs zero matters for prebuild sizing.
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    stride,
                    ..
                } => {
                    if count == 0 || stride < 24 {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    // Return aligned sizes; keep title scratch tiny since host manages its own VRAM scratch.
    out.result_data_max_size = told_size(info.ResultDataMaxSizeInBytes);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
    #[cfg(feature = "diagnostics")]
    crate::dxr::note_answer(
        "hardware",
        "prebuild",
        crate::dxr::shape_key(inputs as u64),
        [out.result_data_max_size, out.scratch_data_size, out.update_scratch_data_size],
    );
}

/// The size the title is told a structure takes: the host's, at least
/// 256 bytes and a multiple of 256 (the structures' address alignment), so
/// what the title places after it stays aligned.
fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a postbuild-info request of the title is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostbuildAnswer {
    /// Written as a constant (`WriteBufferImmediate`, two dwords): a size.
    Size(u64),
    /// Emitted by the host and copied: this type, this many bytes.
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

/// The compacted and current sizes are the size told at prebuild
/// ([`told_size`]), as the title's own builder path answers them
/// (`VICTORY_BVH_SIZE_ANSWER`, on by default): the title copies the
/// structure into memory of that size and places what follows after it.
/// The host's own numbers are another card's layout, with no promise of
/// being a multiple of 256, and nothing of the title's structure memory is
/// read on this path (the host holds the structures), so only the
/// placement they cause matters (#3706: misaligned views on NVIDIA).
fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16),
        _ => PostbuildAnswer::Skip,
    }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers!
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    crate::list::record_hwrt(
        list,
        HwRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Executes a recorded `HwRtOp` on a real `HostList` (now, or in the title
/// list's order with `VICTORY_THIN=1`: `crate::list::external`). Whether it
/// bound a pipeline of its own.
pub(crate) fn execute_op(list: &HostList, op: HwRtOp) -> bool {
    let Some(mgr) = manager() else { return false };
    settle_freed(mgr);
    events_tick();
    let mut bound = false;
    let _span = crate::timeline::span("hwrt: an op");
    // In the trail a device loss prints (`crate::host::log_removal_context`):
    // our own work on the card, beside the title's.
    crate::host::trail(|| match &op {
        HwRtOp::Build(builds) => {
            let tlas = builds.iter().filter(|b| b.is_tlas).count();
            let rehydrates = builds.iter().filter(|b| b.is_rehydrate).count();
            format!(
                "hardware RT: {} structure builds recorded ({tlas} TLAS, {rehydrates} rehydrates), list {:#x}",
                builds.len(),
                std::ptr::from_ref(list) as usize
            )
        }
        HwRtOp::Copy { dest, src, mode } => {
            format!("hardware RT: structure copy recorded {src:#x} to {dest:#x} (mode {mode})")
        }
    });
    match op {
        HwRtOp::Build(builds) => {
            // A marker before each piece of our own work on the card
            // (diagnostics, `VICTORY_D3D12_DRED=1`): a device removal among
            // the structure builds names them (#3706: none of the title's
            // commands was among those a removal stopped). BLAS work goes
            // in chunks with markers of their own (`blas_work`).
            let mut run: Vec<OwnedBuild> = Vec::new();
            for b in builds {
                if !b.is_tlas {
                    run.push(b);
                    continue;
                }
                // The BLAS requests before it, and those waiting from
                // earlier frames within the budget, first.
                mgr.blas_work(list, &mut bound, std::mem::take(&mut run));
                #[cfg(feature = "diagnostics")]
                {
                    let (dest, source) = (b.dest_va, b.source_va);
                    list.note_op(|| format!("hardware RT: TLAS build {dest:#x} (from {source:#x}, instance remap first)"));
                }
                mgr.execute_build(list, &mut bound, &b);
            }
            if !run.is_empty() {
                mgr.blas_work(list, &mut bound, run);
            }
        }
        HwRtOp::Copy { dest, src, mode } => {
            mgr.copy_waiting(list, &mut bound, dest, src);
            mgr.execute_copy(list, dest, src, mode);
        }
    }
    bound
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its buffer
/// alive on `list`), or the valid empty dummy TLAS if not built yet.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    settle_freed(mgr);
    if tlas_frames_on() {
        tlas_frames::trace(list.list.as_raw() as usize, console_tlas_va);
    }
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            list.keep(&entry.buffer);
            return entry.gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    list.keep(&mgr.empty_tlas.buffer);
    mgr.empty_tlas.gpu_va
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV.
pub(crate) fn tlas_for_descriptor(console_tlas_va: u64) -> Option<(u64, ID3D12Resource)> {
    let mgr = manager()?;
    settle_freed(mgr);
    if tlas_frames_on() {
        tlas_frames::view(console_tlas_va);
    }
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return Some((entry.gpu_va, entry.buffer.clone()));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    Some((mgr.empty_tlas.gpu_va, mgr.empty_tlas.buffer.clone()))
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
///
/// The range is queued here and forgotten at the next of our entries that
/// looks structures up or builds them ([`settle_freed`]), before it does:
/// each forgetting walked every structure, BLAS recipe and request (some
/// 4,000 BLASes in the city), on the title's thread inside its unmap, for
/// each unmap, most of which hold none (8.4% of the title's main thread's
/// samples, RTX 3080, city, RT on, 2026-12-04; the card idle 0.67 ms a
/// frame behind it). Queued, the ranges of all unmaps since are forgotten
/// in one walk. `VICTORY_HWRT_FREED_NOW=1`: at once, as before.
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    if len == 0 || !requested() {
        return;
    }
    readable_forget(at as u64, (at as u64).saturating_add(len as u64));
    let Some(mgr) = manager() else { return };
    let lo = at as u64;
    let hi = lo.saturating_add(len as u64);
    if freed_now() {
        forget_freed(mgr, &[(lo, hi)]);
        return;
    }
    let mut freed = FREED.lock().unwrap_or_else(|e| e.into_inner());
    freed.push((lo, hi));
    // With no RT entry for a while (menus, loading): kept joined.
    if freed.len() >= 1 << 13 {
        let all = std::mem::take(&mut *freed);
        *freed = joined(all);
    }
    FREED_ANY.store(true, Ordering::Release);
}

fn freed_now() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_FREED_NOW").is_some_and(|v| v == "1"))
}

/// Ranges the title unmapped or freed since the last [`settle_freed`].
static FREED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static FREED_ANY: AtomicBool = AtomicBool::new(false);
/// Ranges forgotten, and the walks they took ([`report_line`]).
static FREED_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Forgets what the title unmapped since the last call: at each entry that
/// looks structures up or builds them, before it does, with no lock of the
/// manager held (the structures dropped may take them).
fn settle_freed(mgr: &HwRtManager) {
    if !FREED_ANY.load(Ordering::Acquire) {
        return;
    }
    let ranges = {
        let mut freed = FREED.lock().unwrap_or_else(|e| e.into_inner());
        FREED_ANY.store(false, Ordering::Release);
        std::mem::take(&mut *freed)
    };
    if ranges.is_empty() {
        return;
    }
    let _span = crate::timeline::span("hwrt: unmapped memory forgotten, queued");
    forget_freed(mgr, &joined(ranges));
}

/// `ranges` sorted and joined where they meet or overlap.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Whether `va` lies in one of `ranges` (sorted, apart).
fn in_ranges(ranges: &[(u64, u64)], va: u64) -> bool {
    let i = ranges.partition_point(|r| r.1 <= va);
    i < ranges.len() && ranges[i].0 <= va
}

/// Forgets every structure, request and cache entry keyed inside `ranges`
/// (sorted, apart): one walk of each for all of them.
fn forget_freed(mgr: &HwRtManager, ranges: &[(u64, u64)]) {
    FREED_COUNTS[0].fetch_add(ranges.len() as u64, Ordering::Relaxed);
    FREED_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    let gone = |va: u64| in_ranges(ranges, va);
    let mut map = {
        let _span = crate::timeline::span("hwrt: waiting for the structures' map");
        let _waiting = crate::arena::remapcost::timer(crate::arena::remapcost::RemapPart::HwrtLock);
        mgr.as_map.write().unwrap_or_else(|e| e.into_inner())
    };
    let before = map.len();
    map.retain(|&va, _| !gone(va));
    let mut removed = before - map.len();
    drop(map);
    mgr.hide(gone);
    // Requests waiting for a structure there go with it.
    removed += mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.retain(|va| !gone(va));
    // Nor are those evicted built again.
    mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).forget(gone);
    let stale: Vec<_> = {
        let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        ranges.iter().flat_map(|&(lo, hi)| ibs.forget(lo, hi)).collect()
    };
    drop(stale);
    {
        let mut vibs = mgr.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
        vibs.retain(|&(ib_va, ..), _| !gone(ib_va));
    }
    if removed > 0 {
        mgr.as_map_version.fetch_add(1, Ordering::Release);
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
    }
}


#[cfg(test)]
mod tests {
    use super::{FAR_BITS, LEASE_MIN, LEASE_SPARE, LeasePool, NAN_BITS, SANITIZE_HLSL, lift_class, sane_position, sane_triangle};
    use super::{Backlog, BlasJob, Budget, Caps, Remap, chunks, remap_lookup, table_entries};
    use std::collections::HashSet;
    use victory_shader::emit::RayQueries;

    const SMALL: Caps = Caps { builds: 2, bytes: 100, refits: 3 };

    #[test]
    fn readable_ranges_join_cut_and_keep_known_ends() {
        let mut m = std::collections::BTreeMap::new();
        super::readable_put(&mut m, 0x1000, 0x3000, false);
        super::readable_put(&mut m, 0x2000, 0x5000, true);
        assert_eq!(m.iter().map(|(&s, &v)| (s, v)).collect::<Vec<_>>(), vec![(0x1000, (0x5000, true))]);
        // A change in the middle: before it, the end is no longer known.
        super::readable_cut(&mut m, 0x2000, 0x3000);
        assert_eq!(m.iter().map(|(&s, &v)| (s, v)).collect::<Vec<_>>(), vec![(0x1000, (0x2000, false)), (0x3000, (0x5000, true))]);
        // Apart ranges stay apart; a cut over all of one takes it.
        super::readable_put(&mut m, 0x8000, 0x9000, false);
        super::readable_cut(&mut m, 0x2800, 0x6000);
        assert_eq!(m.iter().map(|(&s, &v)| (s, v)).collect::<Vec<_>>(), vec![(0x1000, (0x2000, false)), (0x8000, (0x9000, false))]);
    }

    /// #3706: every size the title is told, at prebuild and after a build,
    /// is a multiple of 256, so what the title places after a structure
    /// keeps its alignment, whatever the host's own numbers are.
    #[test]
    fn freed_ranges_join_and_are_found() {
        let r = super::joined(vec![(30, 40), (0, 10), (10, 15), (35, 50), (60, 61)]);
        assert_eq!(r, [(0, 15), (30, 50), (60, 61)]);
        let hit: Vec<u64> = [0, 14, 15, 29, 30, 49, 50, 60, 61].into_iter().filter(|&v| super::in_ranges(&r, v)).collect();
        assert_eq!(hit, [0, 14, 30, 49, 60]);
        assert!(!super::in_ranges(&[], 5));
    }

    #[test]
    fn every_size_told_to_the_title_is_a_multiple_of_256() {
        use super::{PostbuildAnswer, postbuild_answer, told_size};
        for host in [0, 1, 8, 200, 256, 257, 0x1234_5678, 0x1_0000_0008] {
            let told = told_size(host);
            assert!(told >= host.max(256) && told.is_multiple_of(256) && told - host.max(256) < 256, "{host:#x} -> {told:#x}");
            for kind in [0, 3] {
                assert_eq!(postbuild_answer(kind, host), PostbuildAnswer::Size(told), "kind {kind}");
            }
        }
        // A compacted size is never more than the size told at prebuild.
        assert_eq!(postbuild_answer(0, told_size(1000)), PostbuildAnswer::Size(told_size(1000)));
        assert!(matches!(postbuild_answer(2, 0x1234), PostbuildAnswer::Host(_, 16)));
        for kind in [1, 0x10, 7] {
            assert_eq!(postbuild_answer(kind, 0x1234), PostbuildAnswer::Skip);
        }
    }

    fn order(taken: Vec<(u64, u64, BlasJob)>) -> Vec<u64> {
        taken.into_iter().map(|(k, _, _)| k).collect()
    }

    #[test]
    fn waiting_builds_go_oldest_first_and_none_waits_for_ever() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=5 {
            q.push(k, k, BlasJob::Build, 10);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2]);
        // A newer request for one waiting keeps its first place.
        assert!(!q.push(4, 40, BlasJob::Rehydrate, 10));
        q.push(6, 6, BlasJob::Build, 10);
        assert_eq!(order(q.take(&mut budget)), Vec::<u64>::new(), "the frame's budget is spent");
        budget.roll(2);
        let taken = q.take(&mut budget);
        assert_eq!(taken.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), [(3, 3), (4, 40)]);
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [5, 6]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn one_build_past_the_byte_cap_still_goes_alone_and_none_passes_it() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        q.push(1, 1, BlasJob::Build, 10);
        q.push(2, 2, BlasJob::Build, 1_000);
        q.push(3, 3, BlasJob::Build, 1);
        budget.roll(1);
        // 2 does not fit after 1; 3 would, but does not pass it.
        assert_eq!(order(q.take(&mut budget)), [1]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [2], "alone in its frame, whatever its size");
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [3]);
    }

    #[test]
    fn refits_have_their_own_budget_and_order() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=3 {
            q.push(k, k, BlasJob::Build, 10);
        }
        for k in 10..=14 {
            q.push(k, k, BlasJob::Refit, 0);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2, 10, 11, 12]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [3, 13, 14]);
        assert_eq!(budget.roll(3), Some((1, 0)));
    }

    #[test]
    fn a_freed_structure_stops_waiting() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in [0x100, 0x200, 0x300] {
            q.push(k, k, BlasJob::Build, 1);
        }
        assert_eq!(q.retain(|k| k != 0x200), 1);
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x100, 0x300]);
        assert!(q.remove(0x100).is_some());
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x300]);
    }

    #[test]
    fn instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure() {
        let live = [(0x1000, 0xA000), (0x2000, 0xB000)];
        // 0x2000 has an old structure but its new build waits; 0x3000 has none yet.
        let waiting: HashSet<u64> = [0x2000, 0x3000].into_iter().collect();
        let (table, named) = table_entries(4096, &live, &waiting);
        assert_eq!(remap_lookup(&table, 0x1000), Remap::Host(0xA000));
        assert_eq!(remap_lookup(&table, 0x2000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x3000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x4000), Remap::Missing);
        assert_eq!(named, [0], "the table keeps alive only what it names");
        // Built: named again.
        let (table, _) = table_entries(4096, &live, &HashSet::new());
        assert_eq!(remap_lookup(&table, 0x2000), Remap::Host(0xB000));
    }

    #[test]
    fn the_remap_masks_and_counts_a_blas_not_built_yet_and_compiles() {
        assert!(super::REMAP_HLSL.contains("not_ready = !found;"));
        assert!(super::REMAP_HLSL.contains("g_stats.InterlockedAdd(16, 1, seen)"));
        let code = crate::host::compile(super::REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "REMAP_HLSL compiles");
    }

    #[test]
    fn blas_work_is_cut_into_chunks_by_count_and_bytes_in_order() {
        assert_eq!(chunks(&[], 4, 100), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunks(&[1; 10], 4, 100), [0..4, 4..8, 8..10]);
        assert_eq!(chunks(&[60, 60, 30, 10, 500, 1], 4, 100), [0..1, 1..4, 4..5, 5..6]);
    }

    #[test]
    fn positions_not_finite_or_past_1e10_become_nan_and_others_stay() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits(), "the bound is 1e10");
        let kept = [[0.0, -0.0, 1.0], [1e10, -1e10, 5e9], [f32::MIN_POSITIVE, -3.5, 123_456.78]];
        for p in kept {
            assert_eq!(sane_position(p).map(f32::to_bits), p.map(f32::to_bits), "{p:?} kept as is");
        }
        let far = f32::from_bits(FAR_BITS + 1);
        for p in [[f32::INFINITY, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0], [0.0, 0.0, f32::NAN], [far, 0.0, 0.0], [0.0, -far, 0.0], [1.0, 2.0, -3e38]] {
            let s = sane_position(p);
            assert!(s.iter().all(|c| c.to_bits() == NAN_BITS), "{p:?} becomes NaN (an inactive triangle), got {s:?}");
        }
    }

    #[test]
    fn triangles_naming_a_vertex_past_the_count_become_0_0_0_in_their_place() {
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([2, 2, 2], 3), [2, 2, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0], "one index at the count");
        assert_eq!(sane_triangle([u32::MAX, 0, 1], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([0, 0, 0], 0), [0, 0, 0], "no vertex: degenerate");
        // A buffer keeps one triangle per triangle: `PrimitiveIndex` stays.
        let ib = [0u32, 1, 2, 7, 1, 2, 3, 4, 5];
        let out: Vec<[u32; 3]> = ib.chunks(3).map(|t| sane_triangle([t[0], t[1], t[2]], 6)).collect();
        assert_eq!(out, [[0, 1, 2], [0, 0, 0], [3, 4, 5]]);
    }

    #[test]
    fn the_card_decodes_follow_the_cpu_rules_and_compile() {
        use super::DECODE_HLSL;
        // quant24: the CPU's bit layout and swizzles, NaN past 1e10 or for a header not finite.
        assert!(DECODE_HLSL.contains("uint q1 = ((w.y & 0xFFFFu) << 8) | (w.x & 0xFFu);"));
        assert!(DECODE_HLSL.contains("swizzle == 0 ? float3(c, b, a) : (swizzle == 1 ? float3(b, c, a) : float3(a, b, c))"));
        assert!(DECODE_HLSL.contains("0x501502F9u") && DECODE_HLSL.contains("0x7FC00000u"));
        // meshlet: the CPU's base and range checks, `0,0,0` in place.
        assert!(DECODE_HLSL.contains("uint base_vi = ((m.x << 2) & 0x10000u) | (m.y & 0xFFFFu);"));
        assert!(DECODE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [windows::core::s!("quant24"), windows::core::s!("meshlet")] {
            let code = crate::host::compile(DECODE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "DECODE_HLSL compiles");
        }
    }

    #[test]
    fn the_kinds_of_cpu_inputs_left_out_are_read_from_the_switch() {
        use super::{CPU_MIB, CPU_Q24, CPU_TX, cpu_kinds};
        assert_eq!(cpu_kinds(None), 0);
        assert_eq!(cpu_kinds(Some("0")), 0);
        assert_eq!(cpu_kinds(Some("1")), CPU_Q24 | CPU_MIB | CPU_TX);
        assert_eq!(cpu_kinds(Some("All")), CPU_Q24 | CPU_MIB | CPU_TX);
        assert_eq!(cpu_kinds(Some("tx")), CPU_TX);
        assert_eq!(cpu_kinds(Some(" q24 , MIB")), CPU_Q24 | CPU_MIB);
        assert_eq!(cpu_kinds(Some("nothing")), 0);
    }

    #[test]
    fn the_card_copies_follow_the_cpu_rules_and_compile() {
        assert!(SANITIZE_HLSL.contains("0x501502F9u"), "copy_vb compares FAR_BITS");
        assert!(SANITIZE_HLSL.contains("0x7FC00000u"), "copy_vb writes NAN_BITS");
        assert!(SANITIZE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [windows::core::s!("clamp_ib"), windows::core::s!("copy_vb"), windows::core::s!("decode_q24")] {
            let code = crate::host::compile(SANITIZE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_HLSL compiles");
        }
        let code = crate::host::compile(super::MESHLET_HLSL, windows::core::s!("decode_meshlet"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "MESHLET_HLSL compiles");
    }

    #[test]
    fn the_meshlet_cache_releases_cold_buffers_and_keeps_hot_ones() {
        use super::MeshletCache;

        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(4 * allocation);
        let generation = cache.generation;
        let key = |va| (va, 3, 3, false);
        for i in 1..=4 {
            assert!(cache.insert(key(i), i, allocation, i, generation).is_empty());
        }
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.insert(key(5), 5, allocation, 5, generation), [2]);
        assert!(cache.get(&key(2), 5).is_none());
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.get(&key(3), 5), Some(&3));
        assert_eq!(cache.get(&key(4), 5), Some(&4));
        assert_eq!(cache.insert(key(6), 6, allocation, 5, generation), [6]);
        assert!(cache.get(&key(6), 5).is_none());
        assert_eq!(cache.bytes, 4 * allocation);
    }

    #[test]
    fn the_meshlet_cache_releases_freed_ranges_and_skips_unusable_misses() {
        use super::MeshletCache;

        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(2 * allocation);
        let key = (64, 3, 3, false);
        let generation = cache.generation;
        assert!(cache.insert(key, 1, allocation, 1, generation).is_empty());
        assert_eq!(cache.forget(64, 128), [1]);
        assert_eq!(cache.bytes, 0);
        assert_eq!(cache.insert(key, 2, allocation, 2, generation), [2]);
        assert_eq!(cache.insert(key, 3, 3 * allocation, 2, cache.generation), [3]);
        assert!(cache.get(&key, 2).is_none());
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn a_meshlet_decode_is_replaced_in_the_cache() {
        use super::MeshletCache;

        let mut cache = MeshletCache::new(4 << 16);
        let key = (64, 3, 3, false);
        let generation = cache.generation;
        assert!(cache.insert(key, 1, 1 << 16, 1, generation).is_empty());
        assert_eq!(cache.remove(&key), Some(1));
        assert_eq!(cache.bytes, 0);
        assert!(cache.remove(&key).is_none());
        assert!(cache.insert(key, 2, 1 << 16, 2, generation).is_empty());
        assert_eq!(cache.get(&key, 2), Some(&2));
    }

    #[test]
    fn a_stamp_changes_with_any_one_byte() {
        use super::stamp_bytes;

        for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 64, 100, 4099] {
            let mut bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            // SAFETY: `len` bytes of a vector.
            let stamp = |b: &[u8]| unsafe { stamp_bytes(b.as_ptr(), b.len()) };
            let before = stamp(&bytes);
            assert_eq!(before, stamp(&bytes));
            for i in 0..len {
                for bit in [0x01u8, 0x80] {
                    bytes[i] ^= bit;
                    assert_ne!(stamp(&bytes), before, "len {len}, byte {i}");
                    bytes[i] ^= bit;
                }
            }
            if len > 0 {
                assert_ne!(stamp(&bytes[..len - 1]), before, "a shorter run");
            }
        }
    }

    #[test]
    fn a_found_meshlet_decode_is_looked_at_once_a_frame() {
        use super::{Still, meshlet_still};
        use std::sync::atomic::{AtomicU64, Ordering};

        let checked_at = AtomicU64::new(5);
        // Decoded (or looked at) in this frame: not read again.
        assert_eq!(meshlet_still(&checked_at, 7, 5, || panic!("read again")), Still::Trusted);
        assert_eq!(meshlet_still(&checked_at, 7, 6, || Some(7)), Still::Same);
        assert_eq!(checked_at.load(Ordering::Relaxed), 6);
        assert_eq!(meshlet_still(&checked_at, 7, 7, || Some(8)), Still::Changed);
        assert_eq!(meshlet_still(&checked_at, 7, 7, || None), Still::Changed);
        assert_eq!(checked_at.load(Ordering::Relaxed), 6, "a change is not trusted later in the frame");
    }

    #[test]
    fn a_meshlet_stamp_covers_what_the_decode_reads() {
        use super::{decode_title_meshlet_ib, meshlet_source_len, meshlet_stamp};

        // One meshlet (base 0), two packed triangles (0,1,2) and (1,2,3),
        // vertex indices 10..=13 and one no triangle names.
        let packed = |a: u32, b: u32, c: u32| a | (b << 7) | (c << 14);
        let vi = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);
        let mut ib: Vec<u32> = vec![1, 2, 0, 0, 0, 0, 0, packed(0, 1, 2), packed(1, 2, 3), vi(10, 11), vi(12, 13), vi(99, 0)];
        let at = ib.as_ptr() as u64;
        let len = meshlet_source_len(at, 6).expect("readable");
        assert_eq!(len, 12 + 16 + 2 * 4 + 4 * 2);
        let mut stage = Vec::new();
        assert_eq!(decode_title_meshlet_ib(at, 6, 20, false, &mut stage), Some((0, 6)));
        let indices: Vec<u16> = stage.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(indices, [10, 11, 12, 11, 12, 13]);
        let before = meshlet_stamp(at, len);
        assert!(before.is_some());
        // What no triangle names: the same.
        ib[11] = vi(98, 7);
        assert_eq!(meshlet_stamp(ib.as_ptr() as u64, len), before);
        // A vertex index, a packed triangle, a meshlet's base: another.
        for (word, value) in [(10, vi(12, 14)), (8, packed(1, 2, 0)), (4, 1)] {
            let old = ib[word];
            ib[word] = value;
            assert_ne!(meshlet_stamp(ib.as_ptr() as u64, len), before, "word {word}");
            ib[word] = old;
        }
    }

    #[test]
    fn a_lease_is_never_handed_out_twice_while_held_and_is_reused_once_given_back() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(LEASE_MIN + 1), LEASE_MIN * 2);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        // Two builds in flight (two lists): neither finds a spare, both make
        // their own.
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.take(b), None);
        // The first list is reset: its piece is the next build's.
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(LeasePool::<u32>::bucket(2 << 20)), None, "another size: not that piece");
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None, "taken: not handed out again");
        // Past the spare bound a piece given back is let go.
        let big = LEASE_SPARE / 2;
        assert_eq!(pool.give(big, 2), None);
        assert_eq!(pool.give(big, 3), None);
        assert_eq!(pool.give(b, 4), Some(4), "over the spare bound: let go");
        assert_eq!(pool.free_bytes, LEASE_SPARE);
        assert!(pool.take(big).is_some());
        assert_eq!(pool.free_bytes, big);
    }

    #[test]
    fn a_program_is_counted_by_how_many_of_its_loops_were_lifted() {
        let q = |found: [u16; 2], lifted: [u16; 2]| RayQueries { found, lifted, ..Default::default() };
        assert_eq!(lift_class(&RayQueries::default()), None, "no traversal loop: not counted");
        assert_eq!(lift_class(&q([2, 3], [2, 3])), Some(0), "all lifted");
        assert_eq!(lift_class(&q([2, 3], [1, 3])), Some(1), "partly");
        assert_eq!(lift_class(&q([0, 4], [0, 0])), Some(2), "none: the software walk");
    }

    // --- BLAS budget, least recently used out (#3706) ---

    use super::{BLAS_BUDGET_LEAST, BlasLru, BlasMemory, Ledger, LiveBlas, OwnedBuild, OwnedGeometry, PRESSED_FROM, blas_budget, marked, pressed_budget};

    fn blas(dest: u64, flags: u32) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: dest,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: vec![(0x2000, 0)],
        }
    }

    fn live(keys: &[u64]) -> Vec<LiveBlas> {
        keys.iter().map(|&k| LiveBlas { keys: vec![k], bytes: 100 }).collect()
    }

    fn keys_of(live: &[LiveBlas], picked: Vec<usize>) -> Vec<u64> {
        picked.into_iter().map(|i| live[i].keys[0]).collect()
    }

    #[test]
    fn the_budget_is_a_tenth_of_the_cards_capped_at_1_5_gb() {
        assert_eq!(blas_budget(0), 256 << 20, "unknown: the least");
        assert_eq!(blas_budget(10_000 << 20), 1000 << 20);
        assert_eq!(blas_budget(22_000 << 20), 1536 << 20, "RTX 4090: capped");
    }

    /// Nothing is judged on a frame whose TLASes have not come back: a BLAS
    /// a TLAS in flight may name stays, however old its last known use.
    #[test]
    fn a_blas_a_tlas_in_flight_may_name_is_never_evicted() {
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let l = live(&[0xA]);
        let stamp = lru.submit(10);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "the TLAS of frame 10 is in flight");
        // It came back naming 0xA: used at 10.
        lru.complete(stamp, [0xA]);
        let stamp2 = lru.submit(100);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "horizon 100: used at 10, kept 100 frames");
        lru.complete(stamp2, []);
        assert_eq!(keys_of(&l, lru.victims(300, &l, 1, 8, |_| false)), vec![0xA], "all back, unused since 10");
        // One whose list was never reset stops holding the judgement back.
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let _lost = lru.submit(10);
        assert!(lru.victims(500, &l, 1, 8, |_| false).is_empty());
        assert_eq!(lru.victims(10 + super::FEEDBACK_LOST_FRAMES, &l, 1, 8, |_| false).len(), 1);
    }

    #[test]
    fn the_least_recently_named_go_first_and_only_as_many_as_needed() {
        let mut lru = BlasLru::new(10);
        for (k, f) in [(0xA, 50), (0xB, 20), (0xC, 30), (0xD, 95)] {
            lru.asked(&blas(k, 0), f);
        }
        let l = live(&[0xA, 0xB, 0xC, 0xD]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 250, 8, |_| false)), vec![0xB, 0xC, 0xA], "oldest first; 0xD too recent");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 150, 8, |_| false)), vec![0xB, 0xC], "enough bytes");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 1, |_| false)), vec![0xB], "at most one");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |k| k == 0xB)), vec![0xC, 0xA], "one waiting stays");
        // A mark of use moves one to the back.
        let s = lru.submit(95);
        lru.complete(s, [0xB]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |_| false)), vec![0xC, 0xA]);
        // One with no request to build it from again never goes.
        let mut l2 = live(&[0xE]);
        l2[0].keys.push(0xC);
        assert!(lru.victims(100, &l2, 1000, 8, |_| false).is_empty(), "0xE has no request");
    }

    /// Bytes stay counted (pinned) while the lookup table, a TLAS or a list
    /// in flight holds them, and freed only once the last holder is let go
    /// past its fence.
    #[test]
    fn memory_is_counted_freed_only_past_the_last_fence() {
        let ledger: &'static Ledger = Box::leak(Box::default());
        let memory = std::sync::Arc::new(BlasMemory::new(4096, ledger));
        let in_tlas = memory.clone();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        memory.evicted.store(true, super::Ordering::Relaxed);
        // Out of the lookup table: retired with its buffer (here, a list of
        // what waits for the fences).
        let mut retired = vec![memory];
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 0, "still retired, under a fence");
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        retired.clear();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 0);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096);
        // The other way round: the fence passes first, a TLAS holds it on.
        let memory = std::sync::Arc::new(BlasMemory::new(512, ledger));
        let in_tlas = memory.clone();
        drop(memory);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096, "the TLAS still holds it");
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096 + 512);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096, "not evicted");
    }

    #[test]
    fn an_evicted_blas_named_again_is_built_again_from_the_titles_last_request() {
        let update = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        // A refit later: its geometries are the newest.
        let mut refit = blas(0xA, update | 4);
        refit.geometries = vec![OwnedGeometry::Aabbs { flags: 0, count: 2, start_address: 0x3000, stride: 24 }];
        lru.asked(&refit, 2);
        lru.evict(0xA);
        assert!(lru.take_wanted().is_empty(), "not named");
        // The card marks the slot of 0xA (the table lists it masked).
        let slots = [0, 0xA, 0xB, 0];
        let s = lru.submit(50);
        lru.complete(s, marked(&[0, s, s.wrapping_sub(1), s], s, &slots));
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        let (key, r) = &wanted[0];
        assert_eq!(*key, 0xA);
        assert_eq!(r.flags, 4, "a full build, not an update");
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty(), "the title reads no postbuild of ours");
        assert!(matches!(r.geometries[0], OwnedGeometry::Aabbs { count: 2, start_address: 0x3000, .. }));
        assert!(lru.rebuilding.contains(&0xA));
        // Its build goes through the frame's budget like any other.
        let mut backlog = Backlog::new();
        backlog.push(*key, r.clone(), BlasJob::Build, 48);
        let mut budget = Budget::new(SMALL);
        budget.roll(51);
        assert_eq!(backlog.take(&mut budget).len(), 1);
        // The title asking for it itself first replaces what was evicted.
        lru.evict(0xA);
        lru.asked(&blas(0xA, 0), 60);
        let s = lru.submit(61);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty(), "the title's own build, nothing to build again");
        // Freed by the title: forgotten.
        lru.evict(0xA);
        lru.forget(|k| k == 0xA);
        let s = lru.submit(70);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
    }

    #[test]
    fn a_copy_is_built_again_from_its_sources_request() {
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.copied(0xC, 0xA, 2);
        lru.evict(0xC);
        let s = lru.submit(3);
        lru.complete(s, [0xC]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].1.dest_va, 0xC);
    }

    /// `VICTORY_HWRT_UNDER_PRESSURE`: at the card's budget the BLAS budget
    /// comes under what is live by what the card is over, never under the
    /// least and never up; with room it comes back a step a look; between,
    /// it stays. The spare pieces are all taken to be let go.
    #[test]
    fn the_blas_budget_follows_the_card_s_room() {
        const MB: u64 = 1 << 20;
        let (local, usual) = (8834 * MB, blas_budget(8834 * MB));
        // 9,499 MB in use of 8,834: 1,107 MB over 95 %; 660 MB live.
        assert_eq!(pressed_budget(usual, usual, 660 * MB, local, 9499 * MB), BLAS_BUDGET_LEAST);
        // 100 MB over: under what is live by that.
        let from = local / 100 * PRESSED_FROM;
        assert_eq!(pressed_budget(usual, usual, 660 * MB, local, from + 100 * MB), 560 * MB);
        // Never up while pressed, back a step with room, as it was between.
        assert_eq!(pressed_budget(400 * MB, usual, 660 * MB, local, from + MB), 400 * MB);
        assert_eq!(pressed_budget(400 * MB, usual, 300 * MB, local, 7000 * MB), 416 * MB);
        assert_eq!(pressed_budget(usual, usual, 300 * MB, local, 7000 * MB), usual);
        assert_eq!(pressed_budget(400 * MB, usual, 300 * MB, local, 8000 * MB), 400 * MB);
        assert_eq!(pressed_budget(400 * MB, usual, 300 * MB, 0, 0), usual);
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!((pool.give(1 << 20, 1), pool.give(2 << 20, 2)), (None, None));
        assert_eq!((pool.drain().len(), pool.free_bytes, pool.take(1 << 20)), (2, 0, None));
    }
}
