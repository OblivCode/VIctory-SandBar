//! `VICTORY_CARD_CENSUS=1` (off by default): what holds the card's memory
//! now, by kind, counted where the memory is asked for.
//!
//! The log's own sums (host textures, homes, the pools, hardware RT) left
//! about 2.2 GB of 9.5 unexplained on a 10 GB card that was 0.7 GB over its
//! budget (2026-12-06), and resources are made in some 130 places. So this
//! counts at the two calls all of them go through, whoever makes them (ours,
//! the upscaler's): the device's `CreateCommittedResource` and `CreateHeap`
//! entries point at wrappers here, which run the real call and hang a small
//! object of ours on what it made (`SetPrivateDataInterface`); D3D12 lets go
//! of that object when the resource or heap is destroyed, and the count goes
//! down then. Placed and reserved resources take no memory of their own:
//! their heaps are what is counted. Each is also counted by where it was
//! asked for (the callers' addresses, named when the line is written).
//!
//! The device's method table is the runtime's, shared by every device of the
//! process; two entries of it are changed once and stay changed.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CARD_CENSUS").is_ok_and(|v| v.trim() == "1"))
}

/// The kinds, those in the card's memory first ([`CARD`] of them).
const KINDS: [&str; 13] = [
    "heaps",
    "heaps the PC writes (GPU_UPLOAD)",
    "acceleration structure buffers",
    "buffers shaders write",
    "other buffers",
    "buffers the PC writes (GPU_UPLOAD)",
    "render targets",
    "depth textures",
    "textures shaders write",
    "other textures",
    "heaps",
    "upload buffers and textures",
    "read-back buffers",
];
const CARD: usize = 10;

/// Alive by kind: how many, their bytes, the bytes of those of 16 MiB or more.
static ALIVE: [[AtomicU64; 3]; KINDS.len()] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS.len()];
/// Alive by kind and size: how many.
static SIZES: Mutex<BTreeMap<(usize, u64), u32>> = Mutex::new(BTreeMap::new());
/// How many callers of a creation are kept.
const DEPTH: usize = 10;
/// Alive by kind and callers: how many, their bytes.
static SITES: Mutex<Option<HashMap<(usize, [usize; DEPTH]), (u32, u64)>>> = Mutex::new(None);
/// The runtime's own `CreateCommittedResource` and `CreateHeap`.
static REAL: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Whether a heap of this kind is the card's memory: 0 yes, 1 the card's
/// that the PC writes, 2 the PC's.
fn place(p: &D3D12_HEAP_PROPERTIES) -> usize {
    match p.Type {
        D3D12_HEAP_TYPE_DEFAULT => 0,
        D3D12_HEAP_TYPE_GPU_UPLOAD => 1,
        D3D12_HEAP_TYPE_CUSTOM if p.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 => 0,
        D3D12_HEAP_TYPE_CUSTOM if p.MemoryPoolPreference == D3D12_MEMORY_POOL_L0 => 2,
        // (A custom heap of an unknown pool: as the card's write-back kind is.)
        D3D12_HEAP_TYPE_CUSTOM => usize::from(p.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE) * 2,
        _ => 2,
    }
}

/// The kind of a committed resource.
fn kind_of(p: &D3D12_HEAP_PROPERTIES, d: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> usize {
    let buffer = d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    let has = |f: D3D12_RESOURCE_FLAGS| d.Flags.0 & f.0 != 0;
    match place(p) {
        2 if p.Type == D3D12_HEAP_TYPE_READBACK => 12,
        2 => 11,
        1 => 5,
        _ if buffer && state.0 & D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0 != 0 => 2,
        _ if buffer && has(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) => 3,
        _ if buffer => 4,
        _ if has(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) => 6,
        _ if has(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) => 7,
        _ if has(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) => 8,
        _ => 9,
    }
}

/// The callers of the wrapper this is called from.
fn callers() -> [usize; DEPTH] {
    let mut frames = [std::ptr::null_mut(); DEPTH];
    // SAFETY: room for `DEPTH` addresses.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(2, DEPTH as u32, frames.as_mut_ptr(), std::ptr::null_mut());
    }
    frames.map(|f| f as usize)
}

fn count_site(kind: usize, site: &[usize; DEPTH], bytes: u64, made: bool) {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let sites = sites.get_or_insert_with(HashMap::new);
    if made {
        let at = sites.entry((kind, *site)).or_default();
        at.0 += 1;
        at.1 += bytes;
    } else if let Some(at) = sites.get_mut(&(kind, *site)) {
        at.0 -= 1;
        at.1 -= bytes;
        if at.0 == 0 {
            sites.remove(&(kind, *site));
        }
    }
}

fn count(kind: usize, bytes: u64, made: bool) {
    let step = |a: &AtomicU64, by: u64| {
        if made {
            a.fetch_add(by, Ordering::Relaxed);
        } else {
            a.fetch_sub(by, Ordering::Relaxed);
        }
    };
    step(&ALIVE[kind][0], 1);
    step(&ALIVE[kind][1], bytes);
    if bytes >= 16 << 20 {
        step(&ALIVE[kind][2], bytes);
    }
    let mut sizes = SIZES.lock().unwrap_or_else(|e| e.into_inner());
    if made {
        *sizes.entry((kind, bytes)).or_default() += 1;
    } else if let Some(n) = sizes.get_mut(&(kind, bytes)) {
        *n -= 1;
        if *n == 0 {
            sizes.remove(&(kind, bytes));
        }
    }
}

/// What hangs on a resource or heap: gone with it.
#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    kind: usize,
    bytes: u64,
    site: [usize; DEPTH],
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            count(gone.kind, gone.bytes, false);
            count_site(gone.kind, &gone.site, gone.bytes, false);
        }
        left
    }
}

/// Counts `object`, just made, until it is destroyed.
///
/// # Safety
/// `object` is a live D3D12 object.
unsafe fn track(object: *mut c_void, kind: usize, bytes: u64, site: [usize; DEPTH]) {
    const KEY: GUID = GUID::from_u128(0x7b0e4c91_3a52_4d8e_9f06_c41d2e8a5b37);
    // SAFETY: the caller's.
    let Some(Ok(object)) = (unsafe { IUnknown::from_raw_borrowed(&object) }).map(|o| o.cast::<ID3D12Object>()) else {
        return;
    };
    count(kind, bytes, true);
    count_site(kind, &site, bytes, true);
    let notice = Box::into_raw(Box::new(Notice { methods: &NOTICE.0, references: AtomicU32::new(1), kind, bytes, site }));
    // SAFETY: a COM object of ours with one reference, which this drops (the
    // object takes its own; if it does not, the drop counts it out again).
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        let _ = object.SetPrivateDataInterface(&KEY, &notice);
    }
}

type Committed = unsafe extern "system" fn(
    *mut c_void,
    *const D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_FLAGS,
    *const D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES,
    *const D3D12_CLEAR_VALUE,
    *const GUID,
    *mut *mut c_void,
) -> HRESULT;
type Heap = unsafe extern "system" fn(*mut c_void, *const D3D12_HEAP_DESC, *const GUID, *mut *mut c_void) -> HRESULT;

unsafe extern "system" fn committed(
    this: *mut c_void,
    props: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the runtime's own entry, with the caller's arguments.
    let result = unsafe {
        let real: Committed = std::mem::transmute(REAL[0].load(Ordering::Relaxed));
        real(this, props, flags, desc, state, clear, iid, out)
    };
    // SAFETY: the caller's pointers, read after the call took them.
    unsafe {
        if result.is_ok()
            && !out.is_null()
            && !(*out).is_null()
            && let (Some(p), Some(d)) = (props.as_ref(), desc.as_ref())
        {
            let bytes = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                d.Width
            } else {
                ID3D12Device::from_raw_borrowed(&this).map_or(0, |device| device.GetResourceAllocationInfo(0, &[*d]).SizeInBytes)
            };
            track(*out, kind_of(p, d, state), bytes, callers());
        }
    }
    result
}

unsafe extern "system" fn heap(this: *mut c_void, desc: *const D3D12_HEAP_DESC, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: as in `committed`.
    unsafe {
        let real: Heap = std::mem::transmute(REAL[1].load(Ordering::Relaxed));
        let result = real(this, desc, iid, out);
        if result.is_ok()
            && !out.is_null()
            && !(*out).is_null()
            && let Some(d) = desc.as_ref()
        {
            track(*out, [0, 1, 10][place(&d.Properties)], d.SizeInBytes, callers());
        }
        result
    }
}

/// Points the device's two entries at the wrappers, once, when asked for.
/// Before anything is made with the device.
pub(crate) fn install(device: &ID3D12Device) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !on() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: a COM object begins with the address of its method table,
        // which is laid out as `ID3D12Device_Vtbl`; the two entries are made
        // writable for the two stores and put back as they were.
        unsafe {
            let table = *(device.as_raw() as *const *mut ID3D12Device_Vtbl);
            let entries = [&raw mut (*table).CreateCommittedResource as *mut usize, &raw mut (*table).CreateHeap as *mut usize];
            let ours = [committed as *const () as usize, heap as *const () as usize];
            let mut changed = 0;
            for ((entry, ours), real) in entries.into_iter().zip(ours).zip(&REAL) {
                let mut was = 0;
                if VirtualProtect(entry.cast(), size_of::<usize>(), PAGE_READWRITE, &mut was) == 0 {
                    continue;
                }
                real.store(entry.read(), Ordering::Release);
                entry.write(ours);
                VirtualProtect(entry.cast(), size_of::<usize>(), was, &mut was);
                changed += 1;
            }
            tracing::info!(changed, "card census on (VICTORY_CARD_CENSUS): committed resources and heaps are counted where they are made");
        }
    });
}

/// The line, with the memory lines.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let part = |range: std::ops::Range<usize>| {
        let mut sum = 0;
        let mut text = Vec::new();
        for k in range {
            let [n, bytes, big] = [0, 1, 2].map(|i| ALIVE[k][i].load(Ordering::Relaxed));
            sum += bytes;
            if n != 0 {
                text.push(format!("{} {n} {:.0} MB ({:.0} MB in pieces of 16 MiB or more)", KINDS[k], mb(bytes), mb(big)));
            }
        }
        (sum, text.join(", "))
    };
    let (card, on_card) = part(0..CARD);
    let (pc, in_pc) = part(CARD..KINDS.len());
    let mut sizes: Vec<((usize, u64), u32)> = SIZES.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(k, n)| (*k, *n)).collect();
    sizes.sort_by_key(|((_, bytes), n)| std::cmp::Reverse(bytes * u64::from(*n)));
    let largest: Vec<String> = sizes
        .iter()
        .take(16)
        .map(|((kind, bytes), n)| format!("{n} x {:.1} MB {}{}", mb(*bytes), KINDS[*kind], if *kind >= CARD { " (PC)" } else { "" }))
        .collect();
    tracing::info!(
        "card census (VICTORY_CARD_CENSUS; committed resources and heaps alive, as asked for of the device): in the card's memory \
         {:.0} MB: {on_card}; in the PC's memory {:.0} MB: {in_pc}; the most memory by size: {}",
        mb(card),
        mb(pc),
        largest.join(", ")
    );
    // By who asked: the innermost two callers of ours, by name.
    let sites: Vec<((usize, [usize; DEPTH]), (u32, u64))> =
        SITES.lock().unwrap_or_else(|e| e.into_inner()).iter().flatten().map(|(k, v)| (*k, *v)).collect();
    let mut names = crate::timeline::Names::new();
    let mut by: HashMap<(usize, String), (u32, u64)> = HashMap::new();
    for ((kind, stack), (n, bytes)) in sites {
        let mut parts: Vec<String> = Vec::new();
        for &address in stack.iter().take_while(|a| **a != 0) {
            let name = names.of(address);
            let plain = name.trim_start_matches('<').trim_start_matches("impl$").trim_start_matches(|c: char| c.is_ascii_digit());
            if ["std::", "core::", "alloc::", "windows_core::", "windows::"].iter().any(|p| plain.starts_with(p)) || name.contains("cardcensus::") {
                continue;
            }
            parts.push(name.replace("victory_gpu::", ""));
            if parts.len() == 2 {
                break;
            }
        }
        let at = by.entry((kind, parts.join(" < "))).or_default();
        at.0 += n;
        at.1 += bytes;
    }
    let mut by: Vec<((usize, String), (u32, u64))> = by.into_iter().collect();
    by.sort_by_key(|(_, (_, bytes))| std::cmp::Reverse(*bytes));
    let by: Vec<String> = by
        .iter()
        .take(28)
        .map(|((kind, site), (n, bytes))| format!("{:.0} MB in {n} {}{}: {site}", mb(*bytes), KINDS[*kind], if *kind >= CARD { " (PC)" } else { "" }))
        .collect();
    tracing::info!("card census, by who asked (the innermost two callers): {}", by.join("; "));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer's and a texture's kind by where its heap is and what it is for.
    #[test]
    fn kinds_by_heap_and_use() {
        let heap = |t| D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() };
        let buffer = |flags| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Flags: flags, ..Default::default() };
        let texture = |flags| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Flags: flags, ..Default::default() };
        let common = D3D12_RESOURCE_STATE_COMMON;
        let kind = |p, d, s| KINDS[kind_of(&p, &d, s)];
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_UPLOAD), buffer(D3D12_RESOURCE_FLAG_NONE), common), "upload buffers and textures");
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_READBACK), buffer(D3D12_RESOURCE_FLAG_NONE), common), "read-back buffers");
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_GPU_UPLOAD), buffer(D3D12_RESOURCE_FLAG_NONE), common), "buffers the PC writes (GPU_UPLOAD)");
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_DEFAULT), buffer(uav), D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE), "acceleration structure buffers");
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_DEFAULT), buffer(uav), common), "buffers shaders write");
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_DEFAULT), texture(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), common), "render targets");
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_DEFAULT), texture(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL), common), "depth textures");
        assert_eq!(kind(heap(D3D12_HEAP_TYPE_DEFAULT), texture(D3D12_RESOURCE_FLAG_NONE), common), "other textures");
    }

    /// What is made is counted until it goes.
    #[test]
    fn counted_while_alive() {
        let before = ALIVE[4][1].load(Ordering::Relaxed);
        count(4, 32 << 20, true);
        assert_eq!(ALIVE[4][1].load(Ordering::Relaxed) - before, 32 << 20);
        count(4, 32 << 20, false);
        assert_eq!(ALIVE[4][1].load(Ordering::Relaxed), before);
    }
}
