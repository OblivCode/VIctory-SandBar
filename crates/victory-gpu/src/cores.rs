//! Which processors our own threads run on, where a processor has two kinds
//! of cores, and the whole process where it has two sizes of last-level cache
//! (`VICTORY_CACHE_CORES`). `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this). Once the title
//! pins its threads, ours are placed beside them ([`decide`]); that idea is
//! from Biskwit/VIctory-reloaded d923220, GPL-3.0-or-later.

/// A processor set of group 0: its id, efficiency class (higher is faster),
/// logical processor, physical core index and scheduling class (higher is
/// faster; 0 where Windows does not say).
struct SetRecord {
    id: u32,
    class: u8,
    lp: u8,
    core: u8,
    sched: u8,
}

/// The system's processor sets of group 0 ([`SetRecord`]).
fn cpu_set_records() -> Vec<SetRecord> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is); the
        // scheduling class is the low byte of a field that is all zeros
        // where Windows does not fill it.
        let (set, sched) = unsafe { (&info.Anonymous.CpuSet, info.Anonymous.CpuSet.Anonymous2.SchedulingClass) };
        if set.Group == 0 {
            sets.push(SetRecord { id: set.Id, class: set.EfficiencyClass, lp: set.LogicalProcessorIndex, core: set.CoreIndex, sched });
        }
        at += info.Size as usize;
    }
    sets
}

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster), its logical processor and its physical core index.
fn cpu_sets() -> Vec<(u32, u8, u8, u8)> {
    cpu_set_records().iter().map(|r| (r.id, r.class, r.lp, r.core)).collect()
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets of the fastest class from logical processor `from` on, if there
/// are slower ones too.
fn fast_from(sets: &[(u32, u8, u8, u8)], from: u8) -> Vec<u32> {
    let classes: Vec<(u32, u8)> = sets.iter().map(|c| (c.0, c.1)).collect();
    let fast = fast_of(&classes);
    sets.iter().filter(|c| c.2 >= from && fast.contains(&c.0)).map(|c| c.0).collect()
}

/// Group 0's last-level caches: the logical processors under each (a mask)
/// and its bytes.
fn last_level_caches() -> Vec<(usize, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        CACHE_RELATIONSHIP, GetLogicalProcessorInformationEx, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let (start, bytes) = (buffer.as_ptr().cast::<u8>(), bytes as usize);
    // A record is shorter than its type (a union of the kinds): its fields are read one by one.
    let body = std::mem::offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
    let mut caches: Vec<(u8, usize, u32)> = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + body <= bytes {
        // SAFETY: a record's relationship and size, inside the buffer.
        let (relationship, size) = unsafe { (start.add(at).cast::<i32>().read_unaligned(), start.add(at + 4).cast::<u32>().read_unaligned() as usize) };
        if size == 0 || at + size > bytes {
            break;
        }
        if relationship == RelationCache && size >= body + size_of::<CACHE_RELATIONSHIP>() {
            // SAFETY: a cache's record, whole inside the buffer; its first mask.
            let (cache, mask) = unsafe {
                let cache = start.add(at + body).cast::<CACHE_RELATIONSHIP>().read_unaligned();
                (cache, cache.Anonymous.GroupMask)
            };
            if mask.Group == 0 {
                caches.push((cache.Level, mask.Mask, cache.CacheSize));
            }
        }
        at += size;
    }
    let last = caches.iter().map(|c| c.0).max().unwrap_or(0);
    caches.into_iter().filter(|c| c.0 == last).map(|c| (c.1, c.2)).collect()
}

/// The sets (id, logical processor) under the largest last-level cache, if
/// others have a smaller one: the half with 3D V-Cache of a processor that has it on one only.
fn big_cache_of(sets: &[(u32, u8)], caches: &[(usize, u32)]) -> Vec<u32> {
    let most = caches.iter().map(|c| c.1).max().unwrap_or(0);
    let under = caches.iter().filter(|c| c.1 == most).fold(0usize, |all, c| all | c.0);
    let big: Vec<u32> = sets.iter().filter(|s| u32::from(s.1) < usize::BITS && under >> s.1 & 1 != 0).map(|s| s.0).collect();
    if big.len() == sets.len() { Vec::new() } else { big }
}

/// The ids of `sets` (id, class, logical processor, core index) under the largest of `caches` (mask, bytes) and the others,
/// where all cores are of one class and that part has 16 or more and no fewer than the rest (3D V-Cache).
fn split(sets: &[(u32, u8, u8, u8)], caches: &[(usize, u32)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
    if !fast_of(&classes).is_empty() {
        return None;
    }
    let places: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.2)).collect();
    let big = big_cache_of(&places, caches);
    let rest: Vec<u32> = places.iter().map(|p| p.0).filter(|id| !big.contains(id)).collect();
    (big.len() >= 16 && big.len() >= rest.len()).then_some((big, rest))
}

/// How the submitting thread is placed on a dual-CCD V-Cache processor
/// (`VICTORY_SUBMIT_CORE`: `1` (default) = own dedicated physical core on the V-Cache half,
/// `0` = share all V-Cache cores, `ccd1` = dedicated physical core on the frequency half).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubmitCore {
    Off,
    VcacheCore,
    OtherCore,
}

fn submit_core_mode() -> SubmitCore {
    static MODE: std::sync::OnceLock<SubmitCore> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SUBMIT_CORE").ok().as_deref().map(str::trim) {
        Some("0") => SubmitCore::Off,
        Some("ccd1") | Some("other") => SubmitCore::OtherCore,
        _ => SubmitCore::VcacheCore,
    })
}

/// Splits one dedicated physical core (its primary logical processor's CPU set id)
/// out of `group` (removing both SMT siblings of that physical core from the remainder).
fn carve_core(sets: &[(u32, u8, u8, u8)], group: &[u32]) -> Option<(u32, Vec<u32>)> {
    let &(primary_id, _, _, core_idx) = sets.iter().find(|s| group.contains(&s.0))?;
    let others: Vec<u32> = sets
        .iter()
        .filter(|s| group.contains(&s.0) && s.3 != core_idx)
        .map(|s| s.0)
        .collect();
    (!others.is_empty()).then_some((primary_id, others))
}

/// The part under the larger cache and the rest, where all cores are of one
/// class and that part has `least` logical processors or more and no fewer
/// than the rest ([`split`] asks 16; a 7900X3D's halves have 12).
fn split_from(sets: &[(u32, u8, u8, u8)], caches: &[(usize, u32)], least: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
    if !fast_of(&classes).is_empty() {
        return None;
    }
    let places: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.2)).collect();
    let big = big_cache_of(&places, caches);
    let rest: Vec<u32> = places.iter().map(|p| p.0).filter(|id| !big.contains(id)).collect();
    (big.len() >= least && !rest.is_empty() && big.len() >= rest.len()).then_some((big, rest))
}

/// `VICTORY_THIN_CORES=other` (off by default): the threads that translate
/// lists (`victory-list-*`) run on the half without the larger cache, on a
/// processor with 3D V-Cache on one half (8 or more logical processors each),
/// and the title's threads keep every core: the cache half is mostly the
/// game's, and its threads do not find our translators on its cores. The
/// whole process on one half (`VICTORY_CACHE_CORES=1`) left the title short
/// of processors; this leaves it all of them.
fn keep_translators_off_the_cache(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    let Some(rest) = thin_rest() else {
        return;
    };
    // SAFETY: our own thread and a list of the system's own set ids.
    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), rest.as_ptr(), rest.len() as u32) } == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "a translator could not be kept off the cache half");
    }
}

/// The sets [`keep_translators_off_the_cache`] keeps the translators on, where
/// `VICTORY_THIN_CORES=other` and there are two halves.
fn thin_rest() -> Option<&'static [u32]> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_THIN_CORES").is_ok_and(|v| v.trim() == "other")) {
        return None;
    }
    static HALVES: std::sync::OnceLock<Option<(Vec<u32>, Vec<u32>)>> = std::sync::OnceLock::new();
    HALVES
        .get_or_init(|| {
            let h = split_from(&cpu_sets(), &last_level_caches(), 8);
            match &h {
                Some((big, rest)) => tracing::info!(cache = big.len(), other = rest.len(), "list translators on the half without the larger cache (VICTORY_THIN_CORES=other)"),
                None => tracing::info!("VICTORY_THIN_CORES=other: no half with a larger cache found; translators left to the scheduler"),
            }
            h
        })
        .as_ref()
        .map(|(_, rest)| rest.as_slice())
}

/// This PC's [`split`].
fn halves() -> Option<&'static (Vec<u32>, Vec<u32>)> {
    static HALVES: std::sync::OnceLock<Option<(Vec<u32>, Vec<u32>)>> = std::sync::OnceLock::new();
    HALVES.get_or_init(|| split(&cpu_sets(), &last_level_caches())).as_ref()
}

/// Whether [`place_process`] put the process on one half.
static PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Reserved CPU set id for `victory-submit` when [`submit_core_mode`] carves a dedicated core.
static SUBMIT_SET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Default CPU sets actually given to the process (for tests).
static PROCESS_SETS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();

/// The whole process, the title's threads too, on the part with the larger cache ([`halves`]),
/// with `VICTORY_CACHE_CORES=1` (off by default), unless the process was started with an
/// affinity mask.
///
/// Off by default: on a 9950X3D with an RTX 5080 (Series X, 1440p, DLSS Performance, RT off,
/// `main` at `923e38c`, the prologue's cutscenes then a minute on Jason's boat, runs
/// alternating in one afternoon), placed: median 27.9 / 28.8 / 24.9 fps, cutscenes 36.2 / 40.2 /
/// 34.9, the boat 43.2 / 43.2 / 41.1; not placed: median 38.8 / 37.9, cutscenes 53.1 / 54.0, the
/// boat 39.3 / 39.0. The boat gains about 9 %, the rest loses more: the title's threads, which
/// stream and animate in cutscenes, are short of processors on one half.
pub(crate) fn place_process() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask, SetProcessDefaultCpuSets};
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some((big, rest)) = halves() else {
            tracing::info!("no larger cache on a part of 16 logical processors or more: the process is not placed");
            carve_submit_core_alone();
            start_background_sweep();
            return;
        };
        let sets = cpu_sets();
        let mode = submit_core_mode();
        let (proc_sets, carved) = match mode {
            SubmitCore::VcacheCore => match carve_core(&sets, big) {
                Some((id, others)) => (others, Some(id)),
                None => (big.clone(), None),
            },
            SubmitCore::OtherCore => (big.clone(), carve_core(&sets, rest).map(|(id, _)| id)),
            SubmitCore::Off => (big.clone(), None),
        };
        let lps = sets.iter().filter(|s| proc_sets.contains(&s.0)).fold(0usize, |m, s| m | 1 << s.2);
        let every = sets.iter().fold(0usize, |m, s| m | 1 << s.2);
        let on = format!("{lps:#x}");
        if std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "1") {
            tracing::info!(on, "the process is not put on the logical processors under the larger cache (VICTORY_CACHE_CORES=1: it is)");
            start_background_sweep();
            return;
        }
        let (mut ours, mut all) = (0usize, 0usize);
        // SAFETY: this process's own masks.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) } != 0 && ours & every != every {
            tracing::warn!(on, mask = %format!("{ours:#x}"), "the process was started with an affinity mask: it is not placed");
            return;
        }
        // SAFETY: our own process and a list of the system's own set ids.
        if unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), proc_sets.as_ptr(), proc_sets.len() as u32) } == 0 {
            tracing::warn!(error = %std::io::Error::last_os_error(), "the process could not be put on the larger cache's processors");
            return;
        }
        let _ = PROCESS_SETS.set(proc_sets);
        if let Some(id) = carved {
            SUBMIT_SET.store(id, std::sync::atomic::Ordering::Release);
        }
        PLACED.store(true, std::sync::atomic::Ordering::Release);
        tracing::info!(
            on,
            others = rest.len(),
            submit_core = ?mode,
            submit_set = carved.unwrap_or(0),
            "the process runs on the logical processors under the larger cache, pipeline makers, DirectStorage and the runtime's background compiles on the others (VICTORY_CACHE_CORES=1)"
        );
        let watch = std::thread::Builder::new().name("victory-cores".to_owned()).spawn(|| {
            keep_off_the_frames_cores("victory-cores");
            loop {
                keep_runtime_compiles_off_the_frames_cores();
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        });
        if let Err(error) = watch {
            tracing::warn!(%error, "the runtime's background compiles stay on the frames' cores");
        }
    });
}

/// Where the process is not put on one half ([`place_process`]): on a processor of one core class
/// with two logical processors a core and six cores or more, one physical core (both its logical
/// processors) is kept for `victory-submit` alone, every other thread of the process off it, as
/// [`SubmitCore::VcacheCore`] does on a V-Cache half. The frame waits for that one thread; with an
/// SMT sibling running the title's or the translating threads it ran slower (Ryzen 7 H 260, 8 cores,
/// 16 threads: the submitting thread 50 ms a frame, the card idle behind it 16-63 ms).
/// The last core is taken (core 0 takes most interrupts). Off unless `VICTORY_SUBMIT_CORE_ALONE=1`
/// (and never with `VICTORY_SUBMIT_CORE=0`): on that laptop, median fps 19.0 with it against 19.6
/// without (one run each, inside the run-to-run noise of about 1.5 fps), 20.2-20.5 with it and
/// `VICTORY_WAIT_SPIN=500`; not shown to help yet.
fn carve_submit_core_alone() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask, SetProcessDefaultCpuSets};
    if submit_core_mode() == SubmitCore::Off || std::env::var_os("VICTORY_SUBMIT_CORE_ALONE").is_none_or(|v| v != "1") {
        return;
    }
    let sets = cpu_sets();
    let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
    // Two kinds of cores: the submitting thread is kept on the fast ones already.
    if !fast_of(&classes).is_empty() {
        return;
    }
    let mut cores: Vec<u8> = sets.iter().map(|s| s.3).collect();
    cores.sort_unstable();
    cores.dedup();
    if cores.len() < 6 || sets.len() < cores.len() * 2 {
        tracing::info!(cores = cores.len(), logical = sets.len(), "no core kept for the submitting thread: fewer than six cores, or no SMT");
        return;
    }
    let core = *cores.last().expect("six cores or more");
    let Some(&(id, ..)) = sets.iter().filter(|s| s.3 == core).min_by_key(|s| s.2) else { return };
    let others: Vec<u32> = sets.iter().filter(|s| s.3 != core).map(|s| s.0).collect();
    let every = sets.iter().fold(0usize, |m, s| m | 1 << s.2);
    let (mut ours, mut all) = (0usize, 0usize);
    // SAFETY: this process's own masks.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) } != 0 && ours & every != every {
        tracing::warn!(mask = %format!("{ours:#x}"), "the process was started with an affinity mask: no core kept for the submitting thread");
        return;
    }
    // SAFETY: our own process and a list of the system's own set ids.
    if unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), others.as_ptr(), others.len() as u32) } == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "no core kept for the submitting thread: the process's sets were refused");
        return;
    }
    let _ = PROCESS_SETS.set(others);
    SUBMIT_SET.store(id, std::sync::atomic::Ordering::Release);
    SUBMIT_ALONE.store(true, std::sync::atomic::Ordering::Release);
    tracing::info!(core, set = id, "a physical core kept for the submitting thread alone, every other thread off it (VICTORY_SUBMIT_CORE_ALONE=1)");
}

/// Whether [`carve_submit_core_alone`] kept a core for the submitting thread.
static SUBMIT_ALONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The runtime's "D3D Background Thread"s (shaders compiled again, for minutes after pipelines are
/// made or loaded) on the other half too: as threads of the process they take its default sets.
fn keep_runtime_compiles_off_the_frames_cores() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadDescription, OpenThread, SetThreadSelectedCpuSets, THREAD_QUERY_LIMITED_INFORMATION,
        THREAD_SET_LIMITED_INFORMATION,
    };
    static MOVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some((_, rest)) = placed() else { return };
    let mut moved = 0;
    // SAFETY: a snapshot of our own, walked with a sized entry; handles opened here are closed, names freed as asked.
    unsafe {
        let own = GetCurrentProcessId();
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            let thread = if entry.th32OwnerProcessID == own {
                OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, entry.th32ThreadID)
            } else {
                std::ptr::null_mut()
            };
            if !thread.is_null() {
                let mut name = std::ptr::null_mut();
                if GetThreadDescription(thread, &mut name) >= 0 && !name.is_null() {
                    let len = (0..).take_while(|&i| *name.add(i) != 0).count();
                    let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
                    LocalFree(name.cast());
                    if text.starts_with("D3D") && text.to_lowercase().contains("background") {
                        moved += usize::from(SetThreadSelectedCpuSets(thread, rest.as_ptr(), rest.len() as u32) != 0);
                    }
                }
                CloseHandle(thread);
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    if moved > MOVED.swap(moved, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(threads = moved, "the runtime's background compiles run on the half the frames' are not on");
    }
}

/// The half the process was put on and the other one; `None` where it was not put on one.
fn placed() -> Option<&'static (Vec<u32>, Vec<u32>)> {
    halves().filter(|_| PLACED.load(std::sync::atomic::Ordering::Relaxed))
}

/// Asks the system to run the calling thread, one below the frame's in priority (a pipeline maker, DirectStorage's,
/// streaming): a background thread, on the background set ([`Machine::background`]: the domains other than home, else
/// the slower cores, else where it is) and placed again when that changes ([`sweep_background`]); on the half the
/// process was not put on where it was ([`place_process`]). Parking goes before it.
pub(crate) fn keep_off_the_frames_cores(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, SetThreadSelectedCpuSets};
    let Some((_, rest)) = placed() else {
        // SAFETY: plain query of the calling thread.
        let id = unsafe { GetCurrentThreadId() };
        let mut asked = BACKGROUND.lock().unwrap_or_else(|e| e.into_inner());
        if !asked.contains(&id) {
            asked.push(id);
        }
        drop(asked);
        let set = background_now();
        if set != 0 {
            let ids = Machine::here().ids(set);
            // SAFETY: our own thread and a list of the system's own set ids.
            if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) } == 0 {
                tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be put on the background set");
            }
        }
        return;
    };
    // SAFETY: our own thread and a list of the system's own set ids.
    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), rest.as_ptr(), rest.len() as u32) } == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept off the frames' cores");
    }
}

/// `VICTORY_PIPELINE_FAST_CORES=n`: a pipeline worker making one that took
/// 10 s or more before (the slow list's time) is kept on the fast cores from
/// logical processor `n` on while it makes it, and let go after; the `n`
/// below it are left to other programs. Unset: off. A program that takes
/// minutes to translate can otherwise end up on a slow core.
pub(crate) fn hold_long_on_fast_cores() -> bool {
    long_from().is_some()
}

fn long_from() -> Option<u8> {
    static FROM: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        let v = std::env::var("VICTORY_PIPELINE_FAST_CORES").ok()?;
        v.trim().parse().ok()
    })
}

/// Keeps the calling thread on those cores (`hold`), or puts it back where
/// [`keep_off_the_frames_cores`] had it.
pub(crate) fn hold_on_fast_cores(hold: bool) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    static FAST: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    let fast = FAST.get_or_init(|| {
        let from = long_from().unwrap_or(0);
        let mut fast = fast_from(&cpu_sets(), from);
        if let Some((_, rest)) = placed() {
            fast.retain(|id| rest.contains(id));
        }
        tracing::info!(fast = fast.len(), from, "long pipelines are kept on the fast cores");
        fast
    });
    if fast.is_empty() {
        return;
    }
    let back = placed().map(|h| &h.1);
    let (list, n) = match (hold, back) {
        (true, _) => (fast.as_ptr(), fast.len() as u32),
        (false, Some(rest)) => (rest.as_ptr(), rest.len() as u32),
        (false, None) => (std::ptr::null(), 0),
    };
    // SAFETY: our own thread and a list of the system's own set ids (or none,
    // which clears the selection).
    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), list, n) } == 0 {
        tracing::warn!(hold, error = %std::io::Error::last_os_error(), "the pipeline worker's processors could not be set");
    }
}

/// The logical processors [`keep_off_the_frames_cores`] puts a thread on: the other half where
/// the process was placed, else all of them.
pub(crate) fn off_the_frames_cores() -> usize {
    placed().map_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()), |h| h.1.len())
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1 (the default): the threads a
/// frame waits for one by one; 2: the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made). Shared workers stay on the scheduler by default so hybrid CPUs can
/// use their slower cores instead of crowding the fastest class.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Places the single submitting thread (`victory-submit`): on a dual-CCD V-Cache processor
/// with [`SubmitCore::VcacheCore`] / [`SubmitCore::OtherCore`], gives it its own dedicated
/// physical core (no SMT sibling contention) and `THREAD_PRIORITY_HIGHEST` (unless
/// `VICTORY_SUBMIT_PRIORITY` overrides it).
pub(crate) fn keep_submit_core(what: &str) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets, THREAD_PRIORITY_ABOVE_NORMAL,
        THREAD_PRIORITY_HIGHEST,
    };
    select_fast_cores(what, 1);
    let prio = match std::env::var("VICTORY_SUBMIT_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
        Some(p) => p.clamp(-2, 2),
        None => {
            if PLACED.load(std::sync::atomic::Ordering::Acquire) || SUBMIT_ALONE.load(std::sync::atomic::Ordering::Acquire) {
                THREAD_PRIORITY_HIGHEST
            } else {
                THREAD_PRIORITY_ABOVE_NORMAL
            }
        }
    };
    // SAFETY: our own thread.
    unsafe { SetThreadPriority(GetCurrentThread(), prio) };
    let id = SUBMIT_SET.load(std::sync::atomic::Ordering::Acquire);
    if id != 0 {
        let ids = [id];
        // SAFETY: our own thread and a valid system CPU set id.
        if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), 1) } != 0 {
            tracing::info!(what, set = id, priority = prio, "submitting thread placed on dedicated core (VICTORY_SUBMIT_CORE)");
        } else {
            tracing::warn!(what, error = %std::io::Error::last_os_error(), "could not pin submitting thread to dedicated core");
        }
    }
    // (With a core of its own it stays there: [`place`] leaves it.)
    remember(Role::Submit, what);
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection holds
/// unless its processors are parked.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// `VICTORY_LIST_PRIORITY` (`-2..=2`) if set; else `BELOW_NORMAL` when placed
/// on one V-Cache CCD, or `helper_prio` (`VICTORY_HELPER_PRIORITY`) otherwise.
fn list_priority_for(is_placed: bool, override_val: Option<&str>, helper_prio: Option<i32>) -> Option<i32> {
    if let Some(p) = override_val.and_then(|v| v.trim().parse::<i32>().ok()) {
        return Some(p.clamp(-2, 2));
    }
    if is_placed {
        Some(windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL)
    } else {
        helper_prio
    }
}

/// Priority and core selection for command-list translators (`victory-list-*`).
/// When placed on one V-Cache CCD, inherits its CPU sets and yields via `BELOW_NORMAL`.
pub(crate) fn keep_list_worker(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    select_fast_cores(what, 3);
    keep_translators_off_the_cache(what);
    let env = std::env::var("VICTORY_LIST_PRIORITY").ok();
    let placed_now = PLACED.load(std::sync::atomic::Ordering::Acquire);
    if let Some(priority) = list_priority_for(placed_now, env.as_deref(), helper_priority()) {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "list translator priority (VICTORY_LIST_PRIORITY)");
    }
    remember(Role::List, what);
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). On a placed V-Cache CCD, [`keep_list_worker`] overrides list
/// translators to `BELOW_NORMAL` so they yield to submit helpers and title work.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    select_fast_cores(what, from);
    remember(Role::Helper(from), what);
}

/// The sets of the fast cores ([`fast_of`]; none where all are alike), and how
/// many sets there are.
fn fast_cores() -> &'static (Vec<u32>, usize) {
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    FAST.get_or_init(|| {
        let sets = cpu_sets();
        let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
        (fast_of(&classes), sets.len())
    })
}

fn select_fast_cores(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() < from {
        return;
    }
    let (fast, of) = fast_cores();
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

// Our threads placed beside the title's. The idea, an HLE
// SetThreadGroupAffinity telling this side which logical processors the
// title pins its threads to, and our list translators and submitting thread
// put on the processors it leaves, is from Biskwit/VIctory-reloaded d923220,
// GPL-3.0-or-later. Here it decides by itself, from what the machine is and
// what the title pins, with no switch.
//
// The title pins its threads as on the console's eight cores: its busiest
// workers to 0-7, most of the rest to 8-12 or 8-13, one at "time critical"
// to 13 alone (masks 0xff, 0x1f00, 0x3f00, 0x2000, 0x3fff; the same on an
// i9-13900K there and, but 0x3f00, on a Ryzen 9 7900X3D here, 2026-12-03).
// Our own threads ran wherever the system put them, beside its threads.
// There, with the translators on the slow cores it leaves and the submitting
// thread on the fast core it leaves: the submitting thread 27.3-28.6 ms a
// frame and 31.2-33.3 fps, against 28.7-29.6 ms and 30.9-31.7 fps in three
// runs before (i9-13900K + RTX 5090, Series X profile, the opening cutscene).
//
// One model of the machine ([`Machine`]) and one policy ([`decide`]) for every
// processor, desktop or laptop, one kind of core or two or three:
//
// - Each logical processor has a cache domain (the last-level cache it shares;
//   none for low-power cores outside it, as Meteor Lake's and Lunar Lake's
//   LP E-cores), a speed rank (efficiency class, then scheduling class) and
//   its SMT sibling (the other processor of its core).
// - The home domain is the fastest cores' domain with the largest cache: 3D
//   V-Cache is that, never a ratio of sizes across kinds of cores (a Ryzen AI 9
//   HX 370's Zen 5 cores have 16 MB, its Zen 5c cores 8 MB: two kinds, the Zen 5
//   one is home because it is the faster). Among domains alike, the one where
//   the title's 14 processors leave a fast core free (the submitting thread's).
// - Three tiers of threads. Critical: the title's threads, the submitting
//   thread and the helpers a frame waits for one by one, at home on the fast
//   cores, the submitting thread on a whole core (no title thread on its SMT
//   sibling) where one can be had. Near: the list translators, which the line
//   of submissions waits for, at home where room is left, else beside it
//   (Intel's E-cores share the P-cores' cache; an AMD hybrid's slower cores
//   have their own), else on the home cores but the submitting thread's: a
//   cache of the same kind on another CCD costs more in the way between than
//   its free cores gain (7900X3D, below). Background: pipeline makers,
//   streaming, the runtime's background compiles, keep RAM, logs, never at home
//   where there is another domain, else on the slower cores, else left to the
//   scheduler at their own lower priorities.
// - Under 16 logical processors nothing is kept for anyone: no core taken
//   from the title, our threads not narrowed beside it; priorities (the
//   submitting thread above normal, its helpers raised) do the work, and the
//   list translators are fewer ([`list_workers`]).
// - About 10 s into the world, the title's threads' processor time
//   ([`refine`], `victory-hle` measures it): the busiest at home, the quiet
//   ones elsewhere, where its 14 processors do not fit in the home domain.

/// How many of its processors the title pins its threads to: its 0-13, which
/// `victory-hle` maps onto the host's, fastest first ([`Machine::order`]).
const TITLE_PROCESSORS: usize = 14;

/// Below this many logical processors, nothing is kept for one thread
/// ([`Machine::small`]).
const SMALL: usize = 16;

/// A logical processor of group 0: its set id, its number, its physical core
/// index, its efficiency class (higher is faster), its scheduling class
/// (higher is faster, where Windows says; 0 where not) and the last-level
/// cache it is under (an index into [`Machine::caches`]; none for a processor
/// under no cache of that level, a low-power core outside the main one).
#[derive(Clone, Copy, Debug)]
struct Lp {
    id: u32,
    lp: u8,
    core: u8,
    class: u8,
    sched: u8,
    cache: Option<usize>,
}

impl Lp {
    fn bit(&self) -> u64 {
        if self.lp < 64 { 1 << self.lp } else { 0 }
    }
}

/// What this machine is: its logical processors (those the process may run
/// on), and its last-level caches (the logical processors under each, a bit
/// each, and their bytes).
#[derive(Debug)]
struct Machine {
    lps: Vec<Lp>,
    caches: Vec<(u64, u32)>,
}

impl Machine {
    /// This PC's, read once, as far as the process's affinity mask lets it
    /// run: a process started with fewer processors (`start /affinity`, Task
    /// Manager) is placed as a machine of those alone.
    fn here() -> &'static Machine {
        static HERE: std::sync::OnceLock<Machine> = std::sync::OnceLock::new();
        HERE.get_or_init(|| {
            let records = cpu_set_records();
            let sets: Vec<(u32, u8, u8, u8)> = records.iter().map(|r| (r.id, r.class, r.lp, r.core)).collect();
            let mut m = Machine::of(&sets, &last_level_caches());
            for l in &mut m.lps {
                l.sched = records.iter().find(|r| r.id == l.id).map_or(0, |r| r.sched);
            }
            m.within(process_mask())
        })
    }

    /// From [`cpu_sets`] and [`last_level_caches`]. With no cache known at
    /// all, every processor is under one of no size.
    fn of(sets: &[(u32, u8, u8, u8)], caches: &[(usize, u32)]) -> Machine {
        let mut caches: Vec<(u64, u32)> = caches.iter().map(|c| (c.0 as u64, c.1)).collect();
        if caches.is_empty() {
            caches.push((sets.iter().filter(|s| s.2 < 64).fold(0, |m, s| m | 1 << s.2), 0));
        }
        let lps = sets
            .iter()
            .map(|s| Lp {
                id: s.0,
                lp: s.2,
                core: s.3,
                class: s.1,
                sched: 0,
                cache: caches.iter().position(|c| s.2 < 64 && c.0 >> s.2 & 1 != 0),
            })
            .collect();
        Machine { lps, caches }
    }

    /// Only the processors of `mask` (none: all).
    fn within(mut self, mask: u64) -> Machine {
        if mask != 0 && self.lps.iter().any(|l| l.bit() & mask != 0) {
            self.lps.retain(|l| l.bit() & mask != 0);
            for c in &mut self.caches {
                c.0 &= mask;
            }
        }
        self
    }

    fn all(&self) -> u64 {
        self.lps.iter().fold(0, |m, l| m | l.bit())
    }

    fn mask(&self, keep: impl Fn(&Lp) -> bool) -> u64 {
        self.lps.iter().filter(|l| keep(l)).fold(0, |m, l| m | l.bit())
    }

    /// The fastest efficiency class.
    fn best(&self) -> u8 {
        self.lps.iter().map(|l| l.class).max().unwrap_or(0)
    }

    /// The logical processors of the fastest class (all where they are alike).
    fn fast(&self) -> u64 {
        let best = self.best();
        self.mask(|l| l.class == best)
    }

    fn core(&self, core: u8) -> u64 {
        self.mask(|l| l.core == core)
    }

    fn under(&self, cache: usize) -> u64 {
        self.mask(|l| l.cache == Some(cache))
    }

    /// The processors under no last-level cache (low-power cores).
    fn bare(&self) -> u64 {
        self.mask(|l| l.cache.is_none())
    }

    fn bytes(&self, cache: usize) -> u32 {
        self.caches.get(cache).map_or(0, |c| c.1)
    }

    fn ids(&self, mask: u64) -> Vec<u32> {
        self.lps.iter().filter(|l| mask & l.bit() != 0).map(|l| l.id).collect()
    }

    /// The caches some processor here is under.
    fn domains(&self) -> Vec<usize> {
        let mut d: Vec<usize> = self.lps.iter().filter_map(|l| l.cache).collect();
        d.sort_unstable();
        d.dedup();
        d
    }

    /// Too few processors to keep any for one thread ([`SMALL`]).
    fn small(&self) -> bool {
        self.lps.len() < SMALL
    }

    /// The logical processors fastest first, the order `victory-hle` gives
    /// the title's processors in: by efficiency class; within one, the larger
    /// cache first (then the lower-numbered), processors under none last; then
    /// by number, so that SMT siblings stay side by side.
    fn order(&self) -> Vec<u8> {
        self.order_with(title_spread())
    }

    /// [`Self::order`]; with `spread` ([`title_spread`]), within a class and
    /// a cache each core's first processor comes before any core's second.
    fn order_with(&self, spread: bool) -> Vec<u8> {
        let first = |c: usize| self.lps.iter().filter(|l| l.cache == Some(c)).map(|l| l.lp).min().unwrap_or(0);
        let second = |l: &Lp| spread && self.lps.iter().any(|o| o.core == l.core && o.lp < l.lp);
        let rank = |c: Option<usize>| match c {
            Some(c) => (false, std::cmp::Reverse(self.bytes(c)), first(c)),
            None => (true, std::cmp::Reverse(0), 0),
        };
        let mut lps = self.lps.clone();
        lps.sort_by_key(|l| (std::cmp::Reverse(l.class), rank(l.cache), second(l), l.lp));
        lps.iter().map(|l| l.lp).collect()
    }

    /// The processors the title's 14 land on ([`Self::order`]).
    fn cover(&self) -> u64 {
        self.order().iter().take(TITLE_PROCESSORS).filter(|&&p| p < 64).fold(0, |m, &p| m | 1 << p)
    }

    /// The cores whose processors are all of `mask` (one each, by the core).
    fn cores_in(&self, mask: u64) -> Vec<u8> {
        let mut cores: Vec<u8> =
            self.lps.iter().filter(|l| l.bit() & mask != 0).map(|l| l.core).filter(|&c| self.core(c) & !mask == 0).collect();
        cores.sort_unstable();
        cores.dedup();
        cores
    }

    /// Whether a whole core of `mask` is outside `taken`.
    fn free_core(&self, mask: u64, taken: u64) -> bool {
        self.cores_in(mask).iter().any(|&c| self.core(c) & taken == 0)
    }

    /// The home domain: of the caches the fastest cores are under, the
    /// largest; among those alike, one where the title's processors leave a
    /// fast core free, then the first. `None` where the fastest cores are
    /// under none.
    fn home(&self) -> Option<usize> {
        let (best, cover, fast) = (self.best(), self.cover(), self.fast());
        let first = |c: usize| self.lps.iter().filter(|l| l.cache == Some(c)).map(|l| l.lp).min().unwrap_or(0);
        self.domains()
            .into_iter()
            .filter(|&c| self.lps.iter().any(|l| l.cache == Some(c) && l.class == best))
            .max_by_key(|&c| (self.bytes(c), self.free_core(self.under(c) & fast, cover), std::cmp::Reverse(first(c))))
    }

    /// The home domain's processors (all where there is none).
    fn home_bits(&self) -> u64 {
        self.home().map_or(self.all(), |c| self.under(c))
    }

    /// The home domain's fastest processors.
    fn home_fast(&self) -> u64 {
        self.home_bits() & self.fast()
    }

    /// The core kept off the title's threads for the submitting thread: the
    /// last of the home domain's fast cores, where the title's processors
    /// cover every one of them and there are four or more (so that it keeps
    /// three); none on a small machine, or where it leaves one free (an
    /// i9-13900K, an eight-core Ryzen, a 7950X3D).
    fn kept_off_title(&self) -> u64 {
        let hf = self.home_fast();
        if self.small() || self.cores_in(hf).len() < 4 || self.free_core(hf, self.cover()) {
            return 0;
        }
        let Some(last) = self.lps.iter().filter(|l| l.bit() & hf != 0).max_by_key(|l| l.lp) else {
            return 0;
        };
        self.core(last.core)
    }

    /// The domains other than home whose cores are all slower than the
    /// fastest (an AMD hybrid's Zen 5c or Zen 4c cache).
    fn slower_domains(&self) -> u64 {
        let (home, fast) = (self.home(), self.fast());
        self.domains().into_iter().filter(|&c| Some(c) != home && self.under(c) & fast == 0).fold(0, |m, c| m | self.under(c))
    }

    /// Where background threads go: the domains other than home (with the
    /// processors under none); where there is no other, the slower cores;
    /// else none (left to the scheduler, at their own lower priorities). On a
    /// small machine, the slower cores only.
    fn background(&self) -> u64 {
        let slower = self.all() & !self.fast();
        if self.small() {
            return slower;
        }
        let others = self.all() & !self.home_bits() & !self.bare();
        if others != 0 { others | self.bare() } else { slower }
    }

    /// What it is, for the log: "24 logical processors on 12 cores (SMT), one
    /// class, caches 0-11 96 MB, 12-23 32 MB".
    fn describe(&self) -> String {
        let mut cores: Vec<u8> = self.lps.iter().map(|l| l.core).collect();
        cores.sort_unstable();
        cores.dedup();
        let smt = if self.lps.len() > cores.len() { "SMT" } else { "no SMT" };
        let mut classes: Vec<u8> = self.lps.iter().map(|l| l.class).collect();
        classes.sort_unstable();
        classes.dedup();
        let kinds = if classes.len() > 1 {
            format!("fast {} slow {}", processors(self.fast()), processors(self.all() & !self.fast()))
        } else {
            "one class".to_string()
        };
        let mut caches: Vec<String> = self
            .caches
            .iter()
            .filter(|c| c.0 & self.all() != 0)
            .map(|c| format!("{} {} MB", processors(c.0 & self.all()), c.1 >> 20))
            .collect();
        if self.bare() != 0 {
            caches.push(format!("{} none", processors(self.bare())));
        }
        format!("{} logical processors on {} cores ({smt}), {kinds}, caches {}", self.lps.len(), cores.len(), caches.join(", "))
    }
}

/// The processors this process may run on (its affinity mask; 0 where it
/// could not be read).
fn process_mask() -> u64 {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut ours, mut all) = (0usize, 0usize);
    // SAFETY: this process's own masks.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) } == 0 {
        return 0;
    }
    ours as u64
}

/// Logical processors as "0-11,14".
fn processors(mask: u64) -> String {
    let mut out = Vec::new();
    let mut i = 0u32;
    while i < 64 {
        if mask >> i & 1 == 0 {
            i += 1;
            continue;
        }
        let from = i;
        while i < 64 && mask >> i & 1 != 0 {
            i += 1;
        }
        out.push(if i - 1 == from { from.to_string() } else { format!("{from}-{}", i - 1) });
    }
    if out.is_empty() { "none".to_string() } else { out.join(",") }
}

/// Where our threads go (logical processors, a bit each; none: where they
/// would be without this, [`usual`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct Placement {
    /// The submitting thread.
    submit: u64,
    /// The list translators, and the helpers that share work out (stages 2
    /// and 3 of [`stage`]): near.
    lists: u64,
    /// The helpers a frame waits for one by one (stage 1): critical.
    helpers: u64,
    /// Pipeline makers, streaming, the runtime's background compiles, keep
    /// RAM, logs ([`keep_off_the_frames_cores`], [`sweep_background`]).
    background: u64,
    /// The home domain ([`Machine::home`]).
    home: Option<usize>,
}

/// Where our threads go on `m`, the title's threads having been given `masks`
/// (after `victory-hle`'s remap: what they run on), the submitting thread's
/// core being `kept` where it has one of its own already
/// ([`keep_submit_core`]). `None`: the title pins nothing (yet).
///
/// On a small machine ([`Machine::small`]) nothing is narrowed: our threads
/// stay where they are without this (the fast cores for those a frame waits
/// for, on a hybrid), the background on the slower cores.
///
/// Otherwise, budgeted by room in the home domain ([`Machine::home`]):
///
/// - The submitting thread on a home fast core the title leaves wholly free
///   (both SMT siblings: `victory-hle` keeps the title off one,
///   [`Machine::kept_off_title`], where it would cover them all), else a free
///   processor whose sibling the title has, else the home core it loads least
///   (a thread's load spread over the processors its mask allows); then the
///   higher scheduling class, then the last (core 0 takes most interrupts).
///   Its core is kept for it.
/// - The helpers a frame waits for one by one on the home fast processors the
///   title leaves, if there are enough (an eighth of all, two at least), else
///   on all home fast ones but the submitting thread's.
/// - The list translators on the home domain's processors the title leaves
///   (Intel's E-cores, under the P-cores' cache), if enough; else on the free
///   processors of a slower kind's own domain (an AMD hybrid's Zen 5c); else
///   on the home domain but the submitting thread's core, beside the title.
///   The thread that serves the line of submissions waits for their
///   translations (`list::thin`): with them all on the other CCD of a
///   7900X3D (the title on 0-13, ours on 14-23), frames were 1.7-3.4 ms slower
///   once settled, median 37.3-38.7 ms against 35.3-36.6 (in-run A/B of 15 s
///   phases, about 4,500 draws a frame, 2026-12-03): the way between the CCDs
///   cost more than the free cores gained. A second CCD alike (a 7950X) is as
///   far.
/// - The background on the other domains, else the slower cores
///   ([`Machine::background`]).
fn decide(m: &Machine, masks: &[u64], kept: Option<u8>) -> Option<Placement> {
    let all = m.all();
    // A mask of every processor (or of none here) pins nothing.
    let masks: Vec<u64> = masks.iter().map(|k| k & all).filter(|&k| k != 0 && k != all).collect();
    let pinned = masks.iter().fold(0, |p, k| p | k);
    if pinned == 0 {
        return None;
    }
    let (home, background) = (m.home(), m.background());
    if m.small() {
        return Some(Placement { home, background, ..Placement::default() });
    }
    let load = |bits: u64| -> f32 { masks.iter().map(|k| (k & bits).count_ones() as f32 / k.count_ones() as f32).sum() };
    let fast = m.fast();
    let hb = m.home_bits();
    let hf = hb & fast;
    let (submit, taken) = match kept {
        Some(core) => (0, m.core(core)),
        None => {
            let tier = |l: &Lp| {
                if m.core(l.core) & pinned == 0 {
                    0
                } else if l.bit() & pinned == 0 {
                    1
                } else {
                    2
                }
            };
            let pool = if hf != 0 { hf } else { fast };
            let best = m.lps.iter().filter(|l| l.bit() & pool != 0).min_by(|a, b| {
                tier(a)
                    .cmp(&tier(b))
                    .then(load(m.core(a.core)).total_cmp(&load(m.core(b.core))))
                    .then(b.sched.cmp(&a.sched))
                    .then(b.lp.cmp(&a.lp))
            });
            match best {
                None => (0, 0),
                Some(l) if tier(l) == 1 => (m.core(l.core) & !pinned, m.core(l.core)),
                Some(l) => (m.core(l.core), m.core(l.core)),
            }
        }
    };
    let free = all & !pinned & !taken;
    let least = (m.lps.len() / 8).max(2) as u32;
    let enough = |set: u64| set.count_ones() >= least;
    let lists = if enough(free & hb) {
        free & hb
    } else if enough(free & m.slower_domains()) {
        free & m.slower_domains()
    } else if hb & !taken != 0 {
        hb & !taken
    } else {
        all & !taken
    };
    let helpers = if enough(free & hf) {
        free & hf
    } else if hf & !taken != 0 {
        hf & !taken
    } else {
        fast & !taken
    };
    Some(Placement { submit, lists, helpers, background, home })
}

/// How busy a title thread must be (its processor time over the time
/// measured) to count: below this it is quiet and goes elsewhere.
const QUIET: f32 = 0.03;
/// How busy a quiet thread placed elsewhere must become to be brought home
/// again ([`refine_moves`]).
const BUSY: f32 = 0.10;

/// The title's threads placed by how busy each was ([`refine_title`]):
/// `threads` is each one's processors now (after the remap, not refined)
/// and its share of processor time over the time measured. The busiest are
/// put at home, on the home fast processors the title has, as many as fit
/// (an SMT processor counted as 0.6 of a core's work, else 0.9); the quiet
/// ones (below [`QUIET`]) and those that do not fit elsewhere: the other
/// domains and the slower cores. A thread already where it goes keeps its
/// processors; a thread pinned to one keeps one. Each: whether it is at home
/// and its processors (`None` where nothing would change: a small machine,
/// or no elsewhere, as an eight-core Ryzen with one cache).
fn refine(m: &Machine, threads: &[(u64, f32)]) -> Option<Vec<(bool, u64)>> {
    if m.small() {
        return None;
    }
    let all = m.all();
    let hf = m.home_fast();
    let used = threads.iter().fold(0, |u, t| u | t.0) & all;
    let home = hf & used;
    let away = all & !hf;
    if home == 0 || away == 0 {
        return None;
    }
    let smt = m.lps.len() > m.cores_in(all).len();
    let room = home.count_ones() as f32 * if smt { 0.6 } else { 0.9 };
    let mut by: Vec<usize> = (0..threads.len()).collect();
    by.sort_by(|&a, &b| threads[b].1.total_cmp(&threads[a].1).then(a.cmp(&b)));
    let mut sides = vec![false; threads.len()];
    let mut filled = 0.0;
    for &i in &by {
        let busy = threads[i].1;
        if busy >= QUIET && filled + busy <= room {
            sides[i] = true;
            filled += busy;
        }
    }
    // One thread pinned to one processor keeps one: the least used of its side.
    let mut ones = [0u32; 64];
    let mut one = |set: u64| -> u64 {
        let Some(p) = (0..64).filter(|&p| set >> p & 1 != 0).min_by_key(|&p| (ones[p], std::cmp::Reverse(p))) else {
            return 0;
        };
        ones[p] += 1;
        1 << p
    };
    let out = threads
        .iter()
        .zip(&sides)
        .map(|(&(mask, _), &at_home)| {
            let mask = mask & all;
            let (side, other) = if at_home { (home, away) } else { (away, home) };
            let given = if mask != 0 && mask & other == 0 {
                mask
            } else if mask.count_ones() == 1 {
                one(side)
            } else if mask & side != 0 && !at_home {
                mask & side
            } else {
                side
            };
            (at_home, given)
        })
        .collect();
    Some(out)
}

/// Whether a refinement `now` is worth placing the title's threads again
/// against what they had (`was`, `None` before the first): the first always;
/// later, where a thread moves home that has become busy ([`BUSY`]), or moves
/// away having become quiet ([`QUIET`]). Small swings stay where they are.
fn refine_moves(was: &[Option<bool>], now: &[(bool, u64)], busy: &[f32]) -> bool {
    if was.iter().all(Option::is_none) {
        return !now.is_empty();
    }
    now.iter().zip(was).zip(busy).any(|((n, w), &b)| match w {
        None => true,
        Some(at) if *at == n.0 => false,
        Some(_) if n.0 => b >= BUSY,
        Some(_) => b < QUIET,
    })
}

/// `victory-hle`'s measured placing of the title's threads ([`refine`]):
/// `threads` is each one's processors after the remap and its busy share,
/// `was` where each was put last (`None`: not by this). `None`: leave them
/// (not placing, nothing to do, or no change worth it); else each one's side
/// (home or not) and processors.
pub fn refine_title(threads: &[(usize, f32)], was: &[Option<bool>]) -> Option<Vec<(bool, usize)>> {
    if !placing() {
        return None;
    }
    let m = Machine::here();
    let given: Vec<(u64, f32)> = threads.iter().map(|&(k, b)| (k as u64, b)).collect();
    let now = refine(m, &given)?;
    let busy: Vec<f32> = threads.iter().map(|t| t.1).collect();
    if !refine_moves(was, &now, &busy) {
        return None;
    }
    let home = now.iter().filter(|n| n.0).count();
    tracing::info!(
        machine = %m.describe(),
        threads = now.len(),
        home,
        busy_home = %format_args!("{:.2}", now.iter().zip(&busy).filter(|(n, _)| n.0).map(|(_, b)| b).sum::<f32>()),
        busy_away = %format_args!("{:.2}", now.iter().zip(&busy).filter(|(n, _)| !n.0).map(|(_, b)| b).sum::<f32>()),
        "the title's threads placed by their processor time: the busiest at home, the quiet ones elsewhere"
    );
    Some(now.into_iter().map(|(h, k)| (h, k as usize)).collect())
}

/// `VICTORY_TITLE_AFFINITY=spread` (off by default; as `fast` otherwise): the
/// title's processor numbers go to separate cores first. The title pins its
/// busiest workers to its processors 0-7, eight cores on the console; in the
/// host's own order those are four cores' two processors each on a processor
/// with SMT (a 7900X3D, 2026-12-06: the title's threads ran on 0-7 alone,
/// beside our translators on 0-9). With it, within a class and a cache, each
/// core's first processor comes before any core's second: on that 7900X3D
/// the title's 0-7 are five of the cache half's cores, not four. The other
/// half comes after, as before: work moved across the halves cost more than
/// the free cores gave ([`decide`]).
pub fn title_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TITLE_AFFINITY").is_ok_and(|v| v.trim() == "spread"))
}

/// The title's processors in the order `victory-hle` maps its 0-13 onto
/// ([`Machine::order`], those the process may run on), and how many are of
/// the fastest kind.
pub fn title_order() -> (Vec<u8>, usize) {
    let m = Machine::here();
    (m.order(), m.fast().count_ones() as usize)
}

/// Whether our threads, and the title's beside them, are placed now
/// ([`placing`]).
pub fn placing_title() -> bool {
    placing()
}

/// How many list translators run where none is asked for
/// (`VICTORY_THIN_THREADS`): half the logical processors, two to eight; on a
/// small machine ([`Machine::small`]), where the title's 14 processors cover
/// every one, a quarter, two at least.
pub(crate) fn list_workers() -> usize {
    let n = Machine::here().lps.len().max(1);
    list_workers_for(n)
}

fn list_workers_for(n: usize) -> usize {
    if n < SMALL { (n / 4).max(2) } else { (n / 2).clamp(2, 8) }
}

/// What one of our threads is, for [`decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Submit,
    List,
    /// A helper that asked at that stage ([`stage`]).
    Helper(u32),
}

/// Our threads that asked: a handle each (kept for the run), what each is
/// and its name.
static OURS: std::sync::Mutex<Vec<(usize, Role, String)>> = std::sync::Mutex::new(Vec::new());
/// The distinct masks the title's threads were given, in group 0.
static TITLE_MASKS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
/// [`decide`]'s answer now.
static DECIDED: std::sync::Mutex<Option<Placement>> = std::sync::Mutex::new(None);

/// Whether our threads are placed by [`decide`]: always, but where the whole
/// process is on one half of a V-Cache processor ([`place_process`], which
/// places them itself). In a diagnostics build `VICTORY_AB` can name
/// `VICTORY_PLACE_OURS` to turn it off and on while the title runs; there is
/// no other switch (`VICTORY_PLACE_OURS=0` turns it off for the run).
fn placing() -> bool {
    let placed = PLACED.load(std::sync::atomic::Ordering::Acquire);
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACE_OURS") {
        return on && !placed;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !placed && *ON.get_or_init(|| std::env::var_os("VICTORY_PLACE_OURS").is_none_or(|v| v != "0"))
}

/// The logical processors of the core `victory-hle` keeps the title's threads
/// off, so that [`decide`] finds it free and gives it to the submitting thread
/// alone ([`Machine::kept_off_title`]); none where our threads are not placed
/// ([`placing`]: a diagnostics run's `VICTORY_AB` naming `VICTORY_PLACE_OURS`
/// turns this off with the rest).
///
/// Why: where the title's processors cover every fast one at home, [`decide`]
/// could only put the submitting thread on a fast core beside title threads.
/// On a Ryzen AI 9 HX 370 (fast 0-7, the title's 0-7 and 0-13 there) it was on
/// 6-7 and stood ready for a processor 23 % of the time (1-4 ms at a time,
/// about 107 times a frame) while 0-5 were 45 % idle (WPR trace, 2026-12-03).
/// With the title kept off 6-7, in-run A/B of 20 s phases (four pairs in the
/// world, about 6,300 draws a frame): median 43.7-44.9 ms against 48.6-49.7,
/// p90 54.2-55.5 against 60.0-64.1.
pub fn submit_free_core() -> usize {
    static KEPT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if placing() { *KEPT.get_or_init(|| Machine::here().kept_off_title()) as usize } else { 0 }
}

/// A thread of the title's was given the logical processors `mask` of group
/// `group` (`victory-hle`'s `SetThreadGroupAffinity`, after its remap): a
/// mask not seen before decides our threads' places again.
pub fn title_affinity(mask: usize, group: u16) {
    if group != 0 || mask == 0 {
        return;
    }
    let mut masks = TITLE_MASKS.lock().unwrap_or_else(|e| e.into_inner());
    if masks.contains(&(mask as u64)) {
        return;
    }
    masks.push(mask as u64);
    drop(masks);
    place();
}

/// The title's threads were placed again (`victory-hle`: a change of
/// `VICTORY_TITLE_SLOW_SPREAD` or `VICTORY_PLACE_OURS` in an A/B run, or by
/// their processor time, [`refine_title`]): `masks` is what each has now.
pub fn title_affinities_again(masks: &[usize]) {
    let mut now: Vec<u64> = masks.iter().filter(|&&m| m != 0).map(|&m| m as u64).collect();
    now.sort_unstable();
    now.dedup();
    *TITLE_MASKS.lock().unwrap_or_else(|e| e.into_inner()) = now;
    place();
}

/// Where a thread of `role` goes without [`decide`]: as the rest of this file
/// has it (none: the system's choice, or the process's default sets).
fn usual(role: Role) -> Vec<u32> {
    let fast = || fast_cores().0.clone();
    match role {
        Role::Submit if stage() >= 1 => fast(),
        Role::List => thin_rest().map(<[u32]>::to_vec).unwrap_or_else(|| if stage() >= 3 { fast() } else { Vec::new() }),
        Role::Helper(from) if stage() >= from => fast(),
        _ => Vec::new(),
    }
}

/// `VICTORY_LISTS_SPILL=0`: the list translators only where [`decide`] put
/// them, not on the other cache domains too ([`spilled`], the default).
fn lists_spill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_LISTS_SPILL").is_ok_and(|v| v.trim() == "0"))
}

/// `p` with the list translators allowed on the fastest cores outside the
/// home domain as well as where [`decide`] put them, when `spill` and that
/// was beside the title's threads (`pinned`: the processors it pins to; where
/// it leaves the translators processors of their own, an Intel hybrid's
/// E-cores, nothing changes). Beside the title's busy threads on the home
/// domain there are more runnable threads than cores (a 7900X3D: the title's
/// sixteen and our eight translators on five cores, the other six cores
/// idle), and the scheduler, which keeps a thread where it last ran while
/// there is room, moves one over only when its turn would otherwise wait. All
/// of them on the other domain was slower ([`decide`]); this leaves the
/// choice to the load. On that 7900X3D the title's threads' 31 ms of a
/// frame's chain went to under 4 (one timeline profile each, 2026-12-06).
fn spilled(m: &Machine, mut p: Placement, pinned: u64, spill: bool) -> Placement {
    if spill && p.lists & pinned != 0 {
        p.lists |= m.fast() & !m.home_bits() & !p.submit;
    }
    p
}

/// The sets a thread of `role` goes to as `decided`; `None`: left as it is.
fn target(role: Role, decided: &Placement) -> Option<Vec<u32>> {
    let bits = match role {
        // A submitting thread with a core of its own stays there.
        Role::Submit if SUBMIT_SET.load(std::sync::atomic::Ordering::Acquire) != 0 => return None,
        Role::Submit => decided.submit,
        Role::List => decided.lists,
        Role::Helper(1) => decided.helpers,
        // (`VICTORY_FAST_CORES` below its stage: as it is.)
        Role::Helper(from) if stage() < from => return None,
        Role::Helper(_) => decided.lists,
    };
    (bits != 0).then(|| Machine::here().ids(bits))
}

fn select(handle: usize, sets: &[u32]) -> bool {
    use windows_sys::Win32::System::Threading::SetThreadSelectedCpuSets;
    let (ids, count) = if sets.is_empty() { (std::ptr::null(), 0) } else { (sets.as_ptr(), sets.len() as u32) };
    // SAFETY: a thread of ours, opened for this; a list of the system's own
    // set ids, or none (the selection cleared).
    unsafe { SetThreadSelectedCpuSets(handle as *mut std::ffi::c_void, ids, count) != 0 }
}

/// The calling thread, one of ours, is placed by [`decide`] from now on.
fn remember(role: Role, what: &str) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    #[cfg(feature = "diagnostics")]
    {
        static HUNG: std::sync::Once = std::sync::Once::new();
        HUNG.call_once(|| {
            crate::ab::on_change(|switch, _| {
                if switch == "VICTORY_PLACE_OURS" {
                    place();
                }
            })
        });
    }
    // SAFETY: this thread of our own process; the handle is kept for the run.
    let handle = unsafe {
        OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, GetCurrentThreadId())
    } as usize;
    if handle == 0 {
        return;
    }
    let mut ours = OURS.lock().unwrap_or_else(|e| e.into_inner());
    ours.push((handle, role, what.to_string()));
    // (Under the lock: a placing again does not come between.)
    let decided = *DECIDED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = decided
        && let Some(sets) = target(role, &p)
        && !select(handle, &sets)
    {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be placed beside the title's");
    }
}

/// Decides again ([`decide`]) and places every thread of ours that asked;
/// one line says the machine, what the title pins and where ours went.
fn place() {
    let m = Machine::here();
    let masks = TITLE_MASKS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let kept = match SUBMIT_SET.load(std::sync::atomic::Ordering::Acquire) {
        0 => None,
        id => m.lps.iter().find(|l| l.id == id).map(|l| l.core),
    };
    let on = placing();
    let decided = if on { decide(m, &masks, kept).map(|p| spilled(m, p, masks.iter().filter(|&&k| k & m.all() != m.all()).fold(0, |a, k| a | k), lists_spill())) } else { None };
    let ours = OURS.lock().unwrap_or_else(|e| e.into_inner());
    let mut was = DECIDED.lock().unwrap_or_else(|e| e.into_inner());
    if *was == decided {
        return;
    }
    *was = decided;
    drop(was);
    let mut failed = 0;
    for (handle, role, _) in ours.iter() {
        // A submitting thread with a core of its own stays there.
        if *role == Role::Submit && SUBMIT_SET.load(std::sync::atomic::Ordering::Acquire) != 0 {
            continue;
        }
        // Nothing decided for it now (but maybe before): back where it was.
        let sets = decided.as_ref().and_then(|p| target(*role, p)).unwrap_or_else(|| usual(*role));
        failed += usize::from(!select(*handle, &sets));
    }
    let count = |r: fn(&Role) -> bool| ours.iter().filter(|o| r(&o.1)).count();
    let pins: Vec<String> = masks.iter().map(|k| format!("{k:#x}")).collect();
    let pinned = processors(masks.iter().fold(0, |p, k| p | k) & m.all());
    let at = |bits: u64| if bits == 0 { "as before".to_string() } else { processors(bits) };
    match decided {
        Some(p) => tracing::info!(
            machine = %m.describe(),
            title = %format_args!("{pinned} ({})", pins.join(" ")),
            home = %processors(m.home_bits()),
            kept_off_title = %at(m.kept_off_title()),
            small = m.small(),
            submit = %format_args!("{} ({})", if kept.is_some() { "its own core".to_string() } else { at(p.submit) }, count(|r| *r == Role::Submit)),
            lists = %format_args!("{} ({})", at(p.lists), count(|r| *r == Role::List)),
            helpers = %format_args!("{} ({})", at(p.helpers), count(|r| matches!(r, Role::Helper(_)))),
            background = %at(p.background),
            failed,
            "our threads placed beside the title's (threads so far in brackets; VICTORY_PLACE_OURS=0, or a diagnostics run's VICTORY_AB naming it, turns it off)"
        ),
        None => tracing::info!(
            machine = %m.describe(),
            title = %format_args!("{pinned} ({})", pins.join(" ")),
            on,
            threads = ours.len(),
            failed,
            "our threads placed as before, not beside the title's"
        ),
    }
}

/// Background threads of ours that asked ([`keep_off_the_frames_cores`]),
/// by thread id: [`sweep_background`] places them again when the background
/// set changes.
static BACKGROUND: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

/// The background set now ([`Machine::background`]), where our threads are
/// placed and the process is not on one half (`VICTORY_CACHE_CORES=1` places
/// its background itself); none otherwise.
fn background_now() -> u64 {
    if placed().is_some() || !placing() { 0 } else { Machine::here().background() }
}

/// Threads not started through [`keep_off_the_frames_cores`] that are
/// background all the same, by the start of their names: the runtime's
/// compiles ("D3D ... Background ..."), our log writer, keep RAM and the
/// trackers that only write to the log.
fn background_by_name(name: &str) -> bool {
    const NAMES: [&str; 9] = [
        "victory-log",
        "keep ram",
        "victory-process-memory",
        "victory-compile-memory",
        "victory-cpu-log",
        "victory-card-pools-report",
        "shader cache prune",
        "victory-library-trim",
        "victory-pipelines-save",
    ];
    (name.starts_with("D3D") && name.to_lowercase().contains("background")) || NAMES.iter().any(|n| name.starts_with(n))
}

/// Every 2 s ([`start_background_sweep`]): the background threads of the
/// process (those that asked and those named so) on the background set,
/// each once until the set changes; all of them let go where it becomes none.
fn sweep_background(applied: &mut std::collections::HashMap<u32, u64>) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
        THREAD_SET_LIMITED_INFORMATION,
    };
    let set = background_now();
    let ids = Machine::here().ids(set);
    let asked = BACKGROUND.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut seen = Vec::new();
    let mut moved = 0usize;
    // SAFETY: a snapshot of our own, walked with a sized entry; handles opened here are closed, names freed as asked.
    unsafe {
        let own = GetCurrentProcessId();
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            let id = entry.th32ThreadID;
            if entry.th32OwnerProcessID == own && applied.get(&id) != Some(&set) {
                let thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, id);
                if !thread.is_null() {
                    let mut wanted = asked.contains(&id);
                    if !wanted {
                        let mut name = std::ptr::null_mut();
                        if GetThreadDescription(thread, &mut name) >= 0 && !name.is_null() {
                            let len = (0..).take_while(|&i| *name.add(i) != 0).count();
                            wanted = background_by_name(&String::from_utf16_lossy(std::slice::from_raw_parts(name, len)));
                            LocalFree(name.cast());
                        }
                    }
                    // (One not wanted is not looked at again until the set changes.)
                    if !wanted || select(thread as usize, &ids) {
                        moved += usize::from(wanted);
                        applied.insert(id, set);
                    }
                    CloseHandle(thread);
                }
            }
            if entry.th32OwnerProcessID == own {
                seen.push(id);
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    applied.retain(|id, _| seen.contains(id));
    BACKGROUND.lock().unwrap_or_else(|e| e.into_inner()).retain(|id| seen.contains(id));
    if moved > 0 {
        tracing::debug!(threads = moved, on = %processors(set), "background threads placed (none: let go)");
    }
}

/// Starts [`sweep_background`] once, where the process is not on one half.
fn start_background_sweep() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let m = Machine::here();
        tracing::info!(
            machine = %m.describe(),
            home = %processors(m.home_bits()),
            background = %processors(m.background()),
            kept_off_title = %processors(m.kept_off_title()),
            small = m.small(),
            "thread placement: home domain, background set, the core kept off the title for the submitting thread"
        );
        let started = std::thread::Builder::new().name("victory-cores".to_owned()).spawn(|| {
            let mut applied = std::collections::HashMap::new();
            loop {
                sweep_background(&mut applied);
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        });
        if let Err(error) = started {
            tracing::warn!(%error, "background threads are not placed");
        }
    });
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPERS_RAISED`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
///
/// The switch had the name `VICTORY_HELPER_PRIORITY`, which [`helper_priority`]
/// also reads, as a priority from -2 to 2. Read as on/off, any value but `0`
/// turned this on, so a helper given `-1` or `2` was put back to above normal
/// before each piece of work. A number given there is now the priority they
/// are raised to ([`raised_priority`]).
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPERS_RAISED")
}

/// The priority a helper runs at: when raised, a number given in
/// `VICTORY_HELPER_PRIORITY` if there is one, else above normal; when not, normal.
fn raised_priority(on: bool, number: Option<i32>) -> i32 {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
    if on { number.unwrap_or(THREAD_PRIORITY_ABOVE_NORMAL) } else { THREAD_PRIORITY_NORMAL }
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = raised_priority(on, helper_priority());
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

/// `VICTORY_CPU_LOG=1`: once a second, for the title memory copies and the
/// heap pass, the time each thread spent at them by the logical processor it
/// was on when a piece ended (`GetCurrentProcessorNumber`), and the share of
/// it on the fast cores. Off by default.
pub(crate) mod log {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, LazyLock, Mutex};

    pub(crate) const COPIES: usize = 0;
    pub(crate) const HEAP: usize = 1;
    const WHAT: [&str; 2] = ["copies", "heap pass"];
    const CPUS: usize = 64;

    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_CPU_LOG").is_some_and(|v| v == "1"));

    struct Thread {
        name: String,
        micros: [[AtomicU64; CPUS]; 2],
    }

    static THREADS: Mutex<Vec<Arc<Thread>>> = Mutex::new(Vec::new());

    thread_local! {
        static THIS: Arc<Thread> = {
            let this = Arc::new(Thread {
                name: std::thread::current().name().unwrap_or("title").to_owned(),
                micros: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            });
            THREADS.lock().unwrap_or_else(|e| e.into_inner()).push(this.clone());
            this
        };
    }

    /// `us` spent at `what` by the calling thread.
    pub(crate) fn note(what: usize, us: u64) {
        if !*ON {
            return;
        }
        static WATCHER: std::sync::Once = std::sync::Once::new();
        WATCHER.call_once(|| {
            std::thread::Builder::new().name("victory-cpu-log".into()).spawn(watch).ok();
        });
        // SAFETY: no arguments; the calling thread's processor number.
        let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() } as usize;
        THIS.with(|t| t.micros[what][cpu.min(CPUS - 1)].fetch_add(us, Ordering::Relaxed));
    }

    fn watch() {
        let sets = super::cpu_sets();
        let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
        let fast = |cpu: usize| sets.iter().any(|c| c.2 as usize == cpu && c.1 == best);
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let threads = THREADS.lock().unwrap_or_else(|e| e.into_inner()).clone();
            for (what, name) in WHAT.iter().enumerate() {
                let (mut all, mut on_fast) = (0u64, 0u64);
                let mut by = std::collections::BTreeMap::<&str, ([u64; CPUS], usize)>::new();
                for t in &threads {
                    let taken: Vec<u64> = t.micros[what].iter().map(|m| m.swap(0, Ordering::Relaxed)).collect();
                    if taken.iter().all(|&us| us == 0) {
                        continue;
                    }
                    let entry = by.entry(&t.name).or_insert(([0; CPUS], 0));
                    entry.1 += 1;
                    for (cpu, &us) in taken.iter().enumerate() {
                        entry.0[cpu] += us;
                        all += us;
                        if fast(cpu) {
                            on_fast += us;
                        }
                    }
                }
                if all == 0 {
                    continue;
                }
                let threads: Vec<String> = by
                    .iter()
                    .map(|(name, (cpus, n))| {
                        let at: Vec<String> = cpus
                            .iter()
                            .enumerate()
                            .filter(|&(_, &us)| us >= 100)
                            .map(|(cpu, &us)| format!("{cpu}:{:.1}", us as f64 / 1e3))
                            .collect();
                        format!("{name} x{n} {:.1} ms [{}]", cpus.iter().sum::<u64>() as f64 / 1e3, at.join(" "))
                    })
                    .collect();
                tracing::info!(
                    "cpu {name} {:.1} ms, {:.0}% on the fast cores: {}",
                    all as f64 / 1e3,
                    on_fast as f64 * 100.0 / all as f64,
                    threads.join("; ")
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The masks the title gives its threads (`victory-hle` logs them), as on
    /// the console's eight cores.
    const TITLE: [u64; 5] = [0xff, 0x1f00, 0x3f00, 0x2000, 0x3fff];

    /// A machine of `cores` cores, `smt` logical processors each, numbered
    /// as Windows does (siblings next to each other); `class` and `cache` say
    /// each core's efficiency class and last-level cache; `caches` the bytes
    /// of each cache.
    fn machine(cores: u8, smt: u8, class: impl Fn(u8) -> u8, cache: impl Fn(u8) -> usize, caches: &[u32]) -> Machine {
        let mut sets = Vec::new();
        let mut lp = 0u8;
        for core in 0..cores {
            for _ in 0..smt {
                sets.push((256 + u32::from(lp), class(core), lp, core));
                lp += 1;
            }
        }
        let masks: Vec<(usize, u32)> = caches
            .iter()
            .enumerate()
            .map(|(c, &bytes)| {
                let under = sets.iter().filter(|s| cache(s.3) == c).fold(0usize, |m, s| m | 1 << s.2);
                (under, bytes)
            })
            .collect();
        Machine::of(&sets, &masks)
    }

    const MB: u32 = 1 << 20;

    /// A machine of parts, numbered as Windows does (a core's SMT siblings
    /// next to each other, the parts one after another): each part is that
    /// many cores of that many logical processors, that efficiency class and
    /// that last-level cache (an index into `caches`, the bytes of each; none:
    /// under none, a low-power core).
    fn chip(parts: &[(u8, u8, u8, Option<usize>)], caches: &[u32]) -> Machine {
        let mut sets = Vec::new();
        let mut under = vec![0usize; caches.len()];
        let (mut lp, mut core) = (0u8, 0u8);
        for &(cores, smt, class, cache) in parts {
            for _ in 0..cores {
                for _ in 0..smt {
                    sets.push((256 + u32::from(lp), class, lp, core));
                    if let Some(c) = cache {
                        under[c] |= 1 << lp;
                    }
                    lp += 1;
                }
                core += 1;
            }
        }
        let masks: Vec<(usize, u32)> = under.into_iter().zip(caches.iter().copied()).collect();
        Machine::of(&sets, &masks)
    }

    /// The title's masks as `victory-hle` gives them on `m`: its processor
    /// `i` as the `i`-th of [`Machine::order`] (bits past it as they are),
    /// off the core kept for the submitting thread unless that leaves none.
    fn title_on(m: &Machine) -> Vec<u64> {
        let order = m.order();
        let off = m.kept_off_title();
        TITLE
            .iter()
            .map(|&k| {
                let mapped = (0..64).filter(|i| k >> i & 1 != 0).fold(0u64, |out, i| {
                    let to = order.get(i).map_or(i, |&p| usize::from(p));
                    if to < 64 { out | 1 << to } else { out }
                });
                if mapped & !off != 0 { mapped & !off } else { mapped }
            })
            .collect()
    }

    /// Where ours go on `m` with the title as `victory-hle` gives it:
    /// (kept off the title, submit, lists, helpers, background), as
    /// processor lists ("none" where left as before).
    fn placed_on(m: &Machine) -> [String; 5] {
        let p = decide(m, &title_on(m), None).unwrap_or_default();
        [m.kept_off_title(), p.submit, p.lists, p.helpers, m.background()].map(processors)
    }

    /// Eight cores with SMT under one cache (a 5800X, 7700X, 9700X,
    /// 5800X3D/7800X3D/9800X3D, 10700K): the title's 0-13 leave the last
    /// core, the submitting thread's; ours on the title's, nothing kept off
    /// it, no background set, nothing to refine. As before this model.
    #[test]
    fn eight_cores_one_cache() {
        let m = machine(8, 2, |_| 0, |_| 0, &[96 * MB]);
        assert!(!m.small());
        assert_eq!(processors(m.home_bits()), "0-15");
        assert_eq!(placed_on(&m), ["none", "14-15", "0-13", "0-13", "none"].map(String::from));
        // A title thread on one sibling only: the submitting thread on the
        // other where no core is wholly free.
        let p = decide(&m, &[0x7fff], None).unwrap();
        assert_eq!((p.submit, p.lists), (0x8000, 0x3fff));
        // Before the title pins anything, and with masks of every processor:
        // nothing decided.
        assert_eq!(decide(&m, &[], None), None);
        assert_eq!(decide(&m, &[0xffff, u64::MAX], None), None);
        let busy: Vec<(u64, f32)> = title_on(&m).iter().map(|&k| (k, 0.5)).collect();
        assert_eq!(refine(&m, &busy), None);
    }

    /// Two CCDs alike with SMT (a 5950X, 7950X, 9950X): home is the first,
    /// where the title's 0-13 leave a core; ours beside the title there, the
    /// background on the other CCD (before: lists and helpers on the other).
    #[test]
    fn two_ccds_alike() {
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[32 * MB, 32 * MB]);
        assert_eq!(m.home(), Some(0));
        assert_eq!(placed_on(&m), ["none", "14-15", "0-13", "0-13", "16-31"].map(String::from));
    }

    /// Two CCDs with 3D V-Cache on the first (a 7950X3D, 9950X3D): as before,
    /// all of ours under the larger cache; the background on the other CCD.
    /// A title on 0-7 only leaves room at home: ours there, off its cores.
    #[test]
    fn two_v_cache_ccds_of_eight() {
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[96 * MB, 32 * MB]);
        assert_eq!(m.home(), Some(0));
        assert_eq!(placed_on(&m), ["none", "14-15", "0-13", "0-13", "16-31"].map(String::from));
        let p = decide(&m, &[0xff], None).unwrap();
        assert_eq!((p.submit, p.lists, p.helpers), (0xc000, 0x3f00, 0x3f00));
        // With a core of its own (`VICTORY_CACHE_CORES=1` or
        // `VICTORY_SUBMIT_CORE_ALONE=1`), the submitting thread is left
        // there and ours kept off it.
        let p = decide(&m, &title_on(&m), Some(7)).unwrap();
        assert_eq!((p.submit, p.lists), (0, 0x3fff));
    }

    /// The Ryzen 9 7900X3D: two caches of six cores with SMT, the larger on
    /// 0-11. The title's 0-13 cover the V-Cache CCD: its last core (10-11) is
    /// kept off them for the submitting thread, ours on the rest of that CCD
    /// beside the title (before: the submitting thread on 6-7 among the
    /// title's busiest, ours on 0-5 and 8-11), the background on the other.
    #[test]
    fn two_v_cache_ccds_of_six() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[96 * MB, 32 * MB]);
        assert_eq!(placed_on(&m), ["10-11", "10-11", "0-9", "0-9", "12-23"].map(String::from));
        assert_eq!(m.describe(), "24 logical processors on 12 cores (SMT), one class, caches 0-11 96 MB, 12-23 32 MB");
        // The title's own log of that day (all 24, none, and its masks):
        // the same.
        let p = decide(&m, &[0xff_ffff, 0, 0x33ff, 0x1300, 0xff, 0x2000], None).unwrap();
        assert_eq!((processors(p.submit), processors(p.lists)), ("10-11".into(), "0-9".into()));
    }

    /// The translators' spill on the 7900X3D: every processor but the
    /// submitting thread's core; nothing else moves, nothing changes with
    /// `VICTORY_LISTS_SPILL=0`, nor where the title leaves the translators
    /// processors of their own (an i9-13900K's E-cores).
    #[test]
    fn spill_gives_the_translators_the_other_domain_too() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[96 * MB, 32 * MB]);
        let pinned = title_on(&m).iter().filter(|&&k| k & m.all() != m.all()).fold(0, |a, k| a | k);
        let p = decide(&m, &title_on(&m), None).unwrap();
        assert_eq!(spilled(&m, p, pinned, false), p);
        let s = spilled(&m, p, pinned, true);
        assert_eq!(processors(s.lists), "0-9,12-23");
        assert_eq!((s.submit, s.helpers, s.background), (p.submit, p.helpers, p.background));
        assert_eq!(spilled(&m, p, 0, true), p);
    }

    /// `VICTORY_TITLE_AFFINITY=spread` on the 7900X3D: the cache half's six
    /// first processors, then its six second ones, then the other half the
    /// same way; without it the host's own order.
    #[test]
    fn spread_gives_each_core_s_first_processor_before_any_second() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[96 * MB, 32 * MB]);
        assert_eq!(m.order_with(false), (0..24).collect::<Vec<u8>>());
        let spread = m.order_with(true);
        assert_eq!(spread[..12], [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]);
        assert_eq!(spread[12..], [12, 14, 16, 18, 20, 22, 13, 15, 17, 19, 21, 23]);
    }

    /// Six cores with SMT under one cache (a 5600X, 7600X, i5-11400,
    /// i5-12400): small. Nothing kept off the title, nothing narrowed (before:
    /// the submitting thread alone on the core the title loaded least).
    #[test]
    fn six_cores() {
        let m = machine(6, 2, |_| 0, |_| 0, &[32 * MB]);
        assert!(m.small());
        assert_eq!(placed_on(&m), ["none"; 5].map(String::from));
        assert_eq!(refine(&m, &[(0xff, 0.9)]), None);
        // Zen 2 with two caches of three cores (a 3600): small all the same.
        let m = machine(6, 2, |_| 0, |c| usize::from(c >= 3), &[16 * MB, 16 * MB]);
        assert_eq!(placed_on(&m), ["none"; 5].map(String::from));
    }

    /// Four cores, with SMT (an i7-7700K, a 3300X, 8th to 10th generation U)
    /// or without: the console's masks cover every processor, nothing pinned.
    #[test]
    fn four_cores() {
        for smt in [1, 2] {
            let m = machine(4, smt, |_| 0, |_| 0, &[8 * MB]);
            assert!(m.small());
            assert_eq!(decide(&m, &title_on(&m), None), None);
            assert_eq!(m.kept_off_title(), 0);
        }
    }

    /// Zen 2 with two caches of four cores, SMT (a 3700X, 4800H): home is the
    /// cache where the title's 0-13 leave a core (8-15), ours there; the
    /// background under the other (before: ours on 0-13).
    #[test]
    fn zen_2_four_core_caches() {
        for bytes in [16 * MB, 4 * MB] {
            let m = machine(8, 2, |_| 0, |c| usize::from(c >= 4), &[bytes, bytes]);
            assert_eq!(m.home(), Some(1));
            assert_eq!(placed_on(&m), ["none", "14-15", "8-13", "8-13", "0-7"].map(String::from));
        }
    }

    /// i9-12900K (and the 13900K's shape): eight P-cores with SMT, E-cores,
    /// one cache. The submitting thread on the P-core the title leaves, the
    /// translators on the E-cores under the same cache, the helpers on the
    /// P-cores but the submitting thread's, the background on the E-cores.
    #[test]
    fn intel_hybrid_eight_p_cores() {
        let m = chip(&[(8, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[30 * MB]);
        assert_eq!(placed_on(&m), ["none", "14-15", "16-23", "0-13", "16-23"].map(String::from));
        let m = chip(&[(8, 2, 1, Some(0)), (16, 1, 0, Some(0))], &[36 * MB]);
        assert_eq!(placed_on(&m), ["none", "14-15", "16-31", "0-13", "16-31"].map(String::from));
    }

    /// i5-13600K and i7-12700H: six P-cores with SMT (0-11), eight E-cores.
    /// The title's 0-13 cover the P-cores: the last (10-11) is kept off them
    /// for the submitting thread (as #60 did), the translators on the E-cores
    /// the title leaves.
    #[test]
    fn intel_hybrid_six_p_cores() {
        let m = chip(&[(6, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[24 * MB]);
        assert_eq!(placed_on(&m), ["10-11", "10-11", "14-19", "0-9", "12-19"].map(String::from));
    }

    /// Core Ultra 9 285K: eight P-cores without SMT among sixteen E-cores
    /// (numbered as the 265K's: P at 0, 1, 6-9, 18, 19), one cache. The last
    /// P-core is kept off the title for the submitting thread.
    #[test]
    fn intel_hybrid_without_smt() {
        let fast = [0u8, 1, 6, 7, 8, 9, 18, 19];
        let m = machine(24, 1, |c| u8::from(fast.contains(&c)), |_| 0, &[36 * MB]);
        assert_eq!(placed_on(&m), ["19", "19", "12-17,20-23", "0-1,6-9,18", "2-5,10-17,20-23"].map(String::from));
        // The 265K's 20: the same.
        let m = machine(20, 1, |c| u8::from(fast.contains(&c)), |_| 0, &[30 * MB]);
        assert_eq!(placed_on(&m), ["19", "19", "12-17", "0-1,6-9,18", "2-5,10-17"].map(String::from));
    }

    /// i7-1260P: four P-cores with SMT, eight E-cores (16): the last P-core
    /// kept for the submitting thread, the translators on the two E-cores
    /// left. i5-1235U (two P-cores, 12): small, the background on the E-cores.
    #[test]
    fn intel_hybrid_laptops() {
        let m = chip(&[(4, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[18 * MB]);
        assert_eq!(placed_on(&m), ["6-7", "6-7", "14-15", "0-5", "8-15"].map(String::from));
        let m = chip(&[(2, 2, 1, Some(0)), (8, 1, 0, Some(0))], &[12 * MB]);
        assert!(m.small());
        assert_eq!(placed_on(&m), ["none", "none", "none", "none", "4-11"].map(String::from));
    }

    /// Meteor Lake (Core Ultra 7 155H): six P-cores with SMT, eight E-cores
    /// under the cache, two low-power E-cores under none. Lunar Lake (four
    /// P-cores without SMT, four low-power E-cores under none): small.
    #[test]
    fn intel_meteor_and_lunar_lake() {
        let m = chip(&[(6, 2, 2, Some(0)), (8, 1, 1, Some(0)), (2, 1, 0, None)], &[24 * MB]);
        assert_eq!(processors(m.bare()), "20-21");
        assert_eq!(m.order().last(), Some(&21));
        assert_eq!(placed_on(&m), ["10-11", "10-11", "14-19", "0-9", "12-21"].map(String::from));
        assert!(m.describe().ends_with("caches 0-19 24 MB, 20-21 none"));
        let m = chip(&[(4, 1, 1, Some(0)), (4, 1, 0, None)], &[12 * MB]);
        assert!(m.small());
        assert_eq!(placed_on(&m), ["none", "none", "none", "none", "4-7"].map(String::from));
    }

    /// Ryzen AI 9 HX 370: four Zen 5 cores (0-7, 16 MB) and eight Zen 5c
    /// (8-23, 8 MB), SMT. Home is the Zen 5 cache, by kind not by size; its
    /// last core is kept off the title (#60's measured 6-7); the translators
    /// and the background on the Zen 5c cache, the helpers on 0-5 (before
    /// this model: all of ours stayed on the Zen 5 cores with the title).
    #[test]
    fn amd_hybrid_two_caches() {
        let m = machine(12, 2, |c| u8::from(c < 4), |c| usize::from(c >= 4), &[16 * MB, 8 * MB]);
        assert_eq!(m.home(), Some(0));
        assert_eq!(placed_on(&m), ["6-7", "6-7", "14-23", "0-5", "8-23"].map(String::from));
        // A Zen 5c cache larger than the Zen 5 one would change nothing.
        let m = machine(12, 2, |c| u8::from(c < 4), |c| usize::from(c >= 4), &[16 * MB, 32 * MB]);
        assert_eq!(m.home(), Some(0));
    }

    /// Ryzen AI 7 350: four Zen 5 and four Zen 5c cores with SMT under one
    /// cache (16): the last Zen 5 core kept off the title, the translators on
    /// the Zen 5c processors it leaves. Phoenix 2 (two Zen 4, four Zen 4c,
    /// 12): small, the background on the Zen 4c cores.
    #[test]
    fn amd_hybrid_one_cache() {
        let m = machine(8, 2, |c| u8::from(c < 4), |_| 0, &[16 * MB]);
        assert_eq!(placed_on(&m), ["6-7", "6-7", "14-15", "0-5", "8-15"].map(String::from));
        let m = machine(6, 2, |c| u8::from(c < 2), |_| 0, &[16 * MB]);
        assert!(m.small());
        assert_eq!(placed_on(&m), ["none", "none", "none", "none", "4-11"].map(String::from));
    }

    /// A process started on fewer processors is placed as a machine of those
    /// alone: an eight-core Ryzen held to 12 or 8 is small.
    #[test]
    fn the_process_affinity_makes_the_machine() {
        let m = machine(8, 2, |_| 0, |_| 0, &[96 * MB]).within(0xfff);
        assert_eq!((m.lps.len(), m.small(), processors(m.all())), (12, true, "0-11".into()));
        assert_eq!(m.order(), (0..12).collect::<Vec<u8>>());
        let m = machine(8, 2, |_| 0, |_| 0, &[96 * MB]).within(0xff);
        assert_eq!(m.lps.len(), 8);
        // A mask of none of its processors, or none read: all of them.
        assert_eq!(machine(8, 2, |_| 0, |_| 0, &[96 * MB]).within(0).lps.len(), 16);
        assert_eq!(machine(2, 2, |_| 0, |_| 0, &[96 * MB]).within(0xf0).lps.len(), 4);
        // No cache known: one of no size, the whole machine home.
        let m = Machine::of(&[(256, 0, 0, 0), (257, 0, 1, 0)], &[]);
        assert_eq!((m.home(), m.home_bits()), (Some(0), 0b11));
    }

    /// The title's threads by their processor time on a 7900X3D: the busiest
    /// on the V-Cache CCD's processors the title has (0-9, room for 6.0 of
    /// work), the quiet ones and those that do not fit on the other CCD; one
    /// pinned to one processor keeps one.
    #[test]
    fn the_busiest_title_threads_go_home() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[96 * MB, 32 * MB]);
        let t = title_on(&m);
        let (pool, other, one, wide) = (t[0], t[1], t[3], t[4]);
        let mut threads: Vec<(u64, f32)> = (0..8).map(|_| (pool, 0.6)).collect();
        threads.push((other, 0.9));
        threads.push((one, 0.8));
        threads.push((wide, 0.01));
        threads.push((other, 0.02));
        let r = refine(&m, &threads).unwrap();
        let sides: Vec<bool> = r.iter().map(|s| s.0).collect();
        // 0.9 and 0.8 first, then seven of the pool's 0.6 (5.9); the eighth
        // would make 6.5.
        assert_eq!(sides, [true, true, true, true, true, true, true, false, true, true, false, false]);
        // The pool already at home keeps its processors; the one that does
        // not fit goes to the other CCD.
        assert_eq!(r[0].1, pool);
        assert_eq!(processors(r[7].1), "12-23");
        // The 8-12 pool's busy thread: all of home.
        assert_eq!(processors(r[8].1), "0-9");
        // The thread pinned to 13 (on the other CCD): one home processor.
        assert_eq!(r[9].1.count_ones(), 1);
        assert_ne!(r[9].1 & 0x3ff, 0);
        // The quiet ones: their processors away from home.
        assert_eq!(processors(r[10].1), "12-13");
        assert_eq!(processors(r[11].1), "12");
        // Once placed, small swings stay; a quiet thread that became busy
        // comes home, a busy one that became quiet goes.
        let was: Vec<Option<bool>> = sides.iter().map(|&s| Some(s)).collect();
        let busy: Vec<f32> = threads.iter().map(|t| t.1).collect();
        assert!(refine_moves(&[None; 12], &r, &busy));
        assert!(!refine_moves(&was, &r, &busy));
        let mut moved = r.clone();
        moved[11].0 = true;
        let mut b = busy.clone();
        b[11] = 0.05;
        assert!(!refine_moves(&was, &moved, &b));
        b[11] = 0.3;
        assert!(refine_moves(&was, &moved, &b));
        moved[11].0 = false;
        moved[0].0 = false;
        b[0] = 0.2;
        assert!(!refine_moves(&was, &moved, &b));
        b[0] = 0.01;
        assert!(refine_moves(&was, &moved, &b));
    }

    #[test]
    fn list_workers_follow_the_processors() {
        assert_eq!([4, 8, 12, 16, 24, 32].map(list_workers_for), [2, 2, 3, 8, 8, 8]);
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert_eq!(fast_from(&[(256, 1, 0, 0), (257, 1, 4, 2), (258, 0, 16, 8)], 4), [257]);
        assert_eq!(fast_from(&[(256, 1, 0, 0), (257, 1, 4, 2), (258, 0, 16, 8)], 0), [256, 257]);
        assert!(fast_from(&[(256, 0, 0, 0), (257, 0, 4, 2)], 0).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
        std::thread::spawn(|| {
            hold_on_fast_cores(true);
            hold_on_fast_cores(false);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_cores_under_the_larger_cache_are_told_apart() {
        let sets = [(256, 0), (257, 1), (258, 2), (259, 3)];
        assert_eq!(big_cache_of(&sets, &[(0b0011, 96 << 20), (0b1100, 32 << 20)]), [256, 257]);
        assert!(big_cache_of(&sets[..2], &[(0b01, 32 << 20), (0b10, 32 << 20)]).is_empty());
        assert!(big_cache_of(&sets[..2], &[(0b11, 96 << 20)]).is_empty());
        assert!(big_cache_of(&sets, &[]).is_empty());
        assert!(big_cache_of(&[], &[(0b11, 96 << 20)]).is_empty());
        // 16 of 32 like logical processors under the larger cache: two halves; 12 of 24, or 8 of 32: none.
        let like = |n: u8| (0..n).map(|i| (256 + u32::from(i), 0u8, i, i / 2)).collect::<Vec<_>>();
        let low = |n: u8| (1usize << n) - 1;
        let two = |big: u8, all: u8| [(low(big), 96 << 20), (low(all) & !low(big), 32 << 20)];
        assert_eq!(split(&like(32), &two(16, 32)).map(|h| (h.0.len(), h.1.len())), Some((16, 16)));
        assert_eq!(split(&like(24), &two(12, 24)), None);
        assert_eq!(split(&like(32), &two(8, 32)), None);
        assert_eq!(split(&like(32), &[(low(32), 32 << 20)]), None);
        let mut hybrid = like(32);
        hybrid[31].1 = 1;
        assert_eq!(split(&hybrid, &two(16, 32)), None);
        let all32 = like(32);
        let (big32, _) = split(&all32, &two(16, 32)).unwrap();
        let (primary, others) = carve_core(&all32, &big32).unwrap();
        assert_eq!(primary, 256);
        assert_eq!(others.len(), 14);
        assert!(!others.contains(&256) && !others.contains(&257));
        // This PC's own, whatever it has: the part found is some of its sets, not all.
        let sets: Vec<(u32, u8)> = cpu_sets().iter().map(|s| (s.0, s.2)).collect();
        let big = big_cache_of(&sets, &last_level_caches());
        assert!(big.len() < sets.len().max(1) && big.iter().all(|id| sets.iter().any(|s| s.0 == *id)));
        println!("{} logical processors, {} under the larger cache, halves: {}", sets.len(), big.len(), halves().is_some());
    }

    /// With `VICTORY_TEST_PLACE=1`, for the cost tests after it in one process (`--include-ignored
    /// --test-threads=1 --exact`, by name): the process placed as in a run of the title.
    #[test]
    #[ignore]
    fn the_process_is_placed_for_later_tests() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessDefaultCpuSets};
        if std::env::var_os("VICTORY_TEST_PLACE").is_none_or(|v| v != "1") {
            return;
        }
        place_process();
        let (mut ids, mut count) = ([0u32; 256], 0u32);
        // SAFETY: a query into a buffer of that many ids.
        assert!(unsafe { GetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_mut_ptr(), ids.len() as u32, &mut count) } != 0);
        assert_eq!(ids[..count as usize], *PROCESS_SETS.get().map_or(&[][..], Vec::as_slice));
        println!("placed on {count} of {} logical processors", cpu_sets().len());
    }

    #[test]
    fn list_worker_priority_drops_below_normal_only_when_placed_or_overridden() {
        use windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL;
        // When not placed on one CCD, preserve `VICTORY_HELPER_PRIORITY` behaviour.
        assert_eq!(list_priority_for(false, None, None), None);
        assert_eq!(list_priority_for(false, None, Some(1)), Some(1));
        assert_eq!(list_priority_for(false, Some("-1"), Some(1)), Some(-1));
        // When placed on one V-Cache CCD, drop below normal unless explicitly overridden.
        assert_eq!(list_priority_for(true, None, Some(1)), Some(THREAD_PRIORITY_BELOW_NORMAL));
        assert_eq!(list_priority_for(true, None, None), Some(THREAD_PRIORITY_BELOW_NORMAL));
        assert_eq!(list_priority_for(true, Some("0"), Some(1)), Some(0));
        assert_eq!(list_priority_for(true, Some("9"), Some(1)), Some(2));
        assert_eq!(list_priority_for(true, Some("-9"), Some(1)), Some(-2));
        assert_eq!(list_priority_for(true, Some("bad"), Some(1)), Some(THREAD_PRIORITY_BELOW_NORMAL));
    }

    #[test]
    fn a_helper_priority_number_is_not_put_back_to_above_normal() {
        use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
        // No number: raised is above normal, as before.
        assert_eq!(raised_priority(true, None), THREAD_PRIORITY_ABOVE_NORMAL);
        // A number is kept while raised; `-1` and `2` used to become above normal.
        assert_eq!(raised_priority(true, Some(-1)), -1);
        assert_eq!(raised_priority(true, Some(2)), 2);
        assert_eq!(raised_priority(true, Some(0)), THREAD_PRIORITY_NORMAL);
        // `VICTORY_HELPERS_RAISED=0` (or `VICTORY_AB` flipping it off): normal.
        assert_eq!(raised_priority(false, None), THREAD_PRIORITY_NORMAL);
        assert_eq!(raised_priority(false, Some(1)), THREAD_PRIORITY_NORMAL);
    }

    /// `VICTORY_THIN_CORES=other`'s halves (`split_from` with 8, as
    /// `keep_translators_off_the_cache` asks): synthetic processors, each
    /// physical core two logical processors in a row, the first `big` under a
    /// cache of 96 MiB and the rest under one of 32 MiB.
    #[test]
    fn the_thin_cores_halves_are_found_from_8_logical_processors() {
        let like = |n: u8| (0..n).map(|i| (256 + u32::from(i), 0u8, i, i / 2)).collect::<Vec<_>>();
        let low = |n: u8| if n >= 64 { usize::MAX } else { (1usize << n) - 1 };
        let two = |big: u8, all: u8| [(low(big), 96 << 20), (low(all) & !low(big), 32 << 20)];
        let sizes = |h: Option<(Vec<u32>, Vec<u32>)>| h.map(|h| (h.0.len(), h.1.len()));
        // a 7900X3D: 12 logical processors under the larger cache, 12 not
        assert_eq!(sizes(split_from(&like(24), &two(12, 24), 8)), Some((12, 12)));
        // a 9950X3D: 16 and 16
        assert_eq!(sizes(split_from(&like(32), &two(16, 32), 8)), Some((16, 16)));
        // the halves: the ids under the larger cache, and every other one
        let (big, rest) = split_from(&like(24), &two(12, 24), 8).unwrap();
        assert_eq!(big, (256..268).collect::<Vec<u32>>());
        assert_eq!(rest, (268..280).collect::<Vec<u32>>());
        // 8 of 16: just enough; 6 of 12: too few
        assert_eq!(sizes(split_from(&like(16), &two(8, 16), 8)), Some((8, 8)));
        assert_eq!(split_from(&like(12), &two(6, 12), 8), None);
        // fewer under the larger cache than the rest: not halves
        assert_eq!(split_from(&like(24), &two(8, 24), 8), None);
        // one cache (a 7800X3D), or two of one size (a 9950X): nothing to tell apart
        assert_eq!(split_from(&like(16), &[(low(16), 96 << 20)], 8), None);
        assert_eq!(split_from(&like(32), &[(low(16), 32 << 20), (low(32) & !low(16), 32 << 20)], 8), None);
        assert_eq!(split_from(&like(32), &[], 8), None);
        // a processor with two kinds of cores is not split by cache
        let mut hybrid = like(24);
        hybrid[0].1 = 1;
        assert_eq!(split_from(&hybrid, &two(12, 24), 8), None);
        // `split`'s 16 is the same test with a higher bar
        assert_eq!(split(&like(24), &two(12, 24)), None);
        assert_eq!(split(&like(32), &two(16, 32)), split_from(&like(32), &two(16, 32), 16));
    }

    /// Stand-ins for the title's threads beside the cost tests after this one: `VICTORY_TEST_LOAD=<n>` (none
    /// without), each through 4 MB of its own; prints their passes a second and one more thread's time for 256.
    #[test]
    #[ignore]
    fn the_tests_after_this_have_busy_threads_beside_them() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::time::{Duration, Instant};
        use windows_sys::Win32::System::Threading::GetCurrentProcessorNumber;
        static RAN_ON: AtomicUsize = AtomicUsize::new(0);
        static PASSES: AtomicU64 = AtomicU64::new(0);
        fn pass(words: &mut [u64], sum: &mut u64) {
            for word in words {
                *word = word.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(*sum);
                *sum ^= *word >> 7;
            }
            std::hint::black_box(*sum);
        }
        let Some(threads) = std::env::var("VICTORY_TEST_LOAD").ok().and_then(|v| v.trim().parse::<usize>().ok()) else { return };
        for t in 0..threads {
            std::thread::spawn(move || {
                let (mut words, mut sum) = (vec![t as u64; 4 << 17], 0u64);
                loop {
                    pass(&mut words, &mut sum);
                    PASSES.fetch_add(1, Ordering::Relaxed);
                    // SAFETY: a plain query.
                    RAN_ON.fetch_or(1 << unsafe { GetCurrentProcessorNumber() }, Ordering::Relaxed);
                }
            });
        }
        std::thread::sleep(Duration::from_millis(250));
        let (began, before) = (Instant::now(), PASSES.load(Ordering::Relaxed));
        std::thread::sleep(Duration::from_secs(1));
        let rate = (PASSES.load(Ordering::Relaxed) - before) as f64 / began.elapsed().as_secs_f64();
        let (mut words, mut sum, began) = (vec![1u64; 4 << 17], 0u64, Instant::now());
        for _ in 0..256 {
            pass(&mut words, &mut sum);
        }
        let one = began.elapsed().as_secs_f64() * 1e3;
        let on = RAN_ON.load(Ordering::Relaxed);
        println!("{threads} busy threads, on logical processors {on:#x}: {rate:.0} passes a second; one more thread: 256 passes in {one:.1} ms");
    }
}
