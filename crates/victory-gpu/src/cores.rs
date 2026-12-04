//! Which processors our own threads run on, where a processor has two kinds
//! of cores, and the whole process where it has two sizes of last-level cache
//! (`VICTORY_CACHE_CORES`). `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this). Once the title
//! pins its threads, ours are placed beside them ([`decide`]); that idea is
//! from Biskwit/VIctory-reloaded d923220, GPL-3.0-or-later.

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster), its logical processor and its physical core index.
fn cpu_sets() -> Vec<(u32, u8, u8, u8)> {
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
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.LogicalProcessorIndex, set.CoreIndex));
        }
        at += info.Size as usize;
    }
    sets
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

/// Asks the system to run the calling thread, one below the frame's in priority (a pipeline maker, DirectStorage's), on
/// the half the process was not put on ([`place_process`]); nothing where it was not. Parking goes before it.
pub(crate) fn keep_off_the_frames_cores(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    let Some((_, rest)) = placed() else { return };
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

/// A logical processor of group 0: its set id, its number, its physical core
/// index, its efficiency class (higher is faster) and the last-level cache it
/// is under (an index into [`Machine::caches`]).
#[derive(Clone, Copy, Debug)]
struct Lp {
    id: u32,
    lp: u8,
    core: u8,
    class: u8,
    cache: usize,
}

impl Lp {
    fn bit(&self) -> u64 {
        if self.lp < 64 { 1 << self.lp } else { 0 }
    }
}

/// What this machine is: its logical processors, and its last-level caches
/// (the logical processors under each, a bit each, and their bytes).
#[derive(Debug)]
struct Machine {
    lps: Vec<Lp>,
    caches: Vec<(u64, u32)>,
}

impl Machine {
    /// This PC's, read once.
    fn here() -> &'static Machine {
        static HERE: std::sync::OnceLock<Machine> = std::sync::OnceLock::new();
        HERE.get_or_init(|| Machine::of(&cpu_sets(), &last_level_caches()))
    }

    /// From [`cpu_sets`] and [`last_level_caches`].
    fn of(sets: &[(u32, u8, u8, u8)], caches: &[(usize, u32)]) -> Machine {
        let caches: Vec<(u64, u32)> = caches.iter().map(|c| (c.0 as u64, c.1)).collect();
        let lps = sets
            .iter()
            .map(|s| Lp {
                id: s.0,
                lp: s.2,
                core: s.3,
                class: s.1,
                cache: caches.iter().position(|c| s.2 < 64 && c.0 >> s.2 & 1 != 0).unwrap_or(0),
            })
            .collect();
        Machine { lps, caches }
    }

    fn all(&self) -> u64 {
        self.lps.iter().fold(0, |m, l| m | l.bit())
    }

    /// The logical processors of the fastest class (all where they are alike).
    fn fast(&self) -> u64 {
        let best = self.lps.iter().map(|l| l.class).max().unwrap_or(0);
        self.lps.iter().filter(|l| l.class == best).fold(0, |m, l| m | l.bit())
    }

    fn core(&self, core: u8) -> u64 {
        self.lps.iter().filter(|l| l.core == core).fold(0, |m, l| m | l.bit())
    }

    fn under(&self, cache: usize) -> u64 {
        self.lps.iter().filter(|l| l.cache == cache).fold(0, |m, l| m | l.bit())
    }

    fn ids(&self, mask: u64) -> Vec<u32> {
        self.lps.iter().filter(|l| mask & l.bit() != 0).map(|l| l.id).collect()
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
        let caches: Vec<String> =
            self.caches.iter().map(|c| format!("{} {} MB", processors(c.0 & self.all()), c.1 >> 20)).collect();
        format!("{} logical processors on {} cores ({smt}), {kinds}, caches {}", self.lps.len(), cores.len(), caches.join(", "))
    }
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
    /// and 3 of [`stage`]).
    lists: u64,
    /// The helpers a frame waits for one by one (stage 1).
    helpers: u64,
    /// The cache the title's threads are busiest under.
    home: usize,
}

/// Where our threads go on `m`, the title's threads having been given `masks`
/// (after `victory-hle`'s remap: what they run on), the submitting thread's
/// core being `kept` where it has one of its own already
/// ([`keep_submit_core`]). `None`: the title pins nothing (yet).
///
/// - The submitting thread, the one thread the frame waits for: on a fast
///   core the title leaves wholly free (both SMT siblings), under the cache
///   its threads are busiest under if there is one there; else on a free
///   logical processor whose sibling the title has; else on the fast core it
///   loads least (a thread's load spread over the processors its mask
///   allows). Its core is kept for it, but where it shares one of the title's.
/// - The list translators (and the helpers that share work out) on the slow
///   processors the title leaves; where there are not enough (an eighth of
///   all, two at least), on all it leaves, free cores and free siblings;
///   where it leaves too few, anywhere but the submitting thread's core.
/// - The helpers a frame waits for one by one stay on the fast cores (the
///   free ones if there are enough), off the submitting thread's core. They
///   go to the slow cores nowhere: on one the frame would wait longer.
/// - Each set kept to the cache the title's threads are busiest under, where
///   enough of it is there.
///
/// Where one last-level cache is half again as large as another or more (3D
/// V-Cache on one CCD), all of ours stay under the title's home cache, on its
/// cores if need be: the submitting thread on the core there the title loads
/// least (the last such, core 0 taking most interrupts), kept for it; the rest
/// on the free processors there, else on all there but the submitting
/// thread's core. The list translators too: the thread that serves the line
/// of submissions waits for their translations (`list::thin`). With them all
/// on the other CCD of a 7900X3D (the title on 0-13, ours on 14-23), frames
/// were 1.7-3.4 ms slower once settled, median 37.3-38.7 ms against 35.3-36.6
/// (in-run A/B of 15 s phases, about 4,500 draws a frame, 2026-12-03): the
/// way between the CCDs cost more than the free cores gained.
fn decide(m: &Machine, masks: &[u64], kept: Option<u8>) -> Option<Placement> {
    let all = m.all();
    // A mask of every processor (or of none here) pins nothing.
    let masks: Vec<u64> = masks.iter().map(|k| k & all).filter(|&k| k != 0 && k != all).collect();
    let pinned = masks.iter().fold(0, |p, k| p | k);
    if pinned == 0 {
        return None;
    }
    let load = |bits: u64| -> f32 { masks.iter().map(|k| (k & bits).count_ones() as f32 / k.count_ones() as f32).sum() };
    let bytes = |c: usize| m.caches.get(c).map_or(0, |c| c.1);
    let home = (0..m.caches.len().max(1))
        .max_by(|&a, &b| load(m.under(a)).total_cmp(&load(m.under(b))).then(bytes(a).cmp(&bytes(b))).then(b.cmp(&a)))
        .unwrap_or(0);
    let fast = m.fast();
    let sizes = || m.caches.iter().filter(|c| c.0 & all != 0).map(|c| u64::from(c.1));
    let vcache = m.caches.len() > 1 && sizes().max().unwrap_or(0) * 2 >= sizes().min().unwrap_or(0) * 3;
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
            let at_home = m.lps.iter().any(|l| l.bit() & fast != 0 && l.cache == home);
            let best = m.lps.iter().filter(|l| l.bit() & fast != 0 && !(vcache && at_home && l.cache != home)).min_by(|a, b| {
                let order = if vcache { b.lp.cmp(&a.lp) } else { a.lp.cmp(&b.lp) };
                tier(a)
                    .cmp(&tier(b))
                    .then((a.cache != home).cmp(&(b.cache != home)))
                    .then(load(m.core(a.core)).total_cmp(&load(m.core(b.core))))
                    .then(order)
            });
            match best {
                None => (0, 0),
                Some(l) => match tier(l) {
                    0 => (m.core(l.core), m.core(l.core)),
                    1 => (m.core(l.core) & !pinned, m.core(l.core)),
                    // Under the V-Cache, on the title's own core: the rest
                    // of ours kept off it all the same.
                    _ if vcache => (m.core(l.core), m.core(l.core)),
                    // On the title's own processors: its threads there are
                    // not kept off, so ours are not either.
                    _ => (m.core(l.core), 0),
                },
            }
        }
    };
    let free = all & !pinned & !taken;
    let slow = all & !fast;
    let least = (m.lps.len() / 8).max(2) as u32;
    let home_bits = m.under(home);
    let narrow = |set: u64| if (set & home_bits).count_ones() >= least { set & home_bits } else { set };
    if vcache {
        let there = |kind: u64| {
            if (free & kind & home_bits).count_ones() >= least { free & kind & home_bits } else { home_bits & kind & !taken }
        };
        return Some(Placement { submit, lists: there(all), helpers: there(fast), home });
    }
    let lists = if (free & slow).count_ones() >= least {
        narrow(free & slow)
    } else if free.count_ones() >= least {
        narrow(free)
    } else if taken != 0 {
        all & !taken
    } else {
        0
    };
    let helpers = if (free & fast).count_ones() >= least {
        narrow(free & fast)
    } else if taken != 0 {
        fast & !taken
    } else {
        0
    };
    Some(Placement { submit, lists, helpers, home })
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
/// no other switch.
fn placing() -> bool {
    let placed = PLACED.load(std::sync::atomic::Ordering::Acquire);
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACE_OURS") {
        return on && !placed;
    }
    !placed
}

/// The logical processors of one fast core (both SMT siblings, the last fast
/// core) that `victory-hle` keeps the title's threads off, so that [`decide`]
/// finds that core free and gives it to the submitting thread alone; none
/// where the title leaves a fast core free by itself ([`free_core_mask`]), or
/// where our threads are not placed ([`placing`]: a diagnostics run's
/// `VICTORY_AB` naming `VICTORY_PLACE_OURS` turns this off with the rest).
///
/// Why: where the title's processors cover every fast one, `decide` could only
/// put the submitting thread on a fast core beside title threads. On a Ryzen
/// AI 9 HX 370 (fast 0-7, the title's 0-7 and 0-13 there) it was on 6-7 and
/// stood ready for a processor 23 % of the time (1-4 ms at a time, about 107
/// times a frame) while 0-5 were 45 % idle (WPR trace, 2026-12-03). With the
/// title kept off 6-7, in-run A/B of 20 s phases (four pairs in the world,
/// about 6,300 draws a frame): median 43.7-44.9 ms against 48.6-49.7, p90
/// 54.2-55.5 against 60.0-64.1.
pub fn submit_free_core() -> usize {
    if placing() { free_core_mask(Machine::here()) } else { 0 }
}

/// How many of its processors the title pins its threads to: its 0-13, which
/// `victory-hle` maps onto the host's fastest first.
const TITLE_PROCESSORS: u32 = 14;

/// The last fast core's logical processors where the title's processors
/// cover every fast one (no more than [`TITLE_PROCESSORS`] of them) and there
/// are four fast cores or more, so that it keeps three; none otherwise (an
/// i9-13900K or an eight-core Ryzen: the title leaves a fast core free).
fn free_core_mask(m: &Machine) -> usize {
    let fast = m.fast();
    let mut cores: Vec<u8> = m.lps.iter().filter(|l| l.bit() & fast != 0).map(|l| l.core).collect();
    cores.sort_unstable();
    cores.dedup();
    if fast.count_ones() > TITLE_PROCESSORS || cores.len() < 4 {
        return 0;
    }
    let Some(last) = m.lps.iter().filter(|l| l.bit() & fast != 0).max_by_key(|l| l.lp) else {
        return 0;
    };
    m.core(last.core) as usize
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

/// The title's threads were placed again (`victory-hle`, a change of
/// `VICTORY_TITLE_SLOW_SPREAD` in an A/B run): `masks` is what each has now.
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
    let decided = if on { decide(m, &masks, kept) } else { None };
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
            home_cache = p.home,
            submit = %format_args!("{} ({})", if kept.is_some() { "its own core".to_string() } else { at(p.submit) }, count(|r| *r == Role::Submit)),
            lists = %format_args!("{} ({})", at(p.lists), count(|r| *r == Role::List)),
            helpers = %format_args!("{} ({})", at(p.helpers), count(|r| matches!(r, Role::Helper(_)))),
            failed,
            "our threads placed beside the title's (threads so far in brackets; a diagnostics run can turn it off with VICTORY_AB naming VICTORY_PLACE_OURS)"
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

    /// i9-13900K: eight fast cores with two logical processors each (0-15),
    /// sixteen slow ones (16-31), one cache. The title has 0-13: the
    /// submitting thread on the fast core it leaves, the translators on the
    /// slow cores, the helpers on the fast cores but the submitting thread's.
    #[test]
    fn on_a_hybrid_the_submitting_thread_gets_the_free_fast_core_and_the_lists_the_slow_ones() {
        let mut sets = Vec::new();
        for lp in 0..32u8 {
            let (class, core) = if lp < 16 { (1, lp / 2) } else { (0, lp - 8) };
            sets.push((256 + u32::from(lp), class, lp, core));
        }
        let m = Machine::of(&sets, &[(0xffff_ffff, 36 * MB)]);
        let p = decide(&m, &TITLE, None).unwrap();
        assert_eq!(p.submit, 0xc000);
        assert_eq!(p.lists, 0xffff_0000);
        assert_eq!(p.helpers, 0x3fff);
        assert_eq!(processors(p.submit), "14-15");
        // Before the title pins anything, and with masks of every processor:
        // nothing decided.
        assert_eq!(decide(&m, &[], None), None);
        assert_eq!(decide(&m, &[0xffff_ffff, u64::MAX], None), None);
    }

    /// Ryzen AI 9 HX 370: four fast cores (0-7) and eight slow ones (8-23),
    /// SMT. The title's 0-7 are every fast processor: the submitting thread
    /// would share a core with its threads, so they are kept off the last
    /// fast core (6-7), which is then its alone. Where the title leaves a
    /// fast core free, or would keep fewer than three, nothing is kept.
    #[test]
    fn with_the_title_on_every_fast_core_one_is_kept_free_for_the_submitting_thread() {
        let m = machine(12, 2, |c| u8::from(c < 4), |c| usize::from(c >= 4), &[16 * MB, 8 * MB]);
        assert_eq!(free_core_mask(&m), 0xc0);
        // Six cores alike with SMT (12 processors, all the title's): the last.
        assert_eq!(free_core_mask(&machine(6, 2, |_| 0, |_| 0, &[32 * MB])), 0xc00);
        // Eight cores alike with SMT (16 processors, as an i9-13900K's fast
        // ones): the title's 0-13 leave 14-15, nothing kept.
        assert_eq!(free_core_mask(&machine(8, 2, |_| 0, |_| 0, &[32 * MB])), 0);
        // Three fast cores: nothing kept.
        assert_eq!(free_core_mask(&machine(10, 2, |c| u8::from(c < 3), |_| 0, &[8 * MB])), 0);
        assert_eq!(decide(&m, &TITLE, None).unwrap().submit, 0xc0);
        let off = free_core_mask(&m) as u64;
        let kept: Vec<u64> = TITLE.iter().map(|k| if k & !off != 0 { k & !off } else { *k }).collect();
        assert!(kept.iter().all(|k| k & off == 0));
        let p = decide(&m, &kept, None).unwrap();
        // (Its caches, 16 and 8 MB, count as V-Cache: the helpers stay as
        // they were, as in the run.)
        assert_eq!((p.submit, p.helpers), (0xc0, 0));
        // One fast core only: nothing kept from the title.
        let m = machine(4, 2, |c| u8::from(c < 1), |_| 0, &[8 * MB]);
        assert_eq!(free_core_mask(&m), 0);
    }

    /// Ryzen 9 7950X3D: two caches of eight cores with SMT, the larger on
    /// the first (0-15). The title has 0-13: the submitting thread on the
    /// free core under the larger cache, the rest of ours there too, on the
    /// title's cores (the other CCD is too far for what the frame waits for).
    #[test]
    fn on_a_v_cache_part_ours_stay_under_the_titles_cache() {
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[96 * MB, 32 * MB]);
        let p = decide(&m, &TITLE, None).unwrap();
        assert_eq!((p.home, p.submit), (0, 0xc000));
        assert_eq!(p.lists, 0x3fff);
        assert_eq!(p.helpers, 0x3fff);
        // A title that pins only 0-7: the submitting thread on the last free
        // core under its cache, the rest of that cache ours.
        let p = decide(&m, &[0xff], None).unwrap();
        assert_eq!(p.submit, 0xc000);
        assert_eq!(p.lists, 0x3f00);
        // With a core of its own (`VICTORY_CACHE_CORES=1` or
        // `VICTORY_SUBMIT_CORE_ALONE=1`), the submitting thread is left
        // there and ours kept off it.
        let p = decide(&m, &TITLE, Some(7)).unwrap();
        assert_eq!(p.submit, 0);
        assert_eq!(p.lists, 0x3fff);
    }

    /// Ryzen 9 7950X: two caches alike. The submitting thread on the free
    /// core under the title's, ours on the other CCD, where all is free.
    #[test]
    fn on_two_caches_alike_ours_go_to_the_free_ccd() {
        let m = machine(16, 2, |_| 0, |c| usize::from(c >= 8), &[32 * MB, 32 * MB]);
        let p = decide(&m, &TITLE, None).unwrap();
        assert_eq!((p.home, p.submit), (0, 0xc000));
        assert_eq!(p.lists, 0xffff_0000);
        assert_eq!(p.helpers, 0xffff_0000);
    }

    /// The Ryzen 9 7900X3D here: two caches of six cores with SMT, the
    /// larger on 0-11; the title gives its threads 0xff, 0x1f00, 0x2000 and
    /// 0x3fff (and all 24, and none; log of 2026-12-03). Nothing is free
    /// under its cache, and ours stay there all the same: the submitting
    /// thread on the last of the cores the title loads least (its pool of
    /// 0-7), the rest of ours on the others there.
    #[test]
    fn on_this_ryzen_ours_stay_on_the_v_cache_ccd_beside_the_title() {
        let m = machine(12, 2, |_| 0, |c| usize::from(c >= 6), &[96 * MB, 32 * MB]);
        let p = decide(&m, &[0xff_ffff, 0, 0x3fff, 0x1f00, 0xff, 0x2000], None).unwrap();
        assert_eq!(p.home, 0);
        assert_eq!(processors(p.submit), "6-7");
        assert_eq!(processors(p.lists), "0-5,8-11");
        assert_eq!(processors(p.helpers), "0-5,8-11");
        assert_eq!(m.describe(), "24 logical processors on 12 cores (SMT), one class, caches 0-11 96 MB, 12-23 32 MB");
    }

    /// An eight-core Ryzen with SMT and one cache: the title has seven
    /// cores, the submitting thread the eighth, ours anywhere but there.
    #[test]
    fn on_eight_cores_the_submitting_thread_has_the_one_the_title_leaves() {
        let m = machine(8, 2, |_| 0, |_| 0, &[32 * MB]);
        let p = decide(&m, &TITLE, None).unwrap();
        assert_eq!(p.submit, 0xc000);
        assert_eq!(p.lists, 0x3fff);
        assert_eq!(p.helpers, 0x3fff);
        // A title thread on one sibling only: the submitting thread on the
        // other where no core is wholly free.
        let p = decide(&m, &[0x7fff], None).unwrap();
        assert_eq!(p.submit, 0x8000);
        assert_eq!(p.lists, 0x3fff);
    }

    /// Four cores without SMT: the console's masks cover all four (nothing
    /// pinned); a title on three of them leaves the fourth to the submitting
    /// thread; one on all four puts it on the core loaded least, and ours
    /// stay as before.
    #[test]
    fn on_four_cores_without_smt_the_least_loaded_core_is_taken() {
        let m = machine(4, 1, |_| 0, |_| 0, &[8 * MB]);
        assert_eq!(decide(&m, &TITLE, None), None);
        let p = decide(&m, &[0b0111], None).unwrap();
        assert_eq!((p.submit, p.lists, p.helpers), (0b1000, 0b0111, 0b0111));
        // 0 and 1 share a pool of two, 2 and 3 another, 3 has a thread of its own.
        let p = decide(&m, &[0b0011, 0b1100, 0b1000], None).unwrap();
        assert_eq!((p.submit, p.lists, p.helpers), (0b0001, 0, 0));
    }

    /// Core Ultra 7 265K: fast cores 0, 1, 6-9, 18 and 19, no SMT. With
    /// `victory-hle`'s remap the title's 0-13 are the eight fast cores and
    /// six slow ones: no fast core is left, so the submitting thread goes on
    /// the fast one the title loads least and ours to the six slow ones left;
    /// with `VICTORY_TITLE_SLOW_SPREAD=1` its pools have every slow core, and
    /// the translators are left where they were.
    #[test]
    fn after_the_remap_on_a_hybrid_without_smt() {
        let fast = [0u8, 1, 6, 7, 8, 9, 18, 19];
        let m = machine(20, 1, |c| u8::from(fast.contains(&c)), |_| 0, &[30 * MB]);
        // `remap_mask` of the console's masks there (victory-hle's tests).
        let fast8 = 0b1100_0000_0011_1100_0011;
        let remapped = [fast8, 0x43c, 0xc3c, 1 << 11, fast8 | 0xc3c];
        let p = decide(&m, &remapped, None).unwrap();
        assert_eq!(processors(p.lists), "12-17");
        assert_eq!(p.submit.count_ones(), 1);
        assert_ne!(p.submit & m.fast(), 0);
        // `spread_mask`: the pools on every slow core.
        let spread = [fast8, 0x3_fc3c, 0x3_fc3c, 1 << 11, 0xf_ffff];
        let p = decide(&m, &spread, None).unwrap();
        assert_eq!(p.lists, 0);
        assert_eq!(p.helpers, 0);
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
