//! Bink's movie planes read by the card from the PC's memory, where the
//! title's Bink DLL decodes them (`VICTORY_BINK_FROM_RAM`, on by default with
//! `VICTORY_PAGES_ON_CARD=1`; `0` goes back to the copy into the homes).
//!
//! Why: with the pages at home on the card (`crate::arena::homes`) every decoded
//! frame was copied from title memory into the homes of the planes' pages
//! (`victory-hle`'s `bink` told each plane written, `crate::arena`'s `wrote_by` copied
//! it: 24-30 MB a frame of "copied in by bink.rs", run
//! arena-writers-named, 2026-12-03), and the movie textures were filled
//! from title memory on top of that (`crate::texture`'s movie plane upload).
//! The decoder cannot write into the homes instead: it reads its own planes
//! (Bink2Scarlett.dll, read from its code: an in-place deblocking filter
//! over the plane it is writing, and skip blocks copied from the previous
//! frame set), and a load from the card's memory mapped for the CPU costs
//! ~540 ns (`crate::cardpool`).
//!
//! How: at `BinkRegisterFrameBuffers` each run of a section a plane is
//! shown in (one, or many: the title maps some planes from 64 KiB pages of
//! many places) is mapped once more at an address of ours and opened there
//! as a heap of the PC's memory (`OpenExistingHeapFromAddress1`, as
//! `crate::port` does; the title's own views stay free to change), with one
//! buffer placed over it; a run that cannot be opened leaves the whole plane
//! to the copy. The movie pass reads the planes as linear one-level textures
//! (`crate::texture`'s movie planes, `R8_UNORM`): a texture over a plane's
//! pages (the arena's view or the decoder's) is not made over the arena's
//! mirror, and is uploaded by copies on the card from those buffers
//! ([`upload`], [`plan`]: the rows wholly in a run straight from it, a row
//! across two runs gathered first into a few scratch rows on the card), not
//! from an upload buffer the CPU filled from title memory, and only when a
//! frame was decoded since the last one.
//!
//! A decoded frame then copies nothing: its notice only raises the plane's
//! count ([`decoded`]), which the next upload goes by. Nothing is ever
//! tile-mapped into these heaps (that removes the device, `crate::inplace`).
//! A plane the card reads some other way (a buffer, view or texture over the
//! arena's mirror, so from its homes) is copied as before from then on, and
//! said ([`over_mirror`]). The heaps go at `BinkClose`, and with the last
//! list that holds them.
//!
//! While a plane is read from the PC's memory its pages are out of the write
//! guards (`crate::watch`'s `unwatch_pages`, by physical page, so at every
//! view of them, one mapped later too): the decoder's stores through the
//! title's pool view or the arena's fault no more, and nothing is noted for
//! them. The arena's textures over them are told of each frame by
//! [`decoded`] (the card's write counts) instead. A copy of ours over them
//! (a shadow) takes them as written at every asking then. At `BinkClose`, or
//! when the plane goes back to the copy, they are guarded again.
//!
//! `VICTORY_BINK_READS=1` (off by default; a diagnostic): how the card reads
//! each plane, logged the first times: the textures made over its pages
//! (format, size, levels, flags, pitch, how they are uploaded), the buffers
//! and views made over them (and those placed over the arena's mirror), and
//! the root views bound over them (shader and slot: the pass).
#![cfg(windows)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

const PAGE: usize = 64 << 10;

/// Whether the planes are read from the PC's memory (`VICTORY_BINK_FROM_RAM`,
/// unset or anything but `0`, with `VICTORY_PAGES_ON_CARD=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::arena::homes::asked() && std::env::var_os("VICTORY_BINK_FROM_RAM").is_none_or(|v| v != "0"))
}

/// `VICTORY_BINK_READS=1`: the diagnostic of how the card reads the planes.
pub(crate) fn reads_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BINK_READS").is_some_and(|v| v == "1"))
}

/// A plane opened in the PC's memory: one [`RunRam`] for each run of a
/// section the title shows it in, in order, and the card's scratch rows for
/// the rows that straddle two runs ([`plan`]).
struct Ram {
    runs: Vec<RunRam>,
    /// Bytes of the plane (to whole 64 KiB pages).
    bytes: u64,
    /// A buffer on the card and its bytes, made at the first upload that
    /// needs it (made anew if one needs more).
    scratch: Mutex<Option<(ID3D12Resource, u64)>>,
}

/// One run of a plane opened in the PC's memory: where in the plane it
/// begins, its bytes, the buffer over it, its heap and our view of its pages
/// (dropped in this order: the heap before the view; the last two only held).
struct RunRam {
    within: usize,
    bytes: usize,
    buffer: ID3D12Resource,
    _heap: ID3D12Heap,
    _view: Arc<crate::inplace::SectionView>,
}

// SAFETY: D3D12 objects are free-threaded; the view is Send and Sync.
unsafe impl Send for Ram {}
// SAFETY: as above.
unsafe impl Sync for Ram {}

/// A registered plane.
pub(crate) struct Plane {
    movie: usize,
    /// Where the decoder writes it, and its bytes (pitch times height).
    at: usize,
    len: usize,
    /// Its 64 KiB pages (section, offset), as the title showed them at its
    /// registration.
    pages: Vec<(usize, u64)>,
    ram: Option<Ram>,
    /// Read by the card through the arena's mirror after all: copied.
    spoiled: AtomicBool,
    /// Whether its pages are out of the write guards (`crate::watch`'s
    /// `unwatch_pages`): while it is read from the PC's memory.
    unwatched: AtomicBool,
    /// Its frame's number ([`STAMP`], new at each [`decoded`]).
    generation: AtomicU64,
    /// Said in the diagnostic already: textures, buffers, root views.
    said: [AtomicU64; 3],
}

static PLANES: Mutex<Vec<Arc<Plane>>> = Mutex::new(Vec::new());

/// The planes' frame numbers, from one count: never the same twice, so a
/// texture that outlives a movie never takes the next one's first frame for
/// one it has.
static STAMP: AtomicU64 = AtomicU64::new(1);

fn stamp() -> u64 {
    STAMP.fetch_add(1, Relaxed) + 1
}

/// Counts since the last line: bytes of decoded frames left to the PC's
/// memory, bytes told for the copy; uploads from the PC's memory recorded,
/// their bytes, uploads left out (no frame since); planes opened, refused;
/// movie textures filled from title memory after all; row parts gathered;
/// bytes told decoded that are no plane of the movie's, left out.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const FROM_RAM: usize = 0;
const COPIED: usize = 1;
const UPLOADS: usize = 2;
const UPLOAD_BYTES: usize = 3;
const UNCHANGED: usize = 4;
const OPENED: usize = 5;
const REFUSED: usize = 6;
const TEXTURES_OTHERWISE: usize = 7;
const GATHERED: usize = 8;
const NOT_PLANES: usize = 9;

/// The title registered `movie`'s frame planes, `(address, bytes)` each,
/// with `BinkRegisterFrameBuffers` (`victory-hle`'s `bink`).
pub fn registered(movie: usize, planes: &[(usize, usize)]) {
    closed(movie);
    if !on() && !reads_on() {
        return;
    }
    let mut made = Vec::with_capacity(planes.len());
    let mut refused: Vec<String> = Vec::new();
    let mut runs: Vec<String> = Vec::new();
    for &(at, len) in planes {
        if at == 0 || len == 0 || !at.is_multiple_of(PAGE) {
            refused.push(format!("{at:#x}: not page-aligned"));
            continue;
        }
        let pages: Vec<(usize, u64)> = (0..len.div_ceil(PAGE)).filter_map(|i| crate::inplace::page_at(at + i * PAGE)).collect();
        if pages.len() != len.div_ceil(PAGE) {
            refused.push(format!("{at:#x}: not all shown"));
            continue;
        }
        let ram = if on() {
            match open(at, len) {
                Ok(ram) => {
                    COUNTS[OPENED].fetch_add(1, Relaxed);
                    runs.push(ram.runs.len().to_string());
                    Some(ram)
                }
                Err(why) => {
                    COUNTS[REFUSED].fetch_add(1, Relaxed);
                    refused.push(format!("{at:#x}: {why}"));
                    None
                }
            }
        } else {
            None
        };
        if reads_on() {
            let aliases: Vec<String> = crate::inplace::pages_of(at).iter().filter(|&&a| a != at).take(4).map(|a| format!("{a:#x}")).collect();
            tracing::info!(
                movie = format_args!("{movie:#x}"),
                at = format_args!("{at:#x}"),
                bytes = len,
                views = %crate::inplace::cover_layout(at, len),
                first_page_elsewhere = %aliases.join(" "),
                "Bink plane (VICTORY_BINK_READS): where it is shown"
            );
        }
        made.push(Arc::new(Plane {
            movie,
            at,
            len,
            pages,
            ram,
            spoiled: AtomicBool::new(false),
            unwatched: AtomicBool::new(false),
            generation: AtomicU64::new(stamp()),
            said: [const { AtomicU64::new(0) }; 3],
        }));
    }
    let opened = made.iter().filter(|p| p.ram.is_some()).count();
    if on() {
        tracing::info!(
            movie = format_args!("{movie:#x}"),
            planes = planes.len(),
            opened,
            runs = %runs.join(","),
            refused = %refused.join("; "),
            "Bink planes: read by the card from the PC's memory where the decoder writes them, no copy into the homes (VICTORY_BINK_FROM_RAM=0: copied)"
        );
    }
    // Their pages out of the write guards, at every view of them (the
    // decoder's stores fault no more): nothing but the card reads them, from
    // where they are written.
    for p in made.iter().filter(|p| p.ram.is_some()) {
        crate::watch::unwatch_pages(&p.pages);
        p.unwatched.store(true, Relaxed);
    }
    PLANES.lock().unwrap_or_else(|e| e.into_inner()).extend(made);
}

/// `plane`'s pages guarded again as before (it is copied into its homes from
/// now on, or let go), if they were left out.
fn guard_again(plane: &Plane) {
    if plane.unwatched.swap(false, Relaxed) {
        crate::watch::watch_pages_again(&plane.pages);
    }
}

/// Our own views of the plane `[at, at + len)`, one for each run of a
/// section the title shows it in, a heap on each and one buffer over each.
/// A run that cannot be opened: none is.
fn open(at: usize, len: usize) -> Result<Ram, String> {
    let bytes = len.next_multiple_of(PAGE);
    let host = crate::host::host().ok_or("no device")?;
    if !crate::inplace::part_opening(&host.device) {
        return Err("the device cannot open a part of memory (ID3D12Device13)".into());
    }
    let shown = crate::inplace::cover_runs(at, bytes).ok_or_else(|| format!("not all shown: {}", crate::inplace::cover_layout(at, bytes)))?;
    let mut runs = Vec::with_capacity(shown.len());
    for (i, &(run, n)) in shown.iter().enumerate() {
        let (buffer, heap, view) = open_run(&host.device, run, n).map_err(|why| format!("run {i} of {} ({run:#x}+{n:#x}): {why}", shown.len()))?;
        crate::host::name(&buffer, || format!("Bink plane {at:#x}+{len:#x}, run {i} of {}, in the PC's memory", shown.len()));
        runs.push(RunRam { within: run - at, bytes: n, buffer, _heap: heap, _view: view });
    }
    Ok(Ram { runs, bytes: bytes as u64, scratch: Mutex::new(None) })
}

/// One run of a section at `[at, at + bytes)` (whole 64 KiB pages) mapped
/// once more at an address of ours, opened there as a heap of the PC's
/// memory (`OpenExistingHeapFromAddress1`, as `crate::port` does; the
/// title's own views stay free to change) and a buffer placed over it.
fn open_run(device: &ID3D12Device, at: usize, bytes: usize) -> Result<(ID3D12Resource, ID3D12Heap, Arc<crate::inplace::SectionView>), String> {
    if !at.is_multiple_of(PAGE) || !bytes.is_multiple_of(PAGE) {
        return Err("not whole 64 KiB pages".into());
    }
    let crate::inplace::Cover::Run(_, offset) = crate::inplace::cover(at, bytes) else {
        return Err(format!("not one run of one section: {}", crate::inplace::cover_layout(at, bytes)));
    };
    // (A duplicate of the section's handle, of this very section: the one
    // the eligibility was judged on.)
    let Some(stretch) = crate::inplace::native_stretch(at, bytes) else {
        return Err("its section may not be opened by the host".into());
    };
    let view = crate::inplace::SectionView::map(stretch.section as usize, offset, bytes).ok_or("no view of its pages")?;
    drop(stretch);
    if !crate::inplace::committed(view.base(), bytes) {
        return Err("its pages are not committed".into());
    }
    let heap = crate::inplace::open(device, crate::inplace::From::Part(view.base(), bytes)).map_err(|e| format!("not opened: {e}"))?;
    let buffer = crate::inplace::place(device, &heap, 0, bytes as u64).map_err(|e| format!("no buffer placed: {e}"))?;
    Ok((buffer, heap, view))
}

/// The title closed `movie` (`BinkClose`): its planes are let go (their heaps
/// go with the last list or copy that holds them) and their pages guarded
/// again.
pub fn closed(movie: usize) {
    let gone: Vec<Arc<Plane>> = {
        let mut all = PLANES.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, kept) = std::mem::take(&mut *all).into_iter().partition(|p| p.movie == movie);
        *all = kept;
        gone
    };
    for p in &gone {
        guard_again(p);
    }
}

/// A frame of `movie` was decoded into its plane at `at`: whether the card
/// reads that plane from the PC's memory (its count is raised, nothing is
/// copied). `false`: the caller tells the plane written (`len` bytes), to be
/// copied as before.
pub fn decoded(movie: usize, at: usize, len: usize) -> bool {
    let (plane, movie_known) = {
        let all = PLANES.lock().unwrap_or_else(|e| e.into_inner());
        (all.iter().find(|p| p.movie == movie && p.at == at).cloned(), all.iter().any(|p| p.movie == movie))
    };
    match plane {
        // Not a plane of a movie whose planes were read exactly from its
        // frame sets: `victory-hle`'s `bink` takes more, reading on past
        // the frame sets (a pointer of the DLL's own, 0x9073302d0 in run
        // bink-B2-ram, 33 KB "pitch", 72 MB told written at each frame).
        // Nothing decodes into it: not told.
        None if on() && movie_known => {
            COUNTS[NOT_PLANES].fetch_add(len as u64, Relaxed);
            true
        }
        Some(p) if p.ram.is_some() && !p.spoiled.load(Relaxed) => {
            p.generation.store(stamp(), Relaxed);
            COUNTS[FROM_RAM].fetch_add(p.len as u64, Relaxed);
            // The arena's textures over its pages go by the card's write
            // counts (`crate::arena::homes`' `noticed_print`), which the
            // guards' faults raised: raised here instead, at every view.
            for &(section, offset) in &p.pages {
                for (view, n) in crate::inplace::views_of_section(section, offset, PAGE) {
                    crate::cardpool::card_written(view as u64, n as u64);
                }
            }
            true
        }
        _ => {
            COUNTS[COPIED].fetch_add(len as u64, Relaxed);
            false
        }
    }
}

/// The planes, out of the lock.
fn planes() -> Vec<Arc<Plane>> {
    PLANES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The plane whose pages title memory `[at, at + len)` shows, in order from
/// its first page on, and where in the plane `at` falls.
fn over(at: usize, len: usize) -> Option<(Arc<Plane>, usize)> {
    if len == 0 {
        return None;
    }
    let all = planes();
    if all.is_empty() {
        return None;
    }
    let first = crate::inplace::page_at(at & !(PAGE - 1))?;
    let (plane, index) = all.iter().find_map(|p| p.pages.iter().position(|&page| page == first).map(|i| (p.clone(), i)))?;
    let within = index * PAGE + at % PAGE;
    if within + len > plane.pages.len() * PAGE {
        return None;
    }
    let end = (at + len).div_ceil(PAGE) * PAGE;
    let mut page = (at & !(PAGE - 1)) + PAGE;
    let mut i = index + 1;
    while page < end {
        if crate::inplace::page_at(page) != Some(plane.pages[i]) {
            return None;
        }
        page += PAGE;
        i += 1;
    }
    Some((plane, within))
}

/// Whether `[at, at + len)` shows any page of a plane.
fn touches(at: usize, len: usize) -> Option<Arc<Plane>> {
    let all = planes();
    if all.is_empty() || len == 0 {
        return None;
    }
    // (A huge range is not walked page by page: the planes' pages' views are
    // looked for in it instead.)
    if len / PAGE > 4096 {
        let end = at.saturating_add(len);
        return all.into_iter().find(|p| (0..p.pages.len()).any(|i| crate::inplace::pages_of(p.at + i * PAGE).iter().any(|&v| v < end && v + PAGE > at)));
    }
    let mut page = at & !(PAGE - 1);
    while page < at.saturating_add(len) {
        if let Some(key) = crate::inplace::page_at(page)
            && let Some(p) = all.iter().find(|p| p.pages.contains(&key))
        {
            return Some(p.clone());
        }
        page += PAGE;
    }
    None
}

/// A texture's memory over a plane read from the PC's memory: the plane, and
/// where in it the texture begins.
#[derive(Clone)]
pub(crate) struct Source {
    plane: Weak<Plane>,
    within: usize,
    /// The texture's bytes (to find its plane again: the texture may outlive
    /// a movie and show the next one's).
    len: usize,
}

/// A texture is made over title memory `[at, at + len)`: if it lies on a
/// plane read from the PC's memory, its upload is taken from there
/// ([`upload`]) and it is not made over the arena's mirror.
pub(crate) fn source(at: usize, len: usize) -> Option<Source> {
    if !on() {
        return None;
    }
    let (plane, within) = over(at, len)?;
    if plane.ram.is_none() || plane.spoiled.load(Relaxed) {
        return None;
    }
    Some(Source { plane: Arc::downgrade(&plane), within, len })
}

/// What a list that copies from a plane holds until it is reset (the
/// plane's buffer, heap and view with it).
pub(crate) struct Held(#[allow(dead_code)] Arc<Plane>);

// SAFETY: as `Ram`.
unsafe impl Send for Held {}

/// An upload of a movie texture from its plane in the PC's memory: the
/// copies ([`plan`]), the runs' buffers, the card's scratch rows if any, the
/// plane's count of frames now, and what the list holds.
pub(crate) struct Upload {
    plan: Plan,
    buffers: Vec<ID3D12Resource>,
    scratch: Option<ID3D12Resource>,
    pub(crate) generation: u64,
    pub(crate) held: Held,
}

/// The rows of a movie texture: how many, their bytes and how far apart.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows {
    pub(crate) rows: usize,
    pub(crate) bytes: usize,
    pub(crate) pitch: usize,
}

/// The upload of the movie texture over `src` at title address `memory`:
/// `rows`, the title's rows `title_pitch` apart;
/// `whole`, one level from the texture's first byte. `Err`: why not (the
/// caller fills it from title memory as before, counted).
pub(crate) fn upload(src: &Source, memory: usize, rows: Rows, title_pitch: usize, whole: bool) -> Result<Upload, &'static str> {
    let up = upload_checked(src, memory, rows, title_pitch, whole);
    if let Err(why) = &up {
        COUNTS[TEXTURES_OTHERWISE].fetch_add(1, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            tracing::info!(why, "Bink planes: a movie texture over a plane in the PC's memory is filled from title memory instead (VICTORY_BINK_FROM_RAM)");
        }
    }
    up
}

fn upload_checked(src: &Source, memory: usize, rows: Rows, title_pitch: usize, whole: bool) -> Result<Upload, &'static str> {
    let Rows { pitch, .. } = rows;
    let bytes = (rows.rows.max(1) - 1) * pitch + rows.bytes;
    // The copy reads the title's rows as they lie.
    if !whole {
        return Err("not one level from its start");
    }
    if title_pitch != pitch {
        return Err("the title's pitch is not the host's");
    }
    let (plane, within) = match src.plane.upgrade() {
        Some(plane) => (plane, src.within),
        None => over(memory, src.len).ok_or("its movie is closed")?,
    };
    let ram = plane.ram.as_ref().ok_or("the plane is not open")?;
    if plane.spoiled.load(Relaxed) {
        return Err("the plane is read over the mirror too");
    }
    if within as u64 + bytes as u64 > ram.bytes {
        return Err("the texture runs past the plane");
    }
    if rows.rows == 0 || rows.bytes > pitch || !pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize) {
        return Err("its rows are not ones a copy takes");
    }
    // Still these pages there (one look, at the first).
    if crate::inplace::page_at(memory & !(PAGE - 1)) != plane.pages.get(within / PAGE).copied() {
        return Err("the title shows other pages there now");
    }
    let runs: Vec<(usize, usize)> = ram.runs.iter().map(|r| (r.within, r.bytes)).collect();
    let plan = plan(&runs, within, rows).ok_or("its rows are not all in the plane's runs")?;
    let scratch = if plan.scratch == 0 { None } else { Some(scratch(ram, plan.scratch).ok_or("no scratch rows on the card")?) };
    let buffers = ram.runs.iter().map(|r| r.buffer.clone()).collect();
    let generation = plane.generation.load(Relaxed);
    Ok(Upload { plan, buffers, scratch, generation, held: Held(plane) })
}

/// The plane's scratch rows on the card, at least `bytes` of them.
fn scratch(ram: &Ram, bytes: u64) -> Option<ID3D12Resource> {
    let mut scratch = ram.scratch.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((buffer, n)) = scratch.as_ref()
        && *n >= bytes
    {
        return Some(buffer.clone());
    }
    let host = crate::host::host()?;
    let bytes = bytes.next_multiple_of(PAGE as u64);
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a plain buffer description; the out pointer is ours.
    unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    }
    .ok()?;
    let made = made?;
    crate::host::name(&made, || "Bink plane rows across runs".to_string());
    *scratch = Some((made.clone(), bytes));
    Some(made)
}

/// One copy into a movie texture: `rows` rows from row `row` on, read from
/// run `from` (or the scratch rows: `None`) at byte `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    from: Option<usize>,
    offset: usize,
    row: usize,
    rows: usize,
}

/// A part of a row gathered on the card into the scratch rows: `bytes` from
/// run `run` at `offset` to the scratch's byte `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gather {
    run: usize,
    offset: usize,
    to: usize,
    bytes: usize,
}

/// How a texture's rows are copied from a plane's runs.
#[derive(Debug, Default, PartialEq, Eq)]
struct Plan {
    pieces: Vec<Piece>,
    gathers: Vec<Gather>,
    /// Bytes of scratch rows it takes.
    scratch: u64,
}

/// The copies of a texture's `rows`, beginning at byte `within` of a plane
/// whose runs are `runs` ((where in the plane, bytes), in order, end to
/// end): the rows wholly in one run, from a 512-byte boundary of it, one
/// copy from that run; each other row (across two runs, or the first of a
/// run off the boundary) gathered first on the card into the scratch rows by
/// copies of buffers, one 512-byte aligned slot a row, and copied from
/// there. `None`: a row lies past the runs.
fn plan(runs: &[(usize, usize)], within: usize, rows: Rows) -> Option<Plan> {
    let align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize;
    let slot = rows.pitch.max(rows.bytes).next_multiple_of(align);
    let run_of = |at: usize| runs.iter().position(|&(w, n)| w <= at && at < w + n);
    let mut plan = Plan::default();
    let mut row = 0;
    while row < rows.rows {
        let start = within + row * rows.pitch;
        let k = run_of(start)?;
        let (w, n) = runs[k];
        if start + rows.bytes <= w + n && (start - w).is_multiple_of(align) {
            let mut end = row + 1;
            while end < rows.rows && within + end * rows.pitch + rows.bytes <= w + n {
                end += 1;
            }
            plan.pieces.push(Piece { from: Some(k), offset: start - w, row, rows: end - row });
            row = end;
            continue;
        }
        let to = plan.scratch as usize;
        let mut done = 0;
        while done < rows.bytes {
            let at = start + done;
            let k = run_of(at)?;
            let (w, n) = runs[k];
            let bytes = (w + n - at).min(rows.bytes - done);
            plan.gathers.push(Gather { run: k, offset: at - w, to: to + done, bytes });
            done += bytes;
        }
        plan.pieces.push(Piece { from: None, offset: to, row, rows: 1 });
        plan.scratch += slot as u64;
        row += 1;
    }
    Some(plan)
}

/// Records `up` on `list`: into subresource `subresource` of `texture`, its
/// rows laid out as `footprint` (one level, from the texture's first byte).
/// The runs' buffers it reads and the scratch rows are kept by the list.
pub(crate) fn record(list: &crate::host::HostList, texture: &ID3D12Resource, subresource: u32, footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, up: &Upload) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
    };
    let mut used = vec![false; up.buffers.len()];
    for k in up.plan.pieces.iter().filter_map(|p| p.from).chain(up.plan.gathers.iter().map(|g| g.run)) {
        used[k] = true;
    }
    for (buffer, _) in up.buffers.iter().zip(&used).filter(|(_, used)| **used) {
        list.keep(buffer);
    }
    let scratch = up.scratch.as_ref().filter(|_| !up.plan.gathers.is_empty());
    if let Some(scratch) = scratch {
        list.keep(scratch);
        // SAFETY: an open list; live buffers. The scratch is in the common
        // state between uploads (each one's last barrier).
        unsafe {
            crate::barstat::rb(&list.list, &[crate::host::transition(scratch, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            for g in &up.plan.gathers {
                list.list.CopyBufferRegion(scratch, g.to as u64, &up.buffers[g.run], g.offset as u64, g.bytes as u64);
            }
            crate::barstat::rb(&list.list, &[crate::host::transition(scratch, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
    }
    for p in &up.plan.pieces {
        let Some(source) = p.from.map(|k| &up.buffers[k]).or(scratch) else {
            continue;
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: p.offset as u64,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: p.rows as u32, Depth: 1, ..footprint.Footprint },
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, p.row as u32, 0, &from, None) };
    }
    if let Some(scratch) = scratch {
        // SAFETY: as above.
        unsafe { crate::barstat::rb(&list.list, &[crate::host::transition(scratch, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]) };
    }
    COUNTS[GATHERED].fetch_add(up.plan.gathers.len() as u64, Relaxed);
}

/// An upload from the PC's memory was recorded (`bytes`), or left out as no
/// frame was decoded since a submitted list's.
pub(crate) fn uploaded(bytes: u64) {
    COUNTS[UPLOADS].fetch_add(1, Relaxed);
    COUNTS[UPLOAD_BYTES].fetch_add(bytes, Relaxed);
}
pub(crate) fn unchanged() {
    COUNTS[UNCHANGED].fetch_add(1, Relaxed);
}

/// Title memory `[start, start + len)` in the arena is placed over its mirror
/// (a buffer, view or texture: `what`): a plane whose pages it shows is read
/// from its homes then, and is copied into them from now on.
pub(crate) fn over_mirror(start: usize, len: usize, what: &'static str) {
    let Some(plane) = touches(start, len) else {
        return;
    };
    if reads_on() {
        say(&plane, if what == "texture" { 0 } else { 1 }, || format!("a {what} at {start:#x}+{len:#x} over the arena's mirror (the homes)"));
    }
    if on() && plane.ram.is_some() && !plane.spoiled.swap(true, Relaxed) {
        tracing::warn!(
            plane = format_args!("{:#x}", plane.at),
            what,
            start = format_args!("{start:#x}"),
            len,
            "Bink planes: a plane read from the PC's memory is read by the card over the arena's mirror too: copied into its homes from now on"
        );
        // The copy goes by the guards' notices.
        guard_again(&plane);
    }
}

/// `VICTORY_BINK_READS=1`: a texture made over title memory `[at, at + len)`
/// (`what` it is, how it is uploaded).
pub(crate) fn texture_made(at: usize, len: usize, what: impl FnOnce() -> String) {
    if !reads_on() {
        return;
    }
    if let Some(plane) = touches(at, len) {
        say(&plane, 0, || format!("a texture at {at:#x}+{len:#x}: {}", what()));
    }
}

/// `VICTORY_BINK_READS=1`: a buffer or view made over title memory in the
/// arena (any way).
pub(crate) fn buffer_made(at: u64, len: u64) {
    if !reads_on() {
        return;
    }
    if let Some(plane) = touches(at as usize, len as usize) {
        say(&plane, 1, || format!("a buffer or view made at {at:#x}+{len:#x}"));
    }
}

/// `VICTORY_BINK_READS=1`: a draw or dispatch bound a root view (`kind`) at
/// `address` for shader `hash`, root slot `slot`.
pub(crate) fn root_bound(address: u64, hash: &str, slot: u8, kind: &'static str) {
    if !reads_on() {
        return;
    }
    if let Some(plane) = touches(address as usize, 1) {
        say(&plane, 2, || format!("a root {kind} at {address:#x} for shader {hash}, slot {slot}"));
    }
}

/// One line of the diagnostic about `plane`, the first 6 of each kind.
fn say(plane: &Plane, kind: usize, line: impl FnOnce() -> String) {
    if plane.said[kind].fetch_add(1, Relaxed) >= 6 {
        return;
    }
    tracing::info!(
        movie = format_args!("{:#x}", plane.movie),
        plane = format_args!("{:#x}+{:#x}", plane.at, plane.len),
        from_ram = plane.ram.is_some() && !plane.spoiled.load(Relaxed),
        read = %line(),
        "Bink plane (VICTORY_BINK_READS): how the card reads it"
    );
}

/// The part of the mirror's line: the planes' MB a frame read from the PC's
/// memory and copied.
pub(crate) fn line(frames: f64) -> String {
    let c: [u64; 10] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames.max(1.0);
    let mb = |n: u64| n as f64 / 1e6 / frames.max(1.0);
    let [unguarded, faults, refused, skipped, opened] = crate::watch::unwatched_counts();
    let (open, spoiled) = {
        let planes = PLANES.lock().unwrap_or_else(|e| e.into_inner());
        (planes.iter().filter(|p| p.ram.is_some()).count(), planes.iter().filter(|p| p.spoiled.load(Relaxed)).count())
    };
    format!(
        "; Bink planes (VICTORY_BINK_FROM_RAM {}): {open} in the PC's memory now ({spoiled} of them read over the mirror too, copied), {} opened and {} refused since; \
         a frame {:.2} MB decoded read from the PC's memory, {:.2} MB decoded told for the copy into the homes; {:.1} uploads from the PC's memory ({:.2} MB the card read), \
         {:.1} left out (no frame since), {:.1} movie textures filled from title memory after all, {:.1} row parts gathered across runs, {:.2} MB told decoded that is no plane left out; \
         {unguarded} plane pages out of the write guards, {faults} guard faults at them, {refused} guards asked over them and not put, \
         {skipped} arena blocks of them left out of the cover and due notes, {opened} blocks opened when they were left out",
        if on() { "on" } else { "off" },
        c[OPENED],
        c[REFUSED],
        mb(c[FROM_RAM]),
        mb(c[COPIED]),
        per(c[UPLOADS]),
        mb(c[UPLOAD_BYTES]),
        per(c[UNCHANGED]),
        per(c[TEXTURES_OTHERWISE]),
        per(c[GATHERED]),
        mb(c[NOT_PLANES]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: Rows = Rows { rows: 1088, bytes: 1920, pitch: 2048 };

    #[test]
    fn one_run_is_one_copy() {
        let plan = plan(&[(0, 34 * PAGE)], 0, ROWS).unwrap();
        assert_eq!(plan.pieces, vec![Piece { from: Some(0), offset: 0, row: 0, rows: 1088 }]);
        assert!(plan.gathers.is_empty());
        assert_eq!(plan.scratch, 0);
    }

    #[test]
    fn a_row_across_runs_is_gathered() {
        // 2048-byte rows: 32 to a page; a pitch of 2304 puts row 28 across
        // the first page's end.
        let rows = Rows { rows: 40, bytes: 1920, pitch: 2304 };
        let runs = [(0, PAGE), (PAGE, PAGE)];
        let plan = plan(&runs, 0, rows).unwrap();
        let across = (0..40).find(|r| r * 2304 < PAGE && r * 2304 + 1920 > PAGE).unwrap();
        assert!(plan.pieces.iter().any(|p| p.from.is_none() && p.row == across && p.rows == 1));
        let gathered: Vec<_> = plan.gathers.iter().filter(|g| g.to < 2304_usize.next_multiple_of(512)).collect();
        assert_eq!(gathered.len(), 2);
        assert_eq!(gathered[0].run, 0);
        assert_eq!(gathered[0].offset, across * 2304);
        assert_eq!(gathered[1].run, 1);
        assert_eq!(gathered[1].offset, 0);
        assert_eq!(gathered[0].bytes + gathered[1].bytes, 1920);
        // Every row once, in order.
        let mut next = 0;
        for p in &plan.pieces {
            assert_eq!(p.row, next);
            next += p.rows;
        }
        assert_eq!(next, 40);
        // Each copy from a run starts on a 512-byte boundary of it and stays in it.
        for p in plan.pieces.iter().filter(|p| p.from.is_some()) {
            assert!(p.offset.is_multiple_of(512));
            let (_, n) = runs[p.from.unwrap()];
            assert!(p.offset + (p.rows - 1) * 2304 + 1920 <= n);
        }
    }

    #[test]
    fn rows_past_the_runs_are_refused() {
        assert!(plan(&[(0, PAGE)], 0, ROWS).is_none());
    }
}
