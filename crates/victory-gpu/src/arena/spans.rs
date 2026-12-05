//! `VICTORY_ARENA_HOOK_SPANS` (on with `VICTORY_ARENA_HOOKS=1` unless `0`):
//! a store the arena hooks (`super::hooks`) take but that is too short for a
//! 5-byte `jmp`, with no `int3` padding in reach of a 2-byte one, is patched
//! with the instructions after it: a span of whole instructions, at least 5
//! bytes, made while the title runs.
//!
//! Why: a run with store-beside (`VICTORY_STORE_BESIDE=1`) had ~10,000 guard
//! faults a frame, most of them at a few places, and the busiest were 3-byte
//! stores (`mov [rsi], rax` before an epilogue, `mov [rsi+1Ch], eax` before a
//! `jmp short` back to a loop's head, `mov [rax], rdx` at a constructor's
//! start, `lock dec dword [rcx+10h]` before a `jne short`) that the stubs
//! refused for room. The descriptor heap hooks (`victory_loader::heap_sites`)
//! patch such spans, but theirs were made offline from the title's code and
//! kept as tables; here they are made from the code at the first fault.
//!
//! - **The span** ([`take`]): decoded forward from the store (iced-x86, the
//!   decoder only) until it is 5 bytes or more. Each instruction is a store
//!   the stubs replay ([`super::hooks::parse`]; every one in the span is
//!   hooked), position independent with no branch (copied as it is), one
//!   with a RIP-relative operand (its displacement re-aimed at the same
//!   address), `jmp`/`jcc` rel8 or rel32 (re-encoded rel32 to the same
//!   target), `call rel32` (the last; it pushes the address after the span,
//!   so the title's own code is what it returns to and what an unwind sees),
//!   or `ret` (the last). After a `jmp` or `ret` that leaves it short, `int3`
//!   padding makes up the 5 bytes. Anything else refuses it, and so does a
//!   span over 16 bytes (the site file's limit).
//! - **Nothing may jump into it** ([`function`], [`check`]): the function the
//!   place is in is found in the unwind tables (`RtlLookupFunctionEntry`),
//!   with every fragment chained to it (a cold part jumps back into the hot
//!   one), decoded whole once and kept: the targets of its branches and calls
//!   and the RIP-relative addresses it names (a label taken with `lea`). A
//!   target after the span's first byte and before its end refuses it, as do
//!   no function, code that does not decode, and an indirect `jmp` that is
//!   not a tail call (no REX.W and not through a RIP-relative cell: a jump
//!   table, whose targets are not known). The span may not run past its
//!   fragment's end but for `int3` padding in no function. The targets of
//!   spans already made count too: their branches are in stubs now, not in
//!   the code a function decoded later is read from.
//! - **The stub** ([`stub`]): the span in order, each store through the arena
//!   stub of `super::hooks::stub` (its registers, flags and memory as the
//!   instruction leaves them, the lines it wrote noted), then a `jmp` to the
//!   instruction after the span, unless it ended with a `jmp`, `call` or
//!   `ret`. The place gets `jmp stub` and `int3` over the rest of the span.
//!
//! shortcut: what the unwind tables do not tell is trusted not to happen:
//! a jump into the function from outside it (other than to a fragment chained
//! to it), and C++ exception continuations that no branch of the function
//! names. A hardware exception raised by an instruction run in the stub is
//! unwound as from code with no function there.
#![cfg(windows)]

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind};

/// Whether the hooks try spans (`VICTORY_ARENA_HOOK_SPANS`, unless `0`; only
/// the hooks' patching asks, so nothing is tried without them).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ARENA_HOOK_SPANS").map_or(true, |v| v.trim() != "0"))
}

/// The longest span: what the site file keeps of a place.
pub(crate) const MAX: usize = 16;
/// The shortest: a `jmp rel32`.
const MIN: usize = 5;

/// Why no span was made at a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Code that does not decode (in the span or its function).
    Decode,
    /// A branch or call of its function targets the span's middle.
    Inside,
    /// No function in the unwind tables (or its tables could not be read).
    NoFunction,
    /// Its function holds an indirect `jmp` that is not a tail call.
    Indirect,
    /// Over [`MAX`] bytes.
    TooLong,
    /// An instruction in it that cannot be taken, or it runs past its function.
    Form,
}

/// An instruction of a span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    /// Copied as it is (its length).
    Plain(usize),
    /// With a RIP-relative operand: its length, where its displacement is.
    Rip(usize, usize),
    /// `jcc`: its length, its condition, its target.
    Jcc(usize, u8, usize),
    /// `jmp`: its length, its target. Ends the span.
    Jmp(usize, usize),
    /// `call rel32`: its length, its target. Ends the span.
    Call(usize, usize),
    /// `ret` (`ret imm16`): its length. Ends the span.
    Ret(usize),
    /// A store the arena stubs replay (its length).
    Store(usize),
    /// `int3` padding after the end (its length).
    Pad(usize),
}

impl Piece {
    pub(crate) fn len(self) -> usize {
        match self {
            Piece::Plain(n) | Piece::Rip(n, _) | Piece::Jcc(n, ..) | Piece::Jmp(n, _) | Piece::Call(n, _) | Piece::Ret(n) | Piece::Store(n) | Piece::Pad(n) => n,
        }
    }

    fn ends(self) -> bool {
        matches!(self, Piece::Jmp(..) | Piece::Call(..) | Piece::Ret(_))
    }
}

/// A span: its address, its bytes' length and its instructions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) at: usize,
    pub(crate) len: usize,
    pub(crate) pieces: Vec<Piece>,
}

impl Span {
    /// The end of its instructions, its padding left out.
    fn code_end(&self) -> usize {
        self.at + self.pieces.iter().filter(|p| !matches!(p, Piece::Pad(_))).map(|p| p.len()).sum::<usize>()
    }

    fn ends(&self) -> bool {
        self.pieces.iter().rev().find(|p| !matches!(p, Piece::Pad(_))).is_some_and(|p| p.ends())
    }
}

/// Where the opcode of `bytes` begins: past legacy prefixes and a REX.
fn opcode_at(bytes: &[u8]) -> usize {
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x2e | 0x3e | 0x26 | 0x36 | 0x64 | 0x65) {
        i += 1;
    }
    if i < bytes.len() && bytes[i] & 0xf0 == 0x40 {
        i += 1;
    }
    i
}

/// Whether the instruction `bytes` has REX.W just before its opcode.
fn rex_w(bytes: &[u8]) -> bool {
    let i = opcode_at(bytes);
    i > 0 && bytes[i - 1] & 0xf8 == 0x48
}

fn has_branch(ins: &iced_x86::Instruction) -> bool {
    ins.op_kinds().any(|k| matches!(k, OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 | OpKind::FarBranch16 | OpKind::FarBranch32))
}

enum Near {
    Jmp,
    Jcc(u8),
}

/// A `jmp` or `jcc`, rel8 or rel32 (`bytes`: the instruction's), with its condition.
fn near(ins: &iced_x86::Instruction, bytes: &[u8]) -> Option<Near> {
    if !ins.op_kinds().any(|k| k == OpKind::NearBranch64) {
        return None;
    }
    let op = opcode_at(bytes);
    match (bytes.get(op)?, bytes.get(op + 1)) {
        (0xeb | 0xe9, _) if ins.mnemonic() == Mnemonic::Jmp => Some(Near::Jmp),
        (&b @ 0x70..=0x7f, _) => Some(Near::Jcc(b & 15)),
        (0x0f, Some(&b @ 0x80..=0x8f)) => Some(Near::Jcc(b & 15)),
        _ => None,
    }
}

/// What leaves the function, traps or is a branch of a kind not re-aimed.
fn refused_mnemonic(m: Mnemonic) -> bool {
    use Mnemonic::*;
    matches!(
        m,
        Int | Int1
            | Int3
            | Into
            | Ud0
            | Ud1
            | Ud2
            | Syscall
            | Sysenter
            | Sysexit
            | Sysexitq
            | Sysret
            | Sysretq
            | Iret
            | Iretd
            | Iretq
            | Uiret
            | Hlt
            | Xbegin
            | Xabort
            | Xend
            | Retf
            | Call
            | Jmp
            | Jmpe
            | Loop
            | Loope
            | Loopne
            | Jrcxz
            | Jecxz
            | Jcxz
    )
}

/// The span from the store at `at`, whose bytes (and those after it) are
/// `code`: instructions taken until it is [`MIN`] bytes or more.
pub(crate) fn take(at: usize, code: &[u8]) -> Result<Span, Why> {
    let mut dec = Decoder::with_ip(64, code, at as u64, DecoderOptions::NONE);
    let (mut off, mut pieces) = (0usize, Vec::new());
    while off < MIN {
        if !dec.can_decode() {
            return Err(Why::Decode);
        }
        let ins = dec.decode();
        if ins.is_invalid() {
            return Err(Why::Decode);
        }
        let n = ins.len();
        let bytes = &code[off..off + n];
        let piece = if super::hooks::parse(&code[off..]).is_ok_and(|s| s.len == n) {
            Piece::Store(n)
        } else if let Some(kind) = near(&ins, bytes) {
            match kind {
                Near::Jmp => Piece::Jmp(n, ins.near_branch_target() as usize),
                Near::Jcc(cc) => Piece::Jcc(n, cc, ins.near_branch_target() as usize),
            }
        } else if ins.mnemonic() == Mnemonic::Call && n == 5 && bytes[0] == 0xe8 {
            Piece::Call(n, ins.near_branch_target() as usize)
        } else if ins.mnemonic() == Mnemonic::Ret {
            Piece::Ret(n)
        } else if has_branch(&ins) || refused_mnemonic(ins.mnemonic()) {
            return Err(Why::Form);
        } else if ins.is_ip_rel_memory_operand() {
            let offsets = dec.get_constant_offsets(&ins);
            if offsets.displacement_size() != 4 {
                return Err(Why::Form);
            }
            Piece::Rip(n, offsets.displacement_offset())
        } else {
            Piece::Plain(n)
        };
        if off == 0 && !matches!(piece, Piece::Store(_)) {
            return Err(Why::Form);
        }
        pieces.push(piece);
        off += n;
        if piece.ends() {
            if off < MIN {
                // Padding makes up the rest, after a `jmp` or `ret` only (a
                // `call` comes back to the byte after it).
                let pad = code.get(off..MIN).filter(|p| p.iter().all(|&b| b == 0xcc));
                match (piece, pad) {
                    (Piece::Jmp(..) | Piece::Ret(_), Some(p)) => {
                        pieces.push(Piece::Pad(p.len()));
                        off = MIN;
                    }
                    _ => return Err(Why::Form),
                }
            }
            break;
        }
    }
    if off > MAX {
        return Err(Why::TooLong);
    }
    Ok(Span { at, len: off, pieces })
}

/// A function as its unwind tables give it: its fragments (absolute
/// `[begin, end)`), and every address its code names (branch and call
/// targets, RIP-relative addresses), sorted.
#[derive(Debug)]
pub(crate) struct Function {
    pub(crate) frags: Vec<(usize, usize)>,
    pub(crate) targets: Vec<usize>,
}

/// What a function's code names, decoded linearly over its fragments.
pub(crate) fn scan(frags: &[(usize, usize)], read: impl Fn(usize, &mut [u8]) -> usize) -> Result<Vec<usize>, Why> {
    scan_with(frags, read, false)
}

/// [`scan`]; `tables`: an indirect jump that is not a tail call is passed
/// over (its targets are looked for in the image instead, [`referenced`]).
fn scan_with(frags: &[(usize, usize)], read: impl Fn(usize, &mut [u8]) -> usize, tables: bool) -> Result<Vec<usize>, Why> {
    let mut targets = Vec::new();
    for &(begin, end) in frags {
        let mut code = vec![0u8; end - begin];
        if read(begin, &mut code) != code.len() {
            return Err(Why::Decode);
        }
        let mut dec = Decoder::with_ip(64, &code, begin as u64, DecoderOptions::NONE);
        let mut ins = iced_x86::Instruction::default();
        while dec.can_decode() {
            let off = dec.position();
            dec.decode_out(&mut ins);
            if ins.is_invalid() {
                return Err(Why::Decode);
            }
            if has_branch(&ins) {
                targets.push(ins.near_branch_target() as usize);
            } else if ins.mnemonic() == Mnemonic::Jmp {
                // An indirect jump: a tail call (REX.W, or through an import's
                // cell) leaves the function; any other may be a table's.
                if !ins.is_ip_rel_memory_operand() && !rex_w(&code[off..off + ins.len()]) && !tables {
                    return Err(Why::Indirect);
                }
            }
            if ins.is_ip_rel_memory_operand() {
                targets.push(ins.ip_rel_memory_address() as usize);
            }
        }
    }
    targets.sort_unstable();
    targets.dedup();
    Ok(targets)
}

/// The span may be patched in `f`: inside a fragment (its padding past the
/// end in no function, `free`), no target strictly inside it.
pub(crate) fn check(span: &Span, f: &Function, moved: &[usize], free: impl Fn(usize) -> bool) -> Result<(), Why> {
    let Some(&(_, end)) = f.frags.iter().find(|&&(b, e)| span.at >= b && span.at < e) else {
        return Err(Why::NoFunction);
    };
    if span.code_end() > end {
        return Err(Why::Form);
    }
    if (end.max(span.code_end())..span.at + span.len).any(|a| !free(a)) {
        return Err(Why::Form);
    }
    let first = f.targets.partition_point(|&t| t <= span.at);
    let inside = |t: usize| t > span.at && t < span.at + span.len;
    if f.targets.get(first).is_some_and(|&t| inside(t)) || moved.iter().any(|&t| inside(t)) {
        return Err(Why::Inside);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The unwind tables.

/// A `RUNTIME_FUNCTION`: begin, end, unwind data (RVAs).
type Entry = (u32, u32, u32);

fn u32_at(read: &impl Fn(usize, &mut [u8]) -> usize, at: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    (read(at, &mut b) == 4).then(|| u32::from_le_bytes(b))
}

fn entry_at(read: &impl Fn(usize, &mut [u8]) -> usize, at: usize) -> Option<Entry> {
    Some((u32_at(read, at)?, u32_at(read, at + 4)?, u32_at(read, at + 8)?))
}

/// The entry `e` is chained to (`None`: it is a function's first).
fn parent(read: &impl Fn(usize, &mut [u8]) -> usize, base: usize, e: Entry) -> Result<Option<Entry>, ()> {
    let unwind = e.2 as usize;
    if unwind & 1 != 0 {
        // An indirect entry: the one it names.
        return entry_at(read, base + (unwind & !1)).map(Some).ok_or(());
    }
    let mut head = [0u8; 4];
    if read(base + unwind, &mut head) != 4 {
        return Err(());
    }
    if head[0] >> 3 & 4 == 0 {
        return Ok(None);
    }
    let codes = (usize::from(head[2]) + 1) & !1;
    entry_at(read, base + unwind + 4 + codes * 2).map(Some).ok_or(())
}

/// The first entry of the function `e` belongs to.
fn root(read: &impl Fn(usize, &mut [u8]) -> usize, base: usize, mut e: Entry) -> Result<Entry, ()> {
    for _ in 0..32 {
        match parent(read, base, e)? {
            Some(p) => e = p,
            None => return Ok(e),
        }
    }
    Err(())
}

/// An image's fragments chained to another, by their function's begin
/// (`None` in the map: no PE headers at the base, a table added at run time).
type Chained = HashMap<u32, Vec<(u32, u32)>>;

/// Every entry of the image at `base` chained to another, by its function.
fn chained_of(read: &impl Fn(usize, &mut [u8]) -> usize, base: usize) -> Result<Option<Chained>, ()> {
    let mut head = [0u8; 0x200];
    let n = read(base, &mut head);
    if n < 0x40 || head[..2] != *b"MZ" {
        return Ok(None);
    }
    let pe = u32::from_le_bytes(head[0x3c..0x40].try_into().unwrap()) as usize;
    let opt = pe + 24;
    if opt + 144 > n || head[pe..pe + 4] != *b"PE\0\0" || head[opt..opt + 2] != [0x0b, 0x02] {
        return Ok(None);
    }
    // The exception directory (the fourth): the function table.
    let (rva, size) = (
        u32::from_le_bytes(head[opt + 136..opt + 140].try_into().unwrap()) as usize,
        u32::from_le_bytes(head[opt + 140..opt + 144].try_into().unwrap()) as usize,
    );
    let mut table = vec![0u8; size / 12 * 12];
    if read(base + rva, &mut table) != table.len() {
        return Err(());
    }
    let mut out: Chained = HashMap::new();
    for e in table.chunks_exact(12) {
        let w = |i: usize| u32::from_le_bytes(e[i..i + 4].try_into().unwrap());
        let e = (w(0), w(4), w(8));
        if parent(read, base, e)?.is_some() {
            let r = root(read, base, e)?;
            out.entry(r.0).or_default().push((e.0, e.1));
        }
    }
    Ok(Some(out))
}

fn read_ours(at: usize, out: &mut [u8]) -> usize {
    super::hooks::read(at, out)
}

/// The function `at` is in, decoded once and kept.
pub(crate) fn function(at: usize) -> Result<Arc<Function>, Why> {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
    static IMAGES: Mutex<Vec<(usize, Option<Arc<Chained>>)>> = Mutex::new(Vec::new());
    static FUNCTIONS: OnceLock<Mutex<HashMap<usize, Result<Arc<Function>, Why>>>> = OnceLock::new();
    let mut base = 0u64;
    // SAFETY: looks the address up in the process's unwind tables.
    let found = unsafe { RtlLookupFunctionEntry(at as u64, &mut base, std::ptr::null_mut()) };
    if found.is_null() || base == 0 {
        return Err(Why::NoFunction);
    }
    let base = base as usize;
    // SAFETY: the entry the lookup gave, in a table that stays while its image does.
    let found = unsafe { *found };
    // SAFETY: the union's two names are the same field.
    let e: Entry = (found.BeginAddress, found.EndAddress, unsafe { found.Anonymous.UnwindData });
    let r = root(&read_ours, base, e).map_err(|()| Why::NoFunction)?;
    let key = base + r.0 as usize;
    let functions = FUNCTIONS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(known) = functions.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return known.clone();
    }
    let chained = {
        let mut images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        match images.iter().find(|i| i.0 == base) {
            Some(i) => i.1.clone(),
            None => {
                let c = chained_of(&read_ours, base).map_err(|()| Why::NoFunction)?.map(Arc::new);
                images.push((base, c.clone()));
                c
            }
        }
    };
    let mut frags = vec![(base + r.0 as usize, base + r.1 as usize)];
    if let Some(more) = chained.as_ref().and_then(|c| c.get(&r.0)) {
        frags.extend(more.iter().map(|&(b, e)| (base + b as usize, base + e as usize)));
    }
    let got = if frags.iter().any(|&(b, e)| e <= b || e - b > 4 << 20) {
        Err(Why::Decode)
    } else {
        match scan(&frags, read_ours) {
            Err(Why::Indirect) if tables_on() => scan_with(&frags, read_ours, true).map(|targets| {
                TABLED.lock().unwrap_or_else(|e| e.into_inner()).insert(frags[0].0, base);
                Arc::new(Function { frags, targets })
            }),
            other => other.map(|targets| Arc::new(Function { frags, targets })),
        }
    };
    functions.lock().unwrap_or_else(|e| e.into_inner()).insert(key, got.clone());
    got
}

/// `VICTORY_ARENA_HOOK_SPAN_TABLES=1` (off by default): a span in a function
/// with an indirect jump that may be a table's is taken when nothing in its
/// image holds an address inside the span ([`referenced`]): a table of
/// targets (image-relative, as MSVC lays them out, or whole addresses)
/// would have to hold one to land there.
fn tables_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_ARENA_HOOK_SPAN_TABLES"))
}

/// Functions scanned past an indirect jump ([`tables_on`]): their first
/// fragment's start, and their image's base.
static TABLED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// Whether any 4 bytes of the image at `base` (at any offset) are the
/// image-relative address of a byte strictly inside `[at, at + len)`, or any
/// 8 its whole address. Unreadable pages are passed over (nothing of ours
/// can be read from them either). `None`: the image's size not read.
///
/// The image is looked through once ([`named`]): a bit for each offset in it
/// that some 4 bytes name as an image-relative address, or some 8 as a whole
/// one; about 1 s and a bit per byte of the image.
fn referenced(base: usize, at: usize, len: usize) -> Option<bool> {
    static IMAGES: Mutex<Vec<(usize, Option<Arc<Vec<u64>>>)>> = Mutex::new(Vec::new());
    let bits = {
        let mut images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        match images.iter().find(|i| i.0 == base) {
            Some(i) => i.1.clone(),
            None => {
                let took = std::time::Instant::now();
                let b = named(base).map(Arc::new);
                tracing::info!(
                    ms = took.elapsed().as_millis() as u64,
                    read = b.is_some(),
                    "arena hooks: an image looked through for the addresses it holds (VICTORY_ARENA_HOOK_SPAN_TABLES)"
                );
                images.push((base, b.clone()));
                b
            }
        }
    }?;
    Some((at + 1..at + len).any(|a| {
        let off = a - base;
        bits.get(off / 64).is_some_and(|w| w & (1 << (off % 64)) != 0)
    }))
}

/// [`referenced`]'s bits for the image at `base`.
fn named(base: usize) -> Option<Vec<u64>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut head = [0u8; 4];
    if read_ours(base + 0x3c, &mut head) != 4 {
        return None;
    }
    let pe = base + u32::from_le_bytes(head) as usize;
    if read_ours(pe + 24 + 56, &mut head) != 4 {
        return None;
    }
    let size = u32::from_le_bytes(head) as usize;
    let mut bits = vec![0u64; size.div_ceil(64)];
    let mut set = |off: usize| {
        if off < size {
            bits[off / 64] |= 1 << (off % 64);
        }
    };
    const PAGE: usize = 4096;
    // A page and the 7 bytes after it, so a value across two pages is seen.
    let mut buf = vec![0u8; PAGE + 7];
    let mut page = base;
    while page < base + size {
        let want = (base + size - page).min(PAGE + 7);
        let mut n = 0;
        // SAFETY: reads our own memory into `buf`.
        unsafe { ReadProcessMemory(GetCurrentProcess(), page as *const _, buf.as_mut_ptr().cast(), want, &mut n) };
        if n == 0 && want > PAGE {
            // (The next page unreadable: this one alone.)
            // SAFETY: as above.
            unsafe { ReadProcessMemory(GetCurrentProcess(), page as *const _, buf.as_mut_ptr().cast(), PAGE, &mut n) };
        }
        let b = &buf[..n];
        for i in 0..b.len().saturating_sub(3).min(PAGE) {
            set(u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize);
            if i + 8 <= b.len() {
                let q = u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
                if q >= base {
                    set(q - base);
                }
            }
        }
        page += PAGE;
    }
    Some(bits)
}

/// Whether `at` is in no function the unwind tables know.
fn no_function(at: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
    let mut base = 0u64;
    // SAFETY: looks the address up in the loaded images' tables.
    unsafe { RtlLookupFunctionEntry(at as u64, &mut base, std::ptr::null_mut()) }.is_null()
}

/// The span at the store `at` (`code`: its bytes and those after it), checked
/// against its function.
pub(crate) fn find(at: usize, code: &[u8]) -> Result<Span, Why> {
    // What spans made before name: their branches are in their stubs now, no
    // longer in the code a function is decoded from.
    static MOVED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let span = take(at, code)?;
    let f = function(at)?;
    let mut moved = MOVED.lock().unwrap_or_else(|e| e.into_inner());
    check(&span, &f, &moved, no_function)?;
    let tabled = TABLED.lock().unwrap_or_else(|e| e.into_inner()).get(&f.frags[0].0).copied();
    if let Some(base) = tabled {
        let took = std::time::Instant::now();
        let held = referenced(base, span.at, span.len);
        tracing::info!(
            ms = took.elapsed().as_millis() as u64,
            taken = held == Some(false),
            "arena hooks: a span in a function with a table's jump, its image looked through (VICTORY_ARENA_HOOK_SPAN_TABLES)"
        );
        if held != Some(false) {
            return Err(Why::Indirect);
        }
    }
    let mut off = 0;
    for &p in &span.pieces {
        match p {
            Piece::Jcc(_, _, t) | Piece::Jmp(_, t) | Piece::Call(_, t) => moved.push(t),
            Piece::Rip(n, d) => {
                let disp = i32::from_le_bytes(code[off + d..off + d + 4].try_into().unwrap());
                moved.push((at + off + n).wrapping_add_signed(disp as isize));
            }
            _ => {}
        }
        off += p.len();
    }
    Ok(span)
}

// ---------------------------------------------------------------------------
// The stub.

/// The stub of `span` (`code`: its bytes) placed at `to`: `None` if a target
/// is out of reach.
pub(crate) fn stub(code: &[u8], span: &Span, to: usize) -> Option<Vec<u8>> {
    let mut v: Vec<u8> = Vec::with_capacity(256 * span.pieces.len());
    let rel = |end: usize, target: usize| i32::try_from(target as i64 - end as i64).ok().map(i32::to_le_bytes);
    let mut off = 0;
    for &p in &span.pieces {
        let here = to + v.len();
        let from = span.at + off;
        match p {
            Piece::Plain(n) | Piece::Ret(n) => v.extend_from_slice(code.get(off..off + n)?),
            Piece::Rip(n, d) => {
                let c = code.get(off..off + n)?;
                let old = i32::from_le_bytes(c.get(d..d + 4)?.try_into().ok()?);
                let target = (from + n).wrapping_add_signed(old as isize);
                v.extend_from_slice(&c[..d]);
                v.extend(rel(here + n, target)?);
                v.extend_from_slice(&c[d + 4..]);
            }
            Piece::Jcc(_, cc, target) => {
                v.extend([0x0f, 0x80 | cc]);
                v.extend(rel(here + 6, target)?);
            }
            Piece::Jmp(_, target) => {
                v.push(0xe9);
                v.extend(rel(here + 5, target)?);
            }
            Piece::Call(n, target) => {
                // The return address the call would push, then a jump: the
                // callee comes back to the title's code after the span.
                let back = (from + n) as u64;
                v.extend([0x48, 0x8d, 0x64, 0x24, 0xf8]);
                v.extend([0xc7, 0x04, 0x24]);
                v.extend((back as u32).to_le_bytes());
                v.extend([0xc7, 0x44, 0x24, 0x04]);
                v.extend(((back >> 32) as u32).to_le_bytes());
                let here = to + v.len();
                v.push(0xe9);
                v.extend(rel(here + 5, target)?);
            }
            Piece::Store(n) => {
                let c = code.get(off..)?;
                let insn = super::hooks::parse(c).ok().filter(|i| i.len == n)?;
                let len = super::hooks::stub(c, &insn, here, here)?.len();
                v.extend(super::hooks::stub(c, &insn, here, here + len)?);
            }
            Piece::Pad(_) => {}
        }
        off += p.len();
    }
    if !span.ends() {
        let here = to + v.len();
        v.push(0xe9);
        v.extend(rel(here + 5, span.at + span.len)?);
    }
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_are_taken() {
        let at = 0x1000;
        // mov [rsi], rax; add rsp, 28h; pop rdi
        let s = take(at, &[0x48, 0x89, 0x06, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(3), Piece::Plain(4)]);
        assert_eq!(s.len, 7);
        // mov [rsi+1Ch], eax; jmp short -0x20
        let s = take(at, &[0x89, 0x46, 0x1c, 0xeb, 0xe0]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(3), Piece::Jmp(2, at + 5 - 0x20)]);
        // mov [rax], rdx; mov ecx, [rip+0x100]
        let s = take(at, &[0x48, 0x89, 0x10, 0x8b, 0x0d, 0, 1, 0, 0]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(3), Piece::Rip(6, 2)]);
        // lock dec dword [rcx+10h]; jne short +5
        let s = take(at, &[0xf0, 0xff, 0x49, 0x10, 0x75, 0x05]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(4), Piece::Jcc(2, 5, at + 6 + 5)]);
        // mov [rcx+4Ch], edx; ret; int3
        let s = take(at, &[0x89, 0x51, 0x4c, 0xc3, 0xcc, 0xcc]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(3), Piece::Ret(1), Piece::Pad(1)]);
        // mov [rdx+8], al; movzx r8d, byte [rcx+1]: a load after the store.
        let s = take(at, &[0x88, 0x42, 0x08, 0x44, 0x0f, 0xb6, 0x41, 0x01, 0x44, 0x88, 0x42, 0x09]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(3), Piece::Plain(5)]);
    }

    #[test]
    fn spans_are_refused() {
        let at = 0x1000;
        // mov [rcx], edx; ret; then code, not padding.
        assert_eq!(take(at, &[0x89, 0x11, 0xc3, 0x90, 0x90]), Err(Why::Form));
        // mov [rcx], edx; call: comes back inside the span.
        assert_eq!(take(at, &[0x89, 0x11, 0xff, 0xd0, 0x90]), Err(Why::Form));
        // mov [rcx], edx; int3.
        assert_eq!(take(at, &[0x89, 0x11, 0xcc, 0xcc, 0xcc]), Err(Why::Form));
        // mov [rcx], edx; loop.
        assert_eq!(take(at, &[0x89, 0x11, 0xe2, 0x00, 0x90]), Err(Why::Form));
        // Not a store first.
        assert_eq!(take(at, &[0x90, 0x90, 0x90, 0x90, 0x90]), Err(Why::Form));
        // Cut short.
        assert_eq!(take(at, &[0x89, 0x11, 0x48]), Err(Why::Decode));
        // mov [rcx], dl; a 15-byte instruction after it: over 16 bytes.
        let mut long = vec![0x88, 0x11];
        long.extend([0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0]);
        assert_eq!(take(at, &long), Err(Why::TooLong));
        // A call last is taken.
        let s = take(at, &[0x89, 0x11, 0xe8, 0x10, 0, 0, 0]).unwrap();
        assert_eq!(s.pieces, vec![Piece::Store(2), Piece::Call(5, at + 7 + 0x10)]);
    }

    #[test]
    fn functions_are_checked() {
        let at = 0x1000;
        let span = take(at, &[0x89, 0x46, 0x1c, 0x90, 0x90, 0x90]).unwrap();
        assert_eq!(span.len, 5);
        let f = |targets: Vec<usize>| Function { frags: vec![(0xf00, 0x1100)], targets };
        let free = |_| true;
        assert_eq!(check(&span, &f(vec![0xf00, at, at + 5, 0x2000]), &[], free), Ok(()));
        assert_eq!(check(&span, &f(vec![at + 3]), &[], free), Err(Why::Inside));
        assert_eq!(check(&span, &f(vec![at + 1]), &[], free), Err(Why::Inside));
        assert_eq!(check(&span, &f(vec![]), &[at + 2], free), Err(Why::Inside), "a target moved to a stub");
        assert_eq!(check(&span, &Function { frags: vec![(0x2000, 0x3000)], targets: vec![] }, &[], free), Err(Why::NoFunction));
        assert_eq!(check(&span, &Function { frags: vec![(0xf00, at + 4)], targets: vec![] }, &[], free), Err(Why::Form));
        // Padding past the end: in no function only.
        let span = take(at, &[0x89, 0x51, 0x4c, 0xc3, 0xcc]).unwrap();
        let f = Function { frags: vec![(0xf00, at + 4)], targets: vec![] };
        assert_eq!(check(&span, &f, &[], |_| true), Ok(()));
        assert_eq!(check(&span, &f, &[], |_| false), Err(Why::Form));
    }

    /// This test binary's own tables: its image read as the title's would be.
    #[test]
    fn our_own_image_is_read() {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
        let at = opcode_at as fn(&[u8]) -> usize as usize;
        let mut base = 0u64;
        // SAFETY: a lookup in our own tables.
        assert!(!unsafe { RtlLookupFunctionEntry(at as u64, &mut base, std::ptr::null_mut()) }.is_null());
        assert!(matches!(chained_of(&read_ours, base as usize), Ok(Some(_))));
        let f = function(at);
        assert!(matches!(f, Ok(_) | Err(Why::Indirect)), "{f:?}");
        if let Ok(f) = f {
            assert!(f.frags.iter().any(|&(b, e)| at >= b && at < e));
        }
    }

    #[test]
    fn functions_are_scanned() {
        let mem = |code: Vec<u8>| move |at: usize, out: &mut [u8]| {
            let n = out.len().min(code.len().saturating_sub(at - 0x1000));
            out[..n].copy_from_slice(&code[at - 0x1000..at - 0x1000 + n]);
            n
        };
        // jne +2; call +0; lea rax, [rip+0x10]; ret
        let code = vec![0x75, 0x02, 0xe8, 0, 0, 0, 0, 0x48, 0x8d, 0x05, 0x10, 0, 0, 0, 0xc3];
        let len = code.len();
        assert_eq!(scan(&[(0x1000, 0x1000 + len)], mem(code)), Ok(vec![0x1004, 0x1007, 0x1000 + 14 + 0x10]));
        // jmp rax: a table's, refused; rex.w jmp rax and jmp [rip]: tail calls.
        assert_eq!(scan(&[(0x1000, 0x1002)], mem(vec![0xff, 0xe0])), Err(Why::Indirect));
        assert_eq!(scan(&[(0x1000, 0x1003)], mem(vec![0x48, 0xff, 0xe0])), Ok(vec![]));
        assert_eq!(scan(&[(0x1000, 0x1006)], mem(vec![0xff, 0x25, 0, 0, 0, 0])), Ok(vec![0x1006]));
        assert_eq!(scan(&[(0x1000, 0x1002)], mem(vec![0x48, 0x89])), Err(Why::Decode));
    }
}
