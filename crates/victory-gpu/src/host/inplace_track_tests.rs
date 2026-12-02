//! Private title memory in place among submissions sent ahead
//! (`crate::inplace::tracked`): what goes wrong with nothing declared, that
//! such memory is then copied, and that with its writes declared it stays in
//! place and is done with when its flights have landed.
//!
//! No card here. A flight is what `Host::send_late` and `Host::relay_land`
//! make of it ([`Air`]): what it declared joins the line's written memory
//! when it is sent; a step of the next submission that reads title memory on
//! the CPU asks [`read_blocked`] and, if it says so, waits until the flight
//! has landed; the landing, once the card has run the flight, is done with
//! the ranges (`Shadow::copy_back_done`) before they leave the written
//! memory. The card's stores are made by the test when the flight's fence
//! would complete: into the copy for a copy, into title memory itself for
//! memory in place, and there with the write watch's notes of them taken
//! back, as it sees none of the card's.

use super::{Declared, Step, join_ranges, read_blocked};
use crate::inplace::allows_private;
use crate::shadow::{Shadow, preparing, readers_bound};
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, ResetWriteWatch, VirtualAlloc};

const PAGE: usize = 64 << 10;
const LEN: usize = 2 * PAGE;
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// What title memory holds before a flight's shaders write it, and after.
const OLD: u8 = 0x11;
const NEW: u8 = 0x77;

/// Private title memory, write-watched as the runtime makes it, all [`OLD`]
/// (never given back: copies of it stay known to the watch).
fn title() -> usize {
    // SAFETY: a plain allocation, written inside it.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(at, 0);
        std::ptr::write_bytes(at as *mut u8, OLD, LEN);
        at
    }
}

fn bytes<'a>(at: usize, len: usize) -> &'a [u8] {
    // SAFETY: the callers' own memory, which stays.
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }
}

/// The card stores `value` into title memory itself, `len` bytes at `at` of
/// the memory at `title`: nothing faults, and the write watch has nothing.
fn card_stores(title: usize, at: usize, len: usize, value: u8) {
    // SAFETY: inside the test's memory.
    unsafe {
        std::ptr::write_bytes(at as *mut u8, value, len);
        assert_eq!(ResetWriteWatch(title as *const _, LEN), 0, "the watch's notes are taken back");
    }
}

/// The host's side of private title memory: in place, its shader writes
/// declared or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Private,
    Tracked,
}

/// Whether a submission in the air numbered `bound` has not landed.
fn in_the_air(bound: u64, finished: u64) -> bool {
    bound > finished
}

/// What private title memory asked for in place at level `requested` is to
/// the submissions, by the rule the host goes by
/// (`crate::inplace::place_for`, `Shadow::placed`); `None`: a copy.
fn admitted(requested: u8, window: bool, sent_ahead: bool, tracked: bool) -> Option<Kind> {
    allows_private(requested, window, sent_ahead, tracked).then_some(if tracked { Kind::Tracked } else { Kind::Private })
}

/// What `host` is ([`Kind`]); `None`: a copy.
fn kind_of(host: &Shadow) -> Option<Kind> {
    host.in_place().then_some(if host.tracked() { Kind::Tracked } else { Kind::Private })
}

/// The host's side of the memory at `title`: in place as `kind`, or a copy
/// whose bytes are `side`, taken from title memory.
fn host_side(kind: Option<Kind>, title: usize, side: &mut [u8]) -> Arc<Shadow> {
    let Some(kind) = kind else {
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), LEN as u64, false);
        copy.update(title, LEN);
        assert_eq!(side[0], OLD);
        return copy;
    };
    let placed = Shadow::unbacked_in_place(title as u64, LEN as u64, kind == Kind::Tracked);
    assert_eq!(kind_of(&placed), Some(kind));
    placed
}

/// The flights in the air, as `Line` keeps them.
#[derive(Default)]
struct Air {
    flights: Vec<(u64, Vec<Declared>)>,
    /// The title memory their shaders may write, in order, joined.
    written: Vec<(usize, usize)>,
    /// The last flight landed (`FINISHED`).
    finished: u64,
}

impl Air {
    /// `Host::send_late`: submission `number` is sent and not waited for.
    /// What its steps declare (`declared_writes`) joins the written memory.
    /// (`Shadow::writing`, the snapshot a copy's landing compares with, is
    /// not what is tried here.)
    fn send(&mut self, number: u64, steps: &[Step]) {
        let mut back: Vec<Declared> = Vec::new();
        for step in steps {
            let Step::GpuWrite(shadow, address, len) = step else { continue };
            match back.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                Some((_, ranges)) => ranges.push((*address, *address + *len)),
                None => back.push((shadow.clone(), vec![(*address, *address + *len)])),
            }
        }
        join_ranges(&mut self.written, back.iter().flat_map(|(_, ranges)| ranges.iter().copied()));
        self.flights.push((number, back));
    }

    /// `Host::relay_land` of the first flight, which the card has run: its
    /// ranges are done with, it has finished, and the written memory is that
    /// of the flights still in the air.
    fn land(&mut self) {
        let (number, back) = self.flights.remove(0);
        for (shadow, ranges) in &back {
            shadow.copy_back_done(ranges);
        }
        self.finished = number;
        self.written.clear();
        let left: Vec<(usize, usize)> = self.flights.iter().flat_map(|(_, back)| back.iter().flat_map(|(_, ranges)| ranges.iter().copied())).collect();
        join_ranges(&mut self.written, left);
    }
}

/// The steps of a submission whose shaders may write `[at, at + len)`
/// through `host`, as `Shadow::gpu_writes` gives them to its list: a copy
/// declares the range, memory in place what `Shadow::declares_in_place`
/// says.
fn shader_write(host: &Arc<Shadow>, at: usize, len: usize) -> Vec<Step> {
    let declared = if host.in_place() { host.declares_in_place(at as u64, len as u64) } else { Some((at, len)) };
    declared.map(|(at, len)| Step::GpuWrite(host.clone(), at, len)).into_iter().collect()
}

/// A flight whose shaders write a range of title memory through its host
/// side (`kind`: in place, or `None` a copy), and behind it a submission
/// with a fill of upload memory out of the same bytes, prepared while the
/// card has not run the flight. What the fill read.
fn a_fill_behind_a_flight(kind: Option<Kind>) -> Vec<u8> {
    let title = title();
    let mut side = vec![0u8; LEN];
    let host = host_side(kind, title, &mut side);
    let (at, len) = (title + PAGE / 2, 4096);
    let mut air = Air::default();
    preparing(7);
    host.bound_now();
    air.send(7, &shader_write(&host, at, len));
    // The card runs the flight, and it lands.
    let mut lands = |air: &mut Air| {
        match kind {
            // Its shaders wrote the copy; the landing puts that into title memory.
            None => {
                let from = at - title;
                side[from..from + len].fill(NEW);
                let was = bytes(at, len).to_vec();
                Shadow::put(at, &was, &side[from..from + len]);
            }
            Some(_) => card_stores(title, at, len, NEW),
        }
        air.land();
    };
    // The next submission's fill (`blocked_read`, `Host::submit`): it waits
    // for the flights that write what it reads, if any is known to.
    let waited = read_blocked(&air.written, at, len);
    if waited {
        lands(&mut air);
    }
    let read = bytes(at, len).to_vec();
    if !waited {
        lands(&mut air);
    }
    assert!(bytes(at, len).iter().all(|&b| b == NEW), "the flight's bytes are in title memory in the end");
    read
}

/// The hazard, as it is with nothing to guard against it: private memory in
/// place that declares nothing, with submissions sent ahead. The line knows
/// of no write, the next submission's fill does not wait, and it reads the
/// bytes of before the flight.
#[test]
fn undeclared_private_memory_in_place_is_read_before_a_flight_in_the_air_wrote_it() {
    let read = a_fill_behind_a_flight(Some(Kind::Private));
    assert!(read.iter().all(|&b| b == OLD), "read {:#x}", read[0]);
}

/// Whatever private title memory asked for in place is given with
/// submissions sent ahead, a step behind a flight reads what the flight's
/// shaders wrote. (It fails if such memory is in place with nothing
/// declared: `allows_private` without its rule for submissions sent ahead.)
#[test]
fn a_step_behind_a_flight_reads_what_its_shaders_wrote_in_private_memory() {
    for tracked in [false, true] {
        for (requested, window) in [(1, true), (2, true), (2, false)] {
            let kind = admitted(requested, window, true, tracked);
            let read = a_fill_behind_a_flight(kind);
            assert!(
                read.iter().all(|&b| b == NEW),
                "level {requested}, a window {window}, declared {tracked}: {kind:?} was read as {:#x}, before the flight's shaders wrote it",
                read[0]
            );
        }
    }
}

/// With submissions sent ahead private memory that declares nothing is not
/// in place at any level: nothing of it reaches the line, and nobody is
/// kept as its reader.
#[test]
fn private_memory_that_declares_nothing_is_copied_while_submissions_run_ahead() {
    for requested in 0..=3 {
        for window in [false, true] {
            let in_place = requested >= if window { 1 } else { 2 };
            assert_eq!(admitted(requested, window, true, false), None, "level {requested}, a window {window}");
            // Waited for, it is in place as before; declared, it is either way.
            assert_eq!(admitted(requested, window, false, false), in_place.then_some(Kind::Private));
            for sent_ahead in [false, true] {
                assert_eq!(admitted(requested, window, sent_ahead, true), in_place.then_some(Kind::Tracked));
            }
        }
    }
    let title = title();
    let placed = Shadow::unbacked_in_place(title as u64, LEN as u64, false);
    assert_eq!(kind_of(&placed), Some(Kind::Private));
    assert!(shader_write(&placed, title + 16, 64).is_empty());
    preparing(5);
    placed.bound_now();
    assert_eq!(readers_bound(title as u64, LEN as u64), 0);
    let mut air = Air::default();
    air.send(5, &shader_write(&placed, title + 16, 64));
    assert!(air.written.is_empty() && !read_blocked(&air.written, title + 16, 64));
}

/// A range declared through private memory in place is in the line from its
/// flight's sending until the last flight that declared it has landed, and
/// a write of ours into the memory waits as long for the flights that read
/// it. The memory stays in place throughout: nothing is copied for it.
#[test]
fn a_declared_range_stays_in_place_and_is_done_with_when_its_flights_have_landed() {
    let title = title();
    let placed = Shadow::unbacked_in_place(title as u64, LEN as u64, true);
    let (at, len) = (title + 4096, 8192);
    let free = |air: &Air| !in_the_air(readers_bound(at as u64, len as u64), air.finished);
    let mut air = Air::default();
    assert!(free(&air));
    // Two flights whose shaders write it, the second a part of it only.
    for (number, part) in [(7, len), (8, len / 2)] {
        preparing(number);
        placed.bound_now();
        let steps = shader_write(&placed, at, part);
        assert_eq!(steps.len(), 1);
        air.send(number, &steps);
    }
    assert_eq!(air.written, [(at, at + len)]);
    assert!(read_blocked(&air.written, at + len - 16, 16));
    assert!(!read_blocked(&air.written, at + len, 16), "what lies beside it is free");
    assert!(!free(&air));
    // The card has run the first: its ranges are done with. What the second
    // declared is still written, and the second still reads the memory.
    card_stores(title, at, len, NEW);
    air.land();
    assert_eq!(air.written, [(at, at + len / 2)]);
    assert!(read_blocked(&air.written, at, 16) && !read_blocked(&air.written, at + len / 2, 16));
    assert!(!free(&air));
    assert_eq!(kind_of(&placed), Some(Kind::Tracked));
    air.land();
    assert!(air.written.is_empty() && !read_blocked(&air.written, at, len));
    assert!(free(&air));
    // In place as it was: no copy was made of it, and none is.
    assert!(placed.in_place() && kind_of(&placed) == Some(Kind::Tracked));
    assert!(placed.nothing_new(at, len));
    assert_eq!(placed.update(at, len), 0);
    assert!(bytes(at, len).iter().all(|&b| b == NEW));
}

/// Another copy of the same bytes (a title buffer inside a window, with a
/// copy of its own) is told when the flight has landed, and not before the
/// card's bytes are in: it takes them at its next refresh. (It fails if the
/// landing tells nothing: the copy keeps the bytes of before the flight.)
#[test]
fn another_copy_of_the_bytes_takes_them_again_when_the_flight_has_landed() {
    let title = title();
    let placed = Shadow::unbacked_in_place(title as u64, LEN as u64, true);
    let mut side = vec![0u8; LEN];
    let copy = host_side(None, title, &mut side);
    assert!(!copy.unwatched(), "the watch tells of this memory's writes");
    let (at, len) = (title + PAGE + 4096, 4096);
    let from = at - title;
    let mut air = Air::default();
    preparing(7);
    placed.bound_now();
    air.send(7, &shader_write(&placed, at, len));
    // The card writes. Nothing told the watch: the copy keeps what it holds.
    card_stores(title, at, len, NEW);
    copy.update(title, LEN);
    assert!(side[from..from + len].iter().all(|&b| b == OLD), "the copy took what nothing told it of");
    air.land();
    copy.update(title, LEN);
    assert!(side[from..from + len].iter().all(|&b| b == NEW), "the copy holds {:#x} of before the flight", side[from]);
    assert!(side[..from].iter().chain(&side[from + len..]).all(|&b| b == OLD));
}
