//! Counts the command buffers of a queue that Metal has not been given yet, and holds up whoever records when too many of
//! them stand in line.
//!
//! With a thread for the queue ([`super::line`]) a submission returns at once. Heavy command buffers go one at a time, so
//! while another program has the GPU, everything behind one of them stays in line, and the renderer goes on recording. Metal
//! makes no more than so many command buffers; to run into that limit costs the device. So the renderer waits long before.
//!
//! It waits only for those in line: they move without it. An encoder that it keeps open does not, nor does a command buffer
//! that was withheld, which goes when the renderer lets go of it.
//!
//! This file has no Metal types.

use std::{
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// So many command buffers can be recorded and not committed.
    pub most: usize,
    /// So many can stand in line before the renderer waits until half of them are gone.
    pub line: usize,
}

const LIMITS: Limits = Limits {
    most: super::adapter::MAX_COMMAND_BUFFERS,
    line: super::adapter::MAX_IN_LINE,
};

/// The limits of a queue. A build for tests takes smaller ones from `THREERT_COMMAND_BUFFERS=most,line`.
pub fn limits() -> Limits {
    #[cfg(feature = "fault-injection")]
    {
        static SMALLER: std::sync::OnceLock<Option<Limits>> = std::sync::OnceLock::new();
        let smaller = SMALLER.get_or_init(|| {
            let text = std::env::var("THREERT_COMMAND_BUFFERS").ok()?;
            // As a misspelled plan of failures, a misspelled limit would test nothing.
            let (most, line) = text
                .split_once(',')
                .expect("THREERT_COMMAND_BUFFERS=most,line");
            let number = |text: &str| {
                text.trim()
                    .parse()
                    .expect("THREERT_COMMAND_BUFFERS=most,line")
            };
            let limits = Limits {
                most: number(most),
                line: number(line),
            };
            std::eprintln!("[gpu-fault] {limits:?}");
            Some(limits)
        });
        if let Some(limits) = smaller {
            return *limits;
        }
    }
    LIMITS
}

/// How often a wait looks at the state of the device
const SLICE: Duration = Duration::from_millis(50);

#[derive(Debug, Default)]
struct Counts {
    /// Recorded, and neither submitted nor dropped; also withheld and not dropped yet
    open: usize,
    /// Submitted, and not committed by the thread of the queue
    line: usize,
    peak: usize,
    peak_line: usize,
    waits: u64,
    waited: Duration,
}

#[derive(Debug, Default)]
struct Shared {
    counts: Mutex<Counts>,
    moved: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Counts> {
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Slots(Arc<Shared>);

/// Why there is no slot
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The device was lost before one became free.
    Lost,
    /// So many are open that waiting would not help.
    Full,
}

impl Slots {
    /// A slot for a new command buffer. May wait for the thread of the queue, and so must not be called there.
    pub fn take(&self, limits: Limits, lost: impl Fn() -> bool) -> Result<Slot, Refused> {
        let full = |counts: &Counts| counts.line > 0 && counts.open + counts.line >= limits.most;
        let mut counts = self.0.lock();
        if counts.line >= limits.line || full(&counts) {
            let started = Instant::now();
            while counts.line > limits.line / 2 || full(&counts) {
                drop(counts);
                if lost() {
                    return Err(Refused::Lost);
                }
                counts = self.0.lock();
                if counts.line > limits.line / 2 || full(&counts) {
                    counts = self
                        .0
                        .moved
                        .wait_timeout(counts, SLICE)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
            counts.waits += 1;
            counts.waited += started.elapsed();
            #[cfg(feature = "fault-injection")]
            std::eprintln!(
                "[gpu-fault] waited {:?} for the thread of the queue, {} left in line",
                started.elapsed(),
                counts.line
            );
        }
        if counts.open + counts.line >= limits.most {
            return Err(Refused::Full);
        }
        counts.open += 1;
        let now = counts.open + counts.line;
        #[cfg(feature = "fault-injection")]
        if now > counts.peak && now >= 64 && (now % 256 == 0 || now.is_power_of_two()) {
            std::eprintln!(
                "[gpu-fault] command buffers not committed: {now}, {} of them in line",
                counts.line
            );
        }
        counts.peak = counts.peak.max(now);
        drop(counts);
        Ok(Slot {
            slots: Arc::clone(&self.0),
            place: Mutex::new(Place::Open),
        })
    }
}

impl Slots {
    /// Whether so many are recorded and not submitted that whoever holds them should submit them before it records more.
    /// One recording of a view can take half of all there are.
    pub fn is_crowded(&self, limits: Limits) -> bool {
        self.0.lock().open >= limits.most / 4
    }
}

impl fmt::Display for Slots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let counts = self.0.lock();
        write!(
            f,
            "{} command buffers recorded and not committed (at most {}), {} of them in line for the thread of the queue (at \
             most {}); the renderer waited for that thread {} times, {:.2} s in all",
            counts.open + counts.line,
            counts.peak,
            counts.line,
            counts.peak_line,
            counts.waits,
            counts.waited.as_secs_f64()
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Open,
    Line,
    Gone,
}

/// The place of one command buffer in [`Slots`]. It is given back once: when the command buffer is committed, or with it
/// when it is dropped without that, as a withheld one is.
#[derive(Debug)]
pub struct Slot {
    slots: Arc<Shared>,
    place: Mutex<Place>,
}

impl Slot {
    fn go(&self, from: &[Place], to: Place) {
        let mut place = self.place.lock().unwrap_or_else(PoisonError::into_inner);
        if !from.contains(&place) {
            return;
        }
        let mut counts = self.slots.lock();
        match *place {
            Place::Open => counts.open -= 1,
            Place::Line => counts.line -= 1,
            Place::Gone => {}
        }
        match to {
            Place::Open => counts.open += 1,
            Place::Line => counts.line += 1,
            Place::Gone => {}
        }
        counts.peak_line = counts.peak_line.max(counts.line);
        drop(counts);
        if *place == Place::Line {
            self.slots.moved.notify_all();
        }
        *place = to;
    }

    /// It is submitted, and the thread of the queue will commit it.
    pub fn stand(&self) {
        self.go(&[Place::Open], Place::Line);
    }

    /// That thread is done with it. If it was not committed, nobody waits for it any more.
    pub fn leave(&self) {
        self.go(&[Place::Line], Place::Open);
    }

    pub fn release(&self) {
        self.go(&[Place::Open, Place::Line], Place::Gone);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.release();
    }
}

/// Says once why a device is lost, with what its queue looked like then. A renderer that hears only that it is lost cannot
/// tell a GPU that was reset from a queue that was full.
#[derive(Debug, Default)]
pub struct LastWords {
    said: AtomicBool,
    slots: Slots,
}

impl LastWords {
    pub fn new(slots: Slots) -> Self {
        Self {
            said: AtomicBool::new(false),
            slots,
        }
    }

    /// Whether this was the first time
    pub fn say(&self, reason: &str, on_gpu: u64, steps: u64) -> bool {
        let first = !self.said.swap(true, Ordering::AcqRel);
        if first {
            std::eprintln!(
                "[threert] Metal: the device is lost: {reason}. {}; {on_gpu} on the GPU, {steps} steps left for the thread",
                self.slots
            );
        }
        first
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::{fault::Health, gate, line::Line},
        *,
    };
    use std::{thread, vec::Vec};

    const FEW: Limits = Limits { most: 60, line: 40 };

    #[test]
    fn hundreds_behind_a_slow_one_are_committed_in_order_and_cost_no_device() {
        let slots = Slots::default();
        let health = Arc::new(Health::new(&slots));
        let line = Line::start(&health, |step| step()).unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        // The renderer keeps some of its own open all the time.
        let open: Vec<_> = (0..15)
            .map(|_| slots.take(FEW, || false).unwrap())
            .collect();
        for i in 0..500 {
            let slot = slots
                .take(FEW, || health.is_lost())
                .expect("it waits instead");
            slot.stand();
            let log = Arc::clone(&log);
            line.push(move |_| {
                if i % 100 == 0 {
                    thread::sleep(Duration::from_millis(20));
                }
                slot.release();
                log.lock().unwrap().push(i);
            });
        }
        assert!(health.drain());
        assert_eq!(*log.lock().unwrap(), (0..500).collect::<Vec<_>>());
        let counts = slots.0.lock();
        assert_eq!((counts.open, counts.line), (15, 0));
        assert!(counts.waits > 0 && counts.peak_line <= FEW.line && counts.peak <= FEW.most);
        drop(counts);
        drop(open);
        assert_eq!(slots.0.lock().open, 0);
    }

    #[test]
    fn nobody_waits_for_a_thread_that_is_gone() {
        let slots = Slots::default();
        let health = Arc::new(Health::new(&slots));
        let line = Line::start(&health, |step| step()).unwrap();
        line.push(|_| {
            thread::sleep(Duration::from_millis(30));
            panic!("a test");
        });
        let mut held = Vec::new();
        let refused = loop {
            match slots.take(FEW, || health.is_lost()) {
                Ok(slot) => {
                    slot.stand();
                    held.push(slot);
                    line.push(|_| ());
                }
                Err(refused) => break refused,
            }
            assert!(held.len() <= FEW.line);
        };
        assert_eq!((refused, held.len()), (Refused::Lost, FEW.line));
    }

    #[test]
    fn only_the_open_ones_make_it_crowded() {
        let slots = Slots::default();
        let all: Vec<_> = (0..15)
            .map(|_| slots.take(FEW, || false).unwrap())
            .collect();
        assert!(slots.is_crowded(FEW));
        all[0].stand();
        assert!(!slots.is_crowded(FEW));
    }

    #[test]
    fn a_wait_would_not_help_when_all_are_open() {
        let slots = Slots::default();
        let mut open: Vec<_> = (0..FEW.most)
            .map(|_| slots.take(FEW, || false).unwrap())
            .collect();
        assert_eq!(slots.take(FEW, || false).unwrap_err(), Refused::Full);
        assert_eq!(slots.0.lock().open, FEW.most, "a refused one holds no slot");
        open.pop();
        assert!(slots.take(FEW, || false).is_ok());
    }

    #[test]
    fn a_withheld_one_holds_up_nobody_and_gives_its_slot_back_once() {
        let slots = Slots::default();
        let heavy = gate::Note {
            traces: true,
            ..gate::Note::default()
        };
        let all: Vec<_> = (0..FEW.line)
            .map(|_| {
                let slot = Arc::new(slots.take(FEW, || false).unwrap());
                slot.stand();
                slot
            })
            .collect();
        // As the thread of the queue does, when the first one fails
        let (mut gate, mut failures) = (gate::Gate::default(), 0);
        for slot in &all {
            if gate.admits(&heavy, failures) {
                slot.release();
                failures = 1;
            }
            slot.leave();
        }
        // The renderer still has them, and would wait here for ever.
        let next = slots.take(FEW, || false).unwrap();
        assert_eq!(slots.0.lock().open, FEW.line);
        drop(all);
        drop(next);
        let counts = slots.0.lock();
        assert_eq!((counts.open, counts.line), (0, 0));
    }

    #[test]
    fn the_first_reason_is_the_one_that_is_said() {
        let slots = Slots::default();
        let held = slots.take(FEW, || false).unwrap();
        held.stand();
        let text = std::format!("{slots}");
        assert!(
            text.starts_with(
                "1 command buffers recorded and not committed (at most 1), 1 of them in line"
            ),
            "{text}"
        );
        let words = LastWords::new(slots);
        assert!(words.say("one", 0, 0) && !words.say("two", 0, 0));
    }
}
