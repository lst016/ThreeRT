//! A thread of its own for the queue of a device.
//!
//! Command buffers that build or trace acceleration structures go one at a time ([`super::gate`]). Whoever submits them
//! would wait for each, with the locks of wgpu-core in hand, and nobody else could record, map or destroy anything
//! meanwhile. With this thread a submission only stands in line. All steps are taken in the order in which they came.
//!
//! Only the next one of those waits for the end of the one before. What comes between them goes to the GPU at once and keeps
//! it busy meanwhile ([`walk`]).
//!
//! This file has no Metal types.

use std::{
    boxed::Box,
    string::ToString as _,
    sync::{mpsc, Arc},
    thread,
};

use super::{
    fault::Health,
    gate::{Fate, Gate, Note, Standing},
};

type Step = Box<dyn FnOnce(&mut Standing) + Send>;

#[derive(Debug)]
pub struct Line {
    steps: mpsc::Sender<Step>,
    health: Arc<Health>,
}

/// How many of a submission were not committed
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LeftOut {
    /// After a failure
    pub withheld: u32,
    /// Rays through a broken shape
    pub held: u32,
}

/// Commits what `notes` describe with `commit`, in their order. No heavy one goes before the last is known to have ended
/// well, and none whose size it may have written. `Err`: the device is lost, and those before may still run.
pub fn walk(
    notes: &[&Note],
    health: &Health,
    standing: &mut Standing,
    mut commit: impl FnMut(usize) -> Result<(), crate::DeviceError>,
) -> Result<LeftOut, crate::DeviceError> {
    let mut gate = Gate::default();
    let mut held = 0;
    for (index, note) in notes.iter().enumerate() {
        if note.waits() && !learn(health, standing) {
            return Err(crate::DeviceError::Lost);
        }
        let failures = health.failures();
        match standing.fate(note, failures) {
            Fate::Commit => {
                if !gate.admits(note, failures) {
                    continue;
                }
            }
            Fate::Withhold => {
                gate.refuse();
                continue;
            }
            Fate::Hold => {
                held += 1;
                continue;
            }
        }
        commit(index)?;
        if note.is_heavy() {
            standing.sent = Some(failures);
            // Nobody else asks how this one ended.
            if !standing.apart && !(health.drain_committed() && learn(health, standing)) {
                return Err(crate::DeviceError::Lost);
            }
        }
    }
    let withheld = gate.withheld();
    if withheld > 0 {
        standing.spoil();
        health.withhold(withheld);
    }
    Ok(LeftOut { withheld, held })
}

/// Waits for the end of the last heavy one, and keeps whether it ended well. `false`: the device is lost.
pub fn learn(health: &Health, standing: &mut Standing) -> bool {
    let Some(failures) = standing.sent.take() else {
        return true;
    };
    let alive = health.drain_heavy();
    if !alive || health.failures() != failures {
        standing.spoil();
    }
    alive
}

/// Counts a step as taken, also one that panicked.
struct Taken<'a>(&'a Health);

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        self.0.dequeue();
    }
}

/// When the thread ends before its queue does, nobody commits what is still in line, and all that wait have to know. (With
/// `panic = "abort"` a panic ends the program instead.)
struct Alive {
    health: Arc<Health>,
    needed: bool,
}

impl Drop for Alive {
    fn drop(&mut self) {
        if self.needed {
            self.health.fail("the thread of the queue has ended");
        }
    }
}

impl Line {
    /// `around` runs every step.
    pub fn start(health: &Arc<Health>, around: fn(&mut dyn FnMut())) -> Option<Self> {
        let (steps, next) = mpsc::channel::<Step>();
        let own = Arc::clone(health);
        thread::Builder::new()
            .name("metal-queue".to_string())
            .spawn(move || {
                let mut alive = Alive {
                    health: own,
                    needed: true,
                };
                let mut standing = Standing::default();
                standing.apart = true;
                // For comparisons: everything waits for a heavy one.
                #[cfg(feature = "fault-injection")]
                if std::env::var("THREERT_QUEUE_WAIT").is_ok_and(|v| v == "all") {
                    standing.apart = false;
                }
                loop {
                    let Ok(step) = next.recv() else {
                        // The queue is gone.
                        alive.needed = false;
                        return;
                    };
                    let _taken = Taken(&alive.health);
                    let mut step = Some(step);
                    around(&mut || {
                        if let Some(step) = step.take() {
                            step(&mut standing);
                        }
                    });
                    #[cfg(feature = "fault-injection")]
                    if super::fault_injection::quits() {
                        return;
                    }
                }
            })
            .ok()?;
        Some(Self {
            steps,
            health: Arc::clone(health),
        })
    }

    pub fn push(&self, step: impl FnOnce(&mut Standing) + Send + 'static) {
        self.send(Box::new(step));
    }

    /// The step that ends a frame, which [`Health::expect_frame`] announced.
    pub fn end_frame(&self, step: impl FnOnce(&mut Standing) + Send + 'static) {
        let health = Arc::clone(&self.health);
        self.send(Box::new(move |standing| {
            step(standing);
            standing.frame_over();
            health.end_frame();
        }));
    }

    fn send(&self, step: Step) {
        self.health.enqueue();
        if self.steps.send(step).is_err() {
            self.health.fail("the thread of the queue has ended");
            self.health.dequeue();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        fault::Outcome,
        gate::{signals_apart, Built},
    };
    use super::*;
    use std::{sync::Mutex, time::Duration, vec::Vec};

    #[test]
    fn steps_are_taken_in_order_and_nobody_waits_for_them() {
        let health = Arc::new(Health::default());
        let line = Line::start(&health, |step| step()).unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let started = std::time::Instant::now();
        for i in 0..5 {
            let log = Arc::clone(&log);
            line.push(move |_| {
                thread::sleep(Duration::from_millis(10));
                log.lock().unwrap().push(i);
            });
        }
        assert!(started.elapsed() < Duration::from_millis(30));
        assert!(health.drain());
        assert_eq!(*log.lock().unwrap(), [0, 1, 2, 3, 4]);
    }

    const HEAVY: Note = Note {
        builds: false,
        traces: true,
        sized: false,
        since: 0,
        pass: None,
        #[cfg(feature = "fault-injection")]
        name: None,
    };
    const LIGHT: Note = Note {
        traces: false,
        ..HEAVY
    };
    const SIZED: Note = Note {
        sized: true,
        ..LIGHT
    };

    /// A GPU that ends its work when a test says so
    struct Gpu {
        health: Arc<Health>,
        line: Line,
        /// The names of what was committed, and the heavy ones among it that have not ended
        log: Arc<Mutex<(Vec<u32>, u32)>>,
    }

    impl Gpu {
        fn new() -> Self {
            let health = Arc::new(Health::default());
            let line = Line::start(&health, |step| step()).unwrap();
            line.push(|standing| standing.allow(0));
            Self {
                health,
                line,
                log: Arc::default(),
            }
        }

        /// One submission. Its notes have the names `from`, `from` + 1 and so on.
        fn submit(&self, from: u32, notes: &[Note]) {
            let (health, log) = (Arc::clone(&self.health), Arc::clone(&self.log));
            let notes = notes.to_vec();
            self.line.push(move |standing| {
                let list: Vec<_> = notes.iter().collect();
                let _ = walk(&list, &health, standing, |index| {
                    let mut log = log.lock().unwrap();
                    assert!(health.admit());
                    if notes[index].is_heavy() {
                        health.begin_heavy();
                        log.1 += 1;
                        assert_eq!(log.1, 1, "two heavy ones on the GPU");
                    }
                    log.0.push(from + index as u32);
                    Ok(())
                });
            });
        }

        fn end(&self, note: &Note, outcome: Outcome) {
            if note.is_heavy() {
                self.log.lock().unwrap().1 -= 1;
            }
            self.health.finish(outcome, Duration::ZERO, "");
            if note.is_heavy() {
                self.health.end_heavy();
            }
        }

        /// For a failure before the rest is committed
        fn end_when_committed(&self, note: &Note, outcome: Outcome) {
            self.committed();
            self.end(note, outcome);
        }

        /// What was committed, once the thread has had the time to do more
        fn committed(&self) -> Vec<u32> {
            thread::sleep(Duration::from_millis(40));
            self.log.lock().unwrap().0.clone()
        }
    }

    #[test]
    fn work_between_two_heavy_ones_goes_at_once() {
        let gpu = Gpu::new();
        gpu.submit(0, &[HEAVY, LIGHT, LIGHT, HEAVY, LIGHT]);
        assert_eq!(gpu.committed(), [0, 1, 2]);
        gpu.end(&HEAVY, Outcome::Completed);
        // The light ones before it are still on the GPU.
        assert_eq!(gpu.committed(), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_heavy_one_waits_for_the_heavy_one_before_it() {
        let gpu = Gpu::new();
        gpu.submit(0, &[HEAVY, HEAVY, HEAVY]);
        assert_eq!(gpu.committed(), [0]);
        gpu.end(&HEAVY, Outcome::Completed);
        assert_eq!(gpu.committed(), [0, 1]);
        gpu.end(&HEAVY, Outcome::Completed);
        assert_eq!(gpu.committed(), [0, 1, 2]);
    }

    #[test]
    fn after_a_failure_light_work_runs_and_heavy_work_is_withheld() {
        for outcome in [Outcome::Interrupted, Outcome::Suspended] {
            let gpu = Gpu::new();
            gpu.submit(0, &[HEAVY, LIGHT, HEAVY, LIGHT, HEAVY]);
            gpu.end_when_committed(&HEAVY, outcome);
            // The thread waits for the queue to be empty before the next submission, as after every failure.
            assert_eq!(gpu.committed(), [0, 1, 3]);
            assert_eq!(gpu.health.faults().withheld, 2);
        }
    }

    #[test]
    fn the_wait_goes_on_in_the_next_submission() {
        let gpu = Gpu::new();
        gpu.submit(0, &[LIGHT, HEAVY]);
        gpu.submit(10, &[LIGHT, HEAVY, LIGHT]);
        assert_eq!(gpu.committed(), [0, 1, 10]);
        gpu.end(&HEAVY, Outcome::Completed);
        assert_eq!(gpu.committed(), [0, 1, 10, 11, 12]);
        // And a failure is known there.
        gpu.submit(20, &[LIGHT, HEAVY, LIGHT]);
        gpu.end(&HEAVY, Outcome::Interrupted);
        assert_eq!(gpu.committed(), [0, 1, 10, 11, 12, 20, 22]);
    }

    #[test]
    fn a_size_that_rays_may_have_written_is_read_after_they_ended_well() {
        let gpu = Gpu::new();
        gpu.submit(0, &[HEAVY, LIGHT, SIZED, SIZED, LIGHT]);
        assert_eq!(gpu.committed(), [0, 1]);
        gpu.end(&HEAVY, Outcome::Completed);
        assert_eq!(gpu.committed(), [0, 1, 2, 3, 4]);

        let gpu = Gpu::new();
        gpu.submit(0, &[HEAVY, LIGHT, SIZED, LIGHT]);
        gpu.submit(10, &[SIZED, LIGHT]);
        gpu.end_when_committed(&HEAVY, Outcome::Interrupted);
        assert_eq!(gpu.committed(), [0, 1, 3, 11]);
        // The next frame does not trace.
        gpu.health.expect_frame();
        gpu.line.end_frame(|_| ());
        gpu.submit(20, &[Note { since: 1, ..SIZED }]);
        assert_eq!(gpu.committed(), [0, 1, 3, 11, 20]);
    }

    /// Whoever waits for a submission wakes when its last command buffer ends. That one has to be committed in any case.
    #[test]
    fn a_submission_ends_although_its_last_one_is_withheld() {
        for last in [HEAVY, SIZED] {
            assert!(signals_apart(Some(&last)));
            let gpu = Gpu::new();
            // As the queue does: one more for the signals alone, where the last one could be withheld.
            gpu.submit(0, &[HEAVY, last.clone()]);
            gpu.submit(9, &[LIGHT]);
            gpu.end_when_committed(&HEAVY, Outcome::Interrupted);
            assert_eq!(gpu.committed(), [0, 9]);
            gpu.end(&LIGHT, Outcome::Completed);
            assert!(gpu.health.drain(), "somebody waits for ever");
        }
        assert!(!signals_apart(Some(&LIGHT)));
        assert!(signals_apart(None));
    }

    #[test]
    fn a_broken_shape_is_no_failure() {
        let gpu = Gpu::new();
        let built = |number| Built { scene: 1, number, known: 0 };
        gpu.line.push(move |standing| {
            standing.confirm(0, 0, built(1), || false);
        });
        gpu.submit(0, &[HEAVY, LIGHT, SIZED, LIGHT]);
        gpu.submit(10, &[SIZED, LIGHT]);
        assert_eq!(gpu.committed(), [1, 3, 11]);
        assert_eq!(gpu.health.faults().withheld, 0, "the page would pause its rays");
        // The next frame leaves the shape out.
        gpu.health.expect_frame();
        gpu.line.end_frame(|_| ());
        gpu.line.push(move |standing| {
            standing.allow(0);
            standing.confirm(0, 0, Built { known: 1, ..built(2) }, || true);
        });
        gpu.submit(20, &[HEAVY, LIGHT, SIZED]);
        assert_eq!(gpu.committed(), [1, 3, 11, 20, 21]);
        gpu.end(&HEAVY, Outcome::Completed);
        assert_eq!(gpu.committed(), [1, 3, 11, 20, 21, 22]);
    }

    #[test]
    fn a_frame_that_failed_is_known_before_its_image_is_shown() {
        let gpu = Gpu::new();
        gpu.submit(0, &[HEAVY, LIGHT]);
        let (health, shown) = (Arc::clone(&gpu.health), Arc::new(Mutex::new(None)));
        let answer = Arc::clone(&shown);
        gpu.line.push(move |standing| {
            *answer.lock().unwrap() = Some(learn(&health, standing) && standing.is_whole());
        });
        assert_eq!(gpu.committed(), [0, 1]);
        assert_eq!(*shown.lock().unwrap(), None, "nobody knows yet");
        gpu.end(&HEAVY, Outcome::Interrupted);
        gpu.committed();
        assert_eq!(*shown.lock().unwrap(), Some(false));
    }

    #[test]
    fn a_panic_costs_the_device_and_leaves_nobody_waiting() {
        let health = Arc::new(Health::default());
        let line = Line::start(&health, |step| step()).unwrap();
        line.push(|_| panic!("a test"));
        // This one is never taken.
        line.push(|_| ());
        assert!(!health.drain());
        thread::sleep(Duration::from_millis(50));
        health.expect_frame();
        line.end_frame(|_| ());
        assert!(!health.wait_frames(0));
        assert!(health.is_lost());
        health.land();
    }
}
