//! What a finished command buffer says about the GPU, and when to stop using it.
//!
//! `MTLCommandBuffer` reports a failure in `status` and `error` only, so a backend that does not look at them keeps
//! submitting to a GPU that has been reset. macOS answers repeated resets by denying the process the GPU, and the
//! process and the desktop can then hang. Everything here is free of Metal types: its tests need no GPU.
//!
//! Sources:
//! - the public error codes, <https://developer.apple.com/documentation/metal/mtlcommandbuffererror-swift.struct/code>;
//! - the names IOGPU writes into `localizedDescription`, as quoted in public reports:
//!   `Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)`
//!   (<https://github.com/ml-explore/mlx/issues/3267>) and `Ignored (for causing prior/excessive GPU errors)
//!   (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)`
//!   (<https://developer.apple.com/forums/thread/762613>).

use std::{
    string::{String, ToString as _},
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
    vec::Vec,
};

use super::slots::{LastWords, Slots};

/// The GPU is given up when it finishes nothing for this long while something waits for it. The watchdog of macOS
/// stops a command buffer after about 5 s, so a working GPU always finishes one before.
pub const STALL_LIMIT: Duration = Duration::from_secs(30);
/// A command buffer that keeps the GPU longer than this counts as slow (see [`GpuFaults::slow`]). The watchdog took 4 to
/// 5 s to call a command buffer hung in six recorded resets on an M4 Max. A second is well before that, and three times
/// the slowest frame that ran to its end on the same machine.
pub const SLOW: Duration = Duration::from_secs(1);
/// How long the command buffers of a lost device may take to end. A hung one is stopped after 4 to 5 s, each.
const LANDING_LIMIT: Duration = Duration::from_secs(15);
/// How often a wait looks at the state of the device.
pub const WAIT_SLICE: Duration = Duration::from_millis(50);

pub const METAL_DOMAIN: &str = "MTLCommandBufferErrorDomain";
/// `MTLCommandBufferErrorNotPermitted`
const NOT_PERMITTED: isize = 7;
const INTERRUPTED: [&str; 2] = [
    "kIOGPUCommandBufferCallbackErrorImpactingInteractivity",
    "(0000000e:",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    /// The system stopped the command buffer to keep the display responsive. The GPU was not reset and takes new
    /// work, but nothing this command buffer should have written can be relied on.
    Interrupted,
    /// The process may not use the GPU now, as an iOS app in the background. The command buffer did not run.
    Suspended,
    /// The GPU was reset, refuses this process, or failed in a way this code does not know. Nothing more is submitted.
    Fatal,
}

/// The class of a finished command buffer.
///
/// `ImpactingInteractivity` has no public `MTLCommandBufferError` code. Only the IOGPU name and number in the
/// description tell it from a timeout. A failure without them counts as fatal: taking a reset for an interruption
/// costs the desktop, the opposite mistake costs the page.
pub fn classify(completed: bool, domain: &str, code: isize, description: &str) -> Outcome {
    if completed {
        Outcome::Completed
    } else if INTERRUPTED.iter().any(|name| description.contains(name)) {
        Outcome::Interrupted
    } else if domain == METAL_DOMAIN && code == NOT_PERMITTED {
        Outcome::Suspended
    } else {
        Outcome::Fatal
    }
}

/// What went wrong on a device so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuFaults {
    /// Command buffers the system stopped to keep the display responsive
    pub interrupted: u64,
    /// Command buffers refused while the process may not use the GPU
    pub suspended: u64,
    /// Command buffers that finished, but took longer than [`SLOW`]
    pub slow: u64,
    /// Command buffers that were not submitted, because one before them failed ([`super::gate`])
    pub withheld: u64,
    /// Command buffers submitted and not finished
    pub in_flight: u64,
    /// Why the device is lost
    pub fatal: Option<String>,
}

impl GpuFaults {
    /// Command buffers that did not do their work, or came close to it. Whatever was recorded before such a failure
    /// may rely on them.
    pub fn failures(&self) -> u64 {
        self.interrupted + self.suspended + self.slow
    }
}

#[derive(Debug, Default)]
struct State {
    faults: GpuFaults,
    finished: u64,
    /// Steps that wait for the thread of the queue ([`super::line`])
    queued: u64,
    /// The frames the GPU is not done with: what `finished` is when it is
    frames: std::collections::VecDeque<u64>,
    /// Command buffers that build or trace, submitted and not finished
    heavy: u64,
    /// The frames that are recorded and not all committed
    queued_frames: u64,
    /// [`GpuFaults::failures`] when the queue was last seen empty
    settled: u64,
    reported: bool,
    /// Nobody waits any more for the command buffers of a lost device
    abandoned: bool,
}

/// Counts the command buffers of a device and remembers their failures.
#[derive(Debug, Default)]
pub struct Health {
    state: Mutex<State>,
    changed: Condvar,
    times: Mutex<Vec<(String, Duration)>>,
    last_words: LastWords,
}

/// So many times are kept for a renderer that does not ask for them.
const TIMES: usize = 4096;

/// Measures how long nothing finished. Only the time spent waiting counts, and no more than two slices at once, so a
/// process that was itself stopped (a debugger, iOS) does not blame the GPU for it.
#[derive(Debug)]
pub struct Stall {
    finished: u64,
    idle: Duration,
}

impl Stall {
    pub fn new(health: &Health) -> Self {
        Self {
            finished: health.lock().finished,
            idle: Duration::ZERO,
        }
    }

    /// Adds a wait of `elapsed`. When the limit is reached the device becomes lost.
    pub fn waited(&mut self, health: &Health, elapsed: Duration) {
        let finished = health.lock().finished;
        if finished != self.finished {
            self.finished = finished;
            self.idle = Duration::ZERO;
            return;
        }
        self.idle += elapsed.min(WAIT_SLICE * 2);
        if self.idle >= STALL_LIMIT {
            health.fail("the GPU finished no command buffer for 30 s");
        }
    }
}

impl Health {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// For a device whose command buffers `slots` counts
    pub fn new(slots: &Slots) -> Self {
        Self {
            last_words: LastWords::new(slots.clone()),
            ..Self::default()
        }
    }

    /// Prints why the device is lost, unless that was done. For a loss that no command buffer reported and that
    /// [`Self::fail`] does not know of.
    pub fn say_lost(&self, reason: &str) {
        let (on_gpu, steps) = {
            let state = self.lock();
            (state.faults.in_flight, state.queued)
        };
        self.last_words.say(reason, on_gpu, steps);
    }

    pub fn faults(&self) -> GpuFaults {
        self.lock().faults.clone()
    }

    pub fn is_lost(&self) -> bool {
        self.lock().faults.fatal.is_some()
    }

    /// As [`GpuFaults::failures`]
    pub fn failures(&self) -> u64 {
        self.lock().faults.failures()
    }

    /// Keeps how long a pass was on the GPU.
    pub fn time(&self, pass: String, ran: Duration) {
        let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
        if times.len() >= TIMES {
            times.clear();
        }
        times.push((pass, ran));
    }

    /// The times since the last call, in the order in which the passes ended
    pub fn take_times(&self) -> Vec<(String, Duration)> {
        std::mem::take(&mut *self.times.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Counts command buffers that were withheld.
    pub fn withhold(&self, count: u32) {
        self.lock().faults.withheld += u64::from(count);
    }

    /// Counts a command buffer about to be committed. `false`: the device is lost, do not commit it.
    #[must_use]
    pub fn admit(&self) -> bool {
        let mut state = self.lock();
        if state.faults.fatal.is_some() {
            return false;
        }
        state.faults.in_flight += 1;
        true
    }

    /// Of those admitted, one that builds or traces
    pub fn begin_heavy(&self) {
        self.lock().heavy += 1;
    }

    /// Its end, which [`Self::finish`] has recorded before
    pub fn end_heavy(&self) {
        let mut state = self.lock();
        state.heavy = state.heavy.saturating_sub(1);
        drop(state);
        self.changed.notify_all();
    }

    /// Records the end of an admitted command buffer that kept the GPU for `ran`. Returns whether it is the failure
    /// that lost the device.
    pub fn finish(&self, outcome: Outcome, ran: Duration, description: &str) -> bool {
        let mut state = self.lock();
        state.finished += 1;
        while state.frames.front().is_some_and(|&end| end <= state.finished) {
            state.frames.pop_front();
        }
        state.faults.in_flight = state.faults.in_flight.saturating_sub(1);
        let mut first = false;
        match outcome {
            Outcome::Completed => state.faults.slow += u64::from(ran > SLOW),
            Outcome::Interrupted => state.faults.interrupted += 1,
            Outcome::Suspended => state.faults.suspended += 1,
            Outcome::Fatal => {
                first = state.faults.fatal.is_none();
                state
                    .faults
                    .fatal
                    .get_or_insert_with(|| description.to_string());
            }
        }
        drop(state);
        self.changed.notify_all();
        if first {
            self.say_lost(description);
        }
        first
    }

    /// Gives the device up for a reason no command buffer reported.
    pub fn fail(&self, reason: &str) {
        let mut state = self.lock();
        state.abandoned = true; // They were waited for already.
        let first = state.faults.fatal.is_none();
        state.faults.fatal.get_or_insert_with(|| reason.to_string());
        drop(state);
        self.changed.notify_all();
        if first {
            self.say_lost(reason);
        }
    }

    /// `true` once, for the first caller after the device was lost. That caller reports the loss. For all others the
    /// work of a lost device counts as finished, so its resources and callbacks are released.
    pub fn report_loss(&self) -> bool {
        let mut state = self.lock();
        state.faults.fatal.is_some() && !std::mem::replace(&mut state.reported, true)
    }

    /// Waits until the command buffers of a lost device have ended. They do not keep their resources alive, so nothing may
    /// be released before. Those that hang end one after the other. After [`LANDING_LIMIT`] nobody waits any more.
    pub fn land(&self) {
        self.land_within(LANDING_LIMIT);
    }

    fn land_within(&self, limit: Duration) {
        let started = Instant::now();
        let mut state = self.lock();
        while (state.faults.in_flight > 0 || state.queued > 0) && !state.abandoned {
            if started.elapsed() >= limit {
                state.abandoned = true;
                return;
            }
            state = self
                .changed
                .wait_timeout(state, WAIT_SLICE)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// One more step for the thread of the queue
    pub fn enqueue(&self) {
        self.lock().queued += 1;
    }

    /// A frame is recorded, and on its way to [`Self::end_frame`].
    pub fn expect_frame(&self) {
        self.lock().queued_frames += 1;
    }

    /// That thread has taken a step, or will never do so.
    pub fn dequeue(&self) {
        let mut state = self.lock();
        state.queued = state.queued.saturating_sub(1);
        drop(state);
        self.changed.notify_all();
    }

    /// Everything of a frame is committed.
    pub fn end_frame(&self) {
        let mut state = self.lock();
        state.queued_frames = state.queued_frames.saturating_sub(1);
        if state.faults.in_flight > 0 {
            let end = state.finished + state.faults.in_flight;
            state.frames.push_back(end);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// Waits until the GPU has no more than `most` frames before it. `false`: the device is lost.
    pub fn wait_frames(&self, most: u64) -> bool {
        let mut stall = Stall::new(self);
        loop {
            let started = Instant::now();
            {
                let state = self.lock();
                if state.faults.fatal.is_some() {
                    return false;
                }
                if state.queued_frames + state.frames.len() as u64 <= most {
                    return true;
                }
                let _ = self.changed.wait_timeout(state, WAIT_SLICE);
            }
            stall.waited(self, started.elapsed());
        }
    }

    /// Whether the next [`Self::settle`] waits
    #[cfg(any(test, feature = "fault-injection"))]
    pub fn is_unsettled(&self) -> bool {
        let state = self.lock();
        state.settled != state.faults.failures()
    }

    /// After a failure that keeps the device, or a slow command buffer, waits until everything submitted has finished. The frame behind
    /// it may be as long: its failure has to be seen before more work goes to the GPU. `false`: the device is lost.
    #[must_use]
    pub fn settle(&self) -> bool {
        {
            let state = self.lock();
            if state.faults.fatal.is_some() {
                return false;
            }
            if state.settled == state.faults.failures() {
                return true;
            }
        }
        self.drain_committed()
    }

    /// Waits until everything submitted has finished, also what still waits for the thread of the queue. `false`: the device
    /// is lost.
    #[must_use]
    pub fn drain(&self) -> bool {
        self.wait_for(|state| state.faults.in_flight == 0 && state.queued == 0)
    }

    /// As [`Self::drain`], for what is on the GPU already. That thread itself asks for this.
    #[must_use]
    pub fn drain_committed(&self) -> bool {
        self.wait_for(|state| state.faults.in_flight == 0)
    }

    /// Waits until nothing that builds or traces is on the GPU. Other work may be. `false`: the device is lost.
    #[must_use]
    pub fn drain_heavy(&self) -> bool {
        self.wait_until(|state| state.heavy == 0, |_| ())
    }

    fn wait_for(&self, done: impl Fn(&State) -> bool) -> bool {
        self.wait_until(done, |state| state.settled = state.faults.failures())
    }

    fn wait_until(&self, done: impl Fn(&State) -> bool, then: impl Fn(&mut State)) -> bool {
        let mut stall = Stall::new(self);
        loop {
            let started = Instant::now();
            {
                let mut state = self.lock();
                if state.faults.fatal.is_none() && !done(&state) {
                    state = self
                        .changed
                        .wait_timeout(state, WAIT_SLICE)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
                if state.faults.fatal.is_some() {
                    return false;
                }
                if done(&state) {
                    then(&mut state);
                    return true;
                }
            }
            stall.waited(self, started.elapsed());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const QUICK: Duration = Duration::from_millis(30);
    const SOFT: &str =
        "Execution of the command buffer was aborted due to an error during execution. Impacting \
         Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)";
    const TIMEOUT: &str =
        "Execution of the command buffer was aborted due to an error during execution. Caused GPU \
         Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)";
    const DENIED: &str = "Execution of the command buffer was aborted due to an error during execution. Ignored (for \
         causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)";

    fn metal(code: isize, description: &str) -> Outcome {
        classify(false, METAL_DOMAIN, code, description)
    }

    #[test]
    fn a_queue_with_a_thread_is_empty_once_that_has_nothing_left() {
        let health = Arc::new(Health::default());
        health.enqueue();
        let other = Arc::clone(&health);
        let thread = std::thread::spawn(move || {
            std::thread::sleep(QUICK);
            assert!(other.admit());
            other.dequeue();
            std::thread::sleep(QUICK);
            other.finish(Outcome::Completed, QUICK, "");
        });
        let started = Instant::now();
        assert!(health.drain());
        assert!(started.elapsed() >= QUICK * 2);
        thread.join().unwrap();
    }

    #[test]
    fn no_more_than_so_many_frames_are_on_their_way() {
        let health = Arc::new(Health::default());
        for _ in 0..2 {
            assert!(health.admit() && health.admit());
            health.expect_frame();
            health.end_frame();
        }
        assert!(health.wait_frames(2));
        let other = Arc::clone(&health);
        let thread = std::thread::spawn(move || {
            std::thread::sleep(QUICK);
            other.finish(Outcome::Completed, QUICK, "");
            other.finish(Outcome::Completed, QUICK, "");
        });
        let started = Instant::now();
        assert!(health.wait_frames(1));
        assert!(started.elapsed() >= QUICK / 2);
        thread.join().unwrap();
        // One that has not come to the GPU yet counts as well, and nobody waits for a lost device.
        health.expect_frame();
        health.fail("test");
        assert!(!health.wait_frames(1));
    }

    #[test]
    fn only_the_named_interruption_is_survivable() {
        assert_eq!(classify(true, "", 0, ""), Outcome::Completed);
        for code in 0..=16 {
            assert_eq!(metal(code, SOFT), Outcome::Interrupted);
        }
        assert_eq!(metal(2, TIMEOUT), Outcome::Fatal);
        assert_eq!(metal(4, DENIED), Outcome::Fatal);
        assert_eq!(
            metal(
                3,
                "GPU Address Fault (0000000b:kIOGPUCommandBufferCallbackErrorPageFault)"
            ),
            Outcome::Fatal
        );
        assert_eq!(
            metal(1, "Internal Error (0000000e00:Internal Error)"),
            Outcome::Fatal
        );
        assert_eq!(
            metal(7, "not permitted in the background"),
            Outcome::Suspended
        );
        assert_eq!(classify(false, "SomeOtherDomain", 7, ""), Outcome::Fatal);
        for code in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 99] {
            assert_eq!(metal(code, "words of a later system"), Outcome::Fatal);
        }
    }

    #[test]
    fn nothing_is_admitted_after_a_fatal_failure() {
        let health = Health::default();
        assert!(health.admit() && health.admit() && health.admit());
        assert!(!health.finish(metal(14, SOFT), QUICK, SOFT));
        assert!(health.admit(), "an interruption keeps the device");
        assert!(health.finish(metal(2, TIMEOUT), QUICK, TIMEOUT));
        assert!(!health.admit());
        assert!(
            !health.finish(metal(4, DENIED), QUICK, DENIED),
            "the first reason stays"
        );
        let faults = health.faults();
        assert_eq!(faults.fatal.as_deref(), Some(TIMEOUT));
        assert_eq!((faults.interrupted, faults.in_flight), (1, 1));
    }

    #[test]
    fn a_lost_device_lands_before_its_resources_go() {
        let health = Arc::new(Health::default());
        assert!(health.admit() && health.admit());
        assert!(health.finish(metal(2, TIMEOUT), QUICK, TIMEOUT));
        let other = Arc::clone(&health);
        let landing = std::thread::spawn(move || other.land());
        std::thread::sleep(QUICK);
        assert!(!landing.is_finished(), "one is still on the GPU");
        health.finish(metal(4, DENIED), QUICK, DENIED);
        landing.join().unwrap();

        let health = Health::default();
        assert!(health.admit());
        health.finish(metal(2, TIMEOUT), QUICK, TIMEOUT);
        assert!(!health.admit());
        health.lock().faults.in_flight = 1;
        health.land_within(QUICK);
        let started = Instant::now();
        health.land();
        assert!(started.elapsed() < Duration::from_secs(1), "given up once");
    }

    #[test]
    fn a_loss_is_reported_once() {
        let health = Health::default();
        assert!(!health.report_loss());
        health.fail("gone");
        assert!(health.report_loss());
        assert!(!health.report_loss());
    }

    #[test]
    fn an_interruption_holds_new_work_until_the_queue_is_empty() {
        let health = Arc::new(Health::default());
        assert!(health.admit() && health.admit());
        assert!(health.settle(), "no interruption, no wait");
        health.finish(Outcome::Interrupted, QUICK, SOFT);
        let last = Arc::clone(&health);
        let gpu = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            last.finish(Outcome::Completed, QUICK, "")
        });
        let started = Instant::now();
        assert!(health.settle());
        assert!(started.elapsed() >= Duration::from_millis(100));
        gpu.join().unwrap();
        assert!(health.admit());
        assert!(health.settle(), "one interruption empties the queue once");
    }

    #[test]
    fn a_slow_command_buffer_is_a_warning() {
        let health = Health::default();
        for ran in [QUICK, SLOW, SLOW + QUICK] {
            assert!(health.admit() && health.settle());
            health.finish(Outcome::Completed, ran, "");
        }
        assert_eq!(health.faults().slow, 1);
        assert!(health.is_unsettled());
        assert!(health.settle());
        assert!(!health.is_unsettled());
    }

    #[test]
    fn a_failure_behind_an_interruption_stops_the_next_submission() {
        let health = Arc::new(Health::default());
        assert!(health.admit() && health.admit());
        health.finish(Outcome::Interrupted, QUICK, SOFT);
        let last = Arc::clone(&health);
        let gpu = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            last.finish(Outcome::Fatal, QUICK, TIMEOUT)
        });
        assert!(!health.settle());
        assert!(!health.admit());
        assert!(gpu.join().unwrap());
    }

    #[test]
    fn a_failure_reported_late_is_seen_after_a_drain() {
        let health = Arc::new(Health::default());
        // The build, and the last command buffer of its submission, which has the fence.
        assert!(health.admit() && health.admit());
        health.finish(Outcome::Completed, QUICK, "");
        assert_eq!(health.faults().interrupted, 0, "the fence alone hides it");
        let late = Arc::clone(&health);
        let handler = std::thread::spawn(move || {
            std::thread::sleep(QUICK);
            late.finish(metal(14, SOFT), QUICK, SOFT);
        });
        assert!(health.drain());
        assert_eq!(health.faults().interrupted, 1);
        handler.join().unwrap();
    }

    #[test]
    fn a_silent_gpu_is_given_up_after_the_limit() {
        let health = Health::default();
        assert!(health.admit() && health.admit());
        let mut stall = Stall::new(&health);
        // A process stopped for an hour waited one hour, and the GPU is not to blame.
        stall.waited(&health, Duration::from_secs(3600));
        assert!(!health.is_lost());
        for _ in 0..590 {
            stall.waited(&health, WAIT_SLICE);
        }
        assert!(!health.is_lost());
        health.finish(Outcome::Completed, QUICK, "");
        for _ in 0..600 {
            stall.waited(&health, WAIT_SLICE);
        }
        assert!(
            !health.is_lost(),
            "a finished command buffer starts the count again"
        );
        stall.waited(&health, WAIT_SLICE);
        assert!(health.is_lost());
    }
}
