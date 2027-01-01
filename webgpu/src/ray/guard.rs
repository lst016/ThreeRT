//! Whether rays may be traced, from what the GPU did with the last ones.
//!
//! A command buffer the system stops (macOS: "Impacting Interactivity") leaves every acceleration structure it was
//! building in an unknown state, and rays through such a structure may never come back. In six recorded runs that
//! took down an M4 Max's desktop, the first GPU reset came 4.7 to 5.1 s after the last of 3 to 16 such interruptions
//! and the second 4 s later. So the first interruption ends tracing, all structures are void, and the scene is built
//! again only once the GPU has been quiet for longer than a reset takes to show.
//!
//! Such an interruption can also hit a build and spare the rays behind it. On Metal every pass is a command buffer of its
//! own, and the build is one before them. A stopped command buffer does not stop the next ones, not even those of the same
//! submission. So a frame is traced only after its builds are known to have succeeded ([`Guard::must_confirm`]), and not
//! only while the first frames go one by one: whatever moves has the top level built in every frame.
//!
//! This file knows no device: it takes counts and times.
use std::time::Duration;

/// No failure for this long, and the GPU has recovered: longer than the 5 s after which it is reset.
pub const QUIET: Duration = Duration::from_secs(6);
/// How often tracing starts again in a process. Three interrupted starts are not bad luck.
pub const RETRIES: u32 = 2;
/// After a start, the frame before has to finish without a failure before the next one is submitted, for this many
/// frames in a row. A failure is seen only when the work is done, and by then a second frame may be on the GPU.
pub const CAREFUL_FRAMES: u32 = 30;
/// What a frame may take meanwhile. The system stops a hung one before.
pub const CAREFUL_WAIT: Duration = Duration::from_secs(8);

/// Failures of the device since it was created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Faults {
    /// Stopped by the system, to keep the display responsive
    pub interrupted: u64,
    /// Never run, because the app may not use the GPU now (iOS, in the background)
    pub suspended: u64,
    /// Finished, but close to being stopped
    pub slow: u64,
    /// The device is gone
    pub lost: bool,
}

/// The builds of one submission, by what they need. Each batch is known to have succeeded before the next one goes out.
#[derive(Debug)]
pub struct Batch {
    /// Scratch memory, in bytes
    pub budget: u64,
    /// Bounds the time a batch keeps the GPU
    pub triangles: u64,
    used: (u64, u64),
}

impl Batch {
    pub const fn new(budget: u64, triangles: u64) -> Self {
        Self { budget, triangles, used: (0, 0) }
    }

    /// Adds a build. `true`: it does not fit, so what was added before has to be submitted first. A build larger than
    /// a batch goes alone.
    pub fn add(&mut self, scratch: u64, triangles: u64) -> bool {
        let sum = (self.used.0 + scratch, self.used.1 + triangles);
        let full = self.used != (0, 0) && (sum.0 > self.budget || sum.1 > self.triangles);
        self.used = if full { (scratch, triangles) } else { sum };
        full
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rays {
    Trace,
    /// Interrupted; starts again by itself
    Paused,
    /// Off until the process ends
    Off,
    /// Off because an earlier run did not end well (mark.rs). The program can allow them again.
    Refused,
}

#[derive(Debug, Default)]
pub struct Guard {
    seen: Faults,
    generation: u32,
    starts: u32,
    stops: u32,
    /// The last failure, while tracing pauses
    paused: Option<Duration>,
    /// Rays were traced in this generation
    traced: bool,
    /// Good frames in a row
    good: u32,
    /// The last traced frame has not been waited for
    pending: bool,
    /// A build was recorded, and is not known to have succeeded
    unconfirmed: bool,
}

impl Guard {
    pub const fn new() -> Self {
        Self {
            seen: Faults { interrupted: 0, suspended: 0, slow: 0, lost: false },
            generation: 0,
            starts: 0,
            stops: 0,
            paused: None,
            traced: false,
            good: 0,
            pending: false,
            unconfirmed: false,
        }
    }

    /// Structures, histories and caches of an earlier generation are void.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Takes the counts at `now`, and says what the next frame may do.
    pub fn observe(&mut self, now: Duration, faults: Faults) -> Rays {
        let strained = faults.interrupted != self.seen.interrupted || faults.slow != self.seen.slow;
        let failed = strained || faults.suspended != self.seen.suspended;
        self.seen = faults;
        if failed && self.paused.is_some() {
            // More of the same burst, or the raster frames fail as well.
            self.paused = Some(now);
        } else if failed && self.traced {
            self.stop(now, strained);
        }
        if faults.lost || self.stops > RETRIES {
            return Rays::Off;
        }
        match self.paused {
            Some(last) if now.saturating_sub(last) < QUIET => Rays::Paused,
            _ => {
                self.paused = None;
                Rays::Trace
            }
        }
    }

    fn stop(&mut self, now: Duration, counts: bool) {
        self.stops += u32::from(counts);
        self.generation = self.generation.wrapping_add(1);
        self.starts = self.starts.wrapping_add(1);
        self.paused = Some(now);
        self.traced = false;
        self.pending = false;
        self.good = 0;
    }

    /// The frame being recorded traces rays.
    pub fn trace(&mut self) {
        self.traced = true;
        self.pending = true;
    }

    /// Changes with every start: what the GPU took before says nothing about the next frames.
    #[cfg_attr(not(any(target_os = "macos", target_os = "ios")), allow(dead_code))]
    pub fn starts(&self) -> u32 {
        self.starts
    }

    /// Much was built at once. The next frames go one by one again.
    pub fn restart(&mut self) {
        self.starts = self.starts.wrapping_add(1);
        self.good = 0;
    }

    /// Structures were built, and the GPU is said to be done with them. `finished` is false when the time ran out.
    /// The rays of this frame are still to come.
    pub fn built(&mut self, now: Duration, finished: bool) {
        self.unconfirmed = !finished;
        if !finished {
            self.stop(now, true);
        }
    }

    /// The queue itself confirms the builds of this frame, and keeps its rays back if one failed.
    pub fn handed_over(&mut self) {
        self.unconfirmed = false;
    }

    /// Frames still go one by one.
    pub fn careful(&self) -> bool {
        self.good < CAREFUL_FRAMES
    }

    /// The frame being recorded builds structures.
    pub fn builds(&mut self) {
        self.unconfirmed = true;
    }

    /// Whether the GPU has to be done with the builds of this frame before its rays are submitted. A frame without a build
    /// traces what was confirmed before. `each` is the rule. Without it only the first frames are confirmed: the page then
    /// records while the GPU builds, and an interrupted build is traced.
    pub fn must_confirm(&self, each: bool) -> bool {
        self.unconfirmed && (each || self.careful())
    }

    /// A traced frame has to finish before the next one is submitted.
    pub fn must_wait(&self) -> bool {
        self.careful() && self.pending
    }

    /// The wait [`Self::must_wait`] asked for is over. `finished` is false when the time ran out. What the GPU says
    /// about the work comes with the next [`Self::observe`].
    pub fn waited(&mut self, now: Duration, finished: bool) {
        self.pending = false;
        if finished {
            self.good += 1;
        } else {
            self.stop(now, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Duration = Duration::from_millis(33);

    fn at(seconds: f64) -> Duration {
        Duration::from_secs_f64(seconds)
    }

    /// A page that draws every 33 ms until `end`, against a GPU which interrupts command buffers at the given times.
    /// The answer: when each traced frame was submitted.
    fn play(guard: &mut Guard, end: f64, interrupted: &[f64]) -> Vec<Duration> {
        let mut frames = Vec::new();
        let mut now = Duration::ZERO;
        while now < at(end) {
            now += FRAME;
            if guard.must_wait() {
                guard.waited(now, true);
            }
            let count = interrupted.iter().filter(|&&t| at(t) <= now).count() as u64;
            if guard.observe(now, Faults { interrupted: count, ..Faults::default() }) == Rays::Trace {
                guard.trace();
                frames.push(now);
            }
        }
        frames
    }

    /// `count` interruptions spread over `seconds`, from `start` on
    fn burst(start: f64, seconds: f64, count: u32) -> Vec<f64> {
        (0..count).map(|i| start + seconds * f64::from(i) / f64::from(count.max(2) - 1)).collect()
    }

    #[test]
    fn the_six_recorded_hangs_end_after_their_first_interruption() {
        // Interruptions, over how long, and the first reset after the last of them (system log, 2026-12-26).
        for (count, seconds, reset) in
            [(11, 0.96, 4.71), (3, 0.09, 4.81), (3, 0.13, 4.72), (16, 1.31, 5.11), (3, 0.12, 4.74), (7, 0.59, 4.75)]
        {
            let first = 2.0;
            let mut guard = Guard::new();
            let frames = play(&mut guard, first + seconds + reset, &burst(first, seconds, count));
            assert!(frames.len() > 50, "traced before");
            assert!(*frames.last().unwrap() < at(first), "no ray after the first interruption: {count}");
            assert_eq!((guard.generation(), guard.stops), (1, 1), "a burst counts once: {count}");
            // The reset itself takes the device, and the refusals of the kernel change nothing any more.
            let lost = Faults { interrupted: count.into(), lost: true, ..Faults::default() };
            for later in [0., 4., 100.] {
                assert_eq!(guard.observe(at(first + seconds + reset + later), lost), Rays::Off);
            }
        }
    }

    #[test]
    fn six_interruptions_while_loading_keep_the_run_playable() {
        // The run that played on had six within 0.3 s.
        let mut guard = Guard::new();
        let frames = play(&mut guard, 30.0, &burst(1.0, 0.3, 6));
        let resumed = *frames.iter().find(|&&t| t > at(1.0)).unwrap();
        assert!(resumed >= at(1.3) + QUIET && resumed < at(1.4) + QUIET, "{resumed:?}");
        assert_eq!((guard.generation(), guard.stops), (1, 1));
        assert!(!guard.careful());
    }

    #[test]
    fn a_third_interruption_ends_tracing_for_good() {
        let mut guard = Guard::new();
        let interrupted = [1.0, 10.0, 20.0];
        let frames = play(&mut guard, 200.0, &interrupted);
        assert!(*frames.last().unwrap() < at(20.0));
        assert!(frames.iter().any(|&t| t > at(17.0)));
        assert_eq!(guard.stops, RETRIES + 1);
    }

    #[test]
    fn a_failure_the_queue_met_first_ends_tracing_as_well() {
        let mut guard = Guard::new();
        for _ in 0..CAREFUL_FRAMES {
            guard.trace();
            guard.waited(Duration::ZERO, true);
        }
        guard.builds();
        assert!(guard.must_confirm(true) && !guard.careful());
        guard.handed_over();
        guard.trace();
        assert!(!guard.must_confirm(true));
        // The build was stopped, the queue kept seven command buffers back, and the frame behind it five more.
        let faults = |count| Faults { interrupted: count, ..Faults::default() };
        assert_eq!(guard.observe(at(1.), faults(8)), Rays::Paused);
        assert_eq!(guard.observe(at(1.1), faults(13)), Rays::Paused);
        assert_eq!((guard.generation(), guard.stops), (1, 1), "once for all of them");
        assert_eq!(guard.observe(at(7.2), faults(13)), Rays::Trace);
        guard.builds();
        assert!(guard.careful() && guard.must_confirm(true), "the next start waits again");
    }

    #[test]
    fn the_first_frames_go_one_by_one() {
        let mut guard = Guard::new();
        assert!(!guard.must_wait(), "nothing was traced yet");
        for _ in 0..CAREFUL_FRAMES {
            assert_eq!(guard.observe(Duration::ZERO, Faults::default()), Rays::Trace);
            guard.trace();
            assert!(guard.must_wait());
            guard.waited(Duration::ZERO, true);
        }
        guard.trace();
        assert!(!guard.must_wait());
        // An interruption starts the count again.
        let faults = Faults { interrupted: 1, ..Faults::default() };
        assert_eq!(guard.observe(at(1.), faults), Rays::Paused);
        assert_eq!(guard.observe(at(8.), faults), Rays::Trace);
        guard.trace();
        assert!(guard.must_wait());
    }

    #[test]
    fn batches_keep_to_both_limits() {
        // 4.2 million triangles in 60 meshes, the size of the first build in the recorded hangs.
        let mut batch = Batch::new(256 << 20, 256 << 10);
        let mut sizes = vec![0_u64];
        for _ in 0..60 {
            if batch.add(70_000 * 100, 70_000) {
                sizes.push(0);
            }
            *sizes.last_mut().unwrap() += 70_000;
        }
        assert_eq!((sizes.len(), sizes.iter().max(), sizes.iter().sum()), (20, Some(&210_000), 4_200_000_u64));
        // Scratch is the limit where a driver asks for a lot of it.
        let mut batch = Batch::new(256 << 20, u64::MAX);
        assert_eq!((0..8).filter(|_| batch.add(100 << 20, 1)).count(), 3);
        // One larger than a batch goes alone, and never leaves an empty batch behind.
        let mut batch = Batch::new(10, 10);
        assert!(!batch.add(50, 50));
        assert!(batch.add(1, 1));
        assert!(batch.add(50, 50));
        assert!(batch.add(1, 1));
        assert!(!batch.add(1, 1));
    }

    #[test]
    fn a_build_is_confirmed_before_it_is_traced() {
        let mut guard = Guard::new();
        guard.trace();
        guard.built(at(1.), true);
        assert!(guard.must_wait(), "the frame itself is still to be waited for");
        assert_eq!(guard.observe(at(1.), Faults { interrupted: 1, ..Faults::default() }), Rays::Paused);
        let mut guard = Guard::new();
        guard.trace();
        guard.built(at(8.), false);
        assert_eq!(guard.observe(at(8.), Faults::default()), Rays::Paused);
        assert!(!guard.must_wait());
    }

    #[test]
    fn only_a_frame_that_builds_is_confirmed() {
        let mut guard = Guard::new();
        guard.trace();
        assert!(!guard.must_confirm(true));
        guard.builds();
        assert!(guard.must_confirm(true));
        guard.built(Duration::ZERO, true);
        assert!(!guard.must_confirm(true), "what was confirmed stays so");
        // A batch that did not finish: the page still has to be told before it traces.
        guard.builds();
        guard.built(Duration::ZERO, false);
        assert!(guard.must_confirm(true) && guard.must_confirm(false));
        assert_eq!(guard.observe(Duration::ZERO, Faults::default()), Rays::Paused);
    }

    #[test]
    fn a_build_interrupted_after_the_first_frames_is_not_traced() {
        // One frame, in the order of hybrid.ts and pass.ts. `failures` counts the interruptions so far, that of its build
        // included. Whether its rays were submitted.
        fn frame(guard: &mut Guard, now: Duration, each: bool, before: u64, failures: u64) -> bool {
            if guard.must_wait() {
                guard.waited(now, true);
            }
            let faults = |interrupted| Faults { interrupted, ..Faults::default() };
            if guard.observe(now, faults(before)) != Rays::Trace {
                return false;
            }
            guard.trace();
            guard.builds();
            if !guard.must_confirm(each) {
                return true;
            }
            guard.built(now, true);
            guard.observe(now, faults(failures)) == Rays::Trace
        }
        for each in [true, false] {
            let mut guard = Guard::new();
            for i in 0..2 * CAREFUL_FRAMES {
                assert!(frame(&mut guard, FRAME * i, each, 0, 0));
            }
            assert!(!guard.careful(), "long past the first frames");
            let now = FRAME * (2 * CAREFUL_FRAMES);
            assert_eq!(frame(&mut guard, now, each, 0, 1), !each, "its build was stopped");
            assert!(!frame(&mut guard, now + FRAME, each, 1, 1), "no ray until the GPU is quiet");
            assert_eq!(guard.stops, 1);
            assert!(frame(&mut guard, now + FRAME + QUIET, each, 1, 1));
        }
    }

    #[test]
    fn a_large_build_makes_the_next_frames_careful_again() {
        let mut guard = Guard::new();
        for _ in 0..CAREFUL_FRAMES {
            guard.trace();
            guard.waited(Duration::ZERO, true);
        }
        assert!(!guard.careful());
        guard.restart();
        assert!(guard.careful());
        assert_eq!(guard.generation(), 0);
    }

    #[test]
    fn a_frame_that_does_not_finish_counts_as_an_interruption() {
        let mut guard = Guard::new();
        guard.trace();
        guard.waited(at(8.), false);
        assert_eq!(guard.observe(at(8.), Faults::default()), Rays::Paused);
        assert_eq!((guard.generation(), guard.stops), (1, 1));
    }

    #[test]
    fn a_slow_command_buffer_stops_tracing_before_the_system_does() {
        let mut guard = Guard::new();
        guard.trace();
        assert_eq!(guard.observe(at(1.), Faults { slow: 1, ..Faults::default() }), Rays::Paused);
        assert_eq!(guard.stops, 1);
    }

    #[test]
    fn failures_without_rays_do_not_use_up_the_retries() {
        let mut guard = Guard::new();
        for n in 1..10 {
            let faults = Faults { interrupted: n, slow: n, ..Faults::default() };
            assert_eq!(guard.observe(at(n as f64), faults), Rays::Trace);
        }
        assert_eq!((guard.generation(), guard.stops), (0, 0));
    }

    #[test]
    fn an_app_in_the_background_starts_again_every_time() {
        let mut guard = Guard::new();
        for n in 1..10 {
            guard.trace();
            let faults = Faults { suspended: n, ..Faults::default() };
            let now = n as f64 * 60.;
            assert_eq!(guard.observe(at(now), faults), Rays::Paused);
            assert_eq!(guard.observe(at(now + 7.), faults), Rays::Trace);
        }
        assert_eq!((guard.generation(), guard.stops), (9, 0));
    }
}
