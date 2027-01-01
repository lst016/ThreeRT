//! Which command buffers of a submission go to the GPU.
//!
//! wgpu-core records every pass into a command buffer of its own, and one submission can have several that trace rays.
//! The failure of one does not stop those behind it: in six recorded resets of an M4 Max the first command buffer hung,
//! the next one hung 4.0 s later, and macOS refuses a process after its second reset. So command buffers that build or
//! trace acceleration structures go one at a time, each only after the one before is known to have ended well. After a
//! failure the rest of the submission's are withheld: at most one of them can hang. All others are committed as always, and
//! with a thread for the queue ([`super::line`]) without waiting for a heavy one before them. One whose size the GPU reads
//! from a buffer waits as well: rays may have written it.
//!
//! This file has no Metal types: `rustc --edition 2021 --test src/metal/gate.rs` builds its tests.

use std::string::String;

/// What a command buffer does
#[derive(Clone, Debug, Default)]
pub struct Note {
    /// It builds, copies or measures acceleration structures
    pub builds: bool,
    /// It has a pass that can trace rays
    pub traces: bool,
    /// The GPU works out how much it has to do: a dispatch or a draw with its size in a buffer. Rays may have written that
    pub sized: bool,
    /// [`super::fault::GpuFaults::failures`] when its recording began
    pub since: u64,
    /// The label of its compute pass. Its time on the GPU is kept under this name
    pub pass: Option<String>,
    /// The label of its first pipeline, for the log
    #[cfg(feature = "fault-injection")]
    pub name: Option<String>,
}

impl Note {
    /// Whether it can keep the GPU until the system resets it
    pub fn is_heavy(&self) -> bool {
        self.builds || self.traces
    }

    /// Whether it may only go once the last heavy one is known to have ended well. After a failure the size that rays should
    /// have written can be any number.
    pub fn waits(&self) -> bool {
        self.is_heavy() || self.sized
    }

    /// Names it after its first pipeline.
    pub fn runs(&mut self, _label: impl FnOnce() -> Option<String>) {
        #[cfg(feature = "fault-injection")]
        if self.name.is_none() {
            self.name = _label();
        }
    }
}

/// The rule for one submission
#[derive(Debug, Default)]
pub struct Gate {
    withheld: u32,
}

impl Gate {
    /// Whether the next command buffer is committed. `failures` is the count of the device now, with no other heavy
    /// command buffer on the GPU.
    pub fn admits(&mut self, note: &Note, failures: u64) -> bool {
        // One recorded after the failure still reads what a withheld one before it should have written.
        let withheld = note.waits() && (self.withheld > 0 || note.since != failures);
        self.withheld += u32::from(withheld);
        !withheld
    }

    /// Withholds a command buffer for another reason. Those behind it need what it should have written.
    pub fn refuse(&mut self) {
        self.withheld += 1;
    }

    pub fn withheld(&self) -> u32 {
        self.withheld
    }
}

/// What the renderer knew when it recorded, for a queue that it does not wait for ([`super::line`]). It goes on recording
/// while the GPU builds and traces what it recorded before, so a failure or a broken shape comes to light when more is on
/// its way. All of that is withheld until the renderer has said that it knows.
#[derive(Debug)]
pub struct Standing {
    /// The failures of the device that the renderer has seen. `None`: it does not say.
    seen: Option<u64>,
    /// Whether the scene may be traced that was last asked about
    traces: bool,
    /// The scenes with a broken shape, and the number of the frame that found it
    broken: std::vec::Vec<(u32, u64)>,
    /// Something of this frame did not run
    spoilt: bool,
    /// Because the GPU failed, and not only for a broken shape
    failed: bool,
    /// Whether a heavy one is waited for only when the next that [waits](Note::waits) comes, with other work in between
    pub apart: bool,
    /// The failures before the last heavy one was committed, while its end is unknown
    pub sent: Option<u64>,
}

impl Default for Standing {
    fn default() -> Self {
        Self {
            seen: None,
            traces: true,
            broken: std::vec::Vec::new(),
            spoilt: false,
            failed: false,
            apart: false,
            sent: None,
        }
    }
}

/// What becomes of a command buffer
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Commit,
    /// It was recorded without knowing of a failure.
    Withhold,
    /// It would trace a broken shape, or read a size that such rays should have written. Nothing has failed.
    Hold,
}

/// A scene that was built and is about to be traced
#[derive(Clone, Copy, Debug)]
pub struct Built {
    pub scene: u32,
    /// Counts the times this scene was built
    pub number: u64,
    /// The last such time whose broken shapes the renderer has left out
    pub known: u64,
}

impl Standing {
    /// The renderer begins a frame, and has seen so many failures.
    pub fn allow(&mut self, seen: u64) {
        self.seen = Some(seen);
        self.traces = true;
    }

    /// Everything before the rays of `built` has left the GPU, with `failures` on its count. `whole` says whether every shape
    /// can be traced. The answer: whether the rays may go.
    pub fn confirm(&mut self, seen: u64, failures: u64, built: Built, whole: impl FnOnce() -> bool) -> bool {
        self.seen = Some(seen);
        self.traces = failures == seen;
        self.failed |= !self.traces;
        if self.traces {
            self.broken
                .retain(|&(scene, number)| scene != built.scene || number > built.known);
            if !whole() {
                self.broken.push((built.scene, built.number));
            }
            self.traces = self.broken.iter().all(|&(scene, _)| scene != built.scene);
        }
        self.spoilt |= !self.traces;
        self.traces
    }

    pub fn fate(&self, note: &Note, failures: u64) -> Fate {
        if !note.is_heavy() {
            // The next frame clears or writes the sizes anew, and a page that no longer traces needs its other draws.
            match (note.sized && self.spoilt, self.failed) {
                (true, true) => Fate::Withhold,
                (true, false) => Fate::Hold,
                _ => Fate::Commit,
            }
        } else if self.seen.is_some_and(|seen| seen != failures) {
            Fate::Withhold
        } else if note.traces && !self.traces {
            Fate::Hold
        } else {
            Fate::Commit
        }
    }

    /// Something of this frame failed or was withheld.
    pub fn spoil(&mut self) {
        self.spoilt = true;
        self.failed = true;
    }

    /// Whether the image of this frame may be shown
    pub fn is_whole(&self) -> bool {
        !self.spoilt
    }

    pub fn frame_over(&mut self) {
        self.spoilt = false;
        self.failed = false;
    }
}

/// Whether the submission's signals need a command buffer of their own. The last one carries them, unless it may be
/// withheld: then whoever waits for the submission would wait for ever.
pub fn signals_apart(last: Option<&Note>) -> bool {
    last.is_none_or(Note::waits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heavy(since: u64) -> Note {
        Note {
            traces: true,
            since,
            ..Note::default()
        }
    }

    /// Submits `notes` to a GPU on which the `bad`th committed one fails. The answer: which were committed.
    fn submit(notes: &[Note], mut failures: u64, bad: usize) -> (std::vec::Vec<usize>, u32) {
        let (mut gate, mut committed) = (Gate::default(), std::vec::Vec::new());
        for (i, note) in notes.iter().enumerate() {
            if gate.admits(note, failures) {
                committed.push(i);
                failures += u64::from(committed.len() == bad);
            }
        }
        (committed, gate.withheld())
    }

    #[test]
    fn after_a_failure_only_ordinary_ones_are_committed() {
        let build = Note {
            builds: true,
            ..Note::default()
        };
        let notes = [
            build,
            heavy(0),
            Note::default(),
            heavy(0),
            heavy(0),
            Note::default(),
        ];
        assert_eq!(submit(&notes, 0, 0), (std::vec![0, 1, 2, 3, 4, 5], 0));
        assert_eq!(submit(&notes, 0, 1), (std::vec![0, 2, 5], 3));
        assert_eq!(submit(&notes, 0, 2), (std::vec![0, 1, 2, 5], 2));
        assert_eq!(submit(&notes, 0, 5), (std::vec![0, 1, 2, 3, 4, 5], 0));
    }

    #[test]
    fn a_failure_counts_from_the_start_of_the_recording() {
        assert_eq!(submit(&[heavy(3), heavy(3)], 3, 0), (std::vec![0, 1], 0));
        assert_eq!(submit(&[heavy(2), heavy(2)], 3, 0), (std::vec![], 2));
        // The second one was recorded after the failure, and needs what the first one builds.
        assert_eq!(submit(&[heavy(2), heavy(3)], 3, 0), (std::vec![], 2));
        // The next submission starts anew.
        assert_eq!(submit(&[heavy(3)], 3, 0), (std::vec![0], 0));
    }

    fn build() -> Note {
        Note {
            builds: true,
            ..Note::default()
        }
    }

    fn built(number: u64, known: u64) -> Built {
        Built {
            scene: 1,
            number,
            known,
        }
    }

    #[test]
    fn rays_go_only_after_a_build_that_ended_well() {
        let mut standing = Standing::default();
        assert_eq!(standing.fate(&heavy(0), 7), Fate::Commit, "nobody asked");
        standing.allow(0);
        assert!(standing.confirm(0, 0, built(1, 0), || true));
        assert_eq!(standing.fate(&heavy(0), 0), Fate::Commit);
        // A ray of this frame fails. The next frame was recorded before anybody knew: neither its build nor its rays go.
        assert_eq!(standing.fate(&build(), 1), Fate::Withhold);
        assert_eq!(standing.fate(&Note::default(), 1), Fate::Commit);
        assert!(!standing.confirm(0, 1, built(2, 0), || panic!("nobody may look at it")));
        assert_eq!(standing.fate(&heavy(1), 1), Fate::Withhold, "though it was recorded after the failure");
        assert!(!standing.is_whole());
        standing.frame_over();
        assert!(standing.is_whole());
        // The renderer has seen it.
        standing.allow(1);
        assert_eq!(standing.fate(&build(), 1), Fate::Commit);
        assert!(standing.confirm(1, 1, built(3, 0), || true));
    }

    #[test]
    fn a_broken_shape_meets_no_ray_until_the_renderer_has_left_it_out() {
        let mut standing = Standing::default();
        assert!(!standing.confirm(0, 0, built(5, 4), || false));
        assert_eq!(standing.fate(&heavy(0), 0), Fate::Hold);
        assert_eq!(standing.fate(&build(), 0), Fate::Commit, "the next scene is built on this one");
        // The next frame was recorded with the shape in it, and did not work it out again.
        assert!(!standing.confirm(0, 0, built(6, 4), || true));
        assert_eq!(standing.fate(&heavy(0), 0), Fate::Hold);
        // Another scene has nothing to do with it.
        assert!(standing.confirm(0, 0, Built { scene: 2, number: 1, known: 0 }, || true));
        assert_eq!(standing.fate(&heavy(0), 0), Fate::Commit);
        assert!(!standing.confirm(0, 0, built(7, 4), || true));
        standing.frame_over();
        assert!(standing.confirm(0, 0, built(8, 5), || true));
        assert!(standing.is_whole());
        // One that broke again meanwhile is not covered by the older answer.
        assert!(!standing.confirm(0, 0, built(9, 8), || false));
        assert!(!standing.confirm(0, 0, built(10, 8), || false));
        assert!(!standing.confirm(0, 0, built(11, 9), || true));
        assert!(standing.confirm(0, 0, built(12, 10), || true));
    }

    #[test]
    fn a_heavy_command_buffer_never_carries_the_signal() {
        assert!(signals_apart(None), "a submission without command buffers");
        assert!(signals_apart(Some(&heavy(0))));
        assert!(!signals_apart(Some(&Note::default())));
    }
}
