//! Pretended failures, to test what follows a real one without making the GPU fail. Only with the cargo feature
//! `fault-injection`; a normal build has none of this.
//!
//! `THREERT_GPU_FAULT` is a list of `what@n` or `what@nxcount`, separated by commas: the `n`th command buffer (from 1)
//! that builds or traces acceleration structures, and `count - 1` after it, run on the GPU as always, but are recorded
//! as one of these. `what-build@n` counts only those that build, and
//! `what-trace@n` those that trace.
//!
//! - `interrupt`: stopped by the system to keep the display responsive;
//! - `timeout`: hung, and the GPU was reset;
//! - `deny`: refused by the kernel;
//! - `slow`: finished after two seconds;
//! - `silent`: never finished, and neither does any command buffer after it, as when the GPU hangs unnoticed;
//! - `panic`: whoever commits it panics;
//! - `quit`: the thread of the queue ([`super::line`]) ends after the submission.
//!
//! A renderer that stops tracing after the first interruption submits no such command buffer until it starts again. Then
//! the rest of a count above 1 meets the new start.

use super::gate::Note;
use std::{
    string::String,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        OnceLock,
    },
    vec::Vec,
};

/// What is recorded in place of the result
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Injected {
    Interrupt,
    Timeout,
    Deny,
    Slow,
    Silent,
    Panic,
    Quit,
}

impl Injected {
    /// The code and the text of the error, as macOS writes them. They go through the same classification as real ones.
    pub fn error(self) -> Option<(isize, &'static str)> {
        match self {
            // (The code is a guess: no public one stands for this case, and the classification does not use it.)
            Self::Interrupt => Some((
                14,
                "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)",
            )),
            Self::Timeout => Some((
                2,
                "Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)",
            )),
            Self::Deny => Some((
                4,
                "Ignored (for causing prior/excessive GPU errors) \
                 (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)",
            )),
            Self::Slow | Self::Silent | Self::Panic | Self::Quit => None,
        }
    }
}

/// What an entry counts
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    All,
    Builds,
    Traces,
}

/// The number of a command buffer, among all and among those of its kind
#[derive(Clone, Copy, Debug)]
struct Numbers {
    all: u64,
    build: Option<u64>,
    trace: Option<u64>,
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    what: Injected,
    of: Of,
    first: u64,
    count: u64,
}

fn parse(text: &str) -> Result<Vec<Entry>, String> {
    text.split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| {
            let entry = || {
                let (what, at) = part.split_once('@')?;
                let (first, count) = at.split_once('x').unwrap_or((at, "1"));
                let (what, of) = if let Some(what) = what.strip_suffix("-build") {
                    (what, Of::Builds)
                } else if let Some(what) = what.strip_suffix("-trace") {
                    (what, Of::Traces)
                } else {
                    (what, Of::All)
                };
                let what = match what {
                    "interrupt" => Injected::Interrupt,
                    "timeout" => Injected::Timeout,
                    "deny" => Injected::Deny,
                    "slow" => Injected::Slow,
                    "silent" => Injected::Silent,
                    "panic" => Injected::Panic,
                    "quit" => Injected::Quit,
                    _ => return None,
                };
                let (first, count) = (first.parse().ok()?, count.parse().ok()?);
                (first > 0 && count > 0).then_some(Entry {
                    what,
                    of,
                    first,
                    count,
                })
            };
            entry().ok_or_else(|| std::format!("THREERT_GPU_FAULT: cannot read {part:?}"))
        })
        .collect()
}

fn find(plan: &[Entry], numbers: Numbers) -> Option<Injected> {
    let number = |entry: &Entry| match entry.of {
        Of::All => Some(numbers.all),
        Of::Builds => numbers.build,
        Of::Traces => numbers.trace,
    };
    plan.iter()
        .find(|entry| {
            number(entry).is_some_and(|n| {
                (entry.first..entry.first.saturating_add(entry.count)).contains(&n)
            })
        })
        .map(|entry| entry.what)
}

static SILENCED: AtomicBool = AtomicBool::new(false);
static QUITS: AtomicBool = AtomicBool::new(false);

/// Whether the thread of the queue is to end now
pub fn quits() -> bool {
    QUITS.load(Ordering::Relaxed)
}

/// Counts one more command buffer, and says what to record for it.
pub fn next(note: &Note) -> Option<Injected> {
    static PLAN: OnceLock<Vec<Entry>> = OnceLock::new();
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static BUILDS: AtomicU64 = AtomicU64::new(0);
    static TRACES: AtomicU64 = AtomicU64::new(0);
    // One that finished would hide that an earlier one did not.
    if SILENCED.load(Ordering::Relaxed) {
        return Some(Injected::Silent);
    }
    if !note.is_heavy() {
        return None;
    }
    let plan = PLAN.get_or_init(|| {
        let text = std::env::var("THREERT_GPU_FAULT").unwrap_or_default();
        // A test with a misspelled plan would pass without testing anything.
        let plan = parse(&text).unwrap_or_else(|e| panic!("{e}"));
        std::eprintln!("[gpu-fault] this build can pretend GPU failures. Plan: {text:?}");
        plan
    });
    let count = |counter: &AtomicU64| counter.fetch_add(1, Ordering::Relaxed) + 1;
    let numbers = Numbers {
        all: count(&COUNT),
        build: note.builds.then(|| count(&BUILDS)),
        trace: note.traces.then(|| count(&TRACES)),
    };
    let what = find(plan, numbers);
    if let Some(what) = what {
        let n = numbers.all;
        let kind = match (numbers.build, numbers.trace) {
            (Some(i), _) => std::format!("build {i}"),
            (_, i) => std::format!("trace {}", i.unwrap_or_default()),
        };
        std::eprintln!("[gpu-fault] ray command buffer {n} ({kind}): recorded as {what:?}");
        SILENCED.fetch_or(what == Injected::Silent, Ordering::Relaxed);
        match what {
            Injected::Panic => panic!("a pretended one of the thread that commits"),
            Injected::Quit => {
                QUITS.store(true, Ordering::Relaxed);
                return None;
            }
            _ => {}
        }
    }
    what
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_names_command_buffers_by_their_number() {
        let numbers = |all, build, trace| Numbers { all, build, trace };
        let plan = parse("interrupt@40x6, timeout@90,").unwrap();
        assert_eq!(find(&plan, numbers(39, None, None)), None);
        for n in 40..46 {
            assert_eq!(
                find(&plan, numbers(n, Some(1), None)),
                Some(Injected::Interrupt)
            );
        }
        assert_eq!(find(&plan, numbers(46, Some(40), None)), None);
        assert_eq!(
            find(&plan, numbers(90, None, None)),
            Some(Injected::Timeout)
        );
        assert_eq!(find(&plan, numbers(91, None, None)), None);
        assert_eq!(parse(""), Ok(Vec::new()));
        let plan = parse("interrupt-build@60").unwrap();
        assert_eq!(find(&plan, numbers(60, Some(20), None)), None);
        assert_eq!(find(&plan, numbers(60, None, None)), None);
        assert_eq!(
            find(&plan, numbers(180, Some(60), None)),
            Some(Injected::Interrupt)
        );
        let plan = parse("interrupt-trace@60").unwrap();
        assert_eq!(find(&plan, numbers(60, Some(60), Some(8))), None);
        assert_eq!(
            find(&plan, numbers(70, None, Some(60))),
            Some(Injected::Interrupt)
        );
    }

    #[test]
    fn a_plan_that_cannot_be_read_is_an_error() {
        for text in [
            "interrupt",
            "stop@3",
            "deny@0",
            "slow@2x0",
            "silent@x",
            "deny@-1",
            "build@3",
            "interrupt-builds@3",
            "interrupt-build-trace@3",
        ] {
            assert!(parse(text).is_err(), "{text}");
        }
    }
}
