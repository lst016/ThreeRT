//! One line for each frame: its command buffers, and how long they kept the GPU. Only with the cargo feature
//! `fault-injection`; a normal build has none of this.
//!
//! macOS names neither the command buffer that it stopped nor what came before it. These lines do, so they show whether
//! frames grew slowly or one was suddenly long, and whether a stopped command buffer built acceleration structures or
//! traced them. A failure has a line of its own at once: the frame may never end.
//!
//! The line before it, `[gpu-heavy]`, has the time of each command buffer that built or traced, in their order. With a
//! failure it comes at once as well: the process may not live to the end of the frame.
//!
//! [`Log`] knows no Metal types.

use super::gate::Note;
use std::{
    collections::BTreeMap,
    format,
    string::{String, ToString as _},
    sync::{Mutex, PoisonError},
    vec::Vec,
};

impl Note {
    fn describe(&self) -> String {
        let name = self.name.as_deref().unwrap_or("no pipeline");
        match (self.builds, self.traces) {
            (true, _) => "a build".to_string(),
            (_, true) => match &self.pass {
                Some(pass) => format!("{name:?}, rays, {pass}"),
                None => format!("{name:?}, rays"),
            },
            _ => format!("{name:?}"),
        }
    }

    /// As [`Self::describe`], in a list
    fn short(&self) -> &str {
        if self.builds {
            return "a build";
        }
        let name = self.name.as_deref().unwrap_or("no pipeline");
        name.strip_prefix("ThreeRT ").unwrap_or(name)
    }
}

/// A command buffer on its way through the GPU
#[derive(Clone, Debug)]
pub struct Ticket {
    /// Its place among all, and whether a submission counts as finished with it
    number: u64,
    signals: bool,
    frame: u64,
    index: u32,
    note: Note,
}

/// Watches that command buffers report their end in the order in which they were committed. What a submission used is
/// released with the last of them, so nothing before that one may still run.
#[derive(Debug, Default)]
struct Order {
    committed: u64,
    /// The highest that has ended
    ended: u64,
    /// Those that build or trace and have not ended
    heavy: Vec<u64>,
}

impl Order {
    const fn new() -> Self {
        Self {
            committed: 0,
            ended: 0,
            heavy: Vec::new(),
        }
    }

    fn commit(&mut self, heavy: bool) -> u64 {
        self.committed += 1;
        if heavy {
            self.heavy.push(self.committed);
        }
        self.committed
    }

    /// What is wrong with it, if anything
    fn finish(&mut self, number: u64, signals: bool) -> Option<String> {
        self.heavy.retain(|&one| one != number);
        let early = self.heavy.iter().find(|&&one| signals && one < number);
        let line = if number < self.ended {
            let after = self.ended;
            Some(format!("[gpu-fault] out of order: command buffer {number} ended after {after}"))
        } else {
            early.map(|one| {
                format!("[gpu-fault] out of order: submission ended with command buffer {number}, and {one} still builds or traces")
            })
        };
        self.ended = self.ended.max(number);
        line
    }
}

#[derive(Debug, Default)]
struct Frame {
    committed: u32,
    finished: u32,
    builds: u32,
    traces: u32,
    withheld: u32,
    longest: (f64, String),
    /// Those that built or traced so far
    heavy: String,
    /// The name of the last one in it
    last: String,
    sum: f64,
    build_time: f64,
    /// When the first one started and the last one ended, in seconds
    span: Option<(f64, f64)>,
    /// The page's frame is over. What it has to say itself
    closed: Option<String>,
}

#[derive(Debug, Default)]
struct Log {
    order: Order,
    current: u64,
    frames: BTreeMap<u64, Frame>,
}

impl Log {
    const fn new() -> Self {
        Self {
            order: Order::new(),
            current: 1,
            frames: BTreeMap::new(),
        }
    }

    fn commit(&mut self, note: Note, signals: bool) -> Ticket {
        let number = self.order.commit(note.is_heavy());
        let frame = self.frames.entry(self.current).or_default();
        frame.committed += 1;
        frame.builds += u32::from(note.builds);
        frame.traces += u32::from(note.traces);
        Ticket {
            number,
            signals,
            frame: self.current,
            index: frame.committed,
            note,
        }
    }

    /// Command buffers of this frame that were not submitted, because one before them failed
    fn withhold(&mut self, count: u32) {
        self.frames.entry(self.current).or_default().withheld += count;
    }

    /// The end of a command buffer that was on the GPU from `start` to `end`
    fn finish(
        &mut self,
        ticket: &Ticket,
        (start, end): (f64, f64),
        failure: Option<&str>,
    ) -> Vec<String> {
        let mut lines: Vec<_> = self.order.finish(ticket.number, ticket.signals).into_iter().collect();
        let Some(frame) = self.frames.get_mut(&ticket.frame) else {
            return lines;
        };
        let time = (end - start).max(0.0);
        frame.finished += 1;
        frame.sum += time;
        if ticket.note.builds {
            frame.build_time += time;
        }
        if ticket.note.is_heavy() {
            let failed = if failure.is_some() { " FAILED" } else { "" };
            let name = ticket.note.short();
            // The parts of one step have its name once.
            if frame.last != name {
                let separator = if frame.heavy.is_empty() { "" } else { "; " };
                frame.heavy += &format!("{separator}{name}");
                frame.last = name.to_string();
            }
            frame.heavy += &format!(" {:.1}{failed}", time * 1e3);
        }
        if time >= frame.longest.0 {
            frame.longest = (time, ticket.note.describe());
        }
        // (Zero for work that never ran.)
        if start > 0.0 {
            let (first, last) = frame.span.unwrap_or((start, end));
            frame.span = Some((first.min(start), last.max(end)));
        }
        if let Some(failure) = failure {
            if ticket.note.is_heavy() {
                lines.push(format!("[gpu-heavy] {}: {}", ticket.frame, frame.heavy));
            }
            lines.push(format!(
                "[gpu-frame] {}: command buffer {} ({}) FAILED after {:.1} ms on the GPU: {failure}",
                ticket.frame,
                ticket.index,
                ticket.note.describe(),
                time * 1e3
            ));
        }
        lines.extend(self.line(ticket.frame));
        lines
    }

    /// The page's frame is over. One without a command buffer has no line.
    fn close(&mut self, text: String) -> Option<String> {
        let number = self.current;
        self.frames.get_mut(&number)?.closed = Some(text);
        self.current += 1;
        self.line(number)
    }

    fn line(&mut self, number: u64) -> Option<String> {
        let frame = self.frames.get(&number)?;
        let text = frame.closed.as_ref()?;
        if frame.finished < frame.committed {
            return None;
        }
        let (first, last) = frame.span.unwrap_or_default();
        let withheld = match frame.withheld {
            0 => String::new(),
            count => format!("; withheld {count}"),
        };
        let heavy = match frame.heavy.as_str() {
            "" => String::new(),
            heavy => format!("[gpu-heavy] {number}: {heavy}\n"),
        };
        let line = format!(
            "{heavy}[gpu-frame] {number}: {} command buffers, {} build, {} trace; longest {:.1} ms ({}); sum {:.1} ms, \
             first to last {:.1} ms, builds {:.1} ms{text}{withheld}",
            frame.committed,
            frame.builds,
            frame.traces,
            frame.longest.0 * 1e3,
            frame.longest.1,
            frame.sum * 1e3,
            (last - first) * 1e3,
            frame.build_time * 1e3,
        );
        self.frames.remove(&number);
        Some(line)
    }
}

static LOG: Mutex<Log> = Mutex::new(Log::new());

fn with<R>(f: impl FnOnce(&mut Log) -> R) -> R {
    f(&mut LOG.lock().unwrap_or_else(PoisonError::into_inner))
}

pub fn commit(note: Note, signals: bool) -> Ticket {
    with(|log| log.commit(note, signals))
}

pub fn withhold(count: u32) {
    with(|log| log.withhold(count));
}

pub fn finish(ticket: &Ticket, time: (f64, f64), failure: Option<&str>) {
    let lines = with(|log| log.finish(ticket, time, failure));
    if !lines.is_empty() {
        // In one piece: after a failure the process may be killed within a millisecond.
        std::eprint!("{}\n", lines.join("\n"));
    }
}

/// Called by the application when a frame has submitted its last command buffer. `text` ends the line.
pub fn end_frame(text: String) {
    if let Some(line) = with(|log| log.close(text)) {
        std::eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(builds: bool, traces: bool, name: &str) -> Note {
        Note {
            builds,
            traces,
            name: Some(name.to_string()),
            ..Note::default()
        }
    }

    #[test]
    fn an_end_out_of_order_is_told() {
        let mut order = Order::new();
        let [first, rays, light, last] = [false, true, false, false].map(|heavy| order.commit(heavy));
        assert_eq!(order.finish(first, false), None);
        // Later work may end before the rays, but not count as the end of a submission.
        assert!(order.finish(last, true).unwrap().contains("4, and 2 still"));
        assert!(order.finish(rays, false).unwrap().contains("2 ended after 4"));
        assert!(order.finish(light, false).is_some());
        let [rays, last] = [true, false].map(|heavy| order.commit(heavy));
        assert_eq!((order.finish(rays, false), order.finish(last, true)), (None, None));
    }

    #[test]
    fn a_frame_has_one_line_once_its_last_command_buffer_ended() {
        let mut log = Log::new();
        assert_eq!(log.close(String::new()), None, "nothing was submitted");
        let build = log.commit(note(true, false, ""), false);
        let rays = log.commit(note(false, true, "receiver rays"), false);
        assert!(log.finish(&build, (10.0, 10.002), None).is_empty());
        assert_eq!(log.close("; confirmed after 2.5 ms".to_string()), None);
        // The next frame is submitted before this one ends.
        let next = log.commit(note(false, false, "sky"), false);
        assert_eq!(
            log.finish(&rays, (10.003, 10.013), None),
            ["[gpu-heavy] 1: a build 2.0; receiver rays 10.0\n\
              [gpu-frame] 1: 2 command buffers, 1 build, 1 trace; longest 10.0 ms (\"receiver rays\", rays); \
              sum 12.0 ms, first to last 13.0 ms, builds 2.0 ms; confirmed after 2.5 ms"]
        );
        assert!(log.finish(&next, (10.013, 10.014), None).is_empty());
        assert_eq!(
            log.close(String::new()).unwrap(),
            "[gpu-frame] 2: 1 command buffers, 0 build, 0 trace; longest 1.0 ms (\"sky\"); sum 1.0 ms, \
             first to last 1.0 ms, builds 0.0 ms"
        );
        assert!(log.frames.is_empty());
    }

    #[test]
    fn a_failure_is_told_at_once() {
        let mut log = Log::new();
        let build = log.commit(note(true, false, ""), false);
        let _hung = log.commit(note(false, true, "receiver rays"), false);
        assert_eq!(
            log.finish(&build, (1.0, 1.05), Some("Impacting Interactivity")),
            [
                "[gpu-heavy] 1: a build 50.0 FAILED",
                "[gpu-frame] 1: command buffer 1 (a build) FAILED after 50.0 ms on the GPU: Impacting Interactivity"
            ]
        );
        assert_eq!(log.close(String::new()), None, "the other one never ends");
    }
    #[test]
    fn the_parts_of_a_step_stand_together() {
        let mut log = Log::new();
        let mut part = |name: &str, time: f64, failure| {
            let note = Note {
                pass: Some("tile 1 of 2x1, pixels 640,0 640x720".to_string()),
                ..note(false, true, name)
            };
            let ticket = log.commit(note, false);
            log.finish(&ticket, (1.0, 1.0 + time), failure)
        };
        part("ThreeRT probe rays", 0.003, None);
        part("ThreeRT indirect light", 0.004, None);
        assert_eq!(
            part("ThreeRT indirect light", 0.062, Some("stopped")),
            [
                "[gpu-heavy] 1: probe rays 3.0; indirect light 4.0 62.0 FAILED",
                "[gpu-frame] 1: command buffer 3 (\"ThreeRT indirect light\", rays, tile 1 of 2x1, \
                 pixels 640,0 640x720) FAILED after 62.0 ms on the GPU: stopped"
            ]
        );
    }

    #[test]
    fn a_line_tells_how_many_were_withheld() {
        let mut log = Log::new();
        let rays = log.commit(note(false, true, "receiver rays"), false);
        log.withhold(6);
        log.finish(&rays, (1.0, 1.05), Some("Impacting Interactivity"));
        assert_eq!(
            log.close("; waited 0.0 ms".to_string()).unwrap(),
            "[gpu-heavy] 1: receiver rays 50.0 FAILED\n\
             [gpu-frame] 1: 1 command buffers, 0 build, 1 trace; longest 50.0 ms (\"receiver rays\", rays); \
             sum 50.0 ms, first to last 50.0 ms, builds 0.0 ms; waited 0.0 ms; withheld 6"
        );
    }
}
