//! A thread of its own for the queue of a device.
//!
//! Command buffers that build or trace acceleration structures go one at a time ([`super::gate`]). Whoever submits them
//! would wait for each, with the locks of wgpu-core in hand, and nobody else could record, map or destroy anything
//! meanwhile. With this thread a submission only stands in line. All steps are taken in the order in which they came.
//!
//! This file has no Metal types.

use std::{
    boxed::Box,
    string::ToString as _,
    sync::{mpsc, Arc},
    thread,
};

use super::{fault::Health, gate::Standing};

type Step = Box<dyn FnOnce(&mut Standing) + Send>;

#[derive(Debug)]
pub struct Line {
    steps: mpsc::Sender<Step>,
    health: Arc<Health>,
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
