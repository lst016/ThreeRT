//! The window fills the screen while the page shows an element so (runtime/dom/fullscreen.ts), and Escape ends that.
use super::page::DisplayModeRequest;
use super::placement;
use super::Preview;
use std::time::{Duration, Instant};
use winit::dpi::PhysicalSize;
use winit::window::Fullscreen;

/// How long Escape is held to leave the full screen of a page that has the key.
const HOLD: Duration = Duration::from_millis(1500);
/// How long a window may take to its new size, where the system moves it there. It can also be the one it had.
const SETTLE: Duration = Duration::from_secs(1);

#[derive(Default)]
pub(super) struct Screen {
    pub(super) active: bool,
    pub(super) exclusive: bool,
    /// Since when the window is on its way, and from which size. None: it is there already.
    settling: Option<(Option<PhysicalSize<u32>>, Instant)>,
    escape_down: Option<Instant>,
    escape_taken: bool,
}

impl Preview<'_> {
    fn tell_fullscreen(&self, name: &str) {
        let c = self.ctx;
        let callback = self.sys.get(c, name);
        if callback.is_function(c)
            && let Err(e) = c.call(callback, Some(self.sys), &[c.bool(self.screen.active)])
        {
            eprintln!("[hybrid] {name}: {e}");
        }
    }

    pub(super) fn surface_size(&self) -> PhysicalSize<u32> {
        self.config.as_ref().map_or_else(Default::default, |c| PhysicalSize::new(c.width, c.height))
    }

    pub(super) fn sync_display_info(&self) {
        let Some(window) = &self.window else { return };
        let mode = if !self.screen.active {
            "windowed"
        } else if self.screen.exclusive {
            "fullscreen"
        } else {
            "borderless"
        };
        *self.page.display_info.borrow_mut() = placement::display_info_json(window, self.viewport.scale, mode);
    }

    fn set_fullscreen(&mut self, on: bool) {
        let Some(window) = &self.window else { return };
        if on != self.screen.active || (on && self.screen.exclusive) {
            window.set_fullscreen(on.then_some(Fullscreen::Borderless(None)));
            self.screen.active = on;
            self.screen.exclusive = false;
            self.screen.settling = Some((Some(self.surface_size()), Instant::now()));
        }
        self.sync_display_info();
        self.tell_fullscreen("fullscreenChanged");
        if self.screen.settling.is_none() {
            self.tell_fullscreen("fullscreenSettled");
        }
    }

    fn set_display_mode(&mut self, mode: DisplayModeRequest) {
        match mode {
            DisplayModeRequest::Windowed => self.set_fullscreen(false),
            DisplayModeRequest::Borderless => self.set_fullscreen(true),
            DisplayModeRequest::Exclusive => {
                let Some(window) = &self.window else { return };
                let best = window.current_monitor().and_then(|monitor| {
                    let target = monitor.size();
                    monitor
                        .video_modes()
                        .filter(|vm| vm.size() == target)
                        .max_by_key(|vm| vm.refresh_rate_millihertz())
                        .or_else(|| {
                            monitor.video_modes().max_by_key(|vm| {
                                let s = vm.size();
                                (u64::from(s.width) * u64::from(s.height), vm.refresh_rate_millihertz())
                            })
                        })
                });
                let variant = match best {
                    Some(video_mode) => {
                        self.screen.exclusive = true;
                        Fullscreen::Exclusive(video_mode)
                    }
                    None => {
                        self.screen.exclusive = false;
                        Fullscreen::Borderless(None)
                    }
                };
                window.set_fullscreen(Some(variant));
                self.screen.active = true;
                self.screen.settling = Some((Some(self.surface_size()), Instant::now()));
                self.sync_display_info();
                self.tell_fullscreen("fullscreenChanged");
            }
        }
    }

    pub(super) fn sync_fullscreen(&mut self) {
        if let Some(mode) = self.page.display_mode.take() {
            self.set_display_mode(mode);
        }
        if let Some(on) = self.page.fullscreen.take() {
            self.set_fullscreen(on);
        }
        if let Some((w, h)) = self.page.window_size.take() {
            if self.screen.active {
                self.set_fullscreen(false);
            }
            if let Some(window) = &self.window {
                placement::resize_and_center(window, PhysicalSize::new(w, h));
            }
            self.sync_display_info();
        }
        if self.screen.escape_down.is_some_and(|at| at.elapsed() >= HOLD) {
            self.screen.escape_down = None;
            self.release_pointer_lock();
            self.set_fullscreen(false);
        }
        let Some(window) = &self.window else { return };
        let Some((before, since)) = self.screen.settling else {
            // The player can also leave by the system's own control, which says so once the window has its size.
            if self.screen.active && window.fullscreen().is_none() {
                self.screen.active = false;
                self.screen.exclusive = false;
                self.screen.settling = Some((None, Instant::now()));
                self.sync_display_info();
                self.tell_fullscreen("fullscreenChanged");
            }
            return;
        };
        // The page hears of the change once it knows the new size.
        let size = window.inner_size();
        if (Some(size) != before && size == self.surface_size()) || since.elapsed() >= SETTLE {
            self.screen.settling = None;
            self.tell_fullscreen("fullscreenSettled");
        }
    }

    /// Whether the host keeps this press of Escape from the page. As in browsers, one press ends pointer lock and the
    /// full screen together, and the page does not see it. At any other time the key is the page's.
    pub(super) fn escape(&mut self, pressed: bool, repeat: bool) -> bool {
        if !pressed {
            self.screen.escape_down = None;
            return std::mem::take(&mut self.screen.escape_taken);
        }
        if repeat {
            return self.screen.escape_taken;
        }
        if self.screen.active && self.page.keeps_escape.get() {
            self.screen.escape_down = Some(Instant::now());
            return false;
        }
        let locked = self.release_pointer_lock();
        let shown = self.screen.active || self.page.fullscreen.take() == Some(true);
        if shown {
            self.set_fullscreen(false);
        }
        self.screen.escape_taken = locked || shown;
        self.screen.escape_taken
    }

    /// The page goes, and what it asked of the window with it.
    /// Leaves the full screen. Returns whether the window has its own size again.
    pub(super) fn windowed(&mut self) -> bool {
        self.page.fullscreen.take();
        self.forget_escape();
        if self.screen.active {
            self.set_fullscreen(false);
        }
        self.screen.settling.is_none()
    }

    pub(super) fn forget_escape(&mut self) {
        self.screen.escape_down = None;
        self.screen.escape_taken = false;
    }
}
