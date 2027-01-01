//! What a page asks of its window. A request is only written down here, and done by the event loop, outside JavaScript
//! and WebView callbacks. All of it is there before the page's script runs, which may look for it.
use super::{Cell, Ctx, Rc, Value};
use std::cell::RefCell;

pub struct Rumble {
    pub pad: usize,
    pub strong: f64,
    pub weak: f64,
    pub milliseconds: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DisplayModeRequest {
    Windowed,
    Borderless,
    Exclusive,
}

#[derive(Clone, Default)]
pub struct Requests {
    pub(super) grab: Rc<Cell<Option<bool>>>,
    pub(super) fullscreen: Rc<Cell<Option<bool>>>,
    pub(super) display_mode: Rc<Cell<Option<DisplayModeRequest>>>,
    pub(super) window_size: Rc<Cell<Option<(u32, u32)>>>,
    pub(super) display_info: Rc<RefCell<String>>,
    /// The page has asked for Escape itself (`navigator.keyboard.lock`).
    pub(super) keeps_escape: Rc<Cell<bool>>,
    /// Another page in place of this one.
    pub(super) navigate: Rc<Cell<bool>>,
    pub(super) rumble: Rc<RefCell<Vec<Rumble>>>,
}

impl Requests {
    pub fn install(c: Ctx, sys: Value) -> Self {
        let page = Self::default();
        let on = move |args: &[Value]| args.first().is_some_and(|arg| arg.to_bool(c));
        let grab = page.grab.clone();
        sys.set(c, "setCursorGrab", c.function(move |c, _, args| {
            grab.set(Some(on(args)));
            Ok(c.undefined())
        }));
        let fullscreen = page.fullscreen.clone();
        sys.set(c, "setFullscreen", c.function(move |c, _, args| {
            fullscreen.set(Some(on(args)));
            Ok(c.undefined())
        }));
        let display_mode = page.display_mode.clone();
        sys.set(c, "setDisplayMode", c.function(move |c, _, args| {
            let name = args.first().map(|arg| arg.to_string(c)).unwrap_or_default();
            let parsed = match name.as_str() {
                "windowed" => Some(DisplayModeRequest::Windowed),
                "borderless" => Some(DisplayModeRequest::Borderless),
                "fullscreen" => Some(DisplayModeRequest::Exclusive),
                _ => None,
            };
            if let Some(mode) = parsed {
                display_mode.set(Some(mode));
            }
            Ok(c.undefined())
        }));
        let window_size = page.window_size.clone();
        sys.set(c, "setWindowSize", c.function(move |c, _, args| {
            let w = args.first().map_or(0., |v| v.to_num(c));
            let h = args.get(1).map_or(0., |v| v.to_num(c));
            if w.is_finite() && h.is_finite() && (320.0..=16384.0).contains(&w) && (240.0..=16384.0).contains(&h) {
                window_size.set(Some((w.round() as u32, h.round() as u32)));
            }
            Ok(c.undefined())
        }));
        let display_info = page.display_info.clone();
        sys.set(c, "getDisplayInfo", c.function(move |c, _, _| {
            let info = display_info.borrow();
            Ok(c.str(&info))
        }));
        let navigate = page.navigate.clone();
        sys.set(c, "navigate", c.function(move |c, _, _| {
            navigate.set(true);
            Ok(c.undefined())
        }));
        let keeps_escape = page.keeps_escape.clone();
        sys.set(c, "keepEscape", c.function(move |c, _, args| {
            keeps_escape.set(on(args));
            Ok(c.undefined())
        }));
        let rumble = page.rumble.clone();
        sys.set(c, "rumble", c.function(move |c, _, args| {
            let n = |i: usize| args.get(i).map_or(0., |v| v.to_num(c));
            rumble.borrow_mut().push(Rumble { pad: n(0) as usize, strong: n(1), weak: n(2), milliseconds: n(3) });
            Ok(c.undefined())
        }));
        page
    }
}
