//! What a run leaves behind when its rays take the computer down.
//!
//! A shader can hang the GPU of a Mac so that the whole computer stops, and then no code of the program runs any more.
//! Started again, the program would do the same again. So a file is on the disk before the first rays are submitted, and
//! it goes once [`FRAMES`] frames with rays are known to have ended well, or with an orderly end of the program. A run
//! that finds it starts without rays, says so once, and leaves it to the program what comes next ([`crash`], [`forget`]).
//!
//! Most runs that end this way were killed by someone, or failed at something else. So the first time only the next run is
//! without rays, and the one after it tries again. When that one does not end well either, they stay off.
//!
//! A shader that is used for the first time puts the file back: a game can go on for minutes before a new material brings
//! one that hangs.
//!
//! The file speaks for one program, GPU and system. An update of any of them may have cured it, so it counts no more.
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Frames with rays, in a row and without a failure, after which a shader is trusted. The first 30 go one by one.
pub const FRAMES: u32 = 60;
/// After so many runs in a row that did not end well, rays stay off.
const MISSES: u32 = 2;
const NAME: &str = "rays-unfinished.txt";

/// What the file is about. Compared as text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub program: String,
    pub gpu: String,
    pub system: String,
}

impl Identity {
    /// `misses`: how many runs in a row did not end well before this was written. `pid`: the one that traces rays now, or 0.
    fn text(&self, misses: u32, pid: u32) -> String {
        let line = |s: &str| s.replace(['\n', '\r'], " ");
        format!(
            "Written when rays are traced. The file goes when they are known to work.\n\
             program={}\ngpu={}\nsystem={}\nmisses={misses}\nprocess={pid}\n",
            line(&self.program),
            line(&self.gpu),
            line(&self.system),
        )
    }

    /// The two numbers in `text`, if it is about the same as `self`
    fn wrote(&self, text: &str) -> Option<(u32, u32)> {
        let number = |name: &str| text.lines().find_map(|line| line.strip_prefix(name))?.parse().ok();
        let (misses, pid) = (number("misses=")?, number("process=")?);
        (text == self.text(misses, pid)).then_some((misses, pid))
    }
}

struct Mark {
    file: PathBuf,
    identity: Identity,
    /// The file is this run's.
    armed: bool,
    /// So many runs in a row that traced rays did not end well.
    misses: u32,
    /// Good frames since the file was written, or since a shader was new
    frames: u32,
    /// This run traced rays.
    used: bool,
    /// Rays ended for good. The file stays.
    failed: bool,
    /// An earlier run left the file.
    crash: Option<String>,
}

impl Mark {
    /// `runs` tells whether a process of this program is at work.
    fn open(folder: &Path, identity: Identity, runs: impl Fn(u32) -> bool) -> Self {
        let file = folder.join(NAME);
        let left = fs::read_to_string(&file).ok().and_then(|text| identity.wrote(&text));
        let (misses, pid) = left.unwrap_or_default();
        let mut mark = Self { file, identity, armed: false, misses, frames: 0, used: false, failed: false, crash: None };
        let missed = pid != 0 && !runs(pid);
        if missed {
            mark.misses = misses.saturating_add(1);
            // (If this fails, the next run finds what this one did, and has no rays either.)
            if let Err(e) = mark.write(0) {
                eprintln!("[rays] cannot write {}: {e}", mark.file.display());
            }
        }
        if missed || mark.misses >= MISSES {
            let Identity { gpu, system, .. } = &mark.identity;
            let (times, next) = if mark.misses < MISSES {
                ("the last time".to_owned(), "The next start tries it again")
            } else {
                (format!("{} times in a row", mark.misses), "It stays off until the program, the GPU or the system is another")
            };
            mark.crash = Some(format!("ray tracing did not end well {times}, on {gpu} with {system}. {next}"));
        }
        mark
    }

    /// Returns with the file on the disk.
    fn write(&self, pid: u32) -> std::io::Result<()> {
        let folder = self.file.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(folder)?;
        let mut file = File::create(&self.file)?;
        file.write_all(self.identity.text(self.misses, pid).as_bytes())?;
        // On macOS this is F_FULLFSYNC: past the cache of the disk, too.
        file.sync_all()?;
        File::open(folder)?.sync_all()
    }

    /// Rays through something new are about to be submitted. Returns with the file on the disk.
    fn arm(&mut self) -> std::io::Result<()> {
        self.frames = 0;
        // (With a crash, no rays are traced, and the file is the earlier run's.)
        if self.armed || self.crash.is_some() {
            return Ok(());
        }
        // (Also when it fails: once per run is enough to say so.)
        (self.armed, self.used) = (true, true);
        self.write(std::process::id())
    }

    fn erase(&mut self) {
        (self.armed, self.misses) = (false, 0);
        match fs::remove_file(&self.file) {
            Err(e) if e.kind() != ErrorKind::NotFound => eprintln!("[rays] cannot remove {}: {e}", self.file.display()),
            _ => {}
        }
    }

    fn due(&self) -> bool {
        self.armed && !self.failed && self.frames >= FRAMES
    }

    fn leave(&mut self) {
        if !self.armed || self.failed {
            return;
        }
        // (After a miss a short run proves nothing: it neither counts as one nor makes up for one.)
        if self.misses == 0 || self.write(0).is_err() {
            self.erase();
        }
    }

    fn forget(&mut self) {
        if self.crash.take().is_some() {
            self.erase();
        }
    }
}

static MARK: Mutex<Option<Mark>> = Mutex::new(None);

fn mark() -> MutexGuard<'static, Option<Mark>> {
    MARK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keeps the file in `folder`. Called once, before the program draws. `code` is everything of it that an update can
/// change. `THREERT_RAYS_MARK=off` does without, `=on` has it in a build for tests as well: whoever ends such a run may
/// kill it.
pub fn keep(folder: &Path, code: &[&[u8]]) {
    let wanted = match std::env::var("THREERT_RAYS_MARK").as_deref() {
        Ok("off") => false,
        Ok("on") => true,
        _ => !cfg!(feature = "gpu-fault-test"),
    };
    if !super::WATCHED || !wanted {
        return;
    }
    let identity = Identity {
        program: format!("{:016x}", code.iter().fold(0, |sum, part| digest(sum, part))),
        gpu: crate::adapter().get_info().name,
        system: system().unwrap_or_default(),
    };
    // Two runs at once happen on a Mac. `stuck` asks for them there, and is not built for other systems.
    #[cfg(target_os = "macos")]
    let runs = crate::stuck::works;
    #[cfg(not(target_os = "macos"))]
    let runs = |_| false;
    let found = Mark::open(folder, identity, runs);
    if let Some(crash) = &found.crash {
        eprintln!(
            "[rays] {crash}. The program draws without rays now. It may allow them at once (device.forgetRayCrash), and the \
             next start has them after removing {}",
            found.file.display()
        );
    }
    *mark() = Some(found);
}

/// Why rays are off since the start, if they are
pub fn crash() -> Option<String> {
    mark().as_ref()?.crash.clone()
}

/// The program wants to try it again.
pub fn forget() {
    if let Some(mark) = mark().as_mut() {
        mark.forget();
    }
}

/// Whether this run traced rays
pub(super) fn used() -> bool {
    mark().as_ref().is_some_and(|mark| mark.used)
}

/// Before rays through anything new are submitted
pub(crate) fn arm() {
    if let Some(mark) = mark().as_mut() {
        if let Err(e) = mark.arm() {
            eprintln!("[rays] cannot write {}: {e}. A crash would go unnoticed by the next run", mark.file.display());
        }
    }
}

/// A frame with rays was recorded.
pub(super) fn traced() {
    if let Some(mark) = mark().as_mut() {
        mark.frames += 1;
    }
}

/// Enough frames were recorded. Once they are known to have ended well, [`trust`] is to be called.
pub(super) fn due() -> bool {
    mark().as_ref().is_some_and(Mark::due)
}

pub(super) fn trust() {
    if let Some(mark) = mark().as_mut() {
        mark.erase();
    }
}

/// The GPU did not take it. `for_good`: this run traces no more, and the next one shall not begin with it.
pub(super) fn failed(for_good: bool) {
    if used() {
        arm();
        if let Some(mark) = mark().as_mut() {
            mark.failed |= for_good;
        }
    }
}

/// The program ends in order.
pub(super) fn leave() {
    if let Some(mark) = mark().as_mut() {
        mark.leave();
    }
}

/// Not for secrets: tells one version of a file from another, 8 bytes at a time (a game has 30 MB of them).
fn digest(start: u64, bytes: &[u8]) -> u64 {
    let step = |sum: u64, word: u64| (sum ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    let mut words = bytes.chunks_exact(8);
    let sum = words.by_ref().fold(step(start, bytes.len() as u64), |sum, word| {
        step(sum, u64::from_le_bytes(word.try_into().unwrap()))
    });
    words.remainder().iter().fold(sum, |sum, &byte| step(sum, byte.into()))
}

/// The build of macOS: drivers come with it.
fn system() -> Option<String> {
    let list = fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").ok()?;
    let value = |key: &str| {
        let (_, rest) = list.split_once(&format!("<key>{key}</key>"))?;
        Some(rest.split_once("<string>")?.1.split_once("</string>")?.0.to_owned())
    };
    Some(format!("macOS {} ({})", value("ProductVersion")?, value("ProductBuildVersion")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("threert-mark-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }

        fn open(&self, program: &str) -> Mark {
            self.open_beside(program, false)
        }

        fn open_beside(&self, program: &str, runs: bool) -> Mark {
            let identity = Identity { program: program.into(), gpu: "GPU\n1".into(), system: "26".into() };
            Mark::open(&self.0, identity, |_| runs)
        }

        fn has(&self) -> bool {
            self.0.join(NAME).exists()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn after_a_run_that_never_ends_the_next_one_is_without_rays() {
        let folder = Folder::new("hang");
        let mut run = folder.open("a");
        assert_eq!((run.crash.clone(), folder.has()), (None, false));
        run.arm().unwrap();
        assert!(folder.has());
        drop(run); // The computer stops here.
        let mut next = folder.open("a");
        assert!(next.crash.as_ref().unwrap().contains("the last time") && folder.has());
        next.arm().unwrap();
        next.leave();
        // Then they are tried again, and work.
        let mut again = folder.open("a");
        assert!(again.crash.is_none());
        again.arm().unwrap();
        again.erase();
        assert!(!folder.has());
        // So the count begins anew.
        folder.open("a").arm().unwrap();
        assert!(folder.open("a").crash.is_some() && folder.open("a").crash.is_none());
    }

    #[test]
    fn after_two_in_a_row_they_stay_off() {
        let folder = Folder::new("twice");
        folder.open("a").arm().unwrap();
        assert!(folder.open("a").crash.is_some());
        folder.open("a").arm().unwrap();
        for _ in 0..3 {
            assert!(folder.open("a").crash.unwrap().contains("2 times in a row"));
        }
        // An update tries again, and so does a program that is told to.
        assert!(folder.open("b").crash.is_none());
        let mut told = folder.open("a");
        told.forget();
        assert!(!folder.has() && told.crash.is_none());
        told.arm().unwrap();
        drop(told);
        assert!(folder.open("a").crash.unwrap().contains("the last time"));
    }

    #[test]
    fn a_short_run_does_not_make_up_for_a_miss() {
        let folder = Folder::new("short");
        folder.open("a").arm().unwrap();
        assert!(folder.open("a").crash.is_some());
        let mut short = folder.open("a");
        short.arm().unwrap();
        short.leave();
        let mut next = folder.open("a");
        assert!(next.crash.is_none());
        next.arm().unwrap();
        drop(next);
        assert!(folder.open("a").crash.unwrap().contains("2 times"));
    }

    #[test]
    fn an_update_tries_again() {
        let folder = Folder::new("update");
        folder.open("a").arm().unwrap();
        let mut updated = folder.open("b");
        assert!(updated.crash.is_none());
        updated.arm().unwrap();
        assert!(folder.open("b").crash.is_some());
        assert!(folder.open("a").crash.is_none());
    }

    #[test]
    fn a_second_window_of_a_running_game_has_rays() {
        let folder = Folder::new("two");
        folder.open("a").arm().unwrap();
        assert!(folder.open_beside("a", true).crash.is_none());
    }

    #[test]
    fn good_frames_or_an_orderly_end_remove_it() {
        let folder = Folder::new("good");
        let mut run = folder.open("a");
        run.arm().unwrap();
        run.frames = FRAMES - 1;
        assert!(!run.due());
        run.frames = FRAMES;
        assert!(run.due());
        run.erase();
        assert!(!folder.has() && !run.due());
        // A new shader, minutes later
        run.arm().unwrap();
        assert!(folder.has() && !run.due());
        run.leave();
        assert!(!folder.has());
    }

    #[test]
    fn a_new_shader_starts_the_count_again() {
        let folder = Folder::new("count");
        let mut run = folder.open("a");
        run.arm().unwrap();
        run.frames = FRAMES - 1;
        run.arm().unwrap();
        run.frames += 1;
        assert!(!run.due() && folder.has());
    }

    #[test]
    fn rays_that_ended_for_good_leave_it() {
        let folder = Folder::new("failed");
        let mut run = folder.open("a");
        run.arm().unwrap();
        run.failed = true;
        run.frames = FRAMES;
        assert!(!run.due());
        run.leave();
        assert!(folder.open("a").crash.is_some());
    }

    #[test]
    fn a_run_without_rays_leaves_the_file_of_an_earlier_one() {
        let folder = Folder::new("kept");
        folder.open("a").arm().unwrap();
        let mut next = folder.open("a");
        next.arm().unwrap();
        next.leave();
        assert!(folder.has() && !next.used);
    }

    #[test]
    fn a_file_that_says_nothing_is_no_crash() {
        let folder = Folder::new("noise");
        fs::create_dir_all(&folder.0).unwrap();
        for text in ["", "process=1", "process=x\n"] {
            fs::write(folder.0.join(NAME), text).unwrap();
            assert!(folder.open("a").crash.is_none());
        }
    }

    #[test]
    fn a_digest_sees_every_byte() {
        let bytes: Vec<u8> = (0..29).collect();
        let whole = digest(0, &bytes);
        for i in 0..bytes.len() {
            let mut other = bytes.clone();
            other[i] ^= 1;
            assert_ne!(digest(0, &other), whole, "{i}");
        }
        assert_ne!(digest(0, &bytes[..28]), whole);
    }
}
