//! An earlier run of the same program that the GPU driver never let go. macOS stops serving a process after two GPU
//! resets, and such a process can stay in an uninterruptible wait for good: `kill -9` does nothing, only a restart of
//! the computer ends it. Each further run that got there left one more, until the desktop froze. So the next run does
//! not begin.
use std::process::Command;
use std::time::Duration;

/// Every process is in one of these states for a moment, at its end or while it reads a disk. Stuck is what is found in
/// all of these looks, 2.75 s from the first to the last.
const LOOKS: u32 = 12;
const PAUSE: Duration = Duration::from_millis(250);
/// `ps` names a process that is ending from the kernel's record, which keeps this many bytes.
const SHORT_NAME: usize = 15;

/// Why the program should not open the GPU now, if there is a reason. Another run that works is only mentioned.
pub fn reason() -> Option<String> {
    let name = std::env::current_exe().ok()?.file_name()?.to_str()?.to_owned();
    let me = std::process::id();
    let Runs { mut stuck, live } = look(&name, me)?;
    if !live.is_empty() {
        eprintln!("[webgpu] {name} already runs (process {}). Both share the GPU, and each gets slower", list(&live));
    }
    for _ in 1..LOOKS {
        if stuck.is_empty() {
            return None;
        }
        std::thread::sleep(PAUSE);
        let now = look(&name, me)?.stuck;
        stuck.retain(|pid| now.contains(pid));
    }
    (!stuck.is_empty()).then(|| format!(
        "an earlier {name} (process {}) hangs in the system and cannot be ended. Starting another one can freeze the \
         desktop. Restart the computer first",
        list(&stuck)
    ))
}

/// Whether the process `pid` is another run of this program, and does not hang.
#[cfg_attr(not(feature = "ray-query"), allow(dead_code))]
pub fn works(pid: u32) -> bool {
    let name = std::env::current_exe().ok().and_then(|path| Some(path.file_name()?.to_str()?.to_owned()));
    name.and_then(|name| look(&name, std::process::id())).is_some_and(|runs| runs.live.contains(&pid))
}

fn list(pids: &[u32]) -> String {
    pids.iter().map(u32::to_string).collect::<Vec<_>>().join(", ")
}

/// Processes of one name
#[derive(Debug, Default, PartialEq, Eq)]
struct Runs {
    /// They wait uninterruptibly (`U`) or are ending (`E`)
    stuck: Vec<u32>,
    live: Vec<u32>,
}

/// Nothing when `ps` cannot be run, as in a sandbox.
fn look(name: &str, me: u32) -> Option<Runs> {
    let out = Command::new("/bin/ps").args(["-axo", "pid=,stat=,comm="]).output().ok()?;
    out.status.success().then(|| runs(&String::from_utf8_lossy(&out.stdout), name, me))
}

/// The other processes called `name`, from lines of `pid stat comm`. A zombie (`Z`) has let go of everything and only
/// waits for its parent.
fn runs(list: &str, name: &str, me: u32) -> Runs {
    let of_line = |line: &str| {
        let (pid, rest) = line.trim_start().split_once(' ')?;
        let (stat, comm) = rest.trim_start().split_once(' ')?;
        let pid = pid.parse().ok().filter(|&pid| pid != me)?;
        let held = stat.starts_with('U') || stat.contains('E');
        (!stat.starts_with('Z') && same(comm.trim(), name)).then_some((pid, held))
    };
    let mut runs = Runs::default();
    for (pid, held) in list.lines().filter_map(of_line) {
        if held { runs.stuck.push(pid) } else { runs.live.push(pid) }
    }
    runs
}

/// `comm` is a path, or the kernel's short name in brackets.
fn same(comm: &str, name: &str) -> bool {
    match comm.strip_prefix('(').and_then(|c| c.strip_suffix(')')) {
        Some(short) => short == name || (short.len() >= SHORT_NAME && name.starts_with(short)),
        None => comm.rsplit('/').next() == Some(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = "\
    1 Ss   /sbin/launchd
  701 S+   /games/out/hybrid/threert-hybrid
  702 U    /games/out/hybrid/threert-hybrid
  703 ?E   (threert-hybrid)
  704 UE+  /other place/threert-hybrid
  705 Z    (threert-hybrid)
  706 U    /usr/libexec/something
  707 R    threert-hybrid
  708 UEs  (threert-hybrid-)
  709 SN   /games/Enemy
99999 U    /games/out/hybrid/threert-hybrid
";

    #[test]
    fn only_a_held_process_of_the_same_name_counts() {
        let of = |name, me| runs(LIST, name, me);
        assert_eq!(of("threert-hybrid", 99999), Runs { stuck: vec![702, 703, 704], live: vec![701, 707] });
        assert_eq!(of("threert-hybrid", 1).stuck, [702, 703, 704, 99999]);
        assert_eq!(of("Enemy", 1), Runs { stuck: vec![], live: vec![709] });
        assert_eq!(of("another", 1), Runs::default());
        assert_eq!(runs("no numbers here\n12\n13 U\n", "threert-hybrid", 1), Runs::default());
    }

    #[test]
    fn a_long_name_is_known_by_its_start() {
        assert_eq!(runs(LIST, "threert-hybrid-preview", 1), Runs { stuck: vec![708], live: vec![] });
        assert!(!same("(threert)", "threert-hybrid"));
        assert!(same("/a b/(c)/game", "game"));
    }
}
