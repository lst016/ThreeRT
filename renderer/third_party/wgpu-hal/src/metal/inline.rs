//! Leaves no function call in a shader that traces rays.
//!
//! naga writes a function without saying whether it is to be inlined, and Metal's compiler decides. It inlines nearly
//! everything, until a function has too many callers for its size. On an M4 Max (macOS 26) such a call, made in the loop
//! of a path tracer, hung the GPU, and with it the whole computer, although the shader is correct: the same MSL runs
//! when one attribute inlines the function, and a variant that runs hangs when one attribute forbids it. What exactly
//! fails is not known, so no call is left at all. It costs about 6 % more instructions and 8 % more time to compile.
//!
//! With the cargo feature `fault-injection`, `THREERT_MSL` replaces this, to compare. It is a list, separated by commas:
//!
//! - `plain`: the source as naga writes it;
//! - `inline` or `inline:name`: every function is inlined, or this one;
//! - `noinline:name`: this one stays a call.

use std::string::String;

const INLINE: &str = "inline __attribute__((always_inline)) ";

/// naga writes this type into every shader with a ray query, and into no other.
fn traces_rays(source: &str) -> bool {
    source.contains("intersection_query")
}

/// The name of the function whose definition starts with `line`: naga puts the return type and the name at its
/// beginning, `metal::float3 name(`. Entry points begin with an attribute or their kind, and are no such functions.
fn defined(line: &str) -> Option<&str> {
    if !line.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        return None;
    }
    let (result, name) = line.split_once('(')?.0.rsplit_once(' ')?;
    let other = [
        "constant",
        "constexpr",
        "fragment",
        "kernel",
        "struct",
        "typedef",
        "using",
        "vertex",
    ];
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let is = !name.is_empty()
        && name.chars().all(word)
        && !result.contains('=')
        && !other.contains(&result.split(' ').next()?);
    is.then_some(name)
}

/// Puts what `attribute` says before each definition.
fn mark(source: &str, attribute: impl Fn(&str) -> Option<&'static str>) -> String {
    let mut out = String::with_capacity(source.len() + source.len() / 32);
    for line in source.split_inclusive('\n') {
        out.push_str(defined(line).and_then(&attribute).unwrap_or_default());
        out.push_str(line);
    }
    out
}

/// The MSL to compile for what naga wrote
#[cfg_attr(not(feature = "fault-injection"), allow(unused_variables))]
pub fn calls(source: String, entry: &str) -> String {
    if !traces_rays(&source) {
        return source;
    }
    #[cfg(feature = "fault-injection")]
    if let Some(marks) = test::marks() {
        return test::apply(&source, marks, entry);
    }
    mark(&source, |_| Some(INLINE))
}

#[cfg(feature = "fault-injection")]
mod test {
    use super::{mark, INLINE};
    use std::{cell::Cell, string::String, sync::OnceLock, vec::Vec};

    const NOINLINE: &str = "__attribute__((noinline)) ";

    /// The attribute, and the function it is for (none: all)
    pub type Mark = (&'static str, Option<String>);

    pub fn parse(text: &str) -> Vec<Mark> {
        let items = text
            .split(',')
            .map(str::trim)
            .filter(|item| !matches!(*item, "" | "plain"));
        items
            .filter_map(|item| match item.split_once(':') {
                None if item == "inline" => Some((INLINE, None)),
                Some(("inline", name)) => Some((INLINE, Some(name.into()))),
                Some(("noinline", name)) => Some((NOINLINE, Some(name.into()))),
                _ => {
                    std::eprintln!("[threert] THREERT_MSL: '{item}' is unknown and does nothing");
                    None
                }
            })
            .collect()
    }

    pub fn marks() -> Option<&'static [Mark]> {
        static MARKS: OnceLock<Option<Vec<Mark>>> = OnceLock::new();
        let of_text = || {
            std::env::var("THREERT_MSL")
                .ok()
                .filter(|t| !t.is_empty())
                .map(|t| parse(&t))
        };
        MARKS.get_or_init(of_text).as_deref()
    }

    pub fn apply(source: &str, marks: &[Mark], entry: &str) -> String {
        let count = Cell::new(0);
        let out = mark(source, |name| {
            // (Of two marks for one function the last counts.)
            let fits = |mark: &&Mark| mark.1.as_deref().is_none_or(|only| only == name);
            let found = marks.iter().rev().find(fits)?.0;
            count.set(count.get() + 1);
            Some(found)
        });
        std::eprintln!(
            "[msl] {entry}: THREERT_MSL marked {} functions",
            count.get()
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// Every form in which naga 31 writes a definition, and what looks like one
    const SOURCE: &str = "\
// language: metal4.0
#include <metal_stdlib>
using metal::uint;
struct Hit {
    metal::float3 p;
};
typedef metal::uint4 type_8[1];
constant metal::float2 half_ = metal::float2(0.5, 0.5);
constant uint many = max(1u, 2u);
RayIntersection ray_query_get_intersection_true(metal::raytracing::intersection_query<metal::raytracing::instancing> q
) {
    return RayIntersection {};
}
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}
template <typename A>
_atomic_result naga_atomic_compare_exchange_weak_explicit(
    device A *atomic_ptr,
    uint cmp
) {
}
metal::float3 one(
    int a
    , uint b
) {
    metal::float3 x = two(
        a);
    if (a > 0) {
        return x;
    }
}
void two(
) {
}
struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  metal::uint3 id [[thread_position_in_grid]]
) {
}
kernel void other(
) {
}
vertex main_Output vs(
) {
}
fragment main_Output fs(
) {
}
";
    const FUNCTIONS: [&str; 5] = [
        "ray_query_get_intersection_true",
        "naga_div",
        "naga_atomic_compare_exchange_weak_explicit",
        "one",
        "two",
    ];

    #[test]
    fn every_function_of_a_shader_with_rays_is_inlined() {
        assert_eq!(
            SOURCE.lines().filter_map(defined).collect::<Vec<_>>(),
            FUNCTIONS
        );
        let out = mark(SOURCE, |_| Some(INLINE));
        assert_eq!(out.replace(INLINE, ""), SOURCE, "nothing else changes");
        assert_eq!(out.matches(INLINE).count(), FUNCTIONS.len());
        assert!(out.contains(
            "template <typename A>\ninline __attribute__((always_inline)) _atomic_result naga_"
        ));
        for name in FUNCTIONS {
            let line = out
                .lines()
                .find(|line| !line.starts_with(' ') && line.contains(&std::format!(" {name}(")))
                .unwrap();
            assert!(line.starts_with(INLINE), "{line}");
        }
    }

    #[test]
    fn a_shader_without_rays_stays_as_it_is() {
        let plain = SOURCE.replace("intersection_query", "something");
        assert_eq!(calls(plain.clone(), "main"), plain);
        assert_ne!(calls(SOURCE.into(), "main"), SOURCE);
    }

    #[cfg(feature = "fault-injection")]
    #[test]
    fn a_test_can_choose() {
        let of = |text| test::apply(SOURCE, &test::parse(text), "main");
        assert_eq!(of("plain"), SOURCE);
        assert_eq!(of("outline, ,"), SOURCE);
        assert_eq!(of("inline"), mark(SOURCE, |_| Some(INLINE)));
        assert!(of("noinline:two").contains("\n__attribute__((noinline)) void two("));
        assert_eq!(
            of("noinline:two").len(),
            SOURCE.len() + "__attribute__((noinline)) ".len()
        );
    }
}
