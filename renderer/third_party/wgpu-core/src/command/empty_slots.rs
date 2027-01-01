//! ThreeRT patch (PATCH.md): the slots of a TLAS that hold no instance.
//!
//! A TLAS keeps each instance in its slot, so it has empty ones: those that an instance left, and those at the end that
//! were never used, up to half of a capacity that grows in powers of two. What is built is an instance for every slot.
//! Tens of thousands of points in one place cannot be told apart by the structure: a ray that begins there, as the rays
//! of a light probe on whole coordinates do, tests each. That took 0.6 us a slot on an M4 Max, 50 ms for a frame that
//! needs 0.5. So the slots after the last instance are not built, and each of the others has a place of its own.
//!
//! This file has no types of wgpu: `rustc --edition 2021 --test src/command/empty_slots.rs` builds its tests.

/// The distance between two empty slots, in the units of the scene
const STEP: f32 = 0.03;
/// Keeps them off whole coordinates, where rays like to begin.
const ASIDE: f32 = 0.011;

/// Where slot `k` stands while it is empty: in a grid of 64 x 64 x n points beside `corner`.
pub fn place(corner: [f32; 3], k: usize) -> [f32; 3] {
    let cell = [k & 63, k >> 6 & 63, k >> 12];
    core::array::from_fn(|axis| corner[axis] + cell[axis] as f32 * STEP + ASIDE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn no_two_empty_slots_stand_together() {
        // At the origin and as far away as a large map goes, where f32 has steps of 0.5 mm
        for corner in [[0.0; 3], [8_000.0, -300.0, 4_096.0]] {
            let mut near: HashMap<[i32; 3], u32> = HashMap::new();
            let mut nearest = f32::INFINITY;
            for k in 0..65_536 {
                let at = place(corner, k);
                let cell: [i32; 3] = core::array::from_fn(|i| (at[i] / 0.25).floor() as i32);
                *near.entry(cell).or_default() += 1;
                if k > 0 {
                    let last = place(corner, k - 1);
                    let far = (0..3)
                        .map(|i| (at[i] - last[i]).powi(2))
                        .sum::<f32>()
                        .sqrt();
                    nearest = nearest.min(far);
                }
            }
            assert!(nearest > 0.9 * STEP, "{nearest}");
            // A box of 25 cm holds what fits in it, not all of them.
            assert!(near.values().all(|&n| n <= 9 * 9 * 9), "{corner:?}");
        }
    }

    #[test]
    fn a_ray_from_whole_coordinates_begins_beside_them() {
        for k in 0..65_536 {
            let at = place([0.0; 3], k);
            let off = at.map(|x| (x - x.round()).abs());
            let far = off.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(far > 0.003, "{k}: {at:?}");
        }
    }
}
