//! The direction two colliders made at one point part along.
//!
//! Two colliders whose origins coincide overlap with no direction between them: every
//! separating axis ties, and a contact query settles the tie on the same axis for every
//! such pair. A heap of bodies made at one point then parts along that one axis alone,
//! into a line as long as the heap is many, each body pushed along by every body
//! behind it. [`parting_pose`] gives each coincident pair a direction of its own: the
//! one the two move through each other along, when they move, so a body that reaches
//! another's middle goes on out the way it was going; otherwise one taken from the
//! pair's two collider indices (the same direction from either side, reversed), so a
//! heap made at rest parts in every direction at once.

use crate::geometry::ColliderHandle;
use crate::math::{Pose, Real, Vector};

/// How far apart two collider origins may lie, as a share of the smaller collider's
/// bounding radius, and still count as one point.
const COINCIDENT_SHARE: Real = 1.0e-5;

/// The relative speed, in length units a second, above which a coincident pair parts
/// along its relative motion rather than along the direction its indices give.
const MOVING_SPEED: Real = 1.0e-3;

/// How far a coincident pair's second collider is stood off along the pair's direction
/// for the contact query, as a share of the smaller collider's bounding radius: far
/// enough that the query's axes no longer tie, near enough that the contact points it
/// finds lie where they lie with no offset at all.
const STAND_OFF_SHARE: Real = 1.0e-3;

/// The pose of collider 2 relative to collider 1 that the contact query between them
/// reads. `pos12` itself, unless the two origins coincide: then `pos12` with collider 2
/// stood off along the pair's direction, expressed in collider 1's frame. The direction
/// is that of `relative_velocity` (collider 2's world velocity less collider 1's) when
/// the two move apart faster than [`MOVING_SPEED`], and [`pair_direction`] otherwise.
pub(super) fn parting_pose(
    pos12: &Pose,
    rotation1: &crate::math::Rotation,
    handle1: ColliderHandle,
    handle2: ColliderHandle,
    relative_velocity: impl FnOnce() -> Vector,
    radius1: impl FnOnce() -> Real,
    radius2: impl FnOnce() -> Real,
) -> Pose {
    // Two origins a body length apart are the common case: they are told from one point
    // without reading either shape's radius.
    if pos12.translation.length_squared() > Real::EPSILON {
        return *pos12;
    }
    let radius = radius1().min(radius2());
    let apart = pos12.translation.length();
    if !(radius > 0.0) || apart > radius * COINCIDENT_SHARE {
        return *pos12;
    }
    let velocity = relative_velocity();
    let speed = velocity.length();
    let direction = if speed > MOVING_SPEED {
        velocity / speed
    } else {
        pair_direction(handle1, handle2)
    };
    let world = direction * (radius * STAND_OFF_SHARE);
    let mut stood_off = *pos12;
    stood_off.translation += rotation1.inverse() * world;
    stood_off
}

/// The unit direction from collider 1 to collider 2 of a pair whose origins coincide: a
/// value of the two collider indices alone, reversed when the two are given the other
/// way round.
pub(super) fn pair_direction(handle1: ColliderHandle, handle2: ColliderHandle) -> Vector {
    let index1 = handle1.into_raw_parts().0;
    let index2 = handle2.into_raw_parts().0;
    let mut x = (u64::from(index1.min(index2)) << 32) | u64::from(index1.max(index2));
    let mut next = || {
        // splitmix64.
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // The top 24 bits as a value in [-1, 1).
        ((z >> 40) as Real) / ((1u64 << 23) as Real) - 1.0
    };
    let direction = loop {
        #[cfg(feature = "dim3")]
        let candidate = Vector::new(next(), next(), next());
        #[cfg(feature = "dim2")]
        let candidate = Vector::new(next(), next());
        // Inside the unit ball and away from its center: uniform over directions.
        let length_squared = candidate.length_squared();
        if length_squared > 1.0e-4 && length_squared <= 1.0 {
            break candidate / length_squared.sqrt();
        }
    };
    if index1 <= index2 {
        direction
    } else {
        -direction
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::alloc_prelude::*;

    fn handle(index: u32) -> ColliderHandle {
        ColliderHandle::from_raw_parts(index, 0)
    }

    #[test]
    fn a_pair_parts_along_one_direction_reversed_from_its_other_side() {
        for (a, b) in [(0, 1), (3, 17), (200, 5), (7, 7_000)] {
            let forward = pair_direction(handle(a), handle(b));
            let back = pair_direction(handle(b), handle(a));
            assert!((forward.length() - 1.0).abs() < 1.0e-5);
            assert_eq!(forward, -back);
        }
    }

    #[test]
    fn pairs_of_one_collider_part_along_directions_spread_over_every_axis() {
        let directions: Vec<Vector> = (1..300)
            .map(|i| pair_direction(handle(0), handle(i)))
            .collect();
        let mean = directions.iter().copied().sum::<Vector>() / directions.len() as Real;
        assert!(
            mean.length() < 0.15,
            "the directions lean one way: {mean:?}"
        );
        #[cfg(feature = "dim3")]
        for axis in 0..3 {
            let along = directions.iter().filter(|d| d[axis].abs() > 0.5).count();
            assert!(
                along > 30,
                "only {along} of 299 directions lie along axis {axis}"
            );
        }
    }

    #[test]
    fn origins_apart_keep_their_pose() {
        let pos12 = Pose::from_translation(Vector::splat(0.01));
        let rotation = crate::math::Rotation::IDENTITY;
        let pose = parting_pose(
            &pos12,
            &rotation,
            handle(0),
            handle(1),
            || Vector::ZERO,
            || 0.04,
            || 0.04,
        );
        assert_eq!(pose, pos12);
    }

    #[test]
    fn coincident_origins_at_rest_stand_off_along_the_pair_direction() {
        let pos12 = Pose::IDENTITY;
        let rotation = crate::math::Rotation::IDENTITY;
        let pose = parting_pose(
            &pos12,
            &rotation,
            handle(4),
            handle(9),
            || Vector::ZERO,
            || 0.04,
            || 0.5,
        );
        let expected = pair_direction(handle(4), handle(9)) * (0.04 * STAND_OFF_SHARE);
        assert!((pose.translation - expected).length() < 1.0e-9);
    }

    #[test]
    fn coincident_origins_moving_through_each_other_stand_off_along_their_motion() {
        let pos12 = Pose::IDENTITY;
        let rotation = crate::math::Rotation::IDENTITY;
        let mut velocity = Vector::ZERO;
        velocity[0] = 60.0;
        let pose = parting_pose(
            &pos12,
            &rotation,
            handle(4),
            handle(9),
            || velocity,
            || 0.1,
            || 0.05,
        );
        let expected = velocity / 60.0 * (0.05 * STAND_OFF_SHARE);
        assert!((pose.translation - expected).length() < 1.0e-9);
    }
}
