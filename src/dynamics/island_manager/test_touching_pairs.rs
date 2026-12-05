//! The touching pairs read through the edges of the awake bodies' colliders are the ones the pass
//! over every pair finds for those bodies (`substep_groups::touching_pairs_by_edges`).

use super::substep_groups::touching_pairs_by_edges;
use crate::dynamics::{RigidBodyBuilder, RigidBodyHandle};
use crate::geometry::{ColliderBuilder, ColliderHandle};
use crate::math::{Real, Vector};
use crate::pipeline::PhysicsWorld;
use alloc::vec::Vec;

#[cfg(feature = "dim2")]
fn cuboid(hx: Real, hy: Real) -> ColliderBuilder {
    ColliderBuilder::cuboid(hx, hy)
}
#[cfg(feature = "dim3")]
fn cuboid(hx: Real, hy: Real) -> ColliderBuilder {
    ColliderBuilder::cuboid(hx, hy, hx)
}

/// A row of `count` boxes 0.25 wide resting side by side on whatever stands under `y`, from `x`.
fn row(
    world: &mut PhysicsWorld,
    x: Real,
    y: Real,
    count: usize,
    can_sleep: bool,
) -> Vec<RigidBodyHandle> {
    (0..count)
        .map(|i| {
            world
                .insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::X * (x + 0.25 * i as Real) + Vector::Y * (y + 0.125))
                        .can_sleep(can_sleep),
                    cuboid(0.125, 0.125),
                )
                .0
        })
        .collect()
}

/// A floor holding a row of boxes that falls asleep, a row kept awake beside it and a stack kept
/// awake on a kinematic platform: the pairs read through the edges of the awake bodies' colliders
/// are, once each, the touching pairs the pass over every pair finds with an awake body on a side,
/// and the sleeping row's pairs are not among them.
#[test]
fn the_edges_of_the_awake_bodies_hold_every_pair_they_take_part_in() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::Y * -9.81;
    let _ = world.insert(
        RigidBodyBuilder::fixed().translation(Vector::Y * -0.5),
        cuboid(30.0, 0.5),
    );
    let _ = world.insert(
        RigidBodyBuilder::kinematic_position_based()
            .translation(Vector::X * 20.0 + Vector::Y * 0.5),
        cuboid(2.0, 0.5),
    );
    let sleeping = row(&mut world, -10.0, 0.0, 12, true);
    let _ = row(&mut world, 0.0, 0.0, 12, false);
    let _ = row(&mut world, 19.0, 1.0, 8, false);
    let _ = row(&mut world, 19.0, 1.25, 8, false);
    for _ in 0..600 {
        world.step();
        if sleeping.iter().all(|&b| world.bodies[b].is_sleeping()) {
            break;
        }
    }
    assert!(
        sleeping.iter().all(|&b| world.bodies[b].is_sleeping()),
        "the row left to rest falls asleep"
    );

    let island_bodies = &world.islands.islands[world.islands.awake_island.unwrap()].bodies;
    let read = |collider: ColliderHandle| {
        world.colliders[collider]
            .parent()
            .is_some_and(|parent| island_bodies.contains(&parent))
    };
    let key = |c1: ColliderHandle, c2: ColliderHandle| {
        let (a, b) = (c1.into_raw_parts(), c2.into_raw_parts());
        if a <= b { (a, b) } else { (b, a) }
    };

    let mut by_edges = Vec::new();
    touching_pairs_by_edges(
        island_bodies,
        &world.bodies,
        &world.colliders,
        &world.narrow_phase,
        |pair| by_edges.push(key(pair.collider1, pair.collider2)),
    );
    let mut whole = Vec::new();
    let mut touching = 0;
    for pair in world.narrow_phase.contact_pairs() {
        if pair.has_any_active_contact() {
            touching += 1;
            if read(pair.collider1) || read(pair.collider2) {
                whole.push(key(pair.collider1, pair.collider2));
            }
        }
    }
    by_edges.sort_unstable();
    whole.sort_unstable();
    assert_eq!(
        by_edges, whole,
        "the edges of the awake bodies hold the pairs they take part in"
    );
    let mut once = by_edges.clone();
    once.dedup();
    assert_eq!(once.len(), by_edges.len(), "each pair is passed on once");
    assert!(
        whole.len() > 30 && touching > whole.len(),
        "the awake bodies touch each other, the floor and the platform, and the sleeping row \
         holds pairs of its own ({} of {touching})",
        whole.len()
    );
}
