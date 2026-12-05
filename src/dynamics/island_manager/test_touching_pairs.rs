//! The touching pairs read from the contact links of the awake bodies' persistent islands are
//! the ones the pass over every pair finds for those bodies (`stack_substeps::read_touching_pairs`).

use super::stack_substeps::{StackDepthWorkspace, index_awake_bodies, read_touching_pairs};
use crate::dynamics::{RigidBodyBuilder, RigidBodyHandle};
use crate::geometry::ColliderBuilder;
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
/// awake on a kinematic platform: the pairs read from the contact links of the awake bodies'
/// persistent islands are, once each, the touching pairs the pass over every pair finds with an
/// awake body on a side (two awake dynamic bodies, one held by a fixed, kinematic or sleeping
/// body, one an awake kinematic body touches), and the sleeping row's pairs are not among them.
#[test]
fn the_links_of_the_awake_islands_hold_every_pair_the_awake_bodies_take_part_in() {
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

    let awake_id = world.islands.awake_island.unwrap();
    let island_bodies = &world.islands.islands[awake_id].bodies;
    let mut ws = StackDepthWorkspace::default();
    let _ = index_awake_bodies(
        &mut ws,
        island_bodies,
        awake_id as u32,
        &world.bodies,
        world.gravity,
        &(),
    );
    read_touching_pairs(&mut ws, &world.islands.persistent);

    // The pass over every pair: the bodies of each touching pair, as the solver couples them.
    let awake = |h: Option<RigidBodyHandle>| -> Option<(u32, bool)> {
        let rb = world.bodies.get(h?)?;
        if rb.is_sleeping() || rb.ids.active_island_id != awake_id as u32 {
            None
        } else if rb.is_dynamic() {
            Some((rb.ids.active_set_id, false))
        } else if rb.is_dynamic_or_kinematic() {
            Some((rb.ids.active_set_id, true))
        } else {
            None
        }
    };
    let (mut edges, mut held, mut kinematic) = (Vec::new(), Vec::new(), Vec::new());
    let mut touching = 0;
    for pair in world.narrow_phase.contact_pairs() {
        if !pair.has_any_active_contact() {
            continue;
        }
        touching += 1;
        let (h1, h2) = match pair.manifolds().first() {
            Some(m) => (m.data.rigid_body1, m.data.rigid_body2),
            None => (
                world.colliders[pair.collider1].parent(),
                world.colliders[pair.collider2].parent(),
            ),
        };
        match (awake(h1), awake(h2)) {
            (Some((a, false)), Some((b, false))) => edges.push((a.min(b), a.max(b))),
            (Some((s, false)), other) | (other, Some((s, false))) => {
                held.push(s);
                if let Some((k, true)) = other {
                    kinematic.push((k, s));
                }
            }
            _ => {}
        }
    }

    let mut read_edges: Vec<_> = ws
        .touching_pairs()
        .unwrap()
        .iter()
        .map(|&(a, b)| (a.min(b), a.max(b)))
        .collect();
    let mut read_held = ws.held_slots().to_vec();
    let mut read_kinematic = ws.kinematic_pairs().to_vec();
    for v in [&mut edges, &mut read_edges] {
        v.sort_unstable();
    }
    for v in [&mut held, &mut read_held] {
        v.sort_unstable();
    }
    for v in [&mut kinematic, &mut read_kinematic] {
        v.sort_unstable();
    }
    assert_eq!(
        read_edges, edges,
        "the links hold the pairs of two awake bodies"
    );
    assert_eq!(
        read_held, held,
        "the links hold the pairs that hold an awake body up"
    );
    assert_eq!(
        read_kinematic, kinematic,
        "the links hold the pairs of the kinematic platform and what it carries"
    );
    assert!(
        edges.len() > 10 && held.len() > 10 && !kinematic.is_empty(),
        "the awake bodies touch each other, the floor and the platform ({} edges, {} held, {} \
         on the platform)",
        edges.len(),
        held.len(),
        kinematic.len()
    );
    assert!(
        edges.len() + held.len() < touching,
        "the sleeping row holds pairs of its own"
    );
}
