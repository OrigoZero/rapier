//! Simulation spaces: colliders in different spaces never interact, and a query that
//! names a space sees only that space's colliders.

use crate::math::Vector;
use crate::prelude::*;

/// A floor in space `floor_space` and a box dropped onto it from 0.6 m in space
/// `box_space`, stepped for a second.
fn drop_box(floor_space: u32, box_space: u32) -> (PhysicsWorld, RigidBodyHandle) {
    let mut world = PhysicsWorld::new();
    world.insert(
        RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)),
        ColliderBuilder::cuboid(5.0, 0.5, 5.0).space(floor_space),
    );
    let (body, _) = world.insert(
        RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.6, 0.0)),
        ColliderBuilder::cuboid(0.5, 0.5, 0.5).space(box_space),
    );
    for _ in 0..60 {
        world.step();
    }
    (world, body)
}

#[test]
fn a_box_rests_on_a_floor_of_its_own_space() {
    let (world, body) = drop_box(3, 3);
    let y = world.bodies[body].translation().y;
    assert!((y - 0.5).abs() < 0.02, "the box rests on the floor: y = {y}");
    assert_eq!(world.narrow_phase.contact_pairs().count(), 1);
}

#[test]
fn a_box_falls_through_a_floor_of_another_space() {
    let (world, body) = drop_box(0, 7);
    let y = world.bodies[body].translation().y;
    assert!(y < -3.0, "the box falls through a floor it does not share a space with: y = {y}");
    assert_eq!(world.narrow_phase.contact_pairs().count(), 0, "no pair forms across spaces");
}

#[test]
fn a_collider_moved_into_another_space_leaves_its_pairs() {
    let (mut world, body) = drop_box(2, 2);
    assert_eq!(world.narrow_phase.contact_pairs().count(), 1);
    let collider = world.bodies[body].colliders()[0];
    world.colliders[collider].set_space(5);
    assert_eq!(world.colliders[collider].space(), 5);
    for _ in 0..60 {
        world.step();
    }
    assert_eq!(world.narrow_phase.contact_pairs().filter(|p| p.has_any_active_contact()).count(), 0);
    assert!(world.bodies[body].translation().y < -3.0, "the box leaves the floor of its former space");
}

#[test]
fn a_query_naming_a_space_sees_only_its_colliders() {
    let mut world = PhysicsWorld::new();
    let near = world.insert_collider(
        ColliderBuilder::cuboid(1.0, 1.0, 1.0).translation(Vector::new(0.0, 0.0, 3.0)).space(1),
        None,
    );
    let far = world.insert_collider(
        ColliderBuilder::cuboid(1.0, 1.0, 1.0).translation(Vector::new(0.0, 0.0, 6.0)).space(4),
        None,
    );
    world.step();
    let ray = Ray::new(Vector::ZERO, Vector::Z);
    assert_eq!(world.cast_ray(&ray, 100.0, true, QueryFilter::default()).map(|h| h.0), Some(near));
    assert_eq!(world.cast_ray(&ray, 100.0, true, QueryFilter::default().space(1)).map(|h| h.0), Some(near));
    assert_eq!(world.cast_ray(&ray, 100.0, true, QueryFilter::default().space(4)).map(|h| h.0), Some(far));
    assert_eq!(world.cast_ray(&ray, 100.0, true, QueryFilter::default().space(9)), None);
}
