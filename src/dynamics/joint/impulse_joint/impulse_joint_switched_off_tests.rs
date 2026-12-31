//! Regression tests for joints on switched-off bodies.
//!
//! A joint holds nothing while either of its bodies is switched off, however the two came to
//! meet: the body switched off under the joint, the joint made onto a body already off, or one
//! of two bodies switched back on before the other.

use crate::prelude::*;

/// A world without gravity holding a fixed body and two dynamic ones, stepped once, with three
/// more that keep most of its bodies awake whichever of the two is off, so a step looks at
/// every joint rather than at those of the awake bodies alone.
fn world() -> (PhysicsWorld, [RigidBodyHandle; 3]) {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    let mut ball = |body: RigidBodyBuilder, x: Real| {
        let body = body.translation(Vector::X * x).can_sleep(false);
        world.insert(body, ColliderBuilder::ball(0.1)).0
    };
    let handles = [
        ball(RigidBodyBuilder::fixed(), 0.0),
        ball(RigidBodyBuilder::dynamic(), 1.0),
        ball(RigidBodyBuilder::dynamic(), 2.0),
    ];
    for x in 3..6 {
        ball(RigidBodyBuilder::dynamic(), x as Real);
    }
    world.step();
    (world, handles)
}

/// A joint of no slack that pulls its second body onto its first.
fn weld() -> GenericJoint {
    FixedJointBuilder::new()
        .contacts_enabled(false)
        .build()
        .into()
}

fn switch(world: &mut PhysicsWorld, body: RigidBodyHandle, on: bool) {
    world.bodies[body].set_enabled(on);
}

fn stands_at(world: &PhysicsWorld, body: RigidBodyHandle) -> Real {
    world.bodies[body].translation().x
}

#[test]
fn a_joint_made_onto_a_switched_off_body_waits_for_it() {
    let (mut world, [fixed, a, _]) = world();
    switch(&mut world, a, false);
    world.step();
    let joint = world.insert_impulse_joint(fixed, a, weld());
    world.step();
    assert!(!world.impulse_joints.get(joint).unwrap().data.is_enabled());
    assert_eq!(stands_at(&world, a), 1.0);

    switch(&mut world, a, true);
    (0..60).for_each(|_| world.step());
    assert!(world.impulse_joints.get(joint).unwrap().data.is_enabled());
    assert!(
        stands_at(&world, a).abs() < 0.05,
        "the joint holds the body once it is on"
    );
}

#[test]
fn a_joint_between_two_switched_off_bodies_waits_for_both() {
    let (mut world, [_, a, b]) = world();
    switch(&mut world, a, false);
    switch(&mut world, b, false);
    world.step();
    let joint = world.insert_impulse_joint(a, b, weld());
    world.step();

    switch(&mut world, a, true);
    (0..10).for_each(|_| world.step());
    assert!(!world.impulse_joints.get(joint).unwrap().data.is_enabled());
    assert_eq!(
        stands_at(&world, a),
        1.0,
        "nothing holds a body to one that is off"
    );

    switch(&mut world, b, true);
    (0..60).for_each(|_| world.step());
    assert!((stands_at(&world, a) - stands_at(&world, b)).abs() < 0.05);
}

#[test]
fn a_joint_whose_two_bodies_go_off_together_waits_for_both() {
    let (mut world, [_, a, b]) = world();
    let joint = world.insert_impulse_joint(a, b, weld());
    switch(&mut world, a, false);
    switch(&mut world, b, false);
    world.step();
    switch(&mut world, b, true);
    let stood = stands_at(&world, b);
    (0..10).for_each(|_| world.step());
    assert!(!world.impulse_joints.get(joint).unwrap().data.is_enabled());
    assert_eq!(
        stands_at(&world, b),
        stood,
        "nothing holds a body to one that is off"
    );
}

#[test]
fn a_joint_switched_on_or_moved_onto_a_switched_off_body_waits_for_it() {
    let (mut world, [fixed, a, b]) = world();
    let mut off = weld();
    off.set_enabled(false);
    let switched = world.insert_impulse_joint(fixed, a, off);
    let moved = world.insert_impulse_joint(fixed, b, weld());
    switch(&mut world, a, false);
    world.step();

    let joints = &mut world.impulse_joints;
    joints
        .get_mut(switched, true)
        .unwrap()
        .data
        .set_enabled(true);
    joints.set_bodies(moved, fixed, a, true);
    world.step();
    for joint in [switched, moved] {
        assert!(!world.impulse_joints.get(joint).unwrap().data.is_enabled());
    }
    switch(&mut world, a, true);
    world.step();
    for joint in [switched, moved] {
        assert!(world.impulse_joints.get(joint).unwrap().data.is_enabled());
    }
}

#[test]
fn a_joint_its_owner_switched_off_stays_off_when_its_body_comes_back() {
    let (mut world, [fixed, a, _]) = world();
    let joint = world.insert_impulse_joint(fixed, a, weld());
    switch(&mut world, a, false);
    world.step();
    world
        .impulse_joints
        .get_mut(joint, true)
        .unwrap()
        .data
        .set_enabled(false);
    switch(&mut world, a, true);
    let stood = stands_at(&world, a);
    (0..10).for_each(|_| world.step());
    assert!(!world.impulse_joints.get(joint).unwrap().data.is_enabled());
    assert_eq!(stands_at(&world, a), stood);
}

#[test]
#[cfg(feature = "serde-serialize")]
fn a_joint_made_onto_a_switched_off_body_waits_in_a_world_read_back() {
    let (mut world, [fixed, a, _]) = world();
    switch(&mut world, a, false);
    world.step();
    let joint = world.insert_impulse_joint(fixed, a, weld());
    let bytes = bincode::serialize(&world).unwrap();
    let mut world: PhysicsWorld = bincode::deserialize(&bytes).unwrap();
    world.step();
    assert!(!world.impulse_joints.get(joint).unwrap().data.is_enabled());

    switch(&mut world, a, true);
    (0..60).for_each(|_| world.step());
    assert!(
        stands_at(&world, a).abs() < 0.05,
        "the joint holds the body once it is on"
    );
}
