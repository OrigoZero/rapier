//! What a multibody does with a value that is not finite.

#![cfg(feature = "dim3")]

use crate::alloc_prelude::*;
use crate::prelude::*;

/// A free root box lying on fixed ground with two boxes jointed to it one after another by
/// spherical joints with limits and motors, stepped until it rests.
fn resting_chain() -> (PhysicsWorld, Vec<RigidBodyHandle>) {
    let mut world = PhysicsWorld::new();
    world.integration_parameters.dt = 1.0 / 30.0;
    world.insert(
        RigidBodyBuilder::fixed(),
        ColliderBuilder::cuboid(20.0, 0.5, 20.0).translation(Vector::new(0.0, -0.5, 0.0)),
    );
    let mut links = Vec::new();
    for i in 0..3 {
        let (link, _) = world.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.45 * i as Real, 0.1, 0.0))
                .can_sleep(false),
            ColliderBuilder::cuboid(0.2, 0.1, 0.1).mass(2.0),
        );
        if let Some(parent) = links.last() {
            let mut joint: GenericJoint = SphericalJointBuilder::new()
                .local_anchor1(Vector::new(0.225, 0.0, 0.0))
                .local_anchor2(Vector::new(-0.225, 0.0, 0.0))
                .contacts_enabled(false)
                .build()
                .into();
            for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
                joint.set_limits(axis, [-0.5, 0.5]);
                joint.set_motor_position(axis, 0.0, 20.0, 1.0);
            }
            world.insert_multibody_joint(*parent, link, joint).unwrap();
        }
        links.push(link);
    }
    for _ in 0..30 {
        world.step();
    }
    (world, links)
}

/// The poses of `links`, and whether each is finite with its velocities.
fn poses(world: &PhysicsWorld, links: &[RigidBodyHandle]) -> (Vec<Vector>, bool) {
    let finite = links.iter().all(|link| {
        let body = &world.bodies[*link];
        body.position().is_finite() && body.linvel().is_finite() && body.angvel().is_finite()
    });
    let at = links
        .iter()
        .map(|link| world.bodies[*link].translation())
        .collect();
    (at, finite)
}

/// A multibody one of whose values turns non-finite, between two steps or in the middle of one,
/// is put back whole: every link stands where it stood before, the links stay enabled, the step
/// reports the multibody and none of its bodies, and what upset it is gone with it: lifted, it
/// falls and comes to rest again.
#[test]
fn a_multibody_carried_to_a_value_that_is_not_a_number_is_put_back_whole() {
    let nan = Vector::splat(Real::NAN);
    let upsets: [(&str, fn(&mut PhysicsWorld, &[RigidBodyHandle], Vector)); 5] = [
        (
            "a force that is not a number on a link",
            |world, links, nan| world.bodies[links[2]].add_force(nan, true),
        ),
        (
            "a force past what the solve holds on a link",
            |world, links, _| world.bodies[links[2]].add_force(Vector::splat(1.0e30), true),
        ),
        ("a root pose that is not a number", |world, links, nan| {
            world.bodies[links[0]].set_translation(nan, true)
        }),
        ("a link pose that is not a number", |world, links, nan| {
            world.bodies[links[1]].set_translation(nan, true)
        }),
        (
            "a joint velocity that is not a number",
            |world, links, _| {
                let link = *world.multibody_joints.rigid_body_link(links[1]).unwrap();
                let multibody = world
                    .multibody_joints
                    .get_multibody_mut(link.multibody)
                    .unwrap();
                multibody.generalized_velocity_mut()[7] = Real::NAN;
            },
        ),
    ];
    for (what, upset) in upsets {
        let (mut world, links) = resting_chain();
        let (before, _) = poses(&world, &links);
        upset(&mut world, &links, nan);
        world.step();
        let (after, finite) = poses(&world, &links);
        assert!(finite, "{what}: a link is not finite after the step");
        for (a, b) in after.iter().zip(&before) {
            let moved = (*a - *b).length();
            assert!(
                moved < 0.01,
                "{what}: a link stood {moved} m off where it was"
            );
        }
        let quarantine = world.quarantine();
        assert_eq!(quarantine.multibodies().len(), 1, "{what}: not reported");
        assert!(
            quarantine.bodies().is_empty(),
            "{what}: a link reported by itself"
        );
        assert!(links.iter().all(|link| world.bodies[*link].is_enabled()));

        world.bodies[links[0]].set_translation(before[0] + Vector::Y, true);
        for step in 0..60 {
            world.step();
            let quarantine = world.quarantine();
            assert!(
                quarantine.is_empty(),
                "{what}: contained again {step} steps on: multibodies {:?}, bodies {:?}",
                quarantine.multibodies(),
                quarantine.bodies()
            );
        }
        let (rested, finite) = poses(&world, &links);
        assert!(finite, "{what}: a link is not finite later");
        for at in &rested {
            assert!(
                (at.y - 0.1).abs() < 0.03,
                "{what}: a link rests at {} m, not on the ground",
                at.y
            );
        }
    }
}

/// A joint motor whose joint's limits are the wrong way round, or a coordinate that is not a
/// number, bounds the motor's target velocity by numbers no range holds: the step goes on.
#[test]
fn a_motor_between_limits_the_wrong_way_round_steps() {
    let mut world = PhysicsWorld::new();
    let base = world.insert_body(RigidBodyBuilder::fixed());
    let (link, _) = world.insert(
        RigidBodyBuilder::dynamic().translation(Vector::new(0.5, 0.0, 0.0)),
        ColliderBuilder::cuboid(0.2, 0.1, 0.1),
    );
    let mut joint: GenericJoint = RevoluteJointBuilder::new(Vector::Z)
        .local_anchor2(Vector::new(-0.5, 0.0, 0.0))
        .build()
        .into();
    joint.set_limits(JointAxis::AngX, [0.4, -0.4]);
    joint.set_motor_velocity(JointAxis::AngX, 1.0, 1.0);
    world.insert_multibody_joint(base, link, joint).unwrap();
    for _ in 0..30 {
        world.step();
    }
    let (_, finite) = poses(&world, &[link]);
    assert!(finite);
}
