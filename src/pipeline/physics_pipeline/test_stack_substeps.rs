//! The extra substeps the depth of a stack asks of the bodies in it (`stack_substeps`).

use crate::dynamics::{RigidBodyBuilder, RigidBodyHandle};
use crate::geometry::ColliderBuilder;
use crate::math::{Real, Vector};
use crate::pipeline::PhysicsWorld;

/// A world stepping 60 times a second in 2 substeps, under `gravity`.
fn world(gravity: Vector) -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.gravity = gravity;
    world.integration_parameters.dt = 1.0 / 60.0;
    world.integration_parameters.num_solver_iterations = 2;
    world
}

/// A column of `count` boxes 0.4 tall resting on each other, the lowest on a fixed floor at
/// `x` when `floor` is set (and standing in the air otherwise). Answers the boxes, lowest first.
fn column(
    world: &mut PhysicsWorld,
    x: Real,
    count: usize,
    floor: bool,
) -> alloc::vec::Vec<RigidBodyHandle> {
    #[cfg(feature = "dim2")]
    let cuboid = |hx: Real, hy: Real| ColliderBuilder::cuboid(hx, hy);
    #[cfg(feature = "dim3")]
    let cuboid = |hx: Real, hy: Real| ColliderBuilder::cuboid(hx, hy, hx);
    if floor {
        let _ = world.insert(
            RigidBodyBuilder::fixed().translation(Vector::X * x + Vector::Y * -0.5),
            cuboid(2.0, 0.5),
        );
    }
    (0..count)
        .map(|i| {
            world
                .insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::X * x + Vector::Y * (0.2 + 0.4 * i as Real))
                        .can_sleep(false),
                    cuboid(0.35, 0.2),
                )
                .0
        })
        .collect()
}

/// A column twenty boxes deep under 9.81 m/s^2 sags 13.6 mm a substep at 2 substeps of a 60th
/// of a second, past the 7.5 mm limit, and runs 4; a column of five beside it (3.4 mm) runs the
/// world's 2, and so does the same twenty-deep column in free fall, and one under no gravity.
#[test]
fn a_deep_stack_runs_the_substeps_its_depth_asks_for() {
    let mut world = world(Vector::Y * -9.81);
    let deep = column(&mut world, 0.0, 20, true);
    let shallow = column(&mut world, 20.0, 5, true);
    let falling = column(&mut world, 40.0, 20, false);
    for _ in 0..3 {
        world.step();
    }
    for &b in &deep {
        assert_eq!(
            world.bodies[b].solved_substeps().0,
            4,
            "the deep column runs 4 substeps"
        );
    }
    for &b in &shallow {
        assert_eq!(
            world.bodies[b].solved_substeps().0,
            2,
            "the shallow column runs the world's 2"
        );
    }
    for &b in &falling {
        assert_eq!(
            world.bodies[b].solved_substeps().0,
            2,
            "a column nothing holds up runs the world's 2"
        );
    }

    let mut weightless = self::world(Vector::ZERO);
    let floating = column(&mut weightless, 0.0, 20, true);
    for _ in 0..3 {
        weightless.step();
    }
    for &b in &floating {
        assert_eq!(
            weightless.bodies[b].solved_substeps().0,
            2,
            "a column under no load runs the world's 2"
        );
    }
}

/// The substeps a stack asks for keep the substep length a function of the one the world was set
/// to: 30 steps a second in 4 substeps and 120 in 1 cut a twenty-deep column's substeps to a
/// 240th of a second, as 60 in 2 does.
#[test]
fn a_deep_stack_runs_substeps_of_one_length_at_every_tick() {
    for (rate, substeps) in [(30.0, 4), (60.0, 2), (120.0, 1)] {
        let mut world = world(Vector::Y * -9.81);
        world.integration_parameters.dt = 1.0 / rate;
        world.integration_parameters.num_solver_iterations = substeps;
        let deep = column(&mut world, 0.0, 20, true);
        for _ in 0..3 {
            world.step();
        }
        let ran = world.bodies[deep[19]].solved_substeps().0 as Real;
        let length = world.integration_parameters.dt / ran;
        assert!(
            (length - 1.0 / 240.0).abs() < 1.0e-6,
            "at {rate} steps a second the column's substeps last {length} s"
        );
    }
}

/// A column twenty boxes deep on a kinematic platform is held up by a body the solver does not
/// move, as one on a fixed floor is, and runs the 4 substeps its depth asks for at 60 x 2.
#[test]
fn a_deep_stack_on_a_kinematic_platform_runs_the_substeps_its_depth_asks_for() {
    #[cfg(feature = "dim2")]
    let platform = ColliderBuilder::cuboid(2.0, 0.5);
    #[cfg(feature = "dim3")]
    let platform = ColliderBuilder::cuboid(2.0, 0.5, 2.0);
    let mut world = world(Vector::Y * -9.81);
    let _ = world.insert(
        RigidBodyBuilder::kinematic_position_based().translation(Vector::Y * -0.5),
        platform,
    );
    let deep = column(&mut world, 0.0, 20, false);
    for _ in 0..3 {
        world.step();
    }
    for &b in &deep {
        assert_eq!(
            world.bodies[b].solved_substeps().0,
            4,
            "the column on the platform runs 4 substeps"
        );
    }
}

/// Three boxes resting on each other, too few to stack deep enough to ask for substeps of their
/// own, still run as one: the top box asks for 4 more substeps and the two its contacts join it
/// to run them with it, while a box resting alone beside them runs the world's 2.
#[test]
fn a_short_stack_runs_the_substeps_one_of_its_bodies_asks_for() {
    let mut world = world(Vector::Y * -9.81);
    let short = column(&mut world, 0.0, 3, true);
    let lone = column(&mut world, 20.0, 1, true);
    world
        .bodies
        .get_mut(short[2])
        .unwrap()
        .set_additional_solver_iterations(4);
    for _ in 0..3 {
        world.step();
    }
    for &b in &short {
        assert_eq!(
            world.bodies[b].solved_substeps().0,
            6,
            "the short stack runs the 4 its top box asks for beyond the world's 2"
        );
    }
    assert_eq!(
        world.bodies[lone[0]].solved_substeps().0,
        2,
        "a box alone runs the world's 2"
    );
}
