//! A fast body the continuous pass stops at a surface is left clear of it, so the next step
//! meets the surface with a speculative contact the solver holds rigidly. A body left
//! overlapping it meets a soft contact instead, which lets a share of a very fast approach
//! through every substep: at 30 km/s that share carried a ball through a 1 m wall.

use rapier3d::prelude::*;

struct Harness {
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    pipeline: PhysicsPipeline,
    bf: BroadPhaseBvh,
    nf: NarrowPhase,
    islands: IslandManager,
    ccd: CCDSolver,
    params: IntegrationParameters,
}

impl Harness {
    fn new() -> Self {
        Self {
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            pipeline: PhysicsPipeline::new(),
            bf: BroadPhaseBvh::new(),
            nf: NarrowPhase::new(),
            islands: IslandManager::new(),
            ccd: CCDSolver::new(),
            // The solver settings an engine on this fork steps with: no speed cap, two
            // substeps, one internal PGS and one stabilization pass, contacts at 30 Hz and
            // static contacts at 60 Hz, both at damping ratio 10.
            params: {
                let mut p = IntegrationParameters {
                    normalized_max_linear_velocity: Real::MAX,
                    num_solver_iterations: 2,
                    num_internal_pgs_iterations: 1,
                    num_internal_stabilization_iterations: 1,
                    ..IntegrationParameters::default()
                };
                p.contact_softness.natural_frequency = 30.0;
                p.contact_softness.damping_ratio = 10.0;
                p.static_contact_softness.natural_frequency = 60.0;
                p.static_contact_softness.damping_ratio = 10.0;
                p
            },
        }
    }

    fn step(&mut self) {
        self.pipeline.step(
            Vector::ZERO,
            &self.params,
            &mut self.islands,
            &mut self.bf,
            &mut self.nf,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd,
            &(),
            &(),
        );
    }

    /// A fixed wall 1 m thick whose near face stands at `x = 299.5`, and a 0.5 m ball moving
    /// at `speed` toward it from a step and a half away (300 m at most).
    fn wall_and_ball(speed: Real, ccd: bool) -> (Self, RigidBodyHandle) {
        let ball = ColliderBuilder::ball(0.5).density(1.0 / (4.0 / 3.0 * core::f32::consts::PI * 0.125));
        Self::wall_and_body(speed, ccd, ball)
    }

    /// The wall of [`Self::wall_and_ball`], and a body with `collider`, whose extent along `x`
    /// is 0.5 m either side of its centre, moving at `speed` toward it from the same start.
    fn wall_and_body(speed: Real, ccd: bool, collider: ColliderBuilder) -> (Self, RigidBodyHandle) {
        let mut h = Self::new();
        let wall = h.bodies.insert(RigidBodyBuilder::fixed().translation(Vector::new(300.0, 0.0, 0.0)));
        h.colliders.insert_with_parent(ColliderBuilder::cuboid(0.5, 10.0, 10.0).restitution(0.3), wall, &mut h.bodies);
        let start = (299.0 - 1.5 * speed * h.params.dt).max(0.0);
        let body = h.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(start, 0.0, 0.0))
                .linvel(Vector::new(speed, 0.0, 0.0))
                .ccd_enabled(ccd)
                .can_sleep(false),
        );
        h.colliders.insert_with_parent(collider.restitution(0.3), body, &mut h.bodies);
        (h, body)
    }
}

/// The step that stops the ball leaves it clear of the wall's face, and every later step keeps
/// it on the near side, moving away, at speeds from 30 m/s to 30 km/s, with `ccd_enabled` and
/// in the default tier.
#[test]
fn a_fast_ball_stopped_at_a_wall_is_left_clear_of_it_and_rebounds() {
    for ccd in [false, true] {
        for speed in [30.0, 3_000.0, 7_670.0, 10_000.0, 30_000.0] {
            let (mut h, ball) = Harness::wall_and_ball(speed, ccd);
            let mut stopped_at = None;
            for step in 0..10 {
                h.step();
                let rb = &h.bodies[ball];
                let x = rb.translation().x;
                assert!(
                    x + 0.5 <= 299.5 + 0.01,
                    "ccd {ccd}, {speed} m/s: step {step} leaves the ball at x = {x}, into or past the wall's face at 299.5 (velocity {})",
                    rb.linvel().x
                );
                if stopped_at.is_none() && rb.linvel().x < 0.0 {
                    stopped_at = Some(step);
                }
                if stopped_at.is_some_and(|s| step > s + 2) {
                    break;
                }
            }
            let rb = &h.bodies[ball];
            assert!(stopped_at.is_some(), "ccd {ccd}, {speed} m/s: the ball never rebounded, x = {}", rb.translation().x);
            let v = rb.linvel().x;
            assert!(
                (v + 0.3 * speed).abs() < 0.05 * speed,
                "ccd {ccd}, {speed} m/s: the ball leaves the wall at {v} m/s, where its restitution of 0.3 gives {}",
                -0.3 * speed
            );
        }
    }
}

/// The step the continuous pass stops a body in ends with its surface between half a linear
/// slop and two slops in front of the wall's face, whatever the rounding of its shape: a ball
/// (the sweep stops it a slop deep), a box (the sweep stops it a slop short) and a box rounded
/// by less than two slops (between the two).
#[test]
fn the_clamped_pose_stands_a_slop_in_front_of_the_face() {
    let shapes = [
        ("ball", ColliderBuilder::ball(0.5)),
        ("box", ColliderBuilder::cuboid(0.5, 0.5, 0.5)),
        ("box rounded by 3 mm", ColliderBuilder::round_cuboid(0.497, 0.497, 0.497, 0.003)),
    ];
    for (name, collider) in shapes {
        for ccd in [false, true] {
            for speed in [3_000.0, 30_000.0] {
                let (mut h, body) = Harness::wall_and_body(speed, ccd, collider.clone());
                let slop = h.params.allowed_linear_error();
                // The body reaches the wall within two steps; the step that stops it leaves it
                // within a metre of the face, still moving toward it.
                let mut gap = Real::MAX;
                for _ in 0..2 {
                    h.step();
                    gap = 299.5 - (h.bodies[body].translation().x + 0.5);
                    if gap < 1.0 {
                        break;
                    }
                }
                assert!(
                    gap >= 0.5 * slop && gap <= 2.0 * slop,
                    "{name}, ccd {ccd}, {speed} m/s: the clamped body stands {gap} m in front of the face; the slop is {slop} m"
                );
            }
        }
    }
}
