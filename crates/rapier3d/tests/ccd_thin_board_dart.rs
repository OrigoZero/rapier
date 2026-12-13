//! A small elongated box thrown fast at a thin fixed board stops at it at every tick rate,
//! whatever its start position along its path.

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
    /// The solver settings an engine on this fork steps with, at a step of `dt`.
    fn new(dt: Real) -> Self {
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
            params: {
                let mut p = IntegrationParameters {
                    dt,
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
}

/// A fixed board 4 cm thick at the origin, its faces at `z = -0.02` and `z = 0.02`, and a
/// 2 x 2 x 14 cm box of 20 g at `start_z` moving at `speed` along `+z` toward it. Returns the
/// box's centre `z` after `seconds`.
fn throw_dart(rate: Real, speed: Real, start_z: Real, ccd: bool, seconds: Real) -> Real {
    let mut h = Harness::new(1.0 / rate);
    let board = h.bodies.insert(RigidBodyBuilder::fixed());
    h.colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.225, 0.225, 0.02),
        board,
        &mut h.bodies,
    );
    let dart = h.bodies.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.0, 0.0, start_z))
            .linvel(Vector::new(0.0, 0.0, speed))
            .gravity_scale(0.0)
            .ccd_enabled(ccd)
            .can_sleep(false),
    );
    let collider = ColliderBuilder::cuboid(0.01, 0.01, 0.07);
    let volume = 0.02 * 0.02 * 0.14;
    h.colliders
        .insert_with_parent(collider.density(0.02 / volume), dart, &mut h.bodies);
    let steps = (seconds * rate).ceil() as usize;
    for _ in 0..steps {
        h.step();
    }
    h.bodies[dart].translation().z
}

/// At 30 to 144 Hz and 15 to 40 m/s, from ten starts spread over a step's travel, the box ends
/// in front of the board's near face, with `ccd_enabled` and without it.
#[test]
fn a_fast_dart_stops_at_a_thin_board_at_every_rate_and_start() {
    let mut failures = Vec::new();
    for ccd in [false, true] {
        for rate in [30.0, 60.0, 90.0, 120.0, 144.0] {
            for speed in [15.0, 20.0, 25.0, 30.0, 40.0] {
                for trial in 0..10 {
                    let start_z = -1.5 - trial as Real * 0.0137;
                    let z = throw_dart(rate, speed, start_z, ccd, 0.5);
                    if z + 0.07 > 0.02 {
                        failures.push(format!(
                            "ccd {ccd}, {rate} Hz, {speed} m/s, start {start_z}: ends at z = {z}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} throws pass the board:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
