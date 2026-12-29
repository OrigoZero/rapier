//! Staged-solver entry points on [`ContactConstraintsSet`] and
//! [`VelocitySolver`]: generic (multibody) constraint init and the
//! multibody-only halves of buffer init and position integration.

use crate::alloc_prelude::*;
use crate::dynamics::solver::GenericJointConstraint;
use crate::dynamics::solver::SolverVel;
use crate::dynamics::solver::VelocitySolver;
use crate::dynamics::solver::WritebackId;
use crate::dynamics::solver::contact_constraint::{
    ContactConstraintsSet, GenericContactConstraint, GenericContactConstraintBuilder,
};
use crate::dynamics::solver::manifold_store::ManifoldStore;
use crate::dynamics::solver::solver_contact_graph::SolverContactGraph;
#[cfg(feature = "dim3")]
use crate::dynamics::solver::velocity_solver::GyroParams;
#[cfg(feature = "dim3")]
use crate::dynamics::solver::velocity_solver::SolverInertia;
use crate::dynamics::solver::velocity_solver::MultibodyLedger;
use crate::dynamics::{
    IntegrationParameters, Multibody, MultibodyForces, MultibodyJointSet, RigidBodyHandle,
    RigidBodySet,
};
use crate::math::{AngVector, DVector, Real, Vector};
use parry::math::SIMD_WIDTH;

impl ContactConstraintsSet {
    /// Builds the generic (multibody) contact constraints for the staged solver.
    pub(super) fn compute_generic_constraints(
        &mut self,
        dt: Real,
        bodies: &RigidBodySet,
        multibody_joints: &MultibodyJointSet,
        graph: &SolverContactGraph,
        store: &ManifoldStore,
        jacobian_id: &mut usize,
    ) {
        // The generic list holds its manifolds in the order they qualified, which an
        // incremental update reorders (it appends and swap-removes), and its constraints
        // share the multibodies they touch, so the order they are solved in decides the
        // result. They are solved in the order of the colliders each pair joins (the lower
        // collider index, then the higher, then the manifold's ordinal in its pair): the
        // contact graph's edge indices move as edges are removed, and collider indices
        // depend only on which slots of the collider set are occupied, so the result
        // depends on the contacts alone and not on the history that brought the list or
        // the graph to them.
        let mut generic = core::mem::take(&mut self.generic_order);
        generic.clear();
        generic.extend_from_slice(graph.generic());
        generic.sort_unstable_by_key(|r| {
            let (a, b) = store.collider_indices(*r);
            (a, b, r.manifold)
        });
        let total_num_constraints = generic.len();
        self.generic_velocity_constraints_builder.resize(
            total_num_constraints,
            GenericContactConstraintBuilder::invalid(),
        );
        self.generic_velocity_constraints
            .resize(total_num_constraints, GenericContactConstraint::invalid());

        for (curr_id, r) in generic.iter().enumerate() {
            let manifold = store.get(*r);
            GenericContactConstraintBuilder::generate(
                *r,
                manifold,
                dt,
                bodies,
                multibody_joints,
                &mut self.generic_velocity_constraints_builder[curr_id],
                &mut self.generic_velocity_constraints[curr_id],
                &mut self.generic_jacobians,
                jacobian_id,
            );
        }
        self.generic_order = generic;
    }
}

impl VelocitySolver {
    /// Initializes the solver buffers and multibody solver state; the plain rigid-body
    /// initialization is excluded, the staged solver performs it in parallel in its first stage.
    pub(super) fn init_solver_buffers_and_multibodies(
        &mut self,
        params: &IntegrationParameters,
        island_bodies: &[RigidBodyHandle],
        num_awake_soft_mass_points: usize,
        bodies: &mut RigidBodySet,
        multibodies: &mut MultibodyJointSet,
    ) {
        self.multibody_roots.clear();
        self.solver_bodies.clear();

        // The island's rigid bodies, then the awake soft bodies' particles.
        let aligned_solver_bodies_len =
            (island_bodies.len() + num_awake_soft_mass_points).div_ceil(SIMD_WIDTH) * SIMD_WIDTH;
        self.solver_bodies.resize(aligned_solver_bodies_len);

        self.solver_vels_increment.clear();
        self.solver_vels_increment
            .resize(aligned_solver_bodies_len, SolverVel::zero());
        self.solver_approach_increments.clear();
        self.solver_approach_increments
            .resize(aligned_solver_bodies_len, SolverVel::zero());

        // Reset every step so multibody/padding slots (which the body-copy stage
        // skips) read as gyro-disabled and keep the inertia they were copied with.
        #[cfg(feature = "dim3")]
        {
            self.solver_gyro.clear();
            self.solver_gyro
                .resize(aligned_solver_bodies_len, GyroParams::default());
            self.solver_inertia.clear();
            self.solver_inertia
                .resize(aligned_solver_bodies_len, SolverInertia::default());
        }

        // Grown, never shrunk: a slot is read only once the stage owning it flagged and wrote it.
        if self.solver_gravity.len() < aligned_solver_bodies_len {
            self.solver_gravity
                .resize(aligned_solver_bodies_len, Default::default());
        }
        if self.ended_vels.len() < aligned_solver_bodies_len {
            self.ended_vels
                .resize(aligned_solver_bodies_len, crate::math::Vector::ZERO);
        }

        // Grown, never shrunk: the slots of bodies that record their substeps keep their
        // allocations from one step to the next, and a slot no recording body holds is never read.
        if self.substep_vels.len() < aligned_solver_bodies_len {
            self.substep_vels.resize_with(aligned_solver_bodies_len, Vec::new);
        }

        // Assign solver ids to multibodies, and collect the relevant roots.
        let mut multibody_solver_id = 0;
        for handle in island_bodies {
            if let Some(link) = multibodies.rigid_body_link(*handle).copied() {
                let multibody = multibodies
                    .get_multibody_mut_internal(link.multibody)
                    .unwrap();

                if link.id == 0 || link.id == 1 && !multibody.root_is_dynamic {
                    multibody.solver_id = multibody_solver_id;
                    multibody_solver_id += multibody.ndofs() as u32;
                    self.multibody_roots.push(link);
                }
            }
        }

        self.generic_solver_vels_increment = DVector::zeros(multibody_solver_id as usize);
        self.generic_solver_vels = DVector::zeros(multibody_solver_id as usize);

        self.multibody_opening_standings.clear();
        for link in &self.multibody_roots {
            let multibody = multibodies
                .get_multibody_mut_internal(link.multibody)
                .unwrap();
            let opening = multibody.open_step();
            self.multibody_opening_standings.push(opening);
            multibody.update_velocities(bodies);
            multibody.update_mass_matrix(params.dt, bodies);
            multibody.update_acceleration(params.dt, bodies, MultibodyForces::Applied);

            let mut solver_vels_incr = self
                .generic_solver_vels_increment
                .rows_mut(multibody.solver_id as usize, multibody.ndofs());
            let mut solver_vels = self
                .generic_solver_vels
                .rows_mut(multibody.solver_id as usize, multibody.ndofs());

            solver_vels_incr.axpy(params.dt, &multibody.accelerations, 0.0);
            solver_vels.copy_from(&multibody.velocities);
        }
    }

    /// The multibody part of `integrate_positions`, used by the staged solver (regular solver
    /// bodies are integrated in parallel by the workers): each multibody moves through the
    /// substep at the velocity its biased solve left, and its inertial forces then turn that
    /// velocity for the configuration the move reached. When its energy is held, the energy it
    /// stands at before the move ([`Multibody::kicked_kinetic_energy`]), the poses its links
    /// move from and the kinetic energy the turn leaves are kept in `multibody_ledgers` for
    /// [`Self::update_multibody_dynamics`]: the energy it stands at with the velocity it moves
    /// with, or, for a multibody no row of the substep ties to something that moves or drives it
    /// ([`Self::mark_driven_multibodies`]), with the velocity it started the substep with before
    /// any row was solved if that is less. In the first substep of a step it stands at the energy
    /// the step before ended at ([`Multibody::open_step`]) where no row bore on it. Where the
    /// only rows that did are contacts of its own links on one another, it stands at the energy
    /// it stood at before them (the one the step opened at, in the first substep) less the work
    /// their impulses did on it, the kinetic energy of the velocity it started the substep with
    /// less that of the velocity they left, read at those velocities. The velocity a whipping
    /// chain opens a step with reads tens of kilojoules away from the energy that step opened
    /// at: read there, a knock in the first substep stood a chain of twelve 4 kg links under a
    /// 20000 kg ball 53 kJ below where its last step ended, 6% of its swing, at 120 steps a second
    /// with `enhanced-determinism`, where the knock itself took 2.5 kJ. Read half a kick back,
    /// the knock's work holds the impulses' work against the half kick as well, which the
    /// Coriolis terms of a whipping chain make large: the engine's chain at 120 steps a second
    /// lost 13 kJ, 1.45% of its swing, in a step whose knock pressed 37 N s along its normal and
    /// 18 N s across it, its links parting at 2 m/s.
    ///
    /// The rows that hold a multibody against fixed bodies and bodies at rest, and its own
    /// joints' limits, give it no energy, but their biased pass pushes it out of what it sank
    /// into and that push stood in the energy the substep was held to: a chain hanging from its
    /// anchor with its second link knocking on the anchor's box took tens of kilojoules from a
    /// knock, read back as a ball flung at 14 m/s, and at 951 m/s once the continuous pass
    /// swept it. A row that ties it to something that moves, a contact whose surface slides
    /// along itself (a conveyor's), or a motor, gives a struck, carried or driven multibody
    /// energy it keeps.
    ///
    /// A move carries each joint's velocity unchanged in its parent's frame, so a link that
    /// turns over the move turns the velocity of every link below it with it, and velocities
    /// that cancelled out at the configuration the move began from no longer do: a chain of
    /// light links whipping under a heavy load stands, after a move that turns a joint a few
    /// hundredths of a radian, at many times the kinetic energy it moved with. The Coriolis and
    /// centrifugal forces at the configuration reached take that back, read here at the velocity
    /// the multibody moved with. The stabilization pass that follows solves the substep's
    /// contacts and limits at the velocity they leave: solved at the velocity the move left, it
    /// took a share of that excess out as though the links moved with it, the forces read
    /// afterwards took out the rest again, and a chain whose link slid on its anchor's body
    /// gained energy at every swing. The mass matrix built here is the one the applied forces
    /// and the next substep's rows solve through.
    pub(super) fn integrate_multibody_positions(
        &mut self,
        params: &IntegrationParameters,
        first_substep: bool,
        bodies: &mut RigidBodySet,
        multibodies: &mut MultibodyJointSet,
        contacts: &[GenericContactConstraint],
        joints: &[GenericJointConstraint],
    ) {
        self.mark_driven_multibodies(multibodies, contacts, joints);
        self.multibody_ledgers.clear();
        self.multibody_ledger_poses.clear();
        for (root, link) in self.multibody_roots.iter().enumerate() {
            let multibody = multibodies
                .get_multibody_mut_internal(link.multibody)
                .unwrap();
            let solver_vels = self
                .generic_solver_vels
                .rows(multibody.solver_id as usize, multibody.ndofs());
            multibody.velocities.copy_from(&solver_vels);
            if multibody.was_put_back() || !multibody.is_finite() {
                Self::put_multibody_back(
                    multibody,
                    params,
                    bodies,
                    &mut self.generic_solver_vels,
                    &mut self.generic_solver_vels_increment,
                );
                self.multibody_ledgers.push(None);
                continue;
            }
            let driven = self.multibody_driven[root];
            let solved = self
                .generic_free_vels
                .rows(multibody.solver_id as usize, multibody.ndofs())
                != multibody.velocities;
            let moved = multibody.kinetic_energy_to_hold(multibody.velocities.as_view(), bodies);
            let mut held = moved;
            let self_contact_only = !driven
                && self.multibody_self_contacts[root]
                && !self.multibody_bound_out[root];
            let opening = self.multibody_opening_standings[root]
                .filter(|_| first_substep && (!solved || self_contact_only));
            let left = multibody.kicked_kinetic_energy(
                multibody.velocities.as_view(),
                -0.5 * params.dt,
                bodies,
            );
            let mut standing = opening.or(left);
            if !driven {
                let free = self
                    .generic_free_vels
                    .rows(multibody.solver_id as usize, multibody.ndofs());
                let started = multibody.kinetic_energy_to_hold(free, bodies);
                if let (Some(m), Some(f)) = (held, started) {
                    held = Some(m.min(f));
                }
                let kicked_free = multibody.kicked_kinetic_energy(free, -0.5 * params.dt, bodies);
                if self_contact_only {
                    // What the knock took is the work of its impulses: the kinetic energy of
                    // the velocity it started the substep with less that of the velocity they
                    // left, where that is a loss, both read at those velocities themselves. The
                    // half kick the standing energy is read back from is large for a whipping
                    // chain, and the impulses' work against it is no part of the knock.
                    let taken = match (started, moved) {
                        (Some(f), Some(m)) => (f - m).max(0.0),
                        _ => 0.0,
                    };
                    if let Some(base) = opening.or(kicked_free) {
                        standing = Some(base - taken);
                    }
                } else if let (None, Some(l), Some(f)) = (opening, left, kicked_free) {
                    standing = Some(l.min(f));
                }
            }
            let damped = if solved && !self_contact_only {
                0.0
            } else {
                multibody.moving_damping_loss(params.dt, bodies)
            };
            let poses_start = self.multibody_ledger_poses.len();
            multibody.record_poses(bodies, &mut self.multibody_ledger_poses);
            let momentum = multibody.momentum_before_move(bodies);
            multibody.integrate(params.dt);
            multibody.forward_kinematics(bodies, false);
            multibody.update_rigid_bodies_internal(bodies, true, true, false);
            multibody.update_velocities(bodies);
            multibody.update_mass_matrix(params.dt, bodies);
            multibody.update_acceleration(params.dt, bodies, MultibodyForces::Inertial);
            let Multibody {
                velocities,
                accelerations,
                ..
            } = &mut *multibody;
            velocities.axpy(params.dt, accelerations, 1.0);
            if let Some(momentum) = &momentum {
                multibody.keep_momentum(momentum, bodies);
            }
            if !multibody.is_finite() {
                Self::put_multibody_back(
                    multibody,
                    params,
                    bodies,
                    &mut self.generic_solver_vels,
                    &mut self.generic_solver_vels_increment,
                );
                self.multibody_ledgers.push(None);
                continue;
            }
            self.generic_solver_vels
                .rows_mut(multibody.solver_id as usize, multibody.ndofs())
                .copy_from(&multibody.velocities);
            multibody.update_velocities(bodies);
            let ledger = standing.map(|standing| MultibodyLedger {
                standing,
                damped,
                held: held.unwrap_or(0.0),
                moved: moved.unwrap_or(0.0),
                poses: poses_start..self.multibody_ledger_poses.len(),
                sprung: multibody.has_joint_springs(),
                turned: multibody
                    .kinetic_energy_to_hold(multibody.velocities.as_view(), bodies)
                    .unwrap_or(0.0),
                solved,
                self_contact_only,
            });
            self.multibody_ledgers.push(ledger);
        }
    }

    /// Puts `multibody` back where it last stood finite ([`Multibody::put_back`]) in the middle of
    /// a step, with the mass matrix of the configuration it is put back at, and its rows of the
    /// solver's velocities and of their next increment at rest. It stands there to the end of the
    /// step: the contacts and joints on it still hold the impulses that upset it, which each
    /// substep left would throw it off with again.
    fn put_multibody_back(
        multibody: &mut Multibody,
        params: &IntegrationParameters,
        bodies: &mut RigidBodySet,
        solver_vels: &mut DVector,
        solver_vels_increment: &mut DVector,
    ) {
        multibody.put_back(bodies);
        multibody.update_mass_matrix(params.dt, bodies);
        for vels in [solver_vels, solver_vels_increment] {
            vels.rows_mut(multibody.solver_id as usize, multibody.ndofs())
                .fill(0.0);
        }
    }

    /// Marks in `multibody_driven` each multibody of `multibody_roots` that something moves or
    /// drives through this substep's rows: a motor of one of its joints, a contact of `contacts`
    /// with a dynamic body, a moving kinematic body or another multibody, a contact of `contacts`
    /// whose surface slides along itself (a friction row aiming at a velocity of its own, the
    /// `tangent_velocity` of a conveyor), a row of `joints` tying it to a rigid body or another
    /// multibody, or a motor row of `joints` (a motor of an impulse joint, whatever body it
    /// ties the multibody to, a fixed one included). Marks in `multibody_self_contacts` each
    /// multibody a contact of two of its own links bears on, and in `multibody_bound_out` each
    /// one any other row bears on: a contact with anything outside it or any row of `joints`.
    fn mark_driven_multibodies(
        &mut self,
        multibodies: &MultibodyJointSet,
        contacts: &[GenericContactConstraint],
        joints: &[GenericJointConstraint],
    ) {
        self.multibody_driven.clear();
        self.multibody_driven
            .resize(self.multibody_roots.len(), false);
        self.multibody_self_contacts.clear();
        self.multibody_self_contacts
            .resize(self.multibody_roots.len(), false);
        self.multibody_bound_out.clear();
        self.multibody_bound_out
            .resize(self.multibody_roots.len(), false);
        // The roots take their solver ids in order, each after the one before it.
        let solver_ids: Vec<u32> = self
            .multibody_roots
            .iter()
            .map(|link| {
                multibodies
                    .get_multibody(link.multibody)
                    .map_or(u32::MAX, |multibody| multibody.solver_id)
            })
            .collect();
        let root_of = |solver_vel: u32| solver_ids.binary_search(&solver_vel).ok();
        for (root, link) in self.multibody_roots.iter().enumerate() {
            let motorized = multibodies
                .get_multibody(link.multibody)
                .is_some_and(|multibody| {
                    multibody
                        .links()
                        .any(|link| !link.joint.data.motor_axes.is_empty())
                });
            self.multibody_driven[root] = motorized;
        }
        for c in contacts {
            let generic1 = c.solver_vel1 != u32::MAX && c.generic_constraint_mask & 0b01 != 0;
            let generic2 = c.solver_vel2 != u32::MAX && c.generic_constraint_mask & 0b10 != 0;
            // A surface sliding along itself carries what rests on it, from a fixed body too.
            let sliding = c.tangent_part[..c.num_contacts as usize]
                .iter()
                .any(|part| part.rhs_wo_bias.iter().any(|target| *target != 0.0));
            // Whether the side `solver_vel` of a contact whose other side is the multibody
            // `own` moves: another multibody, a dynamic body, or a kinematic one in motion.
            let moves = |solver_vel: u32, generic: bool, im: Vector, own: u32| {
                if solver_vel == u32::MAX {
                    false
                } else if generic {
                    solver_vel != own
                } else {
                    let vel = &self.solver_bodies.vels[solver_vel as usize];
                    im != Vector::ZERO
                        || vel.linear != Vector::ZERO
                        || vel.angular != AngVector::default()
                }
            };
            // A contact between two links of one multibody exchanges momentum among its links
            // alone; any other contact binds the multibody to something outside it.
            let own_links = generic1 && generic2 && c.solver_vel1 == c.solver_vel2;
            if own_links {
                if let Some(root) = root_of(c.solver_vel1) {
                    self.multibody_self_contacts[root] = true;
                }
            } else {
                for (generic, solver_vel) in [(generic1, c.solver_vel1), (generic2, c.solver_vel2)]
                {
                    if generic {
                        if let Some(root) = root_of(solver_vel) {
                            self.multibody_bound_out[root] = true;
                        }
                    }
                }
            }
            if generic1 && (sliding || moves(c.solver_vel2, generic2, c.im2, c.solver_vel1)) {
                if let Some(root) = root_of(c.solver_vel1) {
                    self.multibody_driven[root] = true;
                }
            }
            if generic2 && (sliding || moves(c.solver_vel1, generic1, c.im1, c.solver_vel2)) {
                if let Some(root) = root_of(c.solver_vel2) {
                    self.multibody_driven[root] = true;
                }
            }
        }
        for j in joints {
            let sides = [
                (j.solver_vel1, j.is_rigid_body1),
                (j.solver_vel2, j.is_rigid_body2),
            ];
            // A motor of an impulse joint drives the multibody it holds, a fixed body on its
            // other side included.
            let motor = matches!(j.writeback_id, WritebackId::Motor(_));
            for (own, other) in [(sides[0], sides[1]), (sides[1], sides[0])] {
                let (own_vel, own_rigid) = own;
                if own_vel == u32::MAX || own_rigid {
                    continue;
                }
                if let Some(root) = root_of(own_vel) {
                    self.multibody_bound_out[root] = true;
                }
                let (other_vel, other_rigid) = other;
                let tied = other_vel != u32::MAX && (other_rigid || other_vel != own_vel);
                if motor || tied {
                    if let Some(root) = root_of(own_vel) {
                        self.multibody_driven[root] = true;
                    }
                }
            }
        }
    }

    /// The dynamics each multibody starts the next substep with, read once the substep's
    /// stabilization pass has settled the velocity it ends at: the links' velocities, the
    /// accelerations its applied forces give it and the velocity increment of the next substep.
    ///
    /// A multibody whose energy is held, with no joint spring and on which no row bore over the
    /// substep, or none but the contacts of its own links on one another, stands,
    /// once half of the next kick is applied, at the energy it stood at before its move
    /// (`MultibodyLedger::standing`) plus the work the forces on it did over the move
    /// ([`Multibody::work_since`]) less what its joints' damping takes: the velocity it ends at
    /// is scaled to that ([`Multibody::energy_ledger_scale`]), down or up; after the last
    /// substep the energy it stands at is kept for the next step, which opens there, and the
    /// velocity the step ends with is held to it ([`Multibody::end_step_standing`]). A multibody
    /// rows bore on, or with a joint spring ([`Multibody::has_joint_springs`]), is held from
    /// above, its free velocity to the energy it moved with plus the
    /// work of its forces (`Multibody::kinetic_energy_scale`), and after the last substep the
    /// velocity the step ends with as well (`Multibody::step_end_energy_scale`), to the larger of
    /// that energy and the energy it moved with: the rows' biased pass and the bounce that
    /// follows the step push it, and give it no energy. The hold from above scales the velocity
    /// less its drift ([`Multibody::scale_keeping_drift`]), and the whole velocity where the
    /// drift alone stands past what either factor allows.
    ///
    /// A contact between two of its own links moves momentum from link to link and does no work
    /// on the multibody but what it takes from it: what its rows took is the kinetic energy of
    /// the velocity it started the substep with less that of the velocity they left, read at
    /// those velocities, and the energy it stood at before its move is that much below the
    /// energy it stood at before them (the energy the step opened at, in a step's first
    /// substep), so what a knock takes stays taken, and the integration's own rounding on
    /// either side of the knock is given back, up as well as down. Held from above, a chain of
    /// twelve 4 kg links under a 5000 kg ball, let go 70 degrees up with its links knocking on
    /// one another, kept every loss the semi-implicit update of its whipping links made in the
    /// substeps of a knock and none of the gains as large that followed: it lost 19% of its
    /// swing in one step at 30 steps a second in 2 substeps, and 72% over eight seconds.
    pub(super) fn update_multibody_dynamics(
        &mut self,
        params: &IntegrationParameters,
        is_last_substep: bool,
        bodies: &mut RigidBodySet,
        multibodies: &mut MultibodyJointSet,
    ) {
        for (link, ledger) in self.multibody_roots.iter().zip(&self.multibody_ledgers) {
            let multibody = multibodies
                .get_multibody_mut_internal(link.multibody)
                .unwrap();
            let solver_vels = self
                .generic_solver_vels
                .rows(multibody.solver_id as usize, multibody.ndofs());
            if multibody.was_put_back() || !solver_vels.iter().all(|v| v.is_finite()) {
                Self::put_multibody_back(
                    multibody,
                    params,
                    bodies,
                    &mut self.generic_solver_vels,
                    &mut self.generic_solver_vels_increment,
                );
                continue;
            }
            if is_last_substep && ledger.is_none() {
                continue;
            }
            multibody.velocities.copy_from(&solver_vels);
            multibody.update_velocities(bodies);
            multibody.update_acceleration(params.dt, bodies, MultibodyForces::Applied);
            if let Some(ledger) = ledger {
                let ended = multibody
                    .kinetic_energy_to_hold(multibody.velocities.as_view(), bodies)
                    .unwrap_or(0.0);
                let quiet = !ledger.sprung
                    && ((!ledger.solved && ended == ledger.turned) || ledger.self_contact_only);
                if !quiet {
                    if is_last_substep {
                        multibody.clear_step_end();
                    }
                    // Rows bore on it: held from above, its velocity and the next kick together.
                    let hold = |multibody: &Multibody, keep_drift: bool| {
                        let mut scale = multibody.kinetic_energy_scale(
                            ledger.held,
                            keep_drift,
                            params.dt,
                            bodies,
                        )?;
                        if is_last_substep {
                            let cap = ledger.held.max(ledger.moved);
                            scale = scale.min(
                                multibody
                                    .step_end_energy_scale(cap, keep_drift, params.dt, bodies)?,
                            );
                        }
                        Some(scale)
                    };
                    // Without the drift kept, both factors are always there.
                    let (scale, keep_drift) = match hold(multibody, true) {
                        Some(scale) => (scale, true),
                        None => (hold(multibody, false).unwrap_or(1.0), false),
                    };
                    if scale < 1.0 {
                        if keep_drift {
                            multibody.scale_keeping_drift(scale, true, bodies);
                        } else {
                            multibody.velocities *= scale;
                            multibody.accelerations *= scale;
                        }
                        self.generic_solver_vels
                            .rows_mut(multibody.solver_id as usize, multibody.ndofs())
                            .copy_from(&multibody.velocities);
                    }
                } else {
                    let work = multibody
                        .work_since(&self.multibody_ledger_poses[ledger.poses.clone()], bodies);
                    let target = ledger.standing + work
                        - ledger.damped
                        - multibody.damping_loss(params.dt, bodies);
                    let scale = multibody.energy_ledger_scale(target, params.dt, bodies);
                    multibody.scale_keeping_drift(scale, false, bodies);
                    if is_last_substep {
                        multibody.end_step_standing(params.dt, bodies);
                    }
                    self.generic_solver_vels
                        .rows_mut(multibody.solver_id as usize, multibody.ndofs())
                        .copy_from(&multibody.velocities);
                }
            }
            if !is_last_substep {
                let mut solver_vels_incr = self
                    .generic_solver_vels_increment
                    .rows_mut(multibody.solver_id as usize, multibody.ndofs());
                solver_vels_incr.axpy(params.dt, &multibody.accelerations, 0.0);
            }
        }
    }
}
