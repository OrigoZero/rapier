use crate::dynamics::solver::GenericJointConstraint;
use crate::dynamics::solver::GenericRhs;
use crate::dynamics::solver::coupled_multibody_rows::CoupledRows;
use crate::dynamics::{IntegrationParameters, MultibodyJointSet, RigidBodySet};
use crate::geometry::ContactManifold;
#[cfg(feature = "dim3")]
use crate::math::TangentImpulse;
use crate::math::{DIM, DVector, MAX_MANIFOLD_POINTS, Real};
use crate::utils::{self, AngularInertiaOps, CrossProduct, DotProduct};

use super::{ContactConstraintNormalPart, ContactConstraintTangentPart};
use crate::dynamics::solver::CoulombContactPointInfos;
use crate::dynamics::solver::manifold_store::ManifoldStore;
use crate::dynamics::solver::solver_body::SolverBodies;
use crate::dynamics::solver::solver_contact_graph::ContactRef;
use crate::prelude::RigidBodyHandle;
#[cfg(feature = "dim2")]
use crate::utils::OrthonormalBasis;
use parry::math::Vector;

#[derive(Copy, Clone)]
pub(crate) struct GenericContactConstraintBuilder {
    infos: [CoulombContactPointInfos<Real>; MAX_MANIFOLD_POINTS],
    handle1: RigidBodyHandle,
    handle2: RigidBodyHandle,
    /// Each body's centre of mass in its own frame, which a multibody link's lever arm to a
    /// contact point is measured from.
    local_com1: Vector,
    local_com2: Vector,
    /// 1 when the manifold's impulses carry on from one substep and step to the next (the
    /// warm start), 0 for a parting manifold
    /// ([`crate::geometry::ContactManifoldData::parting`]), which starts each from none.
    carried: Real,
}

impl crate::data::heap_size::HeapSize for GenericContactConstraintBuilder {
    fn heap_size(&self) -> usize {
        0
    }
}

impl GenericContactConstraintBuilder {
    pub fn invalid() -> Self {
        Self {
            infos: [CoulombContactPointInfos::default(); MAX_MANIFOLD_POINTS],
            handle1: RigidBodyHandle::invalid(),
            handle2: RigidBodyHandle::invalid(),
            local_com1: Vector::ZERO,
            local_com2: Vector::ZERO,
            carried: 1.0,
        }
    }

    pub fn generate(
        manifold_id: ContactRef,
        manifold: &ContactManifold,
        dt: Real,
        bodies: &RigidBodySet,
        multibodies: &MultibodyJointSet,
        out_builder: &mut GenericContactConstraintBuilder,
        out_constraint: &mut GenericContactConstraint,
        jacobians: &mut DVector,
        jacobian_id: &mut usize,
    ) {
        // TODO PERF: we haven’t tried to optimized this codepath yet (since it relies
        //            on multibodies which are already much slower than regular bodies).
        let handle1 = manifold
            .data
            .rigid_body1
            .unwrap_or(RigidBodyHandle::invalid());
        let handle2 = manifold
            .data
            .rigid_body2
            .unwrap_or(RigidBodyHandle::invalid());

        let rb1 = &bodies.get(handle1).unwrap_or(&bodies.default_fixed);
        let rb2 = &bodies.get(handle2).unwrap_or(&bodies.default_fixed);
        let carried: Real = if manifold.data.parting { 0.0 } else { 1.0 };

        // Frontier pairs (partial-island sleep): a sleeping body (or multibody link) acts as a
        // world-attached wall — same treatment as a fixed body, and its `active_set_id`/
        // `solver_id` belongs to another (sleeping) island so it must not be referenced.
        let effective_type = |rb: &crate::dynamics::RigidBody| {
            if rb.is_sleeping() {
                crate::dynamics::RigidBodyType::Fixed
            } else {
                rb.body_type
            }
        };
        let (mprops1, type1) = (&rb1.mprops, effective_type(rb1));
        let (mprops2, type2) = (&rb2.mprops, effective_type(rb2));
        // The velocity each side approaches the contact with (`RigidBody::approach_velocity`),
        // which the restitution and the reported closing speed are taken from.
        let approach_velocity =
            |rb: &crate::dynamics::RigidBody, body_type: crate::dynamics::RigidBodyType| {
                if body_type.is_dynamic() {
                    rb.approach_velocity(dt)
                } else {
                    rb.vels
                }
            };
        let approach_vels1 = approach_velocity(rb1, type1);
        let approach_vels2 = approach_velocity(rb2, type2);

        // A multibody's fixed root behaves exactly like a regular fixed body.
        // Thus, a contact against a fixed root must not reference the multibody's
        // `solver_id`, because the multibody is only set up on the island owning
        // its *dynamic* links.
        let multibody1 = multibodies
            .rigid_body_link(handle1)
            .map(|m| (&multibodies[m.multibody], m.id))
            .filter(|(mb, link_id)| (*link_id != 0 || mb.root_is_dynamic) && !rb1.is_sleeping());
        let multibody2 = multibodies
            .rigid_body_link(handle2)
            .map(|m| (&multibodies[m.multibody], m.id))
            .filter(|(mb, link_id)| (*link_id != 0 || mb.root_is_dynamic) && !rb2.is_sleeping());
        let solver_vel1 =
            multibody1
                .map(|mb| mb.0.solver_id)
                .unwrap_or(if type1.is_dynamic_or_kinematic() {
                    rb1.ids.active_set_id
                } else {
                    u32::MAX
                });
        let solver_vel2 =
            multibody2
                .map(|mb| mb.0.solver_id)
                .unwrap_or(if type2.is_dynamic_or_kinematic() {
                    rb2.ids.active_set_id
                } else {
                    u32::MAX
                });
        let force_dir1 = -manifold.data.normal;

        #[cfg(feature = "dim2")]
        let tangents1 = force_dir1.orthonormal_basis();
        #[cfg(feature = "dim3")]
        let tangents1 = super::compute_tangent_contact_directions::<Real>(
            &force_dir1,
            &rb1.vels.linvel,
            &rb2.vels.linvel,
        );

        let multibodies_ndof = multibody1.map(|m| m.0.ndofs()).unwrap_or(0)
            + multibody2.map(|m| m.0.ndofs()).unwrap_or(0);
        // For each solver contact we generate DIM constraints, and each constraints appends
        // the multibodies jacobian and weighted jacobians
        let required_jacobian_len =
            *jacobian_id + manifold.data.solver_contacts.len() * multibodies_ndof * 2 * DIM;

        // Grow the jacobian buffer to fit this constraint: `generate` runs serially in the
        // staged solver's pre-phase (before any worker starts), so growing here is race-free
        // (the old `!parallel` guard served the deleted parallel solver's shared buffer).
        if jacobians.nrows() < required_jacobian_len {
            jacobians.resize_vertically_mut(required_jacobian_len, 0.0);
        }

        let chunk_j_id = *jacobian_id;

        let manifold_points = &manifold.data.solver_contacts;
        out_constraint.dir1 = force_dir1;
        out_constraint.im1 = if type1.is_dynamic_or_kinematic() {
            mprops1.effective_inv_mass
        } else {
            Vector::ZERO
        };
        out_constraint.im2 = if type2.is_dynamic_or_kinematic() {
            mprops2.effective_inv_mass
        } else {
            Vector::ZERO
        };
        out_constraint.solver_vel1 = solver_vel1;
        out_constraint.solver_vel2 = solver_vel2;
        out_constraint.manifold_id = manifold_id;
        out_constraint.num_contacts = manifold_points.len() as u8;
        #[cfg(feature = "dim3")]
        {
            out_constraint.tangent1 = tangents1[0];
        }

        for k in 0..manifold_points.len() {
            let manifold_point = &manifold_points[k];
            // Reconstruct the world contact points and separation from the
            // body-local anchors (see `SolverContactGeneric::anchor1`) and the
            // bodies' current poses.
            let (p1, p2) = manifold
                .data
                .solver_contact_world_points(manifold_point, bodies);
            let dist = (p1 - p2).dot(force_dir1);

            let cid = (manifold_point.contact_id[0] & !crate::geometry::NEW_CONTACT_BIT) as usize;
            let pt_data = &manifold.points[cid].data;

            // World-space lever arms frozen at the pair's last full narrow-phase update
            // (anchor freezing, `ContactData::solver_dp1`); a world-attached side's
            // arm holds the absolute frozen point (`solver_contact_world_points` convention).
            let dp1 = pt_data.solver_dp1;
            let dp2 = pt_data.solver_dp2;
            let point =
                if (manifold.data.relative_dominance > 0 && !rb1.is_dynamic_or_kinematic())
                    || manifold.data.rigid_body1.is_none()
                {
                    dp1
                } else {
                    mprops1.world_com + dp1
                };

            let vel1 = approach_vels1.linvel + approach_vels1.angvel.gcross(dp1);
            let vel2 = approach_vels2.linvel + approach_vels2.angvel.gcross(dp2);

            out_constraint.limit = manifold.data.friction;
            out_constraint.manifold_contact_id[k] =
                (manifold_point.contact_id[0] & !crate::geometry::NEW_CONTACT_BIT) as u8;

            // Normal part.
            let restitution_seed;
            {
                let torque_dir1 = dp1.gcross(force_dir1);
                let torque_dir2 = dp2.gcross(-force_dir1);

                let ii_torque_dir1 = if type1.is_dynamic_or_kinematic() {
                    mprops1
                        .effective_world_inv_inertia
                        .transform_vector(torque_dir1)
                } else {
                    Default::default()
                };
                let ii_torque_dir2 = if type2.is_dynamic_or_kinematic() {
                    mprops2
                        .effective_world_inv_inertia
                        .transform_vector(torque_dir2)
                } else {
                    Default::default()
                };

                let inv_r1 = if let Some((mb1, link_id1)) = multibody1.as_ref() {
                    mb1.fill_jacobians(*link_id1, force_dir1, torque_dir1, jacobian_id, jacobians)
                        .0
                } else if type1.is_dynamic_or_kinematic() {
                    force_dir1.dot(mprops1.effective_inv_mass * force_dir1)
                        + ii_torque_dir1.gdot(torque_dir1)
                } else {
                    0.0
                };

                let inv_r2 = if let Some((mb2, link_id2)) = multibody2.as_ref() {
                    mb2.fill_jacobians(*link_id2, -force_dir1, torque_dir2, jacobian_id, jacobians)
                        .0
                } else if type2.is_dynamic_or_kinematic() {
                    force_dir1.dot(mprops2.effective_inv_mass * force_dir1)
                        + ii_torque_dir2.gdot(torque_dir2)
                } else {
                    0.0
                };

                let r = crate::utils::inv(inv_r1 + inv_r2);

                // Warm-start impulses and contact newness come from the manifold
                // point (they are not duplicated on the solver contacts).
                let is_new = pt_data.impulse == 0.0;
                let is_bouncy = crate::geometry::is_bouncy(manifold.data.restitution, is_new);

                let projected_velocity = (vel1 - vel2).dot(force_dir1);
                restitution_seed = (is_bouncy * manifold.data.restitution) * projected_velocity;
                // `force_dir1` points from the second body into the first, so the
                // projection is negative while the two close.
                out_constraint.closing_speed[k] = -projected_velocity;

                out_constraint.normal_part[k] = ContactConstraintNormalPart {
                    torque_dir1,
                    torque_dir2,
                    ii_torque_dir1,
                    ii_torque_dir2,
                    rhs: Default::default(),
                    rhs_wo_bias: Default::default(),
                    cfm_factor: Default::default(),
                    // Minus the warm-start impulse, so the first substep's `update` cancels it
                    // when it folds `impulse` in: that value belongs to the previous step (see
                    // the coulomb-friction `generate`).
                    impulse_accumulator: -pt_data.warmstart_impulse * carried,
                    impulse: pt_data.warmstart_impulse * carried,
                    r,
                    #[cfg(feature = "block-solver")]
                    r_mat_elts: [0.0; 2],
                };
            }

            // Tangent parts.
            {
                // 3D: project the world-space friction warm-start onto the
                // current tangent basis (see `ContactData::warmstart_tangent_world`).
                #[cfg(feature = "dim3")]
                {
                    let w = pt_data.warmstart_tangent_world;
                    out_constraint.tangent_part[k].impulse = TangentImpulse::new(
                        w.gdot(tangents1[0]) * carried,
                        w.gdot(tangents1[1]) * carried,
                    );
                }
                #[cfg(feature = "dim2")]
                {
                    out_constraint.tangent_part[k].impulse =
                        pt_data.warmstart_tangent_impulse * carried;
                }

                // See the normal part.
                out_constraint.tangent_part[k].impulse_accumulator =
                    -out_constraint.tangent_part[k].impulse;

                for j in 0..DIM - 1 {
                    let torque_dir1 = dp1.gcross(tangents1[j]);
                    let ii_torque_dir1 = if type1.is_dynamic_or_kinematic() {
                        mprops1
                            .effective_world_inv_inertia
                            .transform_vector(torque_dir1)
                    } else {
                        Default::default()
                    };
                    out_constraint.tangent_part[k].torque_dir1[j] = torque_dir1;
                    out_constraint.tangent_part[k].ii_torque_dir1[j] = ii_torque_dir1;

                    let torque_dir2 = dp2.gcross(-tangents1[j]);
                    let ii_torque_dir2 = if type2.is_dynamic_or_kinematic() {
                        mprops2
                            .effective_world_inv_inertia
                            .transform_vector(torque_dir2)
                    } else {
                        Default::default()
                    };
                    out_constraint.tangent_part[k].torque_dir2[j] = torque_dir2;
                    out_constraint.tangent_part[k].ii_torque_dir2[j] = ii_torque_dir2;

                    let tangent_glam = tangents1[j];
                    let inv_r1 = if let Some((mb1, link_id1)) = multibody1.as_ref() {
                        mb1.fill_jacobians(
                            *link_id1,
                            tangent_glam,
                            torque_dir1,
                            jacobian_id,
                            jacobians,
                        )
                        .0
                    } else if type1.is_dynamic_or_kinematic() {
                        tangent_glam.dot(mprops1.effective_inv_mass * tangent_glam)
                            + ii_torque_dir1.gdot(torque_dir1)
                    } else {
                        0.0
                    };

                    let inv_r2 = if let Some((mb2, link_id2)) = multibody2.as_ref() {
                        mb2.fill_jacobians(
                            *link_id2,
                            -tangent_glam,
                            torque_dir2,
                            jacobian_id,
                            jacobians,
                        )
                        .0
                    } else if type2.is_dynamic_or_kinematic() {
                        tangent_glam.dot(mprops2.effective_inv_mass * tangent_glam)
                            + ii_torque_dir2.gdot(torque_dir2)
                    } else {
                        0.0
                    };

                    let r = crate::utils::inv(inv_r1 + inv_r2);
                    let rhs_wo_bias = manifold_point.tangent_velocity.gdot(tangents1[j]);

                    out_constraint.tangent_part[k].rhs_wo_bias[j] = rhs_wo_bias;
                    out_constraint.tangent_part[k].rhs[j] = rhs_wo_bias;

                    // TODO: in 3D, we should take into account gcross[0].dot(gcross[1])
                    // in lhs. See the corresponding code on the `velocity_constraint.rs`
                    // file.
                    out_constraint.tangent_part[k].r[j] = r;
                }
            }

            // Builder. The substep anchors are the frozen per-body arms (each body's frozen
            // contact point rides its own rigid motion); the base separation is rebased so the
            // per-substep tracking is a pure delta from build-time poses.
            let point2 =
                if (manifold.data.relative_dominance < 0 && !rb2.is_dynamic_or_kinematic())
                    || manifold.data.rigid_body2.is_none()
                {
                    dp2
                } else {
                    mprops2.world_com + dp2
                };
            // Each anchor must live in the exact frame `update()` re-resolves it
            // with: a multibody link's rigid-body pose, a regular solver body's
            // CoM-centered pose, or the identity for a world-attached side
            // (`solver_vel == u32::MAX`, whose "local" anchor is the world point).
            let local_point = |is_multibody: bool,
                               solver_vel: u32,
                               rb: &crate::dynamics::RigidBody,
                               world_point: Vector| {
                if is_multibody {
                    rb.pos.position.inverse_transform_point(world_point)
                } else if solver_vel != u32::MAX {
                    rb.pos.position.rotation.inverse() * (world_point - rb.mprops.world_com)
                } else {
                    world_point
                }
            };
            let infos = CoulombContactPointInfos {
                local_p1: local_point(multibody1.is_some(), solver_vel1, rb1, point),
                local_p2: local_point(multibody2.is_some(), solver_vel2, rb2, point2),
                tangent_vel: manifold_point.tangent_velocity,
                dist: dist - (point - point2).dot(force_dir1),
                restitution_seed,
            };

            out_builder.handle1 = handle1;
            out_builder.handle2 = handle2;
            out_builder.local_com1 = mprops1.local_mprops.local_com;
            out_builder.local_com2 = mprops2.local_mprops.local_com;
            out_builder.carried = carried;
            out_builder.infos[k] = infos;
            out_constraint.manifold_contact_id[k] =
                (manifold_point.contact_id[0] & !crate::geometry::NEW_CONTACT_BIT) as u8;
        }

        let ndofs1 = multibody1.map(|mb| mb.0.ndofs()).unwrap_or(0);
        let ndofs2 = multibody2.map(|mb| mb.0.ndofs()).unwrap_or(0);

        // NOTE: we use the generic constraint for non-dynamic bodies because this will
        //       reduce all ops to nothing because its ndofs will be zero.
        let generic_constraint_mask = (multibody1.is_some() as u8)
            | ((multibody2.is_some() as u8) << 1)
            | (!type1.is_dynamic_or_kinematic() as u8)
            | ((!type2.is_dynamic_or_kinematic() as u8) << 1);

        out_constraint.j_id = chunk_j_id;
        out_constraint.ndofs1 = ndofs1;
        out_constraint.ndofs2 = ndofs2;
        out_constraint.generic_constraint_mask = generic_constraint_mask;
    }

    /// Prepares `constraint` for a substep: its biases from where the bodies stand; at the
    /// step's first substep (`first_substep`), the impulses each point carries from the last
    /// step bounded to what the point can ask for; from the second substep on, the jacobians
    /// and effective masses of each multibody side (see
    /// [`Self::refresh_multibody_jacobians`]).
    ///
    /// The impulse a point carries from the last step opens this step's solve as its guess,
    /// and a multibody's contacts can carry impulses no single point asks for: contacts on two
    /// links of one leg held inside a fixed body push opposite ways and build up hundreds of
    /// N·s that cancel through the knee. The narrow phase replaces contact points as the links
    /// move, and a set carried into a step where some of its points are new no longer cancels:
    /// the points that kept their impulse throw the links with the impulse the new ones gave
    /// up. So a point opens the step with at most the normal impulse that, on its own, stops it
    /// closing and parts it at the solver's largest corrective velocity: its effective mass
    /// times the sum of the two speeds. Its friction impulse is scaled with it. A resting
    /// contact carries a small fraction of that bound and keeps its whole warm start.
    pub fn update(
        &self,
        params: &IntegrationParameters,
        solved_dt: Real,
        bodies: &SolverBodies,
        multibodies: &MultibodyJointSet,
        jacobians: &mut DVector,
        first_substep: bool,
        constraint: &mut GenericContactConstraint,
    ) {
        // Contacts touching a fixed body use a stiffer "static" softness.
        // A world-attached side has solver-vel id `u32::MAX`; exclude multibody links, whose
        // pose comes from the multibody path rather than a solver body.
        let side1_static = constraint.solver_vel1 == u32::MAX
            && multibodies.rigid_body_link(self.handle1).is_none();
        let side2_static = constraint.solver_vel2 == u32::MAX
            && multibodies.rigid_body_link(self.handle2).is_none();
        let softness = if side1_static || side2_static {
            &params.static_contact_softness
        } else {
            &params.contact_softness
        };
        let cfm_factor = softness.cfm_factor(params.dt);
        let inv_dt = params.inv_dt();
        let erp_inv_dt = softness.erp_inv_dt(params.dt);

        let (pose1, pose2) = self.contact_poses(bodies, multibodies, constraint);
        let tangents1 = Self::tangents(constraint);
        let all_infos = &self.infos[..constraint.num_contacts as usize];
        let normal_parts = &mut constraint.normal_part[..constraint.num_contacts as usize];
        let tangent_parts = &mut constraint.tangent_part[..constraint.num_contacts as usize];

        let dir1_na = constraint.dir1;
        let max_corrective_velocity = params.max_corrective_velocity();
        for (((info, normal_part), tangent_part), closing_speed) in all_infos
            .iter()
            .zip(normal_parts.iter_mut())
            .zip(tangent_parts.iter_mut())
            .zip(constraint.closing_speed.iter())
        {
            // Tangent velocity is equivalent to the first body's surface moving artificially.
            let p1 = pose1 * info.local_p1 + info.tangent_vel * solved_dt;
            let p2 = pose2 * info.local_p2;
            let dist = info.dist + (p1 - p2).gdot(dir1_na);

            // Normal part.
            {
                // NOTE: `info.restitution_seed` is deliberately NOT part of
                // the substep rhs (see the coulomb kernel); it is applied once, after all
                // substeps, by `Self::apply_restitution`.
                let rhs_wo_bias = dist.max(0.0) * inv_dt;
                // No slop deadzone on the bias (see the coulomb kernel).
                let rhs_bias = (erp_inv_dt * dist).clamp(-params.max_corrective_velocity(), 0.0);
                let new_rhs = rhs_wo_bias + rhs_bias;

                normal_part.rhs_wo_bias = rhs_wo_bias;
                normal_part.rhs = new_rhs;
                // Bank the previous substep's impulse before the warm-start scaling (see the
                // coulomb-friction `update`).
                normal_part.impulse = utils::finite_or_zero(normal_part.impulse);
                normal_part.impulse_accumulator += normal_part.impulse;
                normal_part.impulse *= params.warmstart_coefficient * self.carried;
            }

            // The share of the friction impulse kept with the normal impulse's bound.
            let mut kept: Real = 1.0;
            if first_substep {
                let bound = normal_part.r * (closing_speed.max(0.0) + max_corrective_velocity);
                if normal_part.impulse > bound {
                    kept = bound / normal_part.impulse;
                    normal_part.impulse = bound;
                }
            }

            // Tangent part.
            {
                tangent_part.impulse = tangent_part.impulse.map(utils::finite_or_zero);
                tangent_part.impulse_accumulator += tangent_part.impulse;
                tangent_part.impulse *= params.warmstart_coefficient * self.carried * kept;

                for j in 0..DIM - 1 {
                    let bias = (p1 - p2).gdot(tangents1[j]) * inv_dt;
                    tangent_part.rhs[j] = tangent_part.rhs_wo_bias[j] + bias;
                }
            }
        }

        constraint.cfm_factor = cfm_factor;

        if !first_substep {
            self.refresh_multibody_jacobians(
                multibodies,
                pose1,
                pose2,
                tangents1,
                jacobians,
                constraint,
            );
        }
    }

    /// The poses the two sides of `constraint` stand at, the frames its contact points are
    /// stored in. They match `generate` exactly: identity for a world-attached side (including
    /// sleeping multibody links, whose anchors are stored as world points), the link pose for a
    /// live multibody side, the solver-body (CoM-centered) pose otherwise.
    fn contact_poses(
        &self,
        bodies: &SolverBodies,
        multibodies: &MultibodyJointSet,
        constraint: &GenericContactConstraint,
    ) -> (crate::math::Pose, crate::math::Pose) {
        let pose_for = |handle: RigidBodyHandle, solver_vel: u32, is_multibody: bool| {
            if solver_vel == u32::MAX {
                crate::math::Pose::IDENTITY
            } else if is_multibody {
                multibodies
                    .rigid_body_link(handle)
                    .map(|m| multibodies[m.multibody].link(m.id).unwrap().local_to_world)
                    .unwrap_or(crate::math::Pose::IDENTITY)
            } else {
                bodies.get_pose(solver_vel).pose()
            }
        };
        (
            pose_for(
                self.handle1,
                constraint.solver_vel1,
                constraint.generic_constraint_mask & 0b01 != 0,
            ),
            pose_for(
                self.handle2,
                constraint.solver_vel2,
                constraint.generic_constraint_mask & 0b10 != 0,
            ),
        )
    }

    /// The friction directions of `constraint`.
    fn tangents(constraint: &GenericContactConstraint) -> [Vector; DIM - 1] {
        #[cfg(feature = "dim2")]
        return constraint.dir1.orthonormal_basis();
        #[cfg(feature = "dim3")]
        return [
            constraint.tangent1,
            constraint.dir1.gcross(constraint.tangent1),
        ];
    }

    /// Writes the jacobians, `M⁻¹·Jᵀ` and effective masses of the multibody sides of
    /// `constraint` from the configuration their multibodies stand at: the link's body
    /// jacobian, the multibody's mass matrix and the lever arm from the link's centre of mass to
    /// each contact point as the link now holds it. A multibody's generalized velocities move
    /// its links through jacobians that turn with every joint, so the ones its configuration
    /// had when the step began map them onto the contact's directions less and less truly as
    /// the links turn over the step's substeps, and a link driven hard through a contact (one
    /// pushed out of deep penetration) is then pushed along directions the contact never
    /// asked for, faster each substep. `pose1` and `pose2` are the poses
    /// [`Self::update`] resolved the contact points with. A rigid-body side keeps the lever
    /// arms and inverse inertia its constraint was built with, as a rigid contact does.
    fn refresh_multibody_jacobians(
        &self,
        multibodies: &MultibodyJointSet,
        pose1: crate::math::Pose,
        pose2: crate::math::Pose,
        tangents1: [Vector; DIM - 1],
        jacobians: &mut DVector,
        constraint: &mut GenericContactConstraint,
    ) {
        // A side is a multibody link when `generate` built it as one: the same rule `update`
        // resolves its anchors with. A link of a multibody with no freedom answers no
        // effective mass, as it did when the constraint was built.
        let link_of = |handle: RigidBodyHandle, solver_vel: u32, mask: u8| {
            if solver_vel == u32::MAX || constraint.generic_constraint_mask & mask == 0 {
                return None;
            }
            let link = multibodies.rigid_body_link(handle)?;
            Some((&multibodies[link.multibody], link.id))
        };
        let mb1 = link_of(self.handle1, constraint.solver_vel1, 0b01);
        let mb2 = link_of(self.handle2, constraint.solver_vel2, 0b10);
        if mb1.is_none() && mb2.is_none() {
            return;
        }
        let (ndofs1, ndofs2) = (constraint.ndofs1, constraint.ndofs2);
        let row_step = (ndofs1 + ndofs2) * 2;
        let com1 = pose1 * self.local_com1;
        let com2 = pose2 * self.local_com2;
        let dir1 = constraint.dir1;
        let (im1, im2) = (constraint.im1, constraint.im2);

        // One row: the multibody side's inverse effective mass along `dir` (written with its
        // jacobians at `j_id`), or the rigid side's from the lever arm it was built with.
        let side = |mb: Option<(&crate::dynamics::Multibody, usize)>,
                    j_id: usize,
                    dir: Vector,
                    arm: Vector,
                    im: Vector,
                    torque_dir: crate::math::AngVector,
                    ii_torque_dir: crate::math::AngVector,
                    jacobians: &mut DVector| {
            match mb {
                Some((mb, link_id)) => {
                    let mut j_id = j_id;
                    mb.fill_jacobians(link_id, dir, arm.gcross(dir), &mut j_id, jacobians)
                        .0
                }
                None => dir.dot(im * dir) + ii_torque_dir.gdot(torque_dir),
            }
        };

        for k in 0..constraint.num_contacts as usize {
            let info = &self.infos[k];
            let arm1 = pose1 * info.local_p1 - com1;
            let arm2 = pose2 * info.local_p2 - com2;
            let base = constraint.j_id + k * row_step * DIM;

            let normal_part = &mut constraint.normal_part[k];
            let inv_r1 = side(
                mb1,
                base,
                dir1,
                arm1,
                im1,
                normal_part.torque_dir1,
                normal_part.ii_torque_dir1,
                jacobians,
            );
            let inv_r2 = side(
                mb2,
                base + ndofs1 * 2,
                -dir1,
                arm2,
                im2,
                normal_part.torque_dir2,
                normal_part.ii_torque_dir2,
                jacobians,
            );
            normal_part.r = crate::utils::inv(inv_r1 + inv_r2);

            let tangent_part = &mut constraint.tangent_part[k];
            for (j, tangent) in tangents1.iter().enumerate() {
                let rows = base + (j + 1) * row_step;
                let inv_r1 = side(
                    mb1,
                    rows,
                    *tangent,
                    arm1,
                    im1,
                    tangent_part.torque_dir1[j],
                    tangent_part.ii_torque_dir1[j],
                    jacobians,
                );
                let inv_r2 = side(
                    mb2,
                    rows + ndofs1 * 2,
                    -*tangent,
                    arm2,
                    im2,
                    tangent_part.torque_dir2[j],
                    tangent_part.ii_torque_dir2[j],
                    jacobians,
                );
                tangent_part.r[j] = crate::utils::inv(inv_r1 + inv_r2);
            }
        }
    }

    /// Does any active point of this constraint hold a restitution seed (an approaching
    /// bouncy contact captured at prepare time)? Cheap pre-check gating
    /// [`Self::apply_restitution`].
    pub fn has_bouncy_seed(&self, num_contacts: u8) -> bool {
        let num = (num_contacts as usize).min(MAX_MANIFOLD_POINTS);
        self.infos[..num]
            .iter()
            .any(|info| info.restitution_seed < 0.0)
    }

    /// End-of-step restitution pass (box2d-style): after all substeps, drive each bouncy
    /// point's normal velocity to its prepare-time `restitution * approach_velocity`, gated
    /// on the point having applied an impulse. Implemented by re-running the normal solve
    /// with `rhs = seed` on those points and a zeroed effective mass on the others.
    ///
    /// The multibody sides' rows are written first from the configuration the step ended at
    /// ([`Self::refresh_multibody_jacobians`]): the generalized velocity the bounce changes is
    /// read there, and the rows the last substep solved with stood where that substep began.
    /// A chain whipping under a heavy end turns its joints against one another, and through
    /// rows a few hundredths of a radian behind it the bounce of a link knocking on a fixed
    /// box moved the chain along directions the contact never asked for: a chain ending its
    /// last substep with 5.5 kJ of kinetic energy left the bounce with 192 kJ.
    pub fn apply_restitution(
        &self,
        constraint: &mut GenericContactConstraint,
        multibodies: &MultibodyJointSet,
        jacobians: &mut DVector,
        bodies: &mut SolverBodies,
        generic_solver_vels: &mut DVector,
    ) {
        if !self.has_bouncy_seed(constraint.num_contacts) {
            return;
        }

        let num = constraint.num_contacts as usize;
        let gated = |info: &CoulombContactPointInfos<Real>,
                     part: &ContactConstraintNormalPart<Real>| {
            info.restitution_seed < 0.0 && part.total_impulse() > 0.0
        };
        if !self.infos[..num]
            .iter()
            .zip(&constraint.normal_part[..num])
            .any(|(info, part)| gated(info, part))
        {
            return;
        }

        let (pose1, pose2) = self.contact_poses(bodies, multibodies, constraint);
        let tangents1 = Self::tangents(constraint);
        self.refresh_multibody_jacobians(
            multibodies,
            pose1,
            pose2,
            tangents1,
            jacobians,
            constraint,
        );
        for (info, normal_part) in self.infos[..num]
            .iter()
            .zip(constraint.normal_part[..num].iter_mut())
        {
            if gated(info, normal_part) {
                normal_part.rhs = info.restitution_seed;
            } else {
                normal_part.r = 0.0;
            }
        }
        constraint.cfm_factor = 1.0;
        constraint.solve(jacobians, bodies, generic_solver_vels, true, false);
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct GenericContactConstraint {
    /*
     * Fields specific to multibodies.
     */
    pub j_id: usize,
    pub ndofs1: usize,
    pub ndofs2: usize,
    pub generic_constraint_mask: u8,

    /*
     * Fields similar to the rigid-body constraints.
     */
    pub dir1: Vector, // Non-penetration force direction for the first body.
    #[cfg(feature = "dim3")]
    pub tangent1: Vector, // One of the friction force directions.
    pub im1: Vector,
    pub im2: Vector,
    pub cfm_factor: Real,
    pub limit: Real,
    pub solver_vel1: u32,
    pub solver_vel2: u32,
    pub manifold_id: ContactRef,
    pub manifold_contact_id: [u8; MAX_MANIFOLD_POINTS],
    pub num_contacts: u8,
    pub normal_part: [ContactConstraintNormalPart<Real>; MAX_MANIFOLD_POINTS],
    pub tangent_part: [ContactConstraintTangentPart<Real>; MAX_MANIFOLD_POINTS],
    /// Each point's closing speed at the start of the step (see
    /// [`crate::geometry::ContactData::closing_speed`]), written back with the impulses.
    pub closing_speed: [Real; MAX_MANIFOLD_POINTS],
}

impl crate::data::heap_size::HeapSize for GenericContactConstraint {
    fn heap_size(&self) -> usize {
        0
    }
}

impl GenericContactConstraint {
    pub fn invalid() -> Self {
        Self {
            j_id: usize::MAX,
            ndofs1: usize::MAX,
            ndofs2: usize::MAX,
            generic_constraint_mask: u8::MAX,
            dir1: Vector::ZERO,
            #[cfg(feature = "dim3")]
            tangent1: Vector::ZERO,
            im1: Vector::ZERO,
            im2: Vector::ZERO,
            cfm_factor: 0.0,
            limit: 0.0,
            solver_vel1: u32::MAX,
            solver_vel2: u32::MAX,
            manifold_id: ContactRef::PADDING,
            manifold_contact_id: [u8::MAX; MAX_MANIFOLD_POINTS],
            num_contacts: u8::MAX,
            normal_part: [ContactConstraintNormalPart::zero(); MAX_MANIFOLD_POINTS],
            tangent_part: [ContactConstraintTangentPart::zero(); MAX_MANIFOLD_POINTS],
            closing_speed: [0.0; MAX_MANIFOLD_POINTS],
        }
    }

    pub fn warmstart(
        &mut self,
        jacobians: &DVector,
        bodies: &mut SolverBodies,
        generic_solver_vels: &mut DVector,
    ) {
        let mut solver_vel1 = if self.solver_vel1 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b01 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel1 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel1)
        };

        let mut solver_vel2 = if self.solver_vel2 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b10 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel2 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel2)
        };

        let tangent_parts = &mut self.tangent_part[..self.num_contacts as usize];
        let normal_parts = &mut self.normal_part[..self.num_contacts as usize];
        Self::generic_warmstart_group(
            normal_parts,
            tangent_parts,
            jacobians,
            self.dir1,
            #[cfg(feature = "dim3")]
            self.tangent1,
            self.im1,
            self.im2,
            self.ndofs1,
            self.ndofs2,
            self.j_id,
            &mut solver_vel1,
            &mut solver_vel2,
            generic_solver_vels,
        );

        if let GenericRhs::SolverVel(solver_vel1) = solver_vel1 {
            bodies.vels[self.solver_vel1 as usize] = solver_vel1;
        }

        if let GenericRhs::SolverVel(solver_vel2) = solver_vel2 {
            bodies.vels[self.solver_vel2 as usize] = solver_vel2;
        }
    }

    pub fn solve(
        &mut self,
        jacobians: &DVector,
        bodies: &mut SolverBodies,
        generic_solver_vels: &mut DVector,
        solve_restitution: bool,
        solve_friction: bool,
    ) {
        let mut solver_vel1 = if self.solver_vel1 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b01 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel1 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel1)
        };

        let mut solver_vel2 = if self.solver_vel2 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b10 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel2 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel2)
        };

        let normal_parts = &mut self.normal_part[..self.num_contacts as usize];
        let tangent_parts = &mut self.tangent_part[..self.num_contacts as usize];
        Self::generic_solve_group(
            self.cfm_factor,
            normal_parts,
            tangent_parts,
            jacobians,
            self.dir1,
            #[cfg(feature = "dim3")]
            self.tangent1,
            self.im1,
            self.im2,
            self.limit,
            self.ndofs1,
            self.ndofs2,
            self.j_id,
            &mut solver_vel1,
            &mut solver_vel2,
            generic_solver_vels,
            solve_restitution,
            solve_friction,
        );

        if let GenericRhs::SolverVel(solver_vel1) = solver_vel1 {
            bodies.vels[self.solver_vel1 as usize] = solver_vel1;
        }

        if let GenericRhs::SolverVel(solver_vel2) = solver_vel2 {
            bodies.vels[self.solver_vel2 as usize] = solver_vel2;
        }
    }

    /// [`Self::solve`] with each point's normal row, then its friction rows, solved as one block
    /// with the engaged joint rows of `rows` on the multibodies the contact acts on (see
    /// [`crate::dynamics::solver::coupled_multibody_rows`]).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_joint_rows(
        &mut self,
        jacobians: &DVector,
        bodies: &mut SolverBodies,
        generic_solver_vels: &mut DVector,
        joints: &mut [GenericJointConstraint],
        joint_jacobians: &DVector,
        rows: &mut CoupledRows,
        solve_friction: bool,
    ) {
        let mut solver_vel1 = if self.solver_vel1 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b01 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel1 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel1)
        };

        let mut solver_vel2 = if self.solver_vel2 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b10 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel2 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel2)
        };

        let normal_parts = &mut self.normal_part[..self.num_contacts as usize];
        Self::generic_solve_normals_with_joint_rows(
            self.cfm_factor,
            normal_parts,
            jacobians,
            self.dir1,
            self.im1,
            self.im2,
            self.ndofs1,
            self.ndofs2,
            self.j_id,
            &mut solver_vel1,
            self.solver_vel1,
            &mut solver_vel2,
            self.solver_vel2,
            bodies,
            generic_solver_vels,
            joints,
            joint_jacobians,
            rows,
        );

        if solve_friction {
            let normal_parts = &self.normal_part[..self.num_contacts as usize];
            let tangent_parts = &mut self.tangent_part[..self.num_contacts as usize];
            Self::generic_solve_tangents_with_joint_rows(
                normal_parts,
                tangent_parts,
                jacobians,
                self.dir1,
                #[cfg(feature = "dim3")]
                self.tangent1,
                self.im1,
                self.im2,
                self.limit,
                self.ndofs1,
                self.ndofs2,
                self.j_id,
                &mut solver_vel1,
                self.solver_vel1,
                &mut solver_vel2,
                self.solver_vel2,
                bodies,
                generic_solver_vels,
                joints,
                joint_jacobians,
                rows,
            );
        }

        if let GenericRhs::SolverVel(solver_vel1) = solver_vel1 {
            bodies.vels[self.solver_vel1 as usize] = solver_vel1;
        }

        if let GenericRhs::SolverVel(solver_vel2) = solver_vel2 {
            bodies.vels[self.solver_vel2 as usize] = solver_vel2;
        }
    }

    /// Holds each point's friction impulse to the cone of its normal impulse
    /// ([`Self::generic_hold_tangents_in_cone`]). Answers whether one was past it.
    pub fn hold_friction_in_cone(
        &mut self,
        jacobians: &DVector,
        bodies: &mut SolverBodies,
        generic_solver_vels: &mut DVector,
    ) -> bool {
        let mut solver_vel1 = if self.solver_vel1 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b01 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel1 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel1)
        };

        let mut solver_vel2 = if self.solver_vel2 == u32::MAX {
            GenericRhs::Fixed
        } else if self.generic_constraint_mask & 0b10 == 0 {
            GenericRhs::SolverVel(bodies.vels[self.solver_vel2 as usize])
        } else {
            GenericRhs::GenericId(self.solver_vel2)
        };

        let held = Self::generic_hold_tangents_in_cone(
            &self.normal_part[..self.num_contacts as usize],
            &mut self.tangent_part[..self.num_contacts as usize],
            jacobians,
            self.dir1,
            #[cfg(feature = "dim3")]
            self.tangent1,
            self.im1,
            self.im2,
            self.limit,
            self.ndofs1,
            self.ndofs2,
            self.j_id,
            &mut solver_vel1,
            &mut solver_vel2,
            generic_solver_vels,
        );

        if let GenericRhs::SolverVel(solver_vel1) = solver_vel1 {
            bodies.vels[self.solver_vel1 as usize] = solver_vel1;
        }

        if let GenericRhs::SolverVel(solver_vel2) = solver_vel2 {
            bodies.vels[self.solver_vel2 as usize] = solver_vel2;
        }

        held
    }

    pub fn writeback_impulses(&self, manifolds_all: &ManifoldStore) {
        // SAFETY: each generic constraint owns its manifold exclusively during
        //         writeback (generic constraints are solved/written serially).
        let manifold = unsafe { manifolds_all.get_mut(self.manifold_id) };

        #[cfg(feature = "dim3")]
        let tangent2 = self.dir1.gcross(self.tangent1);
        for k in 0..self.num_contacts as usize {
            let contact_id = self.manifold_contact_id[k];
            let active_contact = &mut manifold.points[contact_id as usize];
            // A point whose solve met a value that is not finite keeps none of its impulses.
            let normal_impulse = self.normal_part[k].impulse;
            let normal_total = self.normal_part[k].total_impulse();
            let tangent_impulse = self.tangent_part[k].impulse;
            let tangent_total = self.tangent_part[k].total_impulse();
            // The stored impulses are serialized state: canonicalize signed zeros (see
            // `utils::canonicalize_zero`) so snapshots stay cross-platform deterministic.
            active_contact.data.warmstart_impulse =
                utils::canonicalize_zero(utils::finite_or_zero(normal_impulse));
            active_contact.data.warmstart_tangent_impulse =
                utils::canonicalize_zero(tangent_impulse.map(utils::finite_or_zero));
            #[cfg(feature = "dim3")]
            {
                let imp = active_contact.data.warmstart_tangent_impulse;
                active_contact.data.warmstart_tangent_world =
                    utils::canonicalize_zero(self.tangent1 * imp.x + tangent2 * imp.y);
            }
            active_contact.data.impulse =
                utils::canonicalize_zero(utils::finite_or_zero(normal_total));
            active_contact.data.tangent_impulse =
                utils::canonicalize_zero(tangent_total.map(utils::finite_or_zero));
            // The step's friction impulse in world space, in the basis it was solved in.
            let total = active_contact.data.tangent_impulse;
            #[cfg(feature = "dim3")]
            {
                active_contact.data.tangent_impulse_world =
                    utils::canonicalize_zero(self.tangent1 * total.x + tangent2 * total.y);
            }
            #[cfg(feature = "dim2")]
            {
                active_contact.data.tangent_impulse_world =
                    utils::canonicalize_zero(self.dir1.orthonormal_basis()[0] * total.x);
            }
            active_contact.data.closing_speed = utils::canonicalize_zero(self.closing_speed[k]);
        }
    }

    pub fn remove_cfm_and_bias_from_rhs(&mut self) {
        self.cfm_factor = 1.0;
        for normal_part in &mut self.normal_part {
            normal_part.rhs = normal_part.rhs_wo_bias;
        }
        for tangent_part in &mut self.tangent_part {
            tangent_part.rhs = tangent_part.rhs_wo_bias;
        }
    }
}
