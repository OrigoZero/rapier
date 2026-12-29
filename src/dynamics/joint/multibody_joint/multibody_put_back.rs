//! Putting a multibody back where it last stood finite.
//!
//! A multibody's links have no state of their own: their poses and velocities follow from its
//! joints' coordinates and its generalized velocity. One value of those that turns non-finite is
//! in every link at the next move, and a link's rigid body reset by itself takes the value back
//! from its multibody at the next step. So a multibody is put back whole.

use super::multibody::Multibody;
use crate::dynamics::{RigidBody, RigidBodySet, RigidBodyVelocity};
use crate::math::{Pose, Rotation, SpatialVector, Vector};

/// Whether the forces set on `rb` are all finite.
fn forces_are_finite(rb: &RigidBody) -> bool {
    let torque = rb.forces.user_torque;
    #[cfg(feature = "dim2")]
    let torque = Vector::splat(torque);
    rb.forces.user_force.is_finite() && torque.is_finite()
}

impl Multibody {
    /// Whether the multibody's own state is finite: its generalized velocity and its joints'
    /// coordinates and rotations.
    pub(crate) fn is_finite(&self) -> bool {
        self.velocities.iter().all(|v| v.is_finite())
            && self.links.iter().all(|link| link.joint.is_finite())
    }

    /// Whether the bodies of its links hold finite poses, velocities and forces.
    fn link_bodies_are_finite(&self, bodies: &RigidBodySet) -> bool {
        self.links.iter().all(|link| {
            bodies.get(link.rigid_body).is_none_or(|rb| {
                rb.pos.position.is_finite()
                    && rb.pos.next_position.is_finite()
                    && rb.vels.is_finite()
                    && forces_are_finite(rb)
            })
        })
    }

    /// Opens a step: keeps the configuration the multibody stands at as the one to put it back
    /// at, or puts it back when something between the steps left it, or the body of one of its
    /// links, non-finite.
    pub(crate) fn open_step_finite(&mut self, bodies: &mut RigidBodySet) {
        self.workspace.put_back = false;
        if self.is_finite() && self.link_bodies_are_finite(bodies) {
            self.workspace.finite_joints.clear();
            self.workspace.finite_joints.extend(
                self.links
                    .iter()
                    .map(|link| (link.joint.coords, link.joint.joint_rot)),
            );
            self.workspace.finite_root = bodies
                .get(self.links[0].rigid_body)
                .map(|rb| *rb.position());
        } else {
            self.put_back_whole(bodies);
        }
    }

    /// Puts the multibody back, between two steps, where it stood as the last step it was finite
    /// at began: every link at the pose it held there, at rest. What to call when the state of
    /// one of its links is not one to go on from: the pose and velocity set on the body of a
    /// single link are written over by those the multibody gives it.
    pub fn put_back_whole(&mut self, bodies: &mut RigidBodySet) {
        self.put_back(bodies);
        self.update_rigid_bodies(bodies, true);
    }

    /// Puts the whole multibody back at the last finite configuration it opened a step at, at
    /// rest, with the forces on its links and the impulses its joints held cleared. Its links'
    /// bodies are moved there through their next pose, as a substep moves them.
    ///
    /// A joint with no finite configuration kept (its multibody turned non-finite before its first
    /// step, or gained or lost links since) that is not finite itself is put at its zero
    /// coordinates.
    pub(crate) fn put_back(&mut self, bodies: &mut RigidBodySet) {
        self.workspace.put_back = true;
        self.workspace.step_end = None;
        self.velocities.fill(0.0);
        self.accelerations.fill(0.0);
        let kept = self.workspace.finite_joints.len() == self.links.len();
        for (i, link) in self.links.iter_mut().enumerate() {
            let joint = &mut link.joint;
            if kept {
                (joint.coords, joint.joint_rot) = self.workspace.finite_joints[i];
            } else if !joint.is_finite() {
                (joint.coords, joint.joint_rot) = (SpatialVector::default(), Rotation::IDENTITY);
            }
            for limit in &mut joint.data.limits {
                limit.impulse = 0.0;
            }
            for motor in &mut joint.data.motors {
                motor.impulse = 0.0;
            }
            if let Some(rb) = bodies.get_mut_internal(link.rigid_body) {
                rb.vels = RigidBodyVelocity::zero();
                rb.ccd_vels = RigidBodyVelocity::zero();
                rb.impulse_vels = RigidBodyVelocity::zero();
                rb.forces.force = Vector::ZERO;
                rb.forces.torque = Default::default();
                rb.forces.user_force = Vector::ZERO;
                rb.forces.user_torque = Default::default();
            }
        }
        let body_pose = bodies
            .get(self.links[0].rigid_body)
            .map(|rb| *rb.position());
        let root_pose = [self.workspace.finite_root, body_pose]
            .into_iter()
            .flatten()
            .find(Pose::is_finite)
            .unwrap_or(Pose::IDENTITY);
        let root = &mut self.links[0].joint;
        if root.data.locked_axes.is_empty() {
            root.set_free_pos(root_pose);
        } else {
            root.data.local_frame1 = root_pose;
        }
        self.links[0].local_to_world = root_pose;
        self.forward_kinematics(bodies, false);
        self.update_rigid_bodies_internal(bodies, true, true, false);
        self.update_velocities(bodies);
    }

    /// Whether the multibody was put back ([`Self::put_back`]) since the step began: it then
    /// stands there, at rest, to the end of the step.
    pub(crate) fn was_put_back(&self) -> bool {
        self.workspace.put_back
    }
}
