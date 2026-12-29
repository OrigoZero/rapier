use crate::alloc_prelude::*;
use crate::dynamics::RigidBodyVelocity;
use crate::math::{DVector, Pose, Real, Rotation, SpatialVector};

/// A temporary workspace for various updates of the multibody.
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Debug)]
pub(crate) struct MultibodyWorkspace {
    pub accs: Vec<RigidBodyVelocity<Real>>,
    /// The generalized forces that derive from positions or external inputs (gravity, applied
    /// forces, spring position terms), as the last acceleration update that measured them read
    /// them.
    pub position_forces: DVector,
    /// How the multibody's last step left it, when no row bore on its last substep and the
    /// continuous pass did not take it back: the step that follows reads the energy it stands at
    /// from it (see `VelocitySolver::integrate_multibody_positions`).
    pub step_end: Option<MultibodyStepEnd>,
    /// The last finite configuration the multibody opened a step at, which it is put back at when
    /// a value of its own turns non-finite (see `Multibody::put_back`): each joint's coordinates
    /// and rotation, in link order. Read afresh as every step begins.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    pub finite_joints: Vec<(SpatialVector, Rotation)>,
    /// The pose the root stood at in the configuration of `finite_joints`.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    pub finite_root: Option<Pose>,
    /// Whether the multibody was put back since the step began.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    pub put_back: bool,
}
crate::data::heap_size::heap_size_fields!(MultibodyWorkspace {
    accs,
    position_forces,
    step_end,
    finite_joints,
    finite_root,
    put_back,
    ;
});

/// How a step left a multibody no row bore on as it ended (`MultibodyWorkspace::step_end`).
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Debug)]
pub(crate) struct MultibodyStepEnd {
    /// The kinetic energy it stood at, half a substep on from the velocity it ended with
    /// (`Multibody::kicked_kinetic_energy`).
    pub standing: Real,
    /// The generalized velocity the step ended with before it was held to `standing`, which the
    /// next step moves on from when it opens there (`Multibody::open_step`).
    pub continued: DVector,
    /// The generalized velocity it ended with, held to `standing`: a multibody that stands at
    /// another velocity when
    /// the next step begins was pushed between the two, and that step reads the energy it stands
    /// at afresh.
    pub velocities: DVector,
    /// The pose each link ended at, in link order: a multibody whose links stand elsewhere when
    /// the next step begins was moved between the two, and that step reads the energy it stands
    /// at afresh.
    pub poses: Vec<Pose>,
}
crate::data::heap_size::heap_size_fields!(MultibodyStepEnd {
    standing,
    continued,
    velocities,
    poses,
    ;
});

impl MultibodyWorkspace {
    /// Create an empty workspace.
    pub fn new() -> Self {
        MultibodyWorkspace {
            accs: Vec::new(),
            position_forces: DVector::zeros(0),
            step_end: None,
            finite_joints: Vec::new(),
            finite_root: None,
            put_back: false,
        }
    }

    /// Resize the workspace so it is enough for `nlinks` links.
    pub fn resize(&mut self, nlinks: usize, ndofs: usize) {
        self.accs.resize(nlinks, RigidBodyVelocity::zero());
        self.position_forces = DVector::zeros(ndofs)
    }
}
