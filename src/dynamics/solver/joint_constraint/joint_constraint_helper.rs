//! Per-row construction helpers shared by the joint constraint builders:
//! jacobian bases, lock/limit/motor row assembly, and the Gram-Schmidt
//! orthogonalization of a joint's rows.

use crate::dynamics::solver::MotorParameters;
use crate::dynamics::solver::joint_constraint::JointSolverBody;
use crate::dynamics::solver::joint_constraint::joint_velocity_constraint::{
    JointConstraint, WritebackId,
};
use crate::dynamics::{IntegrationParameters, JointIndex};
use crate::math::{DIM, Real, SPATIAL_DIM};
use crate::utils;
#[cfg(feature = "dim3")]
use crate::utils::OrthonormalBasis;
use crate::utils::{
    AngularInertiaOps, ComponentMul, CrossProductMatrix, DotProduct, IndexMut2, MatrixColumn,
    PoseOps, RotationOps, ScalarType, SimdLength,
};

#[cfg(not(feature = "std"))]
use simba::scalar::ComplexField as _;
use simba::simd::{SimdBool as _, SimdComplexField as _};

use crate::num::FloatConst;
#[cfg(feature = "dim2")]
use crate::num::One;

#[cfg(feature = "dim3")]
use parry::math::Rot3;

/// The parameters of one angular limit row, expressed relative to the MIDDLE of the
/// allowed range: the row measures the wrapped, re-centered joint angle and compares it
/// against the symmetric bound `±half_range`.
#[derive(Debug, Copy, Clone)]
pub struct AngularLimitParams<N> {
    /// The center of the allowed range, as `[cos, sin]` — of *half* the center angle in 3D,
    /// where the relative rotation is a quaternion.
    pub center: [N; 2],
    /// Half the allowed range (radians): the symmetric bound the re-centered angle is
    /// tested against. Larger than π when the joint is effectively free, which no wrapped
    /// angle can trigger.
    pub half_range: N,
}

impl AngularLimitParams<Real> {
    /// The row parameters of an angular limit allowing `[min, max]` (radians).
    pub fn new(min: Real, max: Real) -> Self {
        let half_range = (max - min) * 0.5;

        // A range of a full turn or more is indistinguishable from "no limit" for an angle
        // read off a relative rotation, so the row is disabled instead. This is also where the
        // huge range of an unset limit (`JointLimits::default`) lands, and where NaN bounds
        // are caught before they can poison the row.
        if half_range >= Real::PI() || half_range.is_nan() {
            return Self {
                center: [1.0, 0.0],
                half_range: 10.0, // Value greater than π means it’s unconstrained.
            };
        }

        let center = (min + max) * 0.5;
        #[cfg(feature = "dim2")]
        let (sin, cos) = center.simd_sin_cos();
        #[cfg(feature = "dim3")]
        let (sin, cos) = (center * 0.5).simd_sin_cos();

        Self {
            center: [cos, sin],
            // Negative for an empty range (`min > max`), which makes both rows active and
            // pulls the joint to the center — the only sensible reading of such a range.
            half_range,
        }
    }
}

/// The share of a row's inverse-mass scale below which the inverse mass the row has left after
/// orthogonalization is rounding error.
///
/// A row whose jacobian lies in the degrees of freedom both bodies hold locked, or in the span of
/// the joint's rows before it, has no inverse mass left in exact arithmetic. Floating point leaves
/// a few ulps of it, well above `INV_EPSILON`'s absolute 1e-20, and inverting them gives the row
/// an impulse large enough to throw the bodies. `1e-10` of the scale is a jacobian within ~1e-5
/// rad of that subspace, far above the rounding a pose carries and far below any direction the
/// bodies are built to move along.
pub(crate) const DEPENDENT_ROW_TOLERANCE: Real = 1.0e-10;

/// The share of the inverse mass a row would have left were its bodies free to translate along
/// every axis, below which what their translation locks leave it is the rounding of the terms it
/// is the remainder of, and a row holds nothing with it.
///
/// Translation locks take rows a free body holds easily down to nothing at some poses and to
/// next to nothing at the poses around them. A link held to a plane and hinged at both ends about
/// an axis slanted across it parts its anchors along the plane's normal at the square of its turn
/// `φ` about that axis, so what the joint's other rows leave of the row holding them is a
/// velocity `φ` times the turning's, a share that goes as `φ²`. `1e-6` is a turn of about a
/// thousandth of a radian.
const UNLOCKED_SHARE_TOLERANCE: Real = 1.0e-6;

/// The least `cos²(θ / 2)` [`JointConstraintHelper::angle_gradient`] divides by, for a swing `θ`
/// away from the limited axis: `cos²(89.5°)`, a swing within half a degree of a half turn.
#[cfg(feature = "dim3")]
const ANGLE_GRADIENT_MIN_PLANE: Real = 7.6e-5;

/// A row's inverse-mass scale: its jacobian against the traces of the bodies' effective
/// (lock-projected) inverse masses and inertias. It bounds the inverse mass the row can have
/// between the two bodies free, and so also between them as links of a multibody.
pub(crate) fn lhs_scale<N: ScalarType, const LANES: usize>(
    lin_jac: N::Vector,
    ang_jac1: N::AngVector,
    ang_jac2: N::AngVector,
    body1: &JointSolverBody<N, LANES>,
    body2: &JointSolverBody<N, LANES>,
) -> N {
    let imsum = body1.im + body2.im;
    let mut im_trace = N::zero();
    for i in 0..DIM {
        im_trace += imsum[i];
    }
    lin_jac.gdot(lin_jac) * im_trace
        + ang_jac1.gdot(ang_jac1) * body1.ii.trace()
        + ang_jac2.gdot(ang_jac2) * body2.ii.trace()
}

impl<N: ScalarType, const LANES: usize> JointConstraint<N, LANES> {
    /// Records this row's inverse-mass scale ([`lhs_scale`]), which
    /// [`JointConstraintHelper::finalize_constraints`] measures what orthogonalization leaves of
    /// the row's inverse mass against.
    pub fn with_lhs_scale(
        mut self,
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
    ) -> Self {
        self.lhs_scale = lhs_scale(self.lin_jac, self.ang_jac1, self.ang_jac2, body1, body2);
        self
    }
}

#[derive(Debug, Copy, Clone)]
pub struct JointConstraintHelper<N: ScalarType> {
    pub basis: N::Matrix,
    #[cfg(feature = "dim3")]
    pub basis2: N::Matrix, // TODO: used for angular coupling. Can we avoid storing this?
    #[cfg(feature = "dim3")]
    pub cmat1_basis: N::Matrix,
    #[cfg(feature = "dim3")]
    pub cmat2_basis: N::Matrix,
    #[cfg(feature = "dim3")]
    pub ang_basis: N::Matrix,
    #[cfg(feature = "dim2")]
    pub cmat1_basis: [N::AngVector; 2],
    #[cfg(feature = "dim2")]
    pub cmat2_basis: [N::AngVector; 2],
    pub lin_err: N::Vector,
    pub ang_err: N::Rotation,
    /// The offset from each body's centre of mass of the point a locked row holds: the second
    /// frame's origin for both bodies along the locked axes.
    pub arm1: N::Vector,
    pub arm2: N::Vector,
    /// The offset of the first frame's origin from the first body's centre of mass.
    pub anchor_arm1: N::Vector,
}

impl<N: ScalarType> JointConstraintHelper<N> {
    pub fn new(
        frame1: &N::Pose,
        frame2: &N::Pose,
        world_com1: &N::Vector,
        world_com2: &N::Vector,
        locked_lin_axes: u8,
    ) -> Self {
        let mut frame1 = *frame1;
        let basis = frame1.rotation().to_mat();
        let lin_err = frame2.translation() - frame1.translation();
        let anchor_arm1 = frame1.translation() - *world_com1;

        // Adjust the point of application of the force for the first body,
        // by snapping free axes to the second frame's center (to account for
        // the allowed relative movement).
        {
            let mut new_center1 = frame2.translation(); // First, assume all dofs are free.

            // Then snap the locked ones.
            for i in 0..DIM {
                if locked_lin_axes & (1 << i) != 0 {
                    let axis = basis.column(i);
                    new_center1 -= axis * lin_err.gdot(axis);
                }
            }
            frame1.set_translation(new_center1);
        }

        let r1 = frame1.translation() - *world_com1;
        let r2 = frame2.translation() - *world_com2;

        let cmat1 = r1.gcross_matrix();
        let cmat2 = r2.gcross_matrix();

        #[cfg(feature = "dim3")]
        let mut ang_basis = frame1.rotation().diff_conj1_2_tr(&frame2.rotation());
        #[allow(unused_mut)] // The mut is needed for 3D
        let mut ang_err = frame1.rotation().inverse() * frame2.rotation();

        #[cfg(feature = "dim3")]
        {
            let sgn = N::one().simd_copysign(frame1.rotation().dot(&frame2.rotation()));
            ang_basis *= sgn;
            ang_err.mul_assign_unchecked(sgn);
        }

        #[cfg(feature = "dim2")]
        return Self {
            basis,
            cmat1_basis: [
                cmat1.gdot(basis.column(0)).into(),
                cmat1.gdot(basis.column(1)).into(),
            ],
            cmat2_basis: [
                cmat2.gdot(basis.column(0)).into(),
                cmat2.gdot(basis.column(1)).into(),
            ],
            lin_err,
            ang_err,
            arm1: r1,
            arm2: r2,
            anchor_arm1,
        };
        #[cfg(feature = "dim3")]
        return Self {
            basis,
            basis2: frame2.rotation().to_mat(),
            cmat1_basis: cmat1 * basis,
            cmat2_basis: cmat2 * basis,
            ang_basis,
            lin_err,
            ang_err,
            arm1: r1,
            arm2: r2,
            anchor_arm1,
        };
    }

    pub fn limit_linear<const LANES: usize>(
        &self,
        params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        limited_axis: usize,
        limits: [N; 2],
        writeback_id: WritebackId,
        erp_inv_dt: N,
        cfm_coeff: N,
    ) -> JointConstraint<N, LANES> {
        let zero = N::zero();
        let mut constraint = self.lock_linear(
            params,
            joint_id,
            body1,
            body2,
            limited_axis,
            writeback_id,
            erp_inv_dt,
            cfm_coeff,
        );

        let inv_dt = N::splat(params.inv_dt());
        let dist = self.lin_err.gdot(constraint.lin_jac);
        let [min, max] = limits;

        // The row holds the bound the distance is nearer, from the substep the row is built
        // in whether or not the distance has reached it, the way a contact holds a gap: the
        // upper bound's row pushes with a positive impulse, and lets the distance grow no
        // faster than reaches the bound within the substep; the lower bound's row is its
        // mirror. A distance resting against its bound, which the bias leaves a rounding
        // short of it, is held through every substep, so the other rows on the bodies cannot
        // drive it through the bound for a substep before the row takes hold. A lower bound
        // at the upper one holds the distance there from both sides.
        let held = max.simd_le(min);
        let at_lower = !held & (dist - min).simd_lt(max - dist);

        let upper_rhs_wo_bias = (dist - max).simd_min(zero) * inv_dt;
        let lower_rhs_wo_bias = (dist - min).simd_max(zero) * inv_dt;
        let rhs_wo_bias = zero.select(held, lower_rhs_wo_bias.select(at_lower, upper_rhs_wo_bias));

        // Like the contact solver, cap the bias so a deep limit violation recovers over a
        // few steps instead of catapulting the bodies (the erp gain is ~1/dt).
        let max_bias = N::splat(params.max_corrective_velocity());
        let upper_bias = (dist - max).simd_max(zero) * erp_inv_dt;
        let lower_bias = (dist - min).simd_min(zero) * erp_inv_dt;
        let rhs_bias = ((dist - max) * erp_inv_dt)
            .select(held, lower_bias.select(at_lower, upper_bias))
            .simd_clamp(-max_bias, max_bias);
        constraint.rhs = rhs_wo_bias + rhs_bias;
        constraint.rhs_wo_bias = rhs_wo_bias;
        constraint.cfm_coeff = cfm_coeff;
        constraint.impulse_bounds = [
            N::splat(-Real::INFINITY).select(held | at_lower, zero),
            N::splat(Real::INFINITY).select(!at_lower, zero),
        ];

        constraint
    }

    pub fn limit_linear_coupled<const LANES: usize>(
        &self,
        params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        coupled_axes: u8,
        limits: [N; 2],
        writeback_id: WritebackId,
        erp_inv_dt: N,
        cfm_coeff: N,
    ) -> JointConstraint<N, LANES> {
        let zero = N::zero();
        let mut lin_jac: N::Vector = Default::default();
        let mut ang_jac1: N::AngVector = Default::default();
        let mut ang_jac2: N::AngVector = Default::default();

        // The basis axes the distance is not measured along.
        let mut free_axes: [N::Vector; DIM - 1] = Default::default();
        let mut free = 0;
        for i in 0..DIM {
            if coupled_axes & (1 << i) == 0 {
                if free < DIM - 1 {
                    free_axes[free] = self.basis.column(i);
                    free += 1;
                }
            } else {
                let coeff = self.basis.column(i).gdot(self.lin_err);
                lin_jac += self.basis.column(i) * coeff;
                #[cfg(feature = "dim2")]
                {
                    ang_jac1 += self.cmat1_basis[i] * coeff;
                    ang_jac2 += self.cmat2_basis[i] * coeff;
                }
                #[cfg(feature = "dim3")]
                {
                    ang_jac1 += self.cmat1_basis.column(i).into() * coeff;
                    ang_jac2 += self.cmat2_basis.column(i).into() * coeff;
                }
            }
        }

        let dt = N::splat(params.dt);
        let inv_dt = N::splat(params.inv_dt());
        let separation = lin_jac;
        let dist = lin_jac.simd_length();
        let inv_dist = crate::utils::simd_inv(dist);
        lin_jac *= inv_dist;
        ang_jac1 *= inv_dist;
        ang_jac2 *= inv_dist;

        let [min, max] = limits;

        // The upper bound's row (a rope's) pulls the bodies together: a positive
        // impulse closes the distance. It lets them close at any speed and part no
        // faster than reaches the bound within the step.
        let upper_rhs_wo_bias = (dist - max).simd_min(zero) * inv_dt;
        let upper_bias = (dist - max).simd_max(zero) * erp_inv_dt;
        // The lower bound's row is its mirror: a negative impulse pushes the bodies
        // apart, and they close no faster than reaches the bound within the step.
        let lower_rhs_wo_bias = (dist - min).simd_max(zero) * inv_dt;
        let lower_bias = (dist - min).simd_min(zero) * erp_inv_dt;

        // A lower bound of zero or less bounds nothing, since a distance is never
        // negative. A lower bound at the upper one holds the distance there from
        // both sides; otherwise the row holds the bound the distance is nearer.
        let lower = zero.simd_lt(min);
        let held = lower & max.simd_le(min);
        let at_lower = lower & !held & (dist - min).simd_lt(max - dist);

        let rhs_wo_bias = zero.select(held, lower_rhs_wo_bias.select(at_lower, upper_rhs_wo_bias));

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac1);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac2);

        let max_bias = N::splat(params.max_corrective_velocity());
        let rhs_bias = ((dist - max) * erp_inv_dt)
            .select(held, lower_bias.select(at_lower, upper_bias))
            .simd_clamp(-max_bias, max_bias);
        let rhs = rhs_wo_bias + rhs_bias;
        // The stabilization pass keeps the velocity of the chord of the points' paths while
        // the row bears on the bodies (see `JointConstraint::carry_turn_generic`). The lower
        // bound's row pushes the bodies apart, the way the chord parts them already.
        let chord_dt = zero.select(at_lower, dt);
        let impulse_bounds = [
            N::splat(-Real::INFINITY).select(held | at_lower, zero),
            N::splat(Real::INFINITY).select(!at_lower, zero),
        ];

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: N::zero(),
            impulse_bounds,
            lin_jac,
            ang_jac1,
            ang_jac2,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: N::zero(), // Will be set during orthogonalization.
            lhs_scale: N::zero(), // Set by `with_lhs_scale`.
            cfm_coeff,
            cfm_gain: N::zero(),
            rhs,
            rhs_wo_bias,
            turn_arms: [self.anchor_arm1, self.arm2],
            turn_half_dt: N::zero(),
            chord_sep: separation,
            chord_free_axes: free_axes,
            chord_dt,
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }

    pub fn motor_linear<const LANES: usize>(
        &self,
        params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        motor_axis: usize,
        motor_params: &MotorParameters<N>,
        limits: Option<[N; 2]>,
        writeback_id: WritebackId,
    ) -> JointConstraint<N, LANES> {
        let inv_dt = N::splat(params.inv_dt());
        let mut constraint = self.lock_linear(
            params,
            joint_id,
            body1,
            body2,
            motor_axis,
            writeback_id,
            // Set regularization factors to zero.
            // The motor impl. will overwrite them after.
            N::zero(),
            N::zero(),
        );

        let mut rhs_wo_bias = N::zero();
        if motor_params.erp_inv_dt != N::zero() {
            let dist = self.lin_err.gdot(constraint.lin_jac);
            rhs_wo_bias += (dist - motor_params.target_pos) * motor_params.erp_inv_dt;
        }

        let mut target_vel = motor_params.target_vel;
        if let Some(limits) = limits {
            let dist = self.lin_err.gdot(constraint.lin_jac);
            target_vel =
                target_vel.simd_clamp((limits[0] - dist) * inv_dt, (limits[1] - dist) * inv_dt);
        };

        rhs_wo_bias += -target_vel;

        constraint.cfm_coeff = motor_params.cfm_coeff;
        constraint.cfm_gain = motor_params.cfm_gain;
        constraint.impulse_bounds = [-motor_params.max_impulse, motor_params.max_impulse];
        constraint.rhs = rhs_wo_bias;
        constraint.rhs_wo_bias = rhs_wo_bias;
        constraint
    }

    pub fn motor_linear_coupled<const LANES: usize>(
        &self,
        params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        coupled_axes: u8,
        motor_params: &MotorParameters<N>,
        limits: Option<[N; 2]>,
        writeback_id: WritebackId,
    ) -> JointConstraint<N, LANES> {
        let inv_dt = N::splat(params.inv_dt());

        let mut lin_jac: N::Vector = Default::default();
        let mut ang_jac1: N::AngVector = Default::default();
        let mut ang_jac2: N::AngVector = Default::default();

        for i in 0..DIM {
            if coupled_axes & (1 << i) != 0 {
                let coeff = self.basis.column(i).gdot(self.lin_err);
                lin_jac += self.basis.column(i) * coeff;
                #[cfg(feature = "dim2")]
                {
                    ang_jac1 += self.cmat1_basis[i] * coeff;
                    ang_jac2 += self.cmat2_basis[i] * coeff;
                }
                #[cfg(feature = "dim3")]
                {
                    ang_jac1 += self.cmat1_basis.column(i).into() * coeff;
                    ang_jac2 += self.cmat2_basis.column(i).into() * coeff;
                }
            }
        }

        let dist = lin_jac.simd_length();
        let inv_dist = crate::utils::simd_inv(dist);
        lin_jac *= inv_dist;
        ang_jac1 *= inv_dist;
        ang_jac2 *= inv_dist;

        let mut rhs_wo_bias = N::zero();
        if motor_params.erp_inv_dt != N::zero() {
            rhs_wo_bias += (dist - motor_params.target_pos) * motor_params.erp_inv_dt;
        }

        let mut target_vel = motor_params.target_vel;
        if let Some(limits) = limits {
            target_vel =
                target_vel.simd_clamp((limits[0] - dist) * inv_dt, (limits[1] - dist) * inv_dt);
        };

        rhs_wo_bias += -target_vel;

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac1);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac2);

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: N::zero(),
            impulse_bounds: [-motor_params.max_impulse, motor_params.max_impulse],
            lin_jac,
            ang_jac1,
            ang_jac2,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: N::zero(), // Will be set during orthogonalization.
            lhs_scale: N::zero(), // Set by `with_lhs_scale`.
            cfm_coeff: motor_params.cfm_coeff,
            cfm_gain: motor_params.cfm_gain,
            rhs: rhs_wo_bias,
            rhs_wo_bias,
            turn_arms: Default::default(),
            turn_half_dt: N::zero(),
            chord_sep: Default::default(),
            chord_free_axes: Default::default(),
            chord_dt: N::zero(),
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }

    pub fn lock_linear<const LANES: usize>(
        &self,
        params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        locked_axis: usize,
        writeback_id: WritebackId,
        erp_inv_dt: N,
        cfm_coeff: N,
    ) -> JointConstraint<N, LANES> {
        let lin_jac = self.basis.column(locked_axis);
        #[cfg(feature = "dim2")]
        let ang_jac1 = self.cmat1_basis[locked_axis];
        #[cfg(feature = "dim2")]
        let ang_jac2 = self.cmat2_basis[locked_axis];
        #[cfg(feature = "dim3")]
        let ang_jac1 = self.cmat1_basis.column(locked_axis).into();
        #[cfg(feature = "dim3")]
        let ang_jac2 = self.cmat2_basis.column(locked_axis).into();

        let rhs_bias = lin_jac.gdot(self.lin_err) * erp_inv_dt;
        let rhs_wo_bias = N::zero();
        let turn_arms = [self.arm1, self.arm2];

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac1);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac2);

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: N::zero(),
            impulse_bounds: [-N::splat(Real::MAX), N::splat(Real::MAX)],
            lin_jac,
            ang_jac1,
            ang_jac2,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: N::zero(), // Will be set during orthogonalization.
            lhs_scale: N::zero(), // Set by `with_lhs_scale`.
            cfm_coeff,
            cfm_gain: N::zero(),
            rhs: rhs_bias,
            rhs_wo_bias,
            turn_arms,
            turn_half_dt: N::splat(params.dt * 0.5),
            chord_sep: Default::default(),
            chord_free_axes: Default::default(),
            chord_dt: N::zero(),
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }

    /// The relative rotation's angle around `_limited_axis`, measured from `limit`'s center
    /// and wrapped to (-π, π] — the quantity an angular limit row compares against
    /// [`AngularLimitParams::half_range`].
    ///
    /// Measuring the angle itself (rather than a sine of it) keeps the row's gradient with
    /// respect to the joint angle equal to one everywhere on the circle: a sine-space measure
    /// has a vanishing gradient at the antipode of the range's center, where a limit row would
    /// degenerate. [`Self::angle_gradient`] is the row's jacobian.
    pub fn recentered_angle(&self, _limited_axis: usize, limit: &AngularLimitParams<N>) -> N {
        let [c_cos, c_sin] = limit.center;

        // Rotate the angular error by minus the range's center, so the row measures the angle
        // from there instead of from the joint's rest frame (see `AngularLimitParams`).
        #[cfg(feature = "dim2")]
        {
            // `ang_err` is a unit complex here: (cos θ, sin θ), so re-centering is a plain
            // complex product, and `atan2` wraps the result to (-π, π] by itself.
            let re = c_cos * self.ang_err.real() + c_sin * self.ang_err.imag();
            let im = c_cos * self.ang_err.imag() - c_sin * self.ang_err.real();
            im.simd_atan2(re)
        }
        #[cfg(feature = "dim3")]
        {
            // Only the limited axis' imaginary part and the real part of
            // `conj(center) * ang_err` are needed; the two other imaginary components only
            // mix with each other.
            let x = self.ang_err.imag()[_limited_axis];
            let w = self.ang_err.real();
            let sin_half = c_cos * x - c_sin * w;
            let cos_half = c_cos * w + c_sin * x;
            // The re-centered HALF angle, in (-π, π]. Doubling it must wrap back to
            // (-π, π] as a full angle, which is a ±π shift of the half angle whenever it
            // leaves (-π/2, π/2].
            let half = sin_half.simd_atan2(cos_half);
            let half_pi = N::splat(Real::FRAC_PI_2());
            let shift = N::splat(Real::PI()).simd_copysign(half);
            let wrapped_half = (half - shift).select(half.simd_abs().simd_gt(half_pi), half);
            wrapped_half * N::splat(2.0)
        }
    }

    /// The gradient, in world space, of the angle [`Self::recentered_angle`] measures about
    /// `axis` with respect to the relative angular velocity of the two bodies: the jacobian of
    /// an angular limit row.
    ///
    /// The angle is `2 atan2(q_axis, q_w)` of the relative rotation `q`. While the two other
    /// angles are locked (a hinge) `q` turns about `axis` alone and the gradient is that axis
    /// of the first frame. While they are free (a ball joint's twist beside its swing cone),
    /// turning about either of the other axes changes the angle as well, by an amount that
    /// grows with the swing: at a swing `θ` the gradient lies halfway between the two frames'
    /// `axis` directions, `(a1 + a2) / (1 + a1·a2)`. A row along `a1` alone reads the twist's
    /// rate wrong by up to `tan(θ / 2)` of the swing's sweep, and the joint twists past its
    /// range while it slides along its cone.
    #[cfg(feature = "dim3")]
    pub fn angle_gradient(&self, axis: usize) -> N::Vector {
        let q = self.ang_err.imag();
        let w = self.ang_err.real();
        let j = (axis + 1) % 3;
        let k = (axis + 2) % 3;
        // `w² + q_axis²` is `cos²(θ / 2)` of the swing `θ` away from `axis`; it vanishes only
        // with the two frames' axes opposite, where the angle about `axis` is undefined. The
        // floor holds the gradient finite there (a swing within half a degree of a half turn).
        let plane = (w * w + q[axis] * q[axis]).simd_max(N::splat(ANGLE_GRADIENT_MIN_PLANE));
        let inv_plane = N::one() / plane;
        let along_j = (w * q[k] + q[axis] * q[j]) * inv_plane;
        let along_k = (q[axis] * q[k] - w * q[j]) * inv_plane;
        self.basis.column(axis) + self.basis.column(j) * along_j + self.basis.column(k) * along_k
    }

    /// The limit is measured as the wrapped joint angle relative to the middle of the
    /// allowed range (see [`AngularLimitParams`]).
    pub fn limit_angular<const LANES: usize>(
        &self,
        _params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        _limited_axis: usize,
        limit: AngularLimitParams<N>,
        writeback_id: WritebackId,
        erp_inv_dt: N,
        cfm_coeff: N,
    ) -> JointConstraint<N, LANES> {
        let zero = N::zero();
        let ang = self.recentered_angle(_limited_axis, &limit);
        let ang_limits = [-limit.half_range, limit.half_range];
        let min_enabled = ang.simd_le(ang_limits[0]);
        let max_enabled = ang_limits[1].simd_le(ang);

        let impulse_bounds = [
            N::splat(-Real::INFINITY).select(min_enabled, zero),
            N::splat(Real::INFINITY).select(max_enabled, zero),
        ];

        #[cfg(feature = "dim2")]
        let ang_jac = N::AngVector::one();
        #[cfg(feature = "dim3")]
        let ang_jac = self.angle_gradient(_limited_axis).into();
        let rhs_wo_bias = N::zero();
        // Like the contact solver, cap the bias so a deep limit violation recovers over a
        // few steps instead of catapulting the bodies (the erp gain is ~1/dt and the wrapped
        // angular error can approach π).
        let max_bias = N::splat(_params.max_corrective_velocity());
        let rhs_bias = (((ang - ang_limits[1]).simd_max(zero)
            - (ang_limits[0] - ang).simd_max(zero))
            * erp_inv_dt)
            .simd_clamp(-max_bias, max_bias);

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac);

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: N::zero(),
            impulse_bounds,
            lin_jac: Default::default(),
            ang_jac1: ang_jac,
            ang_jac2: ang_jac,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: N::zero(), // Will be set during orthogonalization.
            lhs_scale: N::zero(), // Set by `with_lhs_scale`.
            cfm_coeff,
            cfm_gain: N::zero(),
            rhs: rhs_wo_bias + rhs_bias,
            rhs_wo_bias,
            turn_arms: Default::default(),
            turn_half_dt: N::zero(),
            chord_sep: Default::default(),
            chord_free_axes: Default::default(),
            chord_dt: N::zero(),
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }

    pub fn motor_angular<const LANES: usize>(
        &self,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        _motor_axis: usize,
        motor_params: &MotorParameters<N>,
        writeback_id: WritebackId,
    ) -> JointConstraint<N, LANES> {
        #[cfg(feature = "dim2")]
        let ang_jac = N::AngVector::one();
        #[cfg(feature = "dim3")]
        let ang_jac = self.basis.column(_motor_axis).into();

        let mut rhs_wo_bias = N::zero();
        if motor_params.erp_inv_dt != N::zero() {
            let ang_dist;

            #[cfg(feature = "dim2")]
            {
                ang_dist = self.ang_err.angle();
            }

            #[cfg(feature = "dim3")]
            {
                // Clamp the component from -1.0 to 1.0 to account for slight imprecision
                let clamped_err = self.ang_err.imag()[_motor_axis].simd_clamp(-N::one(), N::one());
                ang_dist = clamped_err.simd_asin() * N::splat(2.0);
            }

            let target_ang = motor_params.target_pos;
            rhs_wo_bias += utils::smallest_abs_diff_between_angles(ang_dist, target_ang)
                * motor_params.erp_inv_dt;
        }

        rhs_wo_bias += -motor_params.target_vel;

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac);

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: N::zero(),
            impulse_bounds: [-motor_params.max_impulse, motor_params.max_impulse],
            lin_jac: Default::default(),
            ang_jac1: ang_jac,
            ang_jac2: ang_jac,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: N::zero(), // Will be set during orthogonalization.
            lhs_scale: N::zero(), // Set by `with_lhs_scale`.
            cfm_coeff: motor_params.cfm_coeff,
            cfm_gain: motor_params.cfm_gain,
            rhs: rhs_wo_bias,
            rhs_wo_bias,
            turn_arms: Default::default(),
            turn_half_dt: N::zero(),
            chord_sep: Default::default(),
            chord_free_axes: Default::default(),
            chord_dt: N::zero(),
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }

    pub fn lock_angular<const LANES: usize>(
        &self,
        _params: &IntegrationParameters,
        joint_id: [JointIndex; LANES],
        body1: &JointSolverBody<N, LANES>,
        body2: &JointSolverBody<N, LANES>,
        _locked_axis: usize,
        writeback_id: WritebackId,
        erp_inv_dt: N,
        cfm_coeff: N,
    ) -> JointConstraint<N, LANES> {
        #[cfg(feature = "dim2")]
        let ang_jac = N::AngVector::one();
        #[cfg(feature = "dim3")]
        let ang_jac = self.ang_basis.column(_locked_axis).into();

        let rhs_wo_bias = N::zero();
        #[cfg(feature = "dim2")]
        let rhs_bias = self.ang_err.imag() * erp_inv_dt;
        #[cfg(feature = "dim3")]
        let rhs_bias = self.ang_err.imag()[_locked_axis] * erp_inv_dt;

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac);

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: N::zero(),
            impulse_bounds: [-N::splat(Real::MAX), N::splat(Real::MAX)],
            lin_jac: Default::default(),
            ang_jac1: ang_jac,
            ang_jac2: ang_jac,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: N::zero(), // Will be set during orthogonalization.
            lhs_scale: N::zero(), // Set by `with_lhs_scale`.
            cfm_coeff,
            cfm_gain: N::zero(),
            rhs: rhs_wo_bias + rhs_bias,
            rhs_wo_bias,
            turn_arms: Default::default(),
            turn_half_dt: N::zero(),
            chord_sep: Default::default(),
            chord_free_axes: Default::default(),
            chord_dt: N::zero(),
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }

    /// The inverse mass orthogonalization would leave each row were the bodies free to translate
    /// along every axis, which [`Self::finalize_constraints`] measures what it does leave the row
    /// against. Zero in the lanes where neither body has its translation locked along some axes and
    /// free along others, and `None` where every lane is such.
    fn unlocked_inverse_masses<const LANES: usize>(
        constraints: &[JointConstraint<N, LANES>],
    ) -> Option<[N; SPATIAL_DIM]> {
        let mut masses = [N::zero(); SPATIAL_DIM];
        let (im1, im2) = (constraints[0].im1, constraints[0].im2);
        // A body's inverse mass is the same along each axis its translation is free on.
        let along_free_axes = |im: N::Vector| (1..DIM).fold(im[0], |most, i| most.simd_max(im[i]));
        let (free1, free2) = (along_free_axes(im1), along_free_axes(im2));
        let taken = (0..DIM).fold(N::zero(), |taken, i| {
            taken + (free1 - im1[i]) + (free2 - im2[i])
        });
        let locked = taken.simd_gt(N::zero());
        if locked.none() {
            return None;
        }

        let im = free1 + free2;
        // A group holds at most one row an axis.
        let mut rows = [constraints[0]; SPATIAL_DIM];
        let rows = &mut rows[..constraints.len()];
        rows.copy_from_slice(constraints);
        for j in 0..rows.len() {
            let c_j = rows[j];
            let dot_jj = c_j.lin_jac.gdot(c_j.lin_jac) * im
                + c_j.ii_ang_jac1.gdot(c_j.ang_jac1)
                + c_j.ii_ang_jac2.gdot(c_j.ang_jac2);
            masses[j] = dot_jj.select(locked, N::zero());

            if c_j.impulse_bounds != [-N::splat(Real::MAX), N::splat(Real::MAX)] {
                continue;
            }

            let independent = dot_jj.simd_gt(c_j.lhs_scale * N::splat(DEPENDENT_ROW_TOLERANCE));
            let inv_dot_jj = crate::utils::simd_inv(dot_jj).select(independent, N::zero());
            for c_i in &mut rows[j + 1..] {
                let dot_ij = c_i.lin_jac.gdot(c_j.lin_jac) * im
                    + c_i.ii_ang_jac1.gdot(c_j.ang_jac1)
                    + c_i.ii_ang_jac2.gdot(c_j.ang_jac2);
                let coeff = dot_ij * inv_dot_jj;
                c_i.lin_jac -= c_j.lin_jac * coeff;
                c_i.ang_jac1 -= c_j.ang_jac1 * coeff;
                c_i.ang_jac2 -= c_j.ang_jac2 * coeff;
                c_i.ii_ang_jac1 -= c_j.ii_ang_jac1 * coeff;
                c_i.ii_ang_jac2 -= c_j.ii_ang_jac2 * coeff;
            }
        }
        Some(masses)
    }

    /// Finalizes a joint's motor rows against `holds`, the rows of the same joint that hold its
    /// bodies together, finalized before: each motor row is freed of the motion the unbounded
    /// ones among them take, then the motor rows are finalized among themselves.
    ///
    /// What is left of a motor row is the motion the joint leaves its axis: a hinge's motor
    /// turns its body about the hinge, wherever along the body the hinge sits, and its inverse
    /// mass is that motion's, `1 / (I + m r^2)` for a body whose centre of mass stands `r` from
    /// a hinge on a fixed one. A motor's stiffness and damping per unit of acceleration are
    /// scaled by that inverse mass, so scaled by the body's own turning about its centre they
    /// were `(I + m r^2) / I` times too soft, and a gate hinged at its edge swung past its
    /// target and rang about it. A motor holding a velocity reached it over as many sweeps as
    /// that ratio, each lock row taking back most of the turn the motor had just given; freed
    /// of them it reaches it in one.
    ///
    /// The row's impulse stays the motor's own force along its axis: freeing the row of a lock
    /// gives the lock's share of the push to the lock.
    pub fn finalize_motors<const LANES: usize>(
        motors: &mut [JointConstraint<N, LANES>],
        holds: &[JointConstraint<N, LANES>],
    ) {
        if motors.is_empty() {
            return;
        }

        let unbounded = [-N::splat(Real::MAX), N::splat(Real::MAX)];
        for hold in holds.iter().filter(|hold| hold.impulse_bounds == unbounded) {
            // Its inverse mass, read off `inv_lhs`, which is zero on an emptied row.
            let inv_dot = hold.inv_lhs * (N::one() + hold.cfm_coeff);
            let im_lin_jac = (hold.im1 + hold.im2).component_mul(&hold.lin_jac);
            for motor in &mut *motors {
                let dot = motor.lin_jac.gdot(im_lin_jac)
                    + motor.ang_jac1.gdot(hold.ii_ang_jac1)
                    + motor.ang_jac2.gdot(hold.ii_ang_jac2);
                let coeff = dot * inv_dot;

                motor.lin_jac -= hold.lin_jac * coeff;
                motor.ang_jac1 -= hold.ang_jac1 * coeff;
                motor.ang_jac2 -= hold.ang_jac2 * coeff;
                motor.ii_ang_jac1 -= hold.ii_ang_jac1 * coeff;
                motor.ii_ang_jac2 -= hold.ii_ang_jac2 * coeff;
                motor.rhs_wo_bias -= hold.rhs_wo_bias * coeff;
                motor.rhs -= hold.rhs * coeff;
            }
        }

        Self::finalize_constraints(motors);
    }

    /// Orthogonalize the constraints and set their inv_lhs field.
    pub fn finalize_constraints<const LANES: usize>(constraints: &mut [JointConstraint<N, LANES>]) {
        let len = constraints.len();

        if len == 0 {
            return;
        }

        let imsum = constraints[0].im1 + constraints[0].im2;
        let unlocked = Self::unlocked_inverse_masses(constraints);

        // Use the modified Gram-Schmidt orthogonalization.
        for j in 0..len {
            let c_j = &mut constraints[j];
            let mut dot_jj = c_j.lin_jac.gdot(imsum.component_mul(&c_j.lin_jac))
                + c_j.ii_ang_jac1.gdot(c_j.ang_jac1)
                + c_j.ii_ang_jac2.gdot(c_j.ang_jac2);

            // A row with no inverse mass left, because the bodies' locks or the rows before it
            // already hold what it asks for, is emptied: it then gets a zero `inv_lhs` and
            // removes nothing from the rows after it. So is a row the bodies' translation locks
            // leave no more than rounding of what it would have without them.
            let mut independent = dot_jj.simd_gt(c_j.lhs_scale * N::splat(DEPENDENT_ROW_TOLERANCE));
            if let Some(unlocked) = &unlocked {
                independent =
                    independent & dot_jj.simd_gt(unlocked[j] * N::splat(UNLOCKED_SHARE_TOLERANCE));
            }
            let kept = N::one().select(independent, N::zero());
            c_j.lin_jac *= kept;
            c_j.ang_jac1 *= kept;
            c_j.ang_jac2 *= kept;
            c_j.ii_ang_jac1 *= kept;
            c_j.ii_ang_jac2 *= kept;
            c_j.rhs *= kept;
            c_j.rhs_wo_bias *= kept;

            // A row the bodies' translation locks leave a share `s` of its inverse mass corrects
            // `(2 s / (s + 1))²` of its error a substep: all of it where they take nothing, and
            // none where they take everything. Correcting an error by turning a body whose arm
            // along the row is a small `φ` turns it `1 / φ` times the error, the way the sign of
            // `φ` says, so a whole correction threw a hinge chain held to a plane, and one
            // dropped below some share kept it swaying about that share.
            if let Some(unlocked) = &unlocked {
                let limited = N::zero().simd_lt(unlocked[j]);
                let held = (dot_jj + dot_jj) * crate::utils::simd_inv(dot_jj + unlocked[j]);
                let held = held.simd_min(N::one());
                let share = (held * held).select(limited, N::one());
                let rhs = c_j.rhs_wo_bias + (c_j.rhs - c_j.rhs_wo_bias) * share;
                c_j.rhs = rhs.select(limited, c_j.rhs);
                c_j.turn_half_dt *= share;
                c_j.chord_dt *= share;
            }
            dot_jj *= kept;

            let cfm_gain = dot_jj * c_j.cfm_coeff + c_j.cfm_gain;
            let inv_dot_jj = crate::utils::simd_inv(dot_jj);
            c_j.inv_lhs = crate::utils::simd_inv(dot_jj + cfm_gain) * kept; // Don’t forget to update the inv_lhs.
            c_j.cfm_gain = cfm_gain;

            if c_j.impulse_bounds != [-N::splat(Real::MAX), N::splat(Real::MAX)] {
                // Don't remove constraints with limited forces from the others
                // because they may not deliver the necessary forces to fulfill
                // the removed parts of other constraints.
                continue;
            }

            for i in (j + 1)..len {
                let (c_i, c_j) = constraints.index_mut_const(i, j);

                let dot_ij = c_i.lin_jac.gdot(imsum.component_mul(&c_j.lin_jac))
                    + c_i.ii_ang_jac1.gdot(c_j.ang_jac1)
                    + c_i.ii_ang_jac2.gdot(c_j.ang_jac2);
                let coeff = dot_ij * inv_dot_jj;

                c_i.lin_jac -= c_j.lin_jac * coeff;
                c_i.ang_jac1 -= c_j.ang_jac1 * coeff;
                c_i.ang_jac2 -= c_j.ang_jac2 * coeff;
                c_i.ii_ang_jac1 -= c_j.ii_ang_jac1 * coeff;
                c_i.ii_ang_jac2 -= c_j.ii_ang_jac2 * coeff;
                c_i.rhs_wo_bias -= c_j.rhs_wo_bias * coeff;
                c_i.rhs -= c_j.rhs * coeff;
            }
        }
    }
}

impl JointConstraintHelper<Real> {
    #[cfg(feature = "dim3")]
    pub fn limit_angular_coupled(
        &self,
        _params: &IntegrationParameters,
        joint_id: [JointIndex; 1],
        body1: &JointSolverBody<Real, 1>,
        body2: &JointSolverBody<Real, 1>,
        coupled_axes: u8,
        limits: [Real; 2],
        writeback_id: WritebackId,
        erp_inv_dt: Real,
        cfm_coeff: Real,
    ) -> JointConstraint<Real, 1> {
        // NOTE: right now, this only supports exactly 2 coupled axes.
        let ang_coupled_axes = coupled_axes >> DIM;
        assert_eq!(ang_coupled_axes.count_ones(), 2);
        let not_coupled_index = ang_coupled_axes.trailing_ones() as usize;
        let axis1 = self.basis.column(not_coupled_index);
        let axis2 = self.basis2.column(not_coupled_index);

        let rot = Rot3::from_rotation_arc(axis1, axis2);
        let (mut ang_jac, angle) = rot.to_axis_angle();

        if angle == 0.0 {
            ang_jac = axis1.orthonormal_basis()[0];
        }

        let min_enabled = angle <= limits[0];
        let max_enabled = limits[1] <= angle;

        let impulse_bounds = [
            if min_enabled { -Real::INFINITY } else { 0.0 },
            if max_enabled { Real::INFINITY } else { 0.0 },
        ];

        let rhs_wo_bias = 0.0;

        // See `limit_angular`: the bias is capped so deep violations don't catapult.
        let max_bias = _params.max_corrective_velocity();
        let rhs_bias = (((angle - limits[1]).max(0.0) - (limits[0] - angle).max(0.0)) * erp_inv_dt)
            .clamp(-max_bias, max_bias);

        let ii_ang_jac1 = body1.ii.transform_vector(ang_jac);
        let ii_ang_jac2 = body2.ii.transform_vector(ang_jac);

        JointConstraint {
            joint_id,
            solver_vel1: body1.solver_vel,
            solver_vel2: body2.solver_vel,
            im1: body1.im,
            im2: body2.im,
            impulse: 0.0,
            impulse_bounds,
            lin_jac: Default::default(),
            ang_jac1: ang_jac,
            ang_jac2: ang_jac,
            ii_ang_jac1,
            ii_ang_jac2,
            inv_lhs: 0.0, // Will be set during orthogonalization.
            lhs_scale: 0.0, // Set by `with_lhs_scale`.
            cfm_coeff,
            cfm_gain: 0.0,
            rhs: rhs_wo_bias + rhs_bias,
            rhs_wo_bias,
            turn_arms: Default::default(),
            turn_half_dt: 0.0,
            chord_sep: Default::default(),
            chord_free_axes: Default::default(),
            chord_dt: 0.0,
            writeback_id,
        }
        .with_lhs_scale(body1, body2)
    }
}

#[cfg(all(test, feature = "dim3"))]
mod test {
    use super::*;
    use crate::math::{Pose, Real, Rotation, Vector};

    /// The limit row measures the wrapped re-centered joint angle with the plain joint
    /// axis as its jacobian; for that pair to be consistent, the measure's slope with
    /// respect to the joint angle must be exactly one everywhere on the circle (away from
    /// the wrap discontinuity at the antipode of the range's center). A sine-space
    /// measure fails this: its gradient vanishes at the antipode, degenerating the row
    /// (issue #499 follow-up).
    #[test]
    fn recentered_angle_slope_is_one_everywhere() {
        let helper_at = |theta: Real| {
            JointConstraintHelper::<Real>::new(
                &Pose::IDENTITY,
                &Pose::from_rotation(Rotation::from_axis_angle(Vector::X, theta)),
                &Vector::ZERO,
                &Vector::ZERO,
                0,
            )
        };
        for center_deg in [-180, -135, -90, 0, 45, 135, 180] {
            let limit = AngularLimitParams::<Real>::new(
                (center_deg as Real - 45.0).to_radians(),
                (center_deg as Real + 45.0).to_radians(),
            );
            // At the center of the range the measure is zero; at the limits, ±half_range.
            let at_center =
                helper_at((center_deg as Real).to_radians()).recentered_angle(0, &limit);
            assert!(at_center.abs() < 1.0e-5, "center {center_deg}: {at_center}");
            let at_max =
                helper_at((center_deg as Real + 45.0).to_radians()).recentered_angle(0, &limit);
            assert!(
                (at_max - Real::to_radians(45.0)).abs() < 1.0e-4,
                "center {center_deg}: at_max {at_max}"
            );

            for theta_deg in (-350..=350).step_by(7) {
                let theta = (theta_deg as Real).to_radians();
                let eps = 1.0e-3;
                let a0 = helper_at(theta - eps).recentered_angle(0, &limit);
                let a1 = helper_at(theta + eps).recentered_angle(0, &limit);
                // Skip the wrap discontinuity itself.
                if (a1 - a0).abs() > 1.0 {
                    continue;
                }
                let slope = (a1 - a0) / (2.0 * eps);
                assert!(
                    (slope - 1.0).abs() < 1.0e-2,
                    "center {center_deg} theta {theta_deg}: slope {slope}"
                );
            }
        }
    }

    /// An angular limit row's jacobian is the gradient of the angle it measures: turning
    /// the second frame by a small angle about any world axis changes the measured angle
    /// by the jacobian's component along that axis, whatever the swing between the frames.
    #[cfg(feature = "dim3")]
    #[test]
    fn angle_gradient_is_the_measured_angles_derivative() {
        let limit = AngularLimitParams::<Real>::new(-1.0, 1.0);
        let eps: Real = 1.0e-3;
        let turns = [
            Rotation::IDENTITY,
            Rotation::from_axis_angle(Vector::Y, 0.7),
            Rotation::from_axis_angle(Vector::new(0.3, 0.8, -0.5).normalize(), 1.2),
            Rotation::from_axis_angle(Vector::new(-0.6, 0.2, 0.77).normalize(), 2.4),
            Rotation::from_axis_angle(Vector::Z, 0.5) * Rotation::from_axis_angle(Vector::X, 0.4),
        ];
        let frame1_turn = Rotation::from_axis_angle(Vector::new(1.0, -2.0, 0.5).normalize(), 0.9);
        for turn in turns {
            let frame1 = Pose::from_rotation(frame1_turn);
            let frame2 = Pose::from_rotation(frame1_turn * turn);
            let helper = JointConstraintHelper::<Real>::new(&frame1, &frame2, &Vector::ZERO, &Vector::ZERO, 0);
            for axis in 0..3 {
                let gradient = helper.angle_gradient(axis);
                for world_axis in [Vector::X, Vector::Y, Vector::Z] {
                    let angle_at = |delta: Real| {
                        let moved = Pose::from_rotation(Rotation::from_axis_angle(world_axis, delta) * frame2.rotation);
                        JointConstraintHelper::<Real>::new(&frame1, &moved, &Vector::ZERO, &Vector::ZERO, 0)
                            .recentered_angle(axis, &limit)
                    };
                    let slope = (angle_at(eps) - angle_at(-eps)) / (2.0 * eps);
                    let expected = gradient.dot(world_axis);
                    assert!(
                        (slope - expected).abs() < 2.0e-2 * (1.0 + expected.abs()),
                        "turn {turn:?} axis {axis} about {world_axis:?}: measured {slope}, jacobian {expected}"
                    );
                }
            }
        }
    }
}
