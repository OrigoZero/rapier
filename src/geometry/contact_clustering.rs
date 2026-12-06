//! Solver-side clustering of contact manifolds that lie on one contact plane.
//!
//! Composite shapes produce one manifold per subshape; on flat patches most share a normal,
//! giving the solver redundant constraints for one contact plane. This merges the manifolds
//! whose normals agree and whose points lie on the same pair of planes into "cluster"
//! manifolds rebuilt every frame — only clusters reach the solver; the
//! per-subshape manifolds stay untouched for user-facing queries and events. Warm-start impulses
//! live in the cluster points, kept by nearest-position matching (cluster identity is unstable).

use crate::alloc_prelude::*;
use crate::geometry::{ContactManifold, ContactManifoldData};
use crate::math::{Real, Vector};

/// Two manifolds are merged if their contact normals agree within ~5.1 degrees.
const COS_MERGE_ANGLE: Real = 0.996;
/// Hard cap on points per cluster (the solver stores point indices as `u8`). Reduction
/// selects at most 4 for the constraints; keeping all deduplicated points until then makes
/// selection and warm-start transfer independent of the manifold iteration order.
const MAX_CLUSTER_POINTS: usize = 255;

fn manifold_normal1(manifold: &ContactManifold) -> Vector {
    manifold
        .subshape_pos1()
        .map(|p| p.rotation * manifold.local_n1)
        .unwrap_or(manifold.local_n1)
}

/// Where a manifold's points stand along its normal, in the first shape's frame: the plane its
/// first shape's points lie on, and the plane its second shape's points lie on (each the mean
/// over the points). Two manifolds with parallel normals touch one contact plane only when both
/// match: a composite's parts at different heights over a floor (a cup's floor and the bottoms of
/// its walls above it) have parallel normals and planes a wall's height apart.
fn contact_planes(manifold: &ContactManifold, n1: Vector) -> (Real, Real) {
    let pos1 = manifold.subshape_pos1();
    let count = manifold.points.len().max(1) as Real;
    let (mut plane1, mut plane2) = (0.0, 0.0);
    for pt in &manifold.points {
        let p1 = pos1.map(|p| *p * pt.local_p1).unwrap_or(pt.local_p1);
        let along = p1.dot(n1);
        plane1 += along;
        plane2 += along + pt.dist;
    }
    (plane1 / count, plane2 / count)
}

fn has_warmstart_data(data: &crate::geometry::ContactData) -> bool {
    data.impulse != 0.0 || data.warmstart_impulse != 0.0
}

/// Rebuilds `out` as the cluster manifolds for `manifolds`, transferring warm-start data from
/// `prev` (the clusters solved at the previous step). Buffers in `out` are reused.
pub(crate) fn cluster_manifolds_for_solver(
    manifolds: &[ContactManifold],
    prev: &[ContactManifold],
    out: &mut Vec<ContactManifold>,
    prediction_distance: Real,
) {
    let dedup_eps = prediction_distance * 0.25;
    let dedup_eps_sq = dedup_eps * dedup_eps;

    let mut num_out = 0;

    for manifold in manifolds {
        if manifold.points.is_empty() {
            continue;
        }

        let n1 = manifold_normal1(manifold);
        let (plane1, plane2) = contact_planes(manifold, n1);
        // A cluster's points are already in the first shape's frame, on the planes of the
        // manifolds it holds.
        let cluster_id = out[..num_out].iter().position(|c| {
            if c.local_n1.dot(n1) < COS_MERGE_ANGLE {
                return false;
            }
            let (c1, c2) = contact_planes(c, n1);
            (plane1 - c1).abs() <= dedup_eps && (plane2 - c2).abs() <= dedup_eps
        });

        let cluster_id = match cluster_id {
            Some(id) => id,
            None => {
                if num_out == out.len() {
                    out.push(ContactManifold::new());
                }

                let cluster = &mut out[num_out];
                cluster.points.clear();
                cluster.local_n1 = n1;
                cluster.local_n2 = manifold
                    .subshape_pos2()
                    .map(|p| p.rotation * manifold.local_n2)
                    .unwrap_or(manifold.local_n2);
                cluster.subshape1 = manifold.subshape1;
                cluster.subshape2 = manifold.subshape2;
                cluster.set_subshape_pos1(None);
                cluster.set_subshape_pos2(None);
                // Reset the solver data but keep the allocated solver_contacts buffer.
                let solver_contacts = core::mem::take(&mut cluster.data.solver_contacts);
                cluster.data = ContactManifoldData::default();
                cluster.data.solver_contacts = solver_contacts;
                cluster.data.solver_contacts.clear();

                num_out += 1;
                num_out - 1
            }
        };

        let cluster = &mut out[cluster_id];

        for pt in &manifold.points {
            let mut pt = *pt;
            if let Some(pos1) = manifold.subshape_pos1() {
                pt.local_p1 = *pos1 * pt.local_p1;
            }
            if let Some(pos2) = manifold.subshape_pos2() {
                pt.local_p2 = *pos2 * pt.local_p2;
            }
            // The warm-start data is transferred from `prev` below, not from the
            // per-subshape manifolds (the solver never writes those back).
            pt.data = Default::default();

            // Deduplicate points that are nearly coincident (e.g. generated on both
            // sides of a shared triangle edge): keep the deepest one.
            if let Some(existing) = cluster
                .points
                .iter_mut()
                .find(|c| (c.local_p1 - pt.local_p1).length_squared() < dedup_eps_sq)
            {
                if pt.dist < existing.dist {
                    *existing = pt;
                }
            } else if cluster.points.len() < MAX_CLUSTER_POINTS {
                cluster.points.push(pt);
            } else if let Some(shallowest) = cluster.points.iter_mut().max_by(|a, b| {
                a.dist
                    .partial_cmp(&b.dist)
                    .unwrap_or(core::cmp::Ordering::Equal)
            }) {
                if pt.dist < shallowest.dist {
                    *shallowest = pt;
                }
            }
        }
    }

    out.truncate(num_out);

    transfer_warmstart_data(prev, out, prediction_distance);
}

/// Copies warm-start data from `prev` manifold points into the best-matching points of
/// `targets` (nearest-position in the first shape's local space). Each previous point is
/// consumed at most once, so impulses are never duplicated.
pub(crate) fn transfer_warmstart_data(
    prev: &[ContactManifold],
    targets: &mut [ContactManifold],
    prediction_distance: Real,
) {
    let match_eps_sq = prediction_distance * prediction_distance;

    for prev_manifold in prev {
        for prev_pt in &prev_manifold.points {
            if !has_warmstart_data(&prev_pt.data) {
                continue;
            }

            let mut best: Option<(usize, usize)> = None;
            let mut best_dist_sq = match_eps_sq;

            for (target_id, target) in targets.iter().enumerate() {
                if target.local_n1.dot(prev_manifold.local_n1) < COS_MERGE_ANGLE {
                    continue;
                }

                for (pt_id, pt) in target.points.iter().enumerate() {
                    if has_warmstart_data(&pt.data) {
                        // Already claimed by a previous point.
                        continue;
                    }

                    let p1 = target
                        .subshape_pos1()
                        .map(|pos| pos * pt.local_p1)
                        .unwrap_or(pt.local_p1);
                    let dist_sq = (p1 - prev_pt.local_p1).length_squared();

                    if dist_sq < best_dist_sq {
                        best = Some((target_id, pt_id));
                        best_dist_sq = dist_sq;
                    }
                }
            }

            if let Some((target_id, pt_id)) = best {
                targets[target_id].points[pt_id].data = prev_pt.data;
            }
        }
    }
}

#[cfg(all(test, feature = "dim3"))]
mod tests {
    use super::*;
    use crate::geometry::Contact;
    use parry::shape::PackedFeatureId;

    /// A manifold of four contact points on the first shape's plane `y = 0`, normal +y, the
    /// second shape's points `dist` above it, around (x, z).
    fn square(x: Real, z: Real, dist: Real) -> ContactManifold {
        let mut manifold = ContactManifold::new();
        manifold.local_n1 = Vector::Y;
        manifold.local_n2 = -Vector::Y;
        for (dx, dz) in [(-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02)] {
            let p1 = Vector::new(x + dx, 0.0, z + dz);
            manifold.points.push(Contact::new(
                p1,
                p1 + Vector::Y * dist,
                PackedFeatureId::UNKNOWN,
                PackedFeatureId::UNKNOWN,
                dist,
            ));
        }
        manifold
    }

    #[test]
    fn manifolds_on_one_contact_plane_share_a_cluster() {
        let manifolds = [square(-0.03, 0.0, 0.0005), square(0.03, 0.0, 0.0005), square(0.0, 0.03, 0.0004)];
        let mut out = Vec::new();
        cluster_manifolds_for_solver(&manifolds, &[], &mut out, 0.02);
        assert_eq!(out.len(), 1, "three manifolds on one plane make one cluster");
        assert_eq!(out[0].points.len(), 12);
    }

    /// A cup's floor parts touch the ground while the bottoms of its wall parts stand 16 mm
    /// above it, inside the prediction distance and with the same normal: they are not one
    /// contact plane, so the floor's cluster keeps its own points to choose its four from.
    #[test]
    fn parallel_manifolds_at_different_heights_stay_apart() {
        let manifolds = [square(-0.03, 0.0, 0.0005), square(0.03, 0.0, 0.0005), square(0.0, 0.0, 0.0167)];
        let mut out = Vec::new();
        cluster_manifolds_for_solver(&manifolds, &[], &mut out, 0.02);
        assert_eq!(out.len(), 2, "the raised manifold is a cluster of its own");
        let floor = out.iter().find(|c| c.points.iter().all(|p| p.dist < 0.001)).expect("the floor's cluster");
        assert_eq!(floor.points.len(), 8);
    }
}
