//! Substep solve groups: the awake set partitioned by effective `additional_solver_iterations`
//! and `additional_pgs_iterations` (max over each awake connected component), grouped by count
//! into contiguous ranges. Applied (reorder, re-stamp, epoch bump) only when not already grouped.

use super::IslandManager;
use super::stack_substeps::{
    StackDepthWorkspace, load_accelerations, read_touching_pairs, shallowest_raised_depth,
    stack_depths, stack_extra_substeps,
};
use super::tension_substeps::{tension_extra_substeps, tension_tilt_rates};
use crate::data::union_find::UnionFind;
use crate::dynamics::{
    ImpulseJointSet, IntegrationParameters, MultibodyJointSet, RigidBodyHandle, RigidBodySet,
    SoftBodySet,
};
use crate::geometry::{ColliderHandle, ColliderSet, ContactPair, NarrowPhase};
use crate::math::{Real, Vector};
use crate::pipeline::PhysicsHooks;
use alloc::vec::Vec;
use core::ops::Range;

/// A contiguous range of the awake island's bodies sharing one substep count. Ranges are ordered
/// by decreasing `extra_iters`, so kinematic bodies (never merged, assigned to the highest-cadence
/// group they touch) are integrated before any lower-cadence group solves against them.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub(crate) struct SolveGroup {
    /// Range into the awake island's `bodies` (== solver-body slot range).
    pub body_range: Range<usize>,
    /// Extra substeps for this group, on top of
    /// `IntegrationParameters::num_solver_iterations`.
    pub extra_iters: u32,
    /// Extra internal PGS iterations per substep for this group, on top of
    /// `IntegrationParameters::num_internal_pgs_iterations`.
    pub extra_pgs: u32,
}

/// The partition key of a body: its extra substeps in the high half, its extra PGS iterations
/// in the low half, so the groups sort by substep cadence first.
#[inline]
fn key(extra_substeps: u32, extra_pgs: u32) -> u32 {
    (extra_substeps.min(0xFFFF) << 16) | extra_pgs.min(0xFFFF)
}

/// The element-wise maximum of two keys (a component takes the largest of each count).
#[inline]
fn max_key(a: u32, b: u32) -> u32 {
    key((a >> 16).max(b >> 16), (a & 0xFFFF).max(b & 0xFFFF))
}

/// Workspace state for [`IslandManager::update_substep_groups`], kept to reuse
/// allocations across steps.
#[derive(Clone, Default)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub(crate) struct SubstepGroupsWorkspace {
    uf: UnionFind,
    /// Effective key per awake body slot (component max of each count, see `key`).
    keys: Vec<u32>,
    /// Distinct keys in use, sorted descending.
    distinct: Vec<u32>,
    /// Scatter cursors/counts per distinct key.
    offsets: Vec<usize>,
    /// Reorder workspace for the awake `bodies` vec.
    workspace: Vec<RigidBodyHandle>,
    /// Per awake body slot: the square of the angular frequency at which the tension of its
    /// joints tilts it (see `tension_substeps`).
    tension_rates: Vec<Real>,
    /// Per awake body slot: how deep up a stack it rests and the load it bears there (see
    /// `stack_substeps`).
    stack: StackDepthWorkspace,
}

impl IslandManager {
    /// Recomputes the awake set's substep solve-groups, reordering the awake island's body list so
    /// groups are contiguous (descending extra count). Must run after `update_islands` (last
    /// mutator of the awake body list) and before anything consumes body order or stamps
    /// solver-body indices. `any_extra` = caller's OR of `additional_solver_iterations > 0`. A
    /// body's extra substeps are the greatest of the ones it is set to, the ones the tension of
    /// its joints asks for at `params`' step length and substeps (`tension_substeps`), and the
    /// ones the depth of the stack it rests in asks for under the load `gravity`, the hooks'
    /// gravity and its forces put on it (`stack_substeps`); when no body asks for any this is one
    /// pass over the joints and the awake bodies, and one over the awake bodies' contact pairs
    /// when the awake bodies are enough to stack deep enough to ask (empty groups = one implicit
    /// whole-set group).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_substep_groups(
        &mut self,
        any_extra: bool,
        params: &IntegrationParameters,
        bodies: &mut RigidBodySet,
        narrow_phase: &NarrowPhase,
        colliders: &ColliderSet,
        impulse_joints: &ImpulseJointSet,
        multibody_joints: &MultibodyJointSet,
        soft_bodies: &SoftBodySet,
        gravity: Vector,
        hooks: &dyn PhysicsHooks,
    ) {
        self.solve_groups.clear();
        let Some(awake_id) = self.awake_island else {
            return;
        };
        let num_bodies = self.islands[awake_id].bodies.len();

        // An edge merges components only between awake *dynamic* bodies: fixed/kinematic bodies
        // are not solver DOFs and must not glue unrelated components (a kinematic platform would
        // merge an elevated assembly with the default world); sleeping neighbors are read-only walls.
        let slot = |handle: RigidBodyHandle| -> Option<u32> {
            let rb = bodies.get(handle)?;
            (rb.is_dynamic() && !rb.is_sleeping() && rb.ids.active_island_id == awake_id as u32)
                .then_some(rb.ids.active_set_id)
        };

        let ws = &mut self.substep_groups_workspace;
        tension_tilt_rates(
            &mut ws.tension_rates,
            num_bodies,
            params.dt,
            bodies,
            impulse_joints,
            slot,
        );
        let base = params.num_solver_iterations;
        let tension_extra =
            |rates: &[Real], i: usize| tension_extra_substeps(base, params.dt, rates[i]);
        let any_tension = (0..num_bodies).any(|i| tension_extra(&ws.tension_rates, i) > 0);

        // How deep up a stack each body rests, read only when the awake bodies are enough to
        // stack as deep as the heaviest load among them asks substeps for.
        let island_bodies = &self.islands[awake_id].bodies;
        let most_load = load_accelerations(&mut ws.stack, island_bodies, bodies, gravity, hooks);
        if (num_bodies as Real) >= shallowest_raised_depth(params, most_load) {
            stack_depths(
                &mut ws.stack,
                island_bodies,
                bodies,
                narrow_phase,
                colliders,
                slot,
            );
        } else {
            ws.stack.clear_depths(num_bodies);
        }
        let allowed_linear_error = params.allowed_linear_error();
        let stack_extra = |stack: &StackDepthWorkspace, i: usize| {
            stack_extra_substeps(
                base,
                params.dt,
                stack.depths[i],
                stack.accelerations[i],
                allowed_linear_error,
            )
        };
        let any_stack = (0..num_bodies).any(|i| stack_extra(&ws.stack, i) > 0);
        if !any_extra && !any_tension && !any_stack {
            return;
        }
        ws.uf.reset(num_bodies);

        // Contact edges from the narrow-phase's current pairs of the awake bodies; solver-side
        // filters are ignored as under-merging would split coupled bodies' cadences. A soft
        // body's colliders hang on its cluster proxies, so a pair touching a soft surface couples
        // it like any other pair. The stack depths read the same pairs when they were read this
        // step.
        if ws.stack.touching_pairs().is_none() {
            read_touching_pairs(
                &mut ws.stack,
                island_bodies,
                bodies,
                narrow_phase,
                colliders,
                slot,
            );
        }
        for &(s1, s2) in ws.stack.touching_pairs().unwrap_or_default() {
            ws.uf.union(s1, s2);
        }

        // Impulse-joint edges. All joints are considered (not just this step's
        // active selection, which isn't computed yet at this point): a joint
        // between two awake dynamic bodies couples them regardless.
        for (_, joint) in impulse_joints.iter() {
            if let (Some(s1), Some(s2)) = (slot(joint.body1), slot(joint.body2)) {
                ws.uf.union(s1, s2);
            }
        }

        // Multibody-joint edges: each joint links a body to its parent link's
        // body. Chaining parent unions connects every dynamic link of an
        // articulation even when its root is fixed.
        for (_, link_id, multibody, link) in multibody_joints.iter() {
            if let Some(parent) = multibody.link(link.parent_internal_id)
                && let (Some(s1), Some(s2)) = (
                    slot(parent.rigid_body_handle()),
                    slot(link.rigid_body_handle()),
                )
            {
                ws.uf.union(s1, s2);
            }
            let _ = link_id;
        }

        // Soft-body attachments: a soft body (its root) is coupled with the bodies its particles
        // are attached to, and its cluster proxies with each other (one substep cadence per
        // soft body).
        for (_, sb) in soft_bodies.iter() {
            let Some(root) = slot(sb.root_body()) else {
                continue;
            };
            for attachment in sb.particle_attachments() {
                if let Some(s) = slot(attachment.body) {
                    ws.uf.union(root, s);
                }
            }
            for (_, cluster) in sb.live_clusters() {
                if let Some(s) = slot(cluster.proxy()) {
                    ws.uf.union(root, s);
                }
            }
        }

        // Effective counts per body = max of each over its component; non-dynamic awake bodies
        // stay singletons with key 0, then are lifted to the highest-cadence group they touch.
        ws.keys.clear();
        ws.keys.resize(num_bodies, 0);
        for i in 0..num_bodies {
            let handle = self.islands[awake_id].bodies[i];
            let rb = &bodies[handle];
            let body_key = key(
                (rb.additional_solver_iterations() as u32)
                    .max(tension_extra(&ws.tension_rates, i))
                    .max(stack_extra(&ws.stack, i)),
                rb.additional_pgs_iterations() as u32,
            );
            if body_key > 0 {
                let root = ws.uf.find(i as u32) as usize;
                ws.keys[root] = max_key(ws.keys[root], body_key);
            }
        }
        for i in 0..num_bodies {
            let root = ws.uf.find(i as u32) as usize;
            ws.keys[i] = ws.keys[root];
        }

        // Lift kinematic bodies to the max key among the dynamic bodies they couple with: the ones
        // they touch, the ones jointed to them and the soft bodies whose particles are attached to
        // them. A coupling is solved in the group of its dynamic side, so the kinematic body takes
        // that group's substeps and stands where the step moves it at each of them.
        let kinematic_slot = |handle: RigidBodyHandle| -> Option<u32> {
            let rb = bodies.get(handle)?;
            (!rb.is_dynamic()
                && rb.is_dynamic_or_kinematic()
                && !rb.is_sleeping()
                && rb.ids.active_island_id == awake_id as u32)
                .then_some(rb.ids.active_set_id)
        };
        let lift = |ws: &mut SubstepGroupsWorkspace, h1, h2| {
            if let (Some(k), Some(d)) = (kinematic_slot(h1), slot(h2)) {
                ws.keys[k as usize] = ws.keys[k as usize].max(ws.keys[d as usize]);
            }
        };
        for_each_touching_pair(island_bodies, bodies, narrow_phase, |pair, _| {
            if let (Some(h1), Some(h2)) = pair_bodies(pair, colliders) {
                lift(ws, h1, h2);
                lift(ws, h2, h1);
            }
        });
        for (_, joint) in impulse_joints.iter() {
            lift(ws, joint.body1, joint.body2);
            lift(ws, joint.body2, joint.body1);
        }
        for (_, sb) in soft_bodies.iter() {
            for attachment in sb.particle_attachments() {
                lift(ws, attachment.body, sb.root_body());
            }
        }

        // Fast path: the list is already grouped (keys non-increasing along the
        // vec). Steady-state elevated scenes take this branch every step; only
        // derive the ranges, no reorder, no epoch bump.
        if ws.keys.is_sorted_by(|a, b| a >= b) {
            push_group_ranges(&mut self.solve_groups, &ws.keys);
            return;
        }

        // Reorder: stable counting sort by key, descending. Distinct keys are
        // few (one per elevation level in use), so the "find ordinal" scans are
        // effectively O(1).
        ws.distinct.clear();
        for &k in &ws.keys {
            if !ws.distinct.contains(&k) {
                ws.distinct.push(k);
            }
        }
        ws.distinct.sort_unstable_by(|a, b| b.cmp(a));

        ws.offsets.clear();
        ws.offsets.resize(ws.distinct.len(), 0);
        for &k in &ws.keys {
            let ord = ws.distinct.iter().position(|&d| d == k).unwrap();
            ws.offsets[ord] += 1;
        }
        let mut start = 0;
        for count in &mut ws.offsets {
            let c = *count;
            *count = start;
            start += c;
        }

        let island_bodies = &mut self.islands[awake_id].bodies;
        ws.workspace.clear();
        ws.workspace.resize(num_bodies, RigidBodyHandle::invalid());
        for (i, &handle) in island_bodies.iter().enumerate() {
            let ord = ws.distinct.iter().position(|&d| d == ws.keys[i]).unwrap();
            ws.workspace[ws.offsets[ord]] = handle;
            ws.offsets[ord] += 1;
        }
        core::mem::swap(island_bodies, &mut ws.workspace);

        // Re-stamp the invariant `active_set_id == index in bodies`, re-derive
        // the (now sorted) keys, and invalidate every ordering-derived cache.
        for (i, handle) in self.islands[awake_id].bodies.iter().enumerate() {
            bodies.index_mut_internal(*handle).ids.active_set_id = i as u32;
        }
        ws.keys.sort_unstable_by(|a, b| b.cmp(a));
        push_group_ranges(&mut self.solve_groups, &ws.keys);
        self.bump_active_set_epoch();
    }
}

/// Calls `f` with every touching contact pair of a collider of the bodies `island_bodies`, and
/// the collider it was met from. A pair of two of those bodies' colliders is met twice, once from
/// each; the pairs of every other body are not read, so the cost follows those bodies and their
/// contacts however many sleeping or fixed bodies the narrow phase holds.
pub(super) fn for_each_touching_pair<'a>(
    island_bodies: &[RigidBodyHandle],
    bodies: &RigidBodySet,
    narrow_phase: &'a NarrowPhase,
    mut f: impl FnMut(&'a ContactPair, ColliderHandle),
) {
    for &handle in island_bodies {
        let Some(rb) = bodies.get(handle) else {
            continue;
        };
        for &collider in rb.colliders() {
            for pair in narrow_phase.contact_pairs_with(collider) {
                if pair.has_any_active_contact() {
                    f(pair, collider);
                }
            }
        }
    }
}

/// The two bodies a touching pair couples: its first manifold's, or the colliders' parents
/// for a pair of two soft surfaces.
pub(super) fn pair_bodies(
    pair: &ContactPair,
    colliders: &ColliderSet,
) -> (Option<RigidBodyHandle>, Option<RigidBodyHandle>) {
    match pair.manifolds().first() {
        Some(manifold) => (manifold.data.rigid_body1, manifold.data.rigid_body2),
        None => (
            colliders.get(pair.collider1).and_then(|c| c.parent()),
            colliders.get(pair.collider2).and_then(|c| c.parent()),
        ),
    }
}

fn push_group_ranges(groups: &mut Vec<SolveGroup>, keys: &[u32]) {
    let mut start = 0;
    for i in 1..=keys.len() {
        if i == keys.len() || keys[i] != keys[start] {
            groups.push(SolveGroup {
                body_range: start..i,
                extra_iters: keys[start] >> 16,
                extra_pgs: keys[start] & 0xFFFF,
            });
            start = i;
        }
    }
}
