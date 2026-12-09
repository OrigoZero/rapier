use crate::alloc_prelude::*;
use crate::data::Coarena;
use crate::dynamics::IntegrationParameters;
use crate::geometry::{Aabb, ColliderHandle};
use crate::math::Real;
use parry::partitioning::{Bvh, BvhLeafUpdateStatus, BvhWorkspace};
use parry::utils::hashmap::HashMap;

mod update;

/// The broad-phase collision detector that quickly filters out distant object pairs.
///
/// The broad-phase is the "first pass" of collision detection. It uses a hierarchical
/// bounding volume tree (BVH) to quickly identify which collider pairs are close enough
/// to potentially collide, avoiding expensive narrow-phase checks for distant objects.
///
/// Think of it as a "spatial index" that answers: "Which objects are near each other?"
///
/// You typically don't interact with this directly - it's managed by [`PhysicsPipeline`](crate::pipeline::PhysicsPipeline).
/// However, you can use it to create a [`QueryPipeline`](crate::pipeline::QueryPipeline) for spatial queries.
#[derive(Default, Clone)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub struct BroadPhaseBvh {
    pub(crate) tree: Bvh,
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    workspace: BvhWorkspace,
    #[cfg_attr(
        feature = "serde-serialize",
        serde(
            serialize_with = "serialize_pairs",
            deserialize_with = "crate::utils::serde::deserialize_from_vec_tuple"
        )
    )]
    /// Every pair the broad-phase holds, with the collider whose room it takes under
    /// [`Self::max_pairs_per_collider`].
    pairs: HashMap<(ColliderHandle, ColliderHandle), PairRoom>,
    /// For each collider, the other colliders it currently forms a pair with. Lets
    /// stale-pair detection examine only pairs adjacent to changed colliders instead of
    /// re-scanning the whole `pairs` map (a pair can only stop overlapping if one side changed).
    pair_adjacency: Coarena<Vec<ColliderHandle>>,
    /// Workspace buffer holding the colliders whose AABB was updated in the tree
    /// during the last `update` call.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    updated_colliders: Vec<ColliderHandle>,
    /// Workspace: per-collider "was updated this step" bit (collider arena index), so the
    /// stale-pair scan can visit a pair from one side only when both sides moved.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    updated_mask: Vec<bool>,
    /// Workspace buffer holding the stale pairs detected during `update`.
    ///
    /// The boolean indicates if a `DeletePair` event must be emitted for the pair.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    stale_pairs: Vec<(ColliderHandle, ColliderHandle, bool)>,
    /// Leaves updated at the previous `update` call — (a superset of) the leaves whose
    /// change flag the previous refit set; partial refitting needs it to clear those flags.
    ///
    /// Note that this needs to be serialized for determinism after snapshot restore.
    prev_updated_leaves: Vec<u32>,
    /// Leaves updated in the tree during the current `update` call.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    curr_updated_leaves: Vec<u32>,
    /// Colliders whose tree leaf was updated through [`Self::set_aabb`] since the last
    /// `update` call (e.g. by the physics pipeline at the end of the previous step).
    /// They count as changed colliders for the next `update` call.
    pending_set_aabb: Vec<ColliderHandle>,
    /// Quality-degrading tree changes (in-place leaf updates, removals) since the last
    /// incremental optimization; re-inserted leaves don't count (SAH re-insertion is
    /// self-optimizing). Periodic optimization is skipped while small relative to tree size.
    changes_since_optimize: u32,
    /// True when the previous `update` saw few leaves change: that regime relocates moved leaves via
    /// SAH re-insertion (tree quality without an O(tree) optimizer/refit pass); bulk regimes keep cheaper
    /// in-place updates + the periodic optimizer. One step of hysteresis: `set_aabb` runs between updates.
    reinsert_leaf_updates: bool,
    /// Workspace buffer for the precomputed leaf updates of [`Self::update`].
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    update_workspace: Vec<(ColliderHandle, Aabb, Real)>,
    /// Workspace of the parallel leaf-update batches (the tree API takes raw
    /// leaf indices).
    #[cfg(feature = "parallel")]
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    update_batch_workspace: Vec<(Aabb, u32, Real)>,
    #[cfg(feature = "parallel")]
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    update_batch_statuses: Vec<BvhLeafUpdateStatus>,
    frame_index: u32,
    optimization_strategy: BvhOptimizationStrategy,
    /// If enabled, each tree leaf's change-detection margin adapts to the collider's size
    /// (12.5% of its smallest AABB extent, capped) instead of a fixed fraction of the
    /// length unit (default: `false`). Large shapes then keep their leaf and candidate
    /// pairs valid across bigger displacements — fewer tree updates and pair re-checks,
    /// at the cost of slightly fatter AABBs (more candidate pairs for the narrow-phase).
    #[cfg_attr(feature = "serde-serialize", serde(default))]
    pub adaptive_change_detection_margin: bool,
    /// True when the last `update` deferred its (quality-only) BVH optimization pass
    /// so the physics pipeline can run it concurrently with the narrow phase and
    /// solver; consumed by [`Self::take_deferred_optimize`].
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    deferred_optimize_pending: bool,
    /// Colliders whose pairs were forgotten through [`Self::forget_pairs_of`] since the
    /// last `update` call, ordered by index. The next update deletes every pair each one
    /// forms and re-inserts its leaf, so the pairs it still overlaps are reported as new
    /// ones.
    #[cfg_attr(feature = "serde-serialize", serde(default))]
    forgotten_colliders: Vec<ColliderHandle>,
    /// The most pairs a collider takes for itself (default: `None`, no limit).
    ///
    /// `N` colliders placed at one point (a heap of bodies spawned together) each overlap
    /// every other one, and would otherwise form `N * (N - 1) / 2` pairs, every one of
    /// them in contact, so that a single step builds and solves all of them.
    ///
    /// A pair that joins a dynamic body to a fixed one (the ground, a wall, a static prop,
    /// a collider with no body) is always created and takes no collider's room, so a
    /// dynamic body is never refused what it rests on, however many other bodies rest
    /// there or on it. The limit holds every other pair: between two moving bodies,
    /// dynamic or kinematic (as many kinematic bodies can stand at one point as dynamic
    /// ones: another peer's replicas of a heap of dynamic bodies are kinematic), and
    /// between two bodies neither of which is dynamic.
    ///
    /// With a limit `k`, each new pair the limit holds is offered to both its colliders. A
    /// collider whose room holds `h` pairs keeps the `k - h` nearest of the pairs offered
    /// to it (nearest by how far the other collider's box lies from its center, then by
    /// how far apart the centers are, then by a value of the pair alone that spreads
    /// colliders standing equally near over the heap), and a pair is created when either
    /// of its colliders keeps it. It takes room from one collider that kept it: the one
    /// that alone kept it, or, when both did, the one with the smaller box (by its
    /// diagonal, then by the pair's value). Every pair comes out of exactly one
    /// collider's room, so the broad-phase holds at most `k` such pairs per collider, and
    /// the pairs another collider took leave a collider's room free: a body many others
    /// rest on (a pallet carrying a stack of crates, a cart full of balls) still has
    /// room for what it meets, and a collider that takes no more than its room has every
    /// pair offered to it created. Which pairs are created, and whose room each takes,
    /// follows from the pairs, the bodies' types and where the colliders stand, never from
    /// the shape the tree was left in by earlier updates, so a heap spawned again in the
    /// same world, or in another world holding the same colliders, steps to the same
    /// bits. A refused pair is reported by [`Self::refused_pairs`] and the colliders it did
    /// not fit by [`Self::crowded_colliders`]; their leaves are re-inserted at the next
    /// update, so the pair is created once one of them has room for it.
    #[cfg_attr(feature = "serde-serialize", serde(default))]
    pub max_pairs_per_collider: Option<u32>,
    /// The colliders a pair offered to them did not fit at the last update, ordered by
    /// index.
    #[cfg_attr(feature = "serde-serialize", serde(default))]
    crowded_colliders: Vec<ColliderHandle>,
    /// The number of pairs the last update refused.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    refused_pairs: usize,
    /// Workspace: per-collider "listed in `crowded_colliders`" bit (collider arena index).
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    crowded_mask: Vec<bool>,
    /// Workspace: the new pairs the pair traversal reported, in the order it reported
    /// them, at most [`Self::MAX_HELD_NEW_PAIRS`] under the limit.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    new_pair_candidates: Vec<(ColliderHandle, ColliderHandle)>,
    /// Workspace: per collider (arena index), the partners it keeps at this update.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    nearest_partners: Vec<update::KeptPartners>,
    /// Workspace: the colliders `nearest_partners` holds partners for.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    nearest_touched: Vec<u32>,
    /// Workspace: the pairs the colliders kept, as `(lower index, higher index, the
    /// collider that kept it)`, a pair both kept listed once for each.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    taken_pairs: Vec<(u32, u32, PairRoom)>,
    /// Workspace: the new pairs held to no limit, as `(lower index, higher index)`.
    #[cfg_attr(feature = "serde-serialize", serde(skip))]
    exempt_pairs: Vec<(u32, u32)>,
}
crate::data::heap_size::heap_size_fields!(BroadPhaseBvh {
    tree,
    workspace,
    pairs,
    pair_adjacency,
    updated_colliders,
    updated_mask,
    stale_pairs,
    prev_updated_leaves,
    curr_updated_leaves,
    pending_set_aabb,
    changes_since_optimize,
    reinsert_leaf_updates,
    update_workspace,
    #[cfg(feature = "parallel")] update_batch_workspace,
    #[cfg(feature = "parallel")] update_batch_statuses,
    frame_index,
    optimization_strategy,
    adaptive_change_detection_margin,
    deferred_optimize_pending,
    forgotten_colliders,
    max_pairs_per_collider,
    crowded_colliders,
    refused_pairs,
    crowded_mask,
    new_pair_candidates,
    nearest_partners,
    nearest_touched,
    taken_pairs,
    exempt_pairs,
    ;
});

/// The collider of a pair `(lower index, higher index)` whose room the pair takes under
/// [`BroadPhaseBvh::max_pairs_per_collider`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub(crate) enum PairRoom {
    /// Neither: a pair held to no limit, or created with none set.
    #[default]
    Neither,
    /// The collider of the lower index.
    First,
    /// The collider of the higher index.
    Second,
}

// TODO: would be interesting to try out:
// "Fast Insertion-Based Optimization of Bounding Volume Hierarchies"
// by Bittner et al.
/// Selection of strategies to maintain through time the broad-phase BVH in shape that remains
/// efficient for collision-detection and scene queries.
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[derive(Default, PartialEq, Eq, Copy, Clone)]
pub enum BvhOptimizationStrategy {
    /// Different sub-trees of the BVH will be optimized at each frame.
    #[default]
    SubtreeOptimizer,
    /// Disables incremental BVH optimization (discouraged).
    ///
    /// This should not be used except for debugging purpose.
    None,
}

/// Runs the deferred (quality-only) optimization pass on `tree`.
///
/// The parallel and sequential refits produce the same nodes (parry pins that in
/// `refit_parallel_matches_sequential`), so which one runs is a pure execution choice.
pub(crate) fn run_bvh_optimize(tree: &mut Bvh, workspace: &mut BvhWorkspace) {
    tree.optimize_incremental(workspace);
    // Flag-preserving refit: the change-detection flags were already resolved by
    // the partial refit that ran before this step's pair traversal, and the next
    // step's traversal must see them untouched.
    #[cfg(feature = "parallel")]
    tree.refit_without_resolve_parallel(workspace);
    #[cfg(not(feature = "parallel"))]
    tree.refit_without_resolve(workspace);
}

/// A pending (quality-only) BVH optimization pass, extracted from the broad-phase so
/// it can run on another thread while the rest of the step doesn't touch the tree.
///
/// Deferred in every build, so every consumer sees the same tree at the same point of
/// the step: with a spare worker the pass runs concurrently, otherwise it runs inline
/// at the join point (see `PhysicsPipeline::join_deferred_bvh_optimize`). Running it
/// eagerly instead would optimize the tree *before* this step's pair traversal rather
/// than after — a different tree, hence different pairs.
pub(crate) struct DeferredBvhOptimize {
    tree: Bvh,
    workspace: BvhWorkspace,
}
crate::data::heap_size::heap_size_fields!(DeferredBvhOptimize {
    tree,
    workspace,
    ;
});

impl DeferredBvhOptimize {
    pub(crate) fn run(&mut self) {
        run_bvh_optimize(&mut self.tree, &mut self.workspace);
    }
}

/// Serializes the pair map by collider index, so the bytes describe the pair *set* rather
/// than the map's insertion history (see `serialize_sorted_to_vec_tuple`).
#[cfg(feature = "serde-serialize")]
fn serialize_pairs<S: serde::Serializer>(
    pairs: &HashMap<(ColliderHandle, ColliderHandle), PairRoom>,
    s: S,
) -> Result<S::Ok, S::Error> {
    crate::utils::serde::serialize_sorted_to_vec_tuple(
        pairs,
        |(a, b)| (a.into_raw_parts(), b.into_raw_parts()),
        s,
    )
}

impl BroadPhaseBvh {
    const CHANGE_DETECTION_ENABLED: bool = true;
    // Fraction of the length unit each tree leaf is fattened by (movement within the skin
    // leaves tree and pairs untouched; pairs appear up to `2 * factor` early). 0.04 keeps
    // broad-phase cost low without a measurable narrow-phase hit.
    const CHANGE_DETECTION_FACTOR: Real = 4.0e-2;
    /// Upper bound of the adaptive change-detection margin, as a fraction of the
    /// length unit (see [`Self::adaptive_change_detection_margin`]).
    const ADAPTIVE_CHANGE_DETECTION_CAP: Real = 0.25;
    /// The number of leaves one update inserts from which, under
    /// [`Self::max_pairs_per_collider`], the pair traversal walks the tree sequentially,
    /// holding at most [`Self::MAX_HELD_NEW_PAIRS`] of the pairs it reaches.
    #[cfg(feature = "parallel")]
    const SEQUENTIAL_WALK_INSERTIONS: usize = 1024;
    /// The most new pairs the pair traversal holds in the order it reports them under
    /// [`Self::max_pairs_per_collider`]: an update that reaches more creates the pairs the
    /// colliders keep in index order.
    const MAX_HELD_NEW_PAIRS: usize = 1 << 20;

    /// Initializes a new empty broad-phase.
    pub fn new() -> Self {
        Self::default()
    }

    /// The change-detection margin (fat-AABB skin) for a leaf with the given AABB:
    /// a fixed fraction of the length unit, or, with
    /// [`Self::adaptive_change_detection_margin`], proportional to the shape's
    /// smallest extent and kept within [fixed margin, cap].
    fn change_detection_skin(&self, params: &IntegrationParameters, aabb: &Aabb) -> Real {
        if !Self::CHANGE_DETECTION_ENABLED {
            0.0
        } else if self.adaptive_change_detection_margin {
            let min_extent = aabb.extents().min_element();
            (min_extent * 0.125).clamp(
                Self::CHANGE_DETECTION_FACTOR * params.length_unit,
                Self::ADAPTIVE_CHANGE_DETECTION_CAP * params.length_unit,
            )
        } else {
            Self::CHANGE_DETECTION_FACTOR * params.length_unit
        }
    }

    /// Initializes a new empty broad-phase with the specified strategy for incremental
    /// BVH optimization.
    pub fn with_optimization_strategy(optimization_strategy: BvhOptimizationStrategy) -> Self {
        Self {
            optimization_strategy,
            ..Default::default()
        }
    }

    /// Extracts the deferred BVH optimization pass requested by the last [`Self::update`],
    /// if any, moving the tree out of the broad-phase. The tree MUST be handed back through
    /// [`Self::finish_deferred_optimize`] before anything else uses this broad-phase.
    pub(crate) fn take_deferred_optimize(&mut self) -> Option<DeferredBvhOptimize> {
        self.deferred_optimize_pending.then(|| {
            self.deferred_optimize_pending = false;
            DeferredBvhOptimize {
                tree: core::mem::replace(&mut self.tree, Bvh::new()),
                workspace: core::mem::take(&mut self.workspace),
            }
        })
    }

    /// Puts back the tree extracted by [`Self::take_deferred_optimize`].
    pub(crate) fn finish_deferred_optimize(&mut self, task: DeferredBvhOptimize) {
        self.tree = task.tree;
        self.workspace = task.workspace;
    }

    /// Forgets every pair the collider `handle` forms, as though it had just been added.
    ///
    /// The next [`Self::update`] reports each pair the collider formed as a
    /// [`DeletePair`](crate::geometry::BroadPhasePairEvent::DeletePair), so the narrow-phase drops the pair with its
    /// contacts and the impulses they carry into the next solve, and reports every
    /// collider the collider's AABB overlaps then as a [`AddPair`](crate::geometry::BroadPhasePairEvent::AddPair),
    /// which the narrow-phase builds afresh. The deletions come first, in the order of
    /// the colliders' indices, whatever order the colliders were forgotten in.
    ///
    /// A body placed somewhere by the user (a teleport, a level put back where it
    /// started) forgets the pairs of its colliders, so the step after the placement
    /// finds its contacts the way the first step after the body was added finds them:
    /// a scene whose every dynamic body is placed back steps as it did when it was built.
    ///
    /// A collider forgotten again before the next update is held once.
    pub fn forget_pairs_of(&mut self, handle: ColliderHandle) {
        if let Err(at) = self
            .forgotten_colliders
            .binary_search_by_key(&handle.into_raw_parts(), |h| h.into_raw_parts())
        {
            self.forgotten_colliders.insert(at, handle);
        }
    }

    /// The number of pairs the last [`Self::update`] refused to create under
    /// [`Self::max_pairs_per_collider`].
    pub fn refused_pairs(&self) -> usize {
        self.refused_pairs
    }

    /// The colliders a pair offered to them did not fit at the last [`Self::update`],
    /// ordered by index (see [`Self::max_pairs_per_collider`]).
    pub fn crowded_colliders(&self) -> &[ColliderHandle] {
        &self.crowded_colliders
    }

    /// The number of pairs the broad-phase holds.
    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Sets the AABB associated to the given collider.
    ///
    /// The change is immediately applied and propagated through the underlying BVH;
    /// change detection accounts for it during the next broad-phase update.
    pub fn set_aabb(&mut self, params: &IntegrationParameters, handle: ColliderHandle, aabb: Aabb) {
        let change_detection_skin = self.change_detection_skin(params, &aabb);
        let leaf_index = handle.into_raw_parts().0;
        // Same regime split as the `update` loop: small change volumes relocate
        // moved leaves through self-optimizing SAH re-insertion, bulk volumes use
        // in-place updates (and count toward the periodic optimizer).
        let status = if self.reinsert_leaf_updates {
            self.tree.reinsert_or_update_with_change_detection(
                aabb,
                leaf_index,
                change_detection_skin,
            )
        } else {
            self.tree
                .insert_with_change_detection(aabb, leaf_index, change_detection_skin)
        };
        match status {
            // The new AABB stayed within the leaf's fattened AABB: the tree was left
            // untouched, so the next `update` has nothing to refit or re-check for
            // this collider.
            BvhLeafUpdateStatus::Unchanged => {}
            BvhLeafUpdateStatus::UpdatedInPlace | BvhLeafUpdateStatus::Inserted => {
                if !self.reinsert_leaf_updates && status == BvhLeafUpdateStatus::UpdatedInPlace {
                    self.changes_since_optimize = self.changes_since_optimize.saturating_add(1);
                }
                self.pending_set_aabb.push(handle);
            }
        }
    }
}

#[cfg(test)]
#[cfg(all(feature = "dim3", feature = "f32"))]
mod test {
    #[allow(unused_imports)]
    use crate::alloc_prelude::*;
    use crate::math::{Real, Vector};
    use crate::prelude::{
        CCDSolver, ColliderBuilder, ColliderSet, DefaultBroadPhase, ImpulseJointSet,
        IntegrationParameters, IslandManager, MultibodyJointSet, NarrowPhase, PhysicsPipeline,
        RigidBodyBuilder, RigidBodySet, SoftBodySet,
    };

    /// With the adaptive change-detection margin enabled, collisions must still be
    /// detected and resolved like with the fixed margin (the margin only affects how
    /// often tree leaves are updated, not which pairs eventually collide).
    #[test]
    fn adaptive_change_detection_margin_smoke() {
        let mut final_ys = [0.0; 2];

        for (i, adaptive) in [false, true].into_iter().enumerate() {
            let mut bodies = RigidBodySet::new();
            let mut colliders = ColliderSet::new();
            let mut impulse_joints = ImpulseJointSet::new();
            let mut multibody_joints = MultibodyJointSet::new();
            let mut soft_bodies = SoftBodySet::new();
            let mut pipeline = PhysicsPipeline::new();
            let mut islands = IslandManager::new();
            let mut broad_phase = DefaultBroadPhase::new();
            broad_phase.adaptive_change_detection_margin = adaptive;
            let mut narrow_phase = NarrowPhase::new();
            let mut ccd = CCDSolver::new();

            colliders.insert(ColliderBuilder::cuboid(10.0, 0.5, 10.0));
            let ball =
                bodies.insert(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 4.0, 0.0)));
            colliders.insert_with_parent(ColliderBuilder::ball(0.5), ball, &mut bodies);

            let params = IntegrationParameters::default();
            for _ in 0..200 {
                pipeline.step(
                    Vector::new(0.0, -9.81, 0.0),
                    &params,
                    &mut islands,
                    &mut broad_phase,
                    &mut narrow_phase,
                    &mut bodies,
                    &mut colliders,
                    &mut impulse_joints,
                    &mut multibody_joints,
                    &mut soft_bodies,
                    &mut ccd,
                    &(),
                    &(),
                );
            }

            final_ys[i] = bodies[ball].translation().y;
        }

        // Both must rest on the floor (0.5 half-thickness + 0.5 radius).
        for y in final_ys {
            assert!(
                (y - 1.0).abs() < 0.02,
                "ball did not rest on the floor: y = {y}"
            );
        }
    }

    /// The bits of every dynamic body's pose and velocities, step after step, of a
    /// stack of boxes struck by a ball: once from the scene as it was built, then
    /// (in the same world) once more after every body was placed back where it
    /// started, with or without its colliders' pairs forgotten.
    fn stack_struck_twice(forget: bool) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut impulse_joints = ImpulseJointSet::new();
        let mut multibody_joints = MultibodyJointSet::new();
        let mut soft_bodies = SoftBodySet::new();
        let mut pipeline = PhysicsPipeline::new();
        let mut islands = IslandManager::new();
        let mut broad_phase = DefaultBroadPhase::new();
        let mut narrow_phase = NarrowPhase::new();
        let mut ccd = CCDSolver::new();

        colliders.insert(
            ColliderBuilder::cuboid(8.0, 0.5, 8.0).translation(Vector::new(0.0, -0.5, 0.0)),
        );
        let mut start = Vec::new();
        for row in 0..3 {
            for col in 0..3 {
                let at = Vector::new(col as f32 * 1.02 - 1.02, 0.5 + row as f32, 0.0);
                let body =
                    bodies.insert(RigidBodyBuilder::dynamic().translation(at).can_sleep(false));
                colliders.insert_with_parent(
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                    body,
                    &mut bodies,
                );
                start.push((body, at));
            }
        }
        let ball_at = Vector::new(0.0, 1.0, 4.0);
        let ball = bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(ball_at)
                .can_sleep(false),
        );
        colliders.insert_with_parent(ColliderBuilder::ball(0.4), ball, &mut bodies);
        start.push((ball, ball_at));

        let mut params = IntegrationParameters::default();
        params.dt = 1.0 / 30.0;
        let mut run = |bodies: &mut RigidBodySet,
                       colliders: &mut ColliderSet,
                       broad_phase: &mut DefaultBroadPhase| {
            bodies[ball].set_linvel(Vector::new(0.0, 0.0, -8.0), true);
            let mut record = Vec::new();
            for _ in 0..90 {
                pipeline.step(
                    Vector::new(0.0, -9.81, 0.0),
                    &params,
                    &mut islands,
                    broad_phase,
                    &mut narrow_phase,
                    bodies,
                    colliders,
                    &mut impulse_joints,
                    &mut multibody_joints,
                    &mut soft_bodies,
                    &mut ccd,
                    &(),
                    &(),
                );
                let mut bits = Vec::new();
                for (body, _) in &start {
                    let rb = &bodies[*body];
                    let pose = rb.position();
                    let (t, r) = (pose.translation, pose.rotation);
                    for v in [t.x, t.y, t.z, r.x, r.y, r.z, r.w] {
                        bits.push(v.to_bits());
                    }
                    for v in [rb.linvel(), rb.angvel()] {
                        bits.extend([v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]);
                    }
                }
                record.push(bits);
            }
            record
        };

        let first = run(&mut bodies, &mut colliders, &mut broad_phase);
        for (body, at) in &start {
            let rb = &mut bodies[*body];
            rb.set_position(crate::math::Pose::from_translation(*at), true);
            rb.set_linvel(Vector::ZERO, true);
            rb.set_angvel(Vector::ZERO, true);
            if forget {
                for collider in rb.colliders() {
                    broad_phase.forget_pairs_of(*collider);
                }
            }
        }
        let second = run(&mut bodies, &mut colliders, &mut broad_phase);
        (first, second)
    }

    /// A world of unit boxes under the given overlapping-pair limit.
    struct Heap {
        bodies: RigidBodySet,
        colliders: ColliderSet,
        impulse_joints: ImpulseJointSet,
        multibody_joints: MultibodyJointSet,
        soft_bodies: SoftBodySet,
        pipeline: PhysicsPipeline,
        islands: IslandManager,
        broad_phase: DefaultBroadPhase,
        narrow_phase: NarrowPhase,
        ccd: CCDSolver,
        params: IntegrationParameters,
        handles: Vec<crate::dynamics::RigidBodyHandle>,
    }

    impl Heap {
        fn new(limit: Option<u32>) -> Self {
            let mut broad_phase = DefaultBroadPhase::new();
            broad_phase.max_pairs_per_collider = limit;
            Self {
                bodies: RigidBodySet::new(),
                colliders: ColliderSet::new(),
                impulse_joints: ImpulseJointSet::new(),
                multibody_joints: MultibodyJointSet::new(),
                soft_bodies: SoftBodySet::new(),
                pipeline: PhysicsPipeline::new(),
                islands: IslandManager::new(),
                broad_phase,
                narrow_phase: NarrowPhase::new(),
                ccd: CCDSolver::new(),
                params: IntegrationParameters::default(),
                handles: Vec::new(),
            }
        }

        fn add_body(
            &mut self,
            at: Vector,
            shape: ColliderBuilder,
            linvel: Vector,
        ) -> crate::dynamics::RigidBodyHandle {
            let body = self.bodies.insert(
                RigidBodyBuilder::dynamic()
                    .translation(at)
                    .linvel(linvel)
                    .can_sleep(false),
            );
            self.colliders
                .insert_with_parent(shape, body, &mut self.bodies);
            body
        }

        /// The number of pairs the collider of `body` holds.
        fn pairs_of(&self, body: crate::dynamics::RigidBodyHandle) -> usize {
            let collider = self.bodies[body].colliders()[0];
            self.broad_phase
                .pair_adjacency
                .get(collider.0)
                .map(|others| others.len())
                .unwrap_or(0)
        }

        fn add_box(&mut self, at: Vector) {
            let body = self
                .bodies
                .insert(RigidBodyBuilder::dynamic().translation(at).can_sleep(false));
            self.colliders.insert_with_parent(
                ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                body,
                &mut self.bodies,
            );
            self.handles.push(body);
        }

        fn step(&mut self) {
            self.pipeline.step(
                Vector::new(0.0, -9.81, 0.0),
                &self.params,
                &mut self.islands,
                &mut self.broad_phase,
                &mut self.narrow_phase,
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

    /// Boxes spawned at one point form a pair with every other box without a limit, and
    /// at most the limit's pairs per box with one: the broad-phase holds a number of
    /// pairs that grows with the boxes, not with their square.
    #[test]
    fn boxes_spawned_at_one_point_hold_at_most_the_limit_of_pairs_each() {
        let count = 120;
        let limit = 8;
        for (with_limit, expect_all) in [(None, true), (Some(limit), false)] {
            let mut heap = Heap::new(with_limit);
            for _ in 0..count {
                heap.add_box(Vector::new(0.0, 5.0, 0.0));
            }
            heap.step();
            let pairs = heap.broad_phase.pair_count();
            if expect_all {
                assert_eq!(pairs, count * (count - 1) / 2);
                assert_eq!(heap.broad_phase.refused_pairs(), 0);
            } else {
                assert!(
                    pairs <= limit as usize * count,
                    "{pairs} pairs for {count} boxes under a limit of {limit}"
                );
                assert!(heap.broad_phase.refused_pairs() > 0);
                assert!(heap.broad_phase.crowded_colliders().len() > count / 2);
                assert_eq!(heap.narrow_phase.contact_pairs().count(), pairs);
            }
        }
    }

    /// Dynamic boxes spawned at one point among as many kinematic boxes (another peer's
    /// replicas of a heap spawned there) form a pair with every kinematic box without a
    /// limit, and at most the limit's pairs per box with one: a pair with a kinematic
    /// body is held like a pair of two dynamic bodies, so the pairs grow with the boxes,
    /// not with the product of the two heaps.
    #[test]
    fn a_heap_among_as_many_kinematic_bodies_holds_at_most_the_limit_of_pairs_each() {
        let count = 120;
        let limit = 8;
        for with_limit in [None, Some(limit)] {
            let mut heap = Heap::new(with_limit);
            for _ in 0..count {
                heap.add_box(Vector::new(0.0, 5.0, 0.0));
                let body = heap.bodies.insert(
                    RigidBodyBuilder::kinematic_position_based()
                        .translation(Vector::new(0.0, 5.0, 0.0)),
                );
                heap.colliders.insert_with_parent(
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                    body,
                    &mut heap.bodies,
                );
            }
            heap.step();
            let pairs = heap.broad_phase.pair_count();
            if with_limit.is_none() {
                assert_eq!(pairs, count * (count - 1) / 2 + count * count);
            } else {
                assert!(
                    pairs <= limit as usize * 2 * count,
                    "{pairs} pairs for {count} dynamic and {count} kinematic boxes under a limit of {limit}"
                );
                assert!(heap.broad_phase.refused_pairs() > 0);
            }
        }
    }

    /// A kinematic platform carrying more boxes than the limit lifts every one of them:
    /// each box takes its pair with the platform into its own room, which leaves the
    /// platform's free.
    #[test]
    fn a_kinematic_platform_carrying_more_bodies_than_the_limit_lifts_every_one() {
        let limit = 64;
        let mut heap = Heap::new(Some(limit));
        let platform = heap.bodies.insert(
            RigidBodyBuilder::kinematic_velocity_based().linvel(Vector::new(0.0, 1.0, 0.0)),
        );
        heap.colliders.insert_with_parent(
            ColliderBuilder::cuboid(2.5, 0.1, 2.5),
            platform,
            &mut heap.bodies,
        );
        let mut boxes = Vec::new();
        for i in 0..100 {
            let at = Vector::new(
                -2.25 + (i % 10) as f32 * 0.5,
                0.2,
                -2.25 + (i / 10) as f32 * 0.5,
            );
            boxes.push(heap.add_body(at, ColliderBuilder::cuboid(0.1, 0.1, 0.1), Vector::ZERO));
        }
        let mut most_carried = 0;
        let mut lowest_above = f32::MAX;
        for _ in 0..120 {
            heap.step();
            most_carried = most_carried.max(heap.pairs_of(platform));
            let top = heap.bodies[platform].translation().y + 0.1;
            for body in &boxes {
                lowest_above = lowest_above.min(heap.bodies[*body].translation().y - top);
            }
        }
        assert!(
            most_carried > limit as usize,
            "the platform held {most_carried} pairs"
        );
        assert!(
            lowest_above > 0.05,
            "a box, 0.1 tall below its center, stood {lowest_above} above the platform's top"
        );
    }

    /// The heap spreads under the limit, holding at most the limit's pairs per box at
    /// every step, and every pair it refused is created once the boxes it buried
    /// separate: no pair is left once every box is removed.
    #[test]
    fn a_heap_under_the_limit_spreads_and_lets_its_pairs_go() {
        let count = 60;
        let mut heap = Heap::new(Some(8));
        for _ in 0..count {
            heap.add_box(Vector::new(0.0, 5.0, 0.0));
        }
        let mut refused_at_start = 0;
        for step in 0..240 {
            heap.step();
            let pairs = heap.broad_phase.pair_count();
            assert!(pairs <= 8 * count, "step {step}: {pairs} pairs");
            assert_eq!(
                heap.narrow_phase.contact_pairs().count(),
                pairs,
                "step {step}: the narrow-phase holds the broad-phase's pairs"
            );
            if step == 0 {
                refused_at_start = heap.broad_phase.refused_pairs();
            }
        }
        assert!(refused_at_start > 0);
        assert_eq!(heap.broad_phase.refused_pairs(), 0, "the heap spread out");
        assert!(heap.broad_phase.crowded_colliders().is_empty());

        for body in heap.handles.clone() {
            heap.bodies.remove(
                body,
                &mut heap.islands,
                &mut heap.colliders,
                &mut heap.impulse_joints,
                &mut heap.multibody_joints,
                &mut heap.soft_bodies,
                true,
            );
        }
        heap.step();
        assert_eq!(heap.broad_phase.pair_count(), 0);
    }

    /// Boxes resting against each other on a floor each pair with the 26 at most around
    /// them and the floor, so a limit above that refuses none of their pairs and they
    /// step as they do without it.
    #[test]
    fn boxes_resting_against_each_other_step_as_they_do_without_the_limit() {
        let mut runs = Vec::new();
        for limit in [None, Some(32)] {
            let mut heap = Heap::new(limit);
            heap.colliders.insert(
                ColliderBuilder::cuboid(20.0, 0.5, 20.0).translation(Vector::new(0.0, -0.5, 0.0)),
            );
            for x in 0..4 {
                for y in 0..4 {
                    for z in 0..4 {
                        heap.add_box(Vector::new(x as f32, 0.5 + y as f32, z as f32));
                    }
                }
            }
            let mut bits = Vec::new();
            for _ in 0..60 {
                heap.step();
                assert_eq!(heap.broad_phase.refused_pairs(), 0);
                for body in &heap.handles {
                    let t = heap.bodies[*body].translation();
                    bits.extend([t.x.to_bits(), t.y.to_bits(), t.z.to_bits()]);
                }
            }
            runs.push(bits);
        }
        assert_eq!(runs[0], runs[1]);
    }

    /// A heap spawned at one point, stepped, removed and spawned again in the same
    /// world steps to the same bits every time under the limit: which pairs the limit
    /// refuses follows from the colliders and where they stand, not from the shape the
    /// tree was left in by the heaps before it.
    #[test]
    fn a_heap_spawned_again_in_the_same_world_steps_as_it_did_the_first_time() {
        let count = 60;
        let steps = 40;
        for limit in [None, Some(8)] {
            let mut heap = Heap::new(limit);
            let mut runs = Vec::new();
            for _ in 0..3 {
                heap.handles.clear();
                for _ in 0..count {
                    heap.add_box(Vector::new(0.0, 5.0, 0.0));
                }
                let mut bits = Vec::new();
                let mut refused = 0;
                for _ in 0..steps {
                    heap.step();
                    refused += heap.broad_phase.refused_pairs();
                    for body in &heap.handles {
                        let t = heap.bodies[*body].translation();
                        bits.extend([t.x.to_bits(), t.y.to_bits(), t.z.to_bits()]);
                    }
                }
                assert_eq!(
                    refused > 0,
                    limit.is_some(),
                    "limit {limit:?}: {refused} refused"
                );
                runs.push(bits);
                for body in heap.handles.clone() {
                    heap.bodies.remove(
                        body,
                        &mut heap.islands,
                        &mut heap.colliders,
                        &mut heap.impulse_joints,
                        &mut heap.multibody_joints,
                        &mut heap.soft_bodies,
                        true,
                    );
                }
                heap.step();
            }
            let per_step = 3 * count;
            for (run, bits) in runs.iter().enumerate().skip(1) {
                let parted = bits
                    .chunks(per_step)
                    .zip(runs[0].chunks(per_step))
                    .position(|(a, b)| a != b);
                assert_eq!(
                    parted, None,
                    "limit {limit:?}: run {run} parted from the first at step {parted:?} of {steps}"
                );
            }
        }
    }

    /// A pallet carrying more boxes than the limit, set down on a floor more bodies than the
    /// limit rest on, lands on the floor: the pair of a dynamic body and a fixed one takes
    /// no collider's room, so neither side being full refuses it.
    #[test]
    fn a_body_set_down_on_a_floor_many_bodies_rest_on_lands_on_it() {
        let limit = 64;
        let mut heap = Heap::new(Some(limit));
        let floor = heap.colliders.insert(
            ColliderBuilder::cuboid(30.0, 0.5, 30.0).translation(Vector::new(0.0, -0.5, 0.0)),
        );
        for i in 0..80 {
            let at = Vector::new(
                10.0 + (i % 10) as f32 * 1.5,
                0.25,
                -10.0 + (i / 10) as f32 * 1.5,
            );
            heap.add_body(at, ColliderBuilder::cuboid(0.25, 0.25, 0.25), Vector::ZERO);
        }
        for _ in 0..30 {
            heap.step();
        }
        let floor_pairs = heap
            .broad_phase
            .pair_adjacency
            .get(floor.0)
            .map(|others| others.len())
            .unwrap_or(0);
        assert!(
            floor_pairs > limit as usize,
            "the floor holds {floor_pairs} pairs"
        );

        let pallet = heap.add_body(
            Vector::new(0.0, 1.5, 0.0),
            ColliderBuilder::cuboid(2.0, 0.1, 2.0),
            Vector::ZERO,
        );
        for i in 0..70 {
            let at = Vector::new(
                -1.8 + (i % 10) as f32 * 0.4,
                1.7,
                -1.2 + (i / 10) as f32 * 0.4,
            );
            heap.add_body(at, ColliderBuilder::cuboid(0.1, 0.1, 0.1), Vector::ZERO);
        }
        let mut most_carried = 0;
        let mut lowest = f32::MAX;
        for _ in 0..240 {
            heap.step();
            most_carried = most_carried.max(heap.pairs_of(pallet));
            lowest = lowest.min(heap.bodies[pallet].translation().y);
        }
        assert!(
            most_carried > limit as usize,
            "the pallet held {most_carried} pairs"
        );
        assert!(
            lowest > 0.08,
            "the pallet, its bottom 0.1 below its center, sank to y = {lowest} through the floor's top at 0"
        );
    }

    /// Two large bodies sliding into each other on a floor of small tiles collide, though
    /// each stands on more tiles than the limit: the pairs with the tiles take neither
    /// body's room.
    #[test]
    fn two_large_bodies_on_a_floor_of_small_tiles_collide() {
        let limit = 64;
        let mut heap = Heap::new(Some(limit));
        for x in -20..20 {
            for z in -5..5 {
                heap.colliders.insert(
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5).translation(Vector::new(
                        x as f32 + 0.5,
                        -0.5,
                        z as f32 + 0.5,
                    )),
                );
            }
        }
        let a = heap.add_body(
            Vector::new(-7.0, 1.0, 0.0),
            ColliderBuilder::cuboid(5.0, 1.0, 3.0).friction(0.0),
            Vector::new(6.0, 0.0, 0.0),
        );
        let b = heap.add_body(
            Vector::new(7.0, 1.0, 0.0),
            ColliderBuilder::cuboid(5.0, 1.0, 3.0).friction(0.0),
            Vector::new(-6.0, 0.0, 0.0),
        );
        let mut closest = f32::MAX;
        let mut tiles_at_contact = None;
        for _ in 0..120 {
            heap.step();
            let (xa, xb) = (
                heap.bodies[a].translation().x,
                heap.bodies[b].translation().x,
            );
            closest = closest.min(xb - xa);
            if tiles_at_contact.is_none() && xb - xa < 10.5 {
                tiles_at_contact = Some(heap.pairs_of(a).min(heap.pairs_of(b)));
            }
        }
        let fewest_tiles = tiles_at_contact.unwrap_or(0);
        assert!(
            fewest_tiles > limit as usize,
            "a body stood on {fewest_tiles} tiles as they met"
        );
        assert!(
            closest > 9.9,
            "the bodies (10 apart when touching) came {closest} apart, into each other"
        );
    }

    /// Two pallets, each carrying more boxes than the limit, slide into each other and
    /// collide: the pairs with the boxes take the boxes' room, not the pallets', so each
    /// pallet keeps room for the other.
    #[test]
    fn two_bodies_each_carrying_more_bodies_than_the_limit_collide() {
        let limit = 64;
        let mut heap = Heap::new(Some(limit));
        heap.colliders.insert(
            ColliderBuilder::cuboid(30.0, 0.5, 30.0)
                .translation(Vector::new(0.0, -0.5, 0.0))
                .friction(0.0),
        );
        let mut pallets = Vec::new();
        for (x, speed) in [(-4.0, 3.0), (4.0, -3.0)] {
            let velocity = Vector::new(speed, 0.0, 0.0);
            pallets.push(heap.add_body(
                Vector::new(x, 0.1, 0.0),
                ColliderBuilder::cuboid(2.0, 0.1, 2.0).friction(0.0),
                velocity,
            ));
            for i in 0..70 {
                let at = Vector::new(
                    x - 1.8 + (i % 10) as f32 * 0.4,
                    0.3,
                    -1.2 + (i / 10) as f32 * 0.4,
                );
                heap.add_body(at, ColliderBuilder::cuboid(0.1, 0.1, 0.1), velocity);
            }
        }
        let mut most_carried = 0;
        let mut closest = f32::MAX;
        for _ in 0..120 {
            heap.step();
            most_carried =
                most_carried.max(heap.pairs_of(pallets[0]).min(heap.pairs_of(pallets[1])));
            let gap =
                heap.bodies[pallets[1]].translation().x - heap.bodies[pallets[0]].translation().x;
            closest = closest.min(gap);
        }
        assert!(
            most_carried > limit as usize,
            "a pallet held {most_carried} pairs"
        );
        assert!(
            closest > 3.9,
            "the pallets (4 apart when touching) came {closest} apart, into each other"
        );
    }

    /// A scene whose every dynamic body is placed back where it started, with its
    /// colliders' pairs forgotten, steps to the same bits as it did when it was built:
    /// the contacts and their warm-start impulses left by the first run do not reach
    /// the second.
    #[test]
    fn a_scene_placed_back_with_its_pairs_forgotten_steps_as_it_was_built() {
        let (first, second) = stack_struck_twice(true);
        let parted = first.iter().zip(&second).position(|(a, b)| a != b);
        assert_eq!(
            parted, None,
            "the second run parted from the first at step {parted:?}"
        );
    }

    /// The same scene placed back without forgetting its pairs carries the contacts
    /// of the first run into the second, which parts from the first: what the test
    /// above measures is the forgetting.
    #[test]
    fn a_scene_placed_back_keeping_its_pairs_steps_on_from_their_impulses() {
        let (first, second) = stack_struck_twice(false);
        assert_ne!(first, second);
    }

    /// What became of a heap of 300 boxes of 8 cm made at one point 0.3 m above a floor
    /// 20 cm thick whose top is at y 0: a fixed collider, or a velocity-based kinematic
    /// body (a deck) of the same shape.
    struct HeapOnAFloor {
        /// Boxes below y -0.2 after 180 steps (3 s): under the floor, or fallen off it.
        below: usize,
        /// The farthest any box lies from the point it was made at after 60 steps (1 s).
        farthest_at_one_second: Real,
        /// The fastest any box moves after 60 steps.
        fastest_at_one_second: Real,
    }

    fn heap_on_a_floor(limit: Option<u32>, deck: bool) -> HeapOnAFloor {
        let mut heap = Heap::new(limit);
        let floor = ColliderBuilder::cuboid(10.0, 0.1, 10.0);
        let floor_at = Vector::new(0.0, -0.1, 0.0);
        if deck {
            let body = heap
                .bodies
                .insert(RigidBodyBuilder::kinematic_velocity_based().translation(floor_at));
            heap.colliders
                .insert_with_parent(floor, body, &mut heap.bodies);
        } else {
            heap.colliders.insert(floor.translation(floor_at));
        }
        let point = Vector::new(0.0, 0.3, 0.0);
        let boxes: Vec<_> = (0..300)
            .map(|_| {
                heap.add_body(
                    point,
                    ColliderBuilder::cuboid(0.04, 0.04, 0.04),
                    Vector::ZERO,
                )
            })
            .collect();
        let mut farthest_at_one_second = 0.0;
        let mut fastest_at_one_second = 0.0;
        for step in 1..=180 {
            heap.step();
            if step == 60 {
                for body in &boxes {
                    let body = &heap.bodies[*body];
                    farthest_at_one_second = Real::max(
                        farthest_at_one_second,
                        (body.translation() - point).length(),
                    );
                    fastest_at_one_second =
                        Real::max(fastest_at_one_second, body.linvel().length());
                }
            }
        }
        let below = boxes
            .iter()
            .filter(|body| heap.bodies[**body].translation().y < -0.2)
            .count();
        HeapOnAFloor {
            below,
            farthest_at_one_second,
            fastest_at_one_second,
        }
    }

    fn assert_the_heap_parts_and_rests(heap: HeapOnAFloor) {
        assert_eq!(heap.below, 0, "boxes below the floor after 3 s");
        assert!(
            heap.fastest_at_one_second < 3.0,
            "a box still moves at {} m/s 1 s after the heap was made",
            heap.fastest_at_one_second
        );
        assert!(
            heap.farthest_at_one_second < 3.0,
            "a box lies {} m from where the heap was made 1 s after",
            heap.farthest_at_one_second
        );
    }

    /// Boxes made inside one another at one point part above the fixed floor they were
    /// made over, every way at once and at a bounded speed: none ends under it or off
    /// its edge 10 m away, and the heap is at rest within 3 m of the point after 1 s.
    #[test]
    fn a_heap_made_at_one_point_parts_and_rests_on_a_fixed_floor() {
        assert_the_heap_parts_and_rests(heap_on_a_floor(None, false));
    }

    /// The same heap over a kinematic deck.
    #[test]
    fn a_heap_made_at_one_point_parts_and_rests_on_a_kinematic_deck() {
        assert_the_heap_parts_and_rests(heap_on_a_floor(None, true));
    }

    /// The same heap under the pair limit, where each box pairs with 64 others alone.
    #[test]
    fn a_heap_made_at_one_point_parts_and_rests_under_the_pair_limit() {
        assert_the_heap_parts_and_rests(heap_on_a_floor(Some(64), false));
        assert_the_heap_parts_and_rests(heap_on_a_floor(Some(64), true));
    }

    /// A heap made at one point comes to rest with no pair still parting: once a pair's
    /// overlap stops shrinking it carries its impulses from one step to the next again,
    /// contact recycling (on by default) included, and every box of the heap is still.
    #[test]
    fn a_heap_made_at_one_point_comes_to_rest_with_no_pair_parting() {
        let mut heap = Heap::new(None);
        heap.colliders.insert(
            ColliderBuilder::cuboid(10.0, 0.1, 10.0).translation(Vector::new(0.0, -0.1, 0.0)),
        );
        let point = Vector::new(0.0, 0.3, 0.0);
        let boxes: Vec<_> = (0..300)
            .map(|_| {
                heap.add_body(
                    point,
                    ColliderBuilder::cuboid(0.04, 0.04, 0.04),
                    Vector::ZERO,
                )
            })
            .collect();
        assert!(heap.params.contact_recycling);
        for _ in 0..600 {
            heap.step();
        }
        let parting = heap
            .narrow_phase
            .contact_pairs()
            .filter(|pair| pair.rigid().is_some_and(|rigid| rigid.parting))
            .count();
        assert_eq!(parting, 0, "pairs still parting after 10 s");
        let fastest = boxes
            .iter()
            .map(|body| heap.bodies[*body].linvel().length())
            .fold(0.0, Real::max);
        assert!(
            fastest < 0.005,
            "a box still moves at {fastest} m/s 10 s after the heap was made"
        );
    }
}

impl crate::data::heap_size::HeapSize for PairRoom {
    fn heap_size(&self) -> usize {
        0
    }
}
