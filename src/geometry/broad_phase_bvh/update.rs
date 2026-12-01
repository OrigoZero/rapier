//! The broad-phase update pass: BVH leaf maintenance (refit-free re-inserts,
//! partial/full refits, deferred optimization scheduling) plus the pair
//! creation and stale-pair removal bookkeeping.

use super::{BroadPhaseBvh, BvhOptimizationStrategy};
use crate::alloc_prelude::*;
use crate::data::Coarena;
use crate::dynamics::{IntegrationParameters, RigidBodySet, RigidBodyType};
use crate::geometry::Collider;
use crate::geometry::{
    Aabb, BroadPhasePairEvent, ColliderChanges, ColliderHandle, ColliderPair, ColliderSet,
};
use crate::math::Real;
use parry::bounding_volume::BoundingVolume;
use parry::partitioning::BvhLeafUpdateStatus;
use parry::utils::hashmap::HashMap;

impl BroadPhaseBvh {
    /// Updates the broad-phase.
    ///
    /// The results are output through the `events` struct. The broad-phase algorithm is only
    /// required to generate new events (i.e. no need to re-send an `AddPair` event if it was already
    /// sent previously and no `RemovePair` happened since then). Sending redundant events is allowed
    /// but can result in a slight computational overhead.
    ///
    /// # Parameters
    /// - `params`: the integration parameters governing the simulation.
    /// - `colliders`: the set of colliders. Change detection with `collider.needs_broad_phase_update()`
    ///   can be relied on at this stage.
    /// - `modified_colliders`: colliders that are know to be modified since the last update.
    /// - `removed_colliders`: colliders that got removed since the last update. Any associated data
    ///   in the broad-phase should be removed by this call to `update`.
    /// - `events`: the broad-phase’s output. They indicate what collision pairs need to be created
    ///   and what pairs need to be removed. It is OK to create pairs for colliders that don’t
    ///   actually collide (though this can increase computational overhead in the narrow-phase)
    ///   but it is important not to indicate removal of a collision pair if the underlying colliders
    ///   are still touching or closer than `prediction_distance`.
    pub fn update(
        &mut self,
        params: &IntegrationParameters,
        colliders: &ColliderSet,
        bodies: &RigidBodySet,
        modified_colliders: &[ColliderHandle],
        removed_colliders: &[ColliderHandle],
        events: &mut Vec<BroadPhasePairEvent>,
    ) {
        self.frame_index = self.frame_index.overflowing_add(1).0;

        // If the previous update requested a deferred optimization but nothing ran it
        // (e.g. the broad-phase is driven without the physics pipeline), run it now.
        if self.deferred_optimize_pending {
            self.deferred_optimize_pending = false;
            super::run_bvh_optimize(&mut self.tree, &mut self.workspace);
        }

        // Removals must be handled first, in case another collider in
        // `modified_colliders` shares the same index.
        for handle in removed_colliders {
            self.tree.remove(handle.into_raw_parts().0);
        }

        // Pairs forgotten since the last update are deleted before this update reports
        // any new pair, so a pair the traversal below finds again reaches the
        // narrow-phase as a `DeletePair` followed by an `AddPair`.
        let forgotten = self.delete_forgotten_pairs(colliders, events);

        // The colliders a pair was refused for at the last update are re-inserted as
        // brand-new too, keeping their pairs, so the traversal reports every pair they
        // overlap again and a refused one is created once the limit admits it.
        let crowded = core::mem::take(&mut self.crowded_colliders);
        let had_crowding = !crowded.is_empty();
        let mut reinserted = forgotten;
        reinserted.extend(
            crowded
                .into_iter()
                .filter(|handle| colliders.contains(*handle)),
        );
        reinserted.sort_unstable_by_key(|handle| handle.into_raw_parts());
        reinserted.dedup();
        self.refused_pairs = 0;

        let first_pass = self.tree.is_empty();

        self.updated_colliders.clear();
        self.curr_updated_leaves.clear();

        // Colliders updated through `set_aabb` since the last update already have an
        // up-to-date tree leaf, but must still be taken into account for change-flag
        // resolution and stale-pair detection.
        for handle in self.pending_set_aabb.drain(..) {
            if colliders.contains(handle) {
                self.updated_colliders.push(handle);
                self.curr_updated_leaves.push(handle.into_raw_parts().0);
            }
        }

        // Colliders whose pair-filter inputs may have flipped (re-parent, parent type,
        // collision groups) get their leaf removed and re-inserted as brand-new, so the
        // traversal re-reports every pair the filter suppressed before. Skipped for leaves
        // not in the tree yet.
        let mut forced_reinsertion = false;
        for handle in modified_colliders {
            if let Some(co) = colliders.get(*handle) {
                let leaf_index = handle.into_raw_parts().0;
                if co.is_enabled()
                    && co.changes.intersects(
                        ColliderChanges::PARENT
                            | ColliderChanges::PARENT_EFFECTIVE_DOMINANCE
                            | ColliderChanges::GROUPS,
                    )
                    && self.tree.leaf_node(leaf_index).is_some()
                {
                    self.tree.remove(leaf_index);
                    forced_reinsertion = true;
                }
            }
        }
        // A forgotten collider's leaf is re-inserted as brand-new too, so the traversal
        // reports every pair it overlaps (the pair map no longer holds any of them), and
        // so is a crowded collider's (the pairs it holds stay).
        for handle in &reinserted {
            let leaf_index = handle.into_raw_parts().0;
            if colliders[*handle].is_enabled() && self.tree.leaf_node(leaf_index).is_some() {
                self.tree.remove(leaf_index);
                forced_reinsertion = true;
            }
        }
        // The re-inserted colliders the user did not otherwise modify since the last
        // update: their leaves are re-inserted after the modified colliders'.
        let reinserted_unmodified: Vec<ColliderHandle> = reinserted
            .iter()
            .copied()
            .filter(|handle| {
                !colliders[*handle]
                    .changes
                    .contains(ColliderChanges::IN_MODIFIED_SET)
            })
            .collect();
        let is_reinserted = |handle: &ColliderHandle| {
            reinserted
                .binary_search_by_key(&handle.into_raw_parts().0, |h| h.into_raw_parts().0)
                .is_ok_and(|i| reinserted[i] == *handle)
        };

        // The AABB (and margin) computation is the expensive part of the leaf-update
        // loop; precompute it in parallel and keep only the tree writes sequential.
        let mut update_workspace = core::mem::take(&mut self.update_workspace);
        update_workspace.clear();

        let compute_update = |modified: &ColliderHandle| -> Option<(ColliderHandle, Aabb, Real)> {
            let collider = colliders.get(*modified)?;
            // `PARENT_EFFECTIVE_DOMINANCE` and `GROUPS` are NF-only in general, but the
            // forced leaf-removal pre-pass above targets exactly these colliders: they
            // MUST be re-inserted here or their leaf would be lost.
            if !collider.is_enabled()
                || !(collider.changes.needs_broad_phase_update()
                    || collider.changes.intersects(
                        ColliderChanges::PARENT_EFFECTIVE_DOMINANCE | ColliderChanges::GROUPS,
                    )
                    || is_reinserted(modified))
            {
                return None;
            }

            let aabb = collider.compute_broad_phase_aabb(params, bodies);
            // A non-finite AABB would corrupt the tree (NaN breaks the partitioning
            // invariants); skip it and let the pipeline's end-of-step quarantine handle it.
            if !(aabb.mins.is_finite() && aabb.maxs.is_finite()) {
                return None;
            }
            let change_detection_skin = self.change_detection_skin(params, &aabb);

            Some((*modified, aabb, change_detection_skin))
        };

        #[cfg(feature = "parallel")]
        {
            // TODO(PERF): avoid the systematic Vec<Vec<_>> allocation?
            use rayon::prelude::*;
            let precomputed: Vec<Vec<_>> = modified_colliders
                .par_chunks(1024)
                .map(|chunk| chunk.iter().filter_map(compute_update).collect())
                .collect();
            update_workspace.extend(precomputed.into_iter().flatten());
        }
        #[cfg(not(feature = "parallel"))]
        update_workspace.extend(modified_colliders.iter().filter_map(compute_update));
        update_workspace.extend(reinserted_unmodified.iter().filter_map(compute_update));

        // Small change volumes relocate moved leaves via SAH re-insertion (O(log n) per leaf):
        // tree quality maintains itself and the periodic O(tree) optimizer never runs — what keeps
        // huge mostly-static scenes free of multi-ms spikes. Bulk volumes keep O(1) in-place updates.
        let leaf_count = self.tree.leaf_count() as usize;
        let use_reinsert =
            self.reinsert_leaf_updates && update_workspace.len() * 16 < leaf_count && !first_pass;
        // The number of leaves this update inserts into the tree.
        let mut inserted_leaves = 0usize;

        // In-place leaf updates apply in parallel; the change-flag bookkeeping
        // below stays sequential (it's a cheap push per *changed* leaf).
        #[cfg(feature = "parallel")]
        let parallel_leaf_updates = !use_reinsert;
        #[cfg(feature = "parallel")]
        if parallel_leaf_updates {
            self.update_batch_workspace.clear();
            self.update_batch_workspace.extend(
                update_workspace
                    .iter()
                    .map(|(handle, aabb, skin)| (*aabb, handle.into_raw_parts().0, *skin)),
            );
            self.tree.insert_or_update_batch_partially_parallel(
                &self.update_batch_workspace,
                &mut self.update_batch_statuses,
            );

            for ((modified, _, _), status) in update_workspace
                .iter()
                .zip(self.update_batch_statuses.iter())
            {
                let leaf_index = modified.into_raw_parts().0;
                match status {
                    BvhLeafUpdateStatus::Unchanged => {}
                    BvhLeafUpdateStatus::UpdatedInPlace | BvhLeafUpdateStatus::Inserted => {
                        if *status == BvhLeafUpdateStatus::UpdatedInPlace {
                            self.changes_since_optimize =
                                self.changes_since_optimize.saturating_add(1);
                        } else {
                            inserted_leaves += 1;
                        }
                        self.updated_colliders.push(*modified);
                        self.curr_updated_leaves.push(leaf_index);
                    }
                }
            }
        }

        #[cfg(feature = "parallel")]
        let sequential_leaf_updates = !parallel_leaf_updates;
        #[cfg(not(feature = "parallel"))]
        let sequential_leaf_updates = true;

        #[allow(clippy::collapsible_if)]
        if sequential_leaf_updates {
            // Two passes, mirroring `insert_or_update_batch_partially_parallel`: every
            // existing leaf is updated before any structural insertion, so an insertion's
            // SAH descent (and the rotations it applies) sees all of this step's AABBs
            // rather than a half-updated tree. The batch path cannot interleave the two
            // (its updates run concurrently), so this one must not either — a step that
            // mixes moved colliders with newly added ones would otherwise build a
            // different tree here than it does there.
            let mut deferred_inserts: Vec<usize> = Vec::new();
            for (i, (modified, aabb, change_detection_skin)) in update_workspace.iter().enumerate()
            {
                let leaf_index = modified.into_raw_parts().0;
                // `..._if_present` reports a missing leaf through the lookup it already
                // performs, so deferring insertions costs no extra probe.
                let status = if use_reinsert {
                    self.tree.reinsert_or_update_if_present(
                        *aabb,
                        leaf_index,
                        *change_detection_skin,
                    )
                } else {
                    self.tree
                        .update_partially_if_present(*aabb, leaf_index, *change_detection_skin)
                };
                let Some(status) = status else {
                    deferred_inserts.push(i);
                    continue;
                };
                match status {
                    // New AABB still inside the leaf's fattened AABB: tree untouched. No
                    // refit needed, no new pairs possible (traversal only visits changed
                    // leaves), no pair invalidation (deletion requires a changed leaf).
                    BvhLeafUpdateStatus::Unchanged => {}
                    BvhLeafUpdateStatus::UpdatedInPlace | BvhLeafUpdateStatus::Inserted => {
                        // Only in-place updates degrade the tree quality
                        // (re-insertions self-optimize, fresh insertions pick their
                        // spot by SAH descent).
                        if !use_reinsert && status == BvhLeafUpdateStatus::UpdatedInPlace {
                            self.changes_since_optimize =
                                self.changes_since_optimize.saturating_add(1);
                        }
                        self.updated_colliders.push(*modified);
                        self.curr_updated_leaves.push(leaf_index);
                    }
                }
            }

            // Pass 2: the structural insertions, in `update_workspace` order. Fresh
            // insertions pick their spot by SAH descent, so they never count toward the
            // optimizer's debt, and their status is always `Inserted`.
            inserted_leaves += deferred_inserts.len();
            for i in deferred_inserts {
                let (modified, aabb, change_detection_skin) = &update_workspace[i];
                let leaf_index = modified.into_raw_parts().0;
                let status =
                    self.tree
                        .insert_or_update_partially(*aabb, leaf_index, *change_detection_skin);
                debug_assert_eq!(status, BvhLeafUpdateStatus::Inserted);
                self.updated_colliders.push(*modified);
                self.curr_updated_leaves.push(leaf_index);
            }
        }

        self.update_workspace = update_workspace;

        // The incremental optimizer (and its O(tree) full refit) only runs when enough quality-degrading
        // changes accumulated: every frame under bulk volumes, every 8th for moderate, never for small
        // ones (SAH re-insertion accrues no debt — mostly-static scenes stay O(moving set)).
        let num_updated = self.updated_colliders.len();
        // Hysteresis for the re-insertion regime: `set_aabb` calls arriving before
        // the next `update` need the decision upfront, so it is based on this
        // step's change volume.
        self.reinsert_leaf_updates = num_updated * 16 < self.tree.leaf_count() as usize;
        self.changes_since_optimize = self
            .changes_since_optimize
            .saturating_add(removed_colliders.len() as u32);
        let run_optimizer = self.changes_since_optimize > 0
            && (num_updated * 16 >= leaf_count
                || (self.frame_index % 8 == 0
                    && self.changes_since_optimize as usize * 64 >= leaf_count))
            && self.optimization_strategy == BvhOptimizationStrategy::SubtreeOptimizer;

        // The optimizer is quality-only: defer it (plus its flag-preserving refit) to overlap the narrow
        // phase and solver; inline only when a full refit is needed anyway. Insertions need
        // NO full refit (`Bvh` maintains ancestor AABBs/counts; `refit_partial` resolves their flags — vital for huge mostly-static scenes); removals do (flag raw-merge into ancestors + orphaned wide nodes).
        let must_full_refit = first_pass || !removed_colliders.is_empty() || forced_reinsertion;
        let defer_optimize = run_optimizer && !must_full_refit;

        if run_optimizer {
            // The deferred pass is scheduled to run before the next update, so both
            // cases leave the tree freshly optimized.
            self.changes_since_optimize = 0;
        }

        if run_optimizer && !defer_optimize {
            self.tree.optimize_incremental(&mut self.workspace);
        }

        // NOTE: refit runs after optimization (skips internal-node updates there; allows the depth-first
        // cache-friendly reorder). Full refit is O(node count); with only leaf updates/insertions/relocations,
        // a partial refit visits just the ancestors of BOTH frames' changed leaves (flag clearing) — serial, so full is cheaper when most leaves changed.
        let partial_refit_too_expensive =
            (num_updated + self.prev_updated_leaves.len()) * 16 >= self.tree.leaf_count() as usize;
        let full_refit =
            must_full_refit || (run_optimizer && !defer_optimize) || partial_refit_too_expensive;
        if full_refit {
            #[cfg(feature = "parallel")]
            self.tree.refit_parallel(&mut self.workspace);
            #[cfg(not(feature = "parallel"))]
            self.tree.refit(&mut self.workspace);
        } else {
            self.tree
                .refit_partial(&self.prev_updated_leaves, &self.curr_updated_leaves);
        }
        core::mem::swap(&mut self.prev_updated_leaves, &mut self.curr_updated_leaves);

        self.deferred_optimize_pending |= defer_optimize;

        // A pair the filters keep is created unless both its colliders already hold the
        // limit's overlapping pairs (`Self::max_overlapping_pairs_per_collider`).
        let limit = self.max_overlapping_pairs_per_collider;
        let filter = |co1: u32, co2: u32| -> Option<(ColliderHandle, ColliderHandle)> {
            debug_assert_ne!(co1, co2);
            let (mut collider1, mut handle1) = colliders.get_unknown_gen(co1)?;
            let (mut collider2, mut handle2) = colliders.get_unknown_gen(co2)?;

            if co1 > co2 {
                core::mem::swap(&mut handle1, &mut handle2);
                core::mem::swap(&mut collider1, &mut collider2);
            }

            // Same-parent colliders never collide; keeping their pairs out of the
            // pair map and contact graph keeps bodies with many mutually-overlapping
            // colliders from flooding the narrow phase (issue #970). Reparenting
            // re-discovers via the forced re-insertion pre-pass (`PARENT` above),
            // and the narrow phase's own per-update same-parent check handles pairs
            // whose colliders become same-parent after creation.
            if let (Some(p1), Some(p2)) = (&collider1.parent, &collider2.parent) {
                if p1.handle == p2.handle {
                    return None;
                }
            }

            // Never create a pair the narrow phase's `ActiveCollisionTypes` or
            // collision-groups filters would drop anyway (keeps big static environments
            // and dense group-filtered scenes from flooding the contact graph); later
            // filter-input changes re-discover via the forced re-insertion pre-pass.
            // NOTE: `solver_groups` must NOT be tested here: solver-filtered pairs
            // still produce contact events.
            let rb_type = |co: &Collider| {
                co.parent
                    .and_then(|p| bodies.get(p.handle))
                    .map(|rb| rb.body_type)
                    .unwrap_or(RigidBodyType::Fixed)
            };
            let rb_type1 = rb_type(collider1);
            let rb_type2 = rb_type(collider2);

            if !collider1
                .flags
                .active_collision_types
                .test(rb_type1, rb_type2)
                && !collider2
                    .flags
                    .active_collision_types
                    .test(rb_type1, rb_type2)
            {
                return None;
            }

            if !collider1
                .flags
                .collision_groups
                .test(collider2.flags.collision_groups)
            {
                return None;
            }

            Some((handle1, handle2))
        };

        // The tree walk dominates the pair traversal, so walk it in parallel when there are
        // threads for it — parry pins the parallel walk to the sequential walk's exact pair
        // order — then pre-filter the reported pairs with read-only map probes so only
        // genuinely new pairs are held.
        //
        // The order the walk reaches pairs in follows the tree's shape, which the updates
        // before this one decided (the optimizer's turn, the leaves re-inserted). With no
        // pair refused the order decides nothing but the order pairs are created in, which
        // is what an unlimited broad-phase does. Under the limit, the order a pair is
        // admitted in decides whether it is refused, so an update that could refuse one
        // admits its new pairs leaf by leaf in index order instead: an update following
        // one that refused pairs, one whose held pairs could take two colliders past the
        // limit, and one that reaches more than `Self::MAX_HELD_NEW_PAIRS` new pairs (a
        // heap of bodies spawned together reaches a number that grows with the square of
        // its colliders, so the walk stops holding them there).
        //
        // The probe is read-only in every build. The alternative (a sequential collector
        // updating each visited pair's timestamp, so stale-pair detection could skip it
        // with an integer compare) cannot run concurrently, and its map writes are part of
        // the serialized broad-phase state: keeping it would make the two builds' snapshots
        // differ even on an identical simulation.
        let mut new_pairs = core::mem::take(&mut self.new_pair_candidates);
        new_pairs.clear();
        let mut in_index_order = limit.is_some() && had_crowding;
        if !in_index_order {
            #[cfg(feature = "parallel")]
            let walk_sequentially =
                limit.is_some() && inserted_leaves >= Self::SEQUENTIAL_WALK_INSERTIONS;
            #[cfg(not(feature = "parallel"))]
            let walk_sequentially = {
                let _ = inserted_leaves;
                true
            };
            let pairs = &self.pairs;
            let held = if limit.is_some() {
                Self::MAX_HELD_NEW_PAIRS
            } else {
                usize::MAX
            };

            if walk_sequentially {
                let mut overflowed = false;
                self.tree
                    .traverse_bvtt_single_tree::<{ Self::CHANGE_DETECTION_ENABLED }>(
                        &mut self.workspace,
                        &mut |co1, co2| {
                            if overflowed {
                                return;
                            }
                            if let Some(pair) = filter(co1, co2) {
                                if !pairs.contains_key(&pair) {
                                    if new_pairs.len() >= held {
                                        overflowed = true;
                                        return;
                                    }
                                    new_pairs.push(pair);
                                }
                            }
                        },
                    );
                in_index_order = overflowed;
            } else {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    let candidates = self
                        .tree
                        .traverse_bvtt_single_tree_parallel::<{ Self::CHANGE_DETECTION_ENABLED }>();
                    // rayon's ordered collect keeps the new pairs in traversal order, so the
                    // pair set, adjacency lists and emitted events stay deterministic — and
                    // identical to the sequential walk above.
                    // TODO(perf): avoid systematic `Vec` allocation.
                    let reported: Vec<(ColliderHandle, ColliderHandle)> = candidates
                        .par_chunks(512)
                        .flat_map_iter(|chunk| {
                            chunk.iter().filter_map(|&(co1, co2)| {
                                filter(co1, co2).filter(|pair| !pairs.contains_key(pair))
                            })
                        })
                        .collect();
                    new_pairs.extend(reported);
                    in_index_order = limit.is_some() && new_pairs.len() > held;
                }
            }

            if let (Some(limit), false) = (limit, in_index_order) {
                in_index_order = could_refuse(
                    &new_pairs,
                    &self.overlapping_pair_counts,
                    &mut self.new_pair_counts,
                    limit,
                );
            }
        }

        let mut admission = PairAdmission {
            colliders,
            limit,
            frame_index: self.frame_index,
            own_boxes: &mut self.own_boxes,
            pairs: &mut self.pairs,
            pair_adjacency: &mut self.pair_adjacency,
            overlapping_pair_counts: &mut self.overlapping_pair_counts,
            crowded_colliders: &mut self.crowded_colliders,
            crowded_mask: &mut self.crowded_mask,
            refused_pairs: &mut self.refused_pairs,
            events,
        };

        if in_index_order {
            // `prev_updated_leaves` holds this update's changed leaves since the swap above.
            let changed = &mut self.changed_leaves;
            changed.clear();
            changed.extend(
                self.prev_updated_leaves
                    .iter()
                    .copied()
                    .filter(|leaf| self.tree.leaf_node(*leaf).is_some()),
            );
            changed.sort_unstable();
            changed.dedup();
            let mask = &mut self.changed_mask;
            if let Some(last) = changed.last() {
                if mask.len() <= *last as usize {
                    mask.resize(*last as usize + 1, false);
                }
            }
            for leaf in changed.iter() {
                mask[*leaf as usize] = true;
            }
            let partners = &mut self.leaf_partners;
            for &leaf in changed.iter() {
                let Some(node) = self.tree.leaf_node(leaf) else {
                    continue;
                };
                let aabb = node.aabb();
                partners.clear();
                // A pair of two changed leaves is admitted from the lower one.
                partners.extend(self.tree.intersect_aabb(&aabb).filter(|other| {
                    *other != leaf
                        && !(*other < leaf && mask.get(*other as usize).copied().unwrap_or(false))
                }));
                partners.sort_unstable();
                partners.dedup();
                for &other in partners.iter() {
                    if let Some((handle1, handle2)) = filter(leaf, other) {
                        admission.admit(handle1, handle2);
                    }
                }
            }
            for leaf in changed.iter() {
                mask[*leaf as usize] = false;
            }
        } else {
            for (handle1, handle2) in new_pairs.drain(..) {
                admission.admit(handle1, handle2);
            }
        }
        new_pairs.clear();
        self.new_pair_candidates = new_pairs;

        /*
         *
         * Stale pairs handling (+ pairs removed events).
         *
         */
        // TODO(refactor): looks more complex than it could be.

        // Find outdated entries. A pair can only stop overlapping if one of its colliders
        // changed in the tree, so only pairs adjacent to updated/removed colliders are
        // checked. (A linear scan of the whole pair map used to be the fallback when most
        // colliders moved, but it was only worth it thanks to a per-pair timestamp
        // updated by the sequential pair collector: a map write the parallel collector
        // cannot do, and part of the serialized broad-phase state. One scan for every
        // build is both simpler and what the parallel build already did.)
        self.stale_pairs.clear();

        // Pairs involving a removed collider are always dropped (without emitting an
        // event, matching the behavior of the narrow-phase which handles removed
        // colliders on its own).
        for handle in removed_colliders {
            if let Some(mut others) = self.pair_adjacency.remove(handle.0, Vec::new()) {
                for other in others.drain(..) {
                    self.stale_pairs.push((*handle, other, false));
                }
            }
        }

        // Adjacency scan: pure read-only lookups, stale candidates flattened in `updated_colliders`
        // order (deterministic). No map probe: adjacency membership implies map membership, and the
        // sequential application tolerates duplicates via `pairs.remove`. No timestamp fast-path —
        // the tree's geometry is the only input, which is what lets it run concurrently.
        // Each pair sits in both its colliders' adjacency lists, so a pair whose two
        // sides both moved would be examined twice — the common case in a dense scene,
        // and the work the old timestamp fast-path used to hide. Visit those from the
        // lower-index side only. Pairs with one static side keep being visited from their
        // moving side. (Duplicates were harmless — the application loop dedups through
        // `pairs.remove` — so dropping them changes no result.)
        self.updated_mask.clear();
        self.updated_mask.resize(
            self.updated_colliders
                .iter()
                .map(|h| h.into_raw_parts().0 as usize + 1)
                .max()
                .unwrap_or(0),
            false,
        );
        for handle in &self.updated_colliders {
            self.updated_mask[handle.into_raw_parts().0 as usize] = true;
        }

        {
            let tree = &self.tree;
            let pair_adjacency = &self.pair_adjacency;
            let updated_mask = &self.updated_mask;
            let scan =
                |handle: &ColliderHandle, out: &mut Vec<(ColliderHandle, ColliderHandle, bool)>| {
                    let Some(others) = pair_adjacency.get(handle.0) else {
                        return;
                    };

                    // Fetched once for the whole adjacency list: the per-pair lookups
                    // are random accesses into the node array, and half of them are this
                    // same leaf. Both tests below are symmetric, so pulling one side out
                    // does not change the outcome.
                    let node_self = tree.leaf_node(handle.into_raw_parts().0);

                    let self_index = handle.into_raw_parts().0;

                    for other in others {
                        let other_index = other.into_raw_parts().0;
                        if self_index > other_index
                            && updated_mask
                                .get(other_index as usize)
                                .copied()
                                .unwrap_or(false)
                        {
                            // Both sides moved: this pair is visited from `other`.
                            continue;
                        }

                        let (h0, h1) = if self_index > other_index {
                            (*other, *handle)
                        } else {
                            (*handle, *other)
                        };

                        let Some(node0) = node_self else {
                            out.push((h0, h1, false));
                            continue;
                        };
                        let Some(node1) = tree.leaf_node(other_index) else {
                            out.push((h0, h1, false));
                            continue;
                        };

                        if (!Self::CHANGE_DETECTION_ENABLED
                            || node0.is_changed()
                            || node1.is_changed())
                            && !node0.intersects(node1)
                        {
                            out.push((h0, h1, true));
                        }
                    }
                };

            // rayon's ordered `par_extend` appends the chunks in order, so the flattened
            // result matches the sequential scan below element for element.
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                let mut stale_pairs = core::mem::take(&mut self.stale_pairs);
                stale_pairs.par_extend(self.updated_colliders.par_chunks(256).flat_map_iter(
                    |chunk| {
                        // TODO(perf): avoid these Vec allocations?
                        let mut out = Vec::new();
                        for handle in chunk {
                            scan(handle, &mut out);
                        }
                        out
                    },
                ));
                self.stale_pairs = stale_pairs;
            }

            #[cfg(not(feature = "parallel"))]
            {
                let mut stale_pairs = core::mem::take(&mut self.stale_pairs);
                for handle in &self.updated_colliders {
                    scan(handle, &mut stale_pairs);
                }
                self.stale_pairs = stale_pairs;
            }
        }

        // Canonical order: which detection variant ran (and its iteration order —
        // hash-map order for the full scan) must not leak into the `DeletePair`
        // sequence, which decides contact-graph edge-id reuse.
        self.stale_pairs
            .sort_unstable_by_key(|&(h0, h1, emit_event)| {
                let a = h0.into_raw_parts().0;
                let b = h1.into_raw_parts().0;
                (a.min(b), a.max(b), emit_event)
            });

        for i in 0..self.stale_pairs.len() {
            let (h0, h1, emit_event) = self.stale_pairs[i];
            let (h0, h1) = if h0.into_raw_parts().0 > h1.into_raw_parts().0 {
                (h1, h0)
            } else {
                (h0, h1)
            };

            // The `remove` check also deduplicates: the same pair can be pushed twice
            // if both its colliders changed this frame.
            if let Some(overlapping) = crate::utils::hashmap_remove(&mut self.pairs, &(h0, h1)) {
                if overlapping {
                    release_overlapping_pair(&mut self.overlapping_pair_counts, h0, h1);
                }
                for (ha, hb) in [(h0, h1), (h1, h0)] {
                    if let Some(others) = self.pair_adjacency.get_mut(ha.0) {
                        if let Some(pos) = others.iter().position(|h| *h == hb) {
                            others.swap_remove(pos);
                        }
                    }
                }

                if emit_event {
                    events.push(BroadPhasePairEvent::DeletePair(ColliderPair::new(h0, h1)));
                }
            }
        }

        // A removed collider's pairs are gone with it, and so is its count.
        for handle in removed_colliders {
            self.overlapping_pair_counts.remove(handle.0, 0);
        }

        // Ordered by index for the next update and for `crowded_colliders`.
        for handle in &self.crowded_colliders {
            self.crowded_mask[handle.into_raw_parts().0 as usize] = false;
        }
        self.crowded_colliders
            .sort_unstable_by_key(|handle| handle.into_raw_parts());
    }

    /// Deletes every pair of the colliders forgotten since the last update, pushing a
    /// `DeletePair` event for each (ordered by the pair's collider indices), and returns
    /// the forgotten colliders that still exist, ordered by index.
    fn delete_forgotten_pairs(
        &mut self,
        colliders: &ColliderSet,
        events: &mut Vec<BroadPhasePairEvent>,
    ) -> Vec<ColliderHandle> {
        let mut forgotten = core::mem::take(&mut self.forgotten_colliders);
        forgotten.retain(|handle| colliders.contains(*handle));

        let mut deleted = Vec::new();
        for handle in &forgotten {
            let Some(others) = self.pair_adjacency.get_mut(handle.0) else {
                continue;
            };
            for other in core::mem::take(others) {
                let (h0, h1) = if handle.into_raw_parts().0 < other.into_raw_parts().0 {
                    (*handle, other)
                } else {
                    (other, *handle)
                };
                if let Some(overlapping) = crate::utils::hashmap_remove(&mut self.pairs, &(h0, h1))
                {
                    if overlapping {
                        release_overlapping_pair(&mut self.overlapping_pair_counts, h0, h1);
                    }
                    if let Some(list) = self.pair_adjacency.get_mut(other.0) {
                        if let Some(pos) = list.iter().position(|h| h == handle) {
                            list.swap_remove(pos);
                        }
                    }
                    deleted.push((h0, h1));
                }
            }
        }

        deleted.sort_unstable_by_key(|(h0, h1)| (h0.into_raw_parts().0, h1.into_raw_parts().0));
        events.extend(
            deleted
                .into_iter()
                .map(|(h0, h1)| BroadPhasePairEvent::DeletePair(ColliderPair::new(h0, h1))),
        );
        forgotten
    }
}

/// Creates the pairs the broad-phase traversal reports, one at a time, under
/// [`BroadPhaseBvh::max_overlapping_pairs_per_collider`].
struct PairAdmission<'a> {
    colliders: &'a ColliderSet,
    limit: Option<u32>,
    frame_index: u32,
    own_boxes: &'a mut Vec<(u32, Aabb)>,
    pairs: &'a mut HashMap<(ColliderHandle, ColliderHandle), bool>,
    pair_adjacency: &'a mut Coarena<Vec<ColliderHandle>>,
    overlapping_pair_counts: &'a mut Coarena<u32>,
    crowded_colliders: &'a mut Vec<ColliderHandle>,
    crowded_mask: &'a mut Vec<bool>,
    refused_pairs: &'a mut usize,
    events: &'a mut Vec<BroadPhasePairEvent>,
}

impl PairAdmission<'_> {
    /// Creates the pair `(handle1, handle2)` the filters kept, unless the broad-phase
    /// already holds it, or both colliders already hold the limit's overlapping pairs.
    fn admit(&mut self, handle1: ColliderHandle, handle2: ColliderHandle) {
        if self.pairs.contains_key(&(handle1, handle2)) {
            return;
        }
        if let Some(limit) = self.limit {
            let count = |handle: ColliderHandle| {
                self.overlapping_pair_counts
                    .get(handle.0)
                    .copied()
                    .unwrap_or(0)
            };
            if count(handle1) >= limit && count(handle2) >= limit {
                *self.refused_pairs += 1;
                self.mark_crowded(handle1);
                self.mark_crowded(handle2);
                return;
            }
        }
        let overlapping = self.limit.is_some() && self.overlapping(handle1, handle2);
        if overlapping {
            *self
                .overlapping_pair_counts
                .ensure_element_exist(handle1.0, 0) += 1;
            *self
                .overlapping_pair_counts
                .ensure_element_exist(handle2.0, 0) += 1;
        }

        self.pairs.insert((handle1, handle2), overlapping);
        self.pair_adjacency
            .ensure_element_exist(handle1.0, Vec::new())
            .push(handle2);
        self.pair_adjacency
            .ensure_element_exist(handle2.0, Vec::new())
            .push(handle1);
        self.events
            .push(BroadPhasePairEvent::AddPair(ColliderPair::new(
                handle1, handle2,
            )));
    }

    /// Whether the two colliders' own boxes (their shapes' boxes where they stand,
    /// without the margins the broad-phase pads its leaves by) overlap.
    fn overlapping(&mut self, handle1: ColliderHandle, handle2: ColliderHandle) -> bool {
        match (self.own_box(handle1), self.own_box(handle2)) {
            (Some(box1), Some(box2)) => box1.intersects(&box2),
            _ => false,
        }
    }

    /// The box of the collider's shape where it stands, computed once per update.
    fn own_box(&mut self, handle: ColliderHandle) -> Option<Aabb> {
        let index = handle.into_raw_parts().0 as usize;
        if let Some((frame, own)) = self.own_boxes.get(index) {
            if *frame == self.frame_index {
                return Some(*own);
            }
        }
        let own = self.colliders.get(handle)?.compute_aabb();
        if self.own_boxes.len() <= index {
            self.own_boxes.resize(
                index + 1,
                (self.frame_index.wrapping_sub(1), Aabb::new_invalid()),
            );
        }
        self.own_boxes[index] = (self.frame_index, own);
        Some(own)
    }

    /// Records that a pair of `handle` was refused at this update.
    fn mark_crowded(&mut self, handle: ColliderHandle) {
        let index = handle.into_raw_parts().0 as usize;
        if self.crowded_mask.len() <= index {
            self.crowded_mask.resize(index + 1, false);
        }
        if !self.crowded_mask[index] {
            self.crowded_mask[index] = true;
            self.crowded_colliders.push(handle);
        }
    }
}

/// Whether admitting `new_pairs` in the order given could refuse one under `limit`.
///
/// A pair is refused only when both its colliders already hold `limit` overlapping pairs,
/// and a collider gains one at most per new pair reported for it: a pair whose two
/// colliders each start below `limit` by more than the new pairs reported for them is
/// admitted whatever the order.
fn could_refuse(
    new_pairs: &[(ColliderHandle, ColliderHandle)],
    counts: &Coarena<u32>,
    reported: &mut Vec<u32>,
    limit: u32,
) -> bool {
    let index = |handle: ColliderHandle| handle.into_raw_parts().0 as usize;
    for (handle1, handle2) in new_pairs {
        for handle in [*handle1, *handle2] {
            if reported.len() <= index(handle) {
                reported.resize(index(handle) + 1, 0);
            }
            reported[index(handle)] += 1;
        }
    }
    let may_reach = |handle: ColliderHandle| {
        counts.get(handle.0).copied().unwrap_or(0) as u64 + reported[index(handle)] as u64
            > limit as u64
    };
    let refusable = new_pairs
        .iter()
        .any(|(handle1, handle2)| may_reach(*handle1) && may_reach(*handle2));
    for (handle1, handle2) in new_pairs {
        reported[index(*handle1)] = 0;
        reported[index(*handle2)] = 0;
    }
    refusable
}

/// Takes an overlapping pair off the counts of its two colliders.
fn release_overlapping_pair(
    counts: &mut Coarena<u32>,
    handle1: ColliderHandle,
    handle2: ColliderHandle,
) {
    for handle in [handle1, handle2] {
        if let Some(count) = counts.get_mut(handle.0) {
            *count = count.saturating_sub(1);
        }
    }
}
