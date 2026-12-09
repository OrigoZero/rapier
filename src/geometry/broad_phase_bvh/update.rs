//! The broad-phase update pass: BVH leaf maintenance (refit-free re-inserts,
//! partial/full refits, deferred optimization scheduling) plus the pair
//! creation and stale-pair removal bookkeeping.

use super::{BroadPhaseBvh, BvhOptimizationStrategy, PairRoom};
use crate::alloc_prelude::*;
use crate::data::Coarena;
use crate::dynamics::{IntegrationParameters, RigidBodySet, RigidBodyType};
use crate::geometry::Collider;
use crate::geometry::{
    Aabb, BroadPhasePairEvent, ColliderChanges, ColliderHandle, ColliderPair, ColliderSet,
};
use crate::math::{Real, Vector};
use alloc::collections::BinaryHeap;
use parry::partitioning::{Bvh, BvhLeafUpdateStatus};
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
        // form again and a refused one is created once one of its colliders takes it.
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
        // Under the limit every new pair is also offered to both its colliders, each of
        // which keeps the nearest of the pairs offered to it that fit in its room (see
        // `Self::max_pairs_per_collider`). Which pairs those are follows from the pairs and
        // where the colliders stand, never from the order the walk reaches them in, which
        // the tree's shape decides (the optimizer's turn, the leaves earlier updates
        // re-inserted). When every pair offered fits, every new pair is created in the
        // walk's order, as an unlimited broad-phase creates them. A step that follows one
        // that refused pairs, or that inserts many leaves at once (a heap of bodies spawned
        // together), can reach a number of pairs that grows with the square of the
        // colliders involved, so it walks the tree sequentially and holds at most
        // `Self::MAX_HELD_NEW_PAIRS` of them.
        //
        // The probe is read-only in every build. The alternative (a sequential collector
        // updating each visited pair's timestamp, so stale-pair detection could skip it
        // with an integer compare) cannot run concurrently, and its map writes are part of
        // the serialized broad-phase state: keeping it would make the two builds' snapshots
        // differ even on an identical simulation.
        let limit = self.max_pairs_per_collider;
        let mut new_pairs = core::mem::take(&mut self.new_pair_candidates);
        new_pairs.clear();
        let mut exempt = core::mem::take(&mut self.exempt_pairs);
        exempt.clear();
        let mut nearest = NearestPartners {
            limit: limit.unwrap_or(u32::MAX),
            colliders,
            bodies,
            tree: &self.tree,
            pairs: &self.pairs,
            pair_adjacency: &self.pair_adjacency,
            partners: &mut self.nearest_partners,
            touched: &mut self.nearest_touched,
            exempt: &mut exempt,
            offered: 0,
            overfull: false,
        };
        #[cfg(feature = "parallel")]
        let walk_sequentially = limit.is_some()
            && (had_crowding || inserted_leaves >= Self::SEQUENTIAL_WALK_INSERTIONS);
        #[cfg(not(feature = "parallel"))]
        let walk_sequentially = {
            let _ = (had_crowding, inserted_leaves);
            true
        };
        let held = if limit.is_some() {
            Self::MAX_HELD_NEW_PAIRS
        } else {
            usize::MAX
        };
        let mut overflowed = false;
        {
            let pairs = &self.pairs;
            let mut report = |pair: (ColliderHandle, ColliderHandle)| {
                if limit.is_some() {
                    nearest.offer(pair);
                }
                if new_pairs.len() < held {
                    new_pairs.push(pair);
                } else {
                    overflowed = true;
                }
            };
            if walk_sequentially {
                self.tree
                    .traverse_bvtt_single_tree::<{ Self::CHANGE_DETECTION_ENABLED }>(
                        &mut self.workspace,
                        &mut |co1, co2| {
                            if let Some(pair) = filter(co1, co2) {
                                if !pairs.contains_key(&pair) {
                                    report(pair);
                                }
                            }
                        },
                    );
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
                    for pair in reported {
                        report(pair);
                    }
                }
            }
        }

        if limit.is_some() && (nearest.overfull || overflowed) {
            // The pairs each collider kept, created in index order.
            let mut admitted = 0usize;
            let mut taken = core::mem::take(&mut self.taken_pairs);
            taken.clear();
            let offered = nearest.offered;
            nearest.drain(
                &mut taken,
                &mut self.crowded_mask,
                &mut self.crowded_colliders,
            );
            taken.sort_unstable();
            let mut at = 0;
            while at < taken.len() {
                let (index1, index2, kept_by) = taken[at];
                let mut next = at + 1;
                while next < taken.len() && (taken[next].0, taken[next].1) == (index1, index2) {
                    next += 1;
                }
                // Listed twice: both colliders kept it.
                let room = if next - at > 1 {
                    room_when_both_keep(&self.tree, index1, index2)
                } else {
                    kept_by
                };
                at = next;
                if let Some((handle1, handle2)) = filter(index1, index2) {
                    create_pair(
                        &mut self.pairs,
                        &mut self.pair_adjacency,
                        events,
                        handle1,
                        handle2,
                        room,
                    );
                    admitted += 1;
                }
            }
            self.refused_pairs = offered - admitted;
            self.taken_pairs = taken;
        } else {
            nearest.drain(
                &mut Vec::new(),
                &mut self.crowded_mask,
                &mut self.crowded_colliders,
            );
            // Every pair offered fit: both its colliders kept each pair the limit holds.
            for (handle1, handle2) in new_pairs.drain(..) {
                if !self.pairs.contains_key(&(handle1, handle2)) {
                    let room = if limit.is_some()
                        && limits_the_pair(
                            body_type(colliders, bodies, handle1),
                            body_type(colliders, bodies, handle2),
                        ) {
                        room_when_both_keep(
                            &self.tree,
                            handle1.into_raw_parts().0,
                            handle2.into_raw_parts().0,
                        )
                    } else {
                        PairRoom::Neither
                    };
                    create_pair(
                        &mut self.pairs,
                        &mut self.pair_adjacency,
                        events,
                        handle1,
                        handle2,
                        room,
                    );
                }
            }
        }
        new_pairs.clear();
        self.new_pair_candidates = new_pairs;
        exempt.clear();
        self.exempt_pairs = exempt;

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
            if crate::utils::hashmap_remove(&mut self.pairs, &(h0, h1)).is_some() {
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
                if crate::utils::hashmap_remove(&mut self.pairs, &(h0, h1)).is_some() {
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

/// Creates the pair `(handle1, handle2)`, taking room from the collider `room` names,
/// recording it in the pair map and both adjacency lists and pushing its `AddPair` event.
fn create_pair(
    pairs: &mut HashMap<(ColliderHandle, ColliderHandle), PairRoom>,
    pair_adjacency: &mut Coarena<Vec<ColliderHandle>>,
    events: &mut Vec<BroadPhasePairEvent>,
    handle1: ColliderHandle,
    handle2: ColliderHandle,
    room: PairRoom,
) {
    pairs.insert((handle1, handle2), room);
    pair_adjacency
        .ensure_element_exist(handle1.0, Vec::new())
        .push(handle2);
    pair_adjacency
        .ensure_element_exist(handle2.0, Vec::new())
        .push(handle1);
    events.push(BroadPhasePairEvent::AddPair(ColliderPair::new(
        handle1, handle2,
    )));
}

/// The partners one collider keeps of the new pairs offered to it at one update: the
/// nearest ones, as many as its room holds.
#[derive(Clone, Default)]
pub(super) struct KeptPartners {
    /// The pairs the collider may still take: the limit less the pairs that take its room.
    room: u32,
    /// Whether a pair offered to it did not fit.
    overfull: bool,
    /// The kept partners, the farthest on top, by [`partner_key`].
    kept: BinaryHeap<PartnerKey>,
}
crate::data::heap_size::heap_size_fields!(KeptPartners {
    room,
    overfull,
    kept,
    ;
});

/// Offers each new pair to both its colliders under
/// [`BroadPhaseBvh::max_pairs_per_collider`].
struct NearestPartners<'a> {
    limit: u32,
    colliders: &'a ColliderSet,
    bodies: &'a RigidBodySet,
    tree: &'a Bvh,
    pairs: &'a HashMap<(ColliderHandle, ColliderHandle), PairRoom>,
    pair_adjacency: &'a Coarena<Vec<ColliderHandle>>,
    partners: &'a mut Vec<KeptPartners>,
    touched: &'a mut Vec<u32>,
    /// The new pairs held to no limit, as `(lower index, higher index)`: each joins a
    /// dynamic body to a fixed one (see [`limits_the_pair`]).
    exempt: &'a mut Vec<(u32, u32)>,
    /// The number of pairs offered.
    offered: usize,
    /// Whether a pair offered to some collider did not fit.
    overfull: bool,
}

impl NearestPartners<'_> {
    fn offer(&mut self, (handle1, handle2): (ColliderHandle, ColliderHandle)) {
        self.offered += 1;
        let index1 = handle1.into_raw_parts().0;
        let index2 = handle2.into_raw_parts().0;
        let type1 = body_type(self.colliders, self.bodies, handle1);
        let type2 = body_type(self.colliders, self.bodies, handle2);
        if !limits_the_pair(type1, type2) {
            self.exempt.push((index1.min(index2), index1.max(index2)));
            return;
        }
        let (Some(leaf1), Some(leaf2)) = (self.tree.leaf_node(index1), self.tree.leaf_node(index2))
        else {
            return;
        };
        let (aabb1, aabb2) = (leaf1.aabb(), leaf2.aabb());
        let tie = pair_tie_break(index1, index2);
        self.keep(handle1, partner_key(&aabb1, &aabb2, tie, index2));
        self.keep(handle2, partner_key(&aabb2, &aabb1, tie, index1));
    }

    /// Offers the partner `key` names to the collider `handle`.
    fn keep(&mut self, handle: ColliderHandle, key: PartnerKey) {
        let index = handle.into_raw_parts().0 as usize;
        if self.partners.len() <= index {
            self.partners.resize_with(index + 1, KeptPartners::default);
        }
        let entry = &mut self.partners[index];
        if entry.kept.is_empty() && !entry.overfull {
            let pairs = self.pairs;
            let held = self
                .pair_adjacency
                .get(handle.0)
                .map(|others| {
                    others
                        .iter()
                        .filter(|other| takes_room_of(pairs, handle, **other))
                        .count()
                })
                .unwrap_or(0);
            entry.room = self.limit.saturating_sub(held as u32);
            self.touched.push(index as u32);
        }
        if entry.room == 0 {
            entry.overfull = true;
            self.overfull = true;
            return;
        }
        entry.kept.push(key);
        if entry.kept.len() > entry.room as usize {
            entry.kept.pop();
            entry.overfull = true;
            self.overfull = true;
        }
    }

    /// Moves the kept pairs into `taken` as `(lower index, higher index, the collider that
    /// kept it)`, a pair both colliders kept once for each, and the pairs held to no limit
    /// with [`PairRoom::Neither`]; lists every collider a pair offered to it did not fit
    /// (`crowded`, through `mask`), and clears the workspace.
    fn drain(
        &mut self,
        taken: &mut Vec<(u32, u32, PairRoom)>,
        mask: &mut Vec<bool>,
        crowded: &mut Vec<ColliderHandle>,
    ) {
        taken.extend(
            self.exempt
                .drain(..)
                .map(|(index1, index2)| (index1, index2, PairRoom::Neither)),
        );
        for index in self.touched.drain(..) {
            let entry = &mut self.partners[index as usize];
            for (_, _, _, partner) in entry.kept.drain() {
                let kept_by = if index < partner {
                    PairRoom::First
                } else {
                    PairRoom::Second
                };
                taken.push((index.min(partner), index.max(partner), kept_by));
            }
            if entry.overfull {
                entry.overfull = false;
                if mask.len() <= index as usize {
                    mask.resize(index as usize + 1, false);
                }
                if !mask[index as usize] {
                    mask[index as usize] = true;
                    if let Some((_, handle)) = self.colliders.get_unknown_gen(index) {
                        crowded.push(handle);
                    }
                }
            }
            entry.room = 0;
        }
    }
}

/// The type of the body the collider `handle` is attached to: a collider with no parent
/// (or one already removed) stands fixed.
fn body_type(
    colliders: &ColliderSet,
    bodies: &RigidBodySet,
    handle: ColliderHandle,
) -> RigidBodyType {
    colliders
        .get(handle)
        .and_then(|co| co.parent.as_ref())
        .and_then(|parent| bodies.get(parent.handle))
        .map(|rb| rb.body_type)
        .unwrap_or(RigidBodyType::Fixed)
}

/// Whether the pair of `handle` and `other` takes room from `handle`.
fn takes_room_of(
    pairs: &HashMap<(ColliderHandle, ColliderHandle), PairRoom>,
    handle: ColliderHandle,
    other: ColliderHandle,
) -> bool {
    let (key, own) = if handle.into_raw_parts().0 < other.into_raw_parts().0 {
        ((handle, other), PairRoom::First)
    } else {
        ((other, handle), PairRoom::Second)
    };
    pairs.get(&key) == Some(&own)
}

/// Whose room a pair both its colliders kept takes: the collider whose box has the shorter
/// diagonal, so a large body many small ones rest on keeps its room for what it meets,
/// then the pair's [`pair_tie_break`].
fn room_when_both_keep(tree: &Bvh, index1: u32, index2: u32) -> PairRoom {
    let diagonal = |index| {
        tree.leaf_node(index)
            .map(|leaf| leaf.aabb().extents().length_squared())
            .unwrap_or(0.0)
    };
    let (diagonal1, diagonal2) = (diagonal(index1), diagonal(index2));
    if diagonal1 < diagonal2 {
        PairRoom::First
    } else if diagonal2 < diagonal1 {
        PairRoom::Second
    } else if pair_tie_break(index1, index2) & 1 == 0 {
        PairRoom::First
    } else {
        PairRoom::Second
    }
}

/// Whether [`BroadPhaseBvh::max_pairs_per_collider`] holds a pair between colliders on
/// bodies of these types: every pair but one that joins a dynamic body to a fixed one
/// (the ground, a wall, a static prop, a collider with no body), which is always created
/// and takes no collider's room, so a dynamic body is never refused what it rests on,
/// however many other bodies rest there or on it. A kinematic body moves, and as many of
/// them can stand at one point as dynamic bodies can (another peer's replicas of a heap
/// of dynamic bodies are kinematic bodies), so a pair with one is held like a pair of two
/// dynamic bodies: a body resting on a kinematic platform takes the pair into its own
/// room, which leaves the platform's room free however many bodies it carries.
fn limits_the_pair(type1: RigidBodyType, type2: RigidBodyType) -> bool {
    !(type1.is_dynamic() && type2.is_fixed() || type1.is_fixed() && type2.is_dynamic())
}

/// How near a partner is to a collider, nearest first: how far the partner's box lies
/// from the collider's center, then how far apart the two centers are, then the pair's
/// [`pair_tie_break`], then the partner's index. Non-negative floats order as their
/// bits do.
type PartnerKey = (u64, u64, u64, u32);

/// A value of the pair `index1`, `index2` alone (the same from either side) that orders
/// partners standing equally near: colliders spawned at one point keep partners spread
/// over the whole heap rather than every one keeping the lowest indices, which would
/// hand a few colliders a pair with every other.
fn pair_tie_break(index1: u32, index2: u32) -> u64 {
    let mut x = (u64::from(index1.min(index2)) << 32) | u64::from(index1.max(index2));
    // splitmix64's finalizer.
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The [`PartnerKey`] of the collider whose box is `other` (at index `other_index`) for
/// the collider whose box is `own`, with the pair's `tie` break.
fn partner_key(own: &Aabb, other: &Aabb, tie: u64, other_index: u32) -> PartnerKey {
    let center = own.center();
    let outside = (other.mins - center)
        .max(center - other.maxs)
        .max(Vector::ZERO);
    let apart = other.center() - center;
    (
        u64::from(outside.length_squared().to_bits()),
        u64::from(apart.length_squared().to_bits()),
        tie,
        other_index,
    )
}
