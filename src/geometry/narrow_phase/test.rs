//! Narrow-phase regression tests (collider re-parenting interactions).

#[allow(unused_imports)]
use crate::alloc_prelude::*;
use crate::math::Vector;
use crate::prelude::{
    CCDSolver, ColliderBuilder, DefaultBroadPhase, IntegrationParameters, PhysicsPipeline,
    RigidBodyBuilder,
};
use std::{format, println};

use super::*;

use crate::dynamics::{ImpulseJointSet, MultibodyJointSet, RigidBodyHandle, SoftBodySet};

/// Test for https://github.com/dimforge/rapier/issues/734.
#[test]
pub fn collider_set_parent_depenetration() {
    // This tests the scenario:
    // 1. Body A has two colliders attached (and overlapping), Body B has none.
    // 2. One of the colliders from Body A gets re-parented to Body B.
    //    -> Collision is properly detected between the colliders of A and B.
    let mut rigid_body_set = RigidBodySet::new();
    let mut collider_set = ColliderSet::new();

    /* Create the ground. */
    let collider = ColliderBuilder::ball(0.5);

    /* Create body 1, which will contain both colliders at first. */
    let rigid_body_1 = RigidBodyBuilder::dynamic()
        .translation(Vector::new(0.0, 0.0, 0.0))
        .build();
    let body_1_handle = rigid_body_set.insert(rigid_body_1);

    /* Create collider 1. Parent it to rigid body 1. */
    let collider_1_handle =
        collider_set.insert_with_parent(collider.build(), body_1_handle, &mut rigid_body_set);

    /* Create collider 2. Parent it to rigid body 1. */
    let collider_2_handle =
        collider_set.insert_with_parent(collider.build(), body_1_handle, &mut rigid_body_set);

    /* Create body 2. No attached colliders yet. */
    let rigid_body_2 = RigidBodyBuilder::dynamic()
        .translation(Vector::new(0.0, 0.0, 0.0))
        .build();
    let body_2_handle = rigid_body_set.insert(rigid_body_2);

    /* Create other structures necessary for the simulation. */
    let gravity = Vector::ZERO;
    let integration_parameters = IntegrationParameters::default();
    let mut physics_pipeline = PhysicsPipeline::new();
    let mut island_manager = IslandManager::new();
    let mut broad_phase = DefaultBroadPhase::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut impulse_joint_set = ImpulseJointSet::new();
    let mut multibody_joint_set = MultibodyJointSet::new();
    let mut soft_body_set = SoftBodySet::new();
    let mut ccd_solver = CCDSolver::new();
    let physics_hooks = ();
    let event_handler = ();

    physics_pipeline.step(
        gravity,
        &integration_parameters,
        &mut island_manager,
        &mut broad_phase,
        &mut narrow_phase,
        &mut rigid_body_set,
        &mut collider_set,
        &mut impulse_joint_set,
        &mut multibody_joint_set,
        &mut soft_body_set,
        &mut ccd_solver,
        &physics_hooks,
        &event_handler,
    );
    let collider_1_position = collider_set.get(collider_1_handle).unwrap().pos;
    let collider_2_position = collider_set.get(collider_2_handle).unwrap().pos;
    assert!((collider_1_position.translation - collider_2_position.translation).length() < 0.5f32);

    // Same-parent pairs are filtered out by the broad phase (issue #970), so no (empty)
    // contact pair is registered while both colliders share their parent. If one of them
    // is re-parented, the broad phase must re-generate the pair (asserted below).
    assert!(
        narrow_phase
            .contact_pair(collider_1_handle, collider_2_handle)
            .is_none_or(|pair| pair.manifolds().is_empty()),
        "No contact should be simulated between same-parent colliders."
    );
    assert!(
        narrow_phase
            .intersection_pair(collider_1_handle, collider_2_handle)
            .is_none(),
        "Interaction pair is for sensors"
    );
    /* Parent collider 2 to body 2. */
    collider_set.set_parent(collider_2_handle, Some(body_2_handle), &mut rigid_body_set);

    physics_pipeline.step(
        gravity,
        &integration_parameters,
        &mut island_manager,
        &mut broad_phase,
        &mut narrow_phase,
        &mut rigid_body_set,
        &mut collider_set,
        &mut impulse_joint_set,
        &mut multibody_joint_set,
        &mut soft_body_set,
        &mut ccd_solver,
        &physics_hooks,
        &event_handler,
    );

    let contact_pair = narrow_phase
        .contact_pair(collider_1_handle, collider_2_handle)
        .expect("The contact pair should exist.");
    assert_eq!(contact_pair.manifolds().len(), 1);
    assert!(
        narrow_phase
            .intersection_pair(collider_1_handle, collider_2_handle)
            .is_none(),
        "Interaction pair is for sensors"
    );

    /* Run the game loop, stepping the simulation once per frame. */
    for _ in 0..200 {
        physics_pipeline.step(
            gravity,
            &integration_parameters,
            &mut island_manager,
            &mut broad_phase,
            &mut narrow_phase,
            &mut rigid_body_set,
            &mut collider_set,
            &mut impulse_joint_set,
            &mut multibody_joint_set,
            &mut soft_body_set,
            &mut ccd_solver,
            &physics_hooks,
            &event_handler,
        );

        let collider_1_position = collider_set.get(collider_1_handle).unwrap().pos;
        let collider_2_position = collider_set.get(collider_2_handle).unwrap().pos;
        println!("collider 1 position: {}", collider_1_position.translation);
        println!("collider 2 position: {}", collider_2_position.translation);
    }

    let collider_1_position = collider_set.get(collider_1_handle).unwrap().pos;
    let collider_2_position = collider_set.get(collider_2_handle).unwrap().pos;
    println!("collider 2 position: {}", collider_2_position.translation);
    assert!(
        (collider_1_position.translation - collider_2_position.translation).length() >= 0.5f32,
        "colliders should no longer be penetrating."
    );
}

/// Test for https://github.com/dimforge/rapier/issues/734.
#[test]
pub fn collider_set_parent_no_self_intersection() {
    // This tests the scenario:
    // 1. Body A and Body B each have one collider attached.
    //    -> There should be a collision detected between A and B.
    // 2. The collider from Body B gets attached to Body A.
    //    -> There should no longer be any collision between A and B.
    // 3. Re-parent one of the collider from Body A to Body B again.
    //    -> There should a collision again.
    let mut rigid_body_set = RigidBodySet::new();
    let mut collider_set = ColliderSet::new();

    /* Create the ground. */
    let collider = ColliderBuilder::ball(0.5);

    /* Create body 1, which will contain collider 1. */
    let rigid_body_1 = RigidBodyBuilder::dynamic()
        .translation(Vector::new(0.0, 0.0, 0.0))
        .build();
    let body_1_handle = rigid_body_set.insert(rigid_body_1);

    /* Create collider 1. Parent it to rigid body 1. */
    let collider_1_handle =
        collider_set.insert_with_parent(collider.build(), body_1_handle, &mut rigid_body_set);

    /* Create body 2, which will contain collider 2 at first. */
    let rigid_body_2 = RigidBodyBuilder::dynamic()
        .translation(Vector::new(0.0, 0.0, 0.0))
        .build();
    let body_2_handle = rigid_body_set.insert(rigid_body_2);

    /* Create collider 2. Parent it to rigid body 2. */
    let collider_2_handle =
        collider_set.insert_with_parent(collider.build(), body_2_handle, &mut rigid_body_set);

    /* Create other structures necessary for the simulation. */
    let gravity = Vector::ZERO;
    let integration_parameters = IntegrationParameters::default();
    let mut physics_pipeline = PhysicsPipeline::new();
    let mut island_manager = IslandManager::new();
    let mut broad_phase = DefaultBroadPhase::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut impulse_joint_set = ImpulseJointSet::new();
    let mut multibody_joint_set = MultibodyJointSet::new();
    let mut soft_body_set = SoftBodySet::new();
    let mut ccd_solver = CCDSolver::new();
    let physics_hooks = ();
    let event_handler = ();

    physics_pipeline.step(
        gravity,
        &integration_parameters,
        &mut island_manager,
        &mut broad_phase,
        &mut narrow_phase,
        &mut rigid_body_set,
        &mut collider_set,
        &mut impulse_joint_set,
        &mut multibody_joint_set,
        &mut soft_body_set,
        &mut ccd_solver,
        &physics_hooks,
        &event_handler,
    );

    let contact_pair = narrow_phase
        .contact_pair(collider_1_handle, collider_2_handle)
        .expect("The contact pair should exist.");
    assert_eq!(
        contact_pair.manifolds().len(),
        1,
        "There should be a contact manifold."
    );

    let collider_1_position = collider_set.get(collider_1_handle).unwrap().pos;
    let collider_2_position = collider_set.get(collider_2_handle).unwrap().pos;
    assert!((collider_1_position.translation - collider_2_position.translation).length() < 0.5f32);

    /* Parent collider 2 to body 1. */
    collider_set.set_parent(collider_2_handle, Some(body_1_handle), &mut rigid_body_set);
    physics_pipeline.step(
        gravity,
        &integration_parameters,
        &mut island_manager,
        &mut broad_phase,
        &mut narrow_phase,
        &mut rigid_body_set,
        &mut collider_set,
        &mut impulse_joint_set,
        &mut multibody_joint_set,
        &mut soft_body_set,
        &mut ccd_solver,
        &physics_hooks,
        &event_handler,
    );

    let contact_pair = narrow_phase
        .contact_pair(collider_1_handle, collider_2_handle)
        .expect("The contact pair should no longer exist.");
    assert_eq!(
        contact_pair.manifolds().len(),
        0,
        "Colliders with same parent should not be in contact together."
    );

    /* Parent collider 2 back to body 1. */
    collider_set.set_parent(collider_2_handle, Some(body_2_handle), &mut rigid_body_set);
    physics_pipeline.step(
        gravity,
        &integration_parameters,
        &mut island_manager,
        &mut broad_phase,
        &mut narrow_phase,
        &mut rigid_body_set,
        &mut collider_set,
        &mut impulse_joint_set,
        &mut multibody_joint_set,
        &mut soft_body_set,
        &mut ccd_solver,
        &physics_hooks,
        &event_handler,
    );

    let contact_pair = narrow_phase
        .contact_pair(collider_1_handle, collider_2_handle)
        .expect("The contact pair should exist.");
    assert_eq!(
        contact_pair.manifolds().len(),
        1,
        "There should be a contact manifold."
    );
}

/// Removing a body gives back the solver colors its contact pairs held, so the
/// slot it leaves comes to the next body with no colors taken.
#[test]
pub fn removing_a_body_releases_the_solver_colors_of_its_pairs() {
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut islands = IslandManager::new();
    let mut broad_phase = DefaultBroadPhase::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut ccd = CCDSolver::new();
    let mut pipeline = PhysicsPipeline::new();
    let params = IntegrationParameters::default();

    let stack: Vec<RigidBodyHandle> = (0..3)
        .map(|k| {
            let h = bodies.insert(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(0.0, 0.5 + 0.99 * k as f32, 0.0))
                    .build(),
            );
            colliders.insert_with_parent(ColliderBuilder::cuboid(0.5, 0.5, 0.5).build(), h, &mut bodies);
            h
        })
        .collect();
    colliders.insert(ColliderBuilder::cuboid(5.0, 0.1, 5.0).translation(Vector::new(0.0, -0.1, 0.0)).build());
    for _ in 0..5 {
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
    let masks = |np: &NarrowPhase| np.body_solver_color_masks().to_vec();
    assert!(
        stack.iter().all(|h| masks(&narrow_phase).get(h.into_raw_parts().0 as usize).is_some_and(|m| *m != 0)),
        "the stacked boxes hold solver colors while they touch"
    );
    for h in &stack {
        bodies.remove(*h, &mut islands, &mut colliders, &mut impulse_joints, &mut multibody_joints, &mut soft_bodies, true);
    }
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
    assert!(
        masks(&narrow_phase).iter().all(|m| *m == 0),
        "no slot holds a color once the bodies are gone: {:?}",
        masks(&narrow_phase)
    );
}

/// The contact update shares its pairs out between the stepping thread and the
/// pool workers free to take them, so a worker held by other work holds no step
/// up. One worker of a pool of four is held in a job that lets go only once the
/// step has returned (or after ten seconds); a step over a pile of boxes whose
/// narrow phase has more pairs to update than one block returns well within it.
#[test]
#[cfg(all(feature = "dim3", feature = "parallel", not(feature = "unsync-callbacks")))]
fn contact_update_waits_on_no_worker_held_by_other_work() {
    use crate::pipeline::PhysicsWorld;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let mut world = PhysicsWorld::new();
    world.configure_thread_pool(4).unwrap();
    let _ = world.insert(
        RigidBodyBuilder::fixed().translation(Vector::new(0.0, -0.5, 0.0)),
        ColliderBuilder::cuboid(50.0, 0.5, 50.0),
    );
    for y in 0..2 {
        for x in 0..8 {
            for z in 0..8 {
                let _ = world.insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(
                            x as f32 * 1.05 - 4.0,
                            0.55 + y as f32 * 1.05,
                            z as f32 * 1.05 - 4.0,
                        ))
                        .can_sleep(false),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                );
            }
        }
    }
    for _ in 0..30 {
        world.step();
    }

    let pool = world.thread_pool().unwrap();
    let hold = Duration::from_secs(10);
    let holding = Arc::new(AtomicBool::new(true));
    let started = Arc::new(AtomicBool::new(false));
    {
        let holding = Arc::clone(&holding);
        let started = Arc::clone(&started);
        pool.spawn(move || {
            started.store(true, Ordering::Release);
            let since = Instant::now();
            while holding.load(Ordering::Acquire) && since.elapsed() < hold {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
    }
    let waited = Instant::now();
    while !started.load(Ordering::Acquire) {
        assert!(waited.elapsed() < hold, "no worker took the holding job");
        std::thread::sleep(Duration::from_millis(1));
    }

    let since = Instant::now();
    world.step();
    let took = since.elapsed();
    holding.store(false, Ordering::Release);

    let pairs = world.narrow_phase.contact_pairs().count();
    assert!(pairs > 64, "the pile updates more pairs than one block, read {pairs}");
    assert!(
        took < Duration::from_secs(2),
        "the step took {took:?} with one of its four workers held by another job"
    );
}

/// A V-shaped trough of triangles along x (two planes meeting at y = 0), subdivided so a
/// body resting in it touches one triangle of each slope: two manifolds per pair, on two
/// contact planes (two clusters when contact clustering applies).
#[cfg(feature = "dim3")]
fn trough_trimesh() -> (Vec<Vector>, Vec<[u32; 3]>) {
    let xs = [-2.0, -1.5, -0.5, 0.5, 1.5, 2.0];
    let zs = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let mut vertices = Vec::new();
    for x in xs {
        for z in zs {
            vertices.push(Vector::new(x, f32::abs(z), z));
        }
    }
    let row = zs.len() as u32;
    let mut indices = Vec::new();
    for i in 0..xs.len() as u32 - 1 {
        for j in 0..row - 1 {
            let a = i * row + j;
            let b = a + row;
            indices.push([a, a + 1, b]);
            indices.push([b, a + 1, b + 1]);
        }
    }
    (vertices, indices)
}

/// Every contact reference the persistent solver graph holds names a manifold its pair
/// holds now, and names it once.
#[cfg(feature = "dim3")]
fn assert_solver_graph_refs_resolve(narrow_phase: &NarrowPhase, when: &str) {
    let edges = &narrow_phase.contact_graph.graph.edges;
    let graph = narrow_phase.solver_graph();
    let refs: Vec<_> = graph
        .buckets()
        .flat_map(|(_, refs)| refs.iter())
        .chain(graph.generic().iter())
        .collect();
    let mut named: Vec<(u32, u32)> = refs.iter().map(|r| (r.edge, r.manifold)).collect();
    named.sort_unstable();
    let count = named.len();
    named.dedup();
    assert_eq!(
        named.len(),
        count,
        "{when}: the solver graph names a manifold more than once"
    );
    for r in refs {
        let edge = edges.get(r.edge as usize).unwrap_or_else(|| {
            panic!(
                "{when}: the solver graph names edge {} of {}",
                r.edge,
                edges.len()
            )
        });
        let held = edge.weight.solver_manifolds().len();
        assert!(
            (r.manifold as usize) < held,
            "{when}: the solver graph names manifold {} of a pair holding {held}",
            r.manifold
        );
    }
}

/// A collider whose triangle mesh gives way to a convex shape while bodies rest on it (a
/// carved static mesh made a dynamic body's hull) leaves its pairs one manifold each, made
/// from the new shape, and the solver graph naming each of them once: the pairs' manifold
/// lists shrink from one per touched triangle (or contact plane) to one, and the solver
/// resolves every reference it is handed while the bodies then leave the cuboid, one is
/// removed and another lands. Covered with and without contact clustering, with the shape
/// change alone and with the body made dynamic in the same step.
#[test]
#[cfg(feature = "dim3")]
pub fn a_mesh_collider_made_convex_under_resting_bodies_leaves_no_stale_solver_contact() {
    use crate::dynamics::RigidBodyType;
    use crate::geometry::SharedShape;

    for clustering in [true, false] {
        for made_dynamic in [false, true] {
            let when = format!("clustering {clustering}, made dynamic {made_dynamic}");
            let mut bodies = RigidBodySet::new();
            let mut colliders = ColliderSet::new();
            let mut islands = IslandManager::new();
            let mut broad_phase = DefaultBroadPhase::new();
            let mut narrow_phase = NarrowPhase::new();
            let mut impulse_joints = ImpulseJointSet::new();
            let mut multibody_joints = MultibodyJointSet::new();
            let mut soft_bodies = SoftBodySet::new();
            let mut ccd = CCDSolver::new();
            let mut pipeline = PhysicsPipeline::new();
            let mut params = IntegrationParameters::default();
            params.contact_clustering = clustering;

            // The ground the beam falls onto once it is made dynamic.
            colliders.insert(
                ColliderBuilder::cuboid(10.0, 0.1, 10.0)
                    .translation(Vector::new(0.0, -1.6, 0.0))
                    .build(),
            );
            let beam = bodies.insert(RigidBodyBuilder::fixed().build());
            let (vertices, indices) = trough_trimesh();
            let beam_collider = colliders.insert_with_parent(
                ColliderBuilder::trimesh(vertices, indices).unwrap().build(),
                beam,
                &mut bodies,
            );
            let mut balls = Vec::new();
            for x in [-1.0, 1.0] {
                let ball = bodies.insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(x, 0.44, 0.0))
                        .build(),
                );
                colliders.insert_with_parent(ColliderBuilder::ball(0.3).build(), ball, &mut bodies);
                balls.push(ball);
            }
            let player = bodies.insert(
                RigidBodyBuilder::dynamic()
                    .translation(Vector::new(0.0, 0.66, 0.0))
                    .lock_rotations()
                    .build(),
            );
            colliders.insert_with_parent(
                ColliderBuilder::capsule_y(0.3, 0.3).build(),
                player,
                &mut bodies,
            );

            macro_rules! step {
                () => {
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
                    )
                };
            }
            for _ in 0..20 {
                step!();
            }
            let most_manifolds = narrow_phase
                .contact_pairs_with(beam_collider)
                .map(|pair| pair.solver_manifolds().len())
                .max()
                .unwrap_or(0);
            assert!(
                most_manifolds >= 2,
                "{when}: a body resting in the trough touches both slopes ({most_manifolds} solver manifolds)"
            );

            colliders[beam_collider].set_shape(SharedShape::cuboid(2.0, 0.5, 1.0));
            if made_dynamic {
                bodies[beam].set_body_type(RigidBodyType::Dynamic, true);
            }
            for frame in 0..60 {
                if frame == 2 {
                    // The bodies leave the cuboid's top: the pairs' contacts end in a step that
                    // keeps the awake set, so the graph is reconciled pair by pair.
                    for b in balls.iter().chain([&player]) {
                        bodies[*b].set_linvel(Vector::new(0.0, 3.0, 0.0), true);
                    }
                }
                if frame == 5 {
                    // A piece falls away and another lands: the pairs' edges are removed
                    // and reused.
                    bodies.remove(
                        balls[0],
                        &mut islands,
                        &mut colliders,
                        &mut impulse_joints,
                        &mut multibody_joints,
                        &mut soft_bodies,
                        true,
                    );
                    let crate_body = bodies.insert(
                        RigidBodyBuilder::dynamic()
                            .translation(Vector::new(-1.5, 0.75, 0.5))
                            .build(),
                    );
                    colliders.insert_with_parent(
                        ColliderBuilder::cuboid(0.25, 0.25, 0.25).build(),
                        crate_body,
                        &mut bodies,
                    );
                }
                step!();
                let when = format!("{when}, step {frame}");
                assert_solver_graph_refs_resolve(&narrow_phase, &when);
                for pair in narrow_phase.contact_pairs_with(beam_collider) {
                    let held = pair.rigid().map_or(0, |r| r.manifolds.len());
                    assert!(
                        held <= 1,
                        "{when}: a pair of the cuboid holds {held} manifolds, the trough's triangles' among them"
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(feature = "dim3")]
pub fn ball_rolling_on_voxels_keeps_solver_graph_exact() {
    use crate::math::IVector;

    for clustering in [true, false] {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut islands = IslandManager::new();
        let mut broad_phase = DefaultBroadPhase::new();
        let mut narrow_phase = NarrowPhase::new();
        let mut impulse_joints = ImpulseJointSet::new();
        let mut multibody_joints = MultibodyJointSet::new();
        let mut soft_bodies = SoftBodySet::new();
        let mut ccd = CCDSolver::new();
        let mut pipeline = PhysicsPipeline::new();
        let mut params = IntegrationParameters::default();
        params.contact_clustering = clustering;

        let mut cells = Vec::new();
        for x in -10..10 {
            for z in -10..10 {
                cells.push(IVector::new(x, 0, z));
            }
        }
        colliders.insert(ColliderBuilder::voxels(Vector::splat(1.0), &cells).build());
        let ball = bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.3, 1.5, 0.2))
                .linvel(Vector::new(2.0, 0.0, 1.0))
                .build(),
        );
        colliders.insert_with_parent(ColliderBuilder::ball(0.5).build(), ball, &mut bodies);

        for frame in 0..240 {
            if frame == 120 {
                bodies[ball].set_linvel(Vector::new(0.0, 4.0, 0.0), true);
            }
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
            // Per-step checks: every reference the solver graph holds names a manifold
            // its pair holds, once.
            let edges = &narrow_phase.contact_graph.graph.edges;
            let graph = narrow_phase.solver_graph();
            let mut named: Vec<(u32, u32)> = graph
                .buckets()
                .flat_map(|(_, refs)| refs.iter())
                .chain(graph.generic().iter())
                .map(|r| (r.edge, r.manifold))
                .collect();
            for &(e, m) in &named {
                let held = edges[e as usize].weight.solver_manifolds().len();
                assert!(
                    (m as usize) < held,
                    "clustering {clustering}, frame {frame}: manifold {m} of {held}"
                );
            }
            named.sort_unstable();
            let count = named.len();
            named.dedup();
            assert_eq!(
                named.len(),
                count,
                "clustering {clustering}, frame {frame}: a manifold named twice"
            );
        }
    }
}

/// Voxels taken out of a floor by `Collider::edit_shape_in` let the box over them fall at the next
/// step, while a box asleep elsewhere on the floor sleeps on and one sliding over it keeps what
/// its contacts have accumulated.
#[test]
#[cfg(feature = "dim3")]
pub fn a_region_edited_in_a_voxels_floor_changes_the_contacts_that_reach_it_alone() {
    use crate::math::{IVector, Real};
    use crate::parry::bounding_volume::{Aabb, BoundingVolume};

    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut islands = IslandManager::new();
    let mut broad_phase = DefaultBroadPhase::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut ccd = CCDSolver::new();
    let mut pipeline = PhysicsPipeline::new();
    let params = IntegrationParameters::default();

    let cells: Vec<IVector> = (0..32 * 32)
        .map(|i| IVector::new(i % 32, 0, i / 32))
        .collect();
    let floor = colliders.insert(ColliderBuilder::voxels(Vector::splat(1.0), &cells).build());
    let mut add_box = |x: Real, z: Real, colliders: &mut ColliderSet| {
        let body = bodies.insert(
            RigidBodyBuilder::dynamic().translation(Vector::new(x, 1.4, z)),
        );
        let collider = ColliderBuilder::cuboid(0.4, 0.4, 0.4).friction(0.2);
        let collider = colliders.insert_with_parent(collider, body, &mut bodies);
        (body, collider)
    };
    let (over, _) = add_box(4.5, 4.5, &mut colliders);
    let (asleep, _) = add_box(20.5, 20.5, &mut colliders);
    let (sliding, sliding_collider) = add_box(4.5, 20.5, &mut colliders);

    for step in 0..400 {
        if step == 300 {
            assert!(bodies[over].is_sleeping() && bodies[asleep].is_sleeping());
            bodies[sliding].set_linvel(Vector::new(3.0, 0.0, 0.0), true);
        }
        let edited = step == 310;
        if edited {
            let (mins, maxs) = (Vector::new(4.0, 0.0, 4.0), Vector::new(5.0, 1.0, 5.0));
            let region = Aabb::new(mins, maxs).loosened(1.0);
            colliders[floor].edit_shape_in(region, |shape| {
                let voxels = shape.as_voxels_mut().unwrap();
                let _ = voxels.set_voxel(IVector::new(4, 0, 4), false);
            });
            islands.wake_up(&mut bodies, over, true);
        }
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
        if edited {
            assert!(bodies[over].linvel().y < -0.1, "{}", bodies[over].linvel());
        }
        if step >= 300 {
            assert!(bodies[asleep].is_sleeping(), "step {step}");
        }
        if step >= 310 {
            assert!(bodies[sliding].linvel().y.abs() < 1.0e-3, "step {step}");
            let pair = narrow_phase.contact_pair(floor, sliding_collider).unwrap();
            let pressed: Real = pair
                .solver_manifolds()
                .iter()
                .flat_map(|m| m.points.iter())
                .map(|p| p.data.impulse)
                .sum();
            assert!(pressed > 0.0, "step {step}");
        }
    }
    assert!(bodies[over].translation().y < 0.0);
}
