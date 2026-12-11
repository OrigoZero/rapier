//! Pipeline stepping regression tests.

use crate::dynamics::{
    CCDSolver, ImpulseJointSet, IntegrationParameters, IslandManager, RigidBodyBuilder,
    RigidBodySet,
};
use crate::geometry::{BroadPhaseBvh, ColliderBuilder, ColliderSet, NarrowPhase};
#[cfg(feature = "dim2")]
use crate::math::Rotation;
use crate::math::Vector;
use crate::pipeline::PhysicsPipeline;
use crate::prelude::{MultibodyJointSet, RevoluteJointBuilder, RigidBodyType, SoftBodySet};

#[test]
fn kinematic_and_fixed_contact_crash() {
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut bodies = RigidBodySet::new();
    let mut islands = IslandManager::new();

    let rb = RigidBodyBuilder::fixed().build();
    let h1 = bodies.insert(rb.clone());
    let co = ColliderBuilder::ball(10.0).build();
    colliders.insert_with_parent(co.clone(), h1, &mut bodies);

    // The same but with a kinematic body.
    let rb = RigidBodyBuilder::kinematic_position_based().build();
    let h2 = bodies.insert(rb.clone());
    colliders.insert_with_parent(co, h2, &mut bodies);

    pipeline.step(
        Vector::ZERO,
        &IntegrationParameters::default(),
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );
}

#[test]
fn rigid_body_removal_before_step() {
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut islands = IslandManager::new();

    let mut bodies = RigidBodySet::new();

    // Check that removing the body right after inserting it works.
    // We add two dynamic bodies, one kinematic body and one fixed body before removing
    // them. This include a non-regression test where deleting a kinematic body crashes.
    let rb = RigidBodyBuilder::dynamic().build();
    let h1 = bodies.insert(rb.clone());
    let h2 = bodies.insert(rb.clone());

    // The same but with a kinematic body.
    let rb = RigidBodyBuilder::kinematic_position_based().build();
    let h3 = bodies.insert(rb.clone());

    // The same but with a fixed body.
    let rb = RigidBodyBuilder::fixed().build();
    let h4 = bodies.insert(rb.clone());

    let to_delete = [h1, h2, h3, h4];
    for h in &to_delete {
        bodies.remove(
            *h,
            &mut islands,
            &mut colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut soft_bodies,
            true,
        );
    }

    pipeline.step(
        Vector::ZERO,
        &IntegrationParameters::default(),
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );
}

#[cfg(feature = "serde-serialize")]
#[test]
fn rigid_body_removal_snapshot_handle_determinism() {
    let mut colliders = ColliderSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut islands = IslandManager::new();

    let mut bodies = RigidBodySet::new();
    let rb = RigidBodyBuilder::dynamic().build();
    let h1 = bodies.insert(rb.clone());
    let h2 = bodies.insert(rb.clone());
    let h3 = bodies.insert(rb.clone());

    bodies.remove(
        h1,
        &mut islands,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        true,
    );
    bodies.remove(
        h3,
        &mut islands,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        true,
    );
    bodies.remove(
        h2,
        &mut islands,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        true,
    );

    let ser_bodies = bincode::serialize(&bodies).unwrap();
    let mut bodies2: RigidBodySet = bincode::deserialize(&ser_bodies).unwrap();

    let h1a = bodies.insert(rb.clone());
    let h2a = bodies.insert(rb.clone());
    let h3a = bodies.insert(rb.clone());

    let h1b = bodies2.insert(rb.clone());
    let h2b = bodies2.insert(rb.clone());
    let h3b = bodies2.insert(rb.clone());

    assert_eq!(h1a, h1b);
    assert_eq!(h2a, h2b);
    assert_eq!(h3a, h3b);
}

// Regression test for https://github.com/dimforge/rapier/issues/754 —
// CCD must consult `filter_contact_pair` just like the narrow phase, so
// pairs the user filtered out don't clamp a fast CCD body's motion.
#[test]
#[cfg(feature = "dim3")]
fn ccd_respects_filter_contact_pair_hook() {
    use crate::pipeline::{ActiveHooks, PairFilterContext, PhysicsHooks};
    use crate::prelude::{ColliderHandle, SolverFlags};
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct RejectAllHooks {
        calls: AtomicUsize,
    }
    impl PhysicsHooks for RejectAllHooks {
        fn filter_contact_pair(&self, _: &PairFilterContext) -> Option<SolverFlags> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            None // reject every pair
        }
    }

    let mut pipeline = PhysicsPipeline::new();
    let integration_parameters = IntegrationParameters::default();
    let mut broad_phase = BroadPhaseBvh::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut ccd = CCDSolver::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut islands = IslandManager::new();
    let hooks = RejectAllHooks {
        calls: AtomicUsize::new(0),
    };
    let event_handler = ();

    // Body A: fast-moving, CCD-enabled.
    let body_a = RigidBodyBuilder::dynamic()
        .translation(Vector::new(-5.0, 0.0, 0.0))
        .linvel(Vector::new(200.0, 0.0, 0.0))
        .ccd_enabled(true)
        .build();
    let a_handle = bodies.insert(body_a);
    let _: ColliderHandle = colliders.insert_with_parent(
        ColliderBuilder::ball(0.5)
            .active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS)
            .build(),
        a_handle,
        &mut bodies,
    );

    // Body B: the stationary target, *fixed* — must not be a bullet: the target
    // tiering (`tier_allows`) never sweeps bullet-vs-bullet, so that pair would never
    // reach CCD and the test would pass vacuously, asserting nothing about the hook.
    let body_b = RigidBodyBuilder::fixed().build();
    let b_handle = bodies.insert(body_b);
    let _: ColliderHandle = colliders.insert_with_parent(
        ColliderBuilder::ball(0.5)
            .active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS)
            .build(),
        b_handle,
        &mut bodies,
    );

    for _ in 0..5 {
        pipeline.step(
            Vector::ZERO,
            &integration_parameters,
            &mut islands,
            &mut broad_phase,
            &mut narrow_phase,
            &mut bodies,
            &mut colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut soft_bodies,
            &mut ccd,
            &hooks,
            &event_handler,
        );
    }

    // Hook must be called at least once (from CCD, since they never
    // reach narrow-phase contact in a single step at 200 m/s × 1/60s).
    assert!(
        hooks.calls.load(Ordering::Relaxed) > 0,
        "filter_contact_pair was never called",
    );

    // Without the fix: CCD clamps A's motion at the predicted impact
    // with B (hook ignored). A stalls near B.
    // With the fix: A flies straight through at 200 m/s for 5 steps of
    // dt=1/60s ≈ 16.67 units, so it ends near +11.67.
    let a_pos = bodies[a_handle].translation().x;
    assert!(
        a_pos > 10.0,
        "body A should have passed through filtered body B, but x={a_pos}",
    );
}

#[test]
fn collider_removal_before_step() {
    let mut pipeline = PhysicsPipeline::new();
    let gravity = Vector::Y * -9.81;
    let integration_parameters = IntegrationParameters::default();
    let mut broad_phase = BroadPhaseBvh::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut ccd = CCDSolver::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut islands = IslandManager::new();
    let physics_hooks = ();
    let event_handler = ();

    let body = RigidBodyBuilder::dynamic().build();
    let b_handle = bodies.insert(body);
    let collider = ColliderBuilder::ball(1.0).build();
    let c_handle = colliders.insert_with_parent(collider, b_handle, &mut bodies);
    colliders.remove(c_handle, &mut islands, &mut bodies, &mut soft_bodies, true);
    bodies.remove(
        b_handle,
        &mut islands,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        true,
    );

    for _ in 0..10 {
        pipeline.step(
            gravity,
            &integration_parameters,
            &mut islands,
            &mut broad_phase,
            &mut narrow_phase,
            &mut bodies,
            &mut colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut soft_bodies,
            &mut ccd,
            &physics_hooks,
            &event_handler,
        );
    }
}

#[test]
fn rigid_body_type_changed_dynamic_is_in_active_set() {
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut islands = IslandManager::new();

    let mut bodies = RigidBodySet::new();

    // Initialize body as kinematic with mass
    let rb = RigidBodyBuilder::kinematic_position_based()
        .additional_mass(1.0)
        .build();
    let h = bodies.insert(rb.clone());

    // Step once
    let gravity = Vector::Y * -9.81;
    pipeline.step(
        gravity,
        &IntegrationParameters::default(),
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );

    // Switch body type to Dynamic
    bodies
        .get_mut(h)
        .unwrap()
        .set_body_type(RigidBodyType::Dynamic, true);

    // Step again
    pipeline.step(
        gravity,
        &IntegrationParameters::default(),
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );

    let body = bodies.get(h).unwrap();
    let h_y = body.pos.position.translation.y;

    // Expect gravity to be applied on second step after switching to Dynamic
    assert!(h_y < 0.0);

    // Expect body to now be awake (not sleeping)
    assert!(!body.is_sleeping());
}

/// Every body of every active-set chunk names the chunk and slot it sits in.
fn assert_active_chunks_consistent(islands: &IslandManager, bodies: &RigidBodySet) {
    for (island_id, island) in islands.islands.iter() {
        for (slot, handle) in island.bodies().iter().enumerate() {
            let rb = &bodies[*handle];
            assert!(!rb.is_fixed(), "a fixed body sits in active-set chunk {island_id}");
            assert_eq!(rb.ids.active_island_id as usize, island_id);
            assert_eq!(rb.ids.active_set_id as usize, slot);
        }
    }
}

#[test]
fn rigid_body_turned_fixed_leaves_the_active_set() {
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut islands = IslandManager::new();
    let mut bodies = RigidBodySet::new();
    let gravity = Vector::Y * -9.81;

    let mut step = |islands: &mut IslandManager, bodies: &mut RigidBodySet| {
        pipeline.step(
            gravity,
            &IntegrationParameters::default(),
            islands,
            &mut bf,
            &mut nf,
            bodies,
            &mut colliders,
            &mut impulse_joints,
            &mut multibody_joints,
            &mut soft_bodies,
            &mut CCDSolver::new(),
            &(),
            &(),
        );
    };

    // Three awake falling bodies, and one inserted asleep in a chunk of its own.
    let awake: crate::alloc_prelude::Vec<_> = (0..3)
        .map(|_| bodies.insert(RigidBodyBuilder::dynamic().additional_mass(1.0).build()))
        .collect();
    let asleep = bodies.insert(
        RigidBodyBuilder::dynamic()
            .additional_mass(1.0)
            .sleeping(true)
            .build(),
    );
    step(&mut islands, &mut bodies);
    assert_eq!(islands.num_active_bodies(), 3);
    let chunks_before = islands.islands.len();
    assert_active_chunks_consistent(&islands, &bodies);

    // The middle awake body and the sleeping one are turned fixed.
    bodies
        .get_mut(awake[1])
        .unwrap()
        .set_body_type(RigidBodyType::Fixed, true);
    bodies
        .get_mut(asleep)
        .unwrap()
        .set_body_type(RigidBodyType::Fixed, true);
    step(&mut islands, &mut bodies);

    assert_eq!(islands.num_active_bodies(), 2);
    assert!(islands.active_bodies().all(|h| h != awake[1]));
    // The sleeping chunk the fixed body was alone in is gone.
    assert_eq!(islands.islands.len(), chunks_before - 1);
    assert_active_chunks_consistent(&islands, &bodies);

    // The fixed body stays where it was turned fixed, step after step.
    let held = bodies[awake[1]].translation();
    for _ in 0..10 {
        step(&mut islands, &mut bodies);
    }
    assert_eq!(bodies[awake[1]].translation(), held);
    assert_eq!(islands.num_active_bodies(), 2);

    // Turned dynamic again, it rejoins the active set and falls.
    bodies
        .get_mut(awake[1])
        .unwrap()
        .set_body_type(RigidBodyType::Dynamic, true);
    step(&mut islands, &mut bodies);
    assert_eq!(islands.num_active_bodies(), 3);
    assert!(islands.active_bodies().any(|h| h == awake[1]));
    assert!(bodies[awake[1]].translation().y < held.y);
    assert_active_chunks_consistent(&islands, &bodies);

    // Every awake body turned fixed leaves no awake island behind.
    for h in &awake {
        bodies
            .get_mut(*h)
            .unwrap()
            .set_body_type(RigidBodyType::Fixed, true);
    }
    step(&mut islands, &mut bodies);
    assert_eq!(islands.num_active_bodies(), 0);
    assert!(islands.awake_island.is_none());
    assert_active_chunks_consistent(&islands, &bodies);
}

#[test]
fn joint_step_delta_time_0() {
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut islands = IslandManager::new();

    let mut bodies = RigidBodySet::new();

    // Initialize bodies
    let rb = RigidBodyBuilder::fixed().additional_mass(1.0).build();
    let h = bodies.insert(rb.clone());
    let rb_dynamic = RigidBodyBuilder::dynamic().additional_mass(1.0).build();
    let h_dynamic = bodies.insert(rb_dynamic.clone());

    // Add joint
    #[cfg(feature = "dim2")]
    let joint = RevoluteJointBuilder::new()
        .local_anchor1(Vector::new(0.0, 1.0))
        .local_anchor2(Vector::new(0.0, -3.0));
    #[cfg(feature = "dim3")]
    let joint = RevoluteJointBuilder::new(Vector::Z)
        .local_anchor1(Vector::new(0.0, 1.0, 0.0))
        .local_anchor2(Vector::new(0.0, -3.0, 0.0));
    impulse_joints.insert(h, h_dynamic, joint, true);

    let parameters = IntegrationParameters {
        dt: 0.0,
        ..Default::default()
    };
    // Step once
    let gravity = Vector::Y * -9.81;
    pipeline.step(
        gravity,
        &parameters,
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );
    let translation = bodies[h_dynamic].translation();
    let rotation = bodies[h_dynamic].rotation();
    assert!(translation.x.is_finite());
    assert!(translation.y.is_finite());
    #[cfg(feature = "dim2")]
    {
        assert!(rotation.re.is_finite());
        assert!(rotation.im.is_finite());
    }
    #[cfg(feature = "dim3")]
    {
        assert!(translation.z.is_finite());
        assert!(rotation.x.is_finite());
        assert!(rotation.y.is_finite());
        assert!(rotation.z.is_finite());
        assert!(rotation.w.is_finite());
    }
}

#[test]
#[cfg(feature = "dim2")]
fn test_multi_sap_disable_body() {
    let mut rigid_body_set = RigidBodySet::new();
    let mut collider_set = ColliderSet::new();

    /* Create the ground. */
    let collider = ColliderBuilder::cuboid(100.0, 0.1);
    collider_set.insert(collider);

    /* Create the bouncing ball. */
    let rigid_body = RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 10.0));
    let collider = ColliderBuilder::ball(0.5).restitution(0.7);
    let ball_body_handle = rigid_body_set.insert(rigid_body);
    collider_set.insert_with_parent(collider, ball_body_handle, &mut rigid_body_set);

    /* Create other structures necessary for the simulation. */
    let gravity = Vector::new(0.0, -9.81);
    let integration_parameters = IntegrationParameters::default();
    let mut physics_pipeline = PhysicsPipeline::new();
    let mut island_manager = IslandManager::new();
    let mut broad_phase = BroadPhaseBvh::new();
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

    // Test RigidBodyChanges::POSITION and disable
    {
        let ball_body = &mut rigid_body_set[ball_body_handle];

        // Also, change the translation and rotation to different values
        ball_body.set_translation(Vector::new(1.0, 1.0), true);
        ball_body.set_rotation(Rotation::from_angle(1.0), true);
        ball_body.set_enabled(false);
    }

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

    // Test RigidBodyChanges::POSITION and enable
    {
        let ball_body = &mut rigid_body_set[ball_body_handle];

        // Also, change the translation and rotation to different values
        ball_body.set_translation(Vector::new(0.0, 0.0), true);
        ball_body.set_rotation(Rotation::from_angle(0.0), true);
        ball_body.set_enabled(true);
    }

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
}

#[test]
fn user_force_persists_across_steps() {
    // Regression test for issue #903: user-added forces are NOT cleared automatically.
    // They keep being applied at every physics step until `reset_forces()` is called.
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut islands = IslandManager::new();
    let mut bodies = RigidBodySet::new();
    let params = IntegrationParameters::default();

    let handle = bodies.insert(RigidBodyBuilder::dynamic().additional_mass(1.0));
    bodies[handle].add_force(Vector::X, true);

    // Step once and record the resulting velocity along X.
    pipeline.step(
        Vector::ZERO, // No gravity.
        &params,
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );
    let vel_after_1 = bodies[handle].linvel().x;

    // Step again *without* re-adding the force.
    pipeline.step(
        Vector::ZERO,
        &params,
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );
    let vel_after_2 = bodies[handle].linvel().x;

    // A constant force of 1N on a 1kg body increases the velocity by the same amount
    // every step. If the force had been cleared after the first step, `vel_after_2`
    // would equal `vel_after_1`.
    assert!(vel_after_1 > 0.0);
    assert!(
        (vel_after_2 - 2.0 * vel_after_1).abs() < 1.0e-5,
        "force should persist across steps: v1 = {vel_after_1}, v2 = {vel_after_2}"
    );
    // The force is still registered on the body.
    assert_eq!(bodies[handle].user_force(), Vector::X);

    // After `reset_forces`, stepping no longer accelerates the body.
    bodies[handle].reset_forces(true);
    pipeline.step(
        Vector::ZERO,
        &params,
        &mut islands,
        &mut bf,
        &mut nf,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut CCDSolver::new(),
        &(),
        &(),
    );
    let vel_after_reset = bodies[handle].linvel().x;
    assert!((vel_after_reset - vel_after_2).abs() < 1.0e-5);
}

/// Contact-force events must follow *runtime* `CONTACT_FORCE_EVENTS` flips on an
/// already-touching pair: no change flag or contact update fires, so this exercises
/// the user-modified-collider reconciliation path of the incremental force-event list.
#[test]
fn contact_force_events_follow_runtime_active_events_flips() {
    use crate::geometry::ContactPair;
    use crate::pipeline::{ActiveEvents, EventHandler, PhysicsWorld};
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct ForceEventCounter(AtomicUsize);
    impl EventHandler for ForceEventCounter {
        fn handle_collision_event(
            &self,
            _: &RigidBodySet,
            _: &ColliderSet,
            _: crate::geometry::CollisionEvent,
            _: Option<&ContactPair>,
        ) {
        }
        fn handle_contact_force_event(
            &self,
            _: crate::math::Real,
            _: &RigidBodySet,
            _: &ColliderSet,
            _: &ContactPair,
            _: crate::math::Real,
        ) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        fn handle_soft_body_tear_event(
            &self,
            _: &crate::dynamics::SoftBodySet,
            _: &crate::dynamics::SoftBodyTearEvent,
        ) {
        }
    }

    #[cfg(feature = "dim2")]
    fn vector_y(y: crate::math::Real) -> Vector {
        Vector::new(0.0, y)
    }
    #[cfg(feature = "dim3")]
    fn vector_y(y: crate::math::Real) -> Vector {
        Vector::new(0.0, y, 0.0)
    }

    let events = ForceEventCounter::default();
    let mut world = PhysicsWorld::new();

    let _ = world.insert(
        RigidBodyBuilder::fixed(),
        #[cfg(feature = "dim2")]
        ColliderBuilder::cuboid(2.0, 0.5),
        #[cfg(feature = "dim3")]
        ColliderBuilder::cuboid(2.0, 0.5, 2.0),
    );
    let (_, ball_collider) = world.insert(
        RigidBodyBuilder::dynamic()
            .translation(vector_y(1.05))
            .can_sleep(false),
        ColliderBuilder::ball(0.5),
    );

    // Settle into resting contact; no force events are enabled yet.
    for _ in 0..30 {
        world.step_with_events(&(), &events);
    }
    assert_eq!(events.0.load(Ordering::Relaxed), 0);

    // Enable force events at runtime on the already-touching pair: the
    // resting support force (~m*g > 0) must now fire an event every step.
    let co = world.colliders.get_mut(ball_collider).unwrap();
    co.set_active_events(ActiveEvents::CONTACT_FORCE_EVENTS);
    co.set_contact_force_event_threshold(0.0);
    for _ in 0..2 {
        world.step_with_events(&(), &events);
    }
    let after_enable = events.0.load(Ordering::Relaxed);
    assert!(
        after_enable >= 2,
        "no force events after runtime enable: {after_enable}"
    );

    // Disable again: no further events.
    world
        .colliders
        .get_mut(ball_collider)
        .unwrap()
        .set_active_events(ActiveEvents::empty());
    for _ in 0..2 {
        world.step_with_events(&(), &events);
    }
    assert_eq!(events.0.load(Ordering::Relaxed), after_enable);
}

/// Each contact's `tangent_impulse_world` is the friction impulse it put on the first
/// collider's body over the step: a box sliding along fixed ground loses exactly the
/// momentum along the ground its contacts' friction impulses add up to, under either
/// friction model.
#[test]
fn contact_friction_impulses_in_world_space_account_for_the_sliding_momentum() {
    #[cfg(feature = "dim3")]
    let models = [
        Some(crate::dynamics::FrictionModel::Simplified),
        Some(crate::dynamics::FrictionModel::Coulomb),
    ];
    #[cfg(feature = "dim2")]
    let models: [Option<()>; 1] = [None];
    for model in models {
        let (lost, friction) = slide_one_step(model);
        assert!(lost < -0.05, "{model:?}: the ground slowed the box: {lost}");
        assert!(
            (friction - lost).abs() < 1.0e-3 * lost.abs(),
            "{model:?}: the contacts' friction impulses ({friction}) are the momentum the box lost ({lost})"
        );
    }
}

/// A box resting on fixed ground set sliding along X for one step under `model` (the
/// default where it is none): the momentum along X it lost, and the X friction impulse its
/// contacts report on it.
#[cfg(feature = "dim3")]
fn slide_one_step(
    model: Option<crate::dynamics::FrictionModel>,
) -> (crate::math::Real, crate::math::Real) {
    let mut params = IntegrationParameters::default();
    if let Some(model) = model {
        params.friction_model = model;
    }
    slide_one_step_with(params)
}

/// The 2D solver has one friction model.
#[cfg(feature = "dim2")]
fn slide_one_step(_: Option<()>) -> (crate::math::Real, crate::math::Real) {
    slide_one_step_with(IntegrationParameters::default())
}

fn slide_one_step_with(params: IntegrationParameters) -> (crate::math::Real, crate::math::Real) {
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut pipeline = PhysicsPipeline::new();
    let mut bf = BroadPhaseBvh::new();
    let mut nf = NarrowPhase::new();
    let mut bodies = RigidBodySet::new();
    let mut islands = IslandManager::new();
    let mut ccd = CCDSolver::new();
    let gravity = Vector::Y * -9.81;

    let ground = bodies.insert(RigidBodyBuilder::fixed().translation(Vector::Y * -0.5));
    #[cfg(feature = "dim2")]
    let (floor, block) = (
        ColliderBuilder::cuboid(20.0, 0.5),
        ColliderBuilder::cuboid(0.5, 0.5),
    );
    #[cfg(feature = "dim3")]
    let (floor, block) = (
        ColliderBuilder::cuboid(20.0, 0.5, 20.0),
        ColliderBuilder::cuboid(0.5, 0.5, 0.5),
    );
    colliders.insert_with_parent(floor.friction(0.6), ground, &mut bodies);
    let body = bodies.insert(RigidBodyBuilder::dynamic().translation(Vector::Y * 0.5));
    let collider =
        colliders.insert_with_parent(block.friction(0.6).density(1.0), body, &mut bodies);

    let mut step =
        |bodies: &mut RigidBodySet, colliders: &mut ColliderSet, nf: &mut NarrowPhase| {
            pipeline.step(
                gravity,
                &params,
                &mut islands,
                &mut bf,
                nf,
                bodies,
                colliders,
                &mut impulse_joints,
                &mut multibody_joints,
                &mut soft_bodies,
                &mut ccd,
                &(),
                &(),
            );
        };
    for _ in 0..20 {
        step(&mut bodies, &mut colliders, &mut nf);
    }
    bodies[body].set_linvel(Vector::X * 4.0, true);
    let before = bodies[body].linvel().x;
    step(&mut bodies, &mut colliders, &mut nf);
    let lost = bodies[body].mass() * (bodies[body].linvel().x - before);

    let mut friction = 0.0;
    for pair in nf.contact_pairs_with(collider) {
        let sign = if pair.collider1 == collider {
            1.0
        } else {
            -1.0
        };
        for manifold in pair.solver_manifolds() {
            for contact in manifold.data.solver_contacts.iter() {
                let point = &manifold.points[contact.contact_indices()[0] as usize];
                friction += sign * point.data.tangent_impulse_world.x;
            }
        }
    }
    (lost, friction)
}

/// A fast kinematic body sliding over a row of fixed boxes with no dynamic body anywhere near
/// sweeps its collider every step and walks none of the fixed boxes' broad-phase leaves, and no
/// continuous pass rebuilds the fixed-target list for it: only a dynamic body can be struck. A
/// dynamic ball put in its path is walked to and struck as before.
#[cfg(feature = "dim3")]
#[test]
fn kinematic_sweeps_walk_no_fixed_geometry_when_no_dynamic_body_is_in_reach() {
    struct World {
        colliders: ColliderSet,
        impulse_joints: ImpulseJointSet,
        multibody_joints: MultibodyJointSet,
        soft_bodies: SoftBodySet,
        pipeline: PhysicsPipeline,
        bf: BroadPhaseBvh,
        nf: NarrowPhase,
        bodies: RigidBodySet,
        islands: IslandManager,
        ccd: CCDSolver,
    }
    impl World {
        fn step(&mut self) {
            self.pipeline.step(
                Vector::ZERO,
                &IntegrationParameters::default(),
                &mut self.islands,
                &mut self.bf,
                &mut self.nf,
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
    let mut w = World {
        colliders: ColliderSet::new(),
        impulse_joints: ImpulseJointSet::new(),
        multibody_joints: MultibodyJointSet::new(),
        soft_bodies: SoftBodySet::new(),
        pipeline: PhysicsPipeline::new(),
        bf: BroadPhaseBvh::new(),
        nf: NarrowPhase::new(),
        bodies: RigidBodySet::new(),
        islands: IslandManager::new(),
        ccd: CCDSolver::new(),
    };

    for i in 0..200 {
        let rb = w.bodies.insert(
            RigidBodyBuilder::fixed()
                .translation(Vector::new(i as f32, 0.0, 0.0))
                .build(),
        );
        w.colliders.insert_with_parent(
            ColliderBuilder::cuboid(0.5, 0.5, 0.5).build(),
            rb,
            &mut w.bodies,
        );
    }
    let train = w.bodies.insert(
        RigidBodyBuilder::kinematic_position_based()
            .translation(Vector::new(0.0, 1.0, 0.0))
            .build(),
    );
    w.colliders.insert_with_parent(
        ColliderBuilder::cuboid(4.0, 0.5, 0.5).build(),
        train,
        &mut w.bodies,
    );

    let mut x = 0.0;
    let run = |w: &mut World, x: &mut f32, steps: usize| {
        let mut work = (0, 0, 0);
        for _ in 0..steps {
            *x += 0.5;
            w.bodies[train].set_next_kinematic_translation(Vector::new(*x, 1.0, 0.0));
            w.step();
            let c = w.pipeline.counters.ccd;
            work.0 += c.kinematic_colliders_swept;
            work.1 += c.kinematic_leaves_visited;
            work.2 += c.fixed_target_scans;
        }
        work
    };
    // No dynamic body in the world: nothing to sweep for.
    assert_eq!(run(&mut w, &mut x, 20), (0, 0, 0));

    // A dynamic ball far above the row, out of the train's reach: the train's collider is swept
    // every step and walks no leaf.
    let far = w.bodies.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(0.0, 50.0, 0.0))
            .build(),
    );
    w.colliders
        .insert_with_parent(ColliderBuilder::ball(0.25).build(), far, &mut w.bodies);
    let (swept, walked, scanned) = run(&mut w, &mut x, 20);
    assert!(swept >= 19, "the train's collider was swept {swept} times over 20 steps");
    assert_eq!((walked, scanned), (0, 0), "out of every dynamic body's reach the sweeps walked {walked} leaves and scanned {scanned} colliders");

    // A ball ahead of the train, in its path.
    let ball = w.bodies.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(x + 6.0, 1.0, 0.0))
            .build(),
    );
    w.colliders
        .insert_with_parent(ColliderBuilder::ball(0.25).build(), ball, &mut w.bodies);
    let (_, walked, _) = run(&mut w, &mut x, 10);
    assert!(walked > 0, "the sweeps never walked to the ball in the train's path");
    assert!(
        w.bodies[ball].linvel().x > 1.0,
        "the train left the ball moving at {:?}",
        w.bodies[ball].linvel()
    );
}

/// The broad phase's deferred tree optimization is run by a free worker of the pool
/// or, when none has started it by the time the step needs the tree again, by the
/// step itself, so a step whose other workers are all held by other work goes on.
/// Every worker of a pool of four but the one the step runs on is held in a job that
/// lets go only once the steps have returned (or after ten seconds); boxes flying
/// sideways move every leaf of the tree each step, so each step defers an
/// optimization, and three steps return well within the hold.
#[test]
#[cfg(all(feature = "dim3", feature = "parallel", not(feature = "unsync-callbacks")))]
fn deferred_tree_optimization_waits_on_no_worker_held_by_other_work() {
    use crate::pipeline::PhysicsWorld;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let mut world = PhysicsWorld::new();
    world.configure_thread_pool(4).unwrap();
    for y in 0..2 {
        for x in 0..8 {
            for z in 0..8 {
                let _ = world.insert(
                    RigidBodyBuilder::dynamic()
                        .translation(Vector::new(
                            x as f32 * 1.05 - 4.0,
                            y as f32 * 1.05,
                            z as f32 * 1.05 - 4.0,
                        ))
                        .linvel(Vector::new(30.0, 0.0, 0.0))
                        .gravity_scale(0.0)
                        .can_sleep(false),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                );
            }
        }
    }
    for _ in 0..5 {
        world.step();
    }

    let pool = world.thread_pool().unwrap();
    let hold = Duration::from_secs(10);
    let holding = Arc::new(AtomicBool::new(true));
    let started = Arc::new(AtomicUsize::new(0));
    for _ in 0..3 {
        let holding = Arc::clone(&holding);
        let started = Arc::clone(&started);
        pool.spawn(move || {
            started.fetch_add(1, Ordering::AcqRel);
            let since = Instant::now();
            while holding.load(Ordering::Acquire) && since.elapsed() < hold {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
    }
    let waited = Instant::now();
    while started.load(Ordering::Acquire) < 3 {
        assert!(waited.elapsed() < hold, "three workers did not take the holding jobs");
        std::thread::sleep(Duration::from_millis(1));
    }

    let since = Instant::now();
    for _ in 0..3 {
        world.step();
    }
    let took = since.elapsed();
    holding.store(false, Ordering::Release);

    assert!(
        took < Duration::from_secs(2),
        "three steps took {took:?} with three of their four workers held by other jobs"
    );
}
