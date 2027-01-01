//! `ColliderSet::hand_over` takes a part off a body at the cost of the part: what stays on the
//! body is neither placed, paired nor weighed again, what rests on it sleeps on, and the part
//! moves exactly as one `set_parent` hands over.

use rapier3d::prelude::*;

const STAYING: usize = 12;

struct Split {
    world: PhysicsWorld,
    row: RigidBodyHandle,
    staying: Vec<ColliderHandle>,
    resting: RigidBodyHandle,
    part: RigidBodyHandle,
}

/// A fixed row of weightless boxes two metres up with a ball asleep on its first box, whose last
/// box is then taken off onto a dynamic body of its own.
fn split(hand_over: bool) -> Split {
    let mut world = PhysicsWorld::new();
    let row = world.insert_body(RigidBodyBuilder::fixed().translation(Vector::new(0.0, 2.0, 0.0)));
    let boxes: Vec<ColliderHandle> = (0..=STAYING)
        .map(|i| {
            world.insert_collider(
                ColliderBuilder::cuboid(0.5, 0.5, 0.5)
                    .translation(Vector::new(i as Real, 0.0, 0.0))
                    .density(0.0),
                Some(row),
            )
        })
        .collect();
    let resting =
        world.insert_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 2.75, 0.0)));
    world.insert_collider(ColliderBuilder::cuboid(0.25, 0.25, 0.25), Some(resting));
    for _ in 0..300 {
        world.step();
    }
    assert!(
        world.bodies[resting].is_sleeping(),
        "the box on the row is asleep"
    );

    let leaving = boxes[STAYING];
    let at = Pose::translation(STAYING as Real, 0.0, 0.0);
    let part = world.insert_body(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(STAYING as Real, 2.0, 0.0))
            .additional_mass_properties(SharedShape::cuboid(0.5, 0.5, 0.5).mass_properties(1.0)),
    );
    if hand_over {
        world
            .colliders
            .hand_over(leaving, part, Pose::IDENTITY, &mut world.bodies);
    } else {
        assert_eq!(world.colliders[leaving].position_wrt_parent(), Some(&at));
        world.colliders[leaving].set_position_wrt_parent(Pose::IDENTITY);
        world
            .colliders
            .set_parent(leaving, Some(part), &mut world.bodies);
    }
    Split {
        world,
        row,
        staying: boxes[..STAYING].to_vec(),
        resting,
        part,
    }
}

#[test]
fn the_colliders_that_stay_are_not_modified_and_what_rests_on_them_sleeps_on() {
    let mut split = split(true);
    let Split {
        world,
        row,
        staying,
        resting,
        part,
    } = &mut split;
    assert_eq!(world.bodies[*row].colliders().len(), STAYING);
    assert_eq!(world.bodies[*part].colliders().len(), 1);
    assert!(
        !staying
            .iter()
            .any(|c| world.colliders.modified_colliders().contains(c)),
        "no collider that stays is modified"
    );
    for _ in 0..30 {
        world.step();
        assert!(world.bodies[*resting].is_sleeping(), "the box sleeps on");
    }
    assert!(
        world.bodies[*part].translation().y < 1.5,
        "the part falls: {:?}",
        world.bodies[*part].translation()
    );
}

/// The control: `set_parent` places every collider of the body again, which wakes what rests
/// on it, and the part falls along the same path bit for bit.
#[test]
fn the_part_moves_as_one_set_parent_hands_over() {
    let (mut handed, mut set) = (split(true), split(false));
    set.world.step();
    handed.world.step();
    assert!(
        !set.world.bodies[set.resting].is_sleeping(),
        "`set_parent` wakes what rests on the colliders that stay"
    );
    for _ in 0..60 {
        set.world.step();
        handed.world.step();
        assert_eq!(
            handed.world.bodies[handed.part].position(),
            set.world.bodies[set.part].position()
        );
    }
}

#[test]
fn a_collider_with_mass_takes_it_along() {
    let mut world = PhysicsWorld::new();
    let whole = world.insert_body(RigidBodyBuilder::dynamic());
    let left = world.insert_collider(ColliderBuilder::cuboid(0.5, 0.5, 0.5), Some(whole));
    let right = world.insert_collider(
        ColliderBuilder::cuboid(0.5, 0.5, 0.5).translation(Vector::new(1.0, 0.0, 0.0)),
        Some(whole),
    );
    world.step();
    assert!((world.bodies[whole].mass() - 2.0).abs() < 1.0e-5);
    let part =
        world.insert_body(RigidBodyBuilder::dynamic().translation(Vector::new(1.0, 0.0, 0.0)));
    world
        .colliders
        .hand_over(right, part, Pose::IDENTITY, &mut world.bodies);
    world.step();
    assert!((world.bodies[whole].mass() - 1.0).abs() < 1.0e-5);
    assert!((world.bodies[part].mass() - 1.0).abs() < 1.0e-5);
    assert_eq!(world.colliders[left].parent(), Some(whole));
    assert_eq!(world.colliders[right].parent(), Some(part));
}

/// A stated mass is in effect at once, and the step after does not sum the colliders over it.
#[test]
fn a_stated_mass_is_the_bodys_at_once_and_after_a_step() {
    let mut split = split(true);
    let props = SharedShape::cuboid(6.0, 0.5, 0.5).mass_properties(1.0);
    split.world.bodies[split.row].state_mass_properties(props);
    for _ in 0..2 {
        let held = split.world.bodies[split.row].mass_properties().local_mprops;
        assert!((held.mass() - props.mass()).abs() < 1.0e-4);
        assert_eq!(held.local_com, props.local_com);
        split.world.step();
    }
}
