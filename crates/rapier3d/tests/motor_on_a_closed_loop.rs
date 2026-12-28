//! The motor of an impulse joint that closes a loop of multibody links drives what the loop
//! leaves its axis, and nothing where the loop leaves it none.

use rapier3d::prelude::*;

/// Two bars of `mass` between three hinges about Z: the first hinged to the ground at the origin
/// and the second to the first, both by multibody joints, and the second's far end hinged to the
/// ground at `foot` by an impulse joint whose motor is `motor`. `bars` are their lengths.
fn loop_of_bars(
    mass: Real,
    bars: [Real; 2],
    foot: Vector,
    motor: impl Fn(RevoluteJointBuilder) -> RevoluteJointBuilder,
) -> (PhysicsWorld, [RigidBodyHandle; 2], [Vector; 2]) {
    let mut world = PhysicsWorld::new();
    let span = foot.length();
    let along = foot / span;
    let up = Vector::new(-along.y, along.x, 0.0);
    let x = (bars[0] * bars[0] - bars[1] * bars[1] + span * span) / (2.0 * span);
    let knee = along * x + up * (bars[0] * bars[0] - x * x).max(0.0).sqrt();
    let ground = world.bodies.insert(RigidBodyBuilder::fixed());
    let centres = [knee * 0.5, (knee + foot) * 0.5];
    let links = centres.map(|at| {
        world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(at)
                .can_sleep(false)
                .additional_mass_properties(MassProperties::from_cuboid(
                    mass / 0.008,
                    Vector::splat(0.1),
                )),
        )
    });
    let hinge = |a: Vector, b: Vector| {
        RevoluteJointBuilder::new(Vector::Z)
            .local_anchor1(a)
            .local_anchor2(b)
            .contacts_enabled(false)
    };
    world
        .multibody_joints
        .insert(ground, links[0], hinge(Vector::ZERO, -centres[0]), true)
        .unwrap();
    world
        .multibody_joints
        .insert(
            links[0],
            links[1],
            hinge(knee - centres[0], knee - centres[1]),
            true,
        )
        .unwrap();
    world.impulse_joints.insert(
        ground,
        links[1],
        motor(hinge(foot, foot - centres[1])),
        true,
    );
    (world, links, centres)
}

#[test]
fn a_motor_a_loop_holds_still_moves_nothing() {
    let mut failed = Vec::new();
    for mass in [0.1, 1.0, 20.0, 500.0] {
        for foot in [
            Vector::new(1.0, 0.0, 0.0),
            Vector::new(1.13, 0.37, 0.0),
            Vector::new(0.6, -0.8, 0.0),
        ] {
            for (name, motor) in [
                (
                    "velocity",
                    (|hinge: RevoluteJointBuilder| hinge.motor_velocity(1.0, 1.0e6))
                        as fn(RevoluteJointBuilder) -> RevoluteJointBuilder,
                ),
                ("held speed", |hinge| hinge.motor(0.0, 1.0, 0.0, 0.0)),
                ("position", |hinge| hinge.motor_position(1.0, 1000.0, 63.3)),
            ] {
                let (mut world, links, centres) = loop_of_bars(mass, [1.0, 1.2], foot, motor);
                let (mut fastest, mut farthest) = (0.0 as Real, 0.0 as Real);
                for _ in 0..240 {
                    world.step();
                    for (link, at) in links.iter().zip(centres) {
                        let body = &world.bodies[*link];
                        fastest = fastest
                            .max(body.linvel().length())
                            .max(body.angvel().length());
                        farthest = farthest.max((body.translation() - at).length());
                    }
                }
                println!(
                    "{mass} kg, foot {foot:?}, {name}: fastest {fastest}, farthest {farthest}"
                );
                if !(fastest < 0.5 && farthest < 0.05) {
                    failed.push(format!(
                        "{mass} kg, foot {foot:?}, {name}: fastest {fastest}, farthest {farthest}"
                    ));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} faults: {failed:#?}", failed.len());
}

/// Three bars of `mass` jointed as links from the ground to one another about `axis`, the third
/// closing a loop of four hinges on the ground by an impulse joint its motor turns: the ground's
/// hinges `ground` apart, a crank, a coupler and a rocker of lengths `bars`.
struct Linkage {
    world: PhysicsWorld,
    links: [RigidBodyHandle; 3],
    foot: Vector,
    end: Vector,
    axis: Vector,
}

impl Linkage {
    fn new(
        mass: Real,
        axis: Vector,
        ground: Real,
        bars: [Real; 3],
        crank: Real,
        motor: impl Fn(RevoluteJointBuilder) -> RevoluteJointBuilder,
    ) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        let turn = Rotation::from_rotation_arc(Vector::Z, axis);
        let foot = Vector::new(ground, 0.0, 0.0);
        let p = Vector::new(bars[0] * crank.cos(), bars[0] * crank.sin(), 0.0);
        let (away, u) = ((foot - p).length(), (foot - p).normalize());
        let x = (bars[1] * bars[1] - bars[2] * bars[2] + away * away) / (2.0 * away);
        let q = p + u * x + Vector::new(-u.y, u.x, 0.0) * (bars[1] * bars[1] - x * x).sqrt();
        let [p, q, foot] = [p, q, foot].map(|at| turn * at);
        let post = world.bodies.insert(RigidBodyBuilder::fixed());
        let hinge = |a: Vector, b: Vector| {
            RevoluteJointBuilder::new(axis)
                .local_anchor1(a)
                .local_anchor2(b)
                .contacts_enabled(false)
        };
        let mut last = (post, Vector::ZERO);
        let links =
            [(Vector::ZERO, p), (p, q), (q, foot)].map(|(from, to)| {
                let centre = (from + to) * 0.5;
                let body = RigidBodyBuilder::dynamic()
                    .translation(centre)
                    .can_sleep(false);
                let link = world.bodies.insert(body.additional_mass_properties(
                    MassProperties::from_cuboid(mass / 0.008, Vector::splat(0.1)),
                ));
                world
                    .multibody_joints
                    .insert(last.0, link, hinge(last.1, from - centre), true)
                    .unwrap();
                last = (link, to - centre);
                link
            });
        world
            .impulse_joints
            .insert(post, links[2], motor(hinge(foot, last.1)), true);
        Self {
            world,
            links,
            foot,
            end: last.1,
            axis,
        }
    }

    /// How fast the rocker turns about the axis.
    fn rocker(&self) -> Real {
        self.world.bodies[self.links[2]].angvel().dot(self.axis)
    }

    fn fastest(&self) -> Real {
        self.links
            .iter()
            .map(|link| self.world.bodies[*link].angvel().length())
            .fold(0.0, Real::max)
    }

    /// How far the loop stands open.
    fn parted(&self) -> Real {
        (self.world.bodies[self.links[2]]
            .position()
            .transform_point(self.end)
            - self.foot)
            .length()
    }
}

/// A linkage of four bars turns at the speed of the motor on the hinge that closes it, whichever
/// way its plane faces.
#[test]
fn a_motor_turns_the_linkage_it_closes() {
    let mut failed = Vec::new();
    for mass in [0.1, 20.0, 500.0] {
        for axis in [Vector::Z, Vector::Y, Vector::new(0.48, 0.6, 0.64)] {
            for (ground, bars) in [(1.0, [0.5, 1.0, 0.5]), (1.0, [0.3, 0.9, 0.6])] {
                for speed in [0.5, -0.5] {
                    let mut linkage = Linkage::new(mass, axis, ground, bars, 2.0, |hinge| {
                        hinge.motor(0.0, speed, 0.0, 0.0)
                    });
                    let (mut slowest, mut quickest, mut parted) =
                        (Real::MAX, 0.0 as Real, 0.0 as Real);
                    for step in 0..24 {
                        linkage.world.step();
                        if step >= 2 {
                            slowest = slowest.min(linkage.rocker() / speed);
                            quickest = quickest.max(linkage.rocker() / speed);
                        }
                        parted = parted.max(linkage.parted());
                    }
                    let line = format!(
                        "{mass} kg, axis {axis:?}, bars {bars:?}, told {speed} rad/s: turns at {slowest} to {quickest} of it, parted {parted} m"
                    );
                    println!("{line}");
                    if !(slowest > 0.95 && quickest < 1.05 && parted < 0.005) {
                        failed.push(line);
                    }
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} faults: {failed:#?}", failed.len());
}

/// A motor that drives a rocker to the end of its reach, where the crank stands in line with the
/// coupler and would turn without bound for the rocker to go on, leaves the linkage whole.
#[test]
fn a_motor_at_the_end_of_a_linkages_reach_keeps_it_whole() {
    let mut failed = Vec::new();
    for mass in [1.0, 20.0, 500.0] {
        for axis in [Vector::Z, Vector::new(0.48, 0.6, 0.64)] {
            for (cap, speeds) in [(50.0, [0.5, 1.0, 5.0]), (Real::MAX, [0.2, 0.5, 1.0])] {
                for speed in speeds.into_iter().flat_map(|speed| [speed, -speed]) {
                    let mut linkage =
                        Linkage::new(mass, axis, 1.0, [0.3, 0.9, 0.6], 1.2, |hinge| {
                            hinge.motor(0.0, speed, 0.0, 0.0).motor_max_force(cap)
                        });
                    let (mut fastest, mut parted) = (0.0 as Real, 0.0 as Real);
                    for _ in 0..600 {
                        linkage.world.step();
                        fastest = fastest.max(linkage.fastest());
                        parted = parted.max(linkage.parted());
                    }
                    let line = format!(
                        "{mass} kg, axis {axis:?}, pushing {cap:e}, told {speed} rad/s: fastest {fastest} rad/s, parted {parted} m"
                    );
                    println!("{line}");
                    if !(parted < 0.005) {
                        failed.push(line);
                    }
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} faults: {failed:#?}", failed.len());
}
