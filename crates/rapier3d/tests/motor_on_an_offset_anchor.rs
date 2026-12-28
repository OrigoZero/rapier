//! A motor drives the motion its joint leaves its axis: a body hinged away from its centre of
//! mass is driven as one hinged at it, by impulse and by multibody joints alike.

use rapier3d::prelude::*;

/// The distances, in metres, from a body's centre of mass to its hinge.
const ARMS: [Real; 4] = [0.0, 0.5, 1.0, 2.0];
const MASSES: [Real; 3] = [1.0, 20.0, 500.0];
/// The steps a second.
const RATES: [Real; 3] = [30.0, 60.0, 120.0];
const HALF: Real = 0.25;

enum Hinge {
    Impulse(ImpulseJointHandle),
    Multibody(MultibodyJointHandle),
}

struct Gate {
    world: PhysicsWorld,
    body: RigidBodyHandle,
    hinge: Hinge,
}

/// The inertia, about its hinge, of a 0.5 m cube of `mass` hinged `arm` from its centre.
fn inertia(mass: Real, arm: Real) -> Real {
    mass * (2.0 * (2.0 * HALF).powi(2)) / 12.0 + mass * arm * arm
}

impl Gate {
    /// A cube of `mass`, its centre `arm` along Z from a hinge about Y on a fixed body.
    fn new(
        mass: Real,
        arm: Real,
        rate: Real,
        multibody: bool,
        hinge: RevoluteJointBuilder,
    ) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        world.integration_parameters.dt = 1.0 / rate;
        let post = world.bodies.insert(RigidBodyBuilder::fixed());
        let body = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(0.0, 0.0, arm))
                .can_sleep(false),
        );
        let collider = ColliderBuilder::cuboid(HALF, HALF, HALF).mass(mass);
        world
            .colliders
            .insert_with_parent(collider, body, &mut world.bodies);
        let joint = hinge
            .local_anchor2(Vector::new(0.0, 0.0, -arm))
            .contacts_enabled(false);
        let hinge = if multibody {
            let handle = world
                .multibody_joints
                .insert(post, body, joint, true)
                .unwrap();
            let (multibody, _) = world.multibody_joints.get_mut(handle).unwrap();
            multibody.damping_mut().fill(0.0);
            Hinge::Multibody(handle)
        } else {
            Hinge::Impulse(world.impulse_joints.insert(post, body, joint, true))
        };
        Self { world, body, hinge }
    }

    fn angle(&self) -> Real {
        let r = self.world.bodies[self.body].rotation();
        2.0 * r.y.atan2(r.w)
    }

    fn joint(&self) -> GenericJoint {
        match self.hinge {
            Hinge::Impulse(handle) => self.world.impulse_joints.get(handle).unwrap().data,
            Hinge::Multibody(handle) => {
                let (multibody, link) = self.world.multibody_joints.get(handle).unwrap();
                multibody.link(link).unwrap().joint.data
            }
        }
    }

    /// How far the body's pivot stands from the hinge.
    fn parted(&self, arm: Real) -> Real {
        self.world.bodies[self.body]
            .position()
            .transform_point(Vector::new(0.0, 0.0, -arm))
            .length()
    }
}

/// Every gate of the arms, masses, rates and kinds of joint above.
fn each_gate(mut check: impl FnMut(Real, Real, Real, bool)) {
    for arm in ARMS {
        for mass in MASSES {
            for rate in RATES {
                for multibody in [false, true] {
                    check(arm, mass, rate, multibody);
                }
            }
        }
    }
}

/// A critically damped position motor turns a body to its target without passing it, in the
/// same time wherever the hinge sits.
#[test]
fn a_position_motor_arrives_without_passing_its_target() {
    let target = 90.0_f32.to_radians();
    let mut failed = Vec::new();
    each_gate(|arm, mass, rate, multibody| {
        let hinge = RevoluteJointBuilder::new(Vector::Y).motor_position(target, 1000.0, 63.3);
        let mut gate = Gate::new(mass, arm, rate, multibody, hinge);
        let (mut most, mut arrived, mut parted) = (0.0 as Real, None, 0.0 as Real);
        for step in 1..=(2.0 * rate) as usize {
            gate.world.step();
            let angle = gate.angle();
            most = most.max(angle);
            parted = parted.max(gate.parted(arm));
            if (angle - target).abs() > 0.02 {
                arrived = None;
            } else if arrived.is_none() {
                arrived = Some(step as Real / rate);
            }
        }
        let past = (most - target).to_degrees();
        let seconds = arrived.unwrap_or(Real::MAX);
        if past > 0.2 || seconds > 0.45 || parted > 0.02 {
            failed.push(format!(
                "arm {arm} m, {mass} kg, {rate} Hz, multibody {multibody}: {past:.2} degrees past, \
                 there after {seconds:.2} s, parted {parted:.4} m"
            ));
        }
    });
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A velocity motor without bound turns a body at its speed from the first step on.
#[test]
fn a_velocity_motor_reaches_its_speed_at_once() {
    let mut failed = Vec::new();
    each_gate(|arm, mass, rate, multibody| {
        let mut hinge = RevoluteJointBuilder::new(Vector::Y).build();
        hinge.data.set_motor(JointAxis::AngX, 0.0, 2.0, 0.0, 0.0);
        let hinge = RevoluteJointBuilder(hinge);
        let mut gate = Gate::new(mass, arm, rate, multibody, hinge);
        gate.world.step();
        let first = gate.world.bodies[gate.body].angvel().y;
        for _ in 0..10 {
            gate.world.step();
        }
        let later = gate.world.bodies[gate.body].angvel().y;
        if (first - 2.0).abs() > 0.02 || (later - 2.0).abs() > 0.02 {
            failed.push(format!(
                "arm {arm} m, {mass} kg, {rate} Hz, multibody {multibody}: {first} then {later} rad/s"
            ));
        }
    });
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A motor with a bound pushes with it: the body gains speed at the bound over its inertia about
/// the hinge, and the joint's motor states both.
#[test]
fn a_bounded_motor_pushes_with_its_bound() {
    let mut failed = Vec::new();
    each_gate(|arm, mass, rate, multibody| {
        let inertia = inertia(mass, arm);
        // One radian a second squared.
        let torque = inertia;
        let mut hinge = RevoluteJointBuilder::new(Vector::Y).build();
        hinge.data.set_motor(JointAxis::AngX, 0.0, 100.0, 0.0, 0.0);
        hinge.data.set_motor_max_force(JointAxis::AngX, torque);
        let mut gate = Gate::new(mass, arm, rate, multibody, RevoluteJointBuilder(hinge));
        for _ in 0..rate as usize {
            gate.world.step();
        }
        let speed = gate.world.bodies[gate.body].angvel().y;
        let motor = gate.joint().motors[JointAxis::AngX as usize];
        let substep = gate.world.integration_parameters.dt
            / gate.world.integration_parameters.num_solver_iterations as Real;
        let pushed = motor.impulse.abs() / substep;
        if (speed - 1.0).abs() > 0.02
            || (pushed / torque - 1.0).abs() > 1e-3
            || (motor.inv_mass * inertia - 1.0).abs() > 0.01
        {
            failed.push(format!(
                "arm {arm} m, {mass} kg, {rate} Hz, multibody {multibody}: {speed} rad/s after a \
                 second at 1 rad/s^2, {pushed} of {torque} N m, inverse inertia {} of {}",
                motor.inv_mass,
                1.0 / inertia
            ));
        }
    });
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A motor between two moving bodies turns each against the other: the pair's momentum stays
/// what it was, and the hinge turns at the motor's speed.
#[test]
fn a_motor_between_two_bodies_adds_no_momentum() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vector::ZERO;
    let mut bodies = Vec::new();
    for (x, mass) in [(-1.0, 3.0), (0.5, 1.0)] {
        let body = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(x, 0.0, 0.0))
                .can_sleep(false),
        );
        let collider = ColliderBuilder::cuboid(HALF, HALF, HALF).mass(mass);
        world
            .colliders
            .insert_with_parent(collider, body, &mut world.bodies);
        bodies.push(body);
    }
    let mut hinge = RevoluteJointBuilder::new(Vector::Y)
        .local_anchor1(Vector::new(1.0, 0.0, 0.0))
        .local_anchor2(Vector::new(-0.5, 0.0, 0.0))
        .contacts_enabled(false)
        .build();
    hinge.data.set_motor(JointAxis::AngX, 0.0, 2.0, 0.0, 0.0);
    world
        .impulse_joints
        .insert(bodies[0], bodies[1], hinge, true);
    for _ in 0..30 {
        world.step();
    }
    let [a, b] = [&world.bodies[bodies[0]], &world.bodies[bodies[1]]];
    let turning = b.angvel().y - a.angvel().y;
    assert!(
        (turning - 2.0).abs() < 0.02,
        "the hinge turns at {turning} rad/s, its motor at 2"
    );
    let momentum = a.linvel() * a.mass() + b.linvel() * b.mass();
    assert!(
        momentum.length() < 1e-2,
        "the pair moves on with {momentum:?}"
    );
    let spin = |body: &RigidBody| {
        let inertia = body.mass() * (2.0 * HALF).powi(2) / 6.0;
        inertia * body.angvel().y + body.center_of_mass().cross(body.linvel() * body.mass()).y
    };
    let spin = spin(a) + spin(b);
    assert!(spin.abs() < 2e-2, "the pair turns on with {spin} kg m^2/s");
}

/// A gate hinged on a multibody's link by an impulse joint is driven as one hinged on a post.
#[test]
fn a_motor_drives_a_body_on_a_multibodys_link() {
    let target = 90.0_f32.to_radians();
    for arm in ARMS {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::ZERO;
        let body = |world: &mut PhysicsWorld, builder: RigidBodyBuilder, mass: Real| {
            let body = world.bodies.insert(builder.can_sleep(false));
            let collider = ColliderBuilder::cuboid(HALF, HALF, HALF).mass(mass);
            world
                .colliders
                .insert_with_parent(collider, body, &mut world.bodies);
            body
        };
        let post = world.bodies.insert(RigidBodyBuilder::fixed());
        let link = body(&mut world, RigidBodyBuilder::dynamic(), 1.0e6);
        let gate = RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.0, arm));
        let gate = body(&mut world, gate, 20.0);
        let slide = PrismaticJointBuilder::new(Vector::X).contacts_enabled(false);
        world
            .multibody_joints
            .insert(post, link, slide, true)
            .unwrap();
        let hinge = RevoluteJointBuilder::new(Vector::Y)
            .motor_position(target, 1000.0, 63.3)
            .local_anchor2(Vector::new(0.0, 0.0, -arm))
            .contacts_enabled(false);
        world.impulse_joints.insert(link, gate, hinge, true);
        let mut most = 0.0 as Real;
        for _ in 0..90 {
            world.step();
            let r = world.bodies[gate].rotation();
            most = most.max(2.0 * r.y.atan2(r.w));
        }
        let past = (most - target).to_degrees();
        assert!(
            past.abs() < 0.3,
            "arm {arm} m: it turned {past} degrees past its target"
        );
    }
}

/// A torque turns a multibody's link from rest as it turns a body on the same hinge.
#[test]
fn a_torque_turns_a_multibody_link_from_rest() {
    let turned = [false, true].map(|multibody| {
        let hinge = RevoluteJointBuilder::new(Vector::Y);
        let mut gate = Gate::new(20.0, 1.0, 60.0, multibody, hinge);
        gate.world.bodies[gate.body].add_torque(Vector::new(0.0, 100.0, 0.0), true);
        for _ in 0..30 {
            gate.world.step();
        }
        (gate.angle(), gate.world.bodies[gate.body].angvel().y)
    });
    // 100 N m on 20.83 kg m^2 for half a second.
    let speed = 0.5 * 100.0 / inertia(20.0, 1.0);
    for (angle, reached) in turned {
        assert!(
            (reached - speed).abs() < 0.02 && (angle - 0.25 * speed).abs() < 0.02,
            "{turned:?}"
        );
    }
}

/// A multibody hinge pressed on its limit states the limit's push on the hinge's own axis.
#[test]
fn a_multibody_hinge_states_its_limits_push_on_its_own_axis() {
    let hinge = RevoluteJointBuilder::new(Vector::Y).limits([-0.2, 0.2]);
    let mut gate = Gate::new(20.0, 1.0, 60.0, true, hinge);
    for _ in 0..60 {
        let body = &mut gate.world.bodies[gate.body];
        body.reset_torques(true);
        body.add_torque(Vector::new(0.0, 100.0, 0.0), true);
        gate.world.step();
    }
    let limits = gate.joint().limits;
    let angle = gate.angle();
    assert!(
        (angle - 0.2).abs() < 0.01,
        "it stands at {angle} rad, its limit at 0.2"
    );
    assert!(
        limits[JointAxis::AngX as usize].impulse != 0.0,
        "the limit it stands at pushes"
    );
    assert_eq!(
        limits[JointAxis::LinX as usize].impulse,
        0.0,
        "a travel it does not have"
    );
}
