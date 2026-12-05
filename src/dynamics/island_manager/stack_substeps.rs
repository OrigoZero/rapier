//! The extra substeps the depth of a stack asks of a body.
//!
//! A body resting on others is held up through every contact between it and the ground. A
//! substep moves each body by its load first (gravity and the forces on it) and then solves the
//! contacts, one pass over them, so within a substep `h` long a chain of `d` contacts lets the
//! body at its top sag by about `d a h^2` (its acceleration `a` taken by each of the `d` bodies
//! under it) before the contacts push it back. Once that sag passes the error the contacts
//! leave alone, the stack never comes to rest: each substep it sinks and is pushed back up, the
//! contacts' friction slips under the motion, and a stack of loose bodies creeps apart.
//!
//! Measured on a ring tower of loose stones (24 stones of 0.70 x 0.4 x 0.5 m and 150 kg a
//! course, radius 3 m) under 9.81 m/s^2: in substeps of a 120th of a second, 10 courses
//! (`d a h^2` 6.8 mm) slept within 2 s and 15 (10.2 mm) crept apart and never slept, 20 crept
//! 0.86 m out; in substeps of a 240th, 20 courses (3.4 mm), 30 (5.1 mm) and 50 (8.5 mm) all
//! stood and slept, whether the substep came from 60 steps a second in 4 substeps or 120 in 2.
//!
//! Each body asks for as many substeps as keep that sag within [`STACK_SAG_LIMIT`] allowed linear
//! errors ([`stack_extra_substeps`]), and the substep solve groups take it the way they take
//! [`crate::dynamics::RigidBody::additional_solver_iterations`]: a connected component runs the
//! most any of its bodies asks for, and the rest of the world runs the substeps it is set to.

use alloc::vec::Vec;

use crate::dynamics::{IntegrationParameters, RigidBody, RigidBodyHandle, RigidBodySet};
use crate::geometry::{ColliderSet, NarrowPhase};
use crate::math::Real;
use crate::pipeline::{GravitySubject, PhysicsHooks};

use super::substep_groups::{for_each_touching_pair, pair_bodies};

/// The most sag `d a h^2` a stack may take in one substep, in allowed linear errors
/// ([`IntegrationParameters::allowed_linear_error`]): 7.5 mm at the default 5 mm a metre. It sits
/// between the 6.8 mm of the 10 courses that stood and the 10.2 mm of the 15 that crept apart.
pub(super) const STACK_SAG_LIMIT: Real = 1.5;

/// The most substeps a stack's depth asks for. At steps of a 60th of a second, substeps of a
/// 3840th keep a chain of over 10,000 contacts within the limit under 9.81 m/s^2.
const MAX_STACK_SUBSTEPS: usize = 64;

/// Workspace state for [`stack_depths`], kept to reuse allocations across steps.
#[derive(Clone, Default)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub(super) struct StackDepthWorkspace {
    /// Per awake body slot: the fewest contacts between it and a body the solver does not move,
    /// 0 for a body no chain of contacts joins to one.
    pub depths: Vec<u32>,
    /// Per awake body slot: the acceleration its load gives it, in length units per second
    /// squared ([`load_acceleration`]).
    pub accelerations: Vec<Real>,
    /// The touching pairs of two awake dynamic bodies, by slot, as the last
    /// [`read_touching_pairs`] read them.
    edges: Vec<(u32, u32)>,
    /// The slots of the awake dynamic bodies touching a body the solver does not move, one entry
    /// per such pair, as the last [`read_touching_pairs`] read them.
    held: Vec<u32>,
    /// Whether `edges` and `held` hold this step's touching pairs.
    edges_read: bool,
    /// Where each slot's neighbours start in `neighbours` (one more entry than slots).
    offsets: Vec<u32>,
    /// Every slot's neighbours, one run per slot.
    neighbours: Vec<u32>,
    /// Where the next neighbour of each slot goes while `neighbours` is filled.
    fill: Vec<u32>,
    /// The breadth-first queue of slots whose depth is known.
    queue: Vec<u32>,
}

/// The acceleration the load of `rb` gives it over a step: its gravity (asked of `hooks` where its
/// centre of mass stands for a body whose gravity comes from them) times its gravity scale, and
/// its user force over its mass, on the axes its translation is free on.
pub(super) fn load_acceleration(
    handle: RigidBodyHandle,
    rb: &RigidBody,
    gravity: crate::math::Vector,
    hooks: &dyn PhysicsHooks,
) -> Real {
    let inv_mass = rb.mprops.effective_inv_mass;
    let linear = if rb.forces.gravity_field {
        let g = hooks.gravity(
            GravitySubject::RigidBody(handle),
            rb.mprops.world_com,
            gravity,
        );
        rb.forces.user_force * inv_mass
            + g * rb.mprops.effective_mass() * inv_mass * rb.forces.gravity_scale
    } else {
        rb.forces.force * inv_mass
    };
    let a = linear.length();
    if a.is_finite() { a } else { 0.0 }
}

/// Reads the touching contact pairs of the awake bodies `island_bodies` (slot `i` is
/// `island_bodies[i]`, the slot `slot` names it with) into `ws`: each pair of two awake dynamic
/// bodies once into `edges`, and the awake dynamic body of each pair joining one to a body the
/// solver does not move this step (a fixed or kinematic body, a sleeping one, or a collider with
/// no body) into `held`. Only the contact pairs of the awake bodies' own colliders are read, so
/// the cost follows the awake bodies and their contacts and a sleeping stack adds nothing to it.
pub(super) fn read_touching_pairs(
    ws: &mut StackDepthWorkspace,
    island_bodies: &[RigidBodyHandle],
    bodies: &RigidBodySet,
    narrow_phase: &NarrowPhase,
    colliders: &ColliderSet,
    slot: impl Fn(RigidBodyHandle) -> Option<u32>,
) {
    let num_bodies = island_bodies.len();
    ws.edges.clear();
    ws.held.clear();
    ws.edges_read = true;
    let side =
        |h: Option<RigidBodyHandle>| h.and_then(&slot).filter(|s| (*s as usize) < num_bodies);
    for_each_touching_pair(island_bodies, bodies, narrow_phase, |pair, collider| {
        let (h1, h2) = pair_bodies(pair, colliders);
        match (side(h1), side(h2)) {
            (Some(s1), Some(s2)) if s1 != s2 => {
                // A pair of two awake bodies is met from the colliders of both: it is kept from
                // its first collider, or from its second when the first hangs on no awake body.
                if pair.collider1 == collider
                    || colliders
                        .get(pair.collider1)
                        .and_then(|c| c.parent())
                        .and_then(&slot)
                        .is_none()
                {
                    ws.edges.push((s1, s2));
                }
            }
            (Some(s), None) | (None, Some(s)) => ws.held.push(s),
            _ => {}
        }
    });
}

/// Writes into `ws.depths` (one entry per awake body slot, slot `i` being `island_bodies[i]`) the
/// fewest touching contacts between each awake dynamic body and a body the solver does not move
/// this step: a fixed or kinematic body, a sleeping one, or a collider with no body. A body
/// touching one of those stands at depth 1, a body resting on that one at depth 2, and so on; a
/// body no chain of contacts joins to one (falling, or a cluster in flight) stands at 0. The
/// touching pairs it reads ([`read_touching_pairs`]) stay in `ws` for the substep groups.
pub(super) fn stack_depths(
    ws: &mut StackDepthWorkspace,
    island_bodies: &[RigidBodyHandle],
    bodies: &RigidBodySet,
    narrow_phase: &NarrowPhase,
    colliders: &ColliderSet,
    slot: impl Fn(RigidBodyHandle) -> Option<u32>,
) {
    let num_bodies = island_bodies.len();
    ws.depths.clear();
    ws.depths.resize(num_bodies, 0);
    ws.queue.clear();
    read_touching_pairs(ws, island_bodies, bodies, narrow_phase, colliders, slot);
    for &s in &ws.held {
        if ws.depths[s as usize] == 0 {
            ws.depths[s as usize] = 1;
            ws.queue.push(s);
        }
    }
    if ws.queue.is_empty() || ws.edges.is_empty() {
        return;
    }

    // The neighbours of each slot as one array, a run per slot.
    ws.offsets.clear();
    ws.offsets.resize(num_bodies + 1, 0);
    for &(a, b) in &ws.edges {
        ws.offsets[a as usize + 1] += 1;
        ws.offsets[b as usize + 1] += 1;
    }
    for i in 0..num_bodies {
        ws.offsets[i + 1] += ws.offsets[i];
    }
    ws.neighbours.clear();
    ws.neighbours.resize(ws.offsets[num_bodies] as usize, 0);
    ws.fill.clear();
    ws.fill.extend_from_slice(&ws.offsets[..num_bodies]);
    for &(a, b) in &ws.edges {
        ws.neighbours[ws.fill[a as usize] as usize] = b;
        ws.fill[a as usize] += 1;
        ws.neighbours[ws.fill[b as usize] as usize] = a;
        ws.fill[b as usize] += 1;
    }

    // Breadth first from the bodies the unmoved ones hold, so each depth is the fewest contacts.
    let mut head = 0;
    while head < ws.queue.len() {
        let s = ws.queue[head] as usize;
        head += 1;
        let next = ws.depths[s] + 1;
        for k in ws.offsets[s]..ws.offsets[s + 1] {
            let n = ws.neighbours[k as usize] as usize;
            if ws.depths[n] == 0 {
                ws.depths[n] = next;
                ws.queue.push(n as u32);
            }
        }
    }
}

impl StackDepthWorkspace {
    /// Leaves every body at depth 0 for `num_bodies` awake bodies, with no touching pairs read.
    pub(super) fn clear_depths(&mut self, num_bodies: usize) {
        self.depths.clear();
        self.depths.resize(num_bodies, 0);
        self.edges.clear();
        self.held.clear();
        self.edges_read = false;
    }

    /// The touching pairs of two awake dynamic bodies, by slot, when this step's
    /// [`read_touching_pairs`] read them.
    pub(super) fn touching_pairs(&self) -> Option<&[(u32, u32)]> {
        self.edges_read.then_some(&self.edges[..])
    }
}

/// The substeps beyond the `substeps` a world steps in that a body `depth` contacts up a stack,
/// loaded with the acceleration `acceleration`, asks for in steps `dt` long: the `substeps`
/// doubled as many times as keeps the sag `depth acceleration h^2` of a substep `h` long within
/// [`STACK_SAG_LIMIT`] times `allowed_linear_error`, up to [`MAX_STACK_SUBSTEPS`], less the
/// `substeps`. Doubling keeps the substep length a step is cut to a function of the substep
/// length it was set to, as the tension of joints does.
pub(super) fn stack_extra_substeps(
    substeps: usize,
    dt: Real,
    depth: u32,
    acceleration: Real,
    allowed_linear_error: Real,
) -> u32 {
    let base = substeps.max(1);
    let limit = STACK_SAG_LIMIT * allowed_linear_error;
    if depth == 0 || dt <= 0.0 || !(acceleration > 0.0) || !(limit > 0.0) {
        return 0;
    }
    let load = depth as Real * acceleration * dt * dt;
    let most = MAX_STACK_SUBSTEPS.max(base);
    let mut n = base;
    while n < most && load > limit * (n * n) as Real {
        n = (n * 2).min(most);
    }
    (n - base) as u32
}

/// The fewest contacts a chain needs before a body at its top under `max_acceleration` asks for
/// substeps beyond `params`' own: a world whose awake bodies number fewer holds no such chain.
pub(super) fn shallowest_raised_depth(
    params: &IntegrationParameters,
    max_acceleration: Real,
) -> Real {
    let n = params.num_solver_iterations.max(1) as Real;
    let h = params.dt / n;
    let load = max_acceleration * h * h;
    if load > 0.0 {
        STACK_SAG_LIMIT * params.allowed_linear_error() / load
    } else {
        Real::INFINITY
    }
}

/// Fills `ws.accelerations` for every awake body slot: [`load_acceleration`] for an awake
/// dynamic body, 0 for any other. Answers the largest.
pub(super) fn load_accelerations(
    ws: &mut StackDepthWorkspace,
    island_bodies: &[RigidBodyHandle],
    bodies: &RigidBodySet,
    gravity: crate::math::Vector,
    hooks: &dyn PhysicsHooks,
) -> Real {
    ws.accelerations.clear();
    ws.accelerations.resize(island_bodies.len(), 0.0);
    let mut most: Real = 0.0;
    for (i, &handle) in island_bodies.iter().enumerate() {
        let rb = &bodies[handle];
        if rb.is_dynamic() && !rb.is_sleeping() {
            let a = load_acceleration(handle, rb, gravity, hooks);
            ws.accelerations[i] = a;
            most = most.max(a);
        }
    }
    most
}
