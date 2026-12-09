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
use crate::math::Real;
use crate::pipeline::{GravitySubject, PhysicsHooks};

use super::persistent::{INVALID_ISLAND, PersistentIslands};

/// The most sag `d a h^2` a stack may take in one substep, in allowed linear errors
/// ([`IntegrationParameters::allowed_linear_error`]): 7.5 mm at the default 5 mm a metre. It sits
/// between the 6.8 mm of the 10 courses that stood and the 10.2 mm of the 15 that crept apart.
pub(super) const STACK_SAG_LIMIT: Real = 1.5;

/// The most substeps a stack's depth asks for. At steps of a 60th of a second, substeps of a
/// 3840th keep a chain of over 10,000 contacts within the limit under 9.81 m/s^2.
const MAX_STACK_SUBSTEPS: usize = 64;

/// The tag an awake kinematic body's slot carries in [`AwakeEntry::slot`], beside the untagged
/// slot of an awake dynamic body.
const KINEMATIC: u32 = 1 << 31;

/// What [`index_awake_bodies`] wrote for one rigid-body index: the slot of the body that held the
/// index in the awake set of the step `stamp` names, tagged [`KINEMATIC`] for a kinematic body.
#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
struct AwakeEntry {
    stamp: u32,
    generation: u32,
    slot: u32,
}

impl crate::data::heap_size::HeapSize for AwakeEntry {
    fn heap_size(&self) -> usize {
        0
    }
}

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
    /// Per awake body slot: the extra substeps and the extra PGS iterations the body is set to
    /// ([`RigidBody::additional_solver_iterations`], [`RigidBody::additional_pgs_iterations`]).
    pub set_extra: Vec<(u32, u32)>,
    /// The touching pairs of two awake dynamic bodies, by slot, as the last
    /// [`read_touching_pairs`] read them.
    edges: Vec<(u32, u32)>,
    /// The slots of the awake dynamic bodies touching a body the solver does not move, one entry
    /// per such pair, as the last [`read_touching_pairs`] read them.
    held: Vec<u32>,
    /// The touching pairs of an awake kinematic body and an awake dynamic one, as (kinematic
    /// slot, dynamic slot), as the last [`read_touching_pairs`] read them.
    kinematic: Vec<(u32, u32)>,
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
    /// Per rigid-body index: the awake slot [`index_awake_bodies`] wrote for it.
    awake: Vec<AwakeEntry>,
    /// The step [`index_awake_bodies`] last indexed, as `awake` and `island_stamps` name it.
    stamp: u32,
    /// Per persistent island: the last step one of its bodies was awake.
    island_stamps: Vec<u32>,
    /// The persistent islands of this step's awake bodies, each once.
    islands: Vec<u32>,
}
crate::data::heap_size::heap_size_fields!(StackDepthWorkspace {
    depths,
    accelerations,
    set_extra,
    edges,
    held,
    kinematic,
    edges_read,
    offsets,
    neighbours,
    fill,
    queue,
    awake,
    stamp,
    island_stamps,
    islands,
    ;
});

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

/// Reads the touching contact pairs of this step's awake bodies (as [`index_awake_bodies`]
/// indexed them) into `ws`, from the contact links the persistent islands of those bodies keep:
/// each pair of two awake dynamic bodies once into `edges`, the awake dynamic body of each pair
/// joining one to a body the solver does not move this step (a fixed or kinematic body, a
/// sleeping one, or a collider with no body) into `held`, and each pair of an awake kinematic
/// body and an awake dynamic one into `kinematic`. A touching pair is linked in the island of the
/// bodies it joins, so the read follows the awake bodies and their contacts and a sleeping stack
/// adds nothing to it.
pub(super) fn read_touching_pairs(ws: &mut StackDepthWorkspace, persistent: &PersistentIslands) {
    ws.edges.clear();
    ws.held.clear();
    ws.kinematic.clear();
    ws.edges_read = true;
    for &island in &ws.islands {
        let Some(island) = persistent.islands.get(island as usize) else {
            continue;
        };
        for link in &island.contact_links {
            match (ws.awake_slot(link.body1), ws.awake_slot(link.body2)) {
                (Some(s1), Some(s2)) if s1 & KINEMATIC == 0 && s2 & KINEMATIC == 0 => {
                    if s1 != s2 {
                        ws.edges.push((s1, s2));
                    }
                }
                (Some(s), other) | (other, Some(s)) if s & KINEMATIC == 0 => {
                    ws.held.push(s);
                    if let Some(k) = other {
                        ws.kinematic.push((k & !KINEMATIC, s));
                    }
                }
                _ => {}
            }
        }
    }
}

/// Writes into `ws.depths` (one entry per awake body slot of the `num_bodies` awake bodies) the
/// fewest touching contacts between each awake dynamic body and a body the solver does not move
/// this step: a fixed or kinematic body, a sleeping one, or a collider with no body. A body
/// touching one of those stands at depth 1, a body resting on that one at depth 2, and so on; a
/// body no chain of contacts joins to one (falling, or a cluster in flight) stands at 0. The
/// touching pairs it reads ([`read_touching_pairs`]) stay in `ws` for the substep groups.
pub(super) fn stack_depths(
    ws: &mut StackDepthWorkspace,
    num_bodies: usize,
    persistent: &PersistentIslands,
) {
    ws.depths.clear();
    ws.depths.resize(num_bodies, 0);
    ws.queue.clear();
    read_touching_pairs(ws, persistent);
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
        self.kinematic.clear();
        self.edges_read = false;
    }

    /// The slot [`index_awake_bodies`] wrote for `handle` this step, tagged [`KINEMATIC`] for an
    /// awake kinematic body; `None` for any body outside this step's awake set.
    fn awake_slot(&self, handle: RigidBodyHandle) -> Option<u32> {
        let (index, generation) = handle.into_raw_parts();
        self.awake
            .get(index as usize)
            .filter(|e| e.stamp == self.stamp && e.generation == generation)
            .map(|e| e.slot)
    }

    /// The touching pairs of two awake dynamic bodies, by slot, when this step's
    /// [`read_touching_pairs`] read them.
    pub(super) fn touching_pairs(&self) -> Option<&[(u32, u32)]> {
        self.edges_read.then_some(&self.edges[..])
    }

    /// The touching pairs of an awake kinematic body and an awake dynamic one, as (kinematic
    /// slot, dynamic slot), when this step's [`read_touching_pairs`] read them.
    pub(super) fn kinematic_pairs(&self) -> &[(u32, u32)] {
        &self.kinematic
    }

    /// The slots of the awake dynamic bodies the last [`read_touching_pairs`] found touching a
    /// body the solver does not move, one entry per such pair.
    #[cfg(test)]
    pub(super) fn held_slots(&self) -> &[u32] {
        &self.held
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

/// Indexes this step's awake bodies `island_bodies` (slot `i` is `island_bodies[i]`, the awake
/// island `awake_id`'s list) for [`read_touching_pairs`]: the slot of each awake dynamic or
/// kinematic body by its handle, and the persistent island of each, once. Fills `ws.set_extra`
/// with what each body is set to and `ws.accelerations` with [`load_acceleration`] for an awake
/// dynamic body and 0 for any other, and answers the largest acceleration.
pub(super) fn index_awake_bodies(
    ws: &mut StackDepthWorkspace,
    island_bodies: &[RigidBodyHandle],
    awake_id: u32,
    bodies: &RigidBodySet,
    gravity: crate::math::Vector,
    hooks: &dyn PhysicsHooks,
) -> Real {
    ws.stamp = ws.stamp.wrapping_add(1);
    if ws.stamp == 0 {
        // Every stamp a table holds is from before the wrap: start them over.
        ws.awake.clear();
        ws.island_stamps.clear();
        ws.stamp = 1;
    }
    let stamp = ws.stamp;
    ws.islands.clear();
    ws.accelerations.clear();
    ws.accelerations.resize(island_bodies.len(), 0.0);
    ws.set_extra.clear();
    let mut most: Real = 0.0;
    for (i, &handle) in island_bodies.iter().enumerate() {
        let rb = &bodies[handle];
        ws.set_extra.push((
            rb.additional_solver_iterations() as u32,
            rb.additional_pgs_iterations() as u32,
        ));
        if rb.is_sleeping() || rb.ids.active_island_id != awake_id {
            continue;
        }
        let slot = if rb.is_dynamic() {
            let a = load_acceleration(handle, rb, gravity, hooks);
            ws.accelerations[i] = a;
            most = most.max(a);
            rb.ids.active_set_id
        } else if rb.is_dynamic_or_kinematic() {
            rb.ids.active_set_id | KINEMATIC
        } else {
            continue;
        };
        let (index, generation) = handle.into_raw_parts();
        let index = index as usize;
        if ws.awake.len() <= index {
            ws.awake.resize(index + 1, AwakeEntry::default());
        }
        ws.awake[index] = AwakeEntry {
            stamp,
            generation,
            slot,
        };
        let island = rb.ids.island_id;
        if island != INVALID_ISLAND {
            let at = island as usize;
            if ws.island_stamps.len() <= at {
                ws.island_stamps.resize(at + 1, 0);
            }
            if ws.island_stamps[at] != stamp {
                ws.island_stamps[at] = stamp;
                ws.islands.push(island);
            }
        }
    }
    most
}
