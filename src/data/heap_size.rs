//! The heap memory a value owns beyond its own size.
//!
//! A struct states its heap by naming every field it holds: its
//! implementation destructures `Self` with every field named, so a field
//! added to the struct is a compile error there until it is counted
//! ([`heap_size_fields`]).

use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};
use alloc::{boxed::Box, string::String, sync::Arc, vec::Vec};
use core::mem::size_of;

/// The heap memory a value owns beyond its own size.
pub trait HeapSize {
    /// The bytes the value's allocations hold, at their capacity, including
    /// what the values they hold own in turn.
    fn heap_size(&self) -> usize;
}

macro_rules! no_heap {
    ($($t:ty),* $(,)?) => {
        $(impl HeapSize for $t {
            #[inline]
            fn heap_size(&self) -> usize {
                0
            }
        })*
    };
}

no_heap!(
    bool,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    f32,
    f64,
    char,
    (),
    crate::math::Vector,
    crate::math::Pose,
    crate::math::Rotation,
    parry::math::Mat3,
    core::time::Duration,
    crate::prelude::BvhOptimizationStrategy,
    crate::geometry::BroadPhasePairEvent,
    crate::dynamics::SoftBodyHandle,
    crate::dynamics::MultibodyIndex,
    crate::data::graph::NodeIndex,
    crate::data::graph::EdgeIndex,
    parry::partitioning::BvhLeafUpdateStatus,
    crate::geometry::Aabb,
    crate::geometry::ColliderHandle,
    crate::dynamics::RigidBodyHandle,
    crate::dynamics::ImpulseJointHandle,
    crate::data::arena::Index,
    core::sync::atomic::AtomicBool,
    core::sync::atomic::AtomicU32,
    core::sync::atomic::AtomicU64,
    core::sync::atomic::AtomicUsize,
);

impl<T: HeapSize, const N: usize> HeapSize for [T; N] {
    fn heap_size(&self) -> usize {
        self.iter().map(HeapSize::heap_size).sum()
    }
}

impl<A: HeapSize, B: HeapSize> HeapSize for (A, B) {
    fn heap_size(&self) -> usize {
        self.0.heap_size() + self.1.heap_size()
    }
}

impl<A: HeapSize, B: HeapSize, C: HeapSize, D: HeapSize> HeapSize for (A, B, C, D) {
    fn heap_size(&self) -> usize {
        self.0.heap_size() + self.1.heap_size() + self.2.heap_size() + self.3.heap_size()
    }
}

#[cfg(feature = "profiler")]
impl HeapSize for web_time::Instant {
    fn heap_size(&self) -> usize {
        0
    }
}

/// A raw pointer owns nothing: what it points at is its owner's.
impl<T: ?Sized> HeapSize for *const T {
    fn heap_size(&self) -> usize {
        0
    }
}

impl<T: ?Sized> HeapSize for *mut T {
    fn heap_size(&self) -> usize {
        0
    }
}

/// A matrix of dynamic size stores its entries on the heap.
impl<T: na::Scalar, R: na::Dim, C: na::Dim> HeapSize
    for na::Matrix<T, R, C, na::VecStorage<T, R, C>>
{
    fn heap_size(&self) -> usize {
        self.data.as_vec().capacity() * size_of::<T>()
    }
}

impl<A: HeapSize, B: HeapSize, C: HeapSize> HeapSize for (A, B, C) {
    fn heap_size(&self) -> usize {
        self.0.heap_size() + self.1.heap_size() + self.2.heap_size()
    }
}

impl<T: HeapSize> HeapSize for Option<T> {
    fn heap_size(&self) -> usize {
        self.as_ref().map_or(0, HeapSize::heap_size)
    }
}

impl<T> HeapSize for core::ops::Range<T> {
    fn heap_size(&self) -> usize {
        0
    }
}

impl<T: ?Sized> HeapSize for core::marker::PhantomData<T> {
    fn heap_size(&self) -> usize {
        0
    }
}

impl HeapSize for String {
    fn heap_size(&self) -> usize {
        self.capacity()
    }
}

impl<T: HeapSize> HeapSize for Box<T> {
    fn heap_size(&self) -> usize {
        size_of::<T>() + (**self).heap_size()
    }
}

impl<T: HeapSize> HeapSize for Box<[T]> {
    fn heap_size(&self) -> usize {
        self.len() * size_of::<T>() + self.iter().map(HeapSize::heap_size).sum::<usize>()
    }
}

/// What an `Arc` points at is counted as its holder's; a field whose value
/// another owner holds too is left out of its struct's count.
impl<T: HeapSize> HeapSize for Arc<T> {
    fn heap_size(&self) -> usize {
        size_of::<T>() + (**self).heap_size()
    }
}

impl<T: HeapSize> HeapSize for Vec<T> {
    fn heap_size(&self) -> usize {
        self.capacity() * size_of::<T>() + self.iter().map(HeapSize::heap_size).sum::<usize>()
    }
}

impl<T: HeapSize> HeapSize for VecDeque<T> {
    fn heap_size(&self) -> usize {
        self.capacity() * size_of::<T>() + self.iter().map(HeapSize::heap_size).sum::<usize>()
    }
}

impl<T: HeapSize + Ord> HeapSize for BinaryHeap<T> {
    fn heap_size(&self) -> usize {
        self.capacity() * size_of::<T>() + self.iter().map(HeapSize::heap_size).sum::<usize>()
    }
}

/// The bytes a hash table of `capacity` entries of `entry` bytes allocates:
/// its buckets (the next power of two holding `capacity` at a load of 7/8),
/// each with its entry and one control byte, and a group of control bytes
/// past the end.
pub fn hash_table_size(capacity: usize, entry: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let buckets = if capacity < 8 {
        (capacity + 1).next_power_of_two()
    } else {
        (capacity * 8 / 7).next_power_of_two()
    };
    buckets * (entry + 1) + 16
}

impl<K: HeapSize, V: HeapSize> HeapSize for parry::utils::hashmap::HashMap<K, V> {
    fn heap_size(&self) -> usize {
        hash_table_size(self.capacity(), size_of::<(K, V)>())
            + self
                .iter()
                .map(|(k, v)| k.heap_size() + v.heap_size())
                .sum::<usize>()
    }
}

impl<K: HeapSize> HeapSize for parry::utils::hashset::HashSet<K> {
    fn heap_size(&self) -> usize {
        hash_table_size(self.capacity(), size_of::<K>())
            + self.iter().map(HeapSize::heap_size).sum::<usize>()
    }
}

impl<V: HeapSize> HeapSize for parry::utils::VecMap<V> {
    fn heap_size(&self) -> usize {
        self.capacity() * size_of::<Option<V>>()
            + self.values().map(HeapSize::heap_size).sum::<usize>()
    }
}

impl HeapSize for parry::partitioning::BvhWorkspace {
    fn heap_size(&self) -> usize {
        self.heap_memory_size()
    }
}

impl HeapSize for parry::query::ContactManifoldsWorkspace {
    fn heap_size(&self) -> usize {
        size_of_val(&*self.0) + self.0.heap_memory_size()
    }
}

impl HeapSize for parry::partitioning::Bvh {
    fn heap_size(&self) -> usize {
        self.heap_memory_size()
    }
}

/// The bytes a B-tree of `len` entries of `entry` bytes allocates: leaves of
/// eleven entries, each about two thirds full, with their node headers.
pub fn btree_size(len: usize, entry: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let nodes = (len * 3).div_ceil(22).max(1);
    nodes * (11 * entry + 16)
}

impl<K: HeapSize, V: HeapSize> HeapSize for BTreeMap<K, V> {
    fn heap_size(&self) -> usize {
        btree_size(self.len(), size_of::<(K, V)>())
            + self
                .iter()
                .map(|(k, v)| k.heap_size() + v.heap_size())
                .sum::<usize>()
    }
}

impl<K: HeapSize> HeapSize for BTreeSet<K> {
    fn heap_size(&self) -> usize {
        btree_size(self.len(), size_of::<K>()) + self.iter().map(HeapSize::heap_size).sum::<usize>()
    }
}

/// The heap of a vector whose items own no heap, of a type without
/// [`HeapSize`].
pub fn vec_of_plain<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

/// `HeapSize` for a struct, counted as the sum of the fields named before
/// `;`, with the fields named after it left out (handles, shared values,
/// values that own no heap of a type without `HeapSize`). Every field must be
/// named in one list or the other, so a field added to the struct is a
/// compile error here until it is counted or left out by name.
macro_rules! heap_size_fields {
    ($ty:ident $(<$($g:ident),*>)? {
        $($(#[$cm:meta])* $field:ident),* $(,)? ;
        $($(#[$sm:meta])* $skip:ident),* $(,)?
    }) => {
        impl$(<$($g: $crate::data::heap_size::HeapSize),*>)? $crate::data::heap_size::HeapSize for $ty$(<$($g),*>)? {
            #[allow(unused_variables, unused_mut)]
            fn heap_size(&self) -> usize {
                let $ty { $($(#[$cm])* $field,)* $($(#[$sm])* $skip: _,)* } = self;
                let mut bytes = 0;
                $($(#[$cm])* { bytes += $crate::data::heap_size::HeapSize::heap_size($field); })*
                bytes
            }
        }
    };
}
pub(crate) use heap_size_fields;

impl HeapSize for crate::geometry::PairContacts {
    fn heap_size(&self) -> usize {
        match self {
            Self::Rigid(contacts) => contacts.heap_size(),
            Self::Soft {
                touching: _,
                candidates,
            } => candidates.heap_size(),
        }
    }
}

/// The contact manifolds parry builds: each manifold's points and the solver
/// contacts the narrow phase keeps on its data, at their capacity.
impl HeapSize for crate::geometry::ContactManifold {
    fn heap_size(&self) -> usize {
        self.points.capacity()
            * size_of::<crate::geometry::TrackedContact<crate::geometry::ContactData>>()
            + self.data.solver_contacts.heap_size()
    }
}
