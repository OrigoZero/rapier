use crate::counters::Timer;
use core::fmt::{Display, Formatter, Result};

/// Performance counters related to continuous collision detection (CCD).
#[derive(Default, Clone, Copy, Debug)]
pub struct CCDCounters {
    /// The number of substeps actually performed by the CCD resolution.
    ///
    /// This is zero for the steps where the CCD didn't need to act (no CCD-enabled body moving
    /// fast enough).
    pub num_substeps: usize,
    /// The total time spent for TOI computation in the CCD resolution.
    pub toi_computation_time: Timer,
    /// The total time spent for force computation and integration in the CCD resolution.
    pub solver_time: Timer,
    /// The total time spent by the broad-phase in the CCD resolution.
    pub broad_phase_time: Timer,
    /// The total time spent by the narrow-phase in the CCD resolution.
    pub narrow_phase_time: Timer,
    /// The colliders of fast kinematic bodies the kinematic sweeps swept.
    pub kinematic_colliders_swept: usize,
    /// The broad-phase leaves those sweeps visited looking for dynamic bodies to strike.
    pub kinematic_leaves_visited: usize,
    /// The colliders scanned to rebuild the list of fixed targets the fast bodies sweep.
    pub fixed_target_scans: usize,
}
crate::data::heap_size::heap_size_fields!(CCDCounters {
    num_substeps,
    toi_computation_time,
    solver_time,
    broad_phase_time,
    narrow_phase_time,
    kinematic_colliders_swept,
    kinematic_leaves_visited,
    fixed_target_scans,
    ;
});

impl CCDCounters {
    /// Creates a new counter initialized to zero.
    pub fn new() -> Self {
        CCDCounters {
            num_substeps: 0,
            toi_computation_time: Timer::new(),
            solver_time: Timer::new(),
            broad_phase_time: Timer::new(),
            narrow_phase_time: Timer::new(),
            kinematic_colliders_swept: 0,
            kinematic_leaves_visited: 0,
            fixed_target_scans: 0,
        }
    }

    /// Resets this counter to 0.
    pub fn reset(&mut self) {
        self.num_substeps = 0;
        self.toi_computation_time.reset();
        self.solver_time.reset();
        self.broad_phase_time.reset();
        self.narrow_phase_time.reset();
        self.kinematic_colliders_swept = 0;
        self.kinematic_leaves_visited = 0;
        self.fixed_target_scans = 0;
    }

    /// Adds the work counts of `work` to these counters.
    pub fn add_work(&mut self, work: CcdWork) {
        self.kinematic_colliders_swept += work.kinematic_colliders_swept;
        self.kinematic_leaves_visited += work.kinematic_leaves_visited;
        self.fixed_target_scans += work.fixed_target_scans;
    }
}

/// What the continuous passes did, counted as the work they ran: see [`CCDCounters`].
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CcdWork {
    /// The colliders of fast kinematic bodies the kinematic sweeps swept.
    pub kinematic_colliders_swept: usize,
    /// The broad-phase leaves those sweeps visited.
    pub kinematic_leaves_visited: usize,
    /// The colliders scanned to rebuild the fixed-target list.
    pub fixed_target_scans: usize,
}
crate::data::heap_size::heap_size_fields!(CcdWork {
    kinematic_colliders_swept,
    kinematic_leaves_visited,
    fixed_target_scans,
    ;
});

impl Display for CCDCounters {
    fn fmt(&self, f: &mut Formatter) -> Result {
        writeln!(f, "Number of substeps: {}", self.num_substeps)?;
        writeln!(f, "TOI computation time: {}", self.toi_computation_time)?;
        writeln!(f, "Constraints solver time: {}", self.solver_time)?;
        writeln!(f, "Broad-phase time: {}", self.broad_phase_time)?;
        writeln!(f, "Narrow-phase time: {}", self.narrow_phase_time)?;
        writeln!(f, "Kinematic colliders swept: {}", self.kinematic_colliders_swept)?;
        writeln!(f, "Kinematic sweep leaves visited: {}", self.kinematic_leaves_visited)?;
        writeln!(f, "Fixed-target scans: {}", self.fixed_target_scans)
    }
}
