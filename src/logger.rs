/*
 * Copyright(c) 2025 UT-Battelle, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
//! File logging and optional performance profiling for ORMATEX.
//!
//! Provides [`init_logger`], which starts a `flexi_logger` file logger that
//! collects the `log` crate messages emitted by the integrators. It is enabled
//! from python through the `logging=True` keyword of the rust integrate wrapper.
//!
//! Enable the `perflog` Cargo feature to collect process-wide timings and event
//! counts independently of file logging. Use constant string labels. Sites with
//! the same label and kind share a counter. Timings include nested operations;
//! overlapping regions and parallel work can add up to more than wall time.
//!
//! ```
//! use ormatex::{perflog, perfcount};
//! use ormatex::logger::{print_perflog, reset_perflog};
//!
//! reset_perflog();
//! {
//!     perflog!("solve"); // time the rest of this scope
//!     let values = perflog!("setup", vec![1.0, 2.0]);
//!     perfcount!("entries", values.len());
//!     perfcount!("steps");
//!     assert_eq!(values.len(), 2);
//! }
//! print_perflog();
//! ```
use flexi_logger::{FileSpec, Logger, LoggerHandle, WriteMode};
use std::time::Duration;

/// Initialize the file logger.
///
/// Starts a logger at level `info` that writes to the file `ormatex_rs.log`
/// (no timestamp in the file name) in the default `flexi_logger` output
/// directory, which is the current working directory. Writes are buffered and
/// flushed periodically. The first message logged is `ORMATEX Log`.
///
/// # Returns
///
/// The [`LoggerHandle`]. Keep it alive for as long as logging is needed;
/// dropping it shuts the logger down.
///
/// # Panics
///
/// Panics if the logger configuration is invalid or the logger cannot be
/// started, for example if a global logger is already installed or the log file
/// cannot be created.
pub fn init_logger() -> LoggerHandle {
    let logger = Logger::try_with_str("info")
        .unwrap()
        .log_to_file(
            FileSpec::default()
                .basename("ormatex_rs")
                .suppress_timestamp()
                .suffix("log"),
        )
        .write_mode(WriteMode::BufferAndFlush)
        .start()
        .unwrap();
    log::info!("ORMATEX Log");
    logger
}

/// One row of a [`perflog_snapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerfStat {
    /// Region or event label.
    pub name: &'static str,
    /// Sum of timed operation counts (one per region by default) or event increments.
    pub count: u64,
    /// Cumulative inclusive wall time, or `None` for count-only events.
    pub total: Option<Duration>,
}

#[cfg(feature = "perflog")]
mod perf {
    use super::PerfStat;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Kind {
        Timer,
        Event,
    }

    #[derive(Default)]
    struct Counter {
        count: AtomicU64,
        nanos: AtomicU64,
    }

    // Only registration, snapshots and resets need the registry lock. Entries
    // stay registered across resets so cached sites always point to live data.
    type Registry = BTreeMap<(&'static str, Kind), Arc<Counter>>;
    static GLOBAL_PERF_LOG: Mutex<Registry> = Mutex::new(BTreeMap::new());

    fn registry() -> std::sync::MutexGuard<'static, Registry> {
        GLOBAL_PERF_LOG
            .lock()
            .unwrap_or_else(|err| err.into_inner())
    }

    fn register(name: &'static str, kind: Kind) -> Arc<Counter> {
        registry().entry((name, kind)).or_default().clone()
    }

    impl Counter {
        fn record(&self, elapsed: Duration, count: u64) {
            self.nanos.fetch_add(elapsed.as_nanos() as u64, Relaxed);
            self.count.fetch_add(count, Relaxed);
        }
    }

    /// Each macro expansion owns a static site. Only the first use looks up
    /// the label and clones the Arc; subsequent calls borrow the same counter.
    pub struct Site {
        name: &'static str,
        counter: OnceLock<Arc<Counter>>,
    }

    impl Site {
        /// Declare a timer or event without touching the registry.
        pub const fn new(name: &'static str) -> Self {
            Self {
                name,
                counter: OnceLock::new(),
            }
        }

        /// Start timing after registration, so setup is excluded.
        pub fn start(&self, count: impl TryInto<u64>) -> PerfGuard<'_> {
            let counter = self
                .counter
                .get_or_init(|| register(self.name, Kind::Timer));
            PerfGuard {
                counter,
                count: count.try_into().unwrap_or(0),
                start: Instant::now(),
            }
        }

        /// Add a batch of events, ignoring increments outside the `u64` range.
        pub fn add(&self, n: impl TryInto<u64>) {
            if let Ok(n) = n.try_into() {
                let counter = self
                    .counter
                    .get_or_init(|| register(self.name, Kind::Event));
                counter.count.fetch_add(n, Relaxed);
            }
        }
    }

    pub struct PerfGuard<'a> {
        counter: &'a Counter,
        count: u64,
        start: Instant,
    }

    impl Drop for PerfGuard<'_> {
        fn drop(&mut self) {
            if self.count > 0 {
                self.counter.record(self.start.elapsed(), self.count);
            }
        }
    }

    /// Record a manually measured duration. Prefer [`crate::perflog!`] for repeated calls.
    pub fn record(name: &'static str, elapsed: Duration) {
        register(name, Kind::Timer).record(elapsed, 1);
    }

    pub(super) fn reset() {
        for counter in registry().values() {
            counter.count.store(0, Relaxed);
            counter.nanos.store(0, Relaxed);
        }
    }

    pub(super) fn snapshot() -> Vec<PerfStat> {
        let mut rows = Vec::new();
        for (&(name, kind), counter) in registry().iter() {
            let count = counter.count.load(Relaxed);
            if count != 0 {
                let total = (kind == Kind::Timer)
                    .then(|| Duration::from_nanos(counter.nanos.load(Relaxed)));
                rows.push(PerfStat { name, count, total });
            }
        }
        rows
    }
}

#[cfg(feature = "perflog")]
#[doc(hidden)]
pub use perf::Site;

#[cfg(feature = "perflog")]
pub use perf::record;

/// No-op when the `perflog` feature is disabled.
#[cfg(not(feature = "perflog"))]
pub fn record(_name: &'static str, _elapsed: Duration) {}

/// Clear process-wide measurements between runs, after all timed work has stopped.
pub fn reset_perflog() {
    #[cfg(feature = "perflog")]
    perf::reset();
}

/// Return nonzero rows sorted by label, or an empty vector without `perflog`.
/// Read after joining workers for consistent totals: counters update independently.
pub fn perflog_snapshot() -> Vec<PerfStat> {
    #[cfg(feature = "perflog")]
    return perf::snapshot();
    #[cfg(not(feature = "perflog"))]
    Vec::new()
}

/// Print inclusive wall times and event counts, if any, to stdout.
pub fn print_perflog() {
    let rows = perflog_snapshot();
    if rows.is_empty() {
        return;
    }
    let width = rows
        .iter()
        .map(|row| row.name.chars().count())
        .max()
        .unwrap()
        .max(32);
    let rule = "-".repeat(width + 46);
    println!("ORMATEX Performance Summary (inclusive wall time)");
    println!("{rule}");
    println!(
        "{:<width$}  {:>12}  {:>14}  {:>14}",
        "Region", "Count", "Average", "Total"
    );
    println!("{rule}");
    for PerfStat { name, count, total } in rows {
        if let Some(total) = total {
            let avg = total.div_f64(count as f64);
            println!("{name:<width$}  {count:>12}  {avg:>14.3?}  {total:>14.3?}");
        } else {
            println!("{name:<width$}  {count:>12}  {:>14}  {:>14}", "—", "—");
        }
    }
    println!("{rule}");
}

/// Time the rest of a scope (`perflog!("solve");`) or an expression
/// (`perflog!("step", step())`). The label must be a constant `&'static str`.
/// Use `perflog!("term", count = 2)` or `perflog!("term", count = 2, pair())`
/// to record elapsed time once for two operations. The average is per operation.
/// Counts are evaluated on entry; zero or invalid counts skip the measurement.
/// Scope exit records elapsed time even on `?`, `return`, `break` or unwinding.
#[cfg(feature = "perflog")]
#[macro_export]
macro_rules! perflog {
    ($name:expr $(,)?) => {
        $crate::perflog!($name, count = 1u64);
    };
    ($name:expr, count = $count:expr $(,)?) => {
        let _perf_guard = {
            static SITE: $crate::logger::Site = $crate::logger::Site::new($name);
            SITE.start($count)
        };
    };
    ($name:expr, count = $count:expr, $code:expr $(,)?) => {{
        $crate::perflog!($name, count = $count);
        $code
    }};
    ($name:expr, $code:expr $(,)?) => {{
        $crate::perflog!($name);
        $code
    }};
}

/// Time a scope or expression with the `perflog` feature. Otherwise only the
/// supplied expression is evaluated. See [`crate::logger`].
#[cfg(not(feature = "perflog"))]
#[macro_export]
macro_rules! perflog {
    ($name:expr $(,)?) => {};
    ($name:expr, count = $count:expr $(,)?) => {};
    ($name:expr, count = $count:expr, $code:expr $(,)?) => {
        $code
    };
    ($name:expr, $code:expr $(,)?) => {
        $code
    };
}

/// Count an event once or add a batch of occurrences. Use a constant string
/// label and a nonnegative integer increment, e.g. `perfcount!("iterations", n)`.
#[cfg(feature = "perflog")]
#[macro_export]
macro_rules! perfcount {
    ($name:expr $(,)?) => {
        $crate::perfcount!($name, 1u64)
    };
    ($name:expr, $n:expr $(,)?) => {{
        static SITE: $crate::logger::Site = $crate::logger::Site::new($name);
        SITE.add($n);
    }};
}

/// Count events with the `perflog` feature. Otherwise neither argument is evaluated.
#[cfg(not(feature = "perflog"))]
#[macro_export]
macro_rules! perfcount {
    ($name:expr $(, $n:expr)? $(,)?) => {
        ()
    };
}

#[cfg(test)]
mod tests {
    use super::{perflog_snapshot, reset_perflog};

    #[cfg(feature = "perflog")]
    #[test]
    fn perflog_tracks_early_exits_and_shared_sites_across_resets() {
        // Other unit tests can record numerical operations concurrently.
        fn test_rows() -> Vec<super::PerfStat> {
            perflog_snapshot()
                .into_iter()
                .filter(|row| row.name.starts_with("test."))
                .collect()
        }

        fn attempt() -> Result<(), ()> {
            perflog!("test.attempt");
            perflog!("test.fallible", Err(())?);
            Ok(())
        }

        assert_eq!(attempt(), Err(()));
        let rows = test_rows();
        assert_eq!(
            rows.iter().map(|r| r.name).collect::<Vec<_>>(),
            ["test.attempt", "test.fallible"]
        );
        assert!(rows.iter().all(|r| r.count == 1 && r.total.is_some()));

        let arnoldi_count = || {
            perflog_snapshot()
                .iter()
                .find(|row| row.name == "arnoldi.inner_lop")
                .map_or(0, |row| row.count)
        };
        let before = arnoldi_count();
        let a = faer::Mat::<f64>::identity(2, 2);
        let b = faer::mat![[1.0], [0.0]];
        let (_, _, steps) = crate::arnoldi::arnoldi_lop(&a, 1.0, b.as_ref(), 2, 2);
        assert_eq!(steps, 1); // The first iteration ends in happy breakdown.
        assert!(arnoldi_count() > before);

        reset_perflog();
        {
            perflog!("test.term");
            perflog!("test.term", count = 2);
            assert_eq!(perflog!("test.term", count = 2usize, 42), 42);
            perflog!("test.skipped", count = 0);
        }
        let rows = test_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].name, rows[0].count), ("test.term", 5));
        assert!(rows[0].total.is_some());

        for workers in [4, 1] {
            reset_perflog();
            assert!(test_rows().is_empty());
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        for i in 0..100 {
                            let result = perflog!("test.work", {
                                perfcount!("test.items");
                                perfcount!("test.items", 2usize);
                                i + 1
                            });
                            assert_eq!(result, i + 1);
                        }
                    });
                }
            });
            let rows = test_rows();
            assert_eq!(rows.len(), 2);
            assert_eq!((rows[0].name, rows[0].count), ("test.items", 300 * workers));
            assert_eq!(rows[0].total, None);
            assert_eq!((rows[1].name, rows[1].count), ("test.work", 100 * workers));
            assert!(rows[1].total.is_some());
        }
    }

    #[cfg(not(feature = "perflog"))]
    #[test]
    fn disabled_profiling_runs_only_the_instrumented_code() {
        reset_perflog();
        perflog!("scope");
        perflog!("pair", count = panic!("disabled weight evaluated"));
        let mut calls = 0;
        let result = perflog!("work", {
            calls += 1;
            42
        });
        perfcount!("items", panic!("disabled count evaluated"));
        assert_eq!(perflog!("pair", count = panic!(), result), 42);
        assert_eq!((calls, result), (1, 42));
        assert!(perflog_snapshot().is_empty());
    }
}
