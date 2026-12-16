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
//! File logging setup for ORMATEX.
//!
//! Provides [`init_logger`], which starts a `flexi_logger` file logger that
//! collects the `log` crate messages emitted by the integrators. It is enabled
//! from python through the `logging=True` keyword of the rust integrate wrapper.
use flexi_logger::{FileSpec, Logger, LoggerHandle, WriteMode};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};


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


/// Holds runtime performance statistics
#[derive(Default)]
struct PerfStat {
    /// Number of times an function was called
    count: u64,
    /// Total cumulative runtime
    total: Duration,
}

/// Global thread-safe runtime statistics HashMap.
///
/// This is intended as a lightweight profiling tool for use within
/// the ORMATEX crate.
static GLOBAL_PERF_LOG: LazyLock<Mutex<HashMap<&'static str, PerfStat>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Add a record to GLOBAL_PERF_LOG
pub fn record(name: &'static str, elapsed: Duration) {
    let mut map = GLOBAL_PERF_LOG.lock().unwrap();
    let entry = map.entry(name).or_default();
    entry.count += 1;
    entry.total += elapsed;
}

/// Prints the GLOBAL_PERF_LOG in a formatted table
pub fn print_perflog() {
    let map = GLOBAL_PERF_LOG.lock().unwrap();
    let mut entries: Vec<_> = map.iter().collect();
    // Sort by the first 4 characters (handles UTF-8 and short strings safely)
    entries.sort_by_key(|(k, _)| k.chars().take(4).collect::<String>());
    for (name, s) in entries {
        let avg = s.total / s.count as u32;
        println!(
            "{:<20} | count: {:<5} | avg: {:?} | total: {:?}",
            name, s.count, avg, s.total
        );
    }
}

/// Macro to add walltime logging to a funciton call
/// or code block for performance profiling and debugging.
///
/// Example use for a single fn call:
///
///    for _ in 0..10 {
///        perflog!("module.fn_name", long_running_fn());
///    }
///    print_summary();
///
/// Example use to track runtime of a code block:
///
///    perflog!("module.logic_block_name", {
///    fn_call_1();
///    fn_call_2();
///    fn_call_3();
///    });
///
#[macro_export]
macro_rules! perflog {
    ($name:expr, $code:expr) => {{
        let start = Instant::now();
        let result = $code;
        record($name, start.elapsed());
        result
    }};
}
