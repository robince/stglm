use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub(crate) struct TimingGuard {
    start: Instant,
}

impl TimingGuard {
    pub(crate) fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    pub(crate) fn log(&self, stage: &str, detail: impl AsRef<str>) {
        if timing_enabled() {
            eprintln!(
                "[stglm timing] {stage}: {:.3} ms ({})",
                self.start.elapsed().as_secs_f64() * 1_000.0,
                detail.as_ref()
            );
        }
    }
}

/// Check STGLM_TIMING env var each time (no caching) so that MATLAB's
/// `setenv` takes effect even after the MEX has been loaded.
pub(crate) fn timing_enabled() -> bool {
    match std::env::var("STGLM_TIMING") {
        Ok(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            matches!(normalized.as_str(), "1" | "true" | "yes" | "on")
        }
        Err(_) => false,
    }
}

// Keep the old name as an alias for callers that import `enabled`.
pub(crate) use timing_enabled as enabled;

// ---------------------------------------------------------------------------
// File-based debug logging
//
// Set STGLM_DEBUG_LOG to a file path (e.g. /tmp/stglm_debug.log) to enable
// detailed step-by-step logging with timestamps. Each log line is flushed
// immediately so the last entry visible in the file indicates exactly where
// execution stalled.
// ---------------------------------------------------------------------------

static DEBUG_START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
static DEBUG_FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
static DEBUG_INIT: std::sync::Once = std::sync::Once::new();

fn debug_file() -> &'static Mutex<Option<std::fs::File>> {
    DEBUG_INIT.call_once(|| {
        DEBUG_START.get_or_init(Instant::now);
        if let Ok(path) = std::env::var("STGLM_DEBUG_LOG") {
            let path = path.trim();
            if !path.is_empty() {
                if let Ok(file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    *DEBUG_FILE.lock().unwrap() = Some(file);
                }
            }
        }
    });
    &DEBUG_FILE
}

pub(crate) fn debug_enabled() -> bool {
    debug_file().lock().unwrap().is_some()
}

#[allow(dead_code)]
pub(crate) fn debug_log(message: &str) {
    let guard = debug_file().lock().unwrap();
    if let Some(file) = guard.as_ref() {
        let elapsed = DEBUG_START
            .get()
            .map(|s| s.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let mut file = file;
        let _ = writeln!(file, "[{elapsed:>10.3}s] {message}");
        let _ = file.flush();
    }
}

pub(crate) fn debug_log_fmt(args: std::fmt::Arguments<'_>) {
    let guard = debug_file().lock().unwrap();
    if let Some(file) = guard.as_ref() {
        let elapsed = DEBUG_START
            .get()
            .map(|s| s.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let mut file = file;
        let _ = write!(file, "[{elapsed:>10.3}s] ");
        let _ = file.write_fmt(args);
        let _ = writeln!(file);
        let _ = file.flush();
    }
}

macro_rules! stglm_debug {
    ($($arg:tt)*) => {
        if $crate::timing::debug_enabled() {
            $crate::timing::debug_log_fmt(format_args!($($arg)*));
        }
    };
}

pub(crate) use stglm_debug;
