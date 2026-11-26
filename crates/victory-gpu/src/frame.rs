//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Tracks whether the title has entered 3D rendering (`draws >= 100`) and
/// whether the current frame is a 3D frame vs a light menu/loading frame.
/// Uncapping only after 3D starts avoids 1,000+ FPS boot/loading spin that
/// starves asset streaming and breaks intro video/menu timing.
static IN_3D: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_DRAWS: AtomicU64 = AtomicU64::new(0);

/// Called once per presented frame with the draw count of that frame.
pub(crate) fn note_frame_draws(draws: u64) {
    LAST_DRAWS.store(draws, Ordering::Relaxed);
    if draws >= 100 {
        IN_3D.store(true, Ordering::Relaxed);
    }
}

/// True when the title is actively rendering 3D gameplay (not boot, video,
/// loading, or pause menus).
pub(crate) fn in_3d_gameplay() -> bool {
    IN_3D.load(Ordering::Relaxed) && LAST_DRAWS.load(Ordering::Relaxed) >= 100
}

/// Target FPS cap override for 3D gameplay:
/// - `VICTORY_FPS_CAP=0` (or `VICTORY_UNCAP_FPS=1`, default in non-test builds):
///   `Some(0)` — completely uncapped in 3D gameplay (menus/pause capped at 60 FPS;
///   initial boot/loading keeps native pacing so streaming never starves).
/// - `VICTORY_FPS_CAP=<N>` (`N >= 1`): caps 3D gameplay at `N` FPS.
/// - `VICTORY_UNCAP_FPS=0`: `None` — honor the title's requested interval (30 FPS).
pub(crate) fn fps_cap() -> Option<u32> {
    static CAP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(v) = std::env::var("VICTORY_FPS_CAP")
            && let Ok(n) = v.trim().parse::<u32>()
        {
            return Some(n);
        }
        match std::env::var("VICTORY_UNCAP_FPS").as_deref() {
            Ok("0") => None,
            Ok("1") => Some(0),
            _ => {
                #[cfg(test)]
                {
                    None
                }
                #[cfg(not(test))]
                {
                    Some(0)
                }
            }
        }
    })
}

fn effective_interval(requested: Duration, cap: Option<u32>) -> Option<Duration> {
    match cap {
        None => Some(requested),
        Some(0) => None,
        Some(fps) => Some(Duration::from_micros(1_000_000 / u64::from(fps.max(1)))),
    }
}

/// Active interval override right now:
/// - Before 3D world entry (boot/video/initial load): `Some(requested)` (safe native pacing).
/// - In 3D gameplay (`LAST_DRAWS >= 100`): user's `fps_cap()` (`None` = uncapped).
/// - In pause/in-game menus after 3D entry (`LAST_DRAWS < 100`): smooth 60 FPS (`SIXTIETH`)
///   so menus never coil-whine at 1,000 FPS.
fn active_interval(requested: Duration, cap: Option<u32>, in_3d: bool, last_draws: u64) -> Option<Duration> {
    if !in_3d {
        return Some(requested);
    }
    if last_draws < 100 {
        return match cap {
            None => Some(requested),
            Some(0) => Some(SIXTIETH),
            Some(fps) => Some(Duration::from_micros(1_000_000 / u64::from(fps.clamp(1, 60)))),
        };
    }
    effective_interval(requested, cap)
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    match fps_cap() {
        Some(0) => tracing::info!(?interval, "frame interval (3D gameplay uncapped via VICTORY_FPS_CAP=0)"),
        Some(fps) => tracing::info!(?interval, fps, "frame interval (3D gameplay cap via VICTORY_FPS_CAP)"),
        None => tracing::info!(?interval, "frame interval"),
    }
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// For tests of what is done once a frame.
#[cfg(test)]
pub(crate) fn test_advance() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let Some(active) = active_interval(
        c.interval,
        fps_cap(),
        IN_3D.load(Ordering::Relaxed),
        LAST_DRAWS.load(Ordering::Relaxed),
    ) else {
        let tick = last(kind).load(Ordering::Relaxed) + 1;
        return (tick, Duration::ZERO);
    };
    let elapsed = c.start.elapsed().as_nanos();
    let interval = active.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
    )
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    let origin = kind == ORIGIN;
    let (mut tick, mut wait) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (run 58: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    // `VICTORY_LATE_WAITS=1` sleeps to the next tick, as before.
    static SLEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SLEEP.get_or_init(|| std::env::var_os("VICTORY_LATE_WAITS").is_some_and(|v| v == "1"))
        && limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let _called = crate::timeline::span("the title's frame wait");
    let hr = if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        TIMEOUT
    } else {
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_end_on_ticks_and_count_frames() {
        let null = std::ptr::null();
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut first = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut first), S_OK);
        let before = Instant::now();
        let mut second = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut second), S_OK);
        assert!(second > first);
        // At the tick, not at the time-out (a busy PC may wake it late).
        assert!(before.elapsed() <= Duration::from_millis(500));
        assert_eq!(wait(null, 0, 0, std::ptr::null(), 0, &mut second), TIMEOUT);
        // Tokens count frames, a frame started early on a time-out too.
        let mut early = 0;
        let flags = TOKEN_ON_TIMEOUT;
        assert_eq!(
            wait(null, 0, 0, std::ptr::null(), flags, &mut early),
            TIMEOUT
        );
        let mut next = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut next), S_OK);
        assert!(early == second + 1 && next == early + 1);
        assert!(LAST[0].load(Ordering::Relaxed) >= 2);

        // The title's loop (the clock is global, so in the same test): an
        // origin poll that times out (and starts the frame), then a
        // blocking flip wait. Each flip takes its own tick.
        const FLIP: u32 = 2;
        // (The ticks are far apart, and it may take a few tries: a busy PC
        // wakes a wait tens of milliseconds late at times.)
        assert_eq!(set_interval(null, null, 60_000, 3, 0), S_OK);
        let mut token = 0;
        let mut four = || -> Vec<u64> {
            (0..4)
                .map(|_| {
                    let _ = wait(null, 0, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut token);
                    assert_eq!(
                        wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token),
                        S_OK
                    );
                    LAST[2].load(Ordering::Relaxed)
                })
                .collect()
        };
        let mut flips = four();
        for _ in 0..10 {
            if flips.windows(2).all(|w| w[1] == w[0] + 1) {
                break;
            }
            flips = four();
        }
        assert!(flips.windows(2).all(|w| w[1] == w[0] + 1), "{flips:?}");
        // Even when a flip wait begins on the tick another just ended on.
        let (tick, _) = next_tick(FLIP);
        assert!(tick > flips[3]);
    }

    #[test]
    fn effective_interval_uncaps_and_clamps_correctly() {
        let thirty = Duration::from_micros(33_333);
        assert_eq!(effective_interval(thirty, None), Some(thirty));
        assert_eq!(effective_interval(thirty, Some(0)), None);
        assert_eq!(effective_interval(thirty, Some(60)), Some(Duration::from_micros(16_666)));
        assert_eq!(effective_interval(thirty, Some(120)), Some(Duration::from_micros(8_333)));
        // Boot/loading stays at native interval; 3D gameplay uncaps; pause menus cap at 60 FPS.
        assert_eq!(active_interval(thirty, Some(0), false, 10), Some(thirty));
        assert_eq!(active_interval(thirty, Some(0), true, 4500), None);
        assert_eq!(active_interval(thirty, Some(0), true, 12), Some(SIXTIETH));
    }
}
