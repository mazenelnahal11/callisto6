//! Diagnostics: which host copies' bytes cross the bus, and which way: per
//! copy (title address, bytes) what was sent up and what shaders wrote that
//! was fetched, a frame; and how many different 64 KiB pieces of it. Every
//! five seconds, the eight that move most. For placing resources: a copy whose
//! pieces are fetched every frame and never sent up is written by shaders
//! alone, and nobody but shaders may read it.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

/// Whether runtime per-buffer traffic profiling is enabled (`VICTORY_TRAFFIC=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics")
            || std::env::var_os("VICTORY_TRAFFIC").is_some_and(|v| v == "1")
    })
}

/// Of a copy, each way (up, fetched, refresh): bytes, pieces (64 KiB), and tags.
#[derive(Default)]
struct Moved {
    bytes: [u64; 3],
    pieces: [HashSet<u32>; 3],
    carded: bool,
    window: bool,
}

pub(crate) const UP: usize = 0;
pub(crate) const FETCHED: usize = 1;
pub(crate) const REFRESH: usize = 2;

static MOVED: Mutex<Option<HashMap<(u64, u64), Moved>>> = Mutex::new(None);

/// Offsets `ranges` of the copy of `span` (title address, bytes) went `way`.
pub(crate) fn moved(
    way: usize,
    span: (u64, u64),
    carded: bool,
    window: bool,
    ranges: impl Iterator<Item = (usize, usize)>,
) {
    if !on() {
        return;
    }
    let mut all = MOVED.lock().unwrap_or_else(|e| e.into_inner());
    let m = all.get_or_insert_with(Default::default).entry(span).or_default();
    m.carded |= carded;
    m.window |= window;
    // (Thousands of runs lie in one piece, one after the other.)
    let mut last = u32::MAX;
    for (from, to) in ranges.filter(|r| r.0 < r.1) {
        m.bytes[way] += (to - from) as u64;
        let (first, end) = ((from >> 16) as u32, ((to - 1) >> 16) as u32);
        if (first, end) != (last, last) {
            m.pieces[way].extend(first..=end);
        }
        last = end;
    }
}

fn mem_tag(start: u64, len: u64) -> &'static str {
    match crate::inplace::cover(start as usize, len as usize) {
        crate::inplace::Cover::Run(..) => "view-run",
        crate::inplace::Cover::Scattered => "view-scat",
        crate::inplace::Cover::Holes => "view-hole",
        crate::inplace::Cover::None => {
            if crate::inplace::private_whole(start as usize, len as usize) {
                "priv-whole"
            } else {
                "priv-part/other"
            }
        }
    }
}

/// For the log, over `frames` frames.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let all = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_by_key(|(_, m)| std::cmp::Reverse(m.bytes[0] + m.bytes[1] + m.bytes[2]));
    let mb = |b: u64| b as f64 / 1e6 / frames.max(1.0);
    let sum = |way: usize| all.iter().map(|(_, m)| m.bytes[way]).sum::<u64>();
    // Copies that only move one way.
    let only = |way: usize| all.iter().filter(|(_, m)| m.bytes[1 - way] == 0).map(|(_, m)| m.bytes[way]).sum::<u64>();
    tracing::info!(
        "landings in title memory looked at by refreshes per frame (VICTORY_LAND_ECHO=0: sent up): {:.1} MB held already and left, \
         {:.1} MB the title's too",
        mb(crate::shadow::ECHO[0].swap(0, std::sync::atomic::Ordering::Relaxed)),
        mb(crate::shadow::ECHO[1].swap(0, std::sync::atomic::Ordering::Relaxed)),
    );
    tracing::info!(
        "TRAFFIC per frame: refresh {:.1} MB, card_up {:.1} MB ({:.1} up-only), fetched {:.1} MB ({:.1} fetch-only), {} copies; top 16:",
        mb(sum(REFRESH)),
        mb(sum(UP)),
        mb(only(UP)),
        mb(sum(FETCHED)),
        mb(only(FETCHED)),
        all.len()
    );
    for ((start, len), m) in all.into_iter().take(16) {
        let both = m.pieces[0].intersection(&m.pieces[1]).count();
        let ref_fetch = m.pieces[2].intersection(&m.pieces[1]).count();
        tracing::info!(
            "  {start:#x}+{len:#x} ({:.1}MB) [{}|{}|{}]: ref={:.2}MB ({}p) up={:.2}MB ({}p) fetch={:.2}MB ({}p) both_up_f={both} both_ref_f={ref_fetch}",
            len as f64 / 1048576.0,
            if m.carded { "card" } else { "shared" },
            if m.window { "win" } else { "buf" },
            mem_tag(start, len),
            mb(m.bytes[2]),
            m.pieces[2].len(),
            mb(m.bytes[0]),
            m.pieces[0].len(),
            mb(m.bytes[1]),
            m.pieces[1].len(),
        );
    }
}
