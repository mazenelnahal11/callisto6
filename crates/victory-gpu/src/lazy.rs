//! Lazy GPU-resident buffer engine (`VICTORY_LAZY_GPU=1`, on by default; `=0`
//! disables).
//!
//! Inspired by console emulators (RPCS3 / shadPS4 / Xenia) for unified-memory
//! titles running on discrete PC GPUs: most shader-written GPU buffers
//! (skinned vertices, particles, light clusters, visibility & culling buffers)
//! are never read by the title's CPU. Eagerly downloading 60+ MB/frame from
//! VRAM to RAM and merging dwords back every frame is the largest CPU/PCIe
//! bottleneck on PC.
//!
//! Instead, for eligible 64 KiB blocks inside large card-resident buffers
//! (`>= 256 KiB`), we keep the authoritative bytes in VRAM and mark the
//! title's CPU mapping `PAGE_NOACCESS` without downloading them:
//! - If the title's CPU never touches the block, it incurs **zero** PCIe
//!   readback, **zero** CPU diff/merge, and **zero** re-upload on the next
//!   frame.
//! - On the very first CPU read or write to any byte in that 64 KiB block,
//!   our VEH handler (`crate::watch`) calls [`on_fault`], which synchronously
//!   fetches the exact 64 KiB from VRAM into both the copy's CPU staging buffer
//!   and title memory, restores `PAGE_READWRITE`, and **permanently promotes**
//!   the block to `CPU_HOT` so it stays on the normal eager copy-back path with
//!   zero future faults.
//! - Fence / memory-wait addresses, descriptor heaps, DirectStorage / kernel
//!   write targets, and small buffers (`< 256 KiB`) are always pinned `CPU_HOT`.

#![cfg(windows)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    VirtualProtect, VirtualQuery,
};

use crate::shadow::Shadow;

pub(crate) const BLOCK: usize = crate::watch::PAGE; // 64 KiB
const MIN_BUFFER_LEN: u64 = 64 << 10;
/// Number of consecutive GPU shader-write cycles with zero CPU writes before a
/// 64 KiB block is promoted to `LAZY_GPU_RESIDENT` (`PAGE_NOACCESS`). Prevents
/// cold-start fault storms on dynamic CPU/GPU ring buffers during scene load.
/// Number of consecutive pure-GPU writes with zero CPU writes required for a
/// 1st-strike faulted/cooling block to re-enter `LAZY_GPU_RESIDENT` VRAM.
/// A 2nd fault or mismatch permanently pins the block in `HOT_BITS` so truly
/// CPU-read/written buffers never thrash `VirtualProtect` or `LAZY_MAP`.
const COOLDOWN_STREAK: u16 = 256;
/// Number of consecutive GPU `CARD_COMPARE` cycles with zero GPU diffs AND zero
/// CPU writes before proactively promoting an unchanged block inside a declared
/// GPU-written heap to `LAZY_GPU_RESIDENT` so future frames skip hashing it.
/// Must be >1 full frame's worth of submissions (~16-28/frame) so blocks are
/// never proactively promoted mid-frame during the very first 3D frame before
/// cross-queue barrier / fence wait addresses are pinned CPU-hot.
const COLD_UNCHANGED_STREAK: u16 = 96;
/// Number of frames to wait after the first shader-written lazy block appears
/// before enabling proactive zero-compare promotion, ensuring all scene-init
/// fences, cross-queue barriers, and thin-list wait addresses are pinned hot.
const PROACTIVE_WARMUP_FRAMES: u64 = 15;
/// Maximum number of unchanged blocks proactively promoted per frame to prevent
/// any one-time warmup fault hitch on read-only CPU data sharing a GPU heap.
const MAX_PROACTIVE_PER_FRAME: u64 = 64;

/// 3-level wait-free radix index decomposition for 64 KiB block indices
/// (`block = addr >> 16`, covering 128 TiB user VA space: 11 + 8 + 12 = 31 bits).
const RADIX_L0_BITS: usize = 11; // 2048 entries * 64 GiB = 128 TiB
const RADIX_L1_BITS: usize = 8; // 256 entries * 256 MiB = 64 GiB
const RADIX_L2_BITS: usize = 12; // 4096 blocks * 64 KiB = 256 MiB
const RADIX_L0_LEN: usize = 1 << RADIX_L0_BITS;
const RADIX_L1_LEN: usize = 1 << RADIX_L1_BITS;
const RADIX_L2_LEN: usize = 1 << RADIX_L2_BITS;

/// Wait-free lock-free sparse atomic bitset keyed by 64 KiB block index.
/// Reads perform zero locks and zero atomic RMWs (3 pointer loads + 1 atomic load).
struct BitTable {
    l0: Box<[AtomicPtr<[AtomicPtr<[AtomicU64; 64]>; RADIX_L1_LEN]>; RADIX_L0_LEN]>,
}

impl BitTable {
    fn new() -> Self {
        let l0 = vec![0usize; RADIX_L0_LEN]
            .into_iter()
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self { l0 }
    }

    #[inline]
    fn get(&self, block: usize) -> bool {
        let i0 = block >> (RADIX_L1_BITS + RADIX_L2_BITS);
        if i0 >= RADIX_L0_LEN {
            return false;
        }
        let p1 = self.l0[i0].load(Ordering::Acquire);
        if p1.is_null() {
            return false;
        }
        let i1 = (block >> RADIX_L2_BITS) & (RADIX_L1_LEN - 1);
        // SAFETY: L1 tables are leaked for the lifetime of the process once published.
        let p2 = unsafe { (*p1)[i1].load(Ordering::Acquire) };
        if p2.is_null() {
            return false;
        }
        let word = (block >> 6) & 63;
        let bit = 1u64 << (block & 63);
        // SAFETY: L2 chunks are leaked for the lifetime of the process once published.
        unsafe { (*p2)[word].load(Ordering::Acquire) & bit != 0 }
    }

    fn set(&self, block: usize, value: bool) {
        let i0 = block >> (RADIX_L1_BITS + RADIX_L2_BITS);
        if i0 >= RADIX_L0_LEN {
            return;
        }
        let mut p1 = self.l0[i0].load(Ordering::Acquire);
        if p1.is_null() {
            if !value {
                return;
            }
            let fresh: Box<[AtomicPtr<[AtomicU64; 64]>; RADIX_L1_LEN]> = (0..RADIX_L1_LEN)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!());
            let raw = Box::into_raw(fresh);
            match self.l0[i0].compare_exchange(std::ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => p1 = raw,
                Err(existing) => {
                    // SAFETY: `raw` was never published.
                    unsafe { drop(Box::from_raw(raw)) };
                    p1 = existing;
                }
            }
        }
        let i1 = (block >> RADIX_L2_BITS) & (RADIX_L1_LEN - 1);
        // SAFETY: `p1` is a valid leaked L1 table.
        let slot1 = unsafe { &(*p1)[i1] };
        let mut p2 = slot1.load(Ordering::Acquire);
        if p2.is_null() {
            if !value {
                return;
            }
            let fresh = Box::into_raw(Box::new([const { AtomicU64::new(0) }; 64]));
            match slot1.compare_exchange(std::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => p2 = fresh,
                Err(existing) => {
                    // SAFETY: `fresh` was never published.
                    unsafe { drop(Box::from_raw(fresh)) };
                    p2 = existing;
                }
            }
        }
        let word = (block >> 6) & 63;
        let bit = 1u64 << (block & 63);
        // SAFETY: `p2` is a valid leaked L2 chunk.
        let atomic = unsafe { &(*p2)[word] };
        if value {
            atomic.fetch_or(bit, Ordering::Release);
        } else {
            atomic.fetch_and(!bit, Ordering::Release);
        }
    }
}

/// Wait-free lock-free sparse table mapping each 64 KiB block index to its
/// owning `shadow_id` (`0` = not lazy). Allows `is_lazy` and `is_owned_by` to
/// run 100,000+ times/frame across 6 refresh threads with zero `RwLock` or
/// `BTreeMap` contention.
struct OwnerTable {
    l0: Box<[AtomicPtr<[AtomicPtr<[AtomicU64; RADIX_L2_LEN]>; RADIX_L1_LEN]>; RADIX_L0_LEN]>,
}

impl OwnerTable {
    fn new() -> Self {
        let l0 = vec![0usize; RADIX_L0_LEN]
            .into_iter()
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self { l0 }
    }

    #[inline]
    fn get(&self, block: usize) -> u64 {
        let i0 = block >> (RADIX_L1_BITS + RADIX_L2_BITS);
        if i0 >= RADIX_L0_LEN {
            return 0;
        }
        let p1 = self.l0[i0].load(Ordering::Acquire);
        if p1.is_null() {
            return 0;
        }
        let i1 = (block >> RADIX_L2_BITS) & (RADIX_L1_LEN - 1);
        // SAFETY: L1 tables are leaked for the lifetime of the process.
        let p2 = unsafe { (*p1)[i1].load(Ordering::Acquire) };
        if p2.is_null() {
            return 0;
        }
        let i2 = block & (RADIX_L2_LEN - 1);
        // SAFETY: L2 chunks are leaked for the lifetime of the process.
        unsafe { (*p2)[i2].load(Ordering::Acquire) }
    }

    fn set(&self, block: usize, owner_id: u64) {
        let i0 = block >> (RADIX_L1_BITS + RADIX_L2_BITS);
        if i0 >= RADIX_L0_LEN {
            return;
        }
        let mut p1 = self.l0[i0].load(Ordering::Acquire);
        if p1.is_null() {
            if owner_id == 0 {
                return;
            }
            let fresh: Box<[AtomicPtr<[AtomicU64; RADIX_L2_LEN]>; RADIX_L1_LEN]> = (0..RADIX_L1_LEN)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!());
            let raw = Box::into_raw(fresh);
            match self.l0[i0].compare_exchange(std::ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => p1 = raw,
                Err(existing) => {
                    // SAFETY: `raw` was never published.
                    unsafe { drop(Box::from_raw(raw)) };
                    p1 = existing;
                }
            }
        }
        let i1 = (block >> RADIX_L2_BITS) & (RADIX_L1_LEN - 1);
        // SAFETY: `p1` is a valid leaked L1 table.
        let slot1 = unsafe { &(*p1)[i1] };
        let mut p2 = slot1.load(Ordering::Acquire);
        if p2.is_null() {
            if owner_id == 0 {
                return;
            }
            let fresh: Box<[AtomicU64; RADIX_L2_LEN]> = (0..RADIX_L2_LEN)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!());
            let raw = Box::into_raw(fresh);
            match slot1.compare_exchange(std::ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => p2 = raw,
                Err(existing) => {
                    // SAFETY: `raw` was never published.
                    unsafe { drop(Box::from_raw(raw)) };
                    p2 = existing;
                }
            }
        }
        let i2 = block & (RADIX_L2_LEN - 1);
        // SAFETY: `p2` is a valid leaked L2 chunk.
        unsafe { (*p2)[i2].store(owner_id, Ordering::Release) };
    }
}

struct LazyEntry {
    shadow: Arc<Shadow>,
    lo: usize,
    shadow_id: u64,
    /// All virtual 64 KiB block indices aliasing the same physical page
    /// (empty for non-aliased single-view blocks).
    aliases: Vec<usize>,
}

static LAZY_OWNERS: OnceLock<OwnerTable> = OnceLock::new();
static HOT_BITS: OnceLock<BitTable> = OnceLock::new();
/// 1st-strike cooling blocks (faulted once, e.g. during scene load): after
/// `COOLDOWN_STREAK` consecutive pure-GPU writes with zero CPU writes they
/// automatically re-enter VRAM residency (`RETRIED_BITS` is set so a 2nd fault
/// permanently pins them in `HOT_BITS`).
static COOLING_BITS: OnceLock<BitTable> = OnceLock::new();
static RETRIED_BITS: OnceLock<BitTable> = OnceLock::new();
static LAZY_MAP: OnceLock<RwLock<BTreeMap<usize, LazyEntry>>> = OnceLock::new();
static STREAKS: OnceLock<Mutex<HashMap<usize, (u64, u16)>>> = OnceLock::new();
static STRIPES: OnceLock<[Mutex<()>; 64]> = OnceLock::new();
/// Serializes multi-view aliased page protect/materialize transitions so
/// lock ordering never cycles across different stripe indices.
static ALIAS_LOCK: Mutex<()> = Mutex::new(());

/// Title-created D3D12 `DEFAULT` GPU-only heap ranges `(base, end)` that are
/// backed by private `MEM_WRITE_WATCH` memory (no section alias) and safe to
/// keep purely GPU-resident in VRAM with demand fault fallback.
static GPU_ONLY_HEAPS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

pub(crate) fn register_gpu_only_heap(base: usize, len: usize) {
    if len == 0 {
        return;
    }
    let end = base.saturating_add(len);
    let mut heaps = GPU_ONLY_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.push((base, end));
}

pub(crate) fn unregister_gpu_only_heap(base: usize, len: usize) {
    let end = base.saturating_add(len);
    let mut heaps = GPU_ONLY_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = heaps.iter().position(|&r| r == (base, end)) {
        heaps.swap_remove(i);
    }
}

fn is_gpu_only_heap(addr: usize) -> bool {
    let heaps = GPU_ONLY_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

static ACTIVE_BLOCKS: AtomicU64 = AtomicU64::new(0);
static PROMOTED_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Breakdown of CPU-hot promotions by cause:
/// [0] VEH fault (title CPU touched block), [1] pin_hot (kernel/descriptor/fence),
/// [2] materialize_range (copy_mapped/read_into), [3] foreign shadow / overlap.
static PROMOTED_BY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PROACTIVE_PROMOTED: AtomicU64 = AtomicU64::new(0);
static PROACTIVE_START_FRAME: AtomicU64 = AtomicU64::new(0);
static PROACTIVE_FRAME: AtomicU64 = AtomicU64::new(0);
static PROACTIVE_THIS_FRAME: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FETCHES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_UPLOADS: AtomicU64 = AtomicU64::new(0);
static SKIPPED_COMPARES: AtomicU64 = AtomicU64::new(0);
/// Per-reason rejection counters in `try_keep_on_gpu` (reset each frame log):
/// [0] shape/size/unaligned/window, [1] already CPU_HOT, [2] warming streak,
/// [3] multi-view aliased page (>8 views), [4] VirtualQuery/VirtualProtect refused.
static REJECTED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline]
fn streaks() -> &'static Mutex<HashMap<usize, (u64, u16)>> {
    STREAKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Resets the cold-GPU streak for `block` when the title's CPU writes to it.
#[inline]
pub(crate) fn note_cpu_write(block: usize) {
    if !on() {
        return;
    }
    if let Some(map) = STREAKS.get()
        && let Ok(mut guard) = map.try_lock()
    {
        guard.remove(&block);
    }
}

#[inline]
fn lazy_owners() -> &'static OwnerTable {
    LAZY_OWNERS.get_or_init(OwnerTable::new)
}

#[inline]
fn hot_bits() -> &'static BitTable {
    HOT_BITS.get_or_init(BitTable::new)
}

#[inline]
fn cooling_bits() -> &'static BitTable {
    COOLING_BITS.get_or_init(BitTable::new)
}

#[inline]
fn retried_bits() -> &'static BitTable {
    RETRIED_BITS.get_or_init(BitTable::new)
}

#[inline]
fn lazy_map() -> &'static RwLock<BTreeMap<usize, LazyEntry>> {
    LAZY_MAP.get_or_init(|| RwLock::new(BTreeMap::new()))
}

#[inline]
fn stripe(block: usize) -> &'static Mutex<()> {
    let s = STRIPES.get_or_init(|| std::array::from_fn(|_| Mutex::new(())));
    &s[block & 63]
}

/// Whether lazy GPU-resident buffer readback is enabled (`VICTORY_LAZY_GPU=0`
/// disables).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_GPU").is_none_or(|v| v != "0"))
}

/// Whether proactive zero-compare promotion of cold unchanged blocks in
/// declared UAV heaps is enabled (`VICTORY_LAZY_ZERO_COMPARE=0` disables).
pub(crate) fn zero_compare_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on() && std::env::var_os("VICTORY_LAZY_ZERO_COMPARE").is_none_or(|v| v != "0")
    })
}

#[inline]
pub(crate) fn is_lazy(block: usize) -> bool {
    ACTIVE_BLOCKS.load(Ordering::Relaxed) > 0 && lazy_owners().get(block) != 0
}

#[inline]
pub(crate) fn is_hot(block: usize) -> bool {
    hot_bits().get(block)
}

/// True when `block` is currently GPU-resident and owned by `shadow_id`.
/// Completely wait-free (zero `RwLock` or `BTreeMap` lookups).
#[inline]
pub(crate) fn is_owned_by(block: usize, shadow_id: u64) -> bool {
    ACTIVE_BLOCKS.load(Ordering::Relaxed) > 0 && lazy_owners().get(block) == shadow_id
}

/// Checks if the entire 64 KiB block at `addr` is committed RW/RO user memory.
fn can_protect_block(addr: usize) -> bool {
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: plain VirtualQuery on a candidate title address.
    let got = unsafe {
        VirtualQuery(
            addr as *const _,
            &mut mbi,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got == 0 || mbi.State != MEM_COMMIT {
        return false;
    }
    let end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
    if end < addr.saturating_add(BLOCK) {
        return false;
    }
    let prot = mbi.Protect & 0xFF;
    (prot == PAGE_READWRITE || prot == PAGE_READONLY) && (mbi.Protect & 0x100) == 0
}

/// Attempts to keep a shader-written 64 KiB piece `[lo, hi)` of `shadow`
/// purely GPU-resident in VRAM instead of downloading & merging it to RAM.
/// Returns `true` if the caller may skip fetching & merging this piece.
pub(crate) fn try_keep_on_gpu(shadow: &Arc<Shadow>, lo: usize, hi: usize) -> bool {
    if !on() {
        return false;
    }
    if hi.saturating_sub(lo) != BLOCK || !shadow.carded() || shadow.is_window() {
        REJECTED[0].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let (start, len) = shadow.span();
    if len < MIN_BUFFER_LEN {
        REJECTED[0].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let title_addr = (start as usize).wrapping_add(lo);
    if title_addr == 0 || title_addr % BLOCK != 0 {
        REJECTED[0].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let block = title_addr / BLOCK;
    if is_hot(block) {
        REJECTED[1].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    // Fast path: wait-free check if already GPU-resident for this exact shadow.
    let existing_owner = if ACTIVE_BLOCKS.load(Ordering::Relaxed) > 0 {
        lazy_owners().get(block)
    } else {
        0
    };
    if existing_owner != 0 {
        if existing_owner == shadow.id() {
            SKIPPED_FETCHES.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        // Another shadow owns this block: materialize the old owner and promote.
        materialize_block_with_reason(block, true, 3);
        return false;
    }

    // Require COLD_STREAK consecutive GPU writes without any CPU write before
    // marking PAGE_NOACCESS so dynamic CPU/GPU ring buffers never fault during
    // scene load. Explicit D3D12 `DEFAULT` GPU-only heaps (e.g. FSR transient
    // scratch heaps) promote immediately on the first GPU write unless they
    // have already been cooled/retried. Blocks that took a 1st-strike fault or
    // staging mismatch (`COOLING_BITS`) must complete `COOLDOWN_STREAK`
    // consecutive pure-GPU writes before retrying.
    let gpu_only = is_gpu_only_heap(title_addr);
    let cooling = cooling_bits().get(block);
    let retried = retried_bits().get(block);
    let needed_streak = if cooling {
        COOLDOWN_STREAK
    } else if gpu_only && !retried {
        1
    } else {
        4
    };
    if needed_streak > 1 {
        let mut map = streaks().lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(block).or_insert((shadow.id(), 0));
        if entry.0 != shadow.id() {
            *entry = (shadow.id(), 1);
            REJECTED[if cooling { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        entry.1 = entry.1.saturating_add(1);
        if entry.1 < needed_streak {
            REJECTED[if cooling { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        map.remove(&block);
    }

    // Helper for 2-strike backoff on staging mismatch so CPU-written dynamic
    // blocks never thrash VirtualProtect or LAZY_MAP every frame.
    let backoff_mismatch = |blocks: &[usize]| {
        if retried || cooling {
            for &b in blocks {
                cooling_bits().set(b, false);
                hot_bits().set(b, true);
            }
        } else {
            for &b in blocks {
                cooling_bits().set(b, true);
            }
        }
    };

    // Ensure the dedicated COPY-queue demand fetcher is initialized on this
    // normal worker thread BEFORE any block becomes PAGE_NOACCESS.
    if !crate::host::host().is_some_and(|h| h.ensure_lazy_fetcher()) {
        REJECTED[4].fetch_add(1, Ordering::Relaxed);
        return false;
    }

    let _guard = stripe(block).lock().unwrap_or_else(|e| e.into_inner());
    if is_hot(block) {
        REJECTED[1].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let owner_locked = lazy_owners().get(block);
    if owner_locked != 0 {
        if owner_locked == shadow.id() {
            SKIPPED_FETCHES.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        return false;
    }

    // Multi-view aliased physical pages (up to 8 views): protect ALL views
    // together with PAGE_NOACCESS so a CPU access through any alias faults and
    // materializes all views coherently. Skip pages mapped in >8 views.
    let alias_addrs = crate::inplace::pages_of(title_addr);
    let alias_blocks: Vec<usize> = if alias_addrs.len() > 8 {
        REJECTED[3].fetch_add(1, Ordering::Relaxed);
        return false;
    } else if alias_addrs.len() > 1 {
        let mut bs: Vec<usize> = alias_addrs.into_iter().map(|a| a / BLOCK).collect();
        if !bs.contains(&block) {
            bs.push(block);
        }
        bs.sort_unstable();
        bs.dedup();
        if bs.iter().any(|&b| is_hot(b) || is_lazy(b)) {
            REJECTED[1].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        bs
    } else {
        Vec::new()
    };

    // Ensure the VEH handler is installed even if no view memory has been
    // guarded yet (e.g. private VirtualAlloc buffers).
    crate::watch::install();

    if !alias_blocks.is_empty() {
        drop(_guard);
        let _alias_guard = ALIAS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if alias_blocks.iter().any(|&b| is_hot(b) || is_lazy(b)) {
            REJECTED[1].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        for &b in &alias_blocks {
            let addr = b * BLOCK;
            if crate::watch::guards_any(addr, BLOCK) {
                crate::watch::release_guard_for_lazy(addr, BLOCK);
            }
            if !can_protect_block(addr) {
                REJECTED[4].fetch_add(1, Ordering::Relaxed);
                return false;
            }
        }
        // Speculative lock-free pre-check: require staging to match title RAM
        // (and page_was_copied for non-DEFAULT buffers so live CPU pointers in
        // never-uploaded ring-buffer tails can never be overwritten with zeros).
        let matches_pre = if gpu_only && !shadow.page_was_copied(lo) {
            true
        } else {
            shadow.page_was_copied(lo) && shadow.staging_matches(lo, title_addr, BLOCK)
        };
        if !matches_pre {
            backoff_mismatch(&alias_blocks);
            REJECTED[2].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        {
            let mut map = lazy_map().write().unwrap_or_else(|e| e.into_inner());
            for &b in &alias_blocks {
                map.insert(
                    b,
                    LazyEntry {
                        shadow: shadow.clone(),
                        lo,
                        shadow_id: shadow.id(),
                        aliases: alias_blocks.clone(),
                    },
                );
            }
        }
        for &b in &alias_blocks {
            lazy_owners().set(b, shadow.id());
            ACTIVE_BLOCKS.fetch_add(1, Ordering::Relaxed);
        }
        // Phase 1: freeze CPU writes on all alias views via PAGE_READONLY,
        // verify no concurrent CPU write landed while the GPU flight ran,
        // then upgrade all alias views to PAGE_NOACCESS.
        let mut ro_ok = Vec::with_capacity(alias_blocks.len());
        let mut failed = false;
        for &b in &alias_blocks {
            let mut old_prot = 0u32;
            let ok = unsafe { VirtualProtect((b * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old_prot) } != 0;
            if ok {
                ro_ok.push(b);
            } else {
                failed = true;
                break;
            }
        }
        let identical = !failed
            && ((gpu_only && !shadow.page_was_copied(lo))
                || (shadow.page_was_copied(lo) && shadow.staging_matches(lo, title_addr, BLOCK)));
        if identical {
            for &b in &alias_blocks {
                let mut old_prot = 0u32;
                let ok = unsafe { VirtualProtect((b * BLOCK) as *const _, BLOCK, PAGE_NOACCESS, &mut old_prot) } != 0;
                if !ok {
                    failed = true;
                    break;
                }
            }
        }
        if failed || !identical {
            for &rb in &ro_ok {
                let mut op = 0u32;
                unsafe { VirtualProtect((rb * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut op) };
            }
            let mut map = lazy_map().write().unwrap_or_else(|e| e.into_inner());
            for &rb in &alias_blocks {
                lazy_owners().set(rb, 0);
                ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
                map.remove(&rb);
            }
            if !identical && !failed {
                backoff_mismatch(&alias_blocks);
            }
            REJECTED[if !identical && !failed { 2 } else { 4 }].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if cooling {
            for &b in &alias_blocks {
                cooling_bits().set(b, false);
                retried_bits().set(b, true);
            }
        }
        for &b in &alias_blocks {
            crate::watch::mark_lazy_clean(b);
        }
        SKIPPED_FETCHES.fetch_add(1, Ordering::Relaxed);
        return true;
    }

    // Release any read-only watch guard on this block first so watch::PROTECTED
    // and LAZY_OWNERS remain strictly disjoint.
    if crate::watch::guards_any(title_addr, BLOCK) {
        crate::watch::release_guard_for_lazy(title_addr, BLOCK);
    }

    if !can_protect_block(title_addr) {
        REJECTED[4].fetch_add(1, Ordering::Relaxed);
        return false;
    }

    // Speculative lock-free pre-check: require staging to match title RAM
    // (and page_was_copied for non-DEFAULT buffers so live CPU pointers in
    // never-uploaded ring-buffer tails can never be overwritten with zeros).
    let matches_pre = if gpu_only && !shadow.page_was_copied(lo) {
        true
    } else {
        shadow.page_was_copied(lo) && shadow.staging_matches(lo, title_addr, BLOCK)
    };
    if !matches_pre {
        backoff_mismatch(&[block]);
        REJECTED[2].fetch_add(1, Ordering::Relaxed);
        return false;
    }

    // Publish entry & owner BEFORE calling VirtualProtect so any concurrent CPU
    // thread that faults immediately sees the block as lazy.
    {
        let mut map = lazy_map().write().unwrap_or_else(|e| e.into_inner());
        map.insert(
            block,
            LazyEntry {
                shadow: shadow.clone(),
                lo,
                shadow_id: shadow.id(),
                aliases: Vec::new(),
            },
        );
    }
    lazy_owners().set(block, shadow.id());
    let active_now = ACTIVE_BLOCKS.fetch_add(1, Ordering::Relaxed) + 1;
    if active_now == 1 {
        tracing::info!(
            addr = format_args!("{title_addr:#x}"),
            shadow = shadow.id(),
            "first lazy GPU-resident 64 KiB block activated (VICTORY_LAZY_GPU=1)"
        );
    }

    // Race-free 2-phase transition: PAGE_READONLY -> staging_matches -> PAGE_NOACCESS.
    // Catches any CPU write that landed while the GPU flight was in the air.
    let mut old_prot = 0u32;
    // SAFETY: validated committed 64 KiB block inside title memory.
    let ro_ok = unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_READONLY, &mut old_prot) } != 0;
    if !ro_ok {
        lazy_owners().set(block, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        lazy_map().write().unwrap_or_else(|e| e.into_inner()).remove(&block);
        REJECTED[4].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let matches_ro = if gpu_only && !shadow.page_was_copied(lo) {
        true
    } else {
        shadow.page_was_copied(lo) && shadow.staging_matches(lo, title_addr, BLOCK)
    };
    if !matches_ro {
        let mut rp = 0u32;
        unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_READWRITE, &mut rp) };
        lazy_owners().set(block, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        lazy_map().write().unwrap_or_else(|e| e.into_inner()).remove(&block);
        backoff_mismatch(&[block]);
        REJECTED[2].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let mut na_prot = 0u32;
    // SAFETY: validated committed 64 KiB block still held under stripe(block).
    let ok = unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_NOACCESS, &mut na_prot) } != 0;
    if !ok {
        let mut rp = 0u32;
        unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_READWRITE, &mut rp) };
        lazy_owners().set(block, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        lazy_map().write().unwrap_or_else(|e| e.into_inner()).remove(&block);
        REJECTED[4].fetch_add(1, Ordering::Relaxed);
        return false;
    }

    if cooling {
        cooling_bits().set(block, false);
        retried_bits().set(block, true);
    }

    // Keep watch's O(1) PUBLISHED/clean fast path intact while this block is
    // PAGE_NOACCESS so large view heaps never fall back to VirtualQuery scans.
    crate::watch::mark_lazy_clean(block);

    SKIPPED_FETCHES.fetch_add(1, Ordering::Relaxed);
    true
}

/// Proactively promotes a cold, unchanged 64 KiB block inside a declared
/// GPU-written card-resident buffer to `LAZY_GPU_RESIDENT` (`PAGE_NOACCESS`)
/// after `COLD_UNCHANGED_STREAK` consecutive `CARD_COMPARE` cycles with zero
/// GPU diffs and zero CPU writes.
///
/// Uses a race-free 2-phase `PAGE_READONLY -> staging_matches -> PAGE_NOACCESS`
/// protocol under `stripe(block)` so any concurrent CPU write either faults and
/// waits on the stripe lock or is caught by `staging_matches`, guaranteeing zero
/// lost CPU writes while eliminating redundant `CARD_COMPARE` GPU hashes.
pub(crate) fn try_promote_unchanged(shadow: &Arc<Shadow>, lo: usize, hi: usize) -> bool {
    if !zero_compare_on() {
        return false;
    }
    if hi.saturating_sub(lo) != BLOCK || !shadow.carded() || shadow.is_window() {
        return false;
    }
    let (start, len) = shadow.span();
    if len < MIN_BUFFER_LEN {
        return false;
    }
    let title_addr = (start as usize).wrapping_add(lo);
    if title_addr == 0 || title_addr % BLOCK != 0 {
        return false;
    }
    let block = title_addr / BLOCK;
    if is_hot(block) || is_lazy(block) || cooling_bits().get(block) {
        return false;
    }

    // Wait until 3D rendering has run for PROACTIVE_WARMUP_FRAMES frames so all
    // cross-queue barriers and thin-list memory wait addresses are pinned hot.
    let frame = crate::frame::current();
    let start_frame = PROACTIVE_START_FRAME.load(Ordering::Relaxed);
    if start_frame == 0 {
        let _ = PROACTIVE_START_FRAME.compare_exchange(
            0,
            frame.saturating_add(PROACTIVE_WARMUP_FRAMES),
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        return false;
    }
    if frame < start_frame {
        return false;
    }

    // Per-frame rate limit so proactive warmup never causes a multi-ms fault storm.
    let prev_frame = PROACTIVE_FRAME.load(Ordering::Relaxed);
    if frame != prev_frame
        && PROACTIVE_FRAME
            .compare_exchange(prev_frame, frame, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        PROACTIVE_THIS_FRAME.store(0, Ordering::Release);
    }
    if PROACTIVE_THIS_FRAME.load(Ordering::Relaxed) >= MAX_PROACTIVE_PER_FRAME {
        return false;
    }

    // Require COLD_UNCHANGED_STREAK consecutive unchanged compare cycles with
    // zero CPU writes (note_cpu_write clears STREAKS).
    {
        let mut map = streaks().lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(block).or_insert((shadow.id(), 0));
        if entry.0 != shadow.id() {
            *entry = (shadow.id(), 1);
            return false;
        }
        entry.1 = entry.1.saturating_add(1);
        if entry.1 < COLD_UNCHANGED_STREAK {
            return false;
        }
        map.remove(&block);
    }

    // Keep proactive promotion strictly on single-view blocks (avoid multi-view
    // alias churn on large read-only shared pools).
    if crate::inplace::pages_of(title_addr).len() > 1 {
        return false;
    }
    if !crate::host::host().is_some_and(|h| h.ensure_lazy_fetcher()) {
        return false;
    }

    // Consume one slot of this frame's proactive budget.
    if PROACTIVE_THIS_FRAME.fetch_add(1, Ordering::AcqRel) >= MAX_PROACTIVE_PER_FRAME {
        return false;
    }

    let _guard = stripe(block).lock().unwrap_or_else(|e| e.into_inner());
    if is_hot(block) || is_lazy(block) {
        return false;
    }

    crate::watch::install();

    if crate::watch::guards_any(title_addr, BLOCK) {
        crate::watch::release_guard_for_lazy(title_addr, BLOCK);
    }
    if !can_protect_block(title_addr) {
        return false;
    }

    // Speculative lock-free pre-check before LAZY_MAP.write() & VirtualProtect.
    if !shadow.staging_matches(lo, title_addr, BLOCK) {
        hot_bits().set(block, true);
        return false;
    }

    // Publish entry & owner BEFORE PAGE_READONLY so any concurrent CPU writer
    // faulting on PAGE_READONLY enters lazy::on_fault and serializes on stripe(block).
    {
        let mut map = lazy_map().write().unwrap_or_else(|e| e.into_inner());
        map.insert(
            block,
            LazyEntry {
                shadow: shadow.clone(),
                lo,
                shadow_id: shadow.id(),
                aliases: Vec::new(),
            },
        );
    }
    lazy_owners().set(block, shadow.id());
    ACTIVE_BLOCKS.fetch_add(1, Ordering::Relaxed);

    // Phase 1: freeze CPU writes via PAGE_READONLY, then verify title RAM is
    // 100% bit-identical to shadow's CPU staging copy (catches any CPU write
    // that landed while the GPU flight was in the air).
    let mut old_prot = 0u32;
    // SAFETY: validated committed 64 KiB block inside title memory.
    let ro_ok = unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_READONLY, &mut old_prot) } != 0;
    if !ro_ok {
        lazy_owners().set(block, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        lazy_map().write().unwrap_or_else(|e| e.into_inner()).remove(&block);
        return false;
    }

    let identical = shadow.staging_matches(lo, title_addr, BLOCK);
    if !identical {
        // CPU modified this block concurrently — restore RW, abort, and pin HOT.
        let mut restore_prot = 0u32;
        // SAFETY: restoring PAGE_READWRITE on the block we just set PAGE_READONLY.
        unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_READWRITE, &mut restore_prot) };
        lazy_owners().set(block, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        lazy_map().write().unwrap_or_else(|e| e.into_inner()).remove(&block);
        hot_bits().set(block, true);
        return false;
    }

    // Phase 2: upgrade PAGE_READONLY -> PAGE_NOACCESS.
    let mut na_prot = 0u32;
    // SAFETY: block is validated committed title memory still held under stripe(block).
    let na_ok = unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_NOACCESS, &mut na_prot) } != 0;
    if !na_ok {
        let mut restore_prot = 0u32;
        unsafe { VirtualProtect(title_addr as *const _, BLOCK, PAGE_READWRITE, &mut restore_prot) };
        lazy_owners().set(block, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        lazy_map().write().unwrap_or_else(|e| e.into_inner()).remove(&block);
        return false;
    }

    crate::watch::mark_lazy_clean(block);
    PROACTIVE_PROMOTED.fetch_add(1, Ordering::Relaxed);
    true
}

/// Fetches a lazy 64 KiB block back from VRAM into `shadow`'s staging buffer
/// and title memory, restoring `PAGE_READWRITE`. If `promote_hot` is true, the
/// block is permanently pinned `CPU_HOT` so it never faults again.
pub(crate) fn materialize_block(block: usize, promote_hot: bool) -> bool {
    materialize_block_with_reason(block, promote_hot, 3)
}

fn materialize_block_with_reason(block: usize, promote_hot: bool, reason: usize) -> bool {
    if promote_hot {
        hot_bits().set(block, true);
    }
    if !is_lazy(block) {
        return false;
    }
    // Peek whether this block belongs to a multi-view aliased group so we take
    // ALIAS_LOCK instead of a single stripe lock.
    let is_aliased = {
        let map = lazy_map().read().unwrap_or_else(|e| e.into_inner());
        map.get(&block).is_some_and(|e| !e.aliases.is_empty())
    };
    let _alias_guard = is_aliased.then(|| ALIAS_LOCK.lock().unwrap_or_else(|e| e.into_inner()));
    let _stripe_guard = (!is_aliased).then(|| stripe(block).lock().unwrap_or_else(|e| e.into_inner()));
    let (entry, all_blocks) = {
        let mut map = lazy_map().write().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = map.remove(&block) else {
            return true;
        };
        let mut removed_blocks = vec![block];
        for &ab in &entry.aliases {
            if ab != block && map.remove(&ab).is_some() {
                removed_blocks.push(ab);
            }
        }
        (entry, removed_blocks)
    };
    if promote_hot {
        for &b in &all_blocks {
            hot_bits().set(b, true);
        }
    }

    let title_addr = block * BLOCK;
    let mut bytes = vec![0u8; BLOCK];
    let mut old_staging = vec![0u8; BLOCK];
    let has_staging = entry.shadow.read_staging(entry.lo, &mut old_staging);
    let fetched = crate::host::host()
        .is_some_and(|h| h.fetch_lazy_64k(&entry.shadow.buffer, entry.lo as u64, &mut bytes));
    let needs_title_write = fetched && (!has_staging || old_staging != bytes);
    if needs_title_write {
        // Keep the shadow's CPU staging copy in sync with the GPU bytes.
        entry.shadow.write_staging(entry.lo, &bytes);
    }

    // Merge ONLY the exact 4-byte dwords that GPU shaders actually modified
    // relative to `old_staging` so untouched CPU data sharing the 64 KiB block
    // (such as RAGE ring-buffer fence nodes) can never be overwritten.
    let merge_into = |dst: *mut u8| {
        if !has_staging {
            // SAFETY: caller ensures `dst` is a valid writable 64 KiB mapping.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, BLOCK) };
            return;
        }
        let mut i = 0usize;
        while i + 4 <= BLOCK {
            if bytes[i..i + 4] != old_staging[i..i + 4] {
                // SAFETY: `i + 4 <= BLOCK`, 4-byte aligned inside a 64 KiB page.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(i), dst.add(i), 4) };
            }
            i += 4;
        }
    };

    // Clear watch's published/clean bits BEFORE restoring PAGE_READWRITE so no
    // concurrent refresh can mistake any view for clean once writable again.
    for &b in &all_blocks {
        crate::watch::clear_lazy_clean(b);
    }

    // Prefer writing through the unguarded alias view while title views are still
    // PAGE_NOACCESS (zero race window for concurrent title readers), holding
    // `title_memory_reading_now` so a concurrent unmap cannot invalidate it.
    let wrote_beside = if needs_title_write
        && let Some(_reading) = crate::watch::title_memory_reading_now()
        && let Some(beside) = crate::inplace::beside(title_addr, BLOCK)
    {
        merge_into(beside as *mut u8);
        for &b in &all_blocks {
            let mut old_prot = 0u32;
            // SAFETY: restoring read/write access on the 64 KiB title block.
            unsafe { VirtualProtect((b * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old_prot) };
        }
        true
    } else {
        false
    };
    if !wrote_beside {
        let mut copied = false;
        for &b in &all_blocks {
            let mut old_prot = 0u32;
            let addr = b * BLOCK;
            // SAFETY: restoring read/write access on the 64 KiB title block.
            let ok = unsafe { VirtualProtect(addr as *const _, BLOCK, PAGE_READWRITE, &mut old_prot) } != 0;
            if ok && needs_title_write && !copied {
                // All aliases share the same physical page so one merge updates them all.
                merge_into(addr as *mut u8);
                copied = true;
            }
        }
    }

    for &b in &all_blocks {
        lazy_owners().set(b, 0);
        ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
        if fetched {
            crate::watch::note_materialized(b * BLOCK, BLOCK);
        }
    }
    if promote_hot {
        PROMOTED_TOTAL.fetch_add(1, Ordering::Relaxed);
        if reason < PROMOTED_BY.len() {
            PROMOTED_BY[reason].fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// Called from the VEH handler on any `EXCEPTION_ACCESS_VIOLATION` (read or
/// write). Returns `true` if the fault was on a lazy GPU-resident block and
/// has now been materialized so execution can continue.
#[inline]
pub(crate) fn on_fault(at: usize) -> bool {
    let block = at / BLOCK;
    if !is_lazy(block) {
        return false;
    }
    // 2-strike policy: 1st fault puts the block in `COOLING_BITS` so one-time
    // scene-load CPU reads can re-enter VRAM residency after `COOLDOWN_STREAK`
    // pure-GPU cycles; 2nd fault (already retried) permanently pins `HOT_BITS`.
    let permanent = retried_bits().get(block);
    if !permanent {
        cooling_bits().set(block, true);
    }
    materialize_block_with_reason(block, permanent, 0)
}

/// Maximum single-range span for eagerly setting `HOT_BITS` (`pin_hot`).
/// Larger spans (e.g. saturated `fread` sizes passed to `watch::writing`) only
/// materialize currently-active lazy blocks via `LAZY_MAP` so they never loop
/// or allocate bitset chunks across huge virtual ranges.
const MAX_PIN_HOT_LEN: usize = 16 << 20;
/// Threshold in 64 KiB blocks above which range helpers scan `LAZY_MAP`
/// instead of probing `LAZY_BITS` block-by-block.
const MAP_SCAN_THRESHOLD: usize = 64;

/// Collects all currently active lazy blocks whose index lies in `first..=last`.
fn active_blocks_in(first: usize, last: usize) -> Vec<usize> {
    if ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 || first > last {
        return Vec::new();
    }
    if last - first <= MAP_SCAN_THRESHOLD {
        let mut out = Vec::new();
        for block in first..=last {
            if is_lazy(block) {
                out.push(block);
            }
        }
        return out;
    }
    let map = lazy_map().read().unwrap_or_else(|e| e.into_inner());
    map.range(first..=last).map(|(&b, _)| b).collect()
}

/// Permanently pins `[at, at + len)` as `CPU_HOT` (never lazy), materializing
/// any currently lazy blocks in the range first.
pub(crate) fn pin_hot(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len - 1) / BLOCK;
    for block in active_blocks_in(first, last) {
        materialize_block_with_reason(block, true, 1);
    }
    if len <= MAX_PIN_HOT_LEN {
        for block in first..=last {
            hot_bits().set(block, true);
        }
    }
}

/// Materializes any lazy blocks overlapping `[at, at + len)`. First hit on a
/// block (e.g. a one-shot scene-load copy) enters `COOLING_BITS` so it can
/// re-enter VRAM residency after `COOLDOWN_STREAK` pure-GPU cycles; a hit after
/// retry (`RETRIED_BITS`) permanently pins it to `CPU_HOT`. Safe and O(active)
/// even for huge/saturated lengths.
pub(crate) fn materialize_range(at: usize, len: usize) {
    if len == 0 || ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len - 1) / BLOCK;
    for block in active_blocks_in(first, last) {
        let permanent = retried_bits().get(block);
        if !permanent {
            cooling_bits().set(block, true);
        }
        materialize_block_with_reason(block, permanent, 2);
    }
}

/// Returns `true` if any active lazy block in `[from, to)` is owned by a
/// shadow other than `shadow_id` (so `Shadow::nothing_new` cannot skip it).
pub(crate) fn has_foreign_lazy(shadow_id: u64, from: usize, to: usize) -> bool {
    if from >= to || ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let first = from / BLOCK;
    let last = (to - 1) / BLOCK;
    if last - first <= MAP_SCAN_THRESHOLD {
        let owners = lazy_owners();
        for block in first..=last {
            let owner = owners.get(block);
            if owner != 0 && owner != shadow_id {
                return true;
            }
        }
        return false;
    }
    let map = lazy_map().read().unwrap_or_else(|e| e.into_inner());
    map.range(first..=last).any(|(_, e)| e.shadow_id != shadow_id)
}

/// Prepares `[from, to)` for a `Shadow::update` refresh on `shadow_id`:
/// - Any lazy block owned by a *different* shadow is materialized first.
///   First overlap enters `COOLING_BITS` so one-shot scene-load windows do not
///   permanently ban GPU-only buffers from VRAM residency; a repeat overlap
///   after retry (`RETRIED_BITS`) permanently pins it to `CPU_HOT`.
/// - Lazy blocks owned by `shadow_id` itself stay GPU-resident (skipped!).
pub(crate) fn prepare_shadow_refresh(shadow_id: u64, from: usize, to: usize) {
    if from >= to || ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let first = from / BLOCK;
    let last = (to - 1) / BLOCK;
    for block in active_blocks_in(first, last) {
        if !is_owned_by(block, shadow_id) {
            let permanent = retried_bits().get(block);
            if !permanent {
                cooling_bits().set(block, true);
            }
            materialize_block_with_reason(block, permanent, 3);
        }
    }
}

/// Minimum contiguous lazy gap (in 64 KiB blocks) worth splitting a
/// `CARD_COMPARE` dispatch around. Tiny 1–3 block holes cost more in D3D12
/// compute dispatch overhead than hashing 64–192 KiB inline.
const MIN_SPLIT_GAP_BLOCKS: usize = 4;

/// Splits a declared shader-write range `[from, to)` (title virtual addresses)
/// on `shadow_id` into maximal sub-spans that are NOT already `LAZY_GPU_RESIDENT`
/// for `shadow_id`, so `Host::card_before` completely skips GPU `CARD_COMPARE`
/// compute hashing on blocks that stay GPU-resident in VRAM.
///
/// Uses `BTreeMap::range(first..=last)` in O(log N + k) time and coalesces
/// tiny (<256 KiB) interior lazy holes to avoid fragmenting GPU dispatches.
pub(crate) fn non_lazy_subspans(shadow_id: u64, from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to {
        return Vec::new();
    }
    if ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 {
        return vec![(from, to)];
    }
    let first = from / BLOCK;
    let last = (to - 1) / BLOCK;
    // Fast lock-free check for small spans.
    if last - first <= MAP_SCAN_THRESHOLD {
        let mut any_lazy = false;
        for block in first..=last {
            if is_lazy(block) {
                any_lazy = true;
                break;
            }
        }
        if !any_lazy {
            return vec![(from, to)];
        }
    }

    // Collect contiguous runs of fully-covered lazy blocks owned by `shadow_id`
    // in O(log N + k) via BTreeMap::range.
    let mut lazy_runs: Vec<(usize, usize)> = Vec::new();
    {
        let map = lazy_map().read().unwrap_or_else(|e| e.into_inner());
        for (&block, e) in map.range(first..=last) {
            if e.shadow_id != shadow_id {
                continue;
            }
            let blo = block * BLOCK;
            let bhi = (block + 1) * BLOCK;
            if blo < from || bhi > to {
                continue;
            }
            match lazy_runs.last_mut() {
                Some(last_run) if last_run.1 == blo => last_run.1 = bhi,
                _ => lazy_runs.push((blo, bhi)),
            }
        }
    }
    if lazy_runs.is_empty() {
        return vec![(from, to)];
    }

    let mut out = Vec::with_capacity(lazy_runs.len() + 1);
    let mut cursor = from;
    let mut skipped = 0u64;
    for (g_lo, g_hi) in lazy_runs {
        let gap_blocks = (g_hi - g_lo) / BLOCK;
        // Always strip leading/trailing lazy runs (zero extra dispatches!),
        // and strip interior runs >= MIN_SPLIT_GAP_BLOCKS (256 KiB+).
        let is_edge = g_lo == cursor || g_hi == to;
        if is_edge || gap_blocks >= MIN_SPLIT_GAP_BLOCKS {
            if g_lo > cursor {
                out.push((cursor, g_lo));
            }
            skipped += gap_blocks as u64;
            cursor = g_hi;
        }
    }
    if cursor < to {
        out.push((cursor, to));
    }
    if skipped > 0 {
        SKIPPED_COMPARES.fetch_add(skipped, Ordering::Relaxed);
    }
    out
}

/// Counts a skipped upload block inside `Shadow::copy_stale`.
#[inline]
pub(crate) fn note_upload_skipped() {
    SKIPPED_UPLOADS.fetch_add(1, Ordering::Relaxed);
}

/// Purges lazy tracking for `[at, at + len)` when title memory is unmapped,
/// freed, or remapped, without touching the unmapped pages.
pub(crate) fn purge_unmapped(at: usize, len: usize) {
    if len == 0 || ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len - 1) / BLOCK;
    for block in active_blocks_in(first, last) {
        let _guard = stripe(block).lock().unwrap_or_else(|e| e.into_inner());
        let removed = lazy_map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&block)
            .is_some();
        if removed {
            lazy_owners().set(block, 0);
            ACTIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
            crate::watch::clear_lazy_clean(block);
        }
    }
}

/// Releases any lazy blocks owned by a `Shadow` that is being dropped,
/// materializing them cleanly back to title RAM first.
pub(crate) fn release_shadow(shadow_id: u64) {
    if ACTIVE_BLOCKS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let blocks: Vec<usize> = {
        let map = lazy_map().read().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|(_, e)| e.shadow_id == shadow_id)
            .map(|(&b, _)| b)
            .collect()
    };
    for block in blocks {
        materialize_block(block, false);
    }
}

/// Periodic frame-rate log line summarizing lazy GPU-resident savings.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let active = ACTIVE_BLOCKS.load(Ordering::Relaxed);
    let promoted = PROMOTED_TOTAL.load(Ordering::Relaxed);
    let p_by: [u64; 4] = std::array::from_fn(|i| PROMOTED_BY[i].load(Ordering::Relaxed));
    let proactive = PROACTIVE_PROMOTED.load(Ordering::Relaxed);
    let skipped_fetches = SKIPPED_FETCHES.swap(0, Ordering::Relaxed) as f64 / frames;
    let skipped_uploads = SKIPPED_UPLOADS.swap(0, Ordering::Relaxed) as f64 / frames;
    let skipped_compares = SKIPPED_COMPARES.swap(0, Ordering::Relaxed) as f64 / frames;
    let rej: [f64; 5] = std::array::from_fn(|i| REJECTED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if active == 0 && skipped_fetches == 0.0 && skipped_compares == 0.0 && promoted == 0 && rej.iter().all(|&r| r == 0.0) {
        return;
    }
    tracing::info!(
        "lazy GPU-resident blocks (VICTORY_LAZY_GPU=1): {active} active ({:.1} MB in VRAM, {proactive} zero-compare), \
         {promoted} promoted to CPU-hot (fault={} pin={} mat={} fgn={}); per frame: {:.0} GPU hashes skipped ({:.1} MB VRAM saved), \
         {:.0} fetches skipped ({:.1} MB saved), {:.0} uploads skipped ({:.1} MB saved); \
         kept eager/frame: shape={:.0} hot={:.0} warm={:.0} alias={:.0} prot={:.0}",
        (active * BLOCK as u64) as f64 / (1 << 20) as f64,
        p_by[0],
        p_by[1],
        p_by[2],
        p_by[3],
        skipped_compares,
        (skipped_compares * BLOCK as f64) / (1 << 20) as f64,
        skipped_fetches,
        (skipped_fetches * BLOCK as f64) / (1 << 20) as f64,
        skipped_uploads,
        (skipped_uploads * BLOCK as f64) / (1 << 20) as f64,
        rej[0],
        rej[1],
        rej[2],
        rej[3],
        rej[4],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_table_sets_gets_and_clears_across_sparse_addresses() {
        let t = BitTable::new();
        let blocks = [0usize, 1, 63, 64, 4095, 4096, 0x1_2345_6789 >> 16];
        for &b in &blocks {
            assert!(!t.get(b));
            t.set(b, true);
            assert!(t.get(b));
        }
        for &b in &blocks {
            t.set(b, false);
            assert!(!t.get(b));
        }
    }

    #[test]
    fn owner_table_sets_gets_and_clears_across_sparse_addresses() {
        let t = OwnerTable::new();
        let blocks = [0usize, 1, 63, 64, 4095, 4096, 0x1_2345_6789 >> 16, 0x7ff0_0000_0000usize >> 16];
        for (idx, &b) in blocks.iter().enumerate() {
            assert_eq!(t.get(b), 0);
            t.set(b, (idx as u64) + 100);
            assert_eq!(t.get(b), (idx as u64) + 100);
        }
        for &b in &blocks {
            t.set(b, 0);
            assert_eq!(t.get(b), 0);
        }
    }

    #[test]
    fn saturated_huge_lengths_return_instantly_without_allocating() {
        let start = std::time::Instant::now();
        pin_hot(0x1_0000_0000, usize::MAX);
        materialize_range(0x1_0000_0000, usize::MAX);
        purge_unmapped(0x1_0000_0000, usize::MAX);
        prepare_shadow_refresh(1, 0x1_0000_0000, usize::MAX);
        assert!(start.elapsed().as_millis() < 50);
    }
}
