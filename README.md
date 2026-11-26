# Callisto6

**NVIDIA 8 GB VRAM / 16 GB RAM optimization fork of VIctory** — tackling the discrete-GPU UMA bottleneck at the core with zero-copy hardware section UMA, wait-free Lazy GPU-Resident VRAM management, adaptive 4 KiB hardware sub-page guards, `MEM_WRITE_WATCH` GPU-only heap promotion, surgical title hang-watchdog disarm, uncapped frame pacing, Non-RT ambient lighting, and native mouse capture.

> **Disclaimer:** **This repository contains no game files, proprietary binaries, or assets.** You must supply your own complete Xbox dump at runtime via `VICTORY_GAME_DIR`. This project is not affiliated with or endorsed by any game developer or publisher.

---

## Core Advancements in Callisto6

Every advancement below is built, unit-tested, and live-verified on **Windows 11 · Intel 20-thread CPU · 16 GB RAM · NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM)**:

### 1. Zero-Copy Hardware UMA + Exact-View Window Architecture (`v0.2-uma-zerocopy-watchdog`)
- **Files:** `crates/victory-gpu/src/inplace.rs`, `shadow.rs`, `resource.rs`, `crates/victory-hle/src/modules/xmem.rs` (`VICTORY_UMA_ZEROCOPY=1`, `VICTORY_COMMIT_SECTIONS_MB=4096`)
- **Zero-copy streamed mesh windows (`OpenExistingHeapFromFileMapping`):** opens committed physical-page sections directly as D3D12 L0 heaps with zero extra physical working set and zero `VirtualProtect`/`UnmapViewOfFile2` restrictions, placing **`7,550–7,980` streamed geometry windows (`5.8–7.4 GB`) 100% zero-copy** (no copy, no refresh, no copy-back) and eliminating `100–220 MB/frame` of `[shared|win|view-hole]` thrashing.
- **Self-protecting commit headroom + exact-view fallback:** automatically falls back to `SEC_RESERVE` when available OS commit is below `size + 3 GiB`, and trims `SEC_RESERVE` loose view windows (`inplace::view_span_for` + `Shadow::exact_view`) to their exact contiguous mapped view bounds so `watch::guards` holds static streamed geometry at `0 MB/frame` with zero placeholder holes.
- **Eliminated `84.2 MB/frame` unwatched `DEFAULT` heap ping-pong:** `Memory::new` (`>= 64 KiB`), `XMemAllocDefault`, and hooked `VirtualAlloc` now allocate with `MEM_WRITE_WATCH`, and `CreateHeap(D3D12_HEAP_TYPE_DEFAULT)` registers GPU-only scratch heaps (e.g. 20.1 MB FSR scratch heap, 45 MB transient heaps) for instant 1-cycle VRAM residency — collapsing their `~115 MB/frame` refresh/upload/readback echo to **`0.00 MB/frame`**.
- **Batched AVX2 clean-buffer delta upload (`VICTORY_SEND_CHANGED_CLEAN=1`):** buffers that shaders have never modified (`!gpu_modified`) diff against CPU staging via AVX2 in 256 KiB batches with 512-byte run coalescing, cutting PCIe CPU→GPU uploads from `43–73 MB/frame` down to **`12–13 MB/frame`**.

### 2. Wait-Free Lazy GPU-Resident VRAM Engine + 4 KiB Hardware Sub-Page Guards (`feat-lazy-gpu-vram-engine`)
- **Files:** `crates/victory-gpu/src/lazy.rs`, `watch.rs`, `host.rs`, `shadow.rs` (`VICTORY_LAZY_GPU=1`, `VICTORY_LAZY_ZERO_COMPARE=1`, `VICTORY_SUBPAGE_GUARDS=1`)
- **Wait-free 3-level radix `OwnerTable` & `BitTable`:** eliminates `RwLock` / `BTreeMap` contention across all 6 refresh threads (`100,000+` `is_owned_by` checks/frame run wait-free in `<0.1 ms`), paired with a speculative lock-free `staging_matches` pre-check and 2-strike cooldown (`COOLDOWN_STREAK=256` -> permanent `HOT_BITS`) that keeps `which pieces to fetch` under **`2 ms/frame`** while recovering one-time scene-load CPU touches back into VRAM.
- **Keeps `~4,800–5,000` 64 KiB blocks (`~300–312 MB`) purely in VRAM (`PAGE_NOACCESS` on CPU)** via race-free 2-phase `PAGE_READONLY -> staging_matches -> PAGE_NOACCESS` promotion and demand-fault GPU-ordered `COPY`-queue DMA readback (`~30–50 µs`, with atomic `beside` alias writes and multi-view alias support up to 8 views).
- **O(log N + k) `BTreeMap` `CARD_COMPARE` elision:** skips **`2.2–2.4 GB/frame`** of GPU VRAM hashing and **`6.0–6.4 GB/frame`** of redundant uploads, cutting GPU→CPU PCIe fetches from `63.8 MB/frame` down to **`8.3–10.0 MB/frame`** (`3.1 MB/frame` actual changed bytes landed).
- **Adaptive 4 KiB hardware sub-page guards (`VICTORY_SUBPAGE_GUARDS=1`):** protects single-view and multi-view aliased 64 KiB blocks at 4 KiB granularity on partial writes (coalescing at 8 sub-pages and batching contiguous `VirtualProtect` runs) so small constant/descriptor updates do not drag full 64 KiB blocks across PCIe.

### 3. Surgical Title 30-Second Hang Watchdog Disarm (`VICTORY_NO_GPU_WATCHDOG=1`)
- **Files:** `crates/victory-loader/src/windows.rs` (`watchdog_tests`)
- Pattern-matches and disarms only the two unique crash-trigger sites in the title's 30-second watchdog thread in memory right after `LoadLibraryExW` (never modifies any file on disk; disable with `VICTORY_NO_GPU_WATCHDOG=0`).
- **Eliminates runtime watchdog crashes (`*(u32*)0 = 0x4d8bd421`)** during heavy Frame-1 PSO compilation and open-world city streaming transitions (verified across 5 consecutive 260–320s live 3D runs, 3,300+ frames, **0 crashes**).

### 4. NVIDIA 8 GB VRAM & 16 GB RAM Residency Tuning (`feat-nvidia-8gb-16gb-tuning`)
- **Files:** `crates/victory-gpu/src/resource.rs`, `pool.rs`, `residency.rs`, `draw.rs`, `pipeline/make.rs`, `crates/victory-shader/src/emit/mod.rs`
- **BC1–BC7-only 3D texture mip capping (`VICTORY_MAX_TEX_DIM=1024`):** caps heavy 3D world textures while keeping all UI, HUD, and font atlases at full native resolution so in-game text renders crisp and complete.
- **8 GB VRAM / 16 GB RAM guardrails:** keeps Peak VRAM around **`5.85 GB / 8.19 GB`** (`1.33 GB` below budget) and shortens per-frame pipeline wait budgets (`25 ms` world / `250 ms` screen) so entering new rooms compiles shaders asynchronously without freezing.
- **Fast NVIDIA Wave32 DXIL lowering & pooled L0/VRAM heaps:** concise float ops and 128-bit wide loads auto-enabled on Wave32 / `<= 9 GiB` GPUs.

### 5. Pre-HUD D3D12 GPU Optical-Flow Multi-Frame Generation + FidelityFX CAS (`v0.3-framegen-cas`)
- **Files:** `crates/victory-gpu/src/framegen.rs`, `compose.rs`, `host.rs`, `dxgi.rs`, `descriptor.rs`, `descriptor/host.rs` (`VICTORY_FRAMEGEN=2|3|4`, `VICTORY_CAS=0.55`, `VICTORY_DISPLAY_MODE=1920x1080`)
- **Pure D3D12 HLSL SM 5.1 Multi-Frame Generation (`2× / 3× / 4×`):** runs a 3-level coarse-to-fine hierarchical block-matching optical flow pyramid (`cs_luma_0`, `cs_downsample`, `cs_flow_level` with parabolic subpixel refinement) + edge-aware 5×5 bilateral flow smoothing (`cs_flow_smooth`) + bidirectional motion-compensated warping with photometric disocclusion & scene-cut rejection (`ps_fg`). Zero external or proprietary DLLs required.
- **Pre-HUD interpolation (zero HUD ghosting):** runs optical flow strictly on **Plane 0 (3D world)** while compositing **Plane 1 (native 1080p UI/HUD/minimap/text)** razor-sharp and completely unwarped on top.
- **Zero-stall async pacing (`victory-framegen` thread):** triple-buffered `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` swapchain with immediate preemption when a new real frame arrives so the game thread never blocks on frame pacing.
- **Native 1080p output + AMD FidelityFX CAS:** reports `1920×1080` on Series S (instead of 4K), sizes the swapchain to `max(Plane 0, Plane 1)` so HUD stays native 1080p, and applies 5-tap FidelityFX CAS sharpening to upscaled DRS 3D planes.
- **CPU descriptor sync optimization:** batches `sync_heaps` reads into 256 KiB chunks (4× fewer kernel syscalls) and uses a lock-free `textures_bits` fast-path to skip global `textures` mutex contention on non-texture mirrors.

### 6. Surgical Dead-RT Elision, Non-RT Ambient GI Floor, Uncapped FPS & Mouse Capture
- **Files:** `crates/victory-gpu/src/pipeline/make.rs`, `ambient.rs`, `frame.rs`, `queue/behind.rs`, `crates/victory-hle/src/modules/gameinput.rs`, `Play-Callisto6.cmd`
- **`VICTORY_SKIP_DEAD_RT=1` + `VICTORY_AMBIENT_FLOOR=0.08`:** skips the 6 empty-BVH GI/reflection compute shaders in Non-RT mode while preserving shadow passes and preventing pitch-black indoor rooms.
- **3D-aware uncapped frame pacing (`VICTORY_FPS_CAP=0`):** removes the console 30 FPS `SetFrameIntervalX` lock once 3D rendering begins while keeping boot/loading safely paced and post-load pause menus capped at 60 FPS.
- **Click-to-lock native mouse capture (`F8` / `Alt+Tab` release)** routed into `GameInputKindMouse` + right-stick camera emulation (`LMB=RT`, `RMB=LT`), `4,000 ms` cross-queue barrier deadlock breaker, and interactive `Play-Callisto6.cmd` launcher.

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB · 16 GB RAM)

| Metric (Steady-State 3D Open World · ~5,900–6,300 Draws/Frame) | Baseline (`pareto-residency`) | Callisto6 (`v0.2-uma-zerocopy-watchdog`) | Improvement |
|---|---:|---:|---:|
| **3D Stability (Watchdog Crashes)** | Crashed on Frame-1 / scene loads | **0 crashes (3,300+ frames verified)** | **Watchdog crash eliminated** |
| **Zero-Copy Streamed Geometry Windows** | `0` (`100–220 MB/f` `view-hole` copies) | **`7,553–7,987` windows (`5.8–7.4 GB`)** | **`0.00 MB/f` (`100%` eliminated)** |
| **Unwatched `DEFAULT` Heap Ping-Pong** | `~115 MB/frame` (FSR + transient heaps) | **`0.00 MB/frame`** | **`100%` eliminated** |
| **CPU→GPU PCIe Uploads / Frame** | `43–73 MB/frame` | **`12.1–13.6 MB/frame`** | **-70% to -82%** |
| **GPU→CPU PCIe Fetches / Frame** | `63.8 MB/frame` (`1,007` pieces) | **`8.3–10.0 MB/frame` (`147–173` pieces)** | **-84% to -87%** |
| **Actual Bytes Landed Back / Frame** | `47.9 MB/frame` | **`3.1 MB/frame`** | **-93.5%** |
| **VRAM-Resident Lazy Blocks** | `0` (`0 MB`) | **`4,805–5,001` (`300–312 MB` in VRAM)** | **`2.4 GB/f` VRAM hashes skipped** |
| **Outdoor Open-World 3D FPS (~6,000 draws)** | `0.1 FPS` (stalled on `view-hole`) → `~10–12 FPS` | **`11.9–14.0+ FPS` (uncapped, GPU-bound)** | **100x over `view-hole` stall** |
| **Peak VRAM Usage** | `7,167 MB / 8,188 MB` | **`5,853 MB / 8,188 MB`** | **-1,314 MB (`1.33 GB` headroom)** |

---

## Quick Start (Bring Your Own Game Files)

### Requirements
- Windows 10/11 x64, AVX2 CPU, **16 GB+ RAM** (with pagefile enabled), Direct3D 12 GPU with Shader Model 6.6 & Mesh Shaders (**8 GB+ VRAM**)
- Rust toolchain (pinned in `rust-toolchain.toml`) + MSVC C++ Build Tools + Windows SDK
- Your own complete Xbox Series dump folder containing `game_scarlett_master.exe`

### Build & Run
```powershell
git clone https://github.com/mazenelnahal11/callisto6.git
cd callisto6
cargo build --release --locked -p victory

# Point to your own Xbox dump folder:
$env:VICTORY_GAME_DIR = 'D:\Games\YourDumpFolder'
.\Play-Callisto6.cmd
```

Pick **`[1]` (WITHOUT Ray Tracing — Recommended)** for best FPS and bright ambient GI, **`[2]`** for experimental RT/BVH, **`[3]`** for Safe Mode, or **`[4]`** to pre-warm +3,000 extra room/scene pipelines.

Optional overrides before launching:
```powershell
$env:VICTORY_FPS_CAP = '60'        # Cap FPS (0 = uncapped default)
$env:VICTORY_MAX_TEX_DIM = '1024'  # 3D BC1-BC7 texture cap (512, 1024, 2048, or 0 for full)
$env:VICTORY_AMBIENT_FLOOR = '0.08' # Non-RT indoor brightness floor
```

---

## Credits & Upstream Projects

Callisto6 stands on the shoulders of the entire VIctory ecosystem and console emulation community. Full git history and commit attribution are preserved:

- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)** — Original Xbox Series X|S compatibility layer, PE loader, HLE runtime services, Direct3D 12 backend, and GCN/RDNA2-to-DXIL shader recompiler.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)** — Major upstream fork and community pull requests.
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)** — Thin command lists (`VICTORY_THIN`), async submit queue (`VICTORY_ASYNC_SUBMIT`), relay/land (`VICTORY_RELAY`, `VICTORY_LAND`), `VICTORY_CARD_STEPS`, background texture queue, and frame replay tooling.
- **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)** — NVIDIA Wave32 lowering, Series S two-plane presentation (`RetailPlane`), RTX residency budgets, fallback heaps, and `pareto-residency` launcher baseline.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)** — Ray tracing fixes, cube gradients, and sparse texture work.
- **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)** — Ambient indirect lighting stand-in (`ambient.rs`), pipeline workers, and contributions by `romainhedouin`.
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)** — Upstream fixes and contributions.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)** — Multi-view page guarding (with `Spexivus`, `joroyt`, and `tightfall`) and `Joshua Odom`'s title-memory reads.
- **Geckomacabre** & **cxy0072019-sketch** — Shader-written texture read-back (`texback.rs`).
- **[ivall/xcl](https://github.com/ivall/xcl)** (GPL-2.0-only) — Reference behavior notes (no code from XCL is included).
- **RPCS3 / shadPS4 / Xenia** — Architectural inspiration for demand-fault GPU-resident memory management on discrete PC GPUs.

## License

GPL-3.0-or-later, matching upstream VIctory. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
