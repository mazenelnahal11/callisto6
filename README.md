# Callisto6

**NVIDIA 8 GB VRAM / 16 GB RAM optimization fork of VIctory** — bringing console-emulator-style Lazy GPU-Resident VRAM management, Zero-Compare hash elision, uncapped frame pacing, Non-RT ambient lighting, and native mouse capture to discrete 8 GB NVIDIA GPUs.

> **Disclaimer:** **This repository contains no game files, proprietary binaries, or assets.** You must supply your own complete Xbox dump at runtime via `VICTORY_GAME_DIR`. This project is not affiliated with or endorsed by any game developer or publisher.

---

## Core Advancements in Callisto6

Every advancement below is built, unit-tested, and live-verified on **Windows 11 · Intel 20-thread CPU · 16 GB RAM · NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM)**:

### 1. Lazy GPU-Resident Buffer Engine + Zero-Compare VRAM Residency (`feat-lazy-gpu-vram-engine`)
- **Files:** `crates/victory-gpu/src/lazy.rs`, `host.rs`, `shadow.rs`, `watch.rs` (`VICTORY_LAZY_GPU=1`, `VICTORY_LAZY_ZERO_COMPARE=1`)
- Keeps cold shader-written **and** cold unchanged 64 KiB blocks inside large card-resident heaps purely in VRAM (`PAGE_NOACCESS` on CPU) using a race-free 2-phase `PAGE_READONLY -> staging_matches -> PAGE_NOACCESS` promotion protocol after a 15-frame 3D warmup.
- **Demand-fault GPU-ordered DMA readback:** on the first CPU read/write to any lazy block, our VEH handler fetches the exact 64 KiB over a dedicated `D3D12_COMMAND_LIST_TYPE_COPY` queue synchronized against `LAST_DIRECT_FENCE` (`~30–50 µs`), syncs staging + title RAM, restores `PAGE_READWRITE`, and promotes CPU-read blocks to `CPU_HOT` (with 2-hit tracking for one-shot `materialize_range` copies and multi-view alias support up to 8 views).
- **O(log N + k) `BTreeMap` `CARD_COMPARE` elision with 256 KiB gap coalescing:** strips VRAM-resident blocks out of GPU `CARD_COMPARE` compute dispatches (`-54%` GPU compare pieces/frame, `~1.8 GB/frame` of redundant VRAM hashing skipped).
- **Zero-overhead `watch::PUBLISHED` fast path:** `mark_lazy_clean` / `clear_lazy_clean` keeps `PAGE_NOACCESS` blocks on the O(1) bitset fast path instead of falling back to `VirtualQuery` scans, and saturated lengths (`usize::MAX`) return in `<1 ms`.

### 2. NVIDIA 8 GB VRAM & 16 GB RAM Residency Tuning (`feat-nvidia-8gb-16gb-tuning`)
- **Files:** `crates/victory-gpu/src/resource.rs`, `pool.rs`, `residency.rs`, `draw.rs`, `pipeline/make.rs`, `crates/victory-shader/src/emit/mod.rs`
- **BC1–BC7-only 3D texture mip capping (`VICTORY_MAX_TEX_DIM=1024`):** caps heavy 3D world textures while keeping all UI, HUD, and font atlases at full native resolution so in-game text renders crisp and complete.
- **8 GB VRAM / 16 GB RAM guardrails:** keeps Peak VRAM around **`5.85 GB / 8.19 GB`** (`1.33 GB` below budget) and shortens per-frame pipeline wait budgets (`25 ms` world / `250 ms` screen) so entering new rooms compiles shaders asynchronously without freezing or tripping the 30-second render watchdog.
- **Fast NVIDIA Wave32 DXIL lowering & pooled L0/VRAM heaps:** concise float ops and 128-bit wide loads auto-enabled on Wave32 / `<= 9 GiB` GPUs.

### 3. Surgical Dead-RT Elision & Non-RT Ambient GI Floor (`feat-dead-rt-elision-lighting`)
- **Files:** `crates/victory-gpu/src/pipeline/make.rs`, `crates/victory-gpu/src/ambient.rs`
- **`VICTORY_SKIP_DEAD_RT=1`:** when `VICTORY_BVH_BUILDER=0`, skips only the 6 empty-BVH GI/reflection/VBuffer compute shaders (`CS_RaytraceVBuffer`, `CS_IrradianceCache_GatherVBuffer`, `CS_Primary_GatherVBuffer`, `CS_PPR_Raytrace`, `CS_RTDistantShadowTrace`, `CS_LaserLightShadowRaytracing`) while preserving shadow passes.
- **`VICTORY_AMBIENT_FLOOR=0.08` + `VICTORY_AMBIENT=1.0`:** prevents pitch-black indoor rooms in Non-RT mode while preserving full sunset/direct lighting contrast.

### 4. Uncapped Frame Pacing + DXGI Tearing + 120 Hz Mode (`feat-fps-uncap-tearing`)
- **Files:** `crates/victory-gpu/src/frame.rs`, `dxgi.rs`, `host.rs`
- Overrides the console title's 30 FPS `SetFrameIntervalX(33.333ms)` lock (`VICTORY_FPS_CAP=0` = uncapped by default; set `VICTORY_FPS_CAP=60`/`120` for a custom cap or `VICTORY_UNCAP_FPS=0` to restore 30 FPS).
- Advertises 60 Hz + 120 Hz display modes and enables `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` / `DXGI_PRESENT_ALLOW_TEARING` for zero-VSync-stall presentation (verified `576–607 FPS` on menus previously locked to `30.0 FPS`).

### 5. Native Mouse Capture, Watchdog Deadlock Breaker & Launcher (`feat-mouse-capture-launcher`)
- **Files:** `crates/victory-hle/src/modules/gameinput.rs`, `lifecycle.rs`, `crates/victory-gpu/src/queue/behind.rs`, `pipeline.rs`, `Play-Callisto6.cmd`
- Click-to-lock cursor capture (`F8` / `Alt+Tab` release) routed into `GameInputKindMouse` + right-stick camera emulation (`LMB=RT`, `RMB=LT`).
- `4,000 ms` non-folded cross-queue barrier deadlock breaker in `queue::behind` + moved 2,800+ Frame-1 `"first bind"` logs to `debug!` to eliminate multi-thread `stderr.lock()` watchdog stalls.
- Interactive `Play-Callisto6.cmd` launcher with Non-RT / RT / Safe / Deep Pre-Warm modes and mandatory shader + pipeline pre-warming.

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB · 16 GB RAM)

| Metric (Steady-State 3D World) | Baseline (`pareto-residency`) | Callisto6 (`final_verified`) | Improvement |
|---|---:|---:|---:|
| **3D Frame Rate / Frame Time** | `12.1–12.7 FPS` (`79–83 ms`) | **`14.0 FPS` (`71.5 ms`)** | **+10–15% FPS** |
| **Menus / Loading FPS Cap** | `30.0 FPS` (hard-locked) | **`576–607 FPS` (uncapped)** | **30 FPS lock removed** |
| **VRAM-Resident Lazy Blocks** | `0` (`0 MB`) | **`4,842` (`302.6 MB` in VRAM)** | **+302.6 MB VRAM-resident** |
| **GPU `CARD_COMPARE` Pieces / Frame** | `12,629` | **`5,834`** (`1,837 MB` VRAM hashing skipped/frame) | **-54%** |
| **PCIe GPU→CPU Fetches / Frame** | `1,007` (`63.8 MB`) | **`478` (`29.5 MB`)** | **-54%** |
| **Copy-Back Time & Bytes / Frame** | `30.2 ms` (`47.9 MB`) | **`13.6–18.2 ms` (`25.0 MB`)** | **-40% to -55%** |
| **Peak VRAM Usage** | `7,167 MB / 8,188 MB` | **`5,853 MB / 8,188 MB`** | **-1,314 MB (`1.33 GB` free headroom)** |
| **GPU Busy (`the card's clock`)** | `~90–95%` | **`81–83%`** (`12–14 ms` idle behind CPU submit) | **-10% GPU load** |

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
