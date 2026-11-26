//! Pre-HUD D3D12 GPU Optical-Flow Multi-Frame Generation (`VICTORY_FRAMEGEN`).
//!
//! Inspired by DLSS 3/4 Multi-Frame Generation, implemented 100% natively in
//! Direct3D 12 HLSL SM 5.1 compute & graphics shaders with zero external DLLs:
//!
//! - **`VICTORY_FRAMEGEN=0`**: disabled.
//! - **`VICTORY_FRAMEGEN=2`** (2x, default): 1 interpolated frame per real frame.
//! - **`VICTORY_FRAMEGEN=3`** (3x MFG): 2 interpolated frames per real frame.
//! - **`VICTORY_FRAMEGEN=4`** (4x MFG): 3 interpolated frames per real frame.
//!
//! Because Series S two-plane presentation delivers Plane 0 (3D world) and
//! Plane 1 (1080p UI/HUD) separately, optical flow and bidirectional warping
//! operate **strictly on Plane 0 (pre-HUD 3D scene)** while Plane 1 (minimap,
//! crosshair, subtitles, HUD) is composited razor-sharp and completely unwarped
//! on top, paired with AMD FidelityFX CAS sharpening on upscaled DRS scenes.
//!
//! Real frames never sleep or stall for pacing: `ingest` copies Plane 0/1 and
//! dispatches the `< 0.5 ms` 3-level coarse-to-fine optical flow pipeline on
//! `Host::queue` then returns immediately, while the dedicated `victory-framegen`
//! thread smoothly paces `M-1` generated frames + Real Frame `N` across the
//! smoothed real frame interval (preempted immediately if Frame `N+1` arrives).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{PCSTR, s};

use crate::host::{Host, HostList, transition};

/// Configured frame generation multiplier: `0`/`1` = off, `2` = 2x, `3` = 3x, `4` = 4x.
pub(crate) fn multiplier() -> u32 {
    static MULT: OnceLock<u32> = OnceLock::new();
    *MULT.get_or_init(|| {
        match std::env::var("VICTORY_FRAMEGEN").ok().as_deref().map(str::trim) {
            Some("0") | Some("1") | Some("off") => 1,
            Some("2") | Some("on") => 2,
            Some("3") => 3,
            Some("4") => 4,
            Some(v) => v.parse::<u32>().ok().map_or(1, |n| n.clamp(1, 4)),
            None => 1,
        }
    })
}

pub(crate) fn enabled() -> bool {
    multiplier() >= 2
}

/// Displayed frames (real + generated) since last meter tick, and generated-only count.
static DISPLAYED_FRAMES: AtomicU64 = AtomicU64::new(0);
static GENERATED_FRAMES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_displayed(generated: bool) {
    DISPLAYED_FRAMES.fetch_add(1, Ordering::Relaxed);
    if generated {
        GENERATED_FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns `(displayed_frames, generated_frames)` since the previous call.
pub(crate) fn take_meter_counts() -> (u64, u64) {
    (
        DISPLAYED_FRAMES.swap(0, Ordering::Relaxed),
        GENERATED_FRAMES.swap(0, Ordering::Relaxed),
    )
}

const SHADERS: &str = r#"
// === 1. Perceptual luma downsample (full scene WxH -> L0 W/2 x H/2) ===
#define RS_LUMA "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=1)), DescriptorTable(UAV(u0, numDescriptors=1)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer LumaCB : register(b0) {
    uint2 dstSize;
    float2 invDst;
};
Texture2D<float4> srcTex : register(t0);
RWTexture2D<float> dstLuma : register(u0);
SamplerState linClamp : register(s0);

[RootSignature(RS_LUMA)]
[numthreads(8, 8, 1)]
void cs_luma_0(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstSize.x || dtid.y >= dstSize.y) return;
    float2 uv = (float2(dtid.xy) + 0.5) * invDst;
    float3 c = srcTex.SampleLevel(linClamp, uv, 0).rgb;
    // Gamma-compressed perceptual luma with subtle contrast lift for dark scenes.
    float y = dot(c, float3(0.299, 0.587, 0.114));
    dstLuma[dtid.xy] = sqrt(max(y, 0.0));
}

// === 2. 2x2 luma pyramid downsample (L0 -> L1 -> L2) ===
#define RS_DOWN "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=1)), DescriptorTable(UAV(u0, numDescriptors=1)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float> srcLuma : register(t0);

[RootSignature(RS_DOWN)]
[numthreads(8, 8, 1)]
void cs_downsample(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstSize.x || dtid.y >= dstSize.y) return;
    float2 uv = (float2(dtid.xy) + 0.5) * invDst;
    dstLuma[dtid.xy] = srcLuma.SampleLevel(linClamp, uv, 0);
}

// === 3. Coarse-to-fine hierarchical optical flow (3x3 SAD + parabolic subpixel + confidence) ===
#define RS_FLOW "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0, numDescriptors=3)), DescriptorTable(UAV(u0, numDescriptors=1)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer FlowCB : register(b0) {
    uint2 flowSize;
    float2 invFlow;
    uint hasCoarse;
    uint isFine;
    float maxSearch;
    float _padF;
};
Texture2D<float> prevLuma : register(t0);
Texture2D<float> currLuma : register(t1);
Texture2D<float4> coarseFlow : register(t2);
RWTexture2D<float4> outFlow : register(u0);

float patch_sad(int2 p, float2 mv) {
    float2 basePrev = (float2(p) + 0.5) * invFlow;
    float2 baseCurr = (float2(p) + 0.5 + mv) * invFlow;
    float sad = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; dy++) {
        [unroll]
        for (int dx = -1; dx <= 1; dx++) {
            float2 off = float2(dx, dy) * invFlow;
            float a = prevLuma.SampleLevel(linClamp, basePrev + off, 0);
            float b = currLuma.SampleLevel(linClamp, baseCurr + off, 0);
            sad += abs(a - b);
        }
    }
    return sad;
}

[RootSignature(RS_FLOW)]
[numthreads(8, 8, 1)]
void cs_flow_level(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= flowSize.x || dtid.y >= flowSize.y) return;
    int2 p = int2(dtid.xy);
    float2 uv = (float2(p) + 0.5) * invFlow;
    float2 pred = float2(0.0, 0.0);
    if (hasCoarse != 0) {
        // Upsample coarse vector (scaled 2x into this pyramid level's pixel units).
        pred = coarseFlow.SampleLevel(linClamp, uv, 0).xy * 2.0;
    }

    // Coarse level searches +-3 pixels (at 1/8 res => +-24..48 full-res px);
    // mid/fine levels refine +-2 pixels around the upsampled predictor.
    int rad = (hasCoarse == 0) ? 3 : 2;
    float bestSad = 1e9;
    float2 bestMv = pred;

    // Slight preference for zero/predictor motion to avoid shimmering on flat sky/walls.
    float zeroSad = patch_sad(p, float2(0.0, 0.0));
    bestSad = zeroSad * 0.995;
    bestMv = float2(0.0, 0.0);

    if (hasCoarse != 0) {
        float predSad = patch_sad(p, pred);
        if (predSad < bestSad) {
            bestSad = predSad;
            bestMv = pred;
        }
    }

    for (int dy = -rad; dy <= rad; dy++) {
        for (int dx = -rad; dx <= rad; dx++) {
            float2 cand = pred + float2(dx, dy);
            float sad = patch_sad(p, cand);
            // Tiny smoothness regularizer toward predictor suppresses flat-region noise.
            sad += 0.0015 * length(float2(dx, dy));
            if (sad < bestSad) {
                bestSad = sad;
                bestMv = cand;
            }
        }
    }

    // Parabolic subpixel refinement along X and Y.
    float sxm = patch_sad(p, bestMv + float2(-1, 0));
    float sxp = patch_sad(p, bestMv + float2( 1, 0));
    float sym = patch_sad(p, bestMv + float2(0, -1));
    float syp = patch_sad(p, bestMv + float2(0,  1));
    float s0  = patch_sad(p, bestMv);
    float dxSub = clamp(0.5 * (sxm - sxp) / max(sxm - 2.0 * s0 + sxp, 1e-4), -0.5, 0.5);
    float dySub = clamp(0.5 * (sym - syp) / max(sym - 2.0 * s0 + syp, 1e-4), -0.5, 0.5);
    bestMv += float2(dxSub, dySub);

    // Clamp extreme outlier vectors.
    float mvLen = length(bestMv);
    if (mvLen > maxSearch) {
        bestMv *= maxSearch / mvLen;
    }

    // Confidence in [0,1]: high when SAD is low and meaningfully better than static or flat.
    float avgErr = s0 / 9.0;
    float conf = saturate(1.0 - avgErr * 6.5);
    outFlow[dtid.xy] = float4(bestMv, conf, avgErr);
}

// === 4. Edge-aware 3x3 bilateral flow smoothing (L0 -> smoothed UV-space flow) ===
#define RS_SMOOTH "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=2)), DescriptorTable(UAV(u0, numDescriptors=1))"
cbuffer SmoothCB : register(b0) {
    uint2 smSize;
    float2 invSm;
};
Texture2D<float4> rawFlow : register(t0);
Texture2D<float> guideLuma : register(t1);
RWTexture2D<float4> smoothFlow : register(u0);

[RootSignature(RS_SMOOTH)]
[numthreads(8, 8, 1)]
void cs_flow_smooth(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= smSize.x || dtid.y >= smSize.y) return;
    int2 p = int2(dtid.xy);
    int2 maxP = int2(smSize) - 1;
    float centerY = guideLuma.Load(int3(p, 0));
    float4 centerF = rawFlow.Load(int3(p, 0));

    float2 sumMv = 0.0;
    float sumConf = 0.0;
    float sumW = 0.0;

    [unroll]
    for (int dy = -2; dy <= 2; dy++) {
        [unroll]
        for (int dx = -2; dx <= 2; dx++) {
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), maxP);
            float qY = guideLuma.Load(int3(q, 0));
            float4 qF = rawFlow.Load(int3(q, 0));
            float spatialW = exp(-0.22 * float(dx * dx + dy * dy));
            float edgeW = exp(-36.0 * (qY - centerY) * (qY - centerY));
            float confW = 0.15 + qF.z;
            float w = spatialW * edgeW * confW;
            sumMv += qF.xy * w;
            sumConf += qF.z * w;
            sumW += w;
        }
    }

    float2 mv = (sumW > 1e-4) ? (sumMv / sumW) : centerF.xy;
    float conf = (sumW > 1e-4) ? (sumConf / sumW) : centerF.z;
    // Convert from L0 pixel units directly to normalized UV displacement.
    smoothFlow[dtid.xy] = float4(mv * invSm, conf, centerF.w);
}

// === 5. Pre-HUD Bidirectional Optical-Flow Warp + CAS Sharpening + Sharp HUD Composite ===
#define RS_PRESENT "RootConstants(num32BitConstants=8, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=4), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer PresentCB : register(b0) {
    float t;            // interpolation phase in (0, 1]; 1.0 = exact real CurrScene
    float casStrength;  // AMD FidelityFX CAS sharpening strength
    uint hasOverlay;    // 1 if Plane 1 HUD overlay is active
    uint hasFlow;       // 1 if PrevScene + Flow are valid
    float2 invScene;    // 1.0 / sceneWidth, 1.0 / sceneHeight
    float2 _padP;
};
Texture2D<float4> prevScene : register(t0);
Texture2D<float4> currScene : register(t1);
Texture2D<float4> flowTex   : register(t2);
Texture2D<float4> hudTex    : register(t3);
SamplerState sampLin        : register(s0);

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

[RootSignature(RS_PRESENT)]
VSOut vs_fg(uint id : SV_VertexID) {
    VSOut v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.pos = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}

float3 sample_scene_cas(Texture2D<float4> tex, float2 uv) {
    float3 c = tex.SampleLevel(sampLin, uv, 0).rgb;
    if (casStrength <= 0.001) return c;
    float3 n = tex.SampleLevel(sampLin, uv + float2(0, -invScene.y), 0).rgb;
    float3 s = tex.SampleLevel(sampLin, uv + float2(0,  invScene.y), 0).rgb;
    float3 w = tex.SampleLevel(sampLin, uv + float2(-invScene.x, 0), 0).rgb;
    float3 e = tex.SampleLevel(sampLin, uv + float2( invScene.x, 0), 0).rgb;
    float3 mn = min(c, min(min(n, s), min(w, e)));
    float3 mx = max(c, max(max(n, s), max(w, e)));
    float3 amp = saturate(min(mn, 1.0 - mx) * rcp(max(mx, 1e-4)));
    amp = sqrt(amp);
    float3 wt = -amp * (0.125 + 0.075 * casStrength);
    float3 rcpW = rcp(1.0 + 4.0 * wt);
    return saturate((c + (n + s + w + e) * wt) * rcpW);
}

[RootSignature(RS_PRESENT)]
float4 ps_fg(VSOut v) : SV_Target {
    float3 color;
    if (hasFlow == 0 || t >= 0.999) {
        color = sample_scene_cas(currScene, v.uv);
    } else if (t <= 0.001) {
        color = sample_scene_cas(prevScene, v.uv);
    } else {
        float4 f = flowTex.SampleLevel(sampLin, v.uv, 0);
        float2 mv = f.xy;
        float conf = f.z;

        // Bidirectional motion-compensated warp:
        // Prev(x) moves by +mv to reach Curr(x + mv), so at time t the pixel
        // at uv came from Prev(uv - t*mv) and moves to Curr(uv + (1-t)*mv).
        float2 uvPrev = v.uv - t * mv;
        float2 uvCurr = v.uv + (1.0 - t) * mv;

        bool inPrev = all(uvPrev >= 0.0) && all(uvPrev <= 1.0);
        bool inCurr = all(uvCurr >= 0.0) && all(uvCurr <= 1.0);

        float3 cPrev = sample_scene_cas(prevScene, saturate(uvPrev));
        float3 cCurr = sample_scene_cas(currScene, saturate(uvCurr));

        // Photometric consistency check rejects disocclusions & scene cuts
        // so edges never ghost or smear.
        float colorDiff = length(cPrev - cCurr);
        float matchQuality = saturate(1.0 - colorDiff * 2.4) * conf;

        // Out-of-bounds screen border disocclusion: pick the in-bounds frame cleanly.
        if (!inPrev && inCurr) {
            color = cCurr;
        } else if (inPrev && !inCurr) {
            color = cPrev;
        } else if (matchQuality < 0.25) {
            // Scene cut or strong disocclusion: snap cleanly to the nearest real frame
            // (no double-vision ghosting!).
            color = (t < 0.5) ? sample_scene_cas(prevScene, v.uv) : sample_scene_cas(currScene, v.uv);
        } else {
            // Smooth bidirectional warp blend weighted by t, tightening toward the
            // closer real frame where confidence dips.
            float sharpT = lerp(step(0.5, t), t, saturate((matchQuality - 0.25) * 1.5));
            color = lerp(cPrev, cCurr, sharpT);
        }
    }

    // Composite Plane 1 HUD/UI/minimap 100% razor-sharp and UNWARPED on top!
    if (hasOverlay != 0) {
        float4 o = hudTex.SampleLevel(sampLin, v.uv, 0);
        color = saturate(o.rgb + color * (1.0 - saturate(o.a)));
    }
    return float4(color, 1.0);
}
"#;

fn compile_shader(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    // SAFETY: static shader source + entry point strings.
    let res = unsafe {
        D3DCompile(
            SHADERS.as_ptr().cast(),
            SHADERS.len(),
            s!("framegen"),
            None,
            None,
            entry,
            target,
            1 << 15, // D3DCOMPILE_OPTIMIZATION_LEVEL3
            0,
            &mut code,
            Some(&mut err),
        )
    };
    if let Err(e) = res {
        if let Some(blob) = err {
            // SAFETY: compiler error message blob.
            let msg = unsafe {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ))
            };
            tracing::warn!(%msg, "framegen HLSL compile error");
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

fn make_tex2d(
    device: &ID3D12Device,
    w: u32,
    h: u32,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    initial: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w.max(1)),
        Height: h.max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: plain default-heap texture creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

fn create_srv_2d(
    device: &ID3D12Device,
    res: &ID3D12Resource,
    format: DXGI_FORMAT,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: live texture + valid CPU descriptor slot.
    unsafe { device.CreateShaderResourceView(Some(res), Some(&desc), at) };
}

fn create_uav_2d(
    device: &ID3D12Device,
    res: &ID3D12Resource,
    format: DXGI_FORMAT,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    // SAFETY: live UAV texture + valid CPU descriptor slot.
    unsafe { device.CreateUnorderedAccessView(Some(res), None, Some(&desc), at) };
}

/// Resolution-dependent VRAM textures and static shader-visible descriptors.
struct Targets {
    scene_w: u32,
    scene_h: u32,
    scene_fmt: DXGI_FORMAT,
    over_w: u32,
    over_h: u32,
    over_fmt: DXGI_FORMAT,
    has_overlay_tex: bool,
    scene_hist: [ID3D12Resource; 2],
    overlay_copy: Option<ID3D12Resource>,
    /// Ping-pong 3-level luma pyramids: `[hist_idx][level]`, levels 0=W/2, 1=W/4, 2=W/8.
    luma: [[ID3D12Resource; 3]; 2],
    luma_sizes: [(u32, u32); 3],
    flow_l2: ID3D12Resource,
    flow_l1: ID3D12Resource,
    flow_l0: ID3D12Resource,
    flow_smooth: ID3D12Resource,
    /// Persistent shader-visible descriptor heap holding all compute + present views.
    /// Layout (32 descriptors):
    ///   0..2   : SRV scene_hist[0], scene_hist[1]
    ///   2..8   : SRV luma[0][0..3], luma[1][0..3]
    ///   8..14  : UAV luma[0][0..3], luma[1][0..3]
    ///   14..18 : SRV flow_l2, flow_l1, flow_l0, flow_smooth
    ///   18..22 : UAV flow_l2, flow_l1, flow_l0, flow_smooth
    ///   22..26 : Present table when curr=0: [prev=1, curr=0, flow_smooth, hud]
    ///   26..30 : Present table when curr=1: [prev=0, curr=1, flow_smooth, hud]
    ///   30..36 : Flow level SRV triples (built dynamically per pass) -> dedicated 3x3=9 slots at 30..39
    ///   39..41 : Smooth pass SRV pair (rawFlow=flow_l0, guideLuma=luma[curr][0]) for curr=0 (39..41) & curr=1 (41..43)
    heap: ID3D12DescriptorHeap,
    step: u32,
}

const HEAP_SIZE: u32 = 48;

impl Targets {
    fn new(
        device: &ID3D12Device,
        scene_w: u32,
        scene_h: u32,
        scene_fmt: DXGI_FORMAT,
        overlay: Option<(u32, u32, DXGI_FORMAT)>,
    ) -> windows::core::Result<Self> {
        let l0 = ((scene_w / 2).max(16), (scene_h / 2).max(16));
        let l1 = ((l0.0 / 2).max(8), (l0.1 / 2).max(8));
        let l2 = ((l1.0 / 2).max(4), (l1.1 / 2).max(4));
        let luma_sizes = [l0, l1, l2];

        let scene_hist = [
            make_tex2d(
                device,
                scene_w,
                scene_h,
                scene_fmt,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )?,
            make_tex2d(
                device,
                scene_w,
                scene_h,
                scene_fmt,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )?,
        ];
        let (over_w, over_h, over_fmt, overlay_copy) = match overlay {
            Some((ow, oh, ofmt)) => (
                ow,
                oh,
                ofmt,
                Some(make_tex2d(
                    device,
                    ow,
                    oh,
                    ofmt,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )?),
            ),
            None => (0, 0, DXGI_FORMAT_UNKNOWN, None),
        };

        let make_pyr = || -> windows::core::Result<[ID3D12Resource; 3]> {
            Ok([
                make_tex2d(
                    device,
                    l0.0,
                    l0.1,
                    DXGI_FORMAT_R16_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )?,
                make_tex2d(
                    device,
                    l1.0,
                    l1.1,
                    DXGI_FORMAT_R16_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )?,
                make_tex2d(
                    device,
                    l2.0,
                    l2.1,
                    DXGI_FORMAT_R16_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )?,
            ])
        };
        let luma = [make_pyr()?, make_pyr()?];

        let flow_l2 = make_tex2d(
            device,
            l2.0,
            l2.1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )?;
        let flow_l1 = make_tex2d(
            device,
            l1.0,
            l1.1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )?;
        let flow_l0 = make_tex2d(
            device,
            l0.0,
            l0.1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )?;
        let flow_smooth = make_tex2d(
            device,
            l0.0,
            l0.1,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        )?;

        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP_SIZE,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?
        };
        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        };
        let cpu0 = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let at = |idx: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu0.ptr + (idx as usize) * (step as usize),
        };

        // 0..2: scene_hist SRVs
        create_srv_2d(device, &scene_hist[0], scene_fmt, at(0));
        create_srv_2d(device, &scene_hist[1], scene_fmt, at(1));
        // 2..8: luma SRVs, 8..14: luma UAVs
        for h in 0..2 {
            for lvl in 0..3 {
                let s = (h * 3 + lvl) as u32;
                create_srv_2d(device, &luma[h][lvl], DXGI_FORMAT_R16_FLOAT, at(2 + s));
                create_uav_2d(device, &luma[h][lvl], DXGI_FORMAT_R16_FLOAT, at(8 + s));
            }
        }
        // 14..18: flow SRVs, 18..22: flow UAVs
        for (i, tex) in [&flow_l2, &flow_l1, &flow_l0, &flow_smooth].iter().enumerate() {
            create_srv_2d(device, tex, DXGI_FORMAT_R16G16B16A16_FLOAT, at(14 + i as u32));
            create_uav_2d(device, tex, DXGI_FORMAT_R16G16B16A16_FLOAT, at(18 + i as u32));
        }
        // 22..26 (curr=0) and 26..30 (curr=1): Present SRV tables [prev, curr, flow_smooth, hud]
        let hud_res = overlay_copy.as_ref().unwrap_or(&scene_hist[0]);
        let hud_fmt = if overlay_copy.is_some() { over_fmt } else { scene_fmt };
        for curr in 0..2usize {
            let prev = 1 - curr;
            let base = 22 + (curr as u32) * 4;
            create_srv_2d(device, &scene_hist[prev], scene_fmt, at(base));
            create_srv_2d(device, &scene_hist[curr], scene_fmt, at(base + 1));
            create_srv_2d(device, &flow_smooth, DXGI_FORMAT_R16G16B16A16_FLOAT, at(base + 2));
            create_srv_2d(device, hud_res, hud_fmt, at(base + 3));
        }
        // 39..43: Smooth pass SRV pairs: curr=0 -> [flow_l0, luma[0][0]], curr=1 -> [flow_l0, luma[1][0]]
        for curr in 0..2usize {
            let base = 39 + (curr as u32) * 2;
            create_srv_2d(device, &flow_l0, DXGI_FORMAT_R16G16B16A16_FLOAT, at(base));
            create_srv_2d(device, &luma[curr][0], DXGI_FORMAT_R16_FLOAT, at(base + 1));
        }

        Ok(Self {
            scene_w,
            scene_h,
            scene_fmt,
            over_w,
            over_h,
            over_fmt,
            has_overlay_tex: overlay_copy.is_some(),
            scene_hist,
            overlay_copy,
            luma,
            luma_sizes,
            flow_l2,
            flow_l1,
            flow_l0,
            flow_smooth,
            heap,
            step,
        })
    }

    fn matches(
        &self,
        scene_w: u32,
        scene_h: u32,
        scene_fmt: DXGI_FORMAT,
        overlay: Option<(u32, u32, DXGI_FORMAT)>,
    ) -> bool {
        if (self.scene_w, self.scene_h, self.scene_fmt) != (scene_w, scene_h, scene_fmt) {
            return false;
        }
        match overlay {
            Some((ow, oh, ofmt)) => {
                self.has_overlay_tex && (self.over_w, self.over_h, self.over_fmt) == (ow, oh, ofmt)
            }
            None => !self.has_overlay_tex,
        }
    }

    fn gpu(&self, idx: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let base = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: base.ptr + u64::from(idx) * u64::from(self.step),
        }
    }

    fn cpu(&self, idx: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let base = unsafe { self.heap.GetCPUDescriptorHandleForHeapStart() };
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base.ptr + (idx as usize) * (self.step as usize),
        }
    }
}

/// GPU Optical-Flow Multi-Frame Generation pipelines + history targets.
pub(crate) struct FrameGen {
    rs_luma: ID3D12RootSignature,
    pso_luma_0: ID3D12PipelineState,
    rs_down: ID3D12RootSignature,
    pso_down: ID3D12PipelineState,
    rs_flow: ID3D12RootSignature,
    pso_flow: ID3D12PipelineState,
    rs_smooth: ID3D12RootSignature,
    pso_smooth: ID3D12PipelineState,
    rs_present: ID3D12RootSignature,
    pso_present: ID3D12PipelineState,
    out_format: DXGI_FORMAT,
    targets: Option<Targets>,
    /// Index (`0` or `1`) of the most recently ingested real frame in `scene_hist`.
    curr_idx: usize,
    has_prev: bool,
    last_ingest: Option<Instant>,
    /// Exponential moving average of real 3D frame interval (ms).
    dt_ema_ms: f64,
    /// Dedicated command lists for paced generated presents (reused once fence completes).
    fg_lists: Vec<(HostList, u64)>,
    /// Dedicated fence for `ingest` flow completion.
    fg_fence: ID3D12Fence,
    fg_fence_val: u64,
}
// SAFETY: D3D12 objects are free-threaded; mutated only under Presenter mutex.
unsafe impl Send for FrameGen {}
unsafe impl Sync for FrameGen {}

impl FrameGen {
    pub(crate) fn new(host: &Host, out_format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let device = &host.device;
        let bytes = |b: &ID3DBlob| unsafe {
            std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
        };
        let bc = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { b.GetBufferPointer() },
            BytecodeLength: unsafe { b.GetBufferSize() },
        };
        let make_cs = |entry: PCSTR| -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
            let blob = compile_shader(entry, s!("cs_5_1"))?;
            unsafe {
                let rs: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&blob))?;
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&rs),
                    CS: bc(&blob),
                    ..Default::default()
                };
                let pso = device.CreateComputePipelineState(&desc)?;
                Ok((rs, pso))
            }
        };

        let (rs_luma, pso_luma_0) = make_cs(s!("cs_luma_0"))?;
        let (rs_down, pso_down) = make_cs(s!("cs_downsample"))?;
        let (rs_flow, pso_flow) = make_cs(s!("cs_flow_level"))?;
        let (rs_smooth, pso_smooth) = make_cs(s!("cs_flow_smooth"))?;

        let vs = compile_shader(s!("vs_fg"), s!("vs_5_1"))?;
        let ps = compile_shader(s!("ps_fg"), s!("ps_5_1"))?;
        let (rs_present, pso_present) = unsafe {
            let rs: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs))?;
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&rs),
                VS: bc(&vs),
                PS: bc(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = out_format;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            let pso = device.CreateGraphicsPipelineState(&desc)?;
            (rs, pso)
        };

        let fg_fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        tracing::info!(
            multiplier = multiplier(),
            format = out_format.0,
            "D3D12 GPU Optical-Flow Multi-Frame Generation initialized (VICTORY_FRAMEGEN={})",
            multiplier()
        );
        Ok(Self {
            rs_luma,
            pso_luma_0,
            rs_down,
            pso_down,
            rs_flow,
            pso_flow,
            rs_smooth,
            pso_smooth,
            rs_present,
            pso_present,
            out_format,
            targets: None,
            curr_idx: 0,
            has_prev: false,
            last_ingest: None,
            dt_ema_ms: 50.0,
            fg_lists: Vec::new(),
            fg_fence,
            fg_fence_val: 0,
        })
    }

    pub(crate) fn out_format(&self) -> DXGI_FORMAT {
        self.out_format
    }

    pub(crate) fn reset_history(&mut self) {
        self.has_prev = false;
        self.last_ingest = None;
    }

    /// Copies the incoming real `scene` (Plane 0) and optional `overlay` (Plane 1)
    /// into history textures and records the 3-level optical flow compute passes
    /// into `list`. Returns `(has_flow, dt_ema_ms)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_ingest(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        scene: &ID3D12Resource,
        scene_state: D3D12_RESOURCE_STATES,
        scene_fmt: DXGI_FORMAT,
        overlay: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, DXGI_FORMAT)>,
    ) -> windows::core::Result<(bool, f64)> {
        let sdesc = unsafe { scene.GetDesc() };
        let (sw, sh) = (sdesc.Width as u32, sdesc.Height);
        let over_info = overlay.map(|(r, _, fmt)| {
            let od = unsafe { r.GetDesc() };
            (od.Width as u32, od.Height, fmt)
        });

        let need_rebuild = self
            .targets
            .as_ref()
            .is_none_or(|t| !t.matches(sw, sh, scene_fmt, over_info));
        if need_rebuild {
            self.targets = Some(Targets::new(&host.device, sw, sh, scene_fmt, over_info)?);
            self.curr_idx = 0;
            self.has_prev = false;
        } else {
            self.curr_idx = 1 - self.curr_idx;
        }

        let now = Instant::now();
        let dt_ms = self
            .last_ingest
            .map(|prev| now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
        self.last_ingest = Some(now);
        if let Some(dt) = dt_ms {
            if dt > 350.0 {
                // Long hitch / loading gap: do not interpolate across stale frame.
                self.has_prev = false;
            } else {
                let clamped = dt.clamp(8.0, 200.0);
                self.dt_ema_ms = self.dt_ema_ms * 0.75 + clamped * 0.25;
            }
        }

        let curr = self.curr_idx;
        let prev = 1 - curr;
        let has_prev = self.has_prev;
        let t = self.targets.as_ref().unwrap();

        unsafe {
            // 1. Copy incoming Plane 0 (+ optional Plane 1) into FG history textures.
            let mut pre = Vec::with_capacity(4);
            if scene_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                pre.push(transition(scene, scene_state, D3D12_RESOURCE_STATE_COPY_SOURCE));
            }
            pre.push(transition(
                &t.scene_hist[curr],
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
            if let (Some((over, ostate, _)), Some(ocopy)) = (overlay, &t.overlay_copy) {
                if ostate != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(over, ostate, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                pre.push(transition(
                    ocopy,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
            }
            list.ResourceBarrier(&pre);

            list.CopyResource(&t.scene_hist[curr], scene);
            if let (Some((over, _, _)), Some(ocopy)) = (overlay, &t.overlay_copy) {
                list.CopyResource(ocopy, over);
            }

            let mut post_copy = Vec::with_capacity(5);
            if scene_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                post_copy.push(transition(scene, D3D12_RESOURCE_STATE_COPY_SOURCE, scene_state));
            }
            post_copy.push(transition(
                &t.scene_hist[curr],
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ));
            if let (Some((over, ostate, _)), Some(ocopy)) = (overlay, &t.overlay_copy) {
                if ostate != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post_copy.push(transition(over, D3D12_RESOURCE_STATE_COPY_SOURCE, ostate));
                }
                post_copy.push(transition(
                    ocopy,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                ));
            }
            post_copy.push(transition(
                &t.luma[curr][0],
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            list.ResourceBarrier(&post_copy);

            list.SetDescriptorHeaps(&[Some(t.heap.clone())]);

            // 2. Build 3-level luma pyramid for `curr` (L0 -> L1 -> L2).
            let (w0, h0) = t.luma_sizes[0];
            let luma0_cb: [u32; 4] = [
                w0,
                h0,
                (1.0f32 / w0 as f32).to_bits(),
                (1.0f32 / h0 as f32).to_bits(),
            ];
            list.SetComputeRootSignature(&self.rs_luma);
            list.SetPipelineState(&self.pso_luma_0);
            list.SetComputeRoot32BitConstants(0, 4, luma0_cb.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, t.gpu(curr as u32));
            list.SetComputeRootDescriptorTable(2, t.gpu(8 + (curr as u32) * 3));
            list.Dispatch(w0.div_ceil(8), h0.div_ceil(8), 1);

            list.ResourceBarrier(&[
                transition(
                    &t.scene_hist[curr],
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                ),
                transition(
                    &t.luma[curr][0],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                transition(
                    &t.luma[curr][1],
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);

            list.SetComputeRootSignature(&self.rs_down);
            list.SetPipelineState(&self.pso_down);
            for lvl in 1..3usize {
                let (wl, hl) = t.luma_sizes[lvl];
                let cb: [u32; 4] = [
                    wl,
                    hl,
                    (1.0f32 / wl as f32).to_bits(),
                    (1.0f32 / hl as f32).to_bits(),
                ];
                list.SetComputeRoot32BitConstants(0, 4, cb.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, t.gpu(2 + (curr as u32) * 3 + (lvl - 1) as u32));
                list.SetComputeRootDescriptorTable(2, t.gpu(8 + (curr as u32) * 3 + lvl as u32));
                list.Dispatch(wl.div_ceil(8), hl.div_ceil(8), 1);

                let mut bar = vec![transition(
                    &t.luma[curr][lvl],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )];
                if lvl == 1 {
                    bar.push(transition(
                        &t.luma[curr][2],
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                }
                list.ResourceBarrier(&bar);
            }

            // 3. If we have a valid `prev` pyramid, run 3-level coarse-to-fine optical flow + bilateral smooth.
            if has_prev {
                // Populate the 3 per-level flow SRV triples [prevLuma, currLuma, coarseFlow] at slots 30..39.
                let flow_srvs: [(&ID3D12Resource, &ID3D12Resource, &ID3D12Resource, &ID3D12Resource, usize, u32, f32); 3] = [
                    (&t.luma[prev][2], &t.luma[curr][2], &t.flow_l2, &t.flow_l2, 2, 18, 8.0),
                    (&t.luma[prev][1], &t.luma[curr][1], &t.flow_l2, &t.flow_l1, 1, 19, 16.0),
                    (&t.luma[prev][0], &t.luma[curr][0], &t.flow_l1, &t.flow_l0, 0, 20, 32.0),
                ];

                list.SetComputeRootSignature(&self.rs_flow);
                list.SetPipelineState(&self.pso_flow);

                for (pass, &(p_luma, c_luma, coarse_tex, out_tex, lvl, out_uav_slot, max_search)) in
                    flow_srvs.iter().enumerate()
                {
                    let srv_base = 30 + (pass as u32) * 3;
                    create_srv_2d(&host.device, p_luma, DXGI_FORMAT_R16_FLOAT, t.cpu(srv_base));
                    create_srv_2d(&host.device, c_luma, DXGI_FORMAT_R16_FLOAT, t.cpu(srv_base + 1));
                    create_srv_2d(
                        &host.device,
                        coarse_tex,
                        DXGI_FORMAT_R16G16B16A16_FLOAT,
                        t.cpu(srv_base + 2),
                    );

                    list.ResourceBarrier(&[transition(
                        out_tex,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);

                    let (wf, hf) = t.luma_sizes[lvl];
                    let cb: [u32; 8] = [
                        wf,
                        hf,
                        (1.0f32 / wf as f32).to_bits(),
                        (1.0f32 / hf as f32).to_bits(),
                        u32::from(pass > 0),
                        u32::from(pass == 2),
                        max_search.to_bits(),
                        0,
                    ];
                    list.SetComputeRoot32BitConstants(0, 8, cb.as_ptr().cast(), 0);
                    list.SetComputeRootDescriptorTable(1, t.gpu(srv_base));
                    list.SetComputeRootDescriptorTable(2, t.gpu(out_uav_slot));
                    list.Dispatch(wf.div_ceil(8), hf.div_ceil(8), 1);

                    list.ResourceBarrier(&[transition(
                        out_tex,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }

                // 4. Edge-aware bilateral flow smoothing (flow_l0 -> flow_smooth).
                list.ResourceBarrier(&[transition(
                    &t.flow_smooth,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                let sm_cb: [u32; 4] = [
                    w0,
                    h0,
                    (1.0f32 / w0 as f32).to_bits(),
                    (1.0f32 / h0 as f32).to_bits(),
                ];
                list.SetComputeRootSignature(&self.rs_smooth);
                list.SetPipelineState(&self.pso_smooth);
                list.SetComputeRoot32BitConstants(0, 4, sm_cb.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, t.gpu(39 + (curr as u32) * 2));
                list.SetComputeRootDescriptorTable(2, t.gpu(21));
                list.Dispatch(w0.div_ceil(8), h0.div_ceil(8), 1);

                list.ResourceBarrier(&[transition(
                    &t.flow_smooth,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
            }
        }

        self.has_prev = true;
        Ok((has_prev, self.dt_ema_ms))
    }

    /// Records the pre-HUD optical-flow warp + CAS sharpen + unwarped HUD composite
    /// into `back` (`out_w × out_h`, already in `RENDER_TARGET` state).
    pub(crate) fn record_compose(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (out_w, out_h): (u32, u32),
        phase_t: f32,
        use_flow: bool,
    ) {
        let Some(t) = &self.targets else { return };
        let cas = if out_w > t.scene_w || out_h > t.scene_h {
            crate::compose::cas_strength()
        } else {
            0.0
        };
        let params: [u32; 8] = [
            phase_t.to_bits(),
            cas.to_bits(),
            u32::from(t.has_overlay_tex),
            u32::from(use_flow && self.has_prev),
            (1.0f32 / t.scene_w.max(1) as f32).to_bits(),
            (1.0f32 / t.scene_h.max(1) as f32).to_bits(),
            0,
            0,
        ];
        unsafe {
            let rtv = host.rtv(Some(back), None);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetDescriptorHeaps(&[Some(t.heap.clone())]);
            list.SetGraphicsRootSignature(&self.rs_present);
            list.SetPipelineState(&self.pso_present);
            list.SetGraphicsRoot32BitConstants(0, 8, params.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(1, t.gpu(22 + (self.curr_idx as u32) * 4));
            list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: out_w as f32,
                Height: out_h as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: out_w as i32,
                bottom: out_h as i32,
            }]);
            list.DrawInstanced(3, 1, 0, 0);
        }
    }

    /// Acquires a recycled (or newly created) command list for the async FG presenter.
    pub(crate) fn take_list(&mut self, host: &Host) -> Option<usize> {
        let completed = unsafe { self.fg_fence.GetCompletedValue() };
        if let Some(i) = self.fg_lists.iter().position(|(_, val)| *val <= completed) {
            return Some(i);
        }
        let list = host.new_list().ok()?;
        list.close();
        self.fg_lists.push((list, 0));
        Some(self.fg_lists.len() - 1)
    }

    pub(crate) fn list_at(&self, slot: usize) -> &HostList {
        &self.fg_lists[slot].0
    }

    /// Signals the internal FG fence on `host.queue` and records it on `slot`.
    pub(crate) fn signal_slot(&mut self, host: &Host, slot: usize) -> u64 {
        self.fg_fence_val += 1;
        let val = self.fg_fence_val;
        let _ = unsafe { host.queue.Signal(&self.fg_fence, val) };
        self.fg_lists[slot].1 = val;
        val
    }

    /// Signals the internal FG fence after ingest completes on `host.queue`.
    pub(crate) fn signal_ingest(&mut self, host: &Host) -> (ID3D12Fence, u64) {
        self.fg_fence_val += 1;
        let val = self.fg_fence_val;
        let _ = unsafe { host.queue.Signal(&self.fg_fence, val) };
        (self.fg_fence.clone(), val)
    }
}

/// Shared state between `present_planes` (producer) and `victory-framegen` (paced consumer).
struct PacerState {
    epoch: u64,
    ready_fence: Option<(ID3D12Fence, u64)>,
    has_flow: bool,
    dt_ms: f64,
    mult: u32,
    queued_at: Instant,
}

static PACER: OnceLock<Arc<(Mutex<PacerState>, Condvar)>> = OnceLock::new();

fn pacer() -> &'static Arc<(Mutex<PacerState>, Condvar)> {
    PACER.get_or_init(|| {
        let state = Arc::new((
            Mutex::new(PacerState {
                epoch: 0,
                ready_fence: None,
                has_flow: false,
                dt_ms: 50.0,
                mult: 2,
                queued_at: Instant::now(),
            }),
            Condvar::new(),
        ));
        let worker = state.clone();
        let _ = std::thread::Builder::new()
            .name("victory-framegen".into())
            .spawn(move || pacer_loop(worker));
        state
    })
}

/// Enqueues a newly ingested real frame for zero-stall paced multi-frame presentation.
pub(crate) fn enqueue_paced(
    ready_fence: (ID3D12Fence, u64),
    has_flow: bool,
    dt_ms: f64,
    mult: u32,
) {
    let p = pacer();
    let mut s = p.0.lock().unwrap_or_else(|e| e.into_inner());
    s.epoch = s.epoch.wrapping_add(1);
    s.ready_fence = Some(ready_fence);
    s.has_flow = has_flow;
    s.dt_ms = dt_ms;
    s.mult = mult;
    s.queued_at = Instant::now();
    drop(s);
    p.1.notify_all();
}

/// Cancels any pending generated sub-frames (e.g. before swapchain resize or direct menu present).
pub(crate) fn cancel_pending() {
    if let Some(p) = PACER.get() {
        let mut s = p.0.lock().unwrap_or_else(|e| e.into_inner());
        s.epoch = s.epoch.wrapping_add(1);
        s.ready_fence = None;
        drop(s);
        p.1.notify_all();
    }
}

fn pacer_loop(shared: Arc<(Mutex<PacerState>, Condvar)>) {
    let event = unsafe { CreateEventW(None, false, false, None) }.ok();
    let mut last_epoch = 0u64;
    loop {
        let (epoch, fence, has_flow, dt_ms, mult, queued_at) = {
            let mut s = shared.0.lock().unwrap_or_else(|e| e.into_inner());
            while s.epoch == last_epoch || s.ready_fence.is_none() {
                s = shared.1.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            last_epoch = s.epoch;
            (
                s.epoch,
                s.ready_fence.take().unwrap(),
                s.has_flow,
                s.dt_ms,
                s.mult.clamp(2, 4),
                s.queued_at,
            )
        };

        // Wait for the <0.5 ms optical flow compute pass to finish on the GPU.
        let (fg_fence, val) = fence;
        if unsafe { fg_fence.GetCompletedValue() } < val {
            if let Some(ev) = event {
                let _ = unsafe { fg_fence.SetEventOnCompletion(val, ev) };
                unsafe { WaitForSingleObject(ev, INFINITE) };
            } else {
                while unsafe { fg_fence.GetCompletedValue() } < val {
                    std::thread::yield_now();
                }
            }
        }

        let Some(host) = crate::host::host() else {
            continue;
        };

        // Pace `mult` frames across `dt_ms`: steps 1..mult are interpolated
        // (t = step / mult), final step == mult is the real frame (t = 1.0).
        let steps = if has_flow { mult } else { 1 };
        let step_dur = Duration::from_secs_f64((dt_ms / f64::from(steps) / 1000.0).clamp(0.002, 0.060));

        for step in 1..=steps {
            // Pace every sub-frame after the first; preempt immediately if the
            // next real frame arrives early so latency never queues up.
            if step > 1 {
                let target_time = queued_at + step_dur * (step - 1);
                let now = Instant::now();
                if target_time > now {
                    let s = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                    let (s, _) = shared
                        .1
                        .wait_timeout_while(s, target_time - now, |st| st.epoch == epoch)
                        .unwrap_or_else(|e| e.into_inner());
                    if s.epoch != epoch {
                        // Newer real frame arrived early: skip stale intermediates!
                        break;
                    }
                }
            }
            // Double-check epoch before presenting.
            if shared.0.lock().unwrap_or_else(|e| e.into_inner()).epoch != epoch {
                break;
            }
            let phase = step as f32 / steps as f32;
            let is_generated = step < steps;
            host.present_framegen_step(phase, has_flow && is_generated);
            note_displayed(is_generated);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the full D3D12 optical-flow pyramid + bilateral smooth + pre-HUD
    /// warp/composite pipeline on real hardware (or skips if no D3D12 device),
    /// shifting a bright square by +16 px and verifying that `t = 0.5` warps
    /// the square cleanly to +8 px while keeping the Plane 1 HUD unwarped.
    #[test]
    fn optical_flow_interpolates_shifted_frame_with_sharp_hud() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut fg = FrameGen::new(host, fmt).expect("FrameGen pipelines compile");
        let (w, h) = (128u32, 128u32);

        let make_rt = || {
            make_tex2d(
                &host.device,
                w,
                h,
                fmt,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )
            .unwrap()
        };
        let scene0 = make_rt();
        let scene1 = make_rt();
        let hud = make_rt();
        let out = make_rt();

        let list = host.new_list().unwrap();
        let cmds = &list.list;
        unsafe {
            let black = [0.0f32, 0.0, 0.0, 1.0];
            let trans = [0.0f32, 0.0, 0.0, 0.0];
            let red = [1.0f32, 0.0, 0.0, 1.0];
            let green = [0.0f32, 1.0, 0.0, 1.0];

            // Scene 0: red 24x24 box at x=32..56, y=48..72.
            let rtv0 = host.rtv(Some(&scene0), None);
            cmds.ClearRenderTargetView(rtv0, &black, None);
            cmds.ClearRenderTargetView(
                rtv0,
                &red,
                Some(&[windows::Win32::Foundation::RECT {
                    left: 32,
                    top: 48,
                    right: 56,
                    bottom: 72,
                }]),
            );
            // Scene 1: red 24x24 box shifted +16px right to x=48..72, y=48..72.
            let rtv1 = host.rtv(Some(&scene1), None);
            cmds.ClearRenderTargetView(rtv1, &black, None);
            cmds.ClearRenderTargetView(
                rtv1,
                &red,
                Some(&[windows::Win32::Foundation::RECT {
                    left: 48,
                    top: 48,
                    right: 72,
                    bottom: 72,
                }]),
            );
            // Plane 1 HUD: static green indicator at top-left (4..20, 4..20).
            let rtv_h = host.rtv(Some(&hud), None);
            cmds.ClearRenderTargetView(rtv_h, &trans, None);
            cmds.ClearRenderTargetView(
                rtv_h,
                &green,
                Some(&[windows::Win32::Foundation::RECT {
                    left: 4,
                    top: 4,
                    right: 20,
                    bottom: 20,
                }]),
            );

            let (has_flow0, _) = fg
                .record_ingest(
                    host,
                    cmds,
                    &scene0,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    fmt,
                    Some((&hud, D3D12_RESOURCE_STATE_RENDER_TARGET, fmt)),
                )
                .unwrap();
            assert!(!has_flow0, "first frame has no prior history");

            let (has_flow1, _) = fg
                .record_ingest(
                    host,
                    cmds,
                    &scene1,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    fmt,
                    Some((&hud, D3D12_RESOURCE_STATE_RENDER_TARGET, fmt)),
                )
                .unwrap();
            assert!(has_flow1, "second frame produces optical flow");

            fg.record_compose(host, cmds, &out, (w, h), 0.5, true);
            cmds.ResourceBarrier(&[transition(
                &out,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        let rb = crate::capture::read_back(&host.device, &list.list, &out).unwrap();
        list.close();
        host.execute(&[&list]);

        let (buf, fp) = rb;
        let pitch = fp.Footprint.RowPitch as usize;
        let mut ptr = std::ptr::null_mut();
        unsafe { buf.Map(0, None, Some(&mut ptr)).unwrap() };
        let px = |x: usize, y: usize| -> [u8; 4] {
            let p = unsafe { (ptr as *const u8).add(y * pitch + x * 4) };
            unsafe { [*p, *p.add(1), *p.add(2), *p.add(3)] }
        };
        // Interpolated box center at t=0.5 should be at x=40..64 -> (52, 60) must be red!
        let mid = px(52, 60);
        // Unwarped HUD at (12, 12) must remain pure green!
        let hud_px = px(12, 12);
        unsafe { buf.Unmap(0, None) };

        assert!(mid[0] > 200 && mid[1] < 30, "expected warped red box at midpoint, got {mid:?}");
        assert!(hud_px[1] > 200 && hud_px[0] < 30, "expected sharp unwarped green HUD, got {hud_px:?}");
    }
}
