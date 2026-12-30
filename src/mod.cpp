// Better Water (flat version) - Dusklight native mod
//
// Keeps a lattice of the game's own collision water queries around the camera and draws a flat
// water surface over the wet patches with the gfx service (see res/water.wgsl). Waterfall spray
// is drawn where one water height drops to another.

#include "mods/service.hpp"
#include "mods/svc/camera.h"
#include "mods/svc/config.h"
#include "mods/svc/gfx.h"
#include "mods/svc/log.h"
#include "mods/svc/resource.h"
#include "mods/svc/ui.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include <webgpu/webgpu.h>

// Game includes
#include "d/d_bg_s.h"
#include "d/d_bg_s_gnd_chk.h"
#include "d/d_bg_s_wtr_chk.h"
#include "d/d_com_inf_game.h"
#include "d/d_kankyo.h"

DEFINE_MOD();
IMPORT_SERVICE(LogService, svc_log);
IMPORT_SERVICE(ConfigService, svc_config);
IMPORT_SERVICE(ResourceService, svc_resource);
IMPORT_SERVICE(UiService, svc_ui);
IMPORT_SERVICE(GfxService, svc_gfx);
IMPORT_SERVICE(CameraService, svc_camera);

namespace {

// ---------------------------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------------------------
constexpr int kLatticeWidth = 64;       // cells per side, both tiers
constexpr float kFineCell = 64.0f;      // fine tier: window 4096 units (+-2048 around the camera)
constexpr float kCoarseCell = 256.0f;   // coarse tier: window 16384 units (+-8192)
constexpr int kFineBudget = 256;        // collision probes per frame (fine window: 16 frames)
constexpr int kCoarseBudget = 128;      // collision probes per frame (coarse window: 32 frames)
constexpr float kFineRadius = 1850.0f;  // the shader uses the fine tier within this distance
constexpr int kGridQuads = 256;         // surface grid quads per side
constexpr float kGridStep = 16.0f;      // grid spacing at the camera; widens toward the horizon

ConfigVarHandle g_cvarEnabled = 0;
ConfigVarHandle g_cvarDebug = 0;
ConfigVarHandle g_cvarSpray = 0;

GfxDrawTypeHandle g_drawType = 0;
GfxStageHookHandle g_stageHook = 0;
GfxDrawTypeHandle g_sprayDrawType = 0;
ResourceBuffer g_shaderSource = RESOURCE_BUFFER_INIT;
GfxDeviceInfo g_deviceInfo = GFX_DEVICE_INFO_INIT;
GfxRenderTargetLayout g_layout = GFX_RENDER_TARGET_LAYOUT_INIT;
WGPURenderPipeline g_pipeline = nullptr;
WGPUBindGroupLayout g_bindLayout = nullptr;
WGPUSampler g_sampler = nullptr;
WGPURenderPipeline g_sprayPipeline = nullptr;
WGPUBindGroupLayout g_sprayLayout = nullptr;
float g_spray[8][4] = {};  // waterfall spray emitters: xyz foot position, w strength
int g_sprayCount = 0;
GfxRenderTargetLayout g_sprayPipelineLayout = GFX_RENDER_TARGET_LAYOUT_INIT;

bool g_warnedNoResolve = false;
bool g_loggedFirstDraw = false;

// ---------------------------------------------------------------------------------------------
// Water lattices (game thread only)
//
// Two world-aligned tiers are kept around the camera: a fine one for detail near the player and
// a coarse one for reach. The shader uses the fine tier close to the camera and the coarse tier
// beyond it.
// ---------------------------------------------------------------------------------------------
struct Cell {
    int ix = INT32_MIN;
    int iz = INT32_MIN;
    float height = 0.0f;
    float depth = 0.0f;
    bool found = false;
};

struct Lattice {
    float cellSize = 64.0f;
    int budget = 256;
    std::array<Cell, kLatticeWidth * kLatticeWidth> cache;
    unsigned cursor = 0;
    int ix0 = 0;
    int iz0 = 0;
};

Lattice g_fine{kFineCell, kFineBudget, {}, 0, 0, 0};
Lattice g_coarse{kCoarseCell, kCoarseBudget, {}, 0, 0, 0};
// Fine tier then coarse tier, uploaded as one storage buffer.
std::array<std::array<float, 4>, 2 * kLatticeWidth * kLatticeWidth> g_snapshot;
float g_lastWaterY = 0.0f;
bool g_haveLastWaterY = false;

int wrap_index(int v) {
    return ((v % kLatticeWidth) + kLatticeWidth) % kLatticeWidth;
}

Cell& cache_at(Lattice& lat, int ix, int iz) {
    return lat.cache[wrap_index(iz) * kLatticeWidth + wrap_index(ix)];
}

// Same query the game uses (fopAcM_wt_c::waterCheck) but with our own check object so the game's
// shared state is never disturbed.
bool probe_water(float x, float y, float z, float& outHeight) {
    static dBgS_WtrChk chk;
    cXyz pos(x, y - 500.0f, z);
    chk.Set(pos, y + 500.0f);
    const bool hit = dComIfG_Bgsp().WaterChk(&chk);
    if (!hit) {
        return false;
    }
    if (dComIfG_Bgsp().GetPolyAtt0(chk) == 6) {
        return false;
    }
    outHeight = chk.GetHeight();
    return true;
}

// Height of the water Link is in or standing beside (or his own height when there is none). Water
// surfaces far above this (cave ceilings, upper pools) are not part of the sea and are ignored.
float g_refY = 0.0f;
constexpr float kMaxAboveRef = 150.0f;

float probe_depth(float x, float waterY, float z) {
    static dBgS_GndChk gnd;
    cXyz pos(x, waterY - 2.0f, z);
    gnd.SetPos(&pos);
    const float groundY = dComIfG_Bgsp().GroundCross(&gnd);
    if (groundY == -G_CM3D_F_INF) {
        return 2000.0f; // no ground below the water: treat as very deep
    }
    return std::max(waterY - groundY, 0.0f);
}

void probe_cell(Lattice& lat, int ix, int iz, float playerY, float eyeY) {
    Cell& cell = cache_at(lat, ix, iz);
    cell.ix = ix;
    cell.iz = iz;
    cell.found = false;
    const float x = (static_cast<float>(ix) + 0.5f) * lat.cellSize;
    const float z = (static_cast<float>(iz) + 0.5f) * lat.cellSize;

    float candidates[3] = {g_lastWaterY, playerY, eyeY};
    const int count = g_haveLastWaterY ? 3 : 2;
    const float* list = g_haveLastWaterY ? candidates : candidates + 1;
    for (int i = 0; i < count; ++i) {
        float h = 0.0f;
        if (probe_water(x, list[i], z, h) && h <= g_refY + kMaxAboveRef) {
            cell.found = true;
            cell.height = h;
            cell.depth = probe_depth(x, h, z);
            g_lastWaterY = h;
            g_haveLastWaterY = true;
            return;
        }
    }
}

// Writes one tier into `out` (kLatticeWidth^2 entries): .x height, .y depth, .z 1 if wet.
// Returns true if any cell has water.
bool build_snapshot(Lattice& lat, std::array<float, 4>* out) {
    constexpr int W = kLatticeWidth;
    bool anyWater = false;
    for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) {
            const Cell& c = cache_at(lat, lat.ix0 + i, lat.iz0 + j);
            const bool wet = c.ix == lat.ix0 + i && c.iz == lat.iz0 + j && c.found;
            out[j * W + i] = {wet ? c.height : 0.0f, wet ? c.depth : 0.0f, wet ? 1.0f : 0.0f, 0.0f};
            anyWater = anyWater || wet;
        }
    }
    return anyWater;
}

// Probes a slice of the tier around the camera, then refreshes its snapshot.
bool update_lattice(Lattice& lat, std::array<float, 4>* out, const CameraInfo& camera,
    float playerY) {
    lat.ix0 = static_cast<int>(std::floor(camera.eye[0] / lat.cellSize)) - kLatticeWidth / 2;
    lat.iz0 = static_cast<int>(std::floor(camera.eye[2] / lat.cellSize)) - kLatticeWidth / 2;
    for (int n = 0; n < lat.budget; ++n) {
        const unsigned idx = lat.cursor++ % (kLatticeWidth * kLatticeWidth);
        probe_cell(lat, lat.ix0 + static_cast<int>(idx % kLatticeWidth),
            lat.iz0 + static_cast<int>(idx / kLatticeWidth), playerY, camera.eye[1]);
    }
    return build_snapshot(lat, out);
}

// Waterfall spray emitters: places where a fine-tier water cell has a much higher water cell right
// next to it (the pool at the foot of a fall and the ledge above it).
void update_spray(const CameraInfo& camera) {
    constexpr int W = kLatticeWidth;
    struct Cand {
        float x, y, z, strength, d2;
    };
    std::array<Cand, 64> cands;
    int n = 0;
    const std::array<float, 4>* tier = g_snapshot.data();
    for (int j = 1; j < W - 1; ++j) {
        for (int i = 1; i < W - 1; ++i) {
            const std::array<float, 4>& c = tier[j * W + i];
            if (c[2] < 0.5f) {
                continue;
            }
            static const int kDx[4] = {1, -1, 0, 0};
            static const int kDz[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k) {
                const std::array<float, 4>& nb = tier[(j + kDz[k]) * W + (i + kDx[k])];
                const float step = nb[0] - c[0];
                if (nb[2] < 0.5f || step < 40.0f || step > 700.0f) {
                    continue;
                }
                const float x = (static_cast<float>(g_fine.ix0 + i) + 0.5f + 0.5f * kDx[k]) * kFineCell;
                const float z = (static_cast<float>(g_fine.iz0 + j) + 0.5f + 0.5f * kDz[k]) * kFineCell;
                const float dx = x - camera.eye[0];
                const float dz = z - camera.eye[2];
                const float d2 = dx * dx + dz * dz;
                if (d2 > 3000.0f * 3000.0f || n >= static_cast<int>(cands.size())) {
                    continue;
                }
                cands[n++] = {x, c[0] + 2.0f, z, std::clamp(step / 200.0f, 0.35f, 1.0f), d2};
            }
        }
    }
    std::sort(cands.begin(), cands.begin() + n,
        [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
    g_sprayCount = 0;
    for (int i = 0; i < n && g_sprayCount < 8; ++i) {
        bool near = false;
        for (int k = 0; k < g_sprayCount; ++k) {
            const float dx = g_spray[k][0] - cands[i].x;
            const float dz = g_spray[k][2] - cands[i].z;
            if (dx * dx + dz * dz < 180.0f * 180.0f) {
                near = true;
                break;
            }
        }
        if (near) {
            continue;
        }
        g_spray[g_sprayCount][0] = cands[i].x;
        g_spray[g_sprayCount][1] = cands[i].y;
        g_spray[g_sprayCount][2] = cands[i].z;
        g_spray[g_sprayCount][3] = cands[i].strength;
        ++g_sprayCount;
    }
}
// ---------------------------------------------------------------------------------------------
// GPU side
// ---------------------------------------------------------------------------------------------
// Must match struct U in water.wgsl.
struct Uniforms {
    float proj_from_world[16];
    float world_from_proj[16];
    float eye[4];
    float sky[4];
    float horizon[4];
    float amb[4];
    float params[4];
    float grid[4];
    float lat[4];
    float screen[4];
    float lat2[4];
    float warp[4];
    float spray[8][4];
};
static_assert(sizeof(Uniforms) % 16 == 0);

struct DrawPayload {
    WGPUTextureView color;
    WGPUTextureView depth;
    uint32_t uniform_offset;
    uint32_t uniform_size;
    uint32_t storage_offset;
    uint32_t storage_size;
    uint32_t vertex_count;
    uint32_t _pad;
};
static_assert(sizeof(DrawPayload) <= GFX_INLINE_DRAW_PAYLOAD_SIZE);
static_assert(std::is_trivially_copyable_v<DrawPayload>);

int64_t get_int_option(ConfigVarHandle handle, int64_t fallback) {
    int64_t value = fallback;
    if (handle == 0 || svc_config->get_int(mod_ctx, handle, &value) != MOD_OK) {
        return fallback;
    }
    return value;
}

bool get_bool_option(ConfigVarHandle handle, bool fallback) {
    bool value = fallback;
    if (handle == 0 || svc_config->get_bool(mod_ctx, handle, &value) != MOD_OK) {
        return fallback;
    }
    return value;
}

void release_pipeline() {
    if (g_pipeline != nullptr) {
        wgpuRenderPipelineRelease(g_pipeline);
        g_pipeline = nullptr;
    }
    if (g_bindLayout != nullptr) {
        wgpuBindGroupLayoutRelease(g_bindLayout);
        g_bindLayout = nullptr;
    }
    g_layout = GFX_RENDER_TARGET_LAYOUT_INIT;
}

bool build_pipeline(const GfxRenderTargetLayout& layout) {
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {static_cast<const char*>(g_shaderSource.data), g_shaderSource.size};
    WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    moduleDesc.nextInChain = &wgsl.chain;
    moduleDesc.label = {"Better Water", WGPU_STRLEN};
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_deviceInfo.device, &moduleDesc);
    if (module == nullptr) {
        return false;
    }

    WGPUColorTargetState colorTargets[GFX_MAX_COLOR_ATTACHMENTS];
    // Opaque write (no blend): the surface owns its pixels and writes depth.
    const uint32_t colorTargetCount =
        gfx_init_color_target_states(&layout, colorTargets, nullptr, WGPUColorWriteMask_All);

    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    fragment.entryPoint = {"fs_main", WGPU_STRLEN};
    fragment.targetCount = colorTargetCount;
    fragment.targets = colorTargets;

    WGPUDepthStencilState depthStencil = WGPU_DEPTH_STENCIL_STATE_INIT;
    depthStencil.format = layout.depth_stencil_format;
    depthStencil.depthWriteEnabled = WGPUOptionalBool_True;
    depthStencil.depthCompare = g_deviceInfo.uses_reversed_z ? WGPUCompareFunction_GreaterEqual :
                                                               WGPUCompareFunction_LessEqual;

    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label = {"Better Water", WGPU_STRLEN};
    desc.vertex.module = module;
    desc.vertex.entryPoint = {"vs_main", WGPU_STRLEN};
    desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    desc.primitive.cullMode = WGPUCullMode_None;
    desc.depthStencil = &depthStencil;
    desc.multisample.count = layout.sample_count;
    desc.fragment = &fragment;
    g_pipeline = wgpuDeviceCreateRenderPipeline(g_deviceInfo.device, &desc);
    wgpuShaderModuleRelease(module);
    if (g_pipeline == nullptr) {
        return false;
    }
    g_bindLayout = wgpuRenderPipelineGetBindGroupLayout(g_pipeline, 0);
    if (g_bindLayout == nullptr) {
        release_pipeline();
        return false;
    }
    g_layout = layout;
    return true;
}

bool ensure_pipeline(const GfxRenderTargetLayout& layout) {
    if (g_pipeline != nullptr && g_layout.key == layout.key) {
        return true;
    }
    release_pipeline();
    if (!build_pipeline(layout)) {
        release_pipeline();
        svc_log->error(mod_ctx, "failed to build water pipeline (shader error?)");
        return false;
    }
    return true;
}

// Render worker thread.
void on_draw(
    ModContext*, const GfxDrawContext* ctx, const void* payload, size_t payloadSize, void*) {
    if (payloadSize != sizeof(DrawPayload) || !ensure_pipeline(ctx->layout)) {
        return;
    }
    DrawPayload data;
    std::memcpy(&data, payload, sizeof(data));
    if (data.color == nullptr || data.depth == nullptr || g_sampler == nullptr) {
        return;
    }

    WGPUBindGroupEntry entries[5] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT,
        WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
    entries[0].binding = 0;
    entries[0].buffer = ctx->uniform_buffer;
    entries[0].offset = data.uniform_offset;
    entries[0].size = data.uniform_size;
    entries[1].binding = 1;
    entries[1].buffer = ctx->storage_buffer;
    entries[1].offset = data.storage_offset;
    entries[1].size = data.storage_size;
    entries[2].binding = 2;
    entries[2].textureView = data.color;
    entries[3].binding = 3;
    entries[3].textureView = data.depth;
    entries[4].binding = 4;
    entries[4].sampler = g_sampler;
    WGPUBindGroupDescriptor bindDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bindDesc.layout = g_bindLayout;
    bindDesc.entryCount = 5;
    bindDesc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &bindDesc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, g_pipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(ctx->pass, data.vertex_count, 1, 0, 0);
    wgpuBindGroupRelease(group);
}

struct SprayPayload {
    WGPUTextureView depth;
    uint32_t uniform_offset;
    uint32_t uniform_size;
    uint32_t vertex_count;
    uint32_t _pad;
};
static_assert(sizeof(SprayPayload) <= GFX_INLINE_DRAW_PAYLOAD_SIZE);
static_assert(std::is_trivially_copyable_v<SprayPayload>);

constexpr uint32_t kSprayPerEmitter = 48; // must match SPRAY_N in water.wgsl

void release_spray_pipeline() {
    if (g_sprayPipeline != nullptr) {
        wgpuRenderPipelineRelease(g_sprayPipeline);
        g_sprayPipeline = nullptr;
    }
    if (g_sprayLayout != nullptr) {
        wgpuBindGroupLayoutRelease(g_sprayLayout);
        g_sprayLayout = nullptr;
    }
    g_sprayPipelineLayout = GFX_RENDER_TARGET_LAYOUT_INIT;
}

bool build_spray_pipeline(const GfxRenderTargetLayout& layout) {
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {static_cast<const char*>(g_shaderSource.data), g_shaderSource.size};
    WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    moduleDesc.nextInChain = &wgsl.chain;
    moduleDesc.label = {"Better Water spray", WGPU_STRLEN};
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_deviceInfo.device, &moduleDesc);
    if (module == nullptr) {
        return false;
    }

    WGPUBlendState blend{
        .color = {.operation = WGPUBlendOperation_Add,
            .srcFactor = WGPUBlendFactor_SrcAlpha,
            .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
        .alpha = {.operation = WGPUBlendOperation_Add,
            .srcFactor = WGPUBlendFactor_Zero,
            .dstFactor = WGPUBlendFactor_One},
    };
    WGPUColorTargetState colorTargets[GFX_MAX_COLOR_ATTACHMENTS];
    const uint32_t colorTargetCount =
        gfx_init_color_target_states(&layout, colorTargets, &blend, WGPUColorWriteMask_All);

    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    fragment.entryPoint = {"fs_spray", WGPU_STRLEN};
    fragment.targetCount = colorTargetCount;
    fragment.targets = colorTargets;

    // Depth is tested in the shader against the scene snapshot; no depth write.
    WGPUDepthStencilState depthStencil = WGPU_DEPTH_STENCIL_STATE_INIT;
    depthStencil.format = layout.depth_stencil_format;
    depthStencil.depthWriteEnabled = WGPUOptionalBool_False;
    depthStencil.depthCompare = WGPUCompareFunction_Always;

    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label = {"Better Water spray", WGPU_STRLEN};
    desc.vertex.module = module;
    desc.vertex.entryPoint = {"vs_spray", WGPU_STRLEN};
    desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    desc.primitive.cullMode = WGPUCullMode_None;
    desc.depthStencil = &depthStencil;
    desc.multisample.count = layout.sample_count;
    desc.fragment = &fragment;
    g_sprayPipeline = wgpuDeviceCreateRenderPipeline(g_deviceInfo.device, &desc);
    wgpuShaderModuleRelease(module);
    if (g_sprayPipeline == nullptr) {
        return false;
    }
    g_sprayLayout = wgpuRenderPipelineGetBindGroupLayout(g_sprayPipeline, 0);
    g_sprayPipelineLayout = layout;
    return g_sprayLayout != nullptr;
}

// Render worker thread.
void on_spray_draw(
    ModContext*, const GfxDrawContext* ctx, const void* payload, size_t payloadSize, void*) {
    if (payloadSize != sizeof(SprayPayload)) {
        return;
    }
    SprayPayload data;
    std::memcpy(&data, payload, sizeof(data));
    if (data.depth == nullptr) {
        return;
    }
    if (g_sprayPipeline == nullptr || g_sprayPipelineLayout.key != ctx->layout.key) {
        release_spray_pipeline();
        if (!build_spray_pipeline(ctx->layout)) {
            release_spray_pipeline();
            return;
        }
    }
    WGPUBindGroupEntry entries[2] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
    entries[0].binding = 0;
    entries[0].buffer = ctx->uniform_buffer;
    entries[0].offset = data.uniform_offset;
    entries[0].size = data.uniform_size;
    entries[1].binding = 3;
    entries[1].textureView = data.depth;
    WGPUBindGroupDescriptor bindDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bindDesc.layout = g_sprayLayout;
    bindDesc.entryCount = 2;
    bindDesc.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(ctx->device, &bindDesc);
    if (group == nullptr) {
        return;
    }
    wgpuRenderPassEncoderSetPipeline(ctx->pass, g_sprayPipeline);
    wgpuRenderPassEncoderSetBindGroup(ctx->pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(ctx->pass, data.vertex_count, 1, 0, 0);
    wgpuBindGroupRelease(group);
}

void set4(float (&dst)[4], float a, float b, float c, float d) {
    dst[0] = a;
    dst[1] = b;
    dst[2] = c;
    dst[3] = d;
}

void set_color(float (&dst)[4], const GXColorS10& c) {
    set4(dst, std::clamp(c.r / 255.0f, 0.0f, 1.0f), std::clamp(c.g / 255.0f, 0.0f, 1.0f),
        std::clamp(c.b / 255.0f, 0.0f, 1.0f), 1.0f);
}

float elapsed_seconds() {
    static const auto kStart = std::chrono::steady_clock::now();
    return std::chrono::duration<float>(std::chrono::steady_clock::now() - kStart).count();
}

void fill_uniforms(Uniforms& uni, const CameraInfo& camera, uint32_t width, uint32_t height) {
    const float time = elapsed_seconds();
    std::memcpy(uni.proj_from_world, camera.proj_from_world, sizeof(uni.proj_from_world));
    std::memcpy(uni.world_from_proj, camera.world_from_proj, sizeof(uni.world_from_proj));
    set4(uni.eye, camera.eye[0], camera.eye[1], camera.eye[2], 1.0f);

    dScnKy_env_light_c& env = g_env_light;
    set_color(uni.sky, env.vrbox_sky_col);
    set_color(uni.horizon, env.fog_col);
    set_color(uni.amb, env.bg_amb_col[0]);
    set4(uni.params, time, 0.0f, 0.0f, 0.0f);
    set4(uni.grid, 0.0f, 0.0f, kGridStep, static_cast<float>(kGridQuads));
    set4(uni.lat, static_cast<float>(g_fine.ix0), static_cast<float>(g_fine.iz0),
        static_cast<float>(kLatticeWidth), kFineCell);
    set4(uni.lat2, static_cast<float>(g_coarse.ix0), static_cast<float>(g_coarse.iz0),
        static_cast<float>(kLatticeWidth), kCoarseCell);
    // Radial grid warp: offset = a*|g| + b*g^2 so the outermost vertex reaches the coarse extent.
    const float half = static_cast<float>(kGridQuads) * 0.5f;
    const float reach = static_cast<float>(kLatticeWidth) * kCoarseCell * 0.5f;
    const float warpB = (reach - kGridStep * half) / (half * half);
    set4(uni.warp, kGridStep, warpB, kFineRadius, g_deviceInfo.uses_reversed_z ? 1.0f : 0.0f);
    set4(uni.screen, static_cast<float>(width), static_cast<float>(height),
        static_cast<float>(std::clamp<int64_t>(get_int_option(g_cvarDebug, 0), 0, 1)), 0.0f);
    for (int i = 0; i < 8; ++i) {
        const bool on = i < g_sprayCount && get_bool_option(g_cvarSpray, true);
        set4(uni.spray[i], g_spray[i][0], g_spray[i][1], g_spray[i][2], on ? g_spray[i][3] : 0.0f);
    }
}

// Game thread, after opaque scene draws and before translucent overlays (including stock water).
// Keeps the water lattices up to date; in "Custom surface" mode it also draws the surface.
void on_scene_after_opaque(ModContext*, const GfxStageContext* stageCtx, void*) {
    if (!get_bool_option(g_cvarEnabled, true)) {
        return;
    }
    if (stageCtx == nullptr || stageCtx->struct_size < sizeof(GfxStageContext) ||
        stageCtx->game_view == nullptr || g_drawType == 0)
    {
        return;
    }

    CameraInfo camera = CAMERA_INFO_INIT;
    if (svc_camera->get_camera(mod_ctx, stageCtx->game_view, &camera) != MOD_OK) {
        return;
    }

    float playerX = camera.eye[0];
    float playerY = camera.eye[1];
    float playerZ = camera.eye[2];
    if (fopAc_ac_c* player = dComIfGp_getPlayer(0)) {
        playerX = player->current.pos.x;
        playerY = player->current.pos.y;
        playerZ = player->current.pos.z;
    }
    float refH = 0.0f;
    const bool inWaterZone =
        probe_water(playerX, playerY, playerZ, refH) && refH <= playerY + 250.0f;
    g_refY = inWaterZone ? refH : playerY;

    const bool fineOpen = update_lattice(g_fine, g_snapshot.data(), camera, playerY);
    const bool coarseOpen = update_lattice(
        g_coarse, g_snapshot.data() + kLatticeWidth * kLatticeWidth, camera, playerY);
    update_spray(camera);
    // No water nearby: skip the draw entirely.
    if (!fineOpen && !coarseOpen) {
        return;
    }

    GfxResolveDesc resolveDesc = GFX_RESOLVE_DESC_INIT;
    resolveDesc.color = true;
    resolveDesc.depth = true;
    GfxResolvedTargets resolved = GFX_RESOLVED_TARGETS_INIT;
    if (svc_gfx->resolve_pass(mod_ctx, &resolveDesc, &resolved) != MOD_OK ||
        resolved.depth == nullptr || resolved.color == nullptr)
    {
        if (!g_warnedNoResolve) {
            g_warnedNoResolve = true;
            svc_log->warn(mod_ctx, "scene snapshots unavailable yet; water waits");
        }
        return;
    }

    Uniforms uni{};
    fill_uniforms(uni, camera, resolved.width, resolved.height);

    GfxRange uniformRange{0, 0};
    GfxRange storageRange{0, 0};
    if (svc_gfx->push_uniform(mod_ctx, &uni, sizeof(uni), &uniformRange) != MOD_OK ||
        svc_gfx->push_storage(mod_ctx, g_snapshot.data(), sizeof(g_snapshot), &storageRange) !=
            MOD_OK)
    {
        return;
    }

    DrawPayload payload{};
    payload.color = resolved.color;
    payload.depth = resolved.depth;
    payload.uniform_offset = uniformRange.offset;
    payload.uniform_size = uniformRange.size;
    payload.storage_offset = storageRange.offset;
    payload.storage_size = storageRange.size;
    payload.vertex_count = static_cast<uint32_t>(kGridQuads) * kGridQuads * 6u;
    if (svc_gfx->push_draw(mod_ctx, g_drawType, &payload, sizeof(payload)) == MOD_OK &&
        !g_loggedFirstDraw)
    {
        g_loggedFirstDraw = true;
        svc_log->info(mod_ctx, "first water surface queued");
    }
    // Waterfall spray droplets, drawn over the water.
    if (g_sprayCount > 0 && get_bool_option(g_cvarSpray, true)) {
        SprayPayload spray{};
        spray.depth = resolved.depth;
        spray.uniform_offset = uniformRange.offset;
        spray.uniform_size = uniformRange.size;
        spray.vertex_count = 8u * kSprayPerEmitter * 6u;
        svc_gfx->push_draw(mod_ctx, g_sprayDrawType, &spray, sizeof(spray));
    }
}

// ---------------------------------------------------------------------------------------------
// Config / UI
// ---------------------------------------------------------------------------------------------
ModResult register_bool_option(
    const char* name, bool defaultValue, ConfigVarHandle& outHandle, ModError* error) {
    ConfigVarDesc desc = CONFIG_VAR_DESC_INIT;
    desc.name = name;
    desc.type = CONFIG_VAR_BOOL;
    desc.default_bool = defaultValue;
    if (svc_config->register_var(mod_ctx, &desc, &outHandle) != MOD_OK) {
        return mods::set_error(error, MOD_ERROR, "failed to register option");
    }
    return MOD_OK;
}

ModResult register_int_option(
    const char* name, int64_t defaultValue, ConfigVarHandle& outHandle, ModError* error) {
    ConfigVarDesc desc = CONFIG_VAR_DESC_INIT;
    desc.name = name;
    desc.type = CONFIG_VAR_INT;
    desc.default_int = defaultValue;
    if (svc_config->register_var(mod_ctx, &desc, &outHandle) != MOD_OK) {
        return mods::set_error(error, MOD_ERROR, "failed to register option");
    }
    return MOD_OK;
}

ModResult build_panel(ModContext*, UiElementHandle panel, void*, ModError*) {
    UiControlDesc control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_TOGGLE;
    control.label = "Enabled";
    control.help_rml = "Replaces the game's water with the flat rippling surface.";
    control.binding = UI_BINDING_CONFIG_VAR;
    control.config_var = g_cvarEnabled;
    svc_ui->pane_add_control(mod_ctx, panel, &control, nullptr);

    control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_TOGGLE;
    control.label = "Waterfall spray";
    control.help_rml = "Spray droplets where water falls into a pool.";
    control.binding = UI_BINDING_CONFIG_VAR;
    control.config_var = g_cvarSpray;
    svc_ui->pane_add_control(mod_ctx, panel, &control, nullptr);

    static const char* kDebugOptions[] = {"Off", "Water mask"};
    control = UI_CONTROL_DESC_INIT;
    control.kind = UI_CONTROL_SELECT;
    control.label = "Debug View";
    control.help_rml = "Water mask: green where the mod draws water.";
    control.binding = UI_BINDING_CONFIG_VAR;
    control.config_var = g_cvarDebug;
    control.options = kDebugOptions;
    control.option_count = 2;
    svc_ui->pane_add_control(mod_ctx, panel, &control, nullptr);
    return MOD_OK;
}

}  // namespace

extern "C" {

MOD_EXPORT ModResult mod_initialize(ModError* error) {
    ModResult result = svc_resource->load(mod_ctx, "water.wgsl", &g_shaderSource);
    if (result != MOD_OK) {
        return mods::set_error(error, result, "failed to load water shader");
    }
    if (register_bool_option("waterEnabled", true, g_cvarEnabled, error) != MOD_OK ||
        register_bool_option("waterfallSpray", true, g_cvarSpray, error) != MOD_OK ||
        register_int_option("debugView", 0, g_cvarDebug, error) != MOD_OK)
    {
        return MOD_ERROR;
    }

    if (svc_gfx->get_device_info(mod_ctx, &g_deviceInfo) != MOD_OK) {
        return mods::set_error(error, MOD_ERROR, "failed to query device info");
    }

    WGPUSamplerDescriptor samplerDesc = WGPU_SAMPLER_DESCRIPTOR_INIT;
    samplerDesc.addressModeU = WGPUAddressMode_ClampToEdge;
    samplerDesc.addressModeV = WGPUAddressMode_ClampToEdge;
    samplerDesc.addressModeW = WGPUAddressMode_ClampToEdge;
    samplerDesc.magFilter = WGPUFilterMode_Linear;
    samplerDesc.minFilter = WGPUFilterMode_Linear;
    g_sampler = wgpuDeviceCreateSampler(g_deviceInfo.device, &samplerDesc);
    if (g_sampler == nullptr) {
        return mods::set_error(error, MOD_ERROR, "failed to create sampler");
    }
    GfxDrawTypeDesc drawDesc = GFX_DRAW_TYPE_DESC_INIT;
    drawDesc.label = "Better Water";
    drawDesc.draw = on_draw;
    if (svc_gfx->register_draw_type(mod_ctx, &drawDesc, &g_drawType) != MOD_OK) {
        return mods::set_error(error, MOD_ERROR, "failed to register draw type");
    }
    GfxDrawTypeDesc sprayDrawDesc = GFX_DRAW_TYPE_DESC_INIT;
    sprayDrawDesc.label = "Better Water spray";
    sprayDrawDesc.draw = on_spray_draw;
    if (svc_gfx->register_draw_type(mod_ctx, &sprayDrawDesc, &g_sprayDrawType) != MOD_OK) {
        return mods::set_error(error, MOD_ERROR, "failed to register spray draw type");
    }
    GfxStageHookDesc stageDesc = GFX_STAGE_HOOK_DESC_INIT;
    stageDesc.callback = on_scene_after_opaque;
    if (svc_gfx->register_stage_hook(
            mod_ctx, GFX_STAGE_SCENE_AFTER_OPAQUE, &stageDesc, &g_stageHook) != MOD_OK)
    {
        return mods::set_error(error, MOD_ERROR, "failed to register stage hook");
    }

    UiModsPanelDesc panelDesc = UI_MODS_PANEL_DESC_INIT;
    panelDesc.build = build_panel;
    svc_ui->register_mods_panel(mod_ctx, &panelDesc);

    svc_log->info(mod_ctx, "Better Water ready");
    return MOD_OK;
}

MOD_EXPORT ModResult mod_update(ModError*) {
    return MOD_OK;
}

MOD_EXPORT ModResult mod_shutdown(ModError*) {
    svc_resource->free(mod_ctx, &g_shaderSource);
    release_pipeline();
    release_spray_pipeline();
    if (g_sampler != nullptr) {
        wgpuSamplerRelease(g_sampler);
        g_sampler = nullptr;
    }
    g_cvarSpray = g_cvarEnabled = g_cvarDebug = 0;
    g_drawType = g_sprayDrawType = 0;
    g_stageHook = 0;
    return MOD_OK;
}
}
