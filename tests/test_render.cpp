// SPDX-License-Identifier: AGPL-3.0-or-later
// render/Gpu.h, drawn offscreen and read back: Vulkan (the GPU's, and the CPU's llvmpipe when it is installed).
#include "render/Gpu.h"
#include "render/MeshDraw.h"
#include "render/Shading.h"

#include <cmath>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace animus;
using namespace animus::gpu;

static int failures = 0, checks = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        ++checks;                                                                      \
        if (!(c)) {                                                                    \
            ++failures;                                                                \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
        }                                                                              \
    } while (0)

static const uint8_t* px(const std::vector<uint8_t>& p, int w, int x, int y) { return &p[(size_t(y) * size_t(w) + size_t(x)) * 4]; }
static bool near(const uint8_t* p, int r, int g, int b, int tol = 6) {
    return std::abs(p[0] - r) <= tol && std::abs(p[1] - g) <= tol && std::abs(p[2] - b) <= tol;
}

static void run(Device& d) {
    std::printf("%s\n", d.description().c_str());
    std::string err;
    // a triangle over the lower left half, coloured by a uniform; a texture's bottom row read by uv (0, 0)
    PipelineDesc pd;
    pd.vertex = "in vec2 aPos;\nin vec2 aUv;\nout vec2 vUv;\nvoid main() { vUv = aUv; gl_Position = vec4(aPos, 0.5, 1.0); }\n";
    pd.fragment =
        "uniform vec3 uTint;\nuniform float uMix;\nuniform vec3 uArr[3];\nuniform sampler2D uTex;\nin vec2 vUv;\nout vec4 fragColor;\n"
        "void main() { vec3 c = mix(uTint + uArr[2], texture(uTex, vUv).rgb, uMix); fragColor = vec4(c, 1.0); }\n";
    pd.attrs = {{"aPos", 2, 0}, {"aUv", 2, 8}};
    pd.stride = 16;
    pd.cull = Cull::Back;
    const Pipeline pipe = d.createPipeline(pd, err);
    CHECK(pipe);
    if (!pipe) std::fprintf(stderr, "%s\n", err.c_str());
    // (counter-clockwise: in front; the second, clockwise, culled)
    const float tri[] = {-1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, /* culled */ 1, 1, 1, 1, 1, -1, 1, 0, -1, 1, 0, 1};
    const Buffer vb = d.createBuffer(tri, sizeof tri);
    const uint8_t texel[4 * 4] = {0, 0, 255, 255, 0, 0, 255, 255, /* top row */ 255, 255, 0, 255, 255, 255, 0, 255};
    TextureDesc td;
    td.width = 2, td.height = 2;
    const gpu::Texture tex = d.createTexture(td, texel);
    TextureDesc rd;
    rd.width = rd.height = 32, rd.target = true;
    const gpu::Texture color = d.createTexture(rd);
    rd.format = Format::Depth32F;
    const gpu::Texture depth = d.createTexture(rd);

    {   // (read back as given)
        std::vector<uint8_t> back;
        int bw = 0, bh = 0;
        CHECK(d.readPixels(tex, back, bw, bh) && bw == 2 && back.size() == 16 && std::memcmp(back.data(), texel, 16) == 0);
        if (back.size() == 16) std::printf("texture back: %d %d %d %d\n", back[0], back[1], back[2], back[3]);
    }
    Pass p;
    p.color = color, p.depth = depth;
    p.clear[0] = 0, p.clear[1] = 1, p.clear[2] = 0, p.clear[3] = 1;   // green
    d.beginPass(p);
    d.bind(pipe);
    d.vertices(vb);
    d.uniform3("uTint", 1, 0, 0);
    const float arr[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0.0f};
    d.uniform("uArr", arr, 3, 3);
    d.uniform1("uMix", 0);
    d.texture("uTex", tex, {Filter::Nearest, Wrap::Clamp});
    d.draw(0, 6);
    d.endPass();
    d.finish();
    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    CHECK(d.readPixels(color, rgba, w, h) && w == 32 && h == 32);
    if (rgba.size() == 32 * 32 * 4) {
        CHECK(near(px(rgba, w, 4, 4), 255, 0, 0));      // (row 4 from the bottom: in the triangle)
        CHECK(near(px(rgba, w, 28, 28), 0, 255, 0));    // (the culled one's: still clear)
    }

    // the texture through uv: its first row at v = 0 (the picture's bottom, where the triangle's corner is)
    p.clear[1] = 0;
    d.beginPass(p);
    d.bind(pipe);
    d.vertices(vb);
    d.uniform1("uMix", 1);
    const float blue[3] = {0, 0, 0.5f};
    d.uniform("uArr", blue, 3, 1, 2);   // (an array's element by itself: ignored by the mix)
    d.draw(0, 3);
    d.endPass();
    d.finish();
    CHECK(d.readPixels(color, rgba, w, h));
    if (rgba.size() == 32 * 32 * 4) {
        CHECK(near(px(rgba, w, 2, 2), 0, 0, 255));      // (uv near 0: the bottom row's blue)
        CHECK(near(px(rgba, w, 2, 26), 255, 255, 0));   // (v near 1: the top row's yellow)
    }

    // the shared shading: a MeshDraw square, lit plain (render/Shading.h), red, the sun straight above
    Mesh m;
    const Id a = m.addVertexRaw({-1, -1, 0}), b = m.addVertexRaw({1, -1, 0}), c = m.addVertexRaw({1, 1, 0}), e = m.addVertexRaw({-1, 1, 0});
    for (auto [s, t] : {std::pair{a, b}, {b, c}, {c, e}, {e, a}}) m.addEdgeRaw(s, t);
    const Id f = m.addFaceRaw({a, b, c, e}, {}, Vec3(0, 0, 1));
    std::vector<Material> mats(1);
    mats[0].color = Color(1, 0, 0);
    m.faces[f].front.material = 0;
    MeshDrawSource src;
    src.mesh = &m;
    src.materials = &mats;
    const MeshDraw md = buildMeshDraw(src);
    std::vector<float> verts;
    for (const DrawBatch& db : md.batches)
        for (const DrawVertex& v : db.verts)
            verts.insert(verts.end(), {float(v.p.x), float(v.p.y), float(v.p.z), float(v.n.x), float(v.n.y), float(v.n.z), v.colF.r, v.colF.g, v.colF.b});
    PipelineDesc sp;
    sp.vertex = "in vec3 aPos;\nin vec3 aN;\nin vec3 aCol;\nout vec3 vN;\nout vec3 vP;\nout vec3 vCol;\n"
                "void main() { vN = aN; vP = aPos; vCol = aCol; gl_Position = vec4(aPos.xy * 0.5, 0.5, 1.0); }\n";
    sp.fragment = std::string(shading::glslEnvironment()) + shading::glslLights() + std::string(
                  "bool an_shadowed() { return false; }\nfloat an_sunShadow(vec3 p, vec3 n) { return 1.0; }\n"
                  "float an_lightShadow(int i, vec3 p, vec3 n) { return 1.0; }\n") +
                  shading::glslSurface() + shading::glslShade() +
                  std::string("in vec3 vN;\nin vec3 vP;\nin vec3 vCol;\nout vec4 fragColor;\n"
                  "void main() { fragColor = vec4(an_plainLit(vCol, normalize(vN), vP, 1.0), 1.0); }\n");
    sp.attrs = {{"aPos", 3, 0}, {"aN", 3, 12}, {"aCol", 3, 24}};
    sp.stride = 36;
    const Pipeline shade = d.createPipeline(sp, err);
    CHECK(shade);
    if (!shade) std::fprintf(stderr, "%s\n", err.c_str());
    const Buffer sb = d.createBuffer(verts.data(), verts.size() * 4);
    const shading::Environment env = shading::environment(true, Vec3(0, 0, 1), 1, Color(0.6f, 0.7f, 0.9f), Color(0.8f, 0.8f, 0.8f), Color(0.3f, 0.3f, 0.3f));
    p.clear[0] = p.clear[1] = p.clear[2] = 0;
    d.beginPass(p);
    d.bind(shade);
    d.vertices(sb);
    auto v3 = [&](const char* n, const Vec3& v) { d.uniform3(n, float(v.x), float(v.y), float(v.z)); };
    v3("uLight", env.light);
    d.uniformInt("uSunOn", 1);
    v3("uSunColor", env.sunColor);
    v3("uSkyAmbient", env.skyAmbient);
    v3("uGroundAmbient", env.groundAmbient);
    d.uniformInt("uLightCount", 0);
    d.draw(0, int(verts.size() / 9));
    d.endPass();
    d.finish();
    CHECK(d.readPixels(color, rgba, w, h));
    if (rgba.size() == 32 * 32 * 4) {
        const uint8_t* q = px(rgba, w, 16, 16);
        std::printf("lit red: %d %d %d\n", q[0], q[1], q[2]);
        CHECK(q[0] > 150 && q[1] < 80 && q[2] < 80);   // (lit from above: bright red)
        CHECK(near(px(rgba, w, 1, 1), 0, 0, 0));       // (outside the square: clear)
    }
    d.destroy(sb), d.destroy(shade), d.destroy(vb), d.destroy(tex), d.destroy(color), d.destroy(depth), d.destroy(pipe);
    d.finish();
}

#if defined(__linux__)
// OpenGL 3.3 core without a window: EGL's pbuffer (Mesa's or the GPU's), for the OpenGL backend
static std::unique_ptr<Device> openGLHeadless(std::string& err) {
    void* lib = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return err = "no libEGL", nullptr;
    using EGLDisplay = void*;
    using EGLConfig = void*;
    using EGLContext = void*;
    using EGLSurface = void*;
    auto sym = [&](const char* n) { return dlsym(lib, n); };
    auto getDisplay = reinterpret_cast<EGLDisplay (*)(void*)>(sym("eglGetDisplay"));
    auto initialize = reinterpret_cast<unsigned (*)(EGLDisplay, int*, int*)>(sym("eglInitialize"));
    auto bindApi = reinterpret_cast<unsigned (*)(unsigned)>(sym("eglBindAPI"));
    auto choose = reinterpret_cast<unsigned (*)(EGLDisplay, const int*, EGLConfig*, int, int*)>(sym("eglChooseConfig"));
    auto createContext = reinterpret_cast<EGLContext (*)(EGLDisplay, EGLConfig, EGLContext, const int*)>(sym("eglCreateContext"));
    auto createPbuffer = reinterpret_cast<EGLSurface (*)(EGLDisplay, EGLConfig, const int*)>(sym("eglCreatePbufferSurface"));
    auto makeCurrent = reinterpret_cast<unsigned (*)(EGLDisplay, EGLSurface, EGLSurface, EGLContext)>(sym("eglMakeCurrent"));
    auto getProc = reinterpret_cast<void* (*)(const char*)>(sym("eglGetProcAddress"));
    if (!getDisplay || !initialize || !bindApi || !choose || !createContext || !createPbuffer || !makeCurrent || !getProc) return err = "EGL is missing functions", nullptr;
    EGLDisplay dpy = getDisplay(nullptr);
    int major = 0, minor = 0;
    if (!dpy || !initialize(dpy, &major, &minor)) return err = "no EGL display", nullptr;
    bindApi(0x30A2);   // EGL_OPENGL_API
    const int cfgAttrs[] = {0x3033, 0x0001 /* PBUFFER */, 0x3040, 0x0008 /* OPENGL */, 0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, 0x3025, 24, 0x3038};
    EGLConfig cfg = nullptr;
    int n = 0;
    if (!choose(dpy, cfgAttrs, &cfg, 1, &n) || n < 1) return err = "no EGL config for OpenGL", nullptr;
    const int ctxAttrs[] = {0x3098, 3, 0x30FB, 3, 0x30FD, 0x1 /* core */, 0x3038};
    EGLContext ctx = createContext(dpy, cfg, nullptr, ctxAttrs);
    const int pbAttrs[] = {0x3057, 32, 0x3056, 32, 0x3038};
    EGLSurface surf = createPbuffer(dpy, cfg, pbAttrs);
    if (!ctx || !surf || !makeCurrent(dpy, surf, surf, ctx)) return err = "no OpenGL 3.3 core context", nullptr;
    GLSetup gs;
    gs.getProc = [getProc](const char* name) { return getProc(name); };
    gs.size = [](int& w, int& h) { w = 32, h = 32; };
    return createOpenGL(gs, err);
}
#endif

int main() {
    int ran = 0;
    if (!vulkanBuilt()) std::printf("Vulkan: not in this build\n");
    else for (bool software : {false, true}) {
        VulkanSetup s;
        s.software = software;
        s.validation = std::getenv("ANIMUS_VALIDATION") != nullptr;
        std::string err;
        auto d = createVulkan(s, err);
        if (!d) {
            std::printf("Vulkan (%s): %s\n", software ? "software" : "GPU", err.c_str());
            continue;
        }
        if (software && d->description().find("llvmpipe") == std::string::npos && ran) continue;   // (the same GPU again)
        run(*d);
        ++ran;
    }
#if defined(__linux__)
    {
        std::string err;
        if (auto d = openGLHeadless(err)) run(*d);
        else std::printf("OpenGL: %s\n", err.c_str());
    }
#endif
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
