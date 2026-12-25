// SPDX-License-Identifier: AGPL-3.0-or-later
// render/Gpu.h, drawn offscreen and read back: Vulkan (the GPU's, and the CPU's llvmpipe when it is installed).
#include "render/Gpu.h"
#include "render/MeshDraw.h"
#include "render/SceneRenderer.h"
#include "render/Shading.h"

#include <cmath>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <cstdlib>
#include <algorithm>
#include <chrono>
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

// a depth texture's texels as colours: red where nothing nearer than 0 (never written, after a clear to 0), blue where
// it is clear (1), green in between
static bool depthSeen(Device& d, gpu::Texture depth, int side, std::vector<uint8_t>& rgba) {
    TextureDesc td;
    td.width = td.height = side, td.target = true;
    const gpu::Texture out = d.createTexture(td);
    PipelineDesc pd;
    pd.vertex = "in vec2 aPos;\nvoid main() { gl_Position = vec4(aPos, 0.5, 1.0); }\n";
    pd.fragment = "uniform sampler2D uD;\nout vec4 fragColor;\nvoid main() { float z = texelFetch(uD, ivec2(gl_FragCoord.xy), 0).r;\n"
                  "fragColor = vec4(z <= 0.0 ? 1.0 : 0.0, z > 0.0 && z < 1.0 ? 1.0 : 0.0, z >= 1.0 ? 1.0 : 0.0, 1.0); }\n";
    pd.attrs = {{"aPos", 2, 0}};
    pd.stride = 8;
    pd.cull = Cull::None;
    pd.depthTest = pd.depthWrite = false;
    pd.depth = Format::None;
    std::string err;
    const Pipeline pipe = d.createPipeline(pd, err);
    if (!pipe) return std::fprintf(stderr, "%s\n", err.c_str()), false;
    const float all[] = {-1, -1, 3, -1, -1, 3};
    const Buffer vb = d.createBuffer(all, sizeof all);
    Pass p;
    p.color = out;
    d.beginPass(p);
    d.bind(pipe);
    d.vertices(vb);
    d.texture("uD", depth, {Filter::Nearest, Wrap::Clamp});
    d.draw(0, 3);
    d.endPass();
    d.finish();
    int w = 0, h = 0;
    const bool ok = d.readPixels(out, rgba, w, h) && w == side && h == side;
    d.destroy(vb), d.destroy(pipe), d.destroy(out);
    return ok;
}
static void clearDepth(Device& d, gpu::Texture depth, float to) {
    Pass p;
    p.depth = depth, p.clearDepthTo = to;
    d.beginPass(p);
    d.endPass();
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

    {   // arrays of single floats and ints, each element its own (as the materials' map strengths and flags)
        PipelineDesc ad = pd;
        ad.fragment = "uniform float uF[7];\nuniform int uI[7];\nin vec2 vUv;\nout vec4 fragColor;\n"
                      "void main() { fragColor = vec4(uF[1], uF[5], uF[6], uI[3] == 1 && uI[0] == 0 ? 1.0 : 0.0); }\n";
        ad.cull = Cull::None;
        const Pipeline ap = d.createPipeline(ad, err);
        CHECK(ap);
        if (!ap) std::fprintf(stderr, "%s\n", err.c_str());
        p.clear[0] = p.clear[1] = p.clear[2] = 0, p.clear[3] = 0;
        d.beginPass(p);
        d.bind(ap);
        d.vertices(vb);
        const float fs[7] = {0, 0.2f, 0, 0, 0, 0.6f, 1.0f}, is[7] = {0, 0, 0, 1, 0, 0, 0};
        d.uniform("uF", fs, 1, 7);
        d.uniform("uI", is, 1, 7);
        d.draw(0, 3);
        d.endPass();
        d.finish();
        CHECK(d.readPixels(color, rgba, w, h));
        if (rgba.size() == 32 * 32 * 4) {
            const uint8_t* q = px(rgba, w, 4, 4);
            std::printf("arrays: %d %d %d %d\n", q[0], q[1], q[2], q[3]);
            CHECK(near(q, 51, 153, 255) && q[3] == 255);
        }
        d.destroy(ap);
    }

    if (d.maxSamples() > 1) {   // multisampled: a triangle's slanted edge averaged into the plain target
        TextureDesc md;
        md.width = md.height = 32, md.target = true, md.samples = 4;
        const gpu::Texture mc = d.createTexture(md);
        md.format = Format::Depth32F;
        const gpu::Texture mdp = d.createTexture(md);
        CHECK(d.describe(mc).samples > 1);
        PipelineDesc sd = pd;
        sd.fragment = "in vec2 vUv;\nout vec4 fragColor;\nvoid main() { fragColor = vec4(1.0); }\n";
        sd.samples = d.describe(mc).samples;
        const Pipeline sp = d.createPipeline(sd, err);
        CHECK(sp);
        Pass mp;
        mp.color = mc, mp.depth = mdp, mp.resolve = color, mp.resolveDepth = depth;
        clearDepth(d, depth, 0);
        mp.clear[0] = mp.clear[1] = mp.clear[2] = 0, mp.clear[3] = 1;
        d.beginPass(mp);
        d.bind(sp);
        d.vertices(vb);
        d.draw(0, 3);
        d.endPass();
        d.finish();
        CHECK(d.readPixels(color, rgba, w, h));
        int between = 0, white = 0;
        for (size_t i = 0; i + 3 < rgba.size(); i += 4) {
            if (rgba[i] > 20 && rgba[i] < 235) ++between;
            if (rgba[i] >= 250) ++white;
        }
        std::printf("multisampled: %d of the edge's pixels in between, %d white\n", between, white);
        CHECK(between >= 16 && white > 300);
        std::vector<uint8_t> z;   // (its depth with it: the triangle's, clear beside it)
        CHECK(depthSeen(d, depth, 32, z));
        if (z.size() == 32 * 32 * 4) CHECK(near(px(z, 32, 4, 4), 0, 255, 0) && near(px(z, 32, 28, 28), 0, 0, 255));
        d.destroy(sp);
        d.destroy(mc);
        d.destroy(mdp);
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

// The scene renderer (render/SceneRenderer.h): a red box standing on the ground, drawn into a texture with shadows,
// ambient occlusion and the cinematic style's ray traced shadows; then a material's own shader, and Bake Materials.
static void runScene(Device& d) {
    Document doc;
    Material red;
    red.color = Color::rgb8(220, 30, 30);
    doc.state.materials.push_back(red);
    Mesh& m = doc.state.mesh;
    const Vec3 c[8] = {{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}, {-1, -1, 2}, {1, -1, 2}, {1, 1, 2}, {-1, 1, 2}};
    Id v[8];
    for (int i = 0; i < 8; ++i) v[i] = m.addVertexRaw(c[i]);
    const int quads[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
    for (const auto& q : quads) {
        std::vector<Id> loop = {v[q[0]], v[q[1]], v[q[2]], v[q[3]]};
        for (int i = 0; i < 4; ++i) m.addEdgeRaw(loop[i], loop[(i + 1) % 4]);
        Vec3 n = (c[q[1]] - c[q[0]]).cross(c[q[2]] - c[q[0]]).normalized();
        const Id f = m.addFaceRaw(loop, {}, n);
        if (f != kNone) m.faces[f].front.material = 0;
    }
    m.touch();
    doc.style.showAxes = doc.style.showObjects = false;
    doc.style.shadows = true;
    doc.style.ambientOcclusion = true;

    SceneRenderer r(d, nullptr);
    std::string log;
    const bool ready = r.initialize(&log);
    CHECK(ready);
    if (!ready) {
        std::fprintf(stderr, "%s\n", log.c_str());
        return;
    }
    TextureDesc td;
    td.width = td.height = 96, td.target = true;
    SceneRenderer::Target t;
    t.color = d.createTexture(td);
    td.format = Format::Depth32F;
    t.depth = d.createTexture(td);
    Camera cam;
    cam.setViewport(96, 96);
    cam.eye = Vec3(6, -8, 5);
    cam.target = Vec3(0, 0, 1);
    cam.setSceneRadius(Vec3(0, 0, 1), 2);
    auto shot = [&](std::vector<uint8_t>& rgba) {
        r.render(doc, cam, Preview(), 1.0, t);
        d.finish();
        int w = 0, h = 0;
        return d.readPixels(t.color, rgba, w, h) && w == 96 && h == 96;
    };
    std::vector<uint8_t> rgba;
    CHECK(shot(rgba));
    const uint8_t* mid = px(rgba, 96, 48, 48);
    CHECK(mid[0] > 90 && mid[0] > mid[1] * 2 && mid[0] > mid[2] * 2);   // (the box: red, lit)
    const uint8_t* top = px(rgba, 96, 48, 94);
    CHECK(top[0] > 180 && top[1] > 180 && top[2] > 180);              // (the hazy horizon above it)
    const uint8_t* ground = px(rgba, 96, 4, 4);
    CHECK(ground[0] > 60 && std::abs(ground[0] - ground[1]) < 40);     // (the ground below: not red)

    for (const bool smooth : {false, true}) {   // the target's depth, antialiased or not: what a host draws after is hidden by it
        const bool was = doc.style.antialiasing;
        doc.style.antialiasing = smooth;
        clearDepth(d, t.depth, 0);
        std::vector<uint8_t> z;
        CHECK(shot(rgba));
        CHECK(depthSeen(d, t.depth, 96, z));
        if (z.size() == 96 * 96 * 4) CHECK(near(px(z, 96, 48, 48), 0, 255, 0) && near(px(z, 96, 48, 94), 0, 0, 255));
        doc.style.antialiasing = was;
    }

    {   // looking at the sun: its disc in the middle; then Game Mode's soft shadows: the box's shadow on the ground
        const Camera was = cam;
        doc.style.sunAzimuth = 0, doc.style.sunAltitude = 20;
        cam.eye = Vec3(2, -6, 2);
        cam.target = cam.eye + doc.style.sunDirection();
        CHECK(shot(rgba));
        const uint8_t* sun = px(rgba, 96, 48, 48);
        std::printf("towards the sun: %d %d %d\n", sun[0], sun[1], sun[2]);
        CHECK(sun[0] > 240 && sun[1] > 235 && sun[2] > 200);
        cam = was;
        for (int soft = 0; soft < 2; ++soft) {
            r.setSoftShadows(soft == 1, 10.0);
            CHECK(shot(rgba));
            const Vec3 h = Vec3(doc.style.sunDirection().x, doc.style.sunDirection().y, 0).normalized();
            double sx, sy, lx, ly;
            cam.project(Vec3(0, 0, 0) - h * 2.2, sx, sy);
            cam.project(Vec3(0, 0, 0) + Vec3(-h.y, h.x, 0) * 3.0 - h * 2.2, lx, ly);   // (beside the shadow)
            const uint8_t* sh = px(rgba, 96, std::clamp(int(sx), 0, 95), std::clamp(95 - int(sy), 0, 95));
            const uint8_t* li = px(rgba, 96, std::clamp(int(lx), 0, 95), std::clamp(95 - int(ly), 0, 95));
            std::printf("%s shadows: ground in the shadow %d, in the sun %d\n", soft ? "soft" : "sharp", sh[1], li[1]);
            CHECK(sh[1] + 15 < li[1]);
        }
        r.setSoftShadows(false);
        doc.style = RenderStyle();
        doc.style.showAxes = doc.style.showObjects = false;
        doc.style.shadows = true;
        doc.style.ambientOcclusion = true;
    }

    doc.style.cinematic = true;   // ray traced shadows and light rays
    CHECK(shot(rgba));
    mid = px(rgba, 96, 48, 48);
    CHECK(mid[0] > 70 && mid[0] > mid[1] * 2);

    // a material's own shader (physically based, the surface green), drawn instead of the plain look
    doc.style.cinematic = false;
    doc.state.materials[0].shader = "void surface(inout Surface s) { s.albedo = vec3(0.0, 0.8, 0.0); }";
    doc.state.materials[0].shaderOn = true;
    ++doc.materialsRevision;
    std::string slog;
    CHECK(r.compileSurfaceShader(doc.state.materials[0].shader, &slog));
    if (!slog.empty()) std::fprintf(stderr, "%s\n", slog.c_str());
    CHECK(!r.compileSurfaceShader("void surface(inout Surface s) { s.albedo = nonsense; }", &slog) && !slog.empty());
    CHECK(shot(rgba));
    mid = px(rgba, 96, 48, 48);
    CHECK(mid[1] > mid[0] + 30 && mid[1] > mid[2] + 30);

    {   // light probes (setReflections): a mirror floor before the red box shows it, red; without them, the sky
        doc.state.materials[0].shaderOn = false;
        Material mirror;
        mirror.color = Color::rgb8(255, 255, 255);
        mirror.pbr = true;
        mirror.maps[MapMetallic].strength = 1.0f;
        mirror.maps[MapRoughness].strength = 0.0f;
        doc.state.materials.push_back(mirror);
        ++doc.materialsRevision;
        const Vec3 fc[4] = {{-6, -6, 0.002}, {6, -6, 0.002}, {6, 6, 0.002}, {-6, 6, 0.002}};
        Id fv[4];
        for (int i = 0; i < 4; ++i) fv[i] = m.addVertexRaw(fc[i]);
        std::vector<Id> loop(fv, fv + 4);
        for (int i = 0; i < 4; ++i) m.addEdgeRaw(loop[i], loop[(i + 1) % 4]);
        const Id f = m.addFaceRaw(loop, {}, Vec3(0, 0, 1));
        CHECK(f != kNone);
        if (f != kNone) m.faces[f].front.material = 1;
        m.touch();
        const Camera was = cam;
        cam.eye = Vec3(0, -9, 1.2);
        cam.target = Vec3(0, 0, 0.6);
        double fx = 0, fy = 0;
        cam.project(Vec3(0, -3, 0), fx, fy);   // (the floor there reflects the box's side)
        const int x = std::clamp(int(fx), 0, 95), y = std::clamp(95 - int(fy), 0, 95);
        int red[2][3] = {};
        for (int on = 0; on < 2; ++on) {
            r.setReflections(on ? 64 : 0);
            CHECK(shot(rgba));
            for (int i = 0; i < 300 && !r.probesSettled(); ++i) shot(rgba);
            CHECK(r.probesSettled());
            const uint8_t* q = px(rgba, 96, x, y);
            for (int k = 0; k < 3; ++k) red[on][k] = q[k];
        }
        std::printf("mirror floor before the box: without probes %d %d %d, with %d %d %d\n", red[0][0], red[0][1], red[0][2],
                    red[1][0], red[1][1], red[1][2]);
        CHECK(red[0][2] >= red[0][0]);                                        // (the sky: bluish)
        CHECK(red[1][0] > red[1][1] * 2 && red[1][0] > red[1][2] * 2 && red[1][0] > 60);   // (the box: red)
        r.setReflections(0);
        cam = was;
        m.faces[f].alive = false;
        m.touch();
        doc.state.materials[0].shaderOn = true;   // (as Bake Materials below expects it)
        ++doc.materialsRevision;
    }

    // Bake Materials: one triangle over the whole page, its albedo green
    SceneRenderer::BakeBatch bb;
    bb.material = 0;
    const float corners[3][2] = {{-1, -1}, {3, -1}, {-1, 3}};
    for (const auto& k : corners) {
        const float vert[SceneRenderer::kBakeStride] = {k[0], k[1], 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0.5f,
                                                        (k[0] + 1) * 0.5f, (k[1] + 1) * 0.5f};
        bb.verts.insert(bb.verts.end(), vert, vert + SceneRenderer::kBakeStride);
    }
    std::array<std::vector<uint8_t>, 5> pages;
    CHECK(r.bakePage(doc, 16, {bb}, pages, 1));
    CHECK(pages[0].size() == 16 * 16 * 4 && pages[0][1] > 150 && pages[0][0] < 40);

    r.cleanup();
    d.destroy(t.color), d.destroy(t.depth);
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

// a cut-out's see-through pixels take the colour of the opaque ones near them (its mipmaps then keep its colour)
static void testBleed() {
    std::vector<uint8_t> px(4 * 4 * 4, 0);
    for (int i = 0; i < 16; ++i) px[size_t(i) * 4 + 0] = px[size_t(i) * 4 + 1] = px[size_t(i) * 4 + 2] = 255;   // (white, unseen)
    auto set = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        uint8_t* p = &px[size_t(y * 4 + x) * 4];
        p[0] = r, p[1] = g, p[2] = b, p[3] = 255;
    };
    set(0, 0, 20, 100, 30);   // (two needles, green)
    set(3, 3, 40, 120, 50);
    animus::bleedTransparent(px, 4, 4);
    bool green = true;
    for (int i = 0; i < 16; ++i) green = green && px[size_t(i) * 4 + 1] > px[size_t(i) * 4] + 40 && px[size_t(i) * 4 + 1] > px[size_t(i) * 4 + 2] + 40;
    CHECK(green);
    CHECK(px[0] == 20 && px[1] == 100 && px[3] == 255);   // (what shows, as it was)
    CHECK(px[size_t(1) * 4 + 3] == 0);                    // (what doesn't, still see-through)
}


// Global illumination (setGlobalIllumination): inside a sealed room with thick walls the floor goes dark (no light
// comes in); with its roof taken off it is lit by the sky again, less than out in the open.
static void setEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
static double gGap = 0;
static double gFloor = 10;   // the ground's half width (the wider, the further apart the probes: 2 m at most)   // each quad pulled in by this at its edges: cracks between faces meant to meet
static void addQuad(Mesh& m, const Vec3& a0, const Vec3& b0, const Vec3& c0, const Vec3& e0, Id mat) {
    const Vec3 mid = (a0 + b0 + c0 + e0) * 0.25;
    auto in = [&](const Vec3& p) {
        const Vec3 d = mid - p;
        const double l = d.length();
        return l > 0 ? p + d * (gGap / l) : p;
    };
    const Vec3 a = in(a0), b = in(b0), c = in(c0), e = in(e0);
    Id v[4] = {m.addVertexRaw(a), m.addVertexRaw(b), m.addVertexRaw(c), m.addVertexRaw(e)};
    std::vector<Id> loop(v, v + 4);
    for (int i = 0; i < 4; ++i) m.addEdgeRaw(loop[i], loop[(i + 1) % 4]);
    const Id f = m.addFaceRaw(loop, {}, (b - a).cross(c - a).normalized());
    if (f != kNone) m.faces[f].front.material = mat;
}
// a box's six faces, facing out (or in)
static void addBox(Mesh& m, const Vec3& lo, const Vec3& hi, bool inward, bool roof, Id mat) {
    const Vec3 c[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z},
                       {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
    const int q[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
    for (int k = 0; k < 6; ++k) {
        if (k == 1 && !roof) continue;
        if (inward) addQuad(m, c[q[k][3]], c[q[k][2]], c[q[k][1]], c[q[k][0]], mat);
        else addQuad(m, c[q[k][0]], c[q[k][1]], c[q[k][2]], c[q[k][3]], mat);
    }
}
static void runGi(Device& d) {
    auto floorOf = [&](bool roof, bool gi, bool inside) {
        Document doc;
        Material white;
        white.color = Color::rgb8(200, 200, 200);
        doc.state.materials.push_back(white);
        Mesh& m = doc.state.mesh;
        const double F = gFloor;
        addQuad(m, {-F, -F, 0}, {F, -F, 0}, {F, F, 0}, {-F, F, 0}, 0);
        addBox(m, {-3, -3, 0.01}, {3, 3, 3.2}, false, roof, 0);    // (the walls' outsides)
        addBox(m, {-2.8, -2.8, 0.02}, {2.8, 2.8, 3.0}, true, roof, 0);   // (and insides)
        m.touch();
        doc.style.showAxes = doc.style.showObjects = false;
        doc.style.shadows = true;
        doc.style.sunAltitude = 50;
        SceneRenderer r(d, nullptr);
        if (!r.initialize()) return -1;
        r.setReflections(32);
        r.setGlobalIllumination(gi ? 32 : 0);
        TextureDesc td;
        td.width = td.height = 64, td.target = true;
        SceneRenderer::Target t;
        t.color = d.createTexture(td);
        td.format = Format::Depth32F;
        t.depth = d.createTexture(td);
        Camera cam;
        cam.setViewport(64, 64);
        cam.eye = inside ? Vec3(-2, -2, 1.6) : Vec3(-8, -8, 1.6);
        cam.target = inside ? Vec3(0.5, 0.5, 0.0) : Vec3(-5.5, -5.5, 0.0);
        cam.setSceneRadius(Vec3(0, 0, 1), 10);
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        for (int i = 0; i < 160; ++i) r.render(doc, cam, Preview(), 1.0, t);
        d.finish();
        int g = -1;
        if (d.readPixels(t.color, rgba, w, h) && w == 64) {
            const uint8_t* q = px(rgba, 64, 32, 32);
            g = (q[0] + q[1] + q[2]) / 3;
        }
        d.destroy(t.color), d.destroy(t.depth);
        r.cleanup();
        return g;
    };
    const int sealedNoGi = floorOf(true, false, true), sealed = floorOf(true, true, true), open = floorOf(false, true, true),
              outside = floorOf(true, true, false);
    gGap = 0.00001;   // (a hundredth of a millimetre between every face)
    const int cracked = floorOf(true, true, true);
    gGap = 0;
    gFloor = 200;   // (probes 2 m apart: some fall in the walls, and move out of them)
    const int wide = floorOf(true, true, true), wideOpen = floorOf(false, true, true);
    gFloor = 10;
    std::printf("the floor: sealed room without GI %d, with %d; cracked %d; roofless %d; outside %d; in a wide level %d, "
                "roofless %d\n", sealedNoGi, sealed, cracked, open, outside, wide, wideOpen);
    CHECK(wide >= 0 && wide < 12);
    if (d.rayQueries()) {   // the GPU's own ray tracing and Animus' own: the same light
        auto timed = [&](bool roof, double& ms) {
            const auto t0 = std::chrono::steady_clock::now();
            const int g = floorOf(roof, true, true);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return g;
        };
        double hwMs = 0, swMs = 0, ms = 0;
        const int hwSealed = timed(true, hwMs), hwOpen = timed(false, ms);
        setEnv("ANIMUS_SOFTWARE_RAYS", "1");
        const int swSealed = timed(true, swMs), swOpen = timed(false, ms);
        setEnv("ANIMUS_SOFTWARE_RAYS", nullptr);
        std::printf("ray queries: sealed %d (software %d), roofless %d (software %d); %.0f ms against %.0f\n", hwSealed, swSealed,
                    hwOpen, swOpen, hwMs, swMs);
        CHECK(hwSealed >= 0 && hwSealed < 25 && std::abs(hwSealed - swSealed) <= 4);
        CHECK(std::abs(hwOpen - swOpen) <= 6);
    }
    CHECK(wideOpen > wide + 30);
    CHECK(cracked >= 0 && cracked < 25);            // (cracks under half a millimetre let no light in)
    CHECK(sealed >= 0 && sealed < 25);              // (no light comes in: dark)
    CHECK(sealedNoGi > sealed + 30);                // (without it, lit by the sky through the walls)
    CHECK(open > sealed + 30 && open <= outside + 10);   // (a way in: lit, as much as comes in)
}

// The same few vertices drawn many times, each with its own place: from the first, and from a later one
static void runInstances(Device& d) {
    PipelineDesc pd;
    pd.vertex = "in vec2 aPos;\nin vec2 aAt;\nin vec3 aTint;\nout vec3 vTint;\nvoid main() { vTint = aTint; gl_Position = vec4(aPos * 0.5 + aAt, 0.5, 1.0); }\n";
    pd.fragment = "in vec3 vTint;\nout vec4 fragColor;\nvoid main() { fragColor = vec4(vTint, 1.0); }\n";
    pd.attrs = {{"aPos", 2, 0}, {"aAt", 2, 0, true}, {"aTint", 3, 8, true}};
    pd.stride = 8, pd.instanceStride = 20;
    pd.cull = Cull::None;
    std::string err;
    const Pipeline pipe = d.createPipeline(pd, err);
    CHECK(pipe);
    const float quad[] = {-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1};
    const float each[] = {-0.5f, -0.5f, 1, 0, 0, 0.5f, -0.5f, 0, 1, 0, -0.5f, 0.5f, 0, 0, 1};
    const Buffer vb = d.createBuffer(quad, sizeof quad), ib = d.createBuffer(each, sizeof each);
    TextureDesc td;
    td.width = td.height = 32, td.target = true;
    Pass p;
    p.color = d.createTexture(td);
    td.format = Format::Depth32F;
    p.depth = d.createTexture(td);
    for (const int from : {0, 1}) {
        d.beginPass(p);
        d.bind(pipe);
        d.vertices(vb);
        d.instances(ib);
        d.drawInstanced(0, 6, from, 3 - from);
        d.endPass();
        d.finish();
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(d.readPixels(p.color, rgba, w, h) && w == 32);
        if (rgba.empty()) return;
        CHECK(near(px(rgba, 32, 8, 8), from ? 0 : 255, 0, 0));
        CHECK(near(px(rgba, 32, 24, 8), 0, 255, 0));
        CHECK(near(px(rgba, 32, 8, 24), 0, 0, 255));
        CHECK(near(px(rgba, 32, 24, 24), 0, 0, 0));
    }
    d.destroy(vb), d.destroy(ib), d.destroy(pipe), d.destroy(p.color), d.destroy(p.depth);
}

// A big mesh's edges, kept on the GPU: a ball of soft edges shows its outline and nothing inside it; its shown ones
// show; a selected one is blue; hidden ones are left out till asked for. And the overlay's rows.
static void runEdges(Device& d) {
    Document doc;
    Mesh& m = doc.state.mesh;
    const int segs = 48, rings = 24;
    std::vector<std::vector<Id>> v(rings + 1);
    for (int r = 0; r <= rings; ++r)
        for (int s = 0; s < (r == 0 || r == rings ? 1 : segs); ++s) {
            const double a = kPi * r / rings, b = 2 * kPi * s / segs;
            v[r].push_back(m.addVertexRaw(Vec3(std::sin(a) * std::cos(b), std::sin(a) * std::sin(b), std::cos(a))));
        }
    for (int r = 0; r < rings; ++r)
        for (int s = 0; s < segs; ++s) {
            std::vector<Id> loop;
            for (Id q : {v[r][s % v[r].size()], v[r + 1][s % v[r + 1].size()], v[r + 1][(s + 1) % v[r + 1].size()], v[r][(s + 1) % v[r].size()]})
                if (std::find(loop.begin(), loop.end(), q) == loop.end()) loop.push_back(q);
            Vec3 mid;
            for (size_t i = 0; i < loop.size(); ++i) m.addEdgeRaw(loop[i], loop[(i + 1) % loop.size()]), mid += m.pos(loop[i]);
            m.addFaceRaw(loop, {}, mid);
        }
    for (Edge& e : m.edges) e.soft = e.smooth = true;
    m.touch();
    CHECK(m.edges.size() > 2000);
    doc.style.showAxes = doc.style.showObjects = doc.style.sky = doc.style.ground = doc.style.antialiasing = false;
    doc.style.edges = doc.style.profiles = true;
    doc.style.faceStyle = RenderStyle::HiddenLine;
    SceneRenderer r(d, nullptr);
    CHECK(r.initialize());
    TextureDesc td;
    td.width = td.height = 128, td.target = true;
    SceneRenderer::Target t;
    t.color = d.createTexture(td);
    td.format = Format::Depth32F;
    t.depth = d.createTexture(td);
    Camera cam;
    cam.setViewport(128, 128);
    cam.eye = Vec3(6, 0.3, 0.2), cam.target = Vec3();
    cam.setSceneRadius(Vec3(), 1);
    // how many pixels are dark, and blue, in the middle of the ball, and over all of the picture
    auto count = [&](int& darkIn, int& dark, int& blueIn) {
        r.render(doc, cam, Preview(), 1.0, t);
        d.finish();
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        darkIn = dark = blueIn = -1;
        if (!d.readPixels(t.color, rgba, w, h)) return;
        darkIn = dark = blueIn = 0;
        double cx, cy, ex, ey;
        cam.project(Vec3(), cx, cy);
        cam.project(Vec3(0, 0, 1), ex, ey);
        const double rad = std::hypot(ex - cx, ey - cy);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const uint8_t* p = px(rgba, w, x, y);
                const bool in = std::hypot(x + 0.5 - cx, h - y - 0.5 - cy) < rad * 0.8, black = p[0] < 60 && p[1] < 60 && p[2] < 60;
                dark += black, darkIn += black && in, blueIn += in && p[2] > 200 && p[0] < 60;
            }
    };
    int in = 0, all = 0, blue = 0;
    count(in, all, blue);
    std::printf("a soft ball: %d dark pixels, %d inside it\n", all, in);
    CHECK(in == 0 && all > 100 && blue == 0);   // (its outline alone)
    Id front = kNone;   // an edge facing the eye
    for (Id e = 0; e < (Id)m.edges.size(); ++e)
        if ((m.pos(m.edges[e].v[0]) + m.pos(m.edges[e].v[1])).x > 1.97) front = e;
    CHECK(front != kNone);
    m.edges[front].soft = false;
    m.touch();
    count(in, all, blue);
    CHECK(in > 2 && blue == 0);                 // (shown: drawn)
    doc.selection.edges.insert(front);
    count(in, all, blue);
    CHECK(in == 0 && blue > 2);                 // (selected: in blue, not black under it)
    doc.selection.clear();
    m.edges[front].hidden = true;
    m.touch();
    count(in, all, blue);
    CHECK(in == 0 && blue == 0);
    doc.style.edges = doc.style.profiles = false;
    count(in, all, blue);
    CHECK(all == 0);

    // the overlay: its rows with anything on them, the last one's gone from the picture
    std::vector<uint8_t> paint(128 * 128 * 4, 0), rgba;
    auto dot = [&](int y, uint8_t on) { for (int x = 60; x < 64; ++x) paint[size_t(y * 128 + x) * 4 + 1] = paint[size_t(y * 128 + x) * 4 + 3] = on; };
    int w = 0, h = 0;
    for (const int y : {20, 100}) {
        dot(20, 0), dot(100, 0), dot(y, 255);
        count(in, all, blue);
        CHECK(r.drawOverlay(paint.data(), 128, 128, t) == std::make_pair(y, y + 1));
        d.finish();
        CHECK(d.readPixels(t.color, rgba, w, h));
        CHECK(near(px(rgba, 128, 62, 127 - y), 0, 255, 0) && !near(px(rgba, 128, 62, 127 - (120 - y)), 0, 255, 0));
    }
    dot(100, 0);
    CHECK(r.drawOverlay(paint.data(), 128, 128, t) == std::make_pair(0, 0));
    r.cleanup();
    d.destroy(t.color), d.destroy(t.depth);
}

int main() {
    testBleed();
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
        runInstances(*d);
        runEdges(*d);
        runScene(*d);
        runGi(*d);
        ++ran;
        if (!software) {   // another device on this one's Vulkan device (a host's, as Spatia's): the same pictures
            VulkanSetup sh;
            CHECK(vulkanHandles(*d, sh.shared));
            auto shared = createVulkan(sh, err);
            CHECK(shared != nullptr);
            if (shared) {
                std::printf("%s\n", shared->description().c_str());
                runScene(*shared);
                // its textures' images, for the host to read
                TextureDesc td;
                td.target = true;
                const gpu::Texture t = shared->createTexture(td);
                uint64_t image = 0, view = 0;
                int layout = -1;
                CHECK(vulkanImage(*shared, t, image, view, layout) && image && view);
                shared->destroy(t);
                shared->finish();
                shared.reset();   // (the device itself stays: d's)
            }
            run(*d);   // (and d still works)
        }
    }
#if defined(__linux__)
    {
        std::string err;
        if (auto d = openGLHeadless(err)) run(*d), runInstances(*d), runEdges(*d), runScene(*d), runGi(*d);
        else std::printf("OpenGL: %s\n", err.c_str());
    }
#endif
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
