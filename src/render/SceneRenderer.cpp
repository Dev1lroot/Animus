// SPDX-License-Identifier: AGPL-3.0-or-later
#include "render/SceneRenderer.h"

#include "core/Components.h"
#include "core/Parallel.h"
#include "core/Solids.h"
#include "core/SurfaceGen.h"
#include "core/SurfaceMesh.h"
#include "core/Triangulate.h"
#include "render/MeshDraw.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>

namespace animus {

namespace {

using gpu::Blend;
using gpu::Compare;
using gpu::Cull;
using gpu::Format;

// ---- the shaders (GLSL as OpenGL 3.3 takes it, without #version: render/Gpu.h)

// A face's vertex. AN_MASK: a mask's layer (its own vertices: where it is on its mask); AN_BAKE: Bake Materials (drawn
// at its place on the page).
const char* kFaceVS = R"(
in vec3 aPos; in vec3 aNormal; in vec2 aUvF; in vec2 aUvB; in vec4 aColF; in vec4 aColB;
in vec4 aSurf;   // what the material's surface made it: layer, part, seed, height (core/SurfaceGen)
#ifdef AN_BAKE
in vec2 aAtlas;
#endif
#ifdef AN_MASK
in vec2 aMaskUv;      // Material Brush paint (core/PaintMask.h): its texel on the face's mask (from its tiles' box on the
in vec4 aMaskSel;     // page), which channel is this layer's material, which hold materials up to it (x < 0: the
in vec4 aMaskBelow;   // colour painted over them), where its tiles are in the index: first, tiles across, down
in vec4 aMaskRegion;
#endif
centroid out vec2 vMaskUv; out vec4 vMaskSel; out vec4 vMaskBelow; flat out vec4 vMaskRegion;
uniform mat4 uMVP;
uniform mat4 uModel;
uniform mat3 uNrm; // normal matrix of the model transform
out vec3 vN; out vec3 vWorld; out vec2 vUvF; out vec2 vUvB; out vec4 vColF; out vec4 vColB; out vec4 vSurf;
void main() {
    vN = uNrm * aNormal; vUvF = aUvF; vUvB = aUvB; vColF = aColF; vColB = aColB; vSurf = aSurf;
#ifdef AN_MASK
    vMaskUv = aMaskUv; vMaskSel = aMaskSel; vMaskBelow = aMaskBelow; vMaskRegion = aMaskRegion;
#else
    vMaskUv = vec2(0.0); vMaskSel = vec4(0.0); vMaskBelow = vec4(0.0); vMaskRegion = vec4(0.0, 0.0, 0.0, 1.0);
#endif
    vWorld = (uModel * vec4(aPos, 1.0)).xyz;
#ifdef AN_BAKE
    gl_Position = vec4(aAtlas * 2.0 - 1.0, 0.0, 1.0);
#else
    gl_Position = uMVP * vec4(aPos, 1.0);
#endif
}
)";

// kFaceVS for a custom shader that moves its surface: its displace() runs on each vertex, in the world (core/
// Material.h: shaderVertexDecls, shaderVertexCode).
std::string displaceVertexSource(const std::string& user) {
    std::string src = R"(
in vec3 aPos; in vec3 aNormal; in vec2 aUvF; in vec2 aUvB; in vec4 aColF; in vec4 aColB; in vec4 aSurf;
#ifdef AN_BAKE
in vec2 aAtlas;
#endif
#ifdef AN_MASK
in vec2 aMaskUv; in vec4 aMaskSel; in vec4 aMaskBelow; in vec4 aMaskRegion;
#endif
centroid out vec2 vMaskUv; out vec4 vMaskSel; out vec4 vMaskBelow; flat out vec4 vMaskRegion;
uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNrm;
out vec3 vN; out vec3 vWorld; out vec2 vUvF; out vec2 vUvB; out vec4 vColF; out vec4 vColB; out vec4 vSurf;
)";
    src += shaderVertexDecls();
    src += "#line 1 1\n" + shaderVertexCode(user) + "\n#line 1 2\n";
    src += R"(void main() {
    vUvF = aUvF; vUvB = aUvB; vColF = aColF; vColB = aColB; vSurf = aSurf;
#ifdef AN_MASK
    vMaskUv = aMaskUv; vMaskSel = aMaskSel; vMaskBelow = aMaskBelow; vMaskRegion = aMaskRegion;
#else
    vMaskUv = vec2(0.0); vMaskSel = vec4(0.0); vMaskBelow = vec4(0.0); vMaskRegion = vec4(0.0, 0.0, 0.0, 1.0);
#endif
    Vertex v;
    v.position = (uModel * vec4(aPos, 1.0)).xyz;
    v.normal = normalize(uNrm * aNormal);
    v.uv = aUvF;
    v.pinned = aSurf.y < 0.5 ? aSurf.z : 0.0;   // (a cut surface's vertex: its seed says it is pinned)
#ifdef AN_BAKE
    vWorld = v.position;
    vN = v.normal;
    gl_Position = vec4(aAtlas * 2.0 - 1.0, 0.0, 1.0);
#else
    displace(v);
    vWorld = v.position;
    vN = v.normal;
    gl_Position = uViewProj * vec4(v.position, 1.0);
#endif
}
)";
    return src;
}

// Sun shadows (1 = lit, 0 = in shadow). The point is pushed along its normal by the bias to avoid self-shadowing
// acne.
//  * uShadowMap: the whole model, 3x3 PCF (the editor's shadows).
//  * uNearMap (Game Mode, "real" shadows): a sharp map of the area around the camera, filtered with percentage-
//    closer soft shadows: a blocker search finds how far the caster is from the receiver, and the filter widens with
//    it, so shadows are crisp where objects touch the ground and soften with distance like the sun's (contact
//    hardening). A per-pixel rotated Poisson disc hides the sampling pattern. It blends into the whole-model map at
//    its border.
//  * Cinematic: ray traced, through the bounding volume hierarchies of render/RayScene in RGBA32F textures.
const char* kShadowText = R"(
uniform bool uShadows;
uniform mat4 uLightVP;
uniform float uShadowBias;
uniform sampler2DShadow uShadowMap;
uniform bool uNearOn;
uniform mat4 uNearVP;
uniform float uNearBias;
uniform float uPenumbra;     // filter radius (map uv) per unit of depth between caster and receiver
uniform float uShadowSearch; // blocker search radius (map uv)
uniform sampler2DShadow uNearMap;
uniform sampler2D uNearDepth; // the same map, raw depths for the blocker search
const vec2 kPoisson[16] = vec2[](
    vec2(-0.94201624, -0.39906216), vec2(0.94558609, -0.76890725), vec2(-0.09418410, -0.92938870), vec2(0.34495938, 0.29387760),
    vec2(-0.91588581, 0.45771432), vec2(-0.81544232, -0.87912464), vec2(-0.38277543, 0.27676845), vec2(0.97484398, 0.75648379),
    vec2(0.44323325, -0.97511554), vec2(0.53742981, -0.47373420), vec2(-0.26496911, -0.41893023), vec2(0.79197514, 0.19090188),
    vec2(-0.24188840, 0.99706507), vec2(-0.81409955, 0.91437590), vec2(0.19984126, 0.78641367), vec2(0.14383161, -0.14100790));
float shadowFar(vec3 p, vec3 n) {
    vec4 c = uLightVP * vec4(p + n * uShadowBias, 1.0);
    vec3 s = c.xyz / c.w * 0.5 + 0.5;
    if (s.x <= 0.0 || s.x >= 1.0 || s.y <= 0.0 || s.y >= 1.0 || s.z >= 1.0) return 1.0;
    vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) sum += texture(uShadowMap, vec3(s.xy + vec2(x, y) * texel, s.z));
    return sum / 9.0;
}
float shadowSoft(vec3 s) {
    float texel = 1.0 / float(textureSize(uNearMap, 0).x);
    float a = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    mat2 R = mat2(cos(a), sin(a), -sin(a), cos(a));
    float search = clamp(uShadowSearch, 3.0 * texel, 40.0 * texel);
    float blockers = 0.0, sumDepth = 0.0;
    for (int i = 0; i < 16; ++i) {
        float d = texture(uNearDepth, s.xy + R * kPoisson[i] * search).r;
        if (d < s.z - 1e-4) { sumDepth += d; blockers += 1.0; }
    }
    if (blockers < 0.5) return 1.0;
    float gap = s.z - sumDepth / blockers;
    float radius = clamp(gap * uPenumbra, 1.2 * texel, 40.0 * texel);
    float lit = 0.0;
    for (int i = 0; i < 16; ++i) lit += texture(uNearMap, vec3(s.xy + R * kPoisson[i] * radius, s.z));
    return lit / 16.0;
}
uniform bool uRtOn;
uniform sampler2D uRtNodes, uRtTris, uRtScene; // uRtScene: the instance tree, then the instances from uRtInstBase
uniform int uRtInstBase;
uniform float uRtEps;         // ray start offset (m)
uniform vec3 uRtSun;          // towards the sun
uniform float uRtSunRadius;   // the sun disc's size (tangent of its angular radius)
vec4 rtFetch(sampler2D t, int i) { return texelFetch(t, ivec2(i & 4095, i >> 12), 0); }   // (4096 texels a row)
float rtNoise() { return fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))); }
bool rtBox(vec3 o, vec3 inv, vec3 lo, vec3 hi, float tmax) {
    vec3 t0 = (lo - o) * inv, t1 = (hi - o) * inv;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    return max(max(tn.x, tn.y), max(tn.z, 0.0)) <= min(min(tf.x, tf.y), min(tf.z, tmax));
}
vec3 rtInv(vec3 d) { return 1.0 / mix(d, vec3(1e-20), lessThan(abs(d), vec3(1e-20))); }
#ifndef AN_RTHW
// Where a ray (o, d) meets a triangle (v0, v0 + e1, v0 + e2), or -1. The triangle is taken RT_SEAL (0.5 mm) wider all
// round, so a crack between faces meant to meet (a millionth of a metre, from rounding) lets no light through.
const float RT_SEAL = 0.0005;
float rtTri(vec3 o, vec3 d, vec3 v0, vec3 e1, vec3 e2) {
    vec3 pv = cross(d, e2);
    float det = dot(e1, pv);
    if (abs(det) < 1e-14) return -1.0;
    vec3 nc = cross(e1, e2);
    float area2 = length(nc);
    if (area2 < 1e-12) return -1.0;
    // (the seal in barycentric terms: over the triangle's least height, at most its longest edge)
    float tol = RT_SEAL * sqrt(max(dot(e1, e1), max(dot(e2, e2), dot(e2 - e1, e2 - e1)))) / area2;
    float id = 1.0 / det;
    vec3 sv = o - v0;
    float u = dot(sv, pv) * id;
    if (u < -tol || u > 1.0 + tol) return -1.0;
    vec3 q = cross(sv, e1);
    float v = dot(d, q) * id;
    if (v < -tol || u + v > 1.0 + tol) return -1.0;
    return dot(e2, q) * id;
}
bool rtMesh(vec3 o, vec3 d, float tmax, int root) {
    vec3 inv = rtInv(d);
    int stack[32];
    int sp = 0;
    stack[sp++] = root;
    while (sp > 0) {
        int n = stack[--sp];
        vec4 a = rtFetch(uRtNodes, 2 * n), b = rtFetch(uRtNodes, 2 * n + 1);
        if (!rtBox(o, inv, a.xyz, b.xyz, tmax)) continue;
        int count = int(b.w + 0.5), idx = int(a.w + 0.5);
        if (count > 0) {
            for (int i = 0; i < count; ++i) {
                int t = 3 * (idx + i);
                float th = rtTri(o, d, rtFetch(uRtTris, t).xyz, rtFetch(uRtTris, t + 1).xyz, rtFetch(uRtTris, t + 2).xyz);
                if (th > uRtEps * 0.25 && th < tmax) return true;
            }
        } else if (sp < 30) {
            stack[sp++] = idx;
            stack[sp++] = idx + 1;
        }
    }
    return false;
}
// Anything between o and o + d * tmax (d unit length)?
bool rtOccluded(vec3 o, vec3 d, float tmax) {
    vec3 inv = rtInv(d);
    int stack[24];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int n = stack[--sp];
        vec4 a = rtFetch(uRtScene, 2 * n), b = rtFetch(uRtScene, 2 * n + 1);
        if (!rtBox(o, inv, a.xyz, b.xyz, tmax)) continue;
        int count = int(b.w + 0.5), idx = int(a.w + 0.5);
        if (count > 0) {
            for (int i = 0; i < count; ++i) {
                int k = uRtInstBase + 4 * (idx + i);
                vec4 r0 = rtFetch(uRtScene, k), r1 = rtFetch(uRtScene, k + 1), r2 = rtFetch(uRtScene, k + 2);
                int root = int(rtFetch(uRtScene, k + 3).x + 0.5);
                vec3 lo = vec3(dot(r0.xyz, o) + r0.w, dot(r1.xyz, o) + r1.w, dot(r2.xyz, o) + r2.w);
                vec3 ld = vec3(dot(r0.xyz, d), dot(r1.xyz, d), dot(r2.xyz, d));
                if (rtMesh(lo, ld, tmax, root)) return true;
            }
        } else if (sp < 22) {
            stack[sp++] = idx;
            stack[sp++] = idx + 1;
        }
    }
    return false;
}
// The nearest thing a ray meets (d unit length): its distance (-1: nothing within tmax), its face's normal (as it
// faces, either way) and colour (display; the ray scene keeps a face's in its triangles' spare floats).
float rtTrace(vec3 o, vec3 d, float tmax, out vec3 nOut, out vec3 colorOut) {
    vec3 inv = rtInv(d);
    float best = tmax;
    int bestTri = -1, bestInst = -1;
    int stack[24];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int n = stack[--sp];
        vec4 a = rtFetch(uRtScene, 2 * n), b = rtFetch(uRtScene, 2 * n + 1);
        if (!rtBox(o, inv, a.xyz, b.xyz, best)) continue;
        int count = int(b.w + 0.5), idx = int(a.w + 0.5);
        if (count > 0) {
            for (int i = 0; i < count; ++i) {
                int k = uRtInstBase + 4 * (idx + i);
                vec4 r0 = rtFetch(uRtScene, k), r1 = rtFetch(uRtScene, k + 1), r2 = rtFetch(uRtScene, k + 2);
                int root = int(rtFetch(uRtScene, k + 3).x + 0.5);
                vec3 lo = vec3(dot(r0.xyz, o) + r0.w, dot(r1.xyz, o) + r1.w, dot(r2.xyz, o) + r2.w);
                vec3 ld = vec3(dot(r0.xyz, d), dot(r1.xyz, d), dot(r2.xyz, d));
                vec3 linv = rtInv(ld);
                int st[32];
                int sq = 0;
                st[sq++] = root;
                while (sq > 0) {
                    int m = st[--sq];
                    vec4 na = rtFetch(uRtNodes, 2 * m), nb = rtFetch(uRtNodes, 2 * m + 1);
                    if (!rtBox(lo, linv, na.xyz, nb.xyz, best)) continue;
                    int c = int(nb.w + 0.5), first = int(na.w + 0.5);
                    if (c > 0) {
                        for (int j = 0; j < c; ++j) {
                            int t = 3 * (first + j);
                            float th = rtTri(lo, ld, rtFetch(uRtTris, t).xyz, rtFetch(uRtTris, t + 1).xyz, rtFetch(uRtTris, t + 2).xyz);
                            if (th > uRtEps * 0.25 && th < best) best = th, bestTri = t, bestInst = k;
                        }
                    } else if (sq < 30) {
                        st[sq++] = first;
                        st[sq++] = first + 1;
                    }
                }
            }
        } else if (sp < 22) {
            stack[sp++] = idx;
            stack[sp++] = idx + 1;
        }
    }
    if (bestTri < 0) return -1.0;
    vec4 t0 = rtFetch(uRtTris, bestTri), t1 = rtFetch(uRtTris, bestTri + 1), t2 = rtFetch(uRtTris, bestTri + 2);
    vec3 nl = cross(t1.xyz, t2.xyz);
    vec4 r0 = rtFetch(uRtScene, bestInst), r1 = rtFetch(uRtScene, bestInst + 1), r2 = rtFetch(uRtScene, bestInst + 2);
    nOut = normalize(r0.xyz * nl.x + r1.xyz * nl.y + r2.xyz * nl.z);   // (a normal: by the inverse's transpose)
    colorOut = vec3(t0.w, t1.w, t2.w);
    return best;
}
#endif
#ifdef AN_RTHW
// The GPU's own ray tracing (ray queries): the scene's structure, and each triangle's colour and normal (its mesh's)
// from its instance's number on, two texels each.
layout(binding = 64) uniform accelerationStructureEXT uRtTlas;
uniform sampler2D uRtHw;
bool rtOccluded(vec3 o, vec3 d, float tmax) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, uRtTlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT, 0xFF, o, uRtEps * 0.25, d, tmax);
    while (rayQueryProceedEXT(q)) {}
    return rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
float rtTrace(vec3 o, vec3 d, float tmax, out vec3 nOut, out vec3 colorOut) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, uRtTlas, gl_RayFlagsOpaqueEXT, 0xFF, o, uRtEps * 0.25, d, tmax);
    while (rayQueryProceedEXT(q)) {}
    nOut = vec3(0.0, 0.0, 1.0);
    colorOut = vec3(0.0);
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT) return -1.0;
    int i = rayQueryGetIntersectionInstanceCustomIndexEXT(q, true) + rayQueryGetIntersectionPrimitiveIndexEXT(q, true);
    colorOut = rtFetch(uRtHw, 2 * i).rgb;
    mat4x3 w2o = rayQueryGetIntersectionWorldToObjectEXT(q, true);
    nOut = normalize(transpose(mat3(w2o)) * rtFetch(uRtHw, 2 * i + 1).xyz);   // (a normal: by the inverse's transpose)
    return rayQueryGetIntersectionTEXT(q, true);
}
#endif
// Soft sun shadow: rays spread over the sun's disc.
float rtSun(vec3 p, vec3 n) {
    vec3 o = p + n * uRtEps;
    vec3 t1 = normalize(cross(uRtSun, abs(uRtSun.z) < 0.95 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
    vec3 t2 = cross(uRtSun, t1);
    float j = rtNoise(), lit = 0.0;
    for (int r = 0; r < 4; ++r) {
        float a = (j + float(r) * 0.25) * 6.2831853, rad = uRtSunRadius * sqrt(fract(j * 7.31 + float(r) * 0.37 + 0.11));
        vec3 L = normalize(uRtSun + (t1 * cos(a) + t2 * sin(a)) * rad);
        if (dot(L, n) > 0.0 && !rtOccluded(o, L, 1e7)) lit += 1.0;
    }
    return lit * 0.25;
}
// The shadow maps only (one hard look; light rays sample this many times).
float shadowMapHard(vec3 p) {
    if (uNearOn) {
        vec4 c = uNearVP * vec4(p, 1.0);
        vec3 s = c.xyz / c.w * 0.5 + 0.5;
        if (s.x > 0.0 && s.x < 1.0 && s.y > 0.0 && s.y < 1.0 && s.z < 1.0) return texture(uNearMap, s);
    }
    vec4 c = uLightVP * vec4(p, 1.0);
    vec3 s = c.xyz / c.w * 0.5 + 0.5;
    if (s.x <= 0.0 || s.x >= 1.0 || s.y <= 0.0 || s.y >= 1.0 || s.z >= 1.0) return 1.0;
    return texture(uShadowMap, s);
}
float shadowAt(vec3 p, vec3 n) {
    if (uRtOn) return rtSun(p, n);
    if (!uNearOn) return shadowFar(p, n);
    vec4 c = uNearVP * vec4(p + n * uNearBias, 1.0);
    vec3 s = c.xyz / c.w * 0.5 + 0.5;
    float edge = min(min(s.x, 1.0 - s.x), min(s.y, 1.0 - s.y));
    if (edge <= 0.0 || s.z >= 1.0) return shadowFar(p, n);
    float w = smoothstep(0.0, 0.08, edge);
    float near = shadowSoft(s);
    return w >= 1.0 ? near : mix(shadowFar(p, n), near, w);
}
)";

// What the shared shading (render/Shading.h) asks of the program: the sun's shadow (maps or rays) and the lights'
// (ray traced), after its lights chunk.
const char* kLightShadowsGlsl = R"(
uniform int uRtLights;        // lights that cast ray traced shadows (the first ones)
uniform float uRtLightSize;   // radius of a point or spot light (m)
float lightShadow(int i, vec3 p, vec3 n) {
    if (!uRtOn || i >= uRtLights) return 1.0;
    int type = int(uLightParam[i].x + 0.5);
    vec3 o = p + n * uRtEps;
    if (type == 2) return rtOccluded(o, uLightDir[i], 1e7) ? 0.0 : 1.0;
    float j = rtNoise(), lit = 0.0;
    for (int r = 0; r < 2; ++r) {
        float a = (j + float(r) * 0.5) * 6.2831853, z = fract(j * 3.7 + float(r) * 0.5) * 2.0 - 1.0;
        vec3 jit = vec3(sqrt(1.0 - z * z) * cos(a), sqrt(1.0 - z * z) * sin(a), z) * uRtLightSize;
        vec3 d = uLightPos[i] + jit - o;
        float dist = length(d);
        if (dist < 1e-4) { lit += 1.0; continue; }
        if (!rtOccluded(o, d / dist, dist - uRtEps)) lit += 1.0;
    }
    return lit * 0.5;
}
bool an_shadowed() { return uShadows; }
float an_sunShadow(vec3 p, vec3 n) { return uShadows ? shadowAt(p, n) : 1.0; }
float an_lightShadow(int i, vec3 p, vec3 n) { return lightShadow(i, p, n); }
)";

// Material Brush paint (the shared maskPaint): what kFaceVS passes on for it.
const char* kMaskInGlsl = R"(
centroid in vec2 vMaskUv;   // (multisampling: shaded where a pixel's samples on the face are, not at its centre off it)
in vec4 vMaskSel; in vec4 vMaskBelow; flat in vec4 vMaskRegion;
)";

// The chunks every lit face's program starts with (render/Shading.h, the shadows between).
// the shadows' and rays' chunk; hw: traced by the GPU's own ray queries (SceneRenderer::hwRays_)
// (the hardware's part is left out of the text where it is not used: what a shader declares is found in its text)
std::string shadowGlsl(bool hw) {
    std::string s = kShadowText;
    if (hw) return "#define AN_RTHW 1\n" + s;
    const size_t a = s.find("#ifdef AN_RTHW\n"), b = s.find("#endif", a);
    if (a != std::string::npos && b != std::string::npos) s.erase(a, b + 6 - a);
    return s;
}

std::string litHead(bool hw) {
    std::string s = "#define AN_PROBES 1\n";   // (light probes: Shading.cpp)
    s += shading::glslEnvironment();
    s += shadowGlsl(hw);
    s += shading::glslLights();
    s += kLightShadowsGlsl;
    s += shading::glslSurface();
    s += shading::glslMask();
    s += shading::glslProbes();
    s += shading::glslGi();
    s += kMaskInGlsl;
    return s;
}

const char* kFaceMain = R"(
in vec3 vN; in vec3 vWorld; in vec2 vUvF; in vec2 vUvB; in vec4 vColF; in vec4 vColB; in vec4 vSurf;
uniform bool uTexF; uniform bool uTexB;
uniform sampler2D uSamF; uniform sampler2D uSamB;
uniform int uMode;          // 0 material colours, 2 hidden line, 3 monochrome (images: uTexF/uTexB, either way)
uniform vec4 uBg; uniform vec4 uMonoF; uniform vec4 uMonoB;
uniform float uAlpha; uniform float uFade;
out vec4 fragColor;
uniform vec4 uFarCut;   // detail's reach (xyz the eye, w metres; 0: always drawn): thinning out over its last 30%
void farCut() {
    if (uFarCut.w <= 0.0) return;
    float fade = clamp((uFarCut.w - length(uFarCut.xyz - vWorld)) / (uFarCut.w * 0.3), 0.0, 1.0);
    if (fade < 1.0 && fract(sin(dot(floor(gl_FragCoord.xy), vec2(12.9898, 78.233))) * 43758.5453) > fade) discard;
}
void main() {
    farCut();
    bool front = gl_FrontFacing;
    vec3 n = normalize(vN);
    if (!front) n = -n;
    if (uMode == 2) { fragColor = vec4(mix(uBg.rgb, vec3(1.0), uFade), uAlpha); return; }
    vec4 base = front ? vColF : vColB;
    // A back side with nothing painted on it (alpha flagged negative): white dots over it, staggered, every 6 pixels.
    bool plainBack = !front && vColB.a < 0.0;
    if (base.a < 0.0) base.a = 1.0;
    if (plainBack) {
        ivec2 p = ivec2(gl_FragCoord.xy);
        ivec2 q = ivec2((p.x + ((p.y / 6) % 2) * 3) % 6, p.y % 6);
        if (q.x < 2 && q.y < 2) { fragColor = vec4(1.0, 1.0, 1.0, base.a * uAlpha); return; }
    }
    if (uMode == 3) base = front ? uMonoF : uMonoB;
    if (front && uTexF) base = vec4(texture(uSamF, vUvF).rgb, base.a);
    if (!front && uTexB) base = vec4(texture(uSamB, vUvB).rgb, base.a);
    base = maskPaint(base, vMaskUv, vMaskRegion, vMaskSel, vMaskBelow);
    fragColor = vec4(mix(an_plainLit(base.rgb, n, vWorld, 1.0), vec3(1.0), uFade), base.a * uAlpha);
}
)";

std::string faceFragmentSource(bool hw) { return litHead(hw) + shading::glslShade() + kFaceMain; }

// Physically based shading (metallic/roughness, GGX). Colours are shaded in linear space. A custom shader's code
// goes between the head and the tail.
const char* kPbrInputs = R"(
in vec3 vN; in vec3 vWorld; in vec2 vUvF; in vec2 vUvB; in vec4 vColF; in vec4 vColB; in vec4 vSurf;
out vec4 fragColor;
uniform sampler2D _BaseMap, _NormalMap, _MetallicMap, _RoughnessMap, _OcclusionMap, _HeightMap, _EmissionMap, _OpacityMap;
uniform float _Time;
)";

const char* kPbrTail = R"(
uniform int uHas[7];        // normal metallic roughness occlusion height emission opacity
uniform float uStrength[7];
uniform bool uHasBase; uniform float uBaseStrength; uniform bool uFlipY; uniform vec3 uEmission; uniform bool uBlend;
uniform vec3 uEye; uniform vec3 uForward; uniform bool uPerspective;
uniform float uAlpha; uniform float uFade;
uniform bool uCutout;         // holes where alpha is under a half
uniform bool uFoliage;        // shaded as facing up (Z), from either side: baked grass lit as its ground
uniform bool uBakeBlend;      // Bake Materials: drawn over what is there (a painted layer)
uniform int uBakeOut;         // Bake Materials: 0 lit as usual, 1 albedo, 2 normal, 3 roughness metallic occlusion, 4 emission, 5 opacity
uniform bool uBakeFront;      // (baking: the side being baked; the page's own winding says nothing)
uniform vec4 uFarCut;   // detail's reach (xyz the eye, w metres; 0: always drawn): thinning out over its last 30%
void farCut() {
    if (uFarCut.w <= 0.0) return;
    float fade = clamp((uFarCut.w - length(uFarCut.xyz - vWorld)) / (uFarCut.w * 0.3), 0.0, 1.0);
    if (fade < 1.0 && fract(sin(dot(floor(gl_FragCoord.xy), vec2(12.9898, 78.233))) * 43758.5453) > fade) discard;
}
void main() {
    if (uBakeOut == 0) farCut();
    bool front = uBakeOut > 0 ? uBakeFront : gl_FrontFacing;
    vec2 uv = front ? vUvF : vUvB;
    vec4 vertexColor = front ? vColF : vColB;
    if (vertexColor.a < 0.0) vertexColor.a = 1.0; // the unpainted-back flag
    vertexColor = maskPaint(vertexColor, vMaskUv, vMaskRegion, vMaskSel, vMaskBelow);
    vec3 Ng = normalize(vN);
    if (!front) Ng = -Ng;
    vec3 V = uPerspective ? normalize(uEye - vWorld) : -uForward;

    // Tangent frame from the screen-space derivatives of position and uv.
    vec3 dp1 = dFdx(vWorld), dp2 = dFdy(vWorld);
    vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
    vec3 dp2p = cross(dp2, Ng), dp1p = cross(Ng, dp1);
    vec3 T = dp2p * duv1.x + dp1p * duv2.x;
    vec3 B = dp2p * duv1.y + dp1p * duv2.y;
    float scale = sqrt(max(dot(T, T), dot(B, B)));
    bool frame = scale > 1e-12;
    if (frame) { T /= scale; B /= scale; }

    // Height: parallax occlusion in the direction of the viewer (not on layers and things, nor while baking; nor
    // where the most it moves the texture is under half a pixel: far off, its 24 steps would show nothing)
    vec3 tv = vec3(dot(V, T), dot(V, B), dot(V, Ng));
    float reach = length(tv.xy) / max(tv.z, 0.2) * uStrength[4] * 0.05;   // (in the texture's tiles)
    float footprint = max(length(duv1), length(duv2));
    if (frame && uHas[4] != 0 && uStrength[4] > 0.0 && vSurf.y < 0.5 && uBakeOut == 0 && reach > 0.5 * footprint) {
        const int steps = 24;
        float layer = 1.0 / float(steps);
        vec2 delta = tv.xy / max(tv.z, 0.2) * uStrength[4] * 0.05 * layer;
        float depth = 0.0;
        float h = 1.0 - textureGrad(_HeightMap, uv, duv1, duv2).r;
        for (int i = 0; i < steps && depth < h; ++i) {
            uv -= delta;
            depth += layer;
            h = 1.0 - textureGrad(_HeightMap, uv, duv1, duv2).r;
        }
    }

    Surface s;
    s.uv = uv;
    s.worldPos = vWorld;
    s.viewDir = V;
    vec3 base = vertexColor.rgb;
    float baseAlpha = 1.0;
    if (uHasBase) {
        vec4 t = mt_tex(_BaseMap, uv);
        base = mix(base, t.rgb, uBaseStrength);
        if (uBlend || uCutout) baseAlpha = mix(1.0, t.a, uBaseStrength);
    }
    s.albedo = lin(base);
    s.metallic = uStrength[1] * (uHas[1] != 0 ? mt_tex(_MetallicMap, uv).r : 1.0);
    s.roughness = uStrength[2] * (uHas[2] != 0 ? mt_tex(_RoughnessMap, uv).r : 1.0);
    s.normal = Ng;
    // (the maps' fine detail: none far off, where a pixel takes in much of a tile; never while baking)
    float detail = uBakeOut > 0 ? 1.0 : mt_detail(uv);
    if (frame && uHas[0] != 0 && detail > 0.0) {
        vec3 t = mt_tex(_NormalMap, uv).xyz * 2.0 - 1.0;
        if (uFlipY) t.y = -t.y;
        t.xy *= uStrength[0] * detail;
        s.normal = normalize(T * t.x + B * t.y + Ng * max(t.z, 1e-3));
    }
    s.emission = lin(uEmission) * uStrength[5];
    if (uHas[5] != 0) s.emission *= lin(mt_tex(_EmissionMap, uv).rgb);
    s.ao = uHas[3] != 0 && detail > 0.0 ? mix(1.0, mt_tex(_OcclusionMap, uv).r, uStrength[3] * detail) : 1.0;
    s.alpha = vertexColor.a * baseAlpha;
    if (uHas[6] != 0) s.alpha *= mix(1.0, mt_tex(_OpacityMap, uv).r, uStrength[6]);
    s.layer = vSurf.x;
    s.part = vSurf.y;
    s.seed = vSurf.z;
    s.height = vSurf.w;
    srf_finish(s, lin(vColB.rgb), normalize(vN));   // (a thing is tinted by its second colour)

    surface(s);
    if ((s.part > 0.5 && s.part < 1.5) || uCutout) {   // (layers and cut-outs: whole or not there)
        if (s.alpha < 0.5) discard;
        s.alpha = 1.0;
    }
    if (uFoliage && uBakeOut == 0) s.normal = vec3(0.0, 0.0, 1.0);
    if (uBakeOut > 0) {
        // the material, not the light: what Bake Materials keeps in its pictures. The page is drawn flat (its x and y
        // are the baked texture's u and v), so the normal is put in the frame the baked material will be drawn in.
        float a = clamp(s.alpha, 0.0, 1.0);
        if (uBakeOut == 1) {   // (a layer keeps its shade in its colour: its baked copy has no occlusion map)
            vec3 c = s.part > 0.5 && (s.part < 1.5 || s.part > 2.5) ? s.albedo * s.ao : s.albedo;   // (and a card's)
            fragColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), a);
            return;
        }
        if (uBakeOut == 2) {
            vec3 Nb = normalize(s.normal);
            vec3 q1 = dFdx(vWorld), q2 = dFdy(vWorld);
            vec3 c2 = cross(q2, Ng), c1 = cross(Ng, q1);
            vec3 Tb = c2, Bb = c1;   // (the atlas' uv runs with x and y: du = (1, 0), dv = (0, 1) a pixel)
            float sc = sqrt(max(dot(Tb, Tb), dot(Bb, Bb)));
            vec3 t = vec3(0.0, 0.0, 1.0);
            if (sc > 1e-20) {
                Tb /= sc; Bb /= sc;
                float tt = dot(Tb, Tb), tb = dot(Tb, Bb), bb = dot(Bb, Bb), det = tt * bb - tb * tb;
                float nt = dot(Nb, Tb), nb = dot(Nb, Bb);
                t.xy = abs(det) > 1e-12 ? vec2(bb * nt - tb * nb, tt * nb - tb * nt) / det : vec2(0.0);
                t.z = max(dot(Nb, Ng), 0.0);
            }
            fragColor = vec4(clamp(t * 0.5 + 0.5, 0.0, 1.0), a);
            return;
        }
        if (uBakeOut == 3) { fragColor = vec4(clamp(s.roughness, 0.0, 1.0), clamp(s.metallic, 0.0, 1.0), clamp(s.ao, 0.0, 1.0), a); return; }
        if (uBakeOut == 4) { fragColor = vec4(pow(clamp(s.emission, 0.0, 1.0), vec3(1.0 / 2.2)), a); return; }
        // (a painted layer covers what is under it by its weight: blended over it, not put in its place)
        fragColor = uBakeBlend ? vec4(1.0, 1.0, 1.0, a) : vec4(a, a, a, 1.0);
        return;
    }

    vec4 shaded = an_shadePbr(s, vWorld, Ng, V, 1.0);
    fragColor = vec4(mix(shaded.rgb, vec3(1.0), uFade), shaded.a * uAlpha);
}
)";

std::string pbrFragmentSource(const std::string& user, bool hw) {
    std::string src = litHead(hw) + kPbrInputs;
    if (user.empty()) {
        src += "void surface(inout Surface s) {}\n";
    } else {
        src += "#line 1\n";   // (messages count the lines of the user's code)
        src += user;
        src += "\n";
    }
    src += "#line 1000\n";
    src += shading::glslShade();
    src += kPbrTail;
    return src;
}

// Lines as screen-space quads (no geometry shaders: each corner of a line's quad is a vertex of its own, knowing both
// ends). aCorner: which end (x: 0 or 1) and side (y: -1 or 1).
// AN_EDGES: a mesh's edges, an instance each, kept on the GPU: which are drawn (on the outline, their faces turned
// away, selected) is told here, each frame, by their faces' normals (as SceneRenderer::collectEdges does for small ones).
const char* kLineVS = R"(
in vec3 aP0; in vec3 aP1; in vec2 aCorner;
#ifdef AN_EDGES
in vec3 aN0; in vec3 aN1;   // the normals of its faces
in vec2 aKind;              // its faces (0, 1, 2, 3: more) + 4 soft + 8 hidden; which edge it is
uniform vec4 uEye;          // in the mesh's coordinates: the eye (w 1), or the way towards it (w 0: a parallel view)
uniform vec4 uColor;
uniform int uPass;          // SceneRenderer::EdgePass: 0 shown, 1 the outline, 2 hidden ones, 3 selected ones
uniform bool uOutline;      // the outline is drawn apart
uniform bool uSoftOutline;  // (soft edges on it with it)
uniform bool uCulled;       // faces turned away are not drawn, nor edges of such faces alone
uniform bool uAnySelected;
uniform sampler2D uSelected;
bool shown() {
    int kind = int(aKind.x + 0.5), id = int(aKind.y + 0.5), faces = kind & 3;
    bool soft = (kind & 4) != 0, hidden = (kind & 8) != 0;
    bool selected = uAnySelected && texelFetch(uSelected, ivec2(id & 4095, id >> 12), 0).r > 0.5;
    if (uPass == 3 || selected) return uPass == 3 && selected;
    vec3 view = uEye.w > 0.5 ? uEye.xyz - (aP0 + aP1) * 0.5 : uEye.xyz;
    // (a face seen exactly edge-on, as in the standard views, is turned away: not one or the other by a float's rounding)
    float least = length(view) * 1e-6;
    bool f0 = dot(aN0, view) > least, f1 = dot(aN1, view) > least;
    if (uCulled && (faces == 3 || (faces == 1 && !f0) || (faces == 2 && !f0 && !f1))) return false;   // (3: the CPU's)
    bool outline = uOutline && (faces == 1 || (faces == 2 && f0 != f1));
    if (soft || hidden) {
        bool drawn = outline && soft && !hidden && uSoftOutline;
        return uPass == 1 ? drawn : uPass == 2 && !drawn;
    }
    return uPass == (outline ? 1 : 0);
}
#else
in vec4 aCol;
#endif
uniform mat4 uMVP;
uniform vec2 uViewport;
uniform float uWidth;
out vec4 gCol;
// Screen distance along the line for dashes: linear on screen (not perspective-corrected), so a long line into the
// distance keeps an even dash pattern instead of smearing into a solid one.
noperspective out float gDist;
void main() {
    gDist = 0.0;
#ifdef AN_EDGES
    gCol = uColor;
    if (!shown()) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
#else
    gCol = aCol;
#endif
    vec4 p0 = uMVP * vec4(aP0, 1.0), p1 = uMVP * vec4(aP1, 1.0);
    // Clip against the near plane (z >= -w); a point behind it would project to huge or mirrored screen coordinates.
    float d0 = p0.z + p0.w, d1 = p1.z + p1.w;
    if (d0 < 0.0 && d1 < 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    bool clip0 = d0 < 0.0, clip1 = d1 < 0.0;
    if (clip0) p0 = mix(p0, p1, d0 / (d0 - d1));
    if (clip1) p1 = mix(p1, p0, d1 / (d1 - d0));
    vec2 s0 = (p0.xy / p0.w) * 0.5 * uViewport;
    vec2 s1 = (p1.xy / p1.w) * 0.5 * uViewport;
    vec2 d = s1 - s0;
    float len = length(d);
    vec2 dir = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    vec2 nrm = vec2(-dir.y, dir.x) * (uWidth * 0.5);
    vec2 ext = dir * (uWidth * 0.25);
    bool end = aCorner.x > 0.5;
    vec4 p = end ? p1 : p0;
    vec2 o = (nrm * aCorner.y + (end ? ext : -ext)) / (0.5 * uViewport);
    // The dash pattern starts at the end that was not clipped, so it stays put while the camera moves.
    float g0 = clip0 ? len : 0.0, g1 = clip0 ? 0.0 : len;
    gDist = end ? g1 : g0;
    gl_Position = vec4(p.xy + o * p.w, p.z, p.w);
}
)";

const char* kLineFS = R"(
in vec4 gCol;
noperspective in float gDist;
uniform int uDash;
uniform float uDpr;
out vec4 fragColor;
void main() {
    if (uDash == 1 && mod(gDist, 10.0 * uDpr) > 6.0 * uDpr) discard;
    if (uDash == 2 && mod(gDist, 6.0 * uDpr) > 2.5 * uDpr) discard;
    fragColor = gCol;
}
)";

// A triangle over the whole pass.
const char* kScreenVS = R"(
in vec2 aPos;
out vec2 vUv; out vec2 vNdc;
void main() {
    vNdc = aPos;
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

const char* kSkyMain = R"(
in vec2 vNdc;
uniform mat4 uInvVP;
uniform vec4 uHorizon; uniform vec4 uBg;
uniform bool uUseSky; uniform bool uUseGround;
out vec4 fragColor;
void main() {
    vec4 a = uInvVP * vec4(vNdc, -1.0, 1.0);
    vec4 b = uInvVP * vec4(vNdc, 1.0, 1.0);
    vec3 dir = normalize(b.xyz / b.w - a.xyz / a.w);
    if (dir.z >= 0.0 && !uUseSky) { fragColor = uBg; return; }
    if (dir.z < 0.0 && !uUseGround) { fragColor = uUseSky ? uHorizon : uBg; return; }
    fragColor = vec4(an_skyColor(dir), 1.0);   // (the sky: the same that shiny things reflect)
    // Shadows cast onto the ground plane (z = 0).
    vec3 o = a.xyz / a.w;
    if (uShadows && dir.z < 0.0 && o.z > 0.0) {
        vec3 g = o + dir * (-o.z / dir.z);
        fragColor.rgb *= 1.0 - 0.35 * (1.0 - shadowAt(g, vec3(0.0, 0.0, 1.0)));
    }
}
)";

// Light probes (setReflections; read by Shading.cpp's an_probe*): every direction folded into a square (octahedral).
const char* kOctGlsl = R"(
vec2 oct_encode(vec3 v) {
    v /= abs(v.x) + abs(v.y) + abs(v.z);
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return v.xy * 0.5 + 0.5;
}
vec3 oct_decode(vec2 uv) {
    vec2 e = uv * 2.0 - 1.0;
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return normalize(v);
}
vec3 to_lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
)";

// The sky alone, every way (linear): the sky's probe.
const char* kProbeSkyMain = R"(
in vec2 vUv;
uniform vec4 uHorizon; uniform vec4 uBg;
uniform bool uUseSky; uniform bool uUseGround;
out vec4 fragColor;
void main() {
    vec3 dir = oct_decode(vUv);
    vec3 c;
    if (dir.z >= 0.0 && !uUseSky) c = uBg.rgb;
    else if (dir.z < 0.0 && !uUseGround) c = uUseSky ? uHorizon.rgb : uBg.rgb;
    else c = an_skyColor(dir);
    fragColor = vec4(to_lin(c), 1.0);
}
)";

// The six faces drawn from a probe (a cube's: display colours) folded into its square, made linear; uTaps x uTaps
// looks a texel (a small square: each of its texels sees many of the faces').
const char* kProbePackMain = R"(
in vec2 vUv;
uniform sampler2DArray uFaces;
uniform vec3 uFwd[6]; uniform vec3 uRight[6]; uniform vec3 uUp[6];
uniform int uTaps; uniform float uTexel;
out vec4 fragColor;
vec3 look(vec3 d) {
    int best = 0;
    float bd = -2.0;
    for (int i = 0; i < 6; ++i) {
        float k = dot(d, uFwd[i]);
        if (k > bd) { bd = k; best = i; }
    }
    vec2 xy = vec2(dot(d, uRight[best]), dot(d, uUp[best])) / bd;
    return texture(uFaces, vec3(xy * 0.5 + 0.5, float(best))).rgb;
}
void main() {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < uTaps; ++i)
        for (int j = 0; j < uTaps; ++j) {
            vec2 o = (vec2(i, j) + 0.5) / float(uTaps) - 0.5;
            sum += to_lin(look(oct_decode(vUv + o * uTexel)));
        }
    fragColor = vec4(sum / float(uTaps * uTaps), 1.0);
}
)";

// A probe's levels from its square: 0 as it is, 1 what a face of roughness uRough reflects (GGX), 2 the light falling
// on a face (cosine).
const char* kProbeFilterMain = R"(
in vec2 vUv;
uniform sampler2D uBase;
uniform float uRough; uniform int uMode;
out vec4 fragColor;
vec2 hammersley(int i, int n) {
    uint b = uint(i);
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    return vec2(float(i) / float(n), float(b) * 2.3283064365386963e-10);
}
void main() {
    if (uMode == 0) { fragColor = vec4(texture(uBase, vUv).rgb, 1.0); return; }
    vec3 N = oct_decode(vUv);
    vec3 T = normalize(cross(abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), N)), B = cross(N, T);
    const int n = 96;
    float a = uRough * uRough;
    vec3 sum = vec3(0.0);
    float w = 0.0;
    for (int i = 0; i < n; ++i) {
        vec2 u = hammersley(i, n);
        float phi = 6.2831853 * u.y;
        if (uMode == 2) {
            float r = sqrt(u.x);
            vec3 L = T * (r * cos(phi)) + B * (r * sin(phi)) + N * sqrt(max(1.0 - u.x, 0.0));
            sum += texture(uBase, oct_encode(L)).rgb;
            w += 1.0;
        } else {
            float ct = sqrt((1.0 - u.x) / (1.0 + (a * a - 1.0) * u.x)), st = sqrt(max(1.0 - ct * ct, 0.0));
            vec3 H = T * (st * cos(phi)) + B * (st * sin(phi)) + N * ct;
            vec3 L = 2.0 * dot(N, H) * H - N;
            float nl = dot(N, L);
            if (nl > 0.0) { sum += texture(uBase, oct_encode(L)).rgb * nl; w += nl; }
        }
    }
    fragColor = vec4(sum / max(w, 1e-4), 1.0);
}
)";

// Global illumination: a ray's direction (each probe's uGiRays of them, spread evenly, turned anew each frame); how
// far probe g has moved (out of walls: in cells), as last kept (where it was: uShift probes along; none if new).
const char* kGiRayGlsl = R"(
uniform int uGiRays;
uniform mat4 uRayRot;
vec3 giMoved(sampler2D off, ivec3 g, vec3 shift, ivec3 dm) {
    ivec3 pg = g + ivec3(shift);
    if (any(lessThan(pg, ivec3(0))) || any(greaterThanEqual(pg, dm))) return vec3(0.0);
    int pi = pg.x + pg.y * dm.x + pg.z * dm.x * dm.y;
    return texelFetch(off, ivec2(pi % 128, pi / 128), 0).xyz;
}
vec3 giRayDir(int i, int n) {
    float phi = 2.39996323 * float(i), z = 1.0 - (2.0 * float(i) + 1.0) / float(n), r = sqrt(max(1.0 - z * z, 0.0));
    return mat3(uRayRot) * vec3(r * cos(phi), r * sin(phi), z);
}
)";

// A probe's rays (a texel each: x the ray, y the probe): what each meets, lit (raw: the sky's probe's units), and how
// far (negative: the back of something, the probe inside it).
const char* kGiTraceMain = R"(
in vec2 vUv;
uniform vec3 uTraceOrigin; uniform float uTraceSpacing;
uniform sampler2D uOffPrev; uniform vec3 uShift; uniform bool uOffValid;
out vec4 fragColor;
void main() {
    int ray = int(gl_FragCoord.x), probe = int(gl_FragCoord.y);
    ivec3 dm = ivec3(uGiDims + 0.5);
    ivec3 g = ivec3(probe % dm.x, (probe / dm.x) % dm.y, probe / (dm.x * dm.y));
    vec3 o = uTraceOrigin + vec3(g) * uTraceSpacing + (uOffValid ? giMoved(uOffPrev, g, uShift, dm) * uTraceSpacing : vec3(0.0));
    vec3 d = giRayDir(ray, uGiRays);
    vec3 n, col;
    float t = rtTrace(o, d, 1e5, n, col);
    if (t < 0.0) {
        fragColor = vec4(pow(max(an_skyColor(d), vec3(0.0)), vec3(2.2)), 1e4);
        return;
    }
    if (dot(n, d) > 0.0) {
        fragColor = vec4(0.0, 0.0, 0.0, -t);
        return;
    }
    vec3 p = o + d * t, ps = p + n * (uRtEps * 4.0);
    vec3 L = vec3(0.0);
    if (uSunOn && dot(n, uLight) > 0.0 && !rtOccluded(ps, uLight, 1e7))
        L += pow(max(uSunColor, vec3(0.0)), vec3(2.2)) * dot(n, uLight);
    for (int i = 0; i < uLightCount; ++i) {
        vec3 Ld;
        vec3 c = lightAt(i, p, Ld);
        float nl = dot(n, Ld);
        if (nl > 0.0 && dot(c, c) > 1e-8 && !rtOccluded(ps, Ld, length(uLightPos[i] - p))) L += c * nl;
    }
    L /= gi_k();   // (direct light as the sky's probe counts it: an_giAmbient scales it back)
    L += gi_irradiance(p, n, -d).rgb;   // (what is bounced there already: more bounces each frame)
    fragColor = vec4(pow(max(col, vec3(0.0)), vec3(2.2)) * L, t);
}
)";

// A probe's tile from its rays: uMode 0 the light from each direction (cosine), 1 the distance (its mean and mean
// square, a narrow lobe); with what it held (where it was: uShift probes along) by uHyst.
const char* kGiBlendMain = R"(
in vec2 vUv;
uniform sampler2D uRays, uPrev;
uniform int uMode, uTile;
uniform vec3 uShift; uniform vec3 uGiDims;
uniform float uHyst, uMaxDist, uSpacing;
out vec4 fragColor;
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy), tile = px / uTile;
    int i = tile.x + tile.y * 128;
    ivec3 dm = ivec3(uGiDims + 0.5);
    if (i >= dm.x * dm.y * dm.z) { fragColor = vec4(0.0); return; }
    if (uMode == 2) {
        // where the probe should be (in cells from its place, at most 0.45 of one): out of what it is inside (its
        // rays meet backs of faces: past the nearest of them), off a face it is too near
        ivec3 g = ivec3(i % dm.x, (i / dm.x) % dm.y, i / (dm.x * dm.y));
        vec3 off = uHyst > 0.0 ? giMoved(uPrev, g, uShift, dm) : vec3(0.0);
        int back = 0;
        float nearBack = 1e9, nearFront = 1e9;
        vec3 backDir = vec3(0.0), frontDir = vec3(0.0);
        for (int r = 0; r < uGiRays; ++r) {
            float a = texelFetch(uRays, ivec2(r, i), 0).a;
            vec3 dr = giRayDir(r, uGiRays);
            if (a < 0.0) {
                ++back;
                if (-a < nearBack) nearBack = -a, backDir = dr;
            } else if (a < nearFront) {
                nearFront = a, frontDir = dr;
            }
        }
        float keep = 0.2 * uSpacing;   // (how near a face a probe may be)
        vec3 move = vec3(0.0);
        if (float(back) > 0.25 * float(uGiRays)) move = backDir * (nearBack + keep * 0.5);
        else if (nearFront < keep) move = -frontDir * (keep - nearFront);
        vec3 next = off + move / uSpacing;
        fragColor = vec4(any(greaterThan(abs(next), vec3(0.45))) ? off : next, 1.0);
        return;
    }
    ivec2 cell = px - tile * uTile;
    vec3 dir = oct_decode((vec2(cell) + 0.5) / float(uTile));
    vec3 sum = vec3(0.0);
    float ws = 0.0;
    for (int r = 0; r < uGiRays; ++r) {
        vec4 ray = texelFetch(uRays, ivec2(r, i), 0);
        float c = max(dot(dir, giRayDir(r, uGiRays)), 0.0);
        if (uMode == 0) {
            sum += ray.rgb * c;
            ws += c;
        } else {
            float w = pow(c, 50.0), dist = min(abs(ray.a), uMaxDist);
            sum += vec3(dist, dist * dist, 0.0) * w;
            ws += w;
        }
    }
    vec3 est = ws > 1e-4 ? sum / ws : vec3(0.0);
    // (a probe whose rays meet the backs of faces is inside something: it stops counting, alpha 0)
    float back = 0.0;
    if (uMode == 0)
        for (int r = 0; r < uGiRays; ++r) back += texelFetch(uRays, ivec2(r, i), 0).a < 0.0 ? 1.0 : 0.0;
    float alive = back > 0.2 * float(uGiRays) ? 0.0 : 1.0;
    ivec3 g = ivec3(i % dm.x, (i / dm.x) % dm.y, i / (dm.x * dm.y)), pg = g + ivec3(uShift);
    float h = ws > 1e-4 ? uHyst : 1.0;   // (no ray near this texel this frame: it keeps what it had)
    vec4 now = vec4(est, alive), prev = now;
    if (h > 0.0 && all(greaterThanEqual(pg, ivec3(0))) && all(lessThan(pg, dm))) {
        int pi = pg.x + pg.y * dm.x + pg.z * dm.x * dm.y;
        prev = texelFetch(uPrev, ivec2(pi % 128, pi / 128) * uTile + cell, 0);
    } else {
        h = 0.0;
    }
    if (h >= 1.0) prev.a = now.a;   // (whether it is inside something: this frame's still)
    fragColor = mix(now, prev, h);
}
)";

const char* kFlatVS = R"(
in vec3 aPos;
uniform mat4 uMVP;
void main() { gl_Position = uMVP * vec4(aPos, 1.0); }
)";

const char* kFlatFS = R"(
uniform vec4 uColor;
uniform bool uStipple;
out vec4 fragColor;
void main() {
    if (uStipple) {
        ivec2 p = ivec2(gl_FragCoord.xy);
        int row = p.y % 4;
        if (row == 1 || row == 3) discard;
        if (((p.x + (row == 2 ? 2 : 0)) % 4) != 0) discard;
    }
    fragColor = uColor;
}
)";

const char* kDepthFS = R"(
void main() {}
)";

// a grass card's shadow: its blades alone (core/SurfaceGen's cards; Shading's srf_blades, as it is drawn)
const char* kCardDepthMain = R"(
in vec4 vSurf;
void main() {
    if (vSurf.y <= 2.5) return;
    // (each blade a texel wider either side: thinner than the filter that softens shadows, they would fade away)
    float shade, d = fwidth(vSurf.w);
    if (srf_blades(vSurf.w, vSurf.x, vSurf.z, shade) < 0.5 && srf_blades(vSurf.w - d, vSurf.x, vSurf.z, shade) < 0.5 &&
        srf_blades(vSurf.w + d, vSurf.x, vSurf.z, shade) < 0.5)
        discard;
}
)";

// Light rays (cinematic): light scattered by the air towards the camera, marched along each pixel's view ray up to
// the surface behind it. The sun's shafts come from its shadow maps; lamps make beams, blocked by the model through
// ray tracing.
const char* kVolumeMain = R"(
in vec2 vUv;
uniform sampler2D uDepth;
uniform mat4 uInvVP;
uniform vec3 uEye;
uniform float uDensity;  // scattering per meter (sunlight)
uniform float uLampDensity; // the same for lamps (far dimmer than the sun, so the air shows them more)
uniform float uMaxDist;
uniform bool uSunShafts;
uniform vec3 uSunCol;
uniform int uVolLights;
out vec4 fragColor;
float hg(float c, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
void main() {
    float z = texture(uDepth, vUv).r;
    vec4 w = uInvVP * vec4(vUv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
    w.xyz /= w.w;
    vec3 rd = w.xyz - uEye;
    float dist = length(rd);
    rd /= max(dist, 1e-6);
    if (z >= 1.0) dist = uMaxDist;
    dist = min(dist, uMaxDist);
    const int STEPS = 32;
    float stepLen = dist / float(STEPS);
    float j = rtNoise();
    float phaseSun = hg(dot(rd, uRtSun), 0.6);
    vec3 acc = vec3(0.0);
    float trans = 1.0;
    for (int i = 0; i < STEPS; ++i) {
        float t = (float(i) + j) * stepLen;
        vec3 p = uEye + rd * t;
        vec3 L = vec3(0.0), lamps = vec3(0.0);
        if (uSunShafts) L += uSunCol * shadowMapHard(p) * phaseSun;
        for (int k = 0; k < uLightCount && k < uVolLights; ++k) {
            int type = int(uLightParam[k].x + 0.5);
            if (type == 2 && !uRtOn) continue; // an even haze otherwise
            vec3 Ld;
            vec3 c = lightAt(k, p, Ld);
            if (dot(c, c) < 1e-8) continue;
            float vis = 1.0;
            if (uRtOn && k < uRtLights) {
                float dl = type == 2 ? 1e7 : length(uLightPos[k] - p) - uRtEps;
                vis = rtOccluded(p, Ld, dl) ? 0.0 : 1.0;
            }
            lamps += c * vis * hg(dot(rd, Ld), 0.3);
        }
        // (the air glows near the eye only: fading out over the second half of the reach)
        float nearAir = 1.0 - smoothstep(0.5 * uMaxDist, uMaxDist, t);
        acc += trans * nearAir * (L * uDensity + lamps * uLampDensity) * stepLen;
        trans *= exp(-uDensity * stepLen);
    }
    // what is far (and the sky) takes none: added to everything past the reach, the same glow turned far trees grey
    acc *= 1.0 - smoothstep(0.5 * uMaxDist, uMaxDist, z >= 1.0 ? 1e9 : length(w.xyz - uEye));
    fragColor = vec4(acc, 1.0);
}
)";

const char* kOverlayFS = R"(
in vec2 vUv;
uniform sampler2D uImage;
out vec4 fragColor;
void main() { fragColor = texture(uImage, vec2(vUv.x, 1.0 - vUv.y)); }   // (its rows from the top)
)";

const char* kViewPosGlsl = R"(
uniform sampler2D uDepth;
uniform mat4 uInvProj;
vec3 viewPos(vec2 uv) {
    float d = texture(uDepth, uv).r;
    vec4 p = uInvProj * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}
)";

// Screen-space ambient occlusion (Spatia's): 16 points in the half sphere over each pixel's surface, turned by a 4x4
// tile of turns (the blur, 4x4 too, averages every one of them, no pattern left over), a margin that grows with the
// distance (what the depth tells apart grows with it: a fixed one finds the ground hidden by itself far off, in
// stripes), and none past uFar (0: no end). Works for either projection.
const char* kAoMain = R"(
in vec2 vUv;
uniform mat4 uProj;
uniform float uRadius;
uniform vec2 uTexel;
uniform float uFar;
out vec4 fragColor;
float turn(vec2 px) {
    ivec2 q = ivec2(mod(px, 4.0));
    int b = (q.x & 1) * 2 + (q.y & 1) + ((q.x >> 1) & 1) * 8 + ((q.y >> 1) & 1) * 4;
    return (float(b ^ ((b >> 2) & 1)) + 0.5) / 16.0;
}
void main() {
    if (texture(uDepth, vUv).r >= 1.0) { fragColor = vec4(1.0); return; }   // (the sky)
    vec3 P = viewPos(vUv);
    // its facing, from the neighbours on whichever side goes on with this surface
    vec3 px = viewPos(vUv + vec2(uTexel.x, 0.0)) - P, nx = P - viewPos(vUv - vec2(uTexel.x, 0.0));
    vec3 py = viewPos(vUv + vec2(0.0, uTexel.y)) - P, ny = P - viewPos(vUv - vec2(0.0, uTexel.y));
    vec3 N = normalize(cross(abs(px.z) < abs(nx.z) ? px : nx, abs(py.z) < abs(ny.z) ? py : ny));
    vec3 toEye = uProj[3][3] < 0.5 ? -P : vec3(0.0, 0.0, 1.0);
    if (dot(N, toEye) < 0.0) N = -N;
    float a = turn(gl_FragCoord.xy) * 6.2831853;
    float bias = uRadius * 0.03 + 0.004 * abs(P.z);
    vec3 rv = vec3(cos(a), sin(a), 0.0);
    if (abs(dot(rv, N)) > 0.99) rv = vec3(0.0, cos(a), sin(a));
    vec3 T = normalize(rv - N * dot(rv, N)), B = cross(N, T);
    float occ = 0.0;
    for (int i = 0; i < 16; ++i) {
        float s = (float(i) + 0.5) / 16.0;
        float phi = float(i) * 2.3999632, ct = sqrt(1.0 - s * 0.9), st = sqrt(1.0 - ct * ct);
        vec3 k = vec3(cos(phi) * st, sin(phi) * st, ct) * mix(0.15, 1.0, s * s);
        vec3 S = P + (T * k.x + B * k.y + N * k.z) * uRadius;
        vec4 c = uProj * vec4(S, 1.0);
        vec2 uv = c.xy / c.w * 0.5 + 0.5;
        if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) continue;
        if (texture(uDepth, uv).r >= 1.0) continue;
        float sceneZ = viewPos(uv).z;
        float range = smoothstep(0.0, 1.0, uRadius / max(abs(P.z - sceneZ), 1e-6));
        occ += (sceneZ >= S.z + bias ? 1.0 : 0.0) * range;
    }
    float ao = 1.0 - occ / 16.0;
    if (uFar > 0.0) ao = mix(ao, 1.0, smoothstep(uFar * 0.5, uFar, abs(P.z)));
    fragColor = vec4(vec3(ao), 1.0);
}
)";

const char* kAoBlendMain = R"(
in vec2 vUv;
uniform sampler2D uAo;
uniform vec2 uTexel;
uniform float uStrength;
out vec4 fragColor;
void main() {
    if (texture(uDepth, vUv).r >= 1.0) { fragColor = vec4(1.0); return; }
    float z0 = viewPos(vUv).z;
    float sum = 0.0, wsum = 0.0;
    for (int y = -2; y <= 1; ++y)
        for (int x = -2; x <= 1; ++x) {   // (blurred, but not across a step in the depth)
            vec2 uv = vUv + (vec2(x, y) + 0.5) * uTexel;
            float dz = abs(viewPos(uv).z - z0) / max(abs(z0), 1e-3);
            float w = 1.0 / (1.0 + dz * 200.0);
            sum += texture(uAo, uv).r * w;
            wsum += w;
        }
    float ao = sum / max(wsum, 1e-6);
    fragColor = vec4(vec3(mix(1.0, ao, uStrength)), 1.0);
}
)";

constexpr int kFaceStride = 22;   // floats a face vertex (position, normal, uv front, uv back, colour front, back, surface)
constexpr int kMaskStride = kFaceStride + 14;   // and a mask layer's: its place on the mask, its channels, its index run
static_assert(kMaskTile == 64 && kMaskPageSize == 2112, "the shaders' mask constants");
constexpr int kRtWidth = 4096;    // texels a row of the ray tracing data
constexpr int kEdgeStride = 14;   // floats an edge kept on the GPU (its ends, its faces' normals, its kind, its id)
constexpr int kSelectedWidth = 4096;   // texels a row of the selected edges' (the shader's)

std::vector<gpu::VertexAttr> faceAttrs(bool mask, bool bake) {
    std::vector<gpu::VertexAttr> a = {{"aPos", 3, 0},   {"aNormal", 3, 12}, {"aUvF", 2, 24}, {"aUvB", 2, 32},
                                      {"aColF", 4, 40}, {"aColB", 4, 56},   {"aSurf", 4, 72}};
    if (bake) a.push_back({"aAtlas", 2, 88});
    if (mask) {
        a.push_back({"aMaskUv", 2, 88});
        a.push_back({"aMaskSel", 4, 96});
        a.push_back({"aMaskBelow", 4, 112});
        a.push_back({"aMaskRegion", 4, 128});
    }
    return a;
}

// a matrix's uniform (column major)
void setMat(gpu::Device& d, const char* name, const Mat4& m) {
    float f[16];
    m.toFloat(f);
    d.uniformMat4(name, f);
}
// the normal matrix of a model transform (the inverse's transpose of its linear part)
void setNormalMatrix(gpu::Device& d, const Mat4& model) {
    const Mat4 inv = model.inverted();
    float n[9];
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) n[c * 3 + r] = (float)inv.at(c, r);
    d.uniform("uNrm", n, 9);
}
void setColor(gpu::Device& d, const char* name, const Color& c) { d.uniform4(name, c.r, c.g, c.b, c.a); }
void setVec3(gpu::Device& d, const char* name, const Vec3& v) { d.uniform3(name, (float)v.x, (float)v.y, (float)v.z); }

// a line's quad: which end, which side of it
const float kLineCorners[6][2] = {{0, 1}, {0, -1}, {1, 1}, {1, 1}, {0, -1}, {1, -1}};

const gpu::Sampler kClampLinear{gpu::Filter::Linear, gpu::Wrap::Clamp, 1, false};
const gpu::Sampler kClampNearest{gpu::Filter::Nearest, gpu::Wrap::Clamp, 1, false};
const gpu::Sampler kShadowCompare{gpu::Filter::Linear, gpu::Wrap::Clamp, 1, true};
const gpu::Sampler kMaterialSampler{gpu::Filter::Mipmap, gpu::Wrap::Repeat, 8, false};

} // namespace

Color SceneRenderer::axisColor(int axis) {
    switch (axis) {
    case 0: return Color::rgb8(230, 0, 0);
    case 1: return Color::rgb8(0, 170, 0);
    default: return Color::rgb8(0, 0, 230);
    }
}

SceneRenderer::SceneRenderer(gpu::Device& device, Decode decode) : dev_(device), decode_(std::move(decode)) {}

SceneRenderer::~SceneRenderer() { cleanup(); }

SceneRenderer::State::Key SceneRenderer::State::key() const {
    return {int(blend), depthTest, depthWrite, bias, int(compare), int(cull), int(color), int(depth), colorWrite, samples};
}

gpu::Pipeline SceneRenderer::pipeline(Program& p, const State& s, std::string* error) {
    const auto key = s.key();
    auto it = p.pipes.find(key);
    if (it != p.pipes.end()) {
        if (!it->second && error) *error = "does not build";
        return it->second;
    }
    gpu::PipelineDesc d;
    d.vertex = p.vertex;
    d.fragment = p.fragment;
    switch (p.layout) {
    case Layout::Face: d.attrs = faceAttrs(false, false), d.stride = kFaceStride * 4; break;
    case Layout::Mask: d.attrs = faceAttrs(true, false), d.stride = kMaskStride * 4; break;
    case Layout::Bake: d.attrs = faceAttrs(false, true), d.stride = kBakeStride * 4; break;
    case Layout::Line: d.attrs = {{"aP0", 3, 0}, {"aP1", 3, 12}, {"aCol", 4, 24}, {"aCorner", 2, 40}}, d.stride = 12 * 4; break;
    case Layout::Edge:
        d.attrs = {{"aCorner", 2, 0}, {"aP0", 3, 0, true}, {"aP1", 3, 12, true}, {"aN0", 3, 24, true}, {"aN1", 3, 36, true}, {"aKind", 2, 48, true}};
        d.stride = 2 * 4, d.instanceStride = kEdgeStride * 4;
        break;
    case Layout::Flat: d.attrs = {{"aPos", 3, 0}}, d.stride = 3 * 4; break;
    case Layout::Screen: d.attrs = {{"aPos", 2, 0}}, d.stride = 2 * 4; break;
    case Layout::Position: d.attrs = {{"aPos", 3, 0}}, d.stride = kFaceStride * 4; break;
    }
    d.cull = s.cull;
    d.depthTest = s.depthTest;
    d.depthCompare = s.compare;
    d.depthWrite = s.depthWrite;
    d.depthBias = s.bias;
    d.blend = s.blend;
    d.colorWrite = s.colorWrite;
    d.color = s.color;
    d.depth = s.depth;
    d.samples = s.samples;
    std::string err;
    gpu::Pipeline h = dev_.createPipeline(d, err);
    if (!h && error) *error = err;
    p.pipes.emplace(key, h);
    return h;
}

bool SceneRenderer::use(gpu::Pipeline p) {
    dev_.bind(p);
    uint64_t& stamp = pipeFrame_[p.id];
    if (stamp == frame_) return false;
    stamp = frame_;
    return true;
}

void SceneRenderer::freeProgram(Program& p) {
    for (auto& [k, h] : p.pipes)
        if (h) {
            pipeFrame_.erase(h.id);
            dev_.destroy(h);
        }
    p.pipes.clear();
}

bool SceneRenderer::initialize(std::string* log) {
    auto def = [](const char* name) { return std::string("#define ") + name + " 1\n"; };
    hwRays_ = dev_.rayQueries() && !std::getenv("ANIMUS_SOFTWARE_RAYS");   // (the GPU's own ray tracing, where it has it)
    face_ = {kFaceVS, faceFragmentSource(hwRays_), Layout::Face, {}};
    faceMask_ = {def("AN_MASK") + kFaceVS, faceFragmentSource(hwRays_), Layout::Mask, {}};
    line_ = {kLineVS, kLineFS, Layout::Line, {}};
    edge_ = {def("AN_EDGES") + kLineVS, kLineFS, Layout::Edge, {}};
    sky_ = {kScreenVS, std::string(shading::glslEnvironment()) + shadowGlsl(hwRays_) + shading::glslSky() + kSkyMain, Layout::Screen, {}};
    flat_ = {kFlatVS, kFlatFS, Layout::Flat, {}};
    depth_ = {kFlatVS, kDepthFS, Layout::Position, {}};
    cardDepth_ = {kFaceVS, std::string(shading::glslBlades()) + kCardDepthMain, Layout::Face, {}};
    ao_ = {kScreenVS, std::string(kViewPosGlsl) + kAoMain, Layout::Screen, {}};
    aoBlend_ = {kScreenVS, std::string(kViewPosGlsl) + kAoBlendMain, Layout::Screen, {}};
    volume_ = {kScreenVS,
               std::string(shading::glslEnvironment()) + shadowGlsl(hwRays_) + shading::glslLights() + kLightShadowsGlsl + kVolumeMain,
               Layout::Screen, {}};
    overlay_ = {kScreenVS, kOverlayFS, Layout::Screen, {}};
    probeSky_ = {kScreenVS, std::string(shading::glslEnvironment()) + shadowGlsl(hwRays_) + shading::glslSky() + kOctGlsl + kProbeSkyMain,
                 Layout::Screen, {}};
    probePack_ = {kScreenVS, std::string(kOctGlsl) + kProbePackMain, Layout::Screen, {}};
    probeFilter_ = {kScreenVS, std::string(kOctGlsl) + kProbeFilterMain, Layout::Screen, {}};
    giTrace_ = {kScreenVS,
                std::string(shading::glslEnvironment()) + shadowGlsl(hwRays_) + shading::glslLights() + shading::glslSky() +
                    shading::glslProbes() + shading::glslGi() + kGiRayGlsl + kGiTraceMain,
                Layout::Screen, {}};
    giBlend_ = {kScreenVS, std::string(kOctGlsl) + kGiRayGlsl + kGiBlendMain, Layout::Screen, {}};
    // each built once now, so that a shader that does not build is told at once
    bool ok = true;
    auto check = [&](Program& p, const State& s, const char* what) {
        std::string err;
        if (!pipeline(p, s, &err)) {
            ok = false;
            if (log) *log += std::string(what) + ": " + err + "\n";
        }
    };
    State faces;
    faces.bias = true;
    check(face_, faces, "faces");
    check(faceMask_, faces, "painted layers");
    State over;
    check(line_, over, "lines");
    check(edge_, over, "edges");
    check(flat_, over, "overlays");
    State screen;
    screen.depthTest = screen.depthWrite = false;
    check(sky_, screen, "sky");
    State depthOnly;
    depthOnly.color = Format::None;
    check(depth_, depthOnly, "depth");
    State cardShadow = depthOnly;
    cardShadow.bias = true;
    check(cardDepth_, cardShadow, "grass shadows");
    State aoState = screen;
    aoState.color = Format::R8, aoState.depth = Format::None;
    check(ao_, aoState, "ambient occlusion");
    if (!surfaceProgram(Material(), Layout::Face) || !pipeline(*surfaceProgram(Material(), Layout::Face), faces)) {
        ok = false;
        if (log) *log += "materials: " + surfaceLogs_[""] + "\n";
    }
    if (!ok) return false;

    const float tri[6] = {-1, -1, 3, -1, -1, 3};
    screenTri_ = dev_.createBuffer(tri, sizeof(tri));
    edgeCorners_ = dev_.createBuffer(kLineCorners, sizeof(kLineCorners));
    gpu::TextureDesc sd;
    sd.width = sd.height = shadowSize_;
    sd.format = Format::Depth32F;
    sd.target = true;
    shadowTex_ = dev_.createTexture(sd);
    shadowMade_ = shadowSize_, shadowKey_ = 0;
    const float zero[4] = {0, 0, 0, 0};
    gpu::TextureDesc rd;
    rd.format = Format::RGBA32F;
    for (gpu::Texture& t : rtTex_) t = dev_.createTexture(rd, zero);
    gpu::TextureDesc nd;   // (bound as the probes while there are none)
    nd.layers = 1;
    nd.format = Format::RGBA16F;
    probeNone_ = dev_.createTexture(nd, zero);
    nd.layers = 0;
    giNone_ = dev_.createTexture(nd, zero);
    clock_ = std::chrono::steady_clock::now();
    initialized_ = shadowTex_ && screenTri_;
    if (!initialized_ && log) *log += "the shadow map could not be made\n";
    return initialized_;
}

void SceneRenderer::cleanup() {
    if (!initialized_ && face_.pipes.empty()) return;
    for (auto& [id, t] : textures_) dev_.destroy(t.tex);
    textures_.clear();
    freeMesh(top_);
    for (auto& [d, g] : defs_) freeMesh(g);
    defs_.clear();
    for (Program* p : {&face_, &faceMask_, &line_, &edge_, &sky_, &flat_, &depth_, &ao_, &aoBlend_, &volume_, &overlay_, &probeSky_,
                       &probePack_, &probeFilter_, &giTrace_, &giBlend_})
        freeProgram(*p);
    freeProbes();
    freeGi();
    for (auto& [k, m] : hwMeshes_)
        if (m.accel) dev_.destroy(m.accel);
    hwMeshes_.clear();
    if (hwScene_) dev_.destroy(hwScene_);
    if (hwTris_) dev_.destroy(hwTris_);
    hwScene_ = {}, hwTris_ = {}, hwSceneKey_ = 0, hwCount_ = 0;
    if (giNone_) dev_.destroy(giNone_);
    giNone_ = {};
    if (probeNone_) dev_.destroy(probeNone_);
    probeNone_ = {};
    if (overlayTex_) dev_.destroy(overlayTex_);
    overlayTex_ = {};
    for (auto& [k, p] : surfaceProgs_) freeProgram(*p);
    for (auto& [k, p] : displaceDepthProgs_) freeProgram(*p);
    surfaceProgs_.clear();
    displaceDepthProgs_.clear();
    surfaceLogs_.clear();
    surfaceProps_.clear();
    for (gpu::Buffer& b : streams_) dev_.destroy(b);
    streams_.clear();
    if (screenTri_) dev_.destroy(screenTri_);
    screenTri_ = {};
    if (edgeCorners_) dev_.destroy(edgeCorners_);
    edgeCorners_ = {};
    if (selectedEdges_) dev_.destroy(selectedEdges_);
    selectedEdges_ = {}, selectedKey_ = 0, selectedRows_ = 0;
    if (selFaces_) dev_.destroy(selFaces_);
    selFaces_ = {}, selFacesKey_ = 0, selFacesCount_ = 0;
    for (gpu::Texture& t : rtTex_)
        if (t) dev_.destroy(t), t = {};
    rtUploadedRev_ = 0;
    rayScene_ = RayScene();
    if (shadowTex_) dev_.destroy(shadowTex_);
    if (nearTex_) dev_.destroy(nearTex_);
    shadowTex_ = nearTex_ = {};
    freeAoTargets();
    freeMultisample();
    heights_.clear();
    frameDoc_ = nullptr;
    initialized_ = false;
}

gpu::Texture SceneRenderer::textureFor(Id mat, int slot) const {
    auto it = textures_.find({mat, slot});
    return it == textures_.end() ? gpu::Texture{} : it->second.tex;
}

void SceneRenderer::syncTextures(const Document& doc) {
    const auto& mats = doc.state.materials;
    auto texOf = [&](Id m, int slot) -> const Texture& { return slot < 0 ? mats[m].texture : mats[m].maps[slot].tex; };
    for (auto it = textures_.begin(); it != textures_.end();) {   // those of removed or changed materials
        const auto [m, slot] = it->first;
        const bool keep = m < (Id)mats.size() && texOf(m, slot).valid() && texOf(m, slot).revision == it->second.revision;
        if (!keep) {
            dev_.destroy(it->second.tex);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
    std::vector<uint8_t> rgba;
    for (Id m = 0; m < (Id)mats.size(); ++m)
        for (int slot = -1; slot < MapSlotCount; ++slot) {
            const Texture& tex = texOf(m, slot);
            if (!tex.valid() || textures_.count({m, slot}) || !decode_) continue;
            int w = 0, h = 0;
            if (!decode_(tex, 4096, rgba, w, h) || w <= 0 || h <= 0 || rgba.size() < size_t(w) * size_t(h) * 4) continue;
            if (slot < 0) bleedTransparent(rgba, w, h);   // (before its mipmaps: far leaves stay their colour)
            gpu::TextureDesc d;
            d.width = w, d.height = h;
            d.mipmaps = true;
            GpuTex t;
            t.revision = tex.revision;
            t.tex = dev_.createTexture(d, rgba.data());
            if (t.tex) textures_[{m, slot}] = t;
        }
}

void SceneRenderer::setShadowMapSize(int whole, int nearEye) {
    shadowSize_ = std::clamp(whole, 512, 8192), nearSize_ = std::clamp(nearEye, 512, 8192);
}

uint64_t SceneRenderer::castersKey(const Casters& casters, const Mat4& vp) {
    uint64_t h = 1469598103934665603ull;   // (FNV-1a over what the map shows)
    auto mix = [&](const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    mix(vp.m, sizeof(vp.m));
    for (const auto& [g, xf] : casters) {
        mix(&g, sizeof(g));
        mix(&g->geomRevision, sizeof(g->geomRevision));   // (paint casts no other shadow)
        mix(&g->matRevision, sizeof(g->matRevision));   // (a material made see-through casts no more)
        mix(xf.m, sizeof(xf.m));
    }
    return h ? h : 1;
}

void SceneRenderer::invalidate() {
    shadowKey_ = nearKey_ = boundsKey_ = 0;
    skyKey_ = sceneKey_ = 0;   // (the probes taken again)
    probes_ = {}, probeBusy_ = -1;   // (and placed again: another level's ground, its water, are not this one's)
    probeWet_.clear();
    top_.revision = top_.geomRevision = 0;
    for (auto& [d, g] : defs_) g.revision = g.geomRevision = 0;
    builtMatRevision_ = 0;
}

SceneRenderer::Program* SceneRenderer::surfaceProgram(const Material& m, Layout layout) {
    const std::string src = m.customShader() ? m.shader : std::string();
    auto key = std::make_pair(src, int(layout));
    auto it = surfaceProgs_.find(key);
    if (it == surfaceProgs_.end()) {
        auto p = std::make_unique<Program>();
        const bool displaces = !src.empty() && shaderDisplaces(src);
        std::string defs = layout == Layout::Mask ? "#define AN_MASK 1\n" : layout == Layout::Bake ? "#define AN_BAKE 1\n" : "";
        p->vertex = defs + (displaces ? displaceVertexSource(src) : std::string(kFaceVS));
        p->fragment = pbrFragmentSource(src, hwRays_);
        p->layout = layout;
        it = surfaceProgs_.emplace(key, std::move(p)).first;
    }
    // A shader that does not build falls back to the standard look.
    if (!src.empty() && surfaceLogs_.count(src) && !surfaceLogs_[src].empty()) return surfaceProgram(Material(), layout);
    return it->second.get();
}

bool SceneRenderer::compileSurfaceShader(const std::string& source, std::string* log) {
    if (!initialized_) {
        if (log) *log = "The renderer is not ready.";
        return false;
    }
    auto cached = surfaceLogs_.find(source);
    if (cached == surfaceLogs_.end()) {
        Material m;
        m.shader = source;
        m.shaderOn = true;
        std::string err;
        bool ok = true;
        if (m.customShader()) {
            surfaceLogs_[source] = "";   // (looked up as building while it is tried)
            Program* p = surfaceProgram(m, Layout::Face);
            State s;
            s.bias = true;
            ok = p && pipeline(*p, s, &err);
        }
        cached = surfaceLogs_.insert_or_assign(source, ok ? std::string() : (err.empty() ? std::string("does not build") : err)).first;
    }
    if (log) *log = cached->second;
    return cached->second.empty();
}

SceneRenderer::Program* SceneRenderer::displaceDepthProgram(const Material& m) {
    if (!m.customShader() || !shaderDisplaces(m.shader) || !compileSurfaceShader(m.shader)) return nullptr;
    auto it = displaceDepthProgs_.find(m.shader);
    if (it == displaceDepthProgs_.end()) {
        auto p = std::make_unique<Program>();
        p->vertex = displaceVertexSource(m.shader);
        p->fragment = kDepthFS;
        p->layout = Layout::Face;
        it = displaceDepthProgs_.emplace(m.shader, std::move(p)).first;
    }
    return it->second.get();
}

void SceneRenderer::drawBatch(const Batch& b, const Geometry& at) {
    dev_.vertices(at.vertices);
    if (at.indices) {
        dev_.indices(at.indices);
        dev_.drawIndexed(b.first, b.count);
    } else {
        dev_.draw(b.first, b.count);
    }
}

void SceneRenderer::drawBatchDepth(const Batch& b, const Geometry& at, const Mat4& vp, const Mat4& xf, gpu::Cull cull) {
    // (a shader that moves the surface casts its shadow moved too, when shaders show)
    const Material* m = frameDoc_ && frameDoc_->style.showShaders() && b.advFront ? frameDoc_->material(b.matFront) : nullptr;
    Program* dp = m ? displaceDepthProgram(*m) : nullptr;
    State s;
    s.color = Format::None, s.depth = Format::Depth32F;
    s.bias = true;
    gpu::Pipeline p = dp ? pipeline(*dp, s) : gpu::Pipeline{};
    if (!p) {
        p = pipeline(depth_, s);
        if (!p) return;
        use(p);
        setMat(dev_, "uMVP", vp * xf);
    } else {
        use(p);
        setMat(dev_, "uModel", xf);
        setMat(dev_, "uViewProj", vp);
        setNormalMatrix(dev_, xf);
        setShaderProps(*m, b.matFront, true);
    }
    dev_.cull(cull);
    if (xf.det3() < 0) dev_.frontFace(true);
    dev_.depthBias(depthBias_[0], depthBias_[1]);
    drawBatch(b, at);
}

const HeightImage* SceneRenderer::heightImage(const Document& doc, Id mat) {
    const Material* m = doc.material(mat);
    if (!m || !m->hasMap(MapHeight) || !decode_) return nullptr;
    const Texture& t = m->maps[MapHeight].tex;
    auto& slot = heights_[mat];
    if (slot.second && slot.first == t.revision) return slot.second.get();
    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    if (!decode_(t, 1024, rgba, w, h) || w <= 0 || h <= 0 || rgba.size() < size_t(w) * size_t(h) * 4) return nullptr;
    auto hi = std::make_shared<HeightImage>();
    hi->w = w;
    hi->h = h;
    hi->v.resize(size_t(w) * h);
    for (size_t i = 0; i < hi->v.size(); ++i) {   // (grey as Qt makes it; rows from the bottom, as the GPU has them)
        const uint8_t* p = rgba.data() + i * 4;
        hi->v[i] = float((p[0] * 11 + p[1] * 16 + p[2] * 5) / 32) / 255.0f;
    }
    slot = {t.revision, hi};
    return hi.get();
}

void SceneRenderer::freeMesh(MeshGpu& g) {
    for (MeshChunk& c : g.chunks) {
        if (c.vbo) dev_.destroy(c.vbo);
        if (c.ibo) dev_.destroy(c.ibo);
        if (c.maskVbo) dev_.destroy(c.maskVbo);
    }
    if (g.edges) dev_.destroy(g.edges);
    freeMaskPages(g);
    g = MeshGpu();
}

void SceneRenderer::freeMaskPages(MeshGpu& g) {
    for (MeshGpu::MaskPage& p : g.maskPages) {
        if (p.cover) dev_.destroy(p.cover);
        if (p.color) dev_.destroy(p.color);
    }
    g.maskPages.clear();
    g.maskSlots.clear();
    for (int k = 0; k < 2; ++k) g.maskFilling[k] = -1, g.maskFilled[k] = 0, g.maskFreeCells[k].clear();
    if (g.maskIndex) dev_.destroy(g.maskIndex);
    g.maskIndex = {};
    g.maskIndexRows = 0;
    g.maskIndexData.clear();
    g.maskRegions.clear();
    g.maskFree.clear();
    g.maskIndexDirtyFrom = g.maskIndexDirtyTo = -1;
}

// A run of the index for a face's tiles on a page (cleared): one given back that fits, else past the end.
SceneRenderer::MeshGpu::MaskRegion SceneRenderer::maskRegion(MeshGpu& g, Id f, int size) {
    MeshGpu::MaskRegion r;
    r.size = size;
    // (the smallest free run it fits in: a face painted again mostly takes back the one it gave up)
    auto fit = g.maskFree.lower_bound(size);
    if (fit != g.maskFree.end()) {
        const int base = fit->second, left = fit->first - size;
        g.maskFree.erase(fit);
        r.base = base;
        if (left > 0) g.maskFree.emplace(left, base + size);
    } else {
        r.base = (int)(g.maskIndexData.size() / 4);
        g.maskIndexData.resize(g.maskIndexData.size() + size_t(size) * 4);
    }
    std::fill(g.maskIndexData.begin() + size_t(r.base) * 4, g.maskIndexData.begin() + size_t(r.base + size) * 4, 0);
    const int from = r.base / kMaskIndexWidth, to = (r.base + size - 1) / kMaskIndexWidth;
    g.maskIndexDirtyFrom = g.maskIndexDirtyFrom < 0 ? from : std::min(g.maskIndexDirtyFrom, from);
    g.maskIndexDirtyTo = std::max(g.maskIndexDirtyTo, to);
    g.maskRegions[f].push_back(r);
    return r;
}

void SceneRenderer::freeMaskRegions(MeshGpu& g, Id f) {
    auto it = g.maskRegions.find(f);
    if (it == g.maskRegions.end()) return;
    for (const MeshGpu::MaskRegion& r : it->second) g.maskFree.emplace(r.size, r.base);
    g.maskRegions.erase(it);
}

void SceneRenderer::sendMaskIndex(MeshGpu& g) {
    if (g.maskIndexDirtyFrom < 0) return;
    const int rows = (int)((g.maskIndexData.size() / 4 + kMaskIndexWidth - 1) / kMaskIndexWidth);
    g.maskIndexData.resize(size_t(rows) * kMaskIndexWidth * 4);   // (whole rows)
    if (!g.maskIndex || rows > g.maskIndexRows) {   // (made again, larger, with all of it)
        if (g.maskIndex) dev_.destroy(g.maskIndex);
        g.maskIndexRows = std::max(rows, std::max(1, g.maskIndexRows * 2));
        std::vector<uint8_t> all(size_t(g.maskIndexRows) * kMaskIndexWidth * 4, 0);
        std::copy(g.maskIndexData.begin(), g.maskIndexData.end(), all.begin());
        gpu::TextureDesc d;
        d.width = kMaskIndexWidth, d.height = g.maskIndexRows;
        g.maskIndex = dev_.createTexture(d, all.data());
    } else {
        const int from = g.maskIndexDirtyFrom, to = std::min(g.maskIndexDirtyTo, rows - 1);
        if (to >= from)
            dev_.updateTexture(g.maskIndex, g.maskIndexData.data() + size_t(from) * kMaskIndexWidth * 4, 0, 0, from, kMaskIndexWidth, to - from + 1);
    }
    g.maskIndexDirtyFrom = g.maskIndexDirtyTo = -1;
}

void SceneRenderer::freeMaskSlots(MeshGpu& g, Id f, const FaceMask* keep) {
    for (auto it = g.maskSlots.lower_bound({f, INT_MIN, INT_MIN}); it != g.maskSlots.end() && std::get<0>(it->first) == f;) {
        const auto& [ff, x, y] = it->first;
        if (keep && keep->tiles.count({x, y})) {
            ++it;
            continue;
        }
        g.maskFreeCells[it->second.slot >= 0 ? 1 : 0].push_back({it->second.page, it->second.at});
        it = g.maskSlots.erase(it);
    }
}

std::pair<int, int> SceneRenderer::maskSlot(MeshGpu& g, Id f, const FaceMask& mask, const MaskTileKey& key, int slotK) {
    // what it shows: its tile and the edges of its neighbours, and the slot its page holds
    uint64_t want = 1469598103934665603ull;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            auto it = mask.tiles.find({key.first + dx, key.second + dy});
            want = (want ^ (it == mask.tiles.end() ? 0 : it->second->revision)) * 1099511628211ull;
        }
    want = (want ^ uint64_t(slotK + 2)) * 1099511628211ull;
    const int kind = slotK >= 0 ? 1 : 0;
    auto [it, fresh] = g.maskSlots.try_emplace({f, key.first, key.second});
    MeshGpu::MaskSlot& slot = it->second;
    if (!fresh && slot.key == want) return {slot.page, slot.at};
    if (!fresh && (slot.slot >= 0) != (kind == 1)) {   // (its face's paint changed kind: its cell given back)
        g.maskFreeCells[slot.slot >= 0 ? 1 : 0].push_back({slot.page, slot.at});
        fresh = true;
    }
    if (fresh) {
        constexpr int perPage = kMaskPageCells * kMaskPageCells;
        if (!g.maskFreeCells[kind].empty()) {
            std::tie(slot.page, slot.at) = g.maskFreeCells[kind].back();
            g.maskFreeCells[kind].pop_back();
        } else {
            if (g.maskFilling[kind] < 0 || g.maskFilled[kind] == perPage) {
                gpu::TextureDesc d;   // (no mipmaps: they would blur tiles into their neighbours on the page)
                d.width = d.height = kMaskPageSize;
                d.format = kind ? gpu::Format::R8 : gpu::Format::RGBA8;
                MeshGpu::MaskPage pg;
                pg.cover = dev_.createTexture(d);
                pg.one = kind == 1;
                g.maskFilling[kind] = (int)g.maskPages.size(), g.maskFilled[kind] = 0;
                g.maskPages.push_back(pg);
            }
            slot.page = g.maskFilling[kind], slot.at = g.maskFilled[kind]++;
        }
    }
    slot.key = want, slot.slot = slotK;
    MeshGpu::MaskPage& pg = g.maskPages[slot.page];
    // (a page's colour only once a colour is painted on a tile there, or round it: most paint is materials only)
    bool colour = false;
    for (int dy = -1; dy <= 1 && !colour; ++dy)
        for (int dx = -1; dx <= 1 && !colour; ++dx) {
            auto t = mask.tiles.find({key.first + dx, key.second + dy});
            colour = t != mask.tiles.end() && (t->second->has & kMaskHasColour);
        }
    if (colour && !pg.color) {
        gpu::TextureDesc d;
        d.width = d.height = kMaskPageSize;
        std::vector<uint8_t> clear(size_t(kMaskPageSize) * kMaskPageSize * 4, 0);
        pg.color = dev_.createTexture(d, clear.data());
    }
    std::vector<uint8_t> px(size_t(kMaskCell) * kMaskCell * 4);
    const int x = (slot.at % kMaskPageCells) * kMaskCell, y = (slot.at / kMaskPageCells) * kMaskCell;
    maskCell(mask, key, false, slotK, px.data());
    dev_.updateTexture(pg.cover, px.data(), 0, x, y, kMaskCell, kMaskCell);
    if (pg.color) {   // (cleared where it has none: the cell may have been another tile's)
        maskCell(mask, key, true, -1, px.data());
        dev_.updateTexture(pg.color, px.data(), 0, x, y, kMaskCell, kMaskCell);
    }
    return {slot.page, slot.at};
}

namespace {
// The box of the local changes that took the mesh from revision `from` to the one it has; false if it was changed
// otherwise too (it is built again whole). masksOnly: all of them changed only faces' masks.
bool localChangeSince(const Mesh& m, uint64_t from, std::pair<Vec3, Vec3>& box, bool& masksOnly) {
    const auto& log = m.localChanges();
    bool any = false;
    masksOnly = true;
    for (size_t guard = 0; from != m.revision && guard <= log.size(); ++guard) {
        auto it = std::find_if(log.rbegin(), log.rend(), [&](const Mesh::LocalChange& c) { return c.from == from; });
        if (it == log.rend()) return false;
        if (!any) box = {it->mn, it->mx};
        for (int k = 0; k < 3; ++k) {
            box.first[k] = std::min(box.first[k], it->mn[k]);
            box.second[k] = std::max(box.second[k], it->mx[k]);
        }
        any = true;
        masksOnly = masksOnly && it->masksOnly;
        from = it->to;
    }
    return from == m.revision && any;
}

// the heat map's colour of a weight (0..1): blue, cyan, green, yellow, red
Color heatColor(float w) {
    static const float stops[5][3] = {{0.10f, 0.14f, 0.55f}, {0.10f, 0.60f, 0.95f}, {0.20f, 0.82f, 0.28f}, {0.98f, 0.86f, 0.12f}, {0.92f, 0.14f, 0.10f}};
    w = std::clamp(w, 0.0f, 1.0f) * 4;
    const int i = std::min(3, int(w));
    const float t = w - float(i);
    Color c;
    c.r = stops[i][0] + (stops[i + 1][0] - stops[i][0]) * t;
    c.g = stops[i][1] + (stops[i + 1][1] - stops[i][1]) * t;
    c.b = stops[i][2] + (stops[i + 1][2] - stops[i][2]) * t;
    c.a = 1;
    return c;
}
} // namespace

// A picture's see-through pixels take the colour of the nearest opaque ones (through a pyramid of halvings: each
// level the opaque pixels' average below it), so that its mipmaps, which average neighbours, never mix the colour a
// cut-out's empty pixels happen to hold (often white or grey) into what shows: a far tree's needles went grey.
void bleedTransparent(std::vector<uint8_t>& rgba, int w, int h) {
    constexpr uint8_t kSeen = 8;   // (alpha below it: not seen)
    bool any = false;
    for (size_t i = 0; i < size_t(w) * size_t(h) && !any; ++i) any = rgba[i * 4 + 3] < kSeen;
    if (!any) return;
    struct Level { int w, h; std::vector<float> c; };   // (r, g, b, weight)
    std::vector<Level> lv;
    lv.push_back({w, h, std::vector<float>(size_t(w) * size_t(h) * 4)});
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i)
        if (rgba[i * 4 + 3] >= kSeen) {
            const float a = rgba[i * 4 + 3] / 255.0f;
            for (int k = 0; k < 3; ++k) lv[0].c[i * 4 + k] = rgba[i * 4 + k] * a;
            lv[0].c[i * 4 + 3] = a;
        }
    while (lv.back().w > 1 || lv.back().h > 1) {
        const Level& f = lv.back();
        Level n{std::max(1, (f.w + 1) / 2), std::max(1, (f.h + 1) / 2), {}};
        n.c.assign(size_t(n.w) * size_t(n.h) * 4, 0.0f);
        for (int y = 0; y < f.h; ++y)
            for (int x = 0; x < f.w; ++x)
                for (int k = 0; k < 4; ++k) n.c[(size_t(y / 2) * n.w + x / 2) * 4 + k] += f.c[(size_t(y) * f.w + x) * 4 + k];
        lv.push_back(std::move(n));
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* px = &rgba[(size_t(y) * w + x) * 4];
            if (px[3] >= kSeen) continue;
            for (size_t L = 1; L < lv.size(); ++L) {   // (the finest level with something opaque under it)
                const Level& l = lv[L];
                const float* c = &l.c[(size_t(std::min(y >> L, l.h - 1)) * l.w + std::min(x >> L, l.w - 1)) * 4];
                if (c[3] <= 0) continue;
                for (int k = 0; k < 3; ++k) px[k] = uint8_t(std::clamp(c[k] / c[3], 0.0f, 255.0f) + 0.5f);
                break;
            }
        }
}

SceneRenderer::MeshGpu& SceneRenderer::meshGpu(const Document& doc, Id def) {
    MeshGpu& g = def == kNone ? top_ : defs_[def];
    const Mesh& m = def == kNone ? doc.state.mesh : doc.state.defs[def].mesh;
    const uint64_t hk = heatKey(doc, def);
    g.source = &m;
    if (g.revision != m.revision || g.matRevision != doc.materialsRevision || g.heatKey != hk) {
        std::pair<Vec3, Vec3> box;
        bool masksOnly = false;
        const bool local = g.matRevision == doc.materialsRevision && g.heatKey == hk && !g.chunks.empty() &&
                           m.faces.size() >= g.faceChunk.size() && localChangeSince(m, g.revision, box, masksOnly);
        buildMesh(g, m, doc, def, local ? &box : nullptr, local && masksOnly);
        g.heatKey = hk;
        m.bounds(g.bmin, g.bmax, g.bany);
        if (!(local && masksOnly)) g.geomRevision = m.revision;
        g.revision = m.revision;
        g.matRevision = doc.materialsRevision;
    }
    return g;
}

// How near the eye comes to a box (a mesh's own coordinates) placed by xf: 0 inside it
double SceneRenderer::boxDistance(const Vec3& lo, const Vec3& hi, const Mat4& xf, const Vec3& eye) {
    Vec3 wl(1e300, 1e300, 1e300), wh(-1e300, -1e300, -1e300);
    for (int k = 0; k < 8; ++k) {
        const Vec3 c = xf.transformPoint(Vec3(k & 1 ? hi.x : lo.x, k & 2 ? hi.y : lo.y, k & 4 ? hi.z : lo.z));
        wl = Vec3(std::min(wl.x, c.x), std::min(wl.y, c.y), std::min(wl.z, c.z));
        wh = Vec3(std::max(wh.x, c.x), std::max(wh.y, c.y), std::max(wh.z, c.z));
    }
    const double dx = std::max({wl.x - eye.x, 0.0, eye.x - wh.x}), dy = std::max({wl.y - eye.y, 0.0, eye.y - wh.y}),
                 dz = std::max({wl.z - eye.z, 0.0, eye.z - wh.z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// func_detail's reach (Spatia's level of detail): so many metres a metre of its size, in steps of 25 m (what would
// be a few pixels is not drawn; nearer, it is seen: a field of small bushes is coloured by them)
float SceneRenderer::detailReachOf(const Vec3& lo, const Vec3& hi, const Mat4& xf) {
    const Vec3 a = xf.transformPoint(lo), b = xf.transformPoint(hi);
    const double size = std::max({std::fabs(b.x - a.x), std::fabs(b.y - a.y), std::fabs(b.z - a.z), (hi - lo).length() * 0.5});
    const double want = std::clamp(size * kDetailReachPerMetre, 20.0, 2400.0);
    return float(std::ceil(want / 25.0) * 25.0);
}

void SceneRenderer::setFarCut(const Camera& cam) {
    dev_.uniform4("uFarCut", float(cam.eye.x), float(cam.eye.y), float(cam.eye.z), farCut_);
}

bool SceneRenderer::outsideView(const MeshGpu& g, const Mat4& xf, const Mat4& viewProj) const {
    if (!g.bany) return true;
    return outsideBox(g.bmin, g.bmax, viewProj * xf);
}

bool SceneRenderer::outsideBox(const Vec3& mn, const Vec3& mx, const Mat4& m) {
    // Outside when all eight corners are beyond the same clip plane.
    int out[6] = {};
    for (int i = 0; i < 8; ++i) {
        const Vec3 c((i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : mn.z);
        double w;
        const Vec3 p = m.transformPoint(c, &w);
        const double x = p.x * w, y = p.y * w, z = p.z * w;   // (transformPoint divides by w: undone for the test)
        out[0] += x < -w;
        out[1] += x > w;
        out[2] += y < -w;
        out[3] += y > w;
        out[4] += z < -w;
        out[5] += z > w;
    }
    for (int k = 0; k < 6; ++k)
        if (out[k] == 8) return true;
    return false;
}

uint64_t SceneRenderer::heatKey(const Document& doc, Id def) const {
    if (doc.style.faceStyle != RenderStyle::BoneWeights) return 0;
    uint64_t k = 0x9E3779B97F4A7C15ull ^ (uint64_t(int64_t(heatBone_) + 2) * 1000003ull);
    const Skeleton& sk = doc.state.activeSkeleton();
    if (def == doc.state.activeDef()) {   // (the mesh being edited: its vertices weighted by the bones of its level)
        for (const VertexWeights& w : sk.weights) {
            k = k * 1315423911ull ^ uint64_t(uint32_t(w.vertex));
            for (int i = 0; i < 4; ++i) {
                uint32_t bits;
                std::memcpy(&bits, &w.weight[i], 4);
                k = k * 31 ^ (uint64_t(uint32_t(w.bone[i])) << 32 | bits);
            }
        }
    } else {
        for (const BoneBinding& b : sk.bindings)
            if (b.instance >= 0 && b.instance < (Id)doc.state.instances.size() && doc.state.instances[b.instance].def == def)
                k = k * 131 ^ (uint64_t(uint32_t(b.bone)) + 7);
    }
    return k | 1;
}

void SceneRenderer::buildMesh(MeshGpu& g, const Mesh& m, const Document& doc, Id def, const std::pair<Vec3, Vec3>* changed, bool masksOnly) {
    const RenderStyle& st = doc.style;
    // the bone weight heat map: each vertex of the loose geometry by its weight of the bone, a component's geometry
    // whole (1 when an instance of it is bound to the bone)
    const bool heat = st.faceStyle == RenderStyle::BoneWeights;
    std::unordered_map<Id, float> heatOf;
    float defHeat = -1;
    if (heat) {
        const Skeleton& sk = doc.state.activeSkeleton();
        if (def == doc.state.activeDef()) {
            for (const VertexWeights& w : sk.weights)
                for (int i = 0; i < 4; ++i)
                    if (w.bone[i] == heatBone_ && heatBone_ != kNone) heatOf[w.vertex] = w.weight[i];
        } else {
            defHeat = 0;
            for (const BoneBinding& b : sk.bindings)
                if (b.bone == heatBone_ && heatBone_ != kNone && b.instance >= 0 && b.instance < (Id)doc.state.instances.size() &&
                    doc.state.instances[b.instance].def == def)
                    defHeat = 1;
        }
    }
    // ---- which chunks to build: all of them, or those a local change touched (and those new faces went to)
    auto cellKey = [&](Id f) -> uint64_t {
        if (g.cell <= 0) return 0;
        const Face& F = m.faces[f];
        Vec3 c;
        for (Id v : F.outer) c += m.pos(v);
        c = c / double(std::max<size_t>(F.outer.size(), 1));
        auto q = [&](double x) { return uint64_t(int64_t(std::floor(x / g.cell)) & 0x1FFFFF); };
        return q(c.x) << 42 | q(c.y) << 21 | q(c.z);
    };
    std::vector<char> dirty;
    auto place = [&](Id f) {
        const uint64_t k = cellKey(f);
        auto [it, fresh] = g.cellChunk.try_emplace(k, (int)g.chunks.size());
        if (fresh) g.chunks.emplace_back();
        g.faceChunk[f] = it->second;
        g.chunks[it->second].faces.push_back(f);
        dirty.resize(g.chunks.size(), 0);
        dirty[it->second] = 1;
    };
    if (!changed) {
        for (MeshChunk& c : g.chunks) {
            if (c.vbo) dev_.destroy(c.vbo);
            if (c.ibo) dev_.destroy(c.ibo);
            if (c.maskVbo) dev_.destroy(c.maskVbo);
        }
        g.chunks.clear();
        freeMaskPages(g);
        g.cellChunk.clear();
        // about kChunkFaces faces a chunk, in cells over the mesh's two longest sides
        constexpr size_t kChunkFaces = 2048;
        size_t alive = 0;
        for (const Face& F : m.faces) alive += F.alive;
        g.cell = 0;
        if (alive > 2 * kChunkFaces) {
            Vec3 mn, mx;
            bool any = false;
            m.bounds(mn, mx, any);
            double d[3] = {mx.x - mn.x, mx.y - mn.y, mx.z - mn.z};
            std::sort(d, d + 3, std::greater<double>());
            const double n = double(alive) / kChunkFaces;
            g.cell = any ? std::max({std::sqrt(d[0] * d[1] / n), d[0] / n, 1e-3}) : 0;
        }
        g.faceChunk.assign(m.faces.size(), -1);
        for (Id f = 0; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) place(f);
        dirty.assign(g.chunks.size(), 1);
        g.faceTris.assign(m.faces.size(), {});
    } else {
        dirty.assign(g.chunks.size(), 0);
        const Vec3 mn = changed->first, mx = changed->second;
        for (size_t i = 0; i < g.chunks.size(); ++i) {
            const MeshChunk& c = g.chunks[i];
            if (c.fany && c.fmin.x <= mx.x && c.fmin.y <= mx.y && c.fmin.z <= mx.z && c.fmax.x >= mn.x && c.fmax.y >= mn.y &&
                c.fmax.z >= mn.z)
                dirty[i] = 1;
        }
        const Id was = (Id)g.faceChunk.size();
        g.faceChunk.resize(m.faces.size(), -1);
        for (Id f = was; f < (Id)m.faces.size(); ++f)
            if (m.faces[f].alive) place(f);
        g.faceTris.resize(m.faces.size());
    }

    // ---- each chunk built: the mesh builder makes its triangles, they are put in its buffers here
    const bool makesSurface = !heat && materialsMakeSurface(doc.state.materials);
    size_t totalFaces = 0;
    for (const MeshChunk& c : g.chunks) totalFaces += c.faces.size();
    MeshDrawSource src;
    src.mesh = &m;
    src.materials = &doc.state.materials;
    src.frontColor = st.frontColor, src.backColor = st.backColor;
    src.surfaces = makesSurface;
    src.heightOf = [&](Id mat) { return heightImage(doc, mat); };
    if (heat)
        src.heat = [&](Id, Id vid, Color& c) {
            if (vid == kNone) return c = heatColor(defHeat >= 0 ? defHeat : 0), true;
            if (defHeat >= 0) return false;
            auto hw = heatOf.find(vid);   // (each vertex its own weight)
            c = heatColor(hw != heatOf.end() ? hw->second : 0.0f);
            return true;
        };
    else
        // a face's mask tiles: each on its cell of a page (sent when it changed), and on each page a run of the index
        // for the box of them there
        src.placeMask = [&](Id f, const FaceMask& mk) {
            struct OnPage {
                int x0 = INT_MAX, y0 = INT_MAX, x1 = INT_MIN, y1 = INT_MIN;
                bool has[kMaskSlots] = {}, colour = false;
                std::vector<std::pair<MaskTileKey, int>> cells;
            };
            std::map<int, OnPage> pages;
            const int one = maskOneSlot(mk);
            freeMaskSlots(g, f, &mk);   // (the cells of tiles it no longer has)
            for (const auto& [key, tile] : mk.tiles) {
                const auto [page, at] = maskSlot(g, f, mk, key, one);
                OnPage& op = pages[page];
                op.x0 = std::min(op.x0, key.first), op.x1 = std::max(op.x1, key.first);
                op.y0 = std::min(op.y0, key.second), op.y1 = std::max(op.y1, key.second);
                op.cells.push_back({key, at});
                // (what is painted on it, as the paint summed it up: its texels are not read again)
                for (int k = 0; k < kMaskSlots; ++k) op.has[k] = op.has[k] || (tile->has >> k & 1);
                op.colour = op.colour || (tile->has & kMaskHasColour);
            }
            std::vector<MaskAtlas::Region> regions;
            for (auto& [page, op] : pages) {
                const int w = op.x1 - op.x0 + 1, h = op.y1 - op.y0 + 1;
                const MeshGpu::MaskRegion r = maskRegion(g, f, w * h);
                for (const auto& [key, at] : op.cells) {
                    uint8_t* e = g.maskIndexData.data() + size_t(r.base + (key.second - op.y0) * w + (key.first - op.x0)) * 4;
                    e[0] = (uint8_t)(at % kMaskPageCells), e[1] = (uint8_t)(at / kMaskPageCells), e[3] = 255;
                }
                MaskAtlas::Region q;
                q.page = page, q.base = r.base, q.w = w, q.h = h, q.x0 = op.x0, q.y0 = op.y0;
                std::copy(op.has, op.has + kMaskSlots, q.has);
                q.colour = op.colour;
                q.one = g.maskPages[size_t(page)].one;
                regions.push_back(q);
            }
            return regions;
        };
    auto growBox = [](Vec3& mn, Vec3& mx, const Vec3& p) {
        mn = Vec3(std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z));
        mx = Vec3(std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z));
    };
    const double big = std::numeric_limits<double>::infinity();
    // first each chunk built: its faces still there (its overlay triangles are made again), and their corners' box
    // (only masks changed: the faces are as they were)
    for (int ci = 0; ci < (int)g.chunks.size() && !masksOnly; ++ci) {
        if (!dirty[ci]) continue;
        MeshChunk& ch = g.chunks[ci];
        std::erase_if(ch.faces, [&](Id f) {
            g.faceTris[f].clear();
            return !m.faces[f].alive || g.faceChunk[f] != ci;
        });
        ch.fmin = Vec3(big, big, big);
        ch.fmax = Vec3(-big, -big, -big);
        ch.fany = false;
        for (Id f : ch.faces) {
            const Face& F = m.faces[f];
            for (Id v : F.outer) growBox(ch.fmin, ch.fmax, m.pos(v)), ch.fany = true;
            for (const auto& h : F.holes)
                for (Id v : h) growBox(ch.fmin, ch.fmax, m.pos(v));
        }
    }
    // What is made of a chunk before it goes to the GPU. (Its vertices each once, its triangles by their numbers: a
    // smooth surface's corners are shared by six triangles, and are shaded and kept once.)
    struct Built {
        MeshDraw drawn;
        std::vector<float> verts, maskVerts;
        std::vector<uint32_t> index;
        std::vector<Batch> batches;
        Vec3 bmin, bmax;
        bool bany = false;
    };
    auto build = [&](int ci, Built& out) {
        const MeshChunk& ch = g.chunks[ci];
        // the faces that may share a corner with it: those of the chunks whose boxes meet its own
        std::vector<Id> around;
        if (g.chunks.size() > 1)
            for (const MeshChunk& o : g.chunks)
                if (o.fany && o.fmin.x <= ch.fmax.x && o.fmin.y <= ch.fmax.y && o.fmin.z <= ch.fmax.z && o.fmax.x >= ch.fmin.x &&
                    o.fmax.y >= ch.fmin.y && o.fmax.z >= ch.fmin.z)
                    around.insert(around.end(), o.faces.begin(), o.faces.end());
        // (the limits shared out by the chunks: one with more faces may make more)
        MeshDrawSource own = src;
        own.limits = SurfaceLimits();
        if (g.chunks.size() > 1 && totalFaces > 0) {
            const double share = std::clamp(4.0 * double(ch.faces.size()) / double(totalFaces), 1.0 / 32, 1.0);
            own.limits.maxReliefTris = size_t(own.limits.maxReliefTris * share);
            own.limits.maxThings = size_t(own.limits.maxThings * share);
            own.limits.maxPieceTris = size_t(own.limits.maxPieceTris * share);
            own.limits.maxCards = size_t(own.limits.maxCards * share);
        }
        // (only masks changed: their layers made again, the faces' batches and buffer kept)
        out.drawn = masksOnly ? buildMaskDraw(own, ch.faces, around) : buildMeshDraw(own, ch.faces, around);
        out.bmin = Vec3(big, big, big), out.bmax = Vec3(-big, -big, -big);
        size_t corners = 0;
        for (const DrawBatch& db : out.drawn.batches)
            if (!db.mask) corners += db.verts.size();
        out.index.reserve(corners);
        size_t slots = 16;
        while (slots < corners * 2) slots *= 2;
        std::vector<uint32_t> table(corners ? slots : 0, UINT32_MAX);   // (the vertices so far, by a hash of all they are)
        for (DrawBatch& db : out.drawn.batches) {
            Batch b;
            b.matFront = db.matFront, b.matBack = db.matBack;
            b.texFront = db.texFront, b.texBack = db.texBack;
            b.advFront = db.advFront, b.advBack = db.advBack;
            b.transparent = db.transparent, b.paint = db.paint, b.shell = db.shell, b.surfaceKind = db.surfaceKind;
            b.oneSided = db.oneSided, b.bothSides = db.bothSides, b.cutout = db.cutout;
            b.mask = db.mask, b.maskColour = db.maskColour, b.maskPage = db.maskPage;
            b.phase = db.phase;
            b.first = db.mask ? (int)(out.maskVerts.size() / kMaskStride) : (int)out.index.size();
            b.count = (int)db.verts.size();
            for (const DrawVertex& v : db.verts) {
                const float vals[kFaceStride] = {(float)v.p.x, (float)v.p.y, (float)v.p.z, (float)v.n.x, (float)v.n.y, (float)v.n.z,
                                                 (float)v.uvF.x, (float)v.uvF.y, (float)v.uvB.x, (float)v.uvB.y,
                                                 v.colF.r, v.colF.g, v.colF.b, v.colF.a, v.colB.r, v.colB.g, v.colB.b, v.colB.a,
                                                 v.surf[0], v.surf[1], v.surf[2], v.surf[3]};
                if (db.mask) {
                    const float extra[14] = {v.maskUv[0], v.maskUv[1], v.maskSel[0], v.maskSel[1], v.maskSel[2], v.maskSel[3],
                                             v.maskBelow[0], v.maskBelow[1], v.maskBelow[2], v.maskBelow[3],
                                             v.maskRegion[0], v.maskRegion[1], v.maskRegion[2], v.maskRegion[3]};
                    out.maskVerts.insert(out.maskVerts.end(), vals, vals + kFaceStride);
                    out.maskVerts.insert(out.maskVerts.end(), extra, extra + 14);
                    continue;
                }
                static_assert(kFaceStride % 2 == 0);
                uint64_t words[kFaceStride / 2], h = 1469598103934665603ull;
                std::memcpy(words, vals, sizeof(vals));
                for (uint64_t w : words) h = (h ^ w) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
                size_t at = size_t(h) & (slots - 1);
                while (table[at] != UINT32_MAX && std::memcmp(&out.verts[size_t(table[at]) * kFaceStride], vals, sizeof(vals)) != 0)
                    at = (at + 1) & (slots - 1);
                if (table[at] == UINT32_MAX) {
                    table[at] = uint32_t(out.verts.size() / kFaceStride);
                    out.verts.insert(out.verts.end(), vals, vals + kFaceStride);
                    growBox(out.bmin, out.bmax, Vec3(vals[0], vals[1], vals[2])), out.bany = true;
                }
                out.index.push_back(table[at]);
            }
            out.batches.push_back(b);
            db.verts = {};   // (given back as it goes)
        }
    };
    auto send = [&](int ci, Built& in) {
        MeshChunk& ch = g.chunks[ci];
        for (auto& [f, t] : in.drawn.faceTris) g.faceTris[f] = std::move(t);
        auto upload = [&](gpu::Buffer& b, const void* data, size_t bytes, bool index = false) {
            if (bytes == 0) {
                if (b) dev_.destroy(b), b = {};
                return;
            }
            if (b) dev_.updateBuffer(b, data, bytes);
            else b = dev_.createBuffer(data, bytes, index);
        };
        // (the masks' layers: their own vertices, kMaskStride each)
        upload(ch.maskVbo, in.maskVerts.data(), in.maskVerts.size() * sizeof(float));
        if (masksOnly) {   // (the faces, and the box of them, as they were)
            std::erase_if(ch.batches, [](const Batch& b) { return b.mask; });
            ch.batches.insert(ch.batches.end(), in.batches.begin(), in.batches.end());
            return;
        }
        ch.batches = std::move(in.batches);
        ch.bmin = in.bmin, ch.bmax = in.bmax, ch.bany = in.bany;   // the box of all it draws (for the view)
        upload(ch.vbo, in.verts.data(), in.verts.size() * sizeof(float));
        upload(ch.ibo, in.index.data(), in.index.size() * sizeof(uint32_t), true);
    };
    // Plain chunks are built on every core, a few at a time; those with masks or a material's surface one by one (their
    // cells on the pages, the height maps read, are shared).
    std::vector<int> together;
    for (int ci = 0; ci < (int)g.chunks.size(); ++ci) {
        if (!dirty[ci]) continue;
        MeshChunk& ch = g.chunks[ci];
        if (!ch.fany) {
            ch.batches.clear();
            ch.bany = false;
            continue;
        }
        bool plain = !makesSurface;
        for (Id f : ch.faces) {   // (made again, as it is now)
            freeMaskRegions(g, f);
            if (!m.faces[f].mask) freeMaskSlots(g, f, nullptr);
            else plain = false;
        }
        if (plain) {
            together.push_back(ci);
            continue;
        }
        Built b;
        build(ci, b);
        send(ci, b);
    }
    constexpr size_t kTogether = 64;
    for (size_t from = 0; from < together.size(); from += kTogether) {
        std::vector<Built> made(std::min(kTogether, together.size() - from));
        parallelFor(made.size(), [&](size_t i) { build(together[from + i], made[i]); });
        for (size_t i = 0; i < made.size(); ++i) send(together[from + i], made[i]);
    }
    sendMaskIndex(g);
}

void SceneRenderer::pushLine(std::vector<float>& d, const Vec3& a, const Vec3& b, const Color& c) {
    float v[14] = {(float)a.x, (float)a.y, (float)a.z, c.r, c.g, c.b, c.a, (float)b.x, (float)b.y, (float)b.z, c.r, c.g, c.b, c.a};
    d.insert(d.end(), v, v + 14);
}

gpu::Buffer SceneRenderer::stream(const std::vector<float>& data) {
    if (streamUsed_ >= streams_.size()) streams_.push_back(dev_.createBuffer(data.data(), data.size() * sizeof(float)));
    else dev_.updateBuffer(streams_[streamUsed_], data.data(), data.size() * sizeof(float));
    return streams_[streamUsed_++];
}

void SceneRenderer::drawLines(const std::vector<float>& data, const Camera& cam, float width, Dash dash, double dpr, const Over& o) {
    if (data.empty()) return;
    // each line (two of pushLine's points) a quad of six corners, each knowing both ends
    std::vector<float> q;
    q.reserve(data.size() / 14 * 6 * 12);
    for (size_t i = 0; i + 14 <= data.size(); i += 14) {
        const float* a = &data[i];
        const float* b = &data[i + 7];
        for (const auto& k : kLineCorners) {
            const float* c = k[0] > 0.5f ? b : a;   // (each end its own colour)
            const float v[12] = {a[0], a[1], a[2], b[0], b[1], b[2], c[3], c[4], c[5], c[6], k[0], k[1]};
            q.insert(q.end(), v, v + 12);
        }
    }
    State s;
    s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
    s.depthTest = o.depthTest, s.depthWrite = o.depthWrite, s.compare = o.compare;
    s.blend = o.blend ? Blend::Alpha : Blend::None;
    gpu::Pipeline p = pipeline(line_, s);
    if (!p) return;
    use(p);
    setMat(dev_, "uMVP", cam.viewProjection());
    const float vp[2] = {(float)vpW_, (float)vpH_};
    dev_.uniform("uViewport", vp, 2);
    dev_.uniform1("uWidth", (float)(width * dpr));
    dev_.uniformInt("uDash", (int)dash);
    dev_.uniform1("uDpr", (float)dpr);
    dev_.vertices(stream(q));
    dev_.draw(0, (int)(q.size() / 12));
}

void SceneRenderer::drawOverlayFaces(const std::vector<float>& tris, const Camera& cam, const Color& c, bool stipple, const Over& o) {
    if (!tris.empty()) drawOverlayFaces(stream(tris), (int)(tris.size() / 3), cam, c, stipple, o);
}

void SceneRenderer::drawOverlayFaces(gpu::Buffer tris, int corners, const Camera& cam, const Color& c, bool stipple, const Over& o) {
    State s;
    s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
    s.depthTest = o.depthTest, s.depthWrite = o.depthWrite, s.compare = o.compare;
    s.blend = o.blend ? Blend::Alpha : Blend::None;
    s.bias = o.bias != 0;
    s.cull = o.cullBack ? Cull::Back : Cull::None;
    gpu::Pipeline p = pipeline(flat_, s);
    if (!p) return;
    use(p);
    if (o.bias != 0) dev_.depthBias(o.bias, o.bias);
    setMat(dev_, "uMVP", cam.viewProjection());
    setColor(dev_, "uColor", c);
    dev_.uniformInt("uStipple", stipple);
    dev_.vertices(tris);
    dev_.draw(0, corners);
}

void SceneRenderer::fullScreen() {
    dev_.vertices(screenTri_);
    dev_.draw(0, 3);
}

void SceneRenderer::drawBackground(const Document& doc, const Camera& cam) {
    const RenderStyle& st = doc.style;
    State s;
    s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
    s.depthTest = s.depthWrite = false;
    gpu::Pipeline p = pipeline(sky_, s);
    if (!p) return;
    if (use(p)) setFrameUniforms();
    setMat(dev_, "uInvVP", cam.viewProjection().inverted());
    setColor(dev_, "uHorizon", st.horizonColor);
    setColor(dev_, "uBg", st.background);
    dev_.uniformInt("uUseSky", st.sky);
    dev_.uniformInt("uUseGround", st.ground);
    fullScreen();
}

void SceneRenderer::drawMeshFaces(const MeshGpu& g, const Document& doc, const Camera& cam, const Mat4& model, float fade) {
    const RenderStyle& st = doc.style;
    if (st.faceStyle == RenderStyle::Wireframe || g.chunks.empty()) return;
    // The materials' colours, images and surface shaders each show or not (Styles toolbar); hidden line and the bone
    // weight heat map ignore them.
    int mode = 0;   // (the heat map's colours, shaded)
    if (st.faceStyle == RenderStyle::HiddenLine) mode = 2;
    else if (st.materialFaces() && !st.showColors()) mode = 3;
    const bool images = st.showTextures(), shaders = st.showShaders();
    const bool mirrored = model.det3() < 0;   // (a mirroring transform flips the triangles' winding)
    const bool xray = st.xray;
    // X-ray: the faces see-through, their backs not drawn at all (else the back colour of every inner side shows
    // through the fronts); two-sided things (grass cards, cut-out leaves) too
    const bool cull = xray || (culling_ && fade <= 0);
    const Mat4 mvp = cam.viewProjection() * model;
    // the plain faces' program in a state, with this mesh's uniforms (each pipeline's once)
    std::set<uint32_t> ready;
    auto bindFace = [&](bool mask, bool transparent) -> bool {
        State s;
        s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
        s.bias = true;
        s.blend = transparent ? Blend::Alpha : Blend::None;
        s.depthWrite = !transparent;
        s.cull = cull ? Cull::Back : Cull::None;
        gpu::Pipeline p = pipeline(mask ? faceMask_ : face_, s);
        if (!p) return false;
        if (use(p)) setFrameUniforms();
        // a mask's layer lies on its face, drawn from vertices of its own: pulled a little towards the eye (the faces
        // are pushed back by 1, 1), so that a rounding between the two never puts the face over its paint (with a near
        // plane as close as Spatia's, whole triangles of a painted path were lost to the grass under it)
        if (mask) dev_.depthBias(-1, -1);
        setFarCut(cam);
        if (mirrored) dev_.frontFace(true);
        if (ready.insert(p.id).second) {
            setMat(dev_, "uMVP", mvp);
            setMat(dev_, "uModel", model);
            setNormalMatrix(dev_, model);
            dev_.uniform1("uFade", fade > 0 ? 0.55f : 0.0f);
            dev_.uniformInt("uMode", mode);
            setColor(dev_, "uBg", st.background);
            setColor(dev_, "uMonoF", Color::rgb8(255, 255, 255));
            setColor(dev_, "uMonoB", st.backColor);
        }
        return true;
    };
    farCut_ = 0;
    std::vector<char> inView(g.chunks.size(), 1);
    std::vector<float> chunkNear(g.chunks.size(), 0.0f);   // (how near the eye comes to each: detail's reach)
    if (g.chunks.size() > 1)
        for (size_t i = 0; i < g.chunks.size(); ++i) inView[i] = g.chunks[i].bany && !outsideBox(g.chunks[i].bmin, g.chunks[i].bmax, mvp);
    if (detailReach_)
        for (size_t i = 0; i < g.chunks.size(); ++i)
            chunkNear[i] = g.chunks[i].bany ? float(boxDistance(g.chunks[i].bmin, g.chunks[i].bmax, model, cam.eye)) : 0.0f;
    std::optional<std::tuple<bool, bool, Cull, bool, bool, uint32_t, uint32_t, uint32_t, uint32_t, bool, float>> last;
    // each phase over every chunk in view before the next (transparent things last of all)
    for (int phase = 0; phase < kPhases; ++phase) {
        for (size_t ci = 0; ci < g.chunks.size(); ++ci) {
            const MeshChunk& chunk = g.chunks[ci];
            if (!inView[ci]) continue;
            for (const Batch& b : chunk.batches) {
                if (b.phase != phase) continue;
                farCut_ = drawReach_;
                if (detailReach_ && b.surfaceKind >= 2) {   // (a surface's grass cards and strewn things: near the eye only)
                    const float reach = b.surfaceKind == 2 ? kShellReach : kThingsReach;
                    if (chunkNear[ci] > reach) continue;
                    farCut_ = drawReach_ > 0 ? std::min(drawReach_, reach) : reach;
                }
                // Paint layers only show in the shaded styles, the surfaces' layers only with textures.
                if (b.paint && (mode == 2 || mode == 3)) continue;
                if (b.shell && !images) continue;
                const Geometry vb = b.mask ? Geometry{chunk.maskVbo, {}} : Geometry{chunk.vbo, chunk.ibo};
                if (!vb.vertices) continue;
                // a mask's layer: its page (the materials' channels, or the colour) and the index of its tiles
                curMaskTex_ = curMaskIndex_ = {};
                curMaskOne_ = false;
                if (b.mask && b.maskPage >= 0 && b.maskPage < (int)g.maskPages.size() && g.maskIndex) {
                    curMaskTex_ = b.maskColour ? g.maskPages[b.maskPage].color : g.maskPages[b.maskPage].cover;
                    curMaskOne_ = !b.maskColour && g.maskPages[b.maskPage].one;
                    curMaskIndex_ = g.maskIndex;
                }
                const bool transparent = b.transparent || b.paint || xray || fade > 0;
                const float alpha = (xray ? 0.5f : 1.0f) * (fade > 0 ? fade : 1.0f);
                const Material* advF = shaders && b.advFront ? doc.material(b.matFront) : nullptr;
                const Material* advB = shaders && b.advBack ? doc.material(b.matBack) : nullptr;
                const Layout layout = b.mask ? Layout::Mask : Layout::Face;
                auto drawPlain = [&](bool texF, bool texB, Cull c) {
                    // (a big mesh's chunks are mostly drawn alike: what the last one set still stands)
                    const gpu::Texture samF = b.texFront ? textureFor(b.matFront) : gpu::Texture{};
                    const gpu::Texture samB = b.texBack ? textureFor(b.matBack) : gpu::Texture{};
                    const auto how = std::make_tuple(b.mask, transparent, c, texF, texB, samF.id, samB.id, curMaskTex_.id, curMaskIndex_.id,
                                                     curMaskOne_, farCut_);
                    if (last && *last == how) return drawBatch(b, vb);
                    last.reset();
                    if (!bindFace(b.mask, transparent)) return;
                    last = how;
                    dev_.cull(c);
                    dev_.uniformInt("uMask", (bool)curMaskTex_);
                    dev_.uniformInt("uMaskOne", curMaskOne_);
                    dev_.texture("uMaskTex", curMaskTex_, kClampLinear);
                    dev_.texture("uMaskIndex", curMaskIndex_, kClampNearest);
                    dev_.uniform1("uAlpha", alpha);
                    dev_.uniformInt("uTexF", texF);
                    dev_.uniformInt("uTexB", texB);
                    dev_.texture("uSamF", samF, kMaterialSampler);
                    dev_.texture("uSamB", samB, kMaterialSampler);
                    drawBatch(b, vb);
                };
                if (advF || advB) {
                    // Each side on its own: the physically based shading works one material at a time.
                    for (const bool front : {false, true}) {   // far side first, for what is see-through
                        if (!front && (xray || (cull && !b.cutout) || b.oneSided)) continue;
                        const Cull c = xray ? Cull::Back : b.bothSides ? Cull::None : front ? Cull::Back : Cull::Front;
                        if (const Material* adv = front ? advF : advB) {
                            State s;
                            s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
                            s.bias = true;
                            s.blend = transparent ? Blend::Alpha : Blend::None;
                            s.depthWrite = !transparent;
                            s.cull = c;
                            last.reset();
                            drawSurfaceSide(b, vb, *adv, front ? b.matFront : b.matBack, cam, model, fade, alpha, layout, s);
                            continue;
                        }
                        drawPlain(front && b.texFront && images, !front && b.texBack && images, c);
                    }
                    continue;
                }
                // (grass cards and cut-out leaves: one plane seen from both sides, so never culled)
                drawPlain(b.texFront && images, b.texBack && images,
                          xray || (cull && !b.bothSides && !b.cutout) ? Cull::Back : Cull::None);
            }
        }
    }
    curMaskTex_ = curMaskIndex_ = {};
    curMaskOne_ = false;
}

// A custom shader's own uniforms: _Time, its properties (as set, else their default()); for a depth pass also its
// maps (displace() may read them).
void SceneRenderer::setShaderProps(const Material& mat, Id matId, bool bindMaps) {
    if (mat.customShader() && mat.shader.find("_Time") != std::string::npos) {
        dev_.uniform1("_Time", (float)std::chrono::duration<double>(std::chrono::steady_clock::now() - clock_).count());
        animated_ = true;
    }
    if (bindMaps) {
        static const char* const kSamplers[MapSlotCount] = {"_NormalMap", "_MetallicMap", "_RoughnessMap", "_OcclusionMap",
                                                            "_HeightMap", "_EmissionMap", "_OpacityMap"};
        dev_.texture("_BaseMap", textureFor(matId), kMaterialSampler);
        for (int i = 0; i < MapSlotCount; ++i) dev_.texture(kSamplers[i], textureFor(matId, i), kMaterialSampler);
    }
    if (!mat.customShader()) return;
    auto cached = surfaceProps_.find(mat.shader);
    if (cached == surfaceProps_.end()) cached = surfaceProps_.emplace(mat.shader, parseShaderProps(mat.shader)).first;
    for (const ShaderProp& sp : cached->second) {
        auto it = mat.shaderProps.find(sp.name);
        const std::array<float, 4> v = it != mat.shaderProps.end() ? it->second : sp.def;
        dev_.uniform(sp.name.c_str(), v.data(), std::clamp(sp.components, 1, 4));
    }
}

void SceneRenderer::drawSurfaceSide(const Batch& b, const Geometry& at, const Material& mat, Id matId, const Camera& cam, const Mat4& model,
                                    float fade, float alpha, Layout layout, const State& st) {
    Program* prog = surfaceProgram(mat, layout);
    gpu::Pipeline p = prog ? pipeline(*prog, st) : gpu::Pipeline{};
    if (!p && mat.customShader()) {   // (it does not build: the standard look)
        surfaceLogs_[mat.shader] = "does not build";
        prog = surfaceProgram(Material(), layout);
        p = prog ? pipeline(*prog, st) : gpu::Pipeline{};
    }
    if (!p) return;
    if (use(p)) setFrameUniforms();
    if (model.det3() < 0 && layout != Layout::Bake) dev_.frontFace(true);
    setMat(dev_, "uMVP", cam.viewProjection() * model);
    setMat(dev_, "uViewProj", cam.viewProjection());
    setMat(dev_, "uModel", model);
    setNormalMatrix(dev_, model);
    dev_.uniformInt("uMask", (bool)curMaskTex_);
    dev_.uniformInt("uMaskOne", curMaskOne_);
    dev_.texture("uMaskTex", curMaskTex_, kClampLinear);
    dev_.texture("uMaskIndex", curMaskIndex_, kClampNearest);
    dev_.uniform1("uFade", fade > 0 ? 0.55f : 0.0f);
    dev_.uniform1("uAlpha", alpha);
    setFarCut(cam);
    setVec3(dev_, "uEye", cam.eye);
    setVec3(dev_, "uForward", cam.forward());
    dev_.uniformInt("uPerspective", cam.perspective);
    dev_.uniformInt("uHasBase", mat.hasTexture());
    dev_.uniform1("uBaseStrength", mat.baseStrength);
    dev_.uniformInt("uFlipY", mat.flipNormalY);
    dev_.uniform3("uEmission", mat.emission.r, mat.emission.g, mat.emission.b);
    dev_.uniformInt("uBlend", mat.blend);
    float has[MapSlotCount], strength[MapSlotCount];
    for (int i = 0; i < MapSlotCount; ++i) {
        has[i] = mat.maps[i].tex.valid() ? 1.0f : 0.0f;
        strength[i] = mat.maps[i].strength;
    }
    // its surface: relief made of the Height map (no parallax on top of it), the built-in grass, the variation
    const SurfaceSpec& sp = mat.surface;
    if (sp.hasRelief() && sp.pattern == SurfaceSpec::HeightMap) strength[MapHeight] = 0;
    double tw = 1, th = 1;
    mat.tileSize(tw, th);
    const double tile = std::max(1e-6, (tw + th) * 0.5);
    dev_.uniform4("uVary", sp.vary ? 1.0f : 0.0f, float(sp.varySeed % 9973u) * 0.6180339f + 0.37f, (float)sp.varyTint, (float)(sp.varyScale / tile));
    dev_.uniform1("uLayerDensity", (float)std::max(1.0, std::round(sp.layerDensity * tile)));   // (whole strands a tile: it tiles)
    dev_.uniformInt("uRelief", sp.hasRelief());
    dev_.uniformInt("uCutout", mat.cutout);
    dev_.uniformInt("uFoliage", mat.foliage);
    dev_.uniformInt("uMatte", mat.foliage);
    dev_.uniformInt("uBakeOut", bakeOut_);
    dev_.uniformInt("uBakeBlend", bakeBlend_);
    dev_.uniformInt("uBakeFront", bakeFront_);
    dev_.uniform("uHas", has, 1, MapSlotCount);
    dev_.uniform("uStrength", strength, 1, MapSlotCount);
    setShaderProps(mat, matId, true);
    drawBatch(b, at);
}

void SceneRenderer::updateLights(const ModelState& ms) {
    // Directional lights reach everywhere; of the others the strongest count.
    lights_ = shading::packLights(shading::sceneLights(ms.objects));
    lightCount_ = lights_.count;
}

void SceneRenderer::updateSun(const RenderStyle& st) {
    env_ = shading::environment(st);
    sunOn_ = env_.sunOn;
    lightDir_ = env_.light;
    sunColor_ = env_.sunColor;
    daylight_ = env_.daylight;
}

void SceneRenderer::setFrameUniforms() {
    dev_.uniform4("uFarCut", 0, 0, 0, 0);   // (no reach unless a draw gives one: setFarCut)
    // the sun and the sky
    setVec3(dev_, "uLight", env_.light);
    dev_.uniformInt("uSunOn", env_.sunOn);
    setVec3(dev_, "uSunColor", env_.sunColor);
    setVec3(dev_, "uSkyAmbient", env_.skyAmbient);
    setVec3(dev_, "uGroundAmbient", env_.groundAmbient);
    setVec3(dev_, "uEnvSky", env_.envSky);
    setVec3(dev_, "uEnvHorizon", env_.envHorizon);
    setVec3(dev_, "uEnvGround", env_.envGround);
    // the lights
    dev_.uniformInt("uLightCount", lightCount_);
    if (lightCount_ > 0) {
        dev_.uniform("uLightPos", lights_.pos, 3, lightCount_);
        dev_.uniform("uLightDir", lights_.dir, 3, lightCount_);
        dev_.uniform("uLightColor", lights_.color, 3, lightCount_);
        dev_.uniform("uLightParam", lights_.param, 3, lightCount_);
        dev_.uniform("uLightInner", lights_.inner, 1, lightCount_);
    }
    // the shadows
    dev_.uniformInt("uShadows", shadowsOn_);
    setMat(dev_, "uLightVP", lightVP_);
    dev_.uniform1("uShadowBias", (float)shadowBias_);
    dev_.texture("uShadowMap", shadowTex_, kShadowCompare);
    dev_.uniformInt("uNearOn", nearOn_);
    setMat(dev_, "uNearVP", nearVP_);
    dev_.uniform1("uNearBias", (float)nearBias_);
    dev_.uniform1("uPenumbra", (float)penumbra_);
    dev_.uniform1("uShadowSearch", (float)shadowSearch_);
    dev_.texture("uNearMap", nearTex_ ? nearTex_ : shadowTex_, kShadowCompare);
    dev_.texture("uNearDepth", nearTex_ ? nearTex_ : shadowTex_, kClampNearest);
    dev_.uniformInt("uRtOn", rtOn_);
    dev_.uniform1("uRtEps", (float)rtEps_);
    setVec3(dev_, "uRtSun", lightDir_);
    dev_.uniform1("uRtSunRadius", (float)std::tan(0.6 * kPi / 180));
    dev_.uniformInt("uRtLights", rtOn_ ? std::min(lightCount_, 8) : 0);
    dev_.uniform1("uRtLightSize", (float)std::clamp(rtRadius_ * 0.004, 0.02, 0.15));
    dev_.uniformInt("uRtInstBase", rtInstBase_);
    static const char* const kRtNames[3] = {"uRtNodes", "uRtTris", "uRtScene"};
    if (hwRays_) {
        dev_.accel("uRtTlas", hwScene_);
        dev_.texture("uRtHw", hwTris_, kClampNearest);
    } else {
        for (int k = 0; k < 3; ++k) dev_.texture(kRtNames[k], rtTex_[k], kClampNearest);
    }
    setProbeUniforms();
}


// ---- Global illumination -----------------------------------------------------------------------------------------

void SceneRenderer::freeGi() {
    for (gpu::Texture* t : {&giRayTex_, &giIrr_[0], &giIrr_[1], &giDepth_[0], &giDepth_[1], &giOff_[0], &giOff_[1]}) {
        if (*t) dev_.destroy(*t);
        *t = {};
    }
    giActive_ = giValid_ = false;
}

const std::vector<std::array<float, 3>>& SceneRenderer::albedoOf(const MeshGpu& g) {
    const uint64_t key = g.geomRevision * 1000003ull ^ g.matRevision;
    if (g.albedoKey == key && g.faceAlbedo.size() == g.faceTris.size()) return g.faceAlbedo;
    g.albedoKey = key;
    g.faceAlbedo.assign(g.faceTris.size(), {0.6f, 0.6f, 0.6f});
    if (!g.source || !frameDoc_) return g.faceAlbedo;
    const Mesh& m = *g.source;
    const auto& mats = frameDoc_->state.materials;
    for (size_t f = 0; f < std::min(m.faces.size(), g.faceTris.size()); ++f) {
        const Face& F = m.faces[f];
        if (!F.alive) continue;
        Id mi = F.front.material != kNone ? F.front.material : F.back.material;
        if (mi < 0 || mi >= (Id)mats.size()) continue;
        const Material& mt = mats[size_t(mi)];
        std::array<float, 3> c{(float)mt.color.r, (float)mt.color.g, (float)mt.color.b};
        if (mt.hasTexture() && decode_) {   // (its picture's average colour, as much as the picture shows)
            const void* k = mt.texture.data.get();
            auto it = texAverage_.find(k);
            if (it == texAverage_.end()) {
                std::array<float, 3> a{c[0], c[1], c[2]};
                std::vector<uint8_t> rgba;
                int w = 0, h = 0;
                if (decode_(mt.texture, 16, rgba, w, h) && w > 0 && h > 0 && rgba.size() >= size_t(w) * h * 4) {
                    double sum[3] = {0, 0, 0}, n = 0;
                    for (size_t i = 0; i + 3 < rgba.size(); i += 4)
                        if (rgba[i + 3] > 16) sum[0] += rgba[i], sum[1] += rgba[i + 1], sum[2] += rgba[i + 2], n += 1;
                    if (n > 0) a = {float(sum[0] / n / 255), float(sum[1] / n / 255), float(sum[2] / n / 255)};
                }
                it = texAverage_.emplace(k, a).first;
            }
            const float s = std::clamp(mt.baseStrength, 0.0f, 1.0f);
            for (int j = 0; j < 3; ++j) c[size_t(j)] = c[size_t(j)] * (1 - s) + it->second[size_t(j)] * s;
        }
        g.faceAlbedo[f] = c;
    }
    return g.faceAlbedo;
}

void SceneRenderer::updateGi(const Casters& all, const Camera& cam, const Vec3& mn, const Vec3& mx) {
    if (!skyProbeReady_) return;   // (its sky: the probes')
    const int count = kGiDims[0] * kGiDims[1] * kGiDims[2];
    auto target = [&](gpu::Texture& t, int w, int h) {
        if (t && dev_.describe(t).width == w && dev_.describe(t).height == h) return true;
        if (t) dev_.destroy(t);
        gpu::TextureDesc d;
        d.width = w, d.height = h;
        d.format = Format::RGBA16F;
        d.target = true;
        t = dev_.createTexture(d);
        giValid_ = false;
        return (bool)t;
    };
    const int rows = (count + 127) / 128;
    const int aw = 128 * kGiTile, ah = rows * kGiTile, dw = 128 * kGiDepthTile, dh = rows * kGiDepthTile;
    if (!target(giRayTex_, giRays_, count) || !target(giIrr_[0], aw, ah) || !target(giIrr_[1], aw, ah) || !target(giDepth_[0], dw, dh) ||
        !target(giDepth_[1], dw, dh) || !target(giOff_[0], 128, rows) || !target(giOff_[1], 128, rows)) {
        freeGi();
        giRays_ = 0;
        return;
    }
    if (!rtOn_) uploadRayScene(all);   // (the cinematic look's, else made here)
    if (rtEmpty()) {
        giActive_ = false;
        return;
    }
    // the grid: probes this far apart (a small model's nearer), round the eye (a third of it below)
    const Vec3 ext = mx - mn;
    const double spacing = std::clamp(std::round(std::max({ext.x, ext.y, ext.z}) / kGiDims[0] * 4.0) / 4.0, 0.5, 1.5);
    int cell[3];
    // (below the eye: a third of it, and 3 m at least, so the floor is well inside it and not in its fading edge)
    const int below[3] = {kGiDims[0] / 2, kGiDims[1] / 2, std::min(kGiDims[2] / 2, std::max(kGiDims[2] / 3, (int)std::ceil(3.0 / spacing)))};
    for (int a = 0; a < 3; ++a) cell[a] = (int)std::floor(cam.eye[a] / spacing) - below[a];
    const bool keep = giValid_ && spacing == giSpacing_;
    // nothing changed for a while (the scene, the sky and lamps, where the grid is): its light is gathered; kept as it is
    uint64_t key = castersKey(all, Mat4()) ^ (skyKey_ * 1099511628211ull) ^ uint64_t(std::llround(spacing * 64));
    for (int a = 0; a < 3; ++a) key = (key ^ uint64_t(uint32_t(cell[a]))) * 1099511628211ull;
    if (keep && key == giKey_) {
        if (++giStill_ > kGiSettle) return;
    } else {
        giKey_ = key, giStill_ = 0;
    }
    // (half a cell off the round numbers walls and floors are drawn at: a probe on a face sees through it)
    const Vec3 origin((cell[0] + 0.5) * spacing, (cell[1] + 0.5) * spacing, (cell[2] + 0.5) * spacing);
    // the rays turned anew each frame
    const uint64_t r = (giFrames_ + 1) * 0x9E3779B97F4A7C15ull;
    const Vec3 axis = Vec3(double(r & 0xffff) - 32767.5, double((r >> 16) & 0xffff) - 32767.5, double((r >> 32) & 0xffff) - 32767.5);
    const Mat4 rot = Mat4::rotation(axis.length() > 1 ? axis.normalized() : Vec3(0, 0, 1), double((r >> 48) & 0xffff) / 65535.0 * 2 * kPi);
    State s;
    s.color = Format::RGBA16F, s.depth = Format::None;
    s.depthTest = s.depthWrite = false;
    std::string terr, berr;
    gpu::Pipeline trace = pipeline(giTrace_, s, &terr), blend = pipeline(giBlend_, s, &berr);
    if (!trace || !blend) {
        std::fprintf(stderr, "global illumination: %s%s\n", terr.c_str(), berr.c_str());   // (a shader that did not build)
        giRays_ = 0;
        freeGi();
        return;
    }
    {
        gpu::Pass pass;
        pass.color = giRayTex_;
        pass.viewport[2] = giRays_, pass.viewport[3] = count;
        dev_.beginPass(pass);
        ++frame_;
        if (use(trace)) setFrameUniforms();   // (the grid as it was: the light bounced there so far)
        dev_.uniformInt("uGiRays", giRays_);
        setMat(dev_, "uRayRot", rot);
        setVec3(dev_, "uTraceOrigin", origin);
        dev_.uniform1("uTraceSpacing", (float)spacing);
        dev_.texture("uOffPrev", giOff_[giCur_], kClampNearest);
        dev_.uniformInt("uOffValid", keep);   // (a new grid's offsets are not written yet)
        dev_.uniform3("uShift", keep ? float(cell[0] - giCell_[0]) : 0.f, keep ? float(cell[1] - giCell_[1]) : 0.f,
                      keep ? float(cell[2] - giCell_[2]) : 0.f);
        fullScreen();
        dev_.endPass();
    }
    for (int mode = 0; mode < 3; ++mode) {   // (the light, the distances, where the probes are to be)
        gpu::Texture* out = mode == 0 ? giIrr_ : mode == 1 ? giDepth_ : giOff_;
        gpu::Pass pass;
        pass.color = out[1 - giCur_];
        const int tile = mode == 0 ? kGiTile : mode == 1 ? kGiDepthTile : 1;
        pass.viewport[2] = 128 * tile, pass.viewport[3] = rows * tile;
        dev_.beginPass(pass);
        use(blend);
        dev_.uniformInt("uTile", tile);
        dev_.uniform1("uSpacing", (float)spacing);
        dev_.texture("uRays", giRayTex_, kClampNearest);
        dev_.texture("uPrev", out[giCur_], kClampNearest);
        dev_.uniformInt("uGiRays", giRays_);
        setMat(dev_, "uRayRot", rot);
        dev_.uniformInt("uMode", mode);
        dev_.uniform3("uShift", keep ? float(cell[0] - giCell_[0]) : 0.f, keep ? float(cell[1] - giCell_[1]) : 0.f,
                      keep ? float(cell[2] - giCell_[2]) : 0.f);
        dev_.uniform3("uGiDims", (float)kGiDims[0], (float)kGiDims[1], (float)kGiDims[2]);
        dev_.uniform1("uHyst", keep ? 0.94f : 0.0f);
        dev_.uniform1("uMaxDist", (float)(spacing * 2.5));
        fullScreen();
        dev_.endPass();
    }
    giCur_ = 1 - giCur_;
    giOrigin_ = origin, giSpacing_ = spacing;
    for (int a = 0; a < 3; ++a) giCell_[a] = cell[a];
    giValid_ = giActive_ = true;
    ++giFrames_;
    ++frame_;   // (the frame's uniforms again: the new grid)
}

// ---- Light probes -------------------------------------------------------------------------------------------------

void SceneRenderer::setReflections(int size) {
    size = size <= 0 ? 0 : std::clamp(size, 32, 512);
    if (size == probeSize_) return;
    probeSize_ = size;
    if (!size) freeProbes();
}

void SceneRenderer::freeProbes() {
    for (gpu::Texture* t : {&probeArray_, &probeFaces_, &probeDepth_, &probeBase_[0], &probeBase_[1], &probeBase_[2]}) {
        if (*t) dev_.destroy(*t);
        *t = {};
    }
    probeMade_ = 0;
    probeBusy_ = -1;
    probes_ = {};
    probeWet_.clear();
    skyProbeReady_ = false;
    skyKey_ = sceneKey_ = sceneKeySeen_ = 0;
}

bool SceneRenderer::makeProbeTextures() {
    if (probeMade_ == probeSize_ && probeArray_) return true;
    freeProbes();
    const int n = probeSize_;
    gpu::TextureDesc d;
    d.width = d.height = n;
    d.format = Format::RGBA16F;
    d.target = true;
    d.layers = (1 + kProbeSlots) * kProbeLevels;
    probeArray_ = dev_.createTexture(d);
    d.layers = 0;
    probeBase_[0] = dev_.createTexture(d);
    d.width = d.height = std::max(8, n / 4);
    probeBase_[1] = dev_.createTexture(d);
    d.width = d.height = 8;
    probeBase_[2] = dev_.createTexture(d);
    gpu::TextureDesc f;
    f.width = f.height = n;
    f.format = Format::RGBA8;
    f.target = true;
    f.layers = 6;
    probeFaces_ = dev_.createTexture(f);
    f.layers = 0;
    f.format = Format::Depth32F;
    probeDepth_ = dev_.createTexture(f);
    if (!probeArray_ || !probeBase_[0] || !probeBase_[1] || !probeBase_[2] || !probeFaces_ || !probeDepth_) {
        freeProbes();
        probeSize_ = 0;   // (not to be tried again every frame)
        return false;
    }
    probeMade_ = n;
    return true;
}

void SceneRenderer::setProbeUniforms() {
    const bool on = probeSize_ > 0 && skyProbeReady_ && probeArray_;
    dev_.uniformInt("uProbesOn", on);
    dev_.texture("uProbes", on ? probeArray_ : probeNone_, kClampLinear);
    int n = 0;
    float pos[kProbeSlots * 4], mn[kProbeSlots * 4], mx[kProbeSlots * 4];
    if (on && !capturing_)
        for (int water = 1; water >= 0; --water)   // (water's first: the first box that holds a point serves it)
            for (int i = 0; i < kProbeSlots; ++i) {
                const ProbeSlot& q = probes_[i];
                if (!q.used || !q.ready || (q.water != kNone) != (water == 1)) continue;
                const float a[4] = {(float)q.pos.x, (float)q.pos.y, (float)q.pos.z, float((1 + i) * kProbeLevels)};
                const float b[4] = {(float)q.bmin.x, (float)q.bmin.y, (float)q.bmin.z, (float)q.zmin};
                const float c[4] = {(float)q.bmax.x, (float)q.bmax.y, (float)q.bmax.z, (float)q.zmax};
                std::copy(a, a + 4, pos + n * 4), std::copy(b, b + 4, mn + n * 4), std::copy(c, c + 4, mx + n * 4);
                ++n;
            }
    const bool gi = on && giActive_ && !capturing_;
    dev_.uniformInt("uGiOn", gi);
    dev_.texture("uGiIrr", gi ? giIrr_[giCur_] : giNone_, kClampLinear);
    dev_.texture("uGiOff", gi ? giOff_[giCur_] : giNone_, kClampNearest);
    dev_.texture("uGiDepth", gi ? giDepth_[giCur_] : giNone_, kClampLinear);
    setVec3(dev_, "uGiOrigin", giOrigin_);
    setVec3(dev_, "uGiEye", giEye_);
    dev_.uniform1("uGiSpacing", (float)std::max(giSpacing_, 1e-3));
    dev_.uniform3("uGiDims", (float)kGiDims[0], (float)kGiDims[1], (float)kGiDims[2]);
    dev_.uniformInt("uProbeCount", n);
    if (n) {
        dev_.uniform("uProbePos", pos, 4, n);
        dev_.uniform("uProbeMin", mn, 4, n);
        dev_.uniform("uProbeMax", mx, 4, n);
    }
}

void SceneRenderer::captureSkyProbe(const Document& doc) {
    const RenderStyle& st = doc.style;
    State s;
    s.color = Format::RGBA16F, s.depth = Format::None;
    s.depthTest = s.depthWrite = false;
    gpu::Pipeline p = pipeline(probeSky_, s);
    if (!p) return;
    for (const gpu::Texture& t : probeBase_) {
        const gpu::TextureDesc td = dev_.describe(t);
        gpu::Pass pass;
        pass.color = t;
        pass.viewport[2] = td.width, pass.viewport[3] = td.height;
        dev_.beginPass(pass);
        ++frame_;
        dev_.bind(p);
        if (use(p)) setFrameUniforms();
        setColor(dev_, "uHorizon", st.horizonColor);
        setColor(dev_, "uBg", st.background);
        dev_.uniformInt("uUseSky", st.sky);
        dev_.uniformInt("uUseGround", st.ground);
        fullScreen();
        dev_.endPass();
    }
}

void SceneRenderer::filterProbe(int firstLayer) {
    State s;
    s.color = Format::RGBA16F, s.depth = Format::None;
    s.depthTest = s.depthWrite = false;
    gpu::Pipeline p = pipeline(probeFilter_, s);
    if (!p) return;
    // level: its base (0 the sharpest) and what is made of it
    static const struct { int base, mode; float rough; } kLevel[kProbeLevels] = {
        {0, 0, 0.0f}, {0, 1, 0.2f}, {1, 1, 0.4f}, {2, 1, 0.6f}, {2, 1, 0.8f}, {2, 1, 1.0f}, {2, 2, 1.0f}};
    for (int l = 0; l < kProbeLevels; ++l) {
        gpu::Pass pass;
        pass.color = probeArray_;
        pass.layer = firstLayer + l;
        pass.viewport[2] = pass.viewport[3] = probeMade_;
        dev_.beginPass(pass);
        dev_.bind(p);
        use(p);
        dev_.texture("uBase", probeBase_[kLevel[l].base], kClampLinear);
        dev_.uniformInt("uMode", kLevel[l].mode);
        dev_.uniform1("uRough", kLevel[l].rough);
        fullScreen();
        dev_.endPass();
    }
}

double SceneRenderer::groundUnder(const Casters& casters, double x, double y, double top) const {
    // the highest face under (x, y) below top, by the meshes' triangles (local: the vertical line taken into each)
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& [g, xf] : casters) {
        if (!g->bany) continue;
        const Mat4 inv = xf.inverted();
        const Vec3 o = inv.transformPoint(Vec3(x, y, 0)), d = inv.transformDir(Vec3(0, 0, 1));
        double t0 = -std::numeric_limits<double>::infinity(), t1 = std::numeric_limits<double>::infinity();
        bool miss = false;
        for (int a = 0; a < 3 && !miss; ++a) {
            if (std::fabs(d[a]) < 1e-12) {
                miss = o[a] < g->bmin[a] || o[a] > g->bmax[a];
                continue;
            }
            double ta = (g->bmin[a] - o[a]) / d[a], tb = (g->bmax[a] - o[a]) / d[a];
            if (ta > tb) std::swap(ta, tb);
            t0 = std::max(t0, ta), t1 = std::min(t1, tb);
            miss = t0 > t1;
        }
        if (miss) continue;
        for (const std::vector<float>& tris : g->faceTris)
            for (size_t i = 0; i + 8 < tris.size(); i += 9) {
                const Vec3 a(tris[i], tris[i + 1], tris[i + 2]), b(tris[i + 3], tris[i + 4], tris[i + 5]),
                    c(tris[i + 6], tris[i + 7], tris[i + 8]);
                const Vec3 e1 = b - a, e2 = c - a, h = d.cross(e2);
                const double det = e1.dot(h);
                if (std::fabs(det) < 1e-12) continue;
                const Vec3 sv = o - a;
                const double u = sv.dot(h) / det;
                if (u < 0 || u > 1) continue;
                const Vec3 q = sv.cross(e1);
                const double v = d.dot(q) / det;
                if (v < 0 || u + v > 1) continue;
                const double z = xf.transformPoint(o + d * (e2.dot(q) / det)).z;
                if (z < top && z > best) best = z;
            }
    }
    return best;
}

bool SceneRenderer::squareIsWater(const Casters& casters, const std::vector<WaterBody>& waters, int cx, int cy) {
    if (waters.empty()) return false;
    const auto key = std::make_pair(cx, cy);
    if (auto it = probeWet_.find(key); it != probeWet_.end()) return it->second;
    const double C = kProbeCell;
    bool near = false;   // (no water over the square: not measured)
    for (const WaterBody& w : waters) near = near || !(w.bmax.x < cx * C || w.bmin.x > (cx + 1) * C || w.bmax.y < cy * C || w.bmin.y > (cy + 1) * C);
    bool wet = near;
    if (near) {
        Casters land;   // (what is not water)
        for (const auto& c : casters) {
            bool water = false;
            for (const WaterBody& w : waters)
                for (const auto& m : w.meshes) water = water || (m.first == c.first && std::memcmp(m.second.m, c.second.m, sizeof m.second.m) == 0);
            if (!water) land.push_back(c);
        }
        static const double kAt[5][2] = {{0.5, 0.5}, {0.1, 0.1}, {0.9, 0.1}, {0.1, 0.9}, {0.9, 0.9}};
        for (int k = 0; k < 5 && wet; ++k) {
            const double x = (cx + kAt[k][0]) * C, y = (cy + kAt[k][1]) * C;
            double top = -std::numeric_limits<double>::infinity();
            for (const WaterBody& w : waters)
                if (x >= w.bmin.x && x <= w.bmax.x && y >= w.bmin.y && y <= w.bmax.y) {
                    const double s = groundUnder(w.meshes, x, y, w.bmax.z + 1);
                    if (std::isfinite(s)) top = std::max(top, s);
                }
            wet = std::isfinite(top) && !(groundUnder(land, x, y, std::numeric_limits<double>::infinity()) > top);
        }
    }
    probeWet_[key] = wet;
    return wet;
}

void SceneRenderer::updateProbes(const Document& doc, const Camera& cam, const Casters& casters, const std::vector<WaterBody>& waters,
                                 const Vec3& mn, const Vec3& mx) {
    if (probeSize_ <= 0 || !makeProbeTextures()) return;
    const RenderStyle& st = doc.style;
    // the sky's probe, again when the sky or the sun changes (and the others relit)
    uint64_t k = 1469598103934665603ull;
    auto mix = [&](double v) {
        uint64_t b;
        std::memcpy(&b, &v, 8);
        k = (k ^ b) * 1099511628211ull;
    };
    for (const Vec3* v : {&env_.light, &env_.sunColor, &env_.skyAmbient, &env_.groundAmbient, &env_.envSky, &env_.envHorizon,
                          &env_.envGround})
        mix(v->x), mix(v->y), mix(v->z);
    for (const Color* c : {&st.horizonColor, &st.background}) mix(c->r), mix(c->g), mix(c->b);
    mix(env_.sunOn), mix(st.sky), mix(st.ground);
    // and the lamps (switched, moved, recoloured: what the probes saw of them)
    mix(lightCount_);
    for (const float* a : {lights_.pos, lights_.dir, lights_.color, lights_.param})
        for (int i = 0; i < lightCount_ * 3; ++i) mix(a[i]);
    for (int i = 0; i < lightCount_; ++i) mix(lights_.inner[i]);
    if (k != skyKey_) {
        skyKey_ = k;
        captureSkyProbe(doc);
        filterProbe(0);
        skyProbeReady_ = true;
        // (lit otherwise now: the sky's probe till each is taken again, not the old light)
        for (ProbeSlot& q : probes_) q.face = 0, q.ready = false;
        probeBusy_ = -1;
    }
    // the level's, again a second after it last changed (not at every step of an edit, nor of a door)
    const uint64_t sk = castersKey(casters, Mat4());
    const auto now = std::chrono::steady_clock::now();
    if (sk != sceneKeySeen_) sceneKeySeen_ = sk, sceneChanged_ = now;
    if (sk != sceneKey_ && (sceneKey_ == 0 || now - sceneChanged_ > std::chrono::seconds(1))) {
        sceneKey_ = sk;
        for (ProbeSlot& q : probes_) q.face = 0;
        probeWet_.clear();
    }
    // the bodies of water near the eye (one probe each, above the middle of its surface: it serves all of it), then
    // the squares nearest the eye that the level reaches and that are not only water, nearest first
    const double C = kProbeCell;
    struct Want {
        double dist;
        int cx, cy;
        Id water;
        bool operator<(const Want& o) const { return dist < o.dist; }
    };
    std::vector<Want> wantWater, want;
    for (const WaterBody& w : waters) {
        const double dx = std::max({w.bmin.x - cam.eye.x, 0.0, cam.eye.x - w.bmax.x}),
                     dy = std::max({w.bmin.y - cam.eye.y, 0.0, cam.eye.y - w.bmax.y});
        const double d = std::hypot(dx, dy);
        if (d <= 3.5 * C) wantWater.push_back({d, 0, 0, w.id});
    }
    std::sort(wantWater.begin(), wantWater.end());
    if ((int)wantWater.size() > kProbeSlots / 2) wantWater.resize(kProbeSlots / 2);
    const int ecx = (int)std::floor(cam.eye.x / C), ecy = (int)std::floor(cam.eye.y / C);
    for (int dy = -3; dy <= 3; ++dy)
        for (int dx = -3; dx <= 3; ++dx) {
            const int cx = ecx + dx, cy = ecy + dy;
            if ((cx + 1) * C < mn.x || cx * C > mx.x || (cy + 1) * C < mn.y || cy * C > mx.y) continue;
            want.push_back({std::hypot((cx + 0.5) * C - cam.eye.x, (cy + 0.5) * C - cam.eye.y), cx, cy, kNone});
        }
    std::sort(want.begin(), want.end());
    {   // (only water: its own probe serves it; measured only for the squares that would get one)
        std::vector<Want> dry;
        for (const Want& w : want) {
            if ((int)(dry.size() + wantWater.size()) >= kProbeSlots) break;
            if (!squareIsWater(casters, waters, w.cx, w.cy)) dry.push_back(w);
        }
        want = std::move(wantWater);
        want.insert(want.end(), dry.begin(), dry.end());
    }
    auto same = [](const ProbeSlot& q, const Want& w) {
        return q.used && q.water == w.water && (w.water != kNone || (q.cx == w.cx && q.cy == w.cy));
    };
    for (int i = 0; i < kProbeSlots; ++i) {
        ProbeSlot& q = probes_[i];
        if (!q.used) continue;
        bool kept = false;
        for (const Want& w : want) kept = kept || same(q, w);
        if (!kept) {
            q = ProbeSlot();
            if (probeBusy_ == i) probeBusy_ = -1;
        }
    }
    // a body of water's probe: a metre above the middle of its surface, serving its box; its reflections corrected
    // to the level's height (not to the water's own box, a thin one)
    auto placeWater = [&](ProbeSlot& q, const WaterBody& w) {
        const Vec3 pos((w.bmin.x + w.bmax.x) * 0.5, (w.bmin.y + w.bmax.y) * 0.5, w.bmax.z + 1.0);
        const Vec3 bmin = w.bmin - Vec3(0.25, 0.25, 0.25), bmax = w.bmax + Vec3(0.25, 0.25, 0.25);
        if (q.ready && (q.pos - pos).length() < 1e-6 && (q.bmin - bmin).length() < 1e-6 && (q.bmax - bmax).length() < 1e-6) return;
        q.pos = pos, q.bmin = bmin, q.bmax = bmax;
        q.zmin = std::min(mn.z, pos.z) - 1, q.zmax = std::max(mx.z, pos.z) + 1;
        q.face = 0, q.ready = false;
        if (probeBusy_ == int(&q - probes_.data())) probeBusy_ = -1;
    };
    for (const Want& w : want) {
        ProbeSlot* have = nullptr;
        for (ProbeSlot& q : probes_) have = have ? have : same(q, w) ? &q : nullptr;
        if (have) {
            if (w.water != kNone)   // (a body of water that moved or changed: taken again)
                for (const WaterBody& b : waters)
                    if (b.id == w.water) placeWater(*have, b);
            continue;
        }
        for (ProbeSlot& q : probes_)
            if (!q.used) {
                q = ProbeSlot();
                q.used = true;
                if (w.water != kNone) {
                    q.water = w.water;
                    for (const WaterBody& b : waters)
                        if (b.id == w.water) placeWater(q, b);
                    break;
                }
                q.cx = w.cx, q.cy = w.cy;
                // (in the middle of what of its square the level covers: a small model's probe stands in it)
                const double x = (std::max(q.cx * C, mn.x) + std::min((q.cx + 1) * C, mx.x)) * 0.5,
                             y = (std::max(q.cy * C, mn.y) + std::min((q.cy + 1) * C, mx.y)) * 0.5;
                const double g = groundUnder(casters, x, y, mx.z + 1);
                q.pos = Vec3(x, y, std::isfinite(g) ? g + 1.7 : std::clamp(cam.eye.z, mn.z, mx.z));
                q.bmin = Vec3(q.cx * C, q.cy * C, std::min(mn.z, q.pos.z) - 1);
                q.bmax = Vec3((q.cx + 1) * C, (q.cy + 1) * C, std::max(mx.z, q.pos.z) + 1);
                q.zmin = q.bmin.z, q.zmax = q.bmax.z;
                break;
            }
    }
    // a face of one of them a frame: the nearest that is not up to date (water's first)
    if (probeBusy_ < 0)
        for (const Want& w : want)
            for (int i = 0; i < kProbeSlots && probeBusy_ < 0; ++i)
                if (same(probes_[i], w) && probes_[i].face < 6) probeBusy_ = i;
    if (probeBusy_ < 0) return;
    ProbeSlot& q = probes_[probeBusy_];
    static const Vec3 kFwd[6] = {Vec3(1, 0, 0), Vec3(-1, 0, 0), Vec3(0, 1, 0), Vec3(0, -1, 0), Vec3(0, 0, 1), Vec3(0, 0, -1)};
    static const Vec3 kUp[6] = {Vec3(0, 0, 1), Vec3(0, 0, 1), Vec3(0, 0, 1), Vec3(0, 0, 1), Vec3(0, 1, 0), Vec3(0, 1, 0)};
    auto faceCam = [&](int f) {
        Camera c;
        c.eye = q.pos;
        c.target = q.pos + kFwd[f] * 10.0;
        c.up = kUp[f];
        c.fovY = 90;
        c.perspective = true;
        c.setViewport(probeMade_, probeMade_);
        c.setSceneRadius(q.pos, std::max((mx - mn).length(), 100.0));
        return c;
    };
    const int savedW = vpW_, savedH = vpH_, savedSamples = targetSamples_;
    const Format savedColor = targetColor_, savedDepth = targetDepth_;
    vpW_ = vpH_ = probeMade_;
    targetColor_ = Format::RGBA8, targetDepth_ = Format::Depth32F, targetSamples_ = 1;
    capturing_ = true;
    ++frame_;
    {
        const Camera c = faceCam(q.face);
        gpu::Pass pass;
        pass.color = probeFaces_;
        pass.layer = q.face;
        pass.depth = probeDepth_;
        pass.clear[0] = st.background.r, pass.clear[1] = st.background.g, pass.clear[2] = st.background.b;
        pass.viewport[2] = pass.viewport[3] = probeMade_;
        dev_.beginPass(pass);
        drawBackground(doc, c);
        const Mat4 vp = c.viewProjection();
        for (const auto& [g, xf] : casters)
            if (!outsideView(*g, xf, vp)) drawMeshFaces(*g, doc, c, xf, 0.0f);
        dev_.endPass();
    }
    capturing_ = false;
    ++frame_;
    vpW_ = savedW, vpH_ = savedH, targetSamples_ = savedSamples, targetColor_ = savedColor, targetDepth_ = savedDepth;
    if (++q.face < 6) return;
    // all six: folded into its square at three sizes, then its levels
    State s;
    s.color = Format::RGBA16F, s.depth = Format::None;
    s.depthTest = s.depthWrite = false;
    gpu::Pipeline p = pipeline(probePack_, s);
    if (p) {
        float fw[18], rt[18], up[18];
        for (int f = 0; f < 6; ++f) {
            const Camera c = faceCam(f);
            const Vec3 a = c.forward(), b = c.right(), u = c.trueUp();
            for (int j = 0; j < 3; ++j) fw[f * 3 + j] = (float)a[j], rt[f * 3 + j] = (float)b[j], up[f * 3 + j] = (float)u[j];
        }
        static const int kTaps[3] = {1, 4, 8};
        for (int b = 0; b < 3; ++b) {
            const int n = dev_.describe(probeBase_[b]).width;
            gpu::Pass pass;
            pass.color = probeBase_[b];
            pass.viewport[2] = pass.viewport[3] = n;
            dev_.beginPass(pass);
            dev_.bind(p);
            use(p);
            dev_.texture("uFaces", probeFaces_, kClampLinear);
            dev_.uniform("uFwd", fw, 3, 6);
            dev_.uniform("uRight", rt, 3, 6);
            dev_.uniform("uUp", up, 3, 6);
            dev_.uniformInt("uTaps", kTaps[b]);
            dev_.uniform1("uTexel", 1.0f / n);
            fullScreen();
            dev_.endPass();
        }
        filterProbe((1 + probeBusy_) * kProbeLevels);
        q.ready = true;
    }
    probeBusy_ = -1;
}

void SceneRenderer::drawObjects(const Document& doc, const Camera& cam, double dpr) {
    const auto& st = doc.state;
    std::vector<float> lines, dashed;
    for (Id i = 0; i < (Id)st.objects.size(); ++i) {
        const SceneObject& o = st.objects[i];
        if (!o.alive || o.hidden) continue;
        const bool sel = doc.selection.objects.count(i) > 0;
        Color c = sel ? Color::rgb8(0, 0, 255)
                : o.kind == SceneObject::SpawnPoint ? Color::rgb8(40, 150, 50)
                : !o.isLight() ? Color::rgb8(40, 40, 40)
                : o.enabled    ? Color::rgb8(225, 150, 0)
                               : Color::rgb8(150, 150, 150);
        const double px = std::max(cam.pixelSize(o.pos), 1e-6);
        auto circle = [&](const Vec3& center, const Vec3& a, const Vec3& b, double r, int n = 20) {
            for (int k = 0; k < n; ++k) {
                const double t0 = 2 * kPi * k / n, t1 = 2 * kPi * (k + 1) / n;
                pushLine(lines, center + (a * std::cos(t0) + b * std::sin(t0)) * r, center + (a * std::cos(t1) + b * std::sin(t1)) * r, c);
            }
        };
        const Vec3 aim = o.aims() ? (o.target - o.pos).normalized() : Vec3(0, 0, -1);
        Vec3 u, v;
        planeBasis(aim, u, v);
        if (o.kind == SceneObject::SpawnPoint) {
            // A player's size where they come in: a ring on the ground, a figure 1.8 m tall, an arrow the way they face.
            Vec3 face = o.target - o.pos;
            face.z = 0;
            face = face.length2() < 1e-12 ? Vec3(0, 1, 0) : face.normalized();
            const Vec3 side(face.y, -face.x, 0), up(0, 0, 1);
            circle(o.pos, Vec3(1, 0, 0), Vec3(0, 1, 0), 0.35, 28);
            pushLine(lines, o.pos, o.pos + up * 1.45, c);
            circle(o.pos + up * 1.62, face, up, 0.15, 16);
            circle(o.pos + up * 1.62, side, up, 0.15, 16);
            pushLine(lines, o.pos + up * 1.25 - side * 0.3, o.pos + up * 1.25 + side * 0.3, c);
            pushLine(lines, o.pos + up * 0.9 - side * 0.15, o.pos + up * 0.9 + side * 0.15, c);
            pushLine(lines, o.pos + up * 0.9 - side * 0.15, o.pos - side * 0.15, c);
            pushLine(lines, o.pos + up * 0.9 + side * 0.15, o.pos + side * 0.15, c);
            const Vec3 tip = o.pos + face * 0.9 + up * 0.02;
            pushLine(lines, o.pos + face * 0.35 + up * 0.02, tip, c);
            pushLine(lines, tip, tip - face * 0.2 + side * 0.12, c);
            pushLine(lines, tip, tip - face * 0.2 - side * 0.12, c);
        } else if (o.kind == SceneObject::ViewCamera) {
            // A small frustum in the camera's own axes.
            Vec3 right = aim.cross(Vec3(0, 0, 1));
            right = right.length2() < 1e-9 ? u : right.normalized();
            const Vec3 up = right.cross(aim);
            const double depth = px * 34;
            const double h = std::tan(o.fov * 0.5 * kPi / 180) * depth, w = h * 16.0 / 9.0;
            const Vec3 e = o.pos + aim * depth;
            const Vec3 k[4] = {e - right * w - up * h, e + right * w - up * h, e + right * w + up * h, e - right * w + up * h};
            for (int j = 0; j < 4; ++j) {
                pushLine(lines, o.pos, k[j], c);
                pushLine(lines, k[j], k[(j + 1) % 4], c);
            }
            pushLine(lines, e + up * (h * 1.1) - right * (w * 0.3), e + up * (h * 1.5), c);
            pushLine(lines, e + up * (h * 1.5), e + up * (h * 1.1) + right * (w * 0.3), c);
        } else {
            const double r = px * 9;
            circle(o.pos, Vec3(1, 0, 0), Vec3(0, 1, 0), r);
            circle(o.pos, Vec3(1, 0, 0), Vec3(0, 0, 1), r);
            circle(o.pos, Vec3(0, 1, 0), Vec3(0, 0, 1), r);
            if (o.kind == SceneObject::PointLight) {
                for (int s = 0; s < 3; ++s) {
                    Vec3 d;
                    d[s] = 1;
                    pushLine(lines, o.pos + d * (r * 1.3), o.pos + d * (r * 2), c);
                    pushLine(lines, o.pos - d * (r * 1.3), o.pos - d * (r * 2), c);
                }
            } else if (o.kind == SceneObject::SpotLight) {
                const double dist = (o.target - o.pos).length();
                const double cr = std::tan(std::clamp(o.coneAngle, 1.0, 170.0) * 0.5 * kPi / 180) * dist;
                circle(o.target, u, v, cr, 32);
                for (int s = 0; s < 4; ++s) {
                    const double t = s * kPi * 0.5;
                    pushLine(lines, o.pos, o.target + (u * std::cos(t) + v * std::sin(t)) * cr, c);
                }
            } else {   // parallel rays
                for (int s = 0; s < 4; ++s) {
                    const double t = s * kPi * 0.5;
                    const Vec3 start = o.pos + (u * std::cos(t) + v * std::sin(t)) * r;
                    pushLine(lines, start, start + aim * (px * 40), c);
                }
            }
        }
        if (sel && o.aims()) pushLine(dashed, o.pos, o.target, c);
    }
    Over over;
    over.depthTest = false;
    drawLines(lines, cam, 1.3f, Dash::None, dpr, over);
    drawLines(dashed, cam, 1.0f, Dash::Dashed, dpr, over);
}

// The GPU's own ray tracing: each mesh's structure built once (again when it changes; its corners within RayScene::kSeal
// of each other welded, so that no crack between faces lets light through), its triangles' colours and normals in a
// table (hwTris_), the scene placed again when anything moves.
void SceneRenderer::uploadHwRays(const Casters& casters) {
    for (auto& [k, m] : hwMeshes_) m.used = false;
    bool tableChanged = false;
    for (const auto& [g, xf] : casters) {
        HwMesh& m = hwMeshes_[g];
        m.used = true;
        const uint64_t rev = g->geomRevision * 1000003ull ^ g->matRevision;
        if (m.made && m.rev == rev) continue;
        m.made = true, m.rev = rev;
        if (m.accel) dev_.destroy(m.accel);
        m.accel = {};
        m.table.clear();
        tableChanged = true;
        const auto& colors = albedoOf(*g);
        // the corners welded: each to the first within the seal of it (a grid of cells that size, neighbours looked in)
        const double cell = RayScene::kSeal;
        std::unordered_map<uint64_t, std::vector<Vec3>> grid;
        auto key = [](int64_t x, int64_t y, int64_t z) {
            return (uint64_t(x & 0x1FFFFF) << 42) | (uint64_t(y & 0x1FFFFF) << 21) | uint64_t(z & 0x1FFFFF);
        };
        auto weld = [&](Vec3 p) {
            const int64_t cx = (int64_t)std::floor(p.x / cell), cy = (int64_t)std::floor(p.y / cell), cz = (int64_t)std::floor(p.z / cell);
            for (int64_t dx = -1; dx <= 1; ++dx)
                for (int64_t dy = -1; dy <= 1; ++dy)
                    for (int64_t dz = -1; dz <= 1; ++dz) {
                        auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                        if (it == grid.end()) continue;
                        for (const Vec3& q : it->second)
                            if ((q - p).dot(q - p) <= cell * cell) return q;
                    }
            grid[key(cx, cy, cz)].push_back(p);
            return p;
        };
        std::vector<float> tris;
        for (size_t f = 0; f < g->faceTris.size(); ++f) {
            const auto& list = g->faceTris[f];
            const std::array<float, 3> c = f < colors.size() ? colors[f] : std::array<float, 3>{0.6f, 0.6f, 0.6f};
            for (size_t i = 0; i + 9 <= list.size(); i += 9) {
                Vec3 v[3];
                for (int k = 0; k < 3; ++k) v[k] = weld(Vec3(list[i + 3 * k], list[i + 3 * k + 1], list[i + 3 * k + 2]));
                const Vec3 n = (v[1] - v[0]).cross(v[2] - v[0]);
                if (n.dot(n) < 1e-24) continue;   // (welded flat)
                const Vec3 nn = n.normalized();
                for (int k = 0; k < 3; ++k) tris.insert(tris.end(), {(float)v[k].x, (float)v[k].y, (float)v[k].z});
                m.table.insert(m.table.end(), {c[0], c[1], c[2], 0.f, (float)nn.x, (float)nn.y, (float)nn.z, 0.f});
            }
        }
        if (!tris.empty()) m.accel = dev_.createMeshAccel(tris.data(), tris.size() / 9);
        if (!m.accel) m.table.clear();
    }
    for (auto it = hwMeshes_.begin(); it != hwMeshes_.end();) {
        if (it->second.used) {
            ++it;
            continue;
        }
        if (it->second.accel) dev_.destroy(it->second.accel);
        it = hwMeshes_.erase(it);
        tableChanged = true;
    }
    if (tableChanged || !hwTris_) {
        std::vector<float> table;
        for (auto& [k, m] : hwMeshes_) {
            m.base = uint32_t(table.size() / 8);
            table.insert(table.end(), m.table.begin(), m.table.end());
        }
        const size_t texels = std::max<size_t>(1, table.size() / 4);
        const int rows = int((texels + kRtWidth - 1) / kRtWidth);
        const int width = rows > 1 ? kRtWidth : int(texels);
        table.resize(size_t(width) * size_t(rows) * 4, 0.0f);
        if (hwTris_) dev_.destroy(hwTris_);
        gpu::TextureDesc d;
        d.width = width, d.height = rows;
        d.format = Format::RGBA32F;
        hwTris_ = dev_.createTexture(d, table.data());
        hwSceneKey_ = 0;
    }
    // the scene: placed again when anything moved
    uint64_t key = castersKey(casters, Mat4()) ^ 0x5bd1e995ull;
    if (key == hwSceneKey_ && hwScene_) return;
    hwSceneKey_ = key;
    std::vector<gpu::AccelInstance> inst;
    inst.reserve(casters.size());
    hwCount_ = 0;
    Vec3 mn(1e300, 1e300, 1e300), mx(-1e300, -1e300, -1e300);
    for (const auto& [g, xf] : casters) {
        auto it = hwMeshes_.find(g);
        if (it == hwMeshes_.end() || !it->second.accel) continue;
        gpu::AccelInstance a;
        a.mesh = it->second.accel;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) a.transform[r * 4 + c] = (float)xf.at(r, c);
        a.custom = it->second.base;
        inst.push_back(a);
        ++hwCount_;
        if (g->bany)
            for (int k = 0; k < 8; ++k) {
                const Vec3 p = xf.transformPoint(Vec3((k & 1) ? g->bmax.x : g->bmin.x, (k & 2) ? g->bmax.y : g->bmin.y, (k & 4) ? g->bmax.z : g->bmin.z));
                for (int a2 = 0; a2 < 3; ++a2) mn[a2] = std::min(mn[a2], p[a2]), mx[a2] = std::max(mx[a2], p[a2]);
            }
    }
    if (hwScene_) dev_.destroy(hwScene_);
    hwScene_ = dev_.createSceneAccel(inst);
    rtRadius_ = mx.x >= mn.x ? std::max(0.01, (mx - mn).length() * 0.5) : 1.0;
    rtEps_ = std::clamp(rtRadius_ * 5e-5, 1e-4, 0.02);
}

bool SceneRenderer::rtEmpty() const { return hwRays_ ? (!hwScene_ || hwCount_ == 0) : rayScene_.empty(); }

void SceneRenderer::uploadRayScene(const Casters& casters) {
    if (hwRays_) {
        uploadHwRays(casters);
        return;
    }
    for (const auto& [g, xf] : casters)
        rayScene_.setMesh(g, g->geomRevision * 1000003ull ^ g->matRevision, g->faceTris, &albedoOf(*g));
    rayScene_.endMeshes();
    rayScene_.clearInstances();
    for (const auto& [g, xf] : casters) rayScene_.addInstance(g, xf);
    rayScene_.buildTop();
    auto upload = [&](int k, const std::vector<float>& data) {
        const size_t texels = std::max<size_t>(1, data.size() / 4);
        const int rows = int((texels + kRtWidth - 1) / kRtWidth);
        const int width = rows > 1 ? kRtWidth : int(texels);
        std::vector<float> padded(size_t(width) * size_t(rows) * 4, 0.0f);
        std::copy(data.begin(), data.end(), padded.begin());
        if (rtTex_[k]) dev_.destroy(rtTex_[k]);
        gpu::TextureDesc d;
        d.width = width, d.height = rows;
        d.format = Format::RGBA32F;
        rtTex_[k] = dev_.createTexture(d, padded.data());
    };
    if (rtUploadedRev_ != rayScene_.meshDataRevision()) {
        upload(0, rayScene_.nodes());
        upload(1, rayScene_.tris());
        rtUploadedRev_ = rayScene_.meshDataRevision();
    }
    std::vector<float> scene = rayScene_.top();
    rtInstBase_ = (int)(scene.size() / 4);
    scene.insert(scene.end(), rayScene_.instances().begin(), rayScene_.instances().end());
    upload(2, scene);
    rtRadius_ = rayScene_.radius();
    rtEps_ = std::clamp(rtRadius_ * 5e-5, 1e-4, 0.02);
}

void SceneRenderer::drawShadowCasters(gpu::Texture depth, int size, const Mat4& vp, const Casters& casters, bool cards) {
    gpu::Pass pass;
    pass.depth = depth;   // (a depth texture alone)
    pass.clearColor = false;
    pass.viewport[2] = pass.viewport[3] = size;
    dev_.beginPass(pass);
    depthBias_[0] = 4, depthBias_[1] = 2;
    // (only what is in the map's square: a chunk whose box is wholly to one side of it casts nothing there)
    auto outside = [&](const Vec3& mn, const Vec3& mx, const Mat4& m) {
        int left = 0, right = 0, below = 0, above = 0;
        for (int i = 0; i < 8; ++i) {
            const Vec3 p = (vp * m).transformPoint(Vec3((i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : mn.z));
            left += p.x < -1, right += p.x > 1, below += p.y < -1, above += p.y > 1;
        }
        return left == 8 || right == 8 || below == 8 || above == 8;
    };
    for (const auto& [g, xf] : casters) {
        if (g->bany && outside(g->bmin, g->bmax, xf)) continue;
        for (const MeshChunk& c : g->chunks) {
            if (!c.vbo) continue;
            if (g->chunks.size() > 1 && c.bany && outside(c.bmin, c.bmax, xf)) continue;
            for (const Batch& b : c.batches)
                if (!b.transparent && !b.paint && !b.shell && !b.cutout && !b.mask) drawBatchDepth(b, {c.vbo, c.ibo}, vp, xf, Cull::None);
        }
    }
    if (cards) {   // (after the rest: one pipeline for them all)
        State s;
        s.color = Format::None, s.depth = Format::Depth32F;
        s.bias = true;
        const gpu::Pipeline p = pipeline(cardDepth_, s);
        bool bound = false;
        for (const auto& [g, xf] : casters) {
            if (!p || (g->bany && outside(g->bmin, g->bmax, xf))) continue;
            for (const MeshChunk& c : g->chunks) {
                if (!c.vbo || (g->chunks.size() > 1 && c.bany && outside(c.bmin, c.bmax, xf))) continue;
                for (const Batch& b : c.batches) {
                    if (b.surfaceKind != 2 || b.transparent || b.mask) continue;
                    if (!bound) use(p), bound = true;
                    setMat(dev_, "uMVP", vp * xf);
                    setMat(dev_, "uModel", xf);
                    setNormalMatrix(dev_, xf);
                    dev_.cull(Cull::None);
                    dev_.frontFace(xf.det3() < 0);
                    dev_.depthBias(depthBias_[0], depthBias_[1]);
                    drawBatch(b, {c.vbo, c.ibo});
                }
            }
        }
    }
    depthBias_[0] = depthBias_[1] = 1;
    dev_.endPass();
}

void SceneRenderer::renderShadowMap(const Casters& casters, const Vec3& mn, const Vec3& mx) {
    // Orthographic sun view fitted around the model's bounding sphere; the depth range reaches down to the ground
    // plane so ground shadows are covered.
    Vec3 c = (mn + mx) * 0.5;
    double r = std::max((mx - mn).length() * 0.5, 0.5);
    double below = std::max(0.0, c.z + r) / std::max(lightDir_.z, 0.1);   // centre to ground along the light
    Mat4 view = Mat4::lookAt(c + lightDir_ * (r * 2), c, Vec3(0, 0, 1));
    lightVP_ = Mat4::ortho(-r, r, -r, r, r * 0.5, r * 3 + below) * view;
    if (shadowMade_ != shadowSize_) {   // (its size changed: made again)
        if (shadowTex_) dev_.destroy(shadowTex_);
        gpu::TextureDesc sd;
        sd.width = sd.height = shadowSize_;
        sd.format = Format::Depth32F;
        sd.target = true;
        shadowTex_ = dev_.createTexture(sd);
        shadowMade_ = shadowSize_, shadowKey_ = 0;
    }
    shadowBias_ = 2 * r / shadowMade_ * 1.5;
    const uint64_t key = castersKey(casters, lightVP_);
    if (key == shadowKey_) return;   // (as it was drawn last)
    drawShadowCasters(shadowTex_, shadowMade_, lightVP_, casters);
    shadowKey_ = key;
}

bool SceneRenderer::ensureNearShadowMap() {
    if (nearTex_ && nearMade_ == nearSize_) return true;
    if (nearTex_) dev_.destroy(nearTex_);
    nearMade_ = nearSize_, nearKey_ = 0;
    gpu::TextureDesc d;
    d.width = d.height = nearSize_;
    d.format = Format::Depth32F;
    d.target = true;
    nearTex_ = dev_.createTexture(d);
    return (bool)nearTex_;
}

void SceneRenderer::renderNearShadowMap(const Casters& casters, const Camera& cam, const Vec3& mn, const Vec3& mx, double radius) {
    nearOn_ = false;
    if (!ensureNearShadowMap()) return;
    // The area around the camera, a little ahead of it, in the sun's view.
    const double R = std::clamp(radius, 2.0, 500.0);
    const Vec3 focus = cam.eye + cam.forward() * (R * 0.45);
    Mat4 view = Mat4::lookAt(Vec3(), -lightDir_, std::fabs(lightDir_.z) > 0.99 ? Vec3(0, 1, 0) : Vec3(0, 0, 1));
    // Snap the centre to whole map texels so the shadows do not shimmer as the camera moves; and to steps of a
    // twentieth of its reach, so that it is drawn again only every so many metres (castersKey), not every frame
    // (both eyes of a headset share it too)
    Vec3 lc = view.transformPoint(focus);
    const double texel = 2 * R / nearMade_;
    const double snap = texel * std::max(1.0, std::ceil(R * 0.05 / texel));
    lc.x = std::floor(lc.x / snap) * snap;
    lc.y = std::floor(lc.y / snap) * snap;
    // Depth range: everything of the model (and the ground) that can cast onto the area, along the light.
    double zmin = 1e300, zmax = -1e300;
    for (int i = 0; i < 8; ++i) {
        const Vec3 corner((i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : std::min(mn.z, 0.0));
        const double z = view.transformPoint(corner).z;
        zmin = std::min(zmin, z);
        zmax = std::max(zmax, z);
    }
    const double groundZ = view.transformPoint(Vec3(focus.x, focus.y, 0)).z;
    zmin = std::min({zmin, lc.z - R, groundZ - R});
    zmax = std::max({zmax, lc.z + R, groundZ + R});
    // View looks down -z: near/far are the negated z range.
    const Mat4 proj = Mat4::ortho(lc.x - R, lc.x + R, lc.y - R, lc.y + R, -zmax - 1.0, -zmin + 1.0);
    nearVP_ = proj * view;
    nearBias_ = texel * 1.5;
    // Penumbra: the sun's disc (about 0.53°, a little wider looks natural) widens the shadow edge by tan(angle) per
    // meter between caster and receiver; in map uv per unit of stored depth.
    const double depthRange = (-zmin + 1.0) - (-zmax - 1.0);
    penumbra_ = depthRange * std::tan(0.75 * kPi / 180) / (2 * R);
    shadowSearch_ = 12.0 * std::tan(0.75 * kPi / 180) / (2 * R);   // casters up to 12 m above the receiver
    nearOn_ = true;
    const uint64_t key = castersKey(casters, nearVP_);
    if (key == nearKey_) return;   // (as it was drawn last)
    drawShadowCasters(nearTex_, nearMade_, nearVP_, casters, true);
    nearKey_ = key;
}

bool SceneRenderer::ensureMultisample(int w, int h, int samples) {
    if (msColor_ && msDepth_ && msW_ == w && msH_ == h && msSamples_ == samples) return true;
    freeMultisample();
    gpu::TextureDesc d;
    d.width = w, d.height = h, d.target = true, d.samples = samples;
    msColor_ = dev_.createTexture(d);
    d.format = Format::Depth32F;
    msDepth_ = dev_.createTexture(d);
    msW_ = w, msH_ = h, msSamples_ = samples;
    if (!msColor_ || !msDepth_ || dev_.describe(msColor_).samples < 2) {
        freeMultisample();
        msW_ = w, msH_ = h, msSamples_ = samples;   // (not tried again each frame)
        return false;
    }
    return true;
}

void SceneRenderer::freeMultisample() {
    if (msColor_) dev_.destroy(msColor_);
    if (msDepth_) dev_.destroy(msDepth_);
    msColor_ = msDepth_ = {};
    msW_ = msH_ = msSamples_ = 0;
}

void SceneRenderer::freeAoTargets() {
    if (aoDepthTex_) dev_.destroy(aoDepthTex_);
    if (aoTex_) dev_.destroy(aoTex_);
    aoDepthTex_ = aoTex_ = {};
    aoW_ = aoH_ = 0;
}

bool SceneRenderer::ensureAoTargets(int w, int h) {
    if (aoDepthTex_ && aoTex_ && aoW_ == w && aoH_ == h) return true;
    freeAoTargets();
    gpu::TextureDesc d;
    d.width = w, d.height = h;
    d.target = true;
    d.format = Format::Depth32F;
    aoDepthTex_ = dev_.createTexture(d);
    d.format = Format::R8;
    aoTex_ = dev_.createTexture(d);
    aoW_ = w, aoH_ = h;
    if (!aoDepthTex_ || !aoTex_) freeAoTargets();
    return (bool)aoDepthTex_;
}

bool SceneRenderer::renderSceneDepth(const Casters& meshes, const Camera& cam) {
    if (!ensureAoTargets(vpW_, vpH_)) return false;
    gpu::Pass pass;
    pass.depth = aoDepthTex_;
    pass.clearColor = false;
    pass.viewport[2] = vpW_, pass.viewport[3] = vpH_;
    dev_.beginPass(pass);
    depthBias_[0] = depthBias_[1] = 0;   // (as the faces are: what ambient occlusion reads is where they are)
    for (const auto& [g, xf] : meshes)
        for (const MeshChunk& c : g->chunks) {
            if (!c.vbo) continue;
            for (const Batch& b : c.batches)
                if (!b.transparent && !b.paint && !b.shell && !b.cutout && !b.mask)
                    drawBatchDepth(b, {c.vbo, c.ibo}, cam.viewProjection(), xf, culling_ ? Cull::Back : Cull::None);
        }
    dev_.endPass();
    return true;
}

void SceneRenderer::computeAmbientOcclusion(const Camera& cam) {
    gpu::Pass pass;
    pass.color = aoTex_;
    pass.clearColor = false;
    pass.clearDepth = false;
    pass.viewport[2] = vpW_, pass.viewport[3] = vpH_;
    dev_.beginPass(pass);
    State s;
    s.color = Format::R8, s.depth = Format::None;
    s.depthTest = s.depthWrite = false;
    gpu::Pipeline p = pipeline(ao_, s);
    if (p) {
        use(p);
        const Mat4 proj = cam.projection();
        setMat(dev_, "uProj", proj);
        setMat(dev_, "uInvProj", proj.inverted());
        dev_.uniform1("uRadius", (float)std::clamp(cam.distance() * 0.04, 0.01, 5.0));
        const float texel[2] = {1.0f / vpW_, 1.0f / vpH_};
        dev_.uniform("uTexel", texel, 2);
        dev_.uniform1("uFar", 0.0f);
        dev_.texture("uDepth", aoDepthTex_, kClampNearest);
        fullScreen();
    }
    dev_.endPass();
}

void SceneRenderer::blendAmbientOcclusion(const Camera& cam) {
    State s;
    s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
    s.depthTest = s.depthWrite = false;
    s.blend = Blend::Multiply;
    gpu::Pipeline p = pipeline(aoBlend_, s);
    if (!p) return;
    use(p);
    setMat(dev_, "uInvProj", cam.projection().inverted());
    const float texel[2] = {1.0f / vpW_, 1.0f / vpH_};
    dev_.uniform("uTexel", texel, 2);
    dev_.uniform1("uStrength", 0.85f);
    dev_.texture("uDepth", aoDepthTex_, kClampNearest);
    dev_.texture("uAo", aoTex_, kClampNearest);
    fullScreen();
}

void SceneRenderer::drawLightRays(const Camera& cam, const RenderStyle& st) {
    if (st.lightRays <= 0.001 || !aoDepthTex_) return;
    State s;
    s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
    s.depthTest = s.depthWrite = false;
    s.blend = Blend::Additive;   // (light added; the frame stays opaque)
    gpu::Pipeline p = pipeline(volume_, s);
    if (!p) return;
    if (use(p)) setFrameUniforms();
    setMat(dev_, "uInvVP", cam.viewProjection().inverted());
    setVec3(dev_, "uEye", cam.eye);
    dev_.uniform1("uDensity", (float)(0.015 * st.lightRays));
    dev_.uniform1("uLampDensity", (float)(0.35 * st.lightRays));
    dev_.uniform1("uMaxDist", (float)std::clamp(rtRadius_ * 3.0, 20.0, 60.0));   // (beams near: kVolumeMain)
    dev_.uniformInt("uSunShafts", shadowsOn_ && sunOn_ && lightDir_.z > 0.02);
    setVec3(dev_, "uSunCol", sunColor_);
    dev_.uniformInt("uVolLights", std::min(lightCount_, 4));
    dev_.texture("uDepth", aoDepthTex_, kClampNearest);
    fullScreen();
}

void SceneRenderer::collectEdges(const Mesh& m, const Mat4& model, const Document& doc, const Camera& cam, const Preview& preview,
                                 bool active, bool faded, EdgeLists& out, bool solid, const std::vector<Id>* only) {
    const RenderStyle& st = doc.style;
    const bool identity = model.isIdentity();
    const bool persp = cam.perspective;
    const Vec3 eye = cam.eye, fwd = cam.forward();
    auto facing = [&](Id f, const Vec3& p) {
        Vec3 viewDir = persp ? (eye - p) : -fwd;
        Vec3 n = identity ? m.faces[f].normal : transformCovector(model, m.faces[f].normal);
        return n.dot(viewDir) > 0;
    };
    const bool drawEdges = st.edges || st.faceStyle == RenderStyle::Wireframe;
    // Nothing of this mesh would be drawn: no edges, no hidden ones, no selection.
    const bool anySelected = active && (!doc.selection.edges.empty() || !preview.highlightEdges.empty());
    if (!drawEdges && !st.showHidden && !anySelected) return;
    const Color edgeColor = SceneRenderer::edgeColor(st, solid, faded);
    const size_t count = only ? only->size() : m.edges.size();
    for (size_t i = 0; i < count; ++i) {
        const Id e = only ? (*only)[i] : (Id)i;
        const Edge& E = m.edges[e];
        if (!E.alive) continue;
        const Vec3 a = identity ? m.pos(E.v[0]) : model.transformPoint(m.pos(E.v[0]));
        const Vec3 b = identity ? m.pos(E.v[1]) : model.transformPoint(m.pos(E.v[1]));
        bool isSel = active && (doc.selection.edges.count(e) || preview.highlightEdges.count(e));
        bool isProfile = false;   // (the silhouette)
        int nf = 0;
        Id f0 = kNone, f1 = kNone;
        for (Id f : m.edgeFaces(e)) {
            if (!m.faces[f].alive || m.faces[f].hidden) continue;
            if (nf == 0) f0 = f; else if (nf == 1) f1 = f;
            ++nf;
        }
        Vec3 mid = (a + b) * 0.5;
        if (culling_ && nf > 0 && !isSel) {
            // Every face of this edge is culled: it would hang in empty space.
            bool anyFront = false;
            for (Id f : m.edgeFaces(e))
                if (m.faces[f].alive && !m.faces[f].hidden && facing(f, mid)) anyFront = true;
            if (!anyFront) continue;
        }
        if (nf == 1) isProfile = true;
        else if (nf == 2) isProfile = facing(f0, mid) != facing(f1, mid);
        if (st.faceStyle == RenderStyle::Wireframe) isProfile = false;

        std::vector<float>& normal = faded ? out.faded : out.normal;
        std::vector<float>& profile = faded ? out.fadedProfile : out.profile;
        if (E.hidden || E.soft) {
            if (isSel) pushLine(out.selected, a, b, Color::rgb8(0, 0, 255));
            else if (st.profiles && isProfile && E.soft && !E.hidden && drawEdges) pushLine(profile, a, b, edgeColor);
            else if (st.showHidden && !faded) pushLine(out.hidden, a, b, Color::rgb8(110, 110, 110));
            continue;
        }
        if (isSel) {
            pushLine(out.selected, a, b, Color::rgb8(0, 0, 255));
            continue;
        }
        if (!drawEdges) continue;
        if (st.profiles && isProfile) pushLine(profile, a, b, edgeColor);
        else pushLine(normal, a, b, edgeColor);
    }
}

Color SceneRenderer::edgeColor(const RenderStyle& st, bool solid, bool faded) {
    Color c = st.edgeColor;
    if (solid) c = Color::rgb8(0, 150, 60);   // (a solid component, View > Edge Style > Highlight Solids)
    // Faded geometry keeps its edges, just dimmer than the open component's.
    if (faded) c = Color(c.r * 0.5f + 0.42f, c.g * 0.5f + 0.42f, c.b * 0.5f + 0.42f, 0.9f);
    return c;
}

// A mesh's edges put on the GPU, once for each change of its shape (what is seen of them each frame, the shader tells).
void SceneRenderer::sendEdges(MeshGpu& g, const Mesh& m) {
    if (g.edgeRevision == g.geomRevision) return;
    g.edgeRevision = g.geomRevision;
    g.edgeGroups.clear();
    g.oddEdges.clear();
    const size_t n = m.edges.size();
    if (n == 0) return;
    m.edgeFaces(0);   // (the adjacency made now: it is only read below, by several threads)
    constexpr size_t kBlock = 16384;
    const size_t blocks = (n + kBlock - 1) / kBlock;
    const size_t groups = g.chunks.size() + 1;   // (the last: edges of no face)
    constexpr uint32_t kDead = UINT32_MAX;
    std::vector<uint32_t> bin(n, kDead);   // class * groups + group
    std::vector<uint8_t> kind(n, 0);
    auto facesOf = [&](Id e, Id f[2]) {
        int nf = 0;
        for (Id q : m.edgeFaces(e)) {
            if (!m.faces[q].alive || m.faces[q].hidden) continue;
            if (nf < 2) f[nf] = q;
            ++nf;
        }
        return nf;
    };
    parallelFor(blocks, [&](size_t b) {
        for (size_t e = b * kBlock; e < std::min(n, (b + 1) * kBlock); ++e) {
            const Edge& E = m.edges[e];
            if (!E.alive) continue;
            Id f[2] = {kNone, kNone};
            const int nf = facesOf((Id)e, f);
            // (two faces lying exactly the same way are never one towards the eye and one away)
            const Vec3 a = nf == 2 ? m.faces[f[0]].normal : Vec3(), z = nf == 2 ? m.faces[f[1]].normal : Vec3();
            const bool outline = nf == 1 || (nf == 2 && !(a.x == z.x && a.y == z.y && a.z == z.z));
            const int cls = E.hidden || (E.soft && !outline) ? EdgeUnseen : E.soft ? EdgeSoft : outline ? EdgeSharp : EdgeFlat;
            const int chunk = f[0] != kNone && f[0] < (Id)g.faceChunk.size() ? g.faceChunk[f[0]] : -1;
            bin[e] = uint32_t(size_t(cls) * groups + (chunk >= 0 ? size_t(chunk) : groups - 1));
            kind[e] = uint8_t(std::min(nf, 3) | (E.soft ? 4 : 0) | (E.hidden ? 8 : 0));
        }
    });
    std::vector<uint32_t> start(4 * groups + 1, 0);
    for (size_t e = 0; e < n; ++e) {
        if (bin[e] == kDead) continue;
        ++start[bin[e] + 1];
        if ((kind[e] & 3) == 3) g.oddEdges.push_back((Id)e);
    }
    for (size_t k = 0; k < 4 * groups; ++k) start[k + 1] += start[k];
    std::vector<uint32_t> at(n);
    {
        std::vector<uint32_t> next(start.begin(), start.end() - 1);
        for (size_t e = 0; e < n; ++e)
            if (bin[e] != kDead) at[e] = next[bin[e]]++;
    }
    std::vector<float> data(size_t(start.back()) * kEdgeStride);
    if (data.empty()) return;
    parallelFor(blocks, [&](size_t b) {
        for (size_t e = b * kBlock; e < std::min(n, (b + 1) * kBlock); ++e) {
            if (bin[e] == kDead) continue;
            Id f[2] = {kNone, kNone};
            facesOf((Id)e, f);
            const Vec3 v[4] = {m.pos(m.edges[e].v[0]), m.pos(m.edges[e].v[1]), f[0] != kNone ? m.faces[f[0]].normal : Vec3(),
                               f[1] != kNone ? m.faces[f[1]].normal : Vec3()};
            float* d = &data[size_t(at[e]) * kEdgeStride];
            for (const Vec3& p : v) *d++ = (float)p.x, *d++ = (float)p.y, *d++ = (float)p.z;
            *d++ = kind[e], *d++ = (float)e;   // (whole up to 16 million)
        }
    });
    g.edgeGroups.resize(groups);
    parallelFor(groups, [&](size_t k) {
        MeshGpu::EdgeGroup& q = g.edgeGroups[k];
        q.mn = Vec3(1e300, 1e300, 1e300), q.mx = Vec3(-1e300, -1e300, -1e300);
        for (size_t c = 0; c < 4; ++c) {
            const uint32_t lo = start[c * groups + k], hi = start[c * groups + k + 1];
            q.first[c] = (int)lo, q.count[c] = int(hi - lo);
            for (uint32_t i = lo; i < hi; ++i)
                for (int j = 0; j < 6; ++j) {
                    const double x = data[size_t(i) * kEdgeStride + size_t(j)];
                    q.mn[j % 3] = std::min(q.mn[j % 3], x), q.mx[j % 3] = std::max(q.mx[j % 3], x);
                }
        }
    });
    if (g.edges) dev_.updateBuffer(g.edges, data.data(), data.size() * sizeof(float));
    else g.edges = dev_.createBuffer(data.data(), data.size() * sizeof(float));
}

void SceneRenderer::sendSelectedEdges(const Mesh& m, const std::set<Id>& selected, const std::set<Id>& lit) {
    uint64_t key = 1469598103934665603ull ^ m.edges.size();
    for (const std::set<Id>* s : {&selected, &lit})
        for (Id e : *s) key = (key ^ uint64_t(uint32_t(e))) * 1099511628211ull;
    key |= 1;
    if (key == selectedKey_) return;
    selectedKey_ = key;
    const int rows = std::max(1, int((m.edges.size() + kSelectedWidth - 1) / kSelectedWidth));
    std::vector<uint8_t> on(size_t(rows) * kSelectedWidth, 0);
    for (const std::set<Id>* s : {&selected, &lit})
        for (Id e : *s)
            if (e >= 0 && size_t(e) < on.size()) on[size_t(e)] = 255;
    if (selectedEdges_ && selectedRows_ != rows) dev_.destroy(selectedEdges_), selectedEdges_ = {};
    if (selectedEdges_) {
        dev_.updateTexture(selectedEdges_, on.data());
    } else {
        gpu::TextureDesc d;
        d.width = kSelectedWidth, d.height = rows;
        d.format = Format::R8;
        selectedEdges_ = dev_.createTexture(d, on.data());
        selectedRows_ = rows;
    }
}

void SceneRenderer::drawEdges(const EdgeLists& el, EdgePass pass, bool faded, const RenderStyle& st, const Camera& cam, float width,
                              Dash dash, double dpr, const Over& o) {
    const bool outline = st.profiles && st.faceStyle != RenderStyle::Wireframe;
    if (el.kept.empty() || (pass == EdgePass::Profile && !outline)) return;
    // what may be drawn in the pass, by class (each with the next: one run when all of them are in view)
    int from = EdgeFlat, to = EdgeUnseen;
    if (pass == EdgePass::Normal) to = EdgeSharp;
    else if (pass == EdgePass::Profile) from = EdgeSharp, to = EdgeSoft;
    else if (pass == EdgePass::Hidden) from = EdgeSoft;
    State s;
    s.color = targetColor_, s.depth = targetDepth_, s.samples = targetSamples_;
    s.depthTest = o.depthTest, s.depthWrite = o.depthWrite, s.compare = o.compare;
    s.blend = o.blend ? Blend::Alpha : Blend::None;
    gpu::Pipeline p;
    // (a line is some pixels wide: one just out of the view reaches into it)
    Mat4 wider;
    wider.at(0, 0) = 1.0 / (1.0 + 16.0 * dpr / vpW_), wider.at(1, 1) = 1.0 / (1.0 + 16.0 * dpr / vpH_);
    for (const EdgeDraw& d : el.kept) {
        if (d.faded != faded || (pass == EdgePass::Selected && !d.active) || !d.g->edges) continue;
        const Mat4 mvp = cam.viewProjection() * d.model;
        const Mat4 seen = wider * mvp;
        std::vector<std::pair<int, int>> runs;
        std::vector<char> in(d.g->edgeGroups.size());
        for (size_t k = 0; k < in.size(); ++k) {
            const MeshGpu::EdgeGroup& q = d.g->edgeGroups[k];
            in[k] = q.mn.x <= q.mx.x && !outsideBox(q.mn, q.mx, seen);
        }
        for (int c = from; c <= to; ++c)
            for (size_t k = 0; k < in.size(); ++k) {
                const MeshGpu::EdgeGroup& q = d.g->edgeGroups[k];
                if (q.count[c] == 0 || !in[k]) continue;
                if (!runs.empty() && runs.back().first + runs.back().second == q.first[c]) runs.back().second += q.count[c];
                else runs.push_back({q.first[c], q.count[c]});
            }
        if (runs.empty()) continue;
        if (!p) {
            p = pipeline(edge_, s);
            if (!p) return;
            use(p);
            const float vp[2] = {(float)vpW_, (float)vpH_};
            dev_.uniform("uViewport", vp, 2);
            dev_.uniform1("uWidth", (float)(width * dpr));
            dev_.uniformInt("uDash", (int)dash);
            dev_.uniform1("uDpr", (float)dpr);
            dev_.uniformInt("uPass", (int)pass);
            dev_.uniformInt("uOutline", outline);
            dev_.uniformInt("uSoftOutline", st.edges || st.faceStyle == RenderStyle::Wireframe);
            dev_.uniformInt("uCulled", culling_);
            dev_.vertices(edgeCorners_);
        }
        setMat(dev_, "uMVP", mvp);
        const Mat4 inv = d.model.inverted();
        const Vec3 eye = cam.perspective ? inv.transformPoint(cam.eye) : inv.transformDir(-cam.forward()).normalized();
        dev_.uniform4("uEye", (float)eye.x, (float)eye.y, (float)eye.z, cam.perspective ? 1.0f : 0.0f);
        setColor(dev_, "uColor", pass == EdgePass::Selected ? Color::rgb8(0, 0, 255) : pass == EdgePass::Hidden ? Color::rgb8(110, 110, 110) : d.color);
        const bool sel = d.active && selectedEdges_ && selectedKey_ != 0;
        dev_.uniformInt("uAnySelected", sel);
        dev_.texture("uSelected", sel ? selectedEdges_ : gpu::Texture{}, kClampNearest);
        dev_.instances(d.g->edges);
        for (const auto& [first, count] : runs) dev_.drawInstanced(0, 6, first, count);
    }
}

void SceneRenderer::render(const Document& doc, const Camera& cam, const Preview& preview, double dpr, const Target& target) {
    if (!initialized_) return;
    animated_ = false;
    frameDoc_ = &doc;
    streamUsed_ = 0;
    const ModelState& ms = doc.state;
    const RenderStyle& st = doc.style;
    vpW_ = std::max(1, (int)std::lround(cam.width * dpr));
    vpH_ = std::max(1, (int)std::lround(cam.height * dpr));
    targetColor_ = target.color ? dev_.describe(target.color).format : Format::RGBA8;
    targetDepth_ = target.color ? (target.depth ? dev_.describe(target.depth).format : Format::None) : Format::Depth32F;
    targetSamples_ = 1;
    // antialiasing: the frame drawn into multisampled targets (4 samples a pixel, as Forma's always were), averaged
    // into the target (or the screen) at the pass's end
    bool multi = false;
    if (st.antialiasing && dev_.maxSamples() > 1 && targetColor_ == Format::RGBA8) {
        int w = 0, h = 0;
        if (target.color) {
            const gpu::TextureDesc td = dev_.describe(target.color);
            w = td.width, h = td.height;
        } else {
            dev_.screenSize(w, h);
        }
        multi = w > 0 && h > 0 && ensureMultisample(w, h, std::min(4, dev_.maxSamples()));
        if (multi) targetDepth_ = Format::Depth32F, targetSamples_ = dev_.describe(msColor_).samples;
    }

    if (builtMatRevision_ != doc.materialsRevision) {
        syncTextures(doc);
        builtMatRevision_ = doc.materialsRevision;
    }
    for (auto it = defs_.begin(); it != defs_.end();) {   // definitions that no longer exist
        if (it->first >= (Id)ms.defs.size()) {
            freeMesh(it->second);
            it = defs_.erase(it);
        } else {
            ++it;
        }
    }

    // While a component is open, it is drawn normally and everything else (loose geometry and other instances) faded.
    const bool editing = ms.editing != kNone;
    const Id editDef = editing ? ms.instances[ms.editing].def : kNone;
    struct Placed {
        Id inst, def;
        Mat4 xf;
        bool active;
        bool seen = true;   // inside the view (else only a shadow caster)
        float reach = 0;    // detail's: drawn only this near (0: always)
        Id water = kNone;   // the body of water (func_water instance) it is part of
    };
    std::vector<Placed> placed;
    const Mat4 viewProj = cam.viewProjection();
    for (const PlacedInstance& p : placedInstances(ms))
        if (p.inst != ms.editing) {
            Placed q{p.inst, p.def, p.xf, p.active};
            if (ms.instances[p.inst].entity.water()) q.water = p.inst;
            else if (p.root >= 0 && ms.instances[p.root].entity.water()) q.water = p.root;
            const MeshGpu& mg = meshGpu(doc, p.def);
            if (detailReach_ && mg.bany &&
                (ms.instances[p.inst].entity.detail() || (p.root >= 0 && ms.instances[p.root].entity.detail()))) {
                q.reach = detailReachOf(mg.bmin, mg.bmax, p.xf);
                if (boxDistance(mg.bmin, mg.bmax, p.xf, cam.eye) > q.reach) continue;   // (beyond it: not drawn, nor its shadow)
            }
            q.seen = !outsideView(mg, p.xf, viewProj);
            placed.push_back(q);
        }
    const MeshGpu& activeGpu = meshGpu(doc, editDef);
    const MeshGpu* topGpu = editing ? &meshGpu(doc, kNone) : nullptr;   // (built before any pass)
    const Mesh& active = ms.activeMesh();
    // the edges of big meshes, on the GPU before any pass too, and which are selected
    const bool showsEdges = st.edges || st.faceStyle == RenderStyle::Wireframe;
    const bool anySelected = !doc.selection.edges.empty() || !preview.highlightEdges.empty();
    if (showsEdges || st.showHidden || anySelected) {
        auto send = [&](Id def, const Mesh& m) {
            if (m.edges.size() >= kEdgesKept) sendEdges(def == kNone ? top_ : defs_[def], m);
        };
        send(editDef, active);
        if (editing) send(kNone, ms.mesh);
        if (showsEdges || st.showHidden)
            for (const Placed& p : placed)
                if (p.seen) send(p.def, ms.defs[p.def].mesh);
    }
    if (anySelected && active.edges.size() >= kEdgesKept) sendSelectedEdges(active, doc.selection.edges, preview.highlightEdges);
    else selectedKey_ = 0;

    updateSun(st);
    updateLights(ms);
    culling_ = st.backfaceCulling && !st.xray && st.faceStyle != RenderStyle::Wireframe;
    shadowsOn_ = nearOn_ = rtOn_ = false;
    const bool solidStyle = st.faceStyle != RenderStyle::Wireframe && st.faceStyle != RenderStyle::HiddenLine;
    const bool cinematic = st.cinematic && solidStyle;
    Casters all{{&activeGpu, Mat4()}};
    if (topGpu) all.push_back({topGpu, Mat4()});
    for (const Placed& p : placed) all.push_back({&meshGpu(doc, p.def), p.xf});
    ++frame_;   // (the depth passes' pipelines take no frame uniforms)
    if (cinematic) {
        uploadRayScene(all);
        rtOn_ = !rtEmpty();
    }
    // the whole model's bounds: measured again only when something in it changed (every vertex of a big level and
    // every placement is milliseconds a frame)
    auto sceneBounds = [&](Vec3& mn, Vec3& mx) {
        const uint64_t key = castersKey(all, Mat4());
        if (key != boundsKey_) {
            boundsKey_ = key;
            Vec3 amn, amx;
            bool any = false, anyActive = false;
            modelBounds(ms, boundsMin_, boundsMax_, any, true);
            active.bounds(amn, amx, anyActive);
            if (anyActive) {
                if (!any) boundsMin_ = amn, boundsMax_ = amx;
                for (int k = 0; k < 3; ++k) boundsMin_[k] = std::min(boundsMin_[k], amn[k]), boundsMax_[k] = std::max(boundsMax_[k], amx[k]);
                any = true;
            }
            boundsAny_ = any;
        }
        mn = boundsMin_, mx = boundsMax_;
        return boundsAny_;
    };
    if ((st.shadows || cinematic) && lightDir_.z > 0.02 && solidStyle) {
        Vec3 mn, mx;
        const bool any = sceneBounds(mn, mx);
        if (any) {
            renderShadowMap(all, mn, mx);
            shadowsOn_ = true;
            if (softShadows_ || cinematic) {
                renderNearShadowMap(all, cam, mn, mx, nearShadowRadius_);
            } else {   // (grass cards: their shadows need the near map's fine texels)
                bool cards = false;
                for (const auto& [g, xf] : all) {
                    for (const MeshChunk& c : g->chunks) {
                        for (const Batch& b : c.batches)
                            if (b.surfaceKind == 2) {
                                cards = true;
                                break;
                            }
                        if (cards) break;
                    }
                    if (cards) break;
                }
                if (cards) renderNearShadowMap(all, cam, mn, mx, kGrassShadowReach);
            }
        }
    }
    // the depth of what is seen, for ambient occlusion and light rays (before the frame's own pass)
    Casters seen{{&activeGpu, Mat4()}};
    for (const Placed& p : placed)
        if (p.active && p.seen) seen.push_back({&meshGpu(doc, p.def), p.xf});
    const bool ao = st.ambientOcclusion && !st.xray && st.faceStyle != RenderStyle::Wireframe;
    const bool rays = cinematic && !st.xray && st.lightRays > 0.001;
    bool haveDepth = false;
    if (ao || rays) haveDepth = renderSceneDepth(seen, cam);
    if (ao && haveDepth && aoTex_) computeAmbientOcclusion(cam);
    // the light probes (reflections, the light around): the level as it stands, without far detail nor what moves
    if (probeSize_ > 0 && solidStyle && !st.xray && st.faceStyle != RenderStyle::HiddenLine) {
        Casters still{{&activeGpu, Mat4()}};
        std::vector<WaterBody> waters;
        for (const Placed& p : placed) {
            const EntityProps& e = ms.instances[p.inst].entity;
            if (p.active && p.reach <= 0 && !e.detail() && !e.moves()) still.push_back({&meshGpu(doc, p.def), p.xf});
            if (!p.active || p.water == kNone) continue;
            const MeshGpu& g = meshGpu(doc, p.def);
            if (!g.bany) continue;
            Vec3 wl(1e300, 1e300, 1e300), wh(-1e300, -1e300, -1e300);
            for (int k = 0; k < 8; ++k) {
                const Vec3 c = p.xf.transformPoint(Vec3(k & 1 ? g.bmax.x : g.bmin.x, k & 2 ? g.bmax.y : g.bmin.y, k & 4 ? g.bmax.z : g.bmin.z));
                wl = Vec3(std::min(wl.x, c.x), std::min(wl.y, c.y), std::min(wl.z, c.z));
                wh = Vec3(std::max(wh.x, c.x), std::max(wh.y, c.y), std::max(wh.z, c.z));
            }
            auto it = std::find_if(waters.begin(), waters.end(), [&](const WaterBody& w) { return w.id == p.water; });
            if (it == waters.end()) {
                waters.push_back({p.water, wl, wh, {}});
                it = waters.end() - 1;
            }
            for (int a = 0; a < 3; ++a) it->bmin[a] = std::min(it->bmin[a], wl[a]), it->bmax[a] = std::max(it->bmax[a], wh[a]);
            it->meshes.push_back({&g, p.xf});
        }
        Vec3 mn, mx;
        if (sceneBounds(mn, mx)) updateProbes(doc, cam, still, waters, mn, mx);
        if (!probesSettled()) animated_ = true;   // (drawn again, a probe's face a frame, till they are all taken)
    }
    giActive_ = giActive_ && giRays_ > 0;
    giEye_ = cam.eye;
    if (giRays_ > 0 && probeSize_ > 0 && solidStyle && !st.xray && st.faceStyle != RenderStyle::HiddenLine) {
        Vec3 mn, mx;
        if (sceneBounds(mn, mx)) {
            updateGi(all, cam, mn, mx);
            if (giActive_ && giStill_ <= kGiSettle) animated_ = true;   // (its light gathered over frames: drawn again)
        }
    } else {
        giActive_ = false;
    }
    ++frame_;   // (the frame uniforms as they now are)

    gpu::Pass pass;
    pass.color = target.color;
    pass.depth = target.depth;
    if (multi) {
        pass.color = msColor_, pass.depth = msDepth_;
        pass.resolve = target.color, pass.resolveDepth = target.depth;   // (the depth too: Spatia draws on over it)
        pass.resolveScreen = !target.color;
    }
    pass.clear[0] = st.background.r, pass.clear[1] = st.background.g, pass.clear[2] = st.background.b, pass.clear[3] = 1;
    pass.viewport[2] = vpW_, pass.viewport[3] = vpH_;
    dev_.beginPass(pass);

    drawBackground(doc, cam);
    drawMeshFaces(activeGpu, doc, cam, Mat4(), 0.0f);
    for (const Placed& p : placed)
        if (p.active && p.seen) drawReach_ = p.reach, drawMeshFaces(meshGpu(doc, p.def), doc, cam, p.xf, 0.0f), drawReach_ = 0;
    if (ao && haveDepth && aoTex_) blendAmbientOcclusion(cam);
    if (rays && haveDepth) drawLightRays(cam, st);

    // Selection / highlight stipple over faces.
    {
        // (their triangles kept on the GPU till the selection or the mesh changes)
        uint64_t key = (1469598103934665603ull ^ activeGpu.revision) * 1099511628211ull ^ uint64_t(preview.hideFaceSelection);
        auto mix = [&](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
        if (!preview.hideFaceSelection)
            for (Id f : doc.selection.faces) mix(uint32_t(f));
        mix(UINT64_MAX);
        for (Id f : preview.highlightFaces) mix(uint32_t(f));
        if (key != selFacesKey_) {
            selFacesKey_ = key;
            std::vector<float> sel;
            auto addFace = [&](Id f) {
                if (f >= 0 && f < (Id)activeGpu.faceTris.size()) sel.insert(sel.end(), activeGpu.faceTris[f].begin(), activeGpu.faceTris[f].end());
            };
            if (!preview.hideFaceSelection)
                for (Id f : doc.selection.faces) addFace(f);
            for (Id f : preview.highlightFaces)
                if (!doc.selection.faces.count(f)) addFace(f);
            selFacesCount_ = int(sel.size() / 3);
            if (!sel.empty()) {
                if (selFaces_) dev_.updateBuffer(selFaces_, sel.data(), sel.size() * sizeof(float));
                else selFaces_ = dev_.createBuffer(sel.data(), sel.size() * sizeof(float));
            }
        }
        Over o;
        o.bias = -1;
        o.cullBack = culling_ || st.xray;   // (X-ray: a face's back is not drawn, nor its stipple)
        if (selFacesCount_ > 0) drawOverlayFaces(selFaces_, selFacesCount_, cam, Color::rgb8(0, 0, 220), true, o);
    }

    // Edges.
    EdgeLists el;
    // Solid components stand out from open ones (only components: loose geometry is not one thing).
    auto solidDef = [&](Id def) { return st.highlightSolids && def != kNone && isSolidCached(ms.defs[def].mesh); };
    auto kept = [&](const Mesh& m) { return m.edges.size() >= kEdgesKept; };
    auto addEdges = [&](const Mesh& m, const MeshGpu& g, const Mat4& xf, bool isActive, bool faded, bool solid) {
        if (!kept(m)) return collectEdges(m, xf, doc, cam, preview, isActive, faded, el, solid);
        el.kept.push_back({&g, xf, edgeColor(st, solid, faded), isActive, faded});
        if (culling_ && !g.oddEdges.empty()) collectEdges(m, xf, doc, cam, preview, isActive, faded, el, solid, &g.oddEdges);
    };
    addEdges(active, activeGpu, Mat4(), true, false, solidDef(editDef));
    if (editing) addEdges(ms.mesh, *topGpu, Mat4(), false, true, false);
    for (const Placed& p : placed)
        if (p.seen) addEdges(ms.defs[p.def].mesh, meshGpu(doc, p.def), p.xf, false, !p.active, solidDef(p.def));

    // Component boxes: selected / hovered instances, and the open one.
    std::vector<float> boxes, openBox;
    auto addBox = [&](Id inst, std::vector<float>& out, const Color& c) {
        Vec3 k[8];
        if (!instanceBoxCorners(ms, inst, k, true)) return;
        static const int E[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        for (const auto& ed : E) pushLine(out, k[ed[0]], k[ed[1]], c);
    };
    if (editing) addBox(ms.editing, openBox, Color::rgb8(90, 90, 90));
    for (Id i : doc.selection.instances) addBox(i, boxes, Color::rgb8(0, 0, 255));
    for (Id i : preview.highlightInstances)
        if (!doc.selection.instances.count(i)) addBox(i, boxes, Color::rgb8(80, 80, 255));

    Over edges;
    edges.depthTest = !st.xray;
    if (showsEdges) {
        drawLines(el.normal, cam, 1.0f, Dash::None, dpr, edges);
        drawEdges(el, EdgePass::Normal, false, st, cam, 1.0f, Dash::None, dpr, edges);
        drawLines(el.profile, cam, st.profileWidth, Dash::None, dpr, edges);
        drawEdges(el, EdgePass::Profile, false, st, cam, st.profileWidth, Dash::None, dpr, edges);
    }
    drawLines(el.hidden, cam, 1.0f, Dash::Dashed, dpr, edges);
    if (st.showHidden) drawEdges(el, EdgePass::Hidden, false, st, cam, 1.0f, Dash::Dashed, dpr, edges);
    if (st.backEdges && !st.xray && st.faceStyle != RenderStyle::Wireframe) {
        Over back;
        back.compare = Compare::Greater;
        back.depthWrite = false;
        std::vector<float> b = el.normal;
        b.insert(b.end(), el.profile.begin(), el.profile.end());
        drawLines(b, cam, 1.0f, Dash::Dashed, dpr, back);
        if (showsEdges) {
            drawEdges(el, EdgePass::Normal, false, st, cam, 1.0f, Dash::Dashed, dpr, back);
            drawEdges(el, EdgePass::Profile, false, st, cam, 1.0f, Dash::Dashed, dpr, back);
        }
    }
    const Over plain;
    if (editing) {
        // Faded rest of the model, translucent over the open component.
        drawMeshFaces(*topGpu, doc, cam, Mat4(), 0.35f);
        for (const Placed& p : placed)
            if (!p.active && p.seen) drawReach_ = p.reach, drawMeshFaces(meshGpu(doc, p.def), doc, cam, p.xf, 0.35f), drawReach_ = 0;
        Over fadedLines;
        fadedLines.blend = true;
        fadedLines.depthWrite = false;
        drawLines(el.faded, cam, 1.0f, Dash::None, dpr, fadedLines);
        if (showsEdges) drawEdges(el, EdgePass::Normal, true, st, cam, 1.0f, Dash::None, dpr, fadedLines);
        const float fadedWidth = std::max(1.0f, st.profileWidth * 0.7f);
        drawLines(el.fadedProfile, cam, fadedWidth, Dash::None, dpr, fadedLines);
        if (showsEdges) drawEdges(el, EdgePass::Profile, true, st, cam, fadedWidth, Dash::None, dpr, fadedLines);
        Over noDepth;
        noDepth.depthTest = false;
        drawLines(openBox, cam, 1.0f, Dash::Dashed, dpr, noDepth);
    }
    drawLines(el.selected, cam, 1.8f, Dash::None, dpr, plain);
    if (selectedKey_ != 0) drawEdges(el, EdgePass::Selected, false, st, cam, 1.8f, Dash::None, dpr, plain);
    drawLines(boxes, cam, 1.5f, Dash::None, dpr, plain);

    if (st.showGuides && !doc.state.guides.empty()) {   // guides
        std::vector<float> g;
        for (const Guide& gd : doc.state.guides) {
            if (gd.kind != Guide::Line) continue;
            pushLine(g, gd.p - gd.dir * 2e4, gd.p + gd.dir * 2e4, Color::rgb8(60, 60, 60, 220));
        }
        Over o;
        o.blend = true;
        drawLines(g, cam, 1.0f, Dash::Dashed, dpr, o);
    }

    if (st.showAxes) {   // axes: positive halves solid, negative halves dotted
        std::vector<float> pos, neg;
        const double L = 2e4;
        for (int i = 0; i < 3; ++i) {
            Vec3 d;
            d[i] = 1;
            pushLine(pos, Vec3(), d * L, axisColor(i));
            pushLine(neg, Vec3(), d * -L, axisColor(i));
        }
        drawLines(pos, cam, 1.4f, Dash::None, dpr, plain);
        drawLines(neg, cam, 1.4f, Dash::Dotted, dpr, plain);
    }

    if (st.showObjects && !ms.objects.empty()) drawObjects(doc, cam, dpr);

    // Tool preview.
    for (const Preview::Poly& p : preview.polys) {
        if (p.pts.size() < 3) continue;
        std::vector<float> tris;
        Vec3 n = newellNormal((int)p.pts.size(), [&](int i) { return p.pts[i]; });
        if (n.length2() < 1e-20) continue;
        Vec3 u, v;
        planeBasis(n, u, v);
        std::vector<std::vector<Vec2>> loops(1);
        for (const Vec3& q : p.pts) loops[0].emplace_back(q.dot(u), q.dot(v));
        for (const auto& t : triangulatePolygon(loops))
            for (int k : t) {
                tris.push_back((float)p.pts[k].x);
                tris.push_back((float)p.pts[k].y);
                tris.push_back((float)p.pts[k].z);
            }
        Over o;
        o.blend = true;
        o.depthWrite = false;
        o.bias = -1;
        drawOverlayFaces(tris, cam, p.color, false, o);
    }
    // preview lines grouped by (width, dash, depth)
    std::map<std::tuple<float, int, bool>, std::vector<float>> groups;
    for (const Preview::Line& l : preview.lines) pushLine(groups[{l.width, (int)l.dash, l.depthTest}], l.a, l.b, l.color);
    for (auto& [k, data] : groups) {
        Over o;
        o.blend = true;
        o.depthTest = std::get<2>(k);
        drawLines(data, cam, std::get<0>(k), (Dash)std::get<1>(k), dpr, o);
    }
    dev_.endPass();
}

std::pair<int, int> SceneRenderer::drawOverlay(const void* rgba, int width, int height, const Target& target) {
    if (!initialized_ || !rgba || width <= 0 || height <= 0) return {0, 0};
    // the rows with anything on them: mostly a marker and a label are painted on a whole screen of nothing
    const uint8_t* px = static_cast<const uint8_t*>(rgba);
    const size_t line = size_t(width) * 4;
    auto empty = [&](int y) {   // (all zero: its first pixel, and each like the one before)
        const uint8_t* r = px + size_t(y) * line;
        return !(r[0] | r[1] | r[2] | r[3]) && std::memcmp(r, r + 4, line - 4) == 0;
    };
    std::pair<int, int> rows{0, height};
    while (rows.first < height && empty(rows.first)) ++rows.first;
    while (rows.second > rows.first && empty(rows.second - 1)) --rows.second;
    if (rows.first >= rows.second) rows = {0, 0};
    if (!overlayTex_ || dev_.describe(overlayTex_).width != width || dev_.describe(overlayTex_).height != height) {
        if (overlayTex_) dev_.destroy(overlayTex_);
        gpu::TextureDesc d;
        d.width = width, d.height = height;
        overlayTex_ = dev_.createTexture(d, rgba);
    } else {   // (those rows, and the ones the last had)
        std::pair<int, int> send = rows;
        if (send.second == 0) send = overlayRows_;
        else if (overlayRows_.second > 0) send = {std::min(send.first, overlayRows_.first), std::max(send.second, overlayRows_.second)};
        if (send.second > send.first) dev_.updateTexture(overlayTex_, px + size_t(send.first) * line, 0, 0, send.first, width, send.second - send.first);
    }
    overlayRows_ = rows;
    if (rows.second == 0) return rows;
    State s;
    s.color = target.color ? dev_.describe(target.color).format : Format::RGBA8;
    s.depth = target.color ? (target.depth ? dev_.describe(target.depth).format : Format::None) : Format::Depth32F;
    s.depthTest = s.depthWrite = false;
    s.blend = Blend::Premultiplied;
    gpu::Pipeline p = pipeline(overlay_, s);
    if (!p) return rows;
    gpu::Pass pass;
    pass.color = target.color;
    pass.depth = target.depth;
    pass.clearColor = pass.clearDepth = false;
    pass.viewport[2] = vpW_, pass.viewport[3] = vpH_;
    dev_.beginPass(pass);
    use(p);
    dev_.texture("uImage", overlayTex_, kClampNearest);
    fullScreen();
    dev_.endPass();
    return rows;
}

bool SceneRenderer::bakePage(const Document& doc, int size, const std::vector<BakeBatch>& batches, std::array<std::vector<uint8_t>, 5>& out,
                             int passes) {
    if (!initialized_ || size <= 0) return false;
    syncTextures(doc);
    builtMatRevision_ = 0;   // (syncTextures again at the next frame: this document may not be that one's)
    gpu::TextureDesc d;
    d.width = d.height = size;
    d.target = true;
    gpu::Texture tex = dev_.createTexture(d);
    if (!tex) return false;
    std::vector<float> all;   // every batch in one buffer
    std::vector<std::pair<int, int>> range;
    for (const BakeBatch& b : batches) {
        range.push_back({(int)(all.size() / kBakeStride), (int)(b.verts.size() / kBakeStride)});
        all.insert(all.end(), b.verts.begin(), b.verts.end());
    }
    gpu::Buffer vbo = all.empty() ? gpu::Buffer{} : dev_.createBuffer(all.data(), all.size() * sizeof(float));
    const bool shadowsWere = shadowsOn_, nearWas = nearOn_, rtWas = rtOn_;
    shadowsOn_ = nearOn_ = rtOn_ = false;
    lightCount_ = 0;
    env_ = shading::environment(doc.style);
    const Format colorWas = targetColor_, depthWas = targetDepth_;
    const int samplesWas = targetSamples_;
    targetColor_ = Format::RGBA8, targetDepth_ = Format::None, targetSamples_ = 1;
    Camera cam;
    std::vector<uint8_t> rows;
    bool ok = true;
    for (int pass = 1; pass <= passes && ok; ++pass) {
        ++frame_;
        gpu::Pass p;
        p.color = tex;
        p.clear[0] = p.clear[1] = p.clear[2] = p.clear[3] = 0;
        p.viewport[2] = p.viewport[3] = size;
        dev_.beginPass(p);
        bakeOut_ = pass;
        for (size_t i = 0; i < batches.size() && vbo; ++i) {
            const BakeBatch& bb = batches[i];
            if (range[i].second <= 0) continue;
            bakeFront_ = bb.front;
            bakeBlend_ = bb.blend;
            const Material* mat = bb.material >= 0 ? doc.material(bb.material) : nullptr;
            Batch b;
            b.first = range[i].first;
            b.count = range[i].second;
            State s;
            s.color = Format::RGBA8, s.depth = Format::None;
            s.depthTest = s.depthWrite = false;
            s.blend = bb.blend ? Blend::Alpha : Blend::None;
            farCut_ = 0;
            drawSurfaceSide(b, {vbo, {}}, mat ? *mat : bb.fallback, mat ? bb.material : kNone, cam, Mat4(), 0, 1, Layout::Bake, s);
        }
        dev_.endPass();
        dev_.finish();
        int w = 0, h = 0;
        if (!dev_.readPixels(tex, rows, w, h) || w != size || h != size) {
            ok = false;
            break;
        }
        std::vector<uint8_t>& o = out[pass - 1];
        o.resize(rows.size());
        const size_t line = size_t(size) * 4;
        for (int y = 0; y < size; ++y)   // (the GPU's rows from the bottom; a picture's from the top)
            std::memcpy(o.data() + size_t(size - 1 - y) * line, rows.data() + size_t(y) * line, line);
    }
    bakeOut_ = 0;
    bakeFront_ = true;
    bakeBlend_ = false;
    shadowsOn_ = shadowsWere, nearOn_ = nearWas, rtOn_ = rtWas;
    targetColor_ = colorWas, targetDepth_ = depthWas, targetSamples_ = samplesWas;
    ++frame_;
    if (vbo) dev_.destroy(vbo);
    dev_.destroy(tex);
    return ok;
}

} // namespace animus
