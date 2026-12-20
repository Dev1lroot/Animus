// SPDX-License-Identifier: AGPL-3.0-or-later
#include "render/Shading.h"

#include "core/Document.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace animus::shading {

const char* glslBlades() {
    return R"(
float srf_hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec2 srf_hash2(vec2 p) { return vec2(srf_hash(p), srf_hash(p + vec2(17.31, 5.17))); }
// a grass card's blades (part 3): s across it 0 .. 1, t up it 0 .. 1, its own seed. 1 on a blade (shade: that
// blade's own brightness), 0 between them. 36 blades, three rooted in each twelfth of the card: only those whose
// roots are near enough to bend over s are looked at.
float srf_blades(float s, float t, float seed, out float shade) {
    float hit = 0.0;
    shade = 1.0;
    float px = fwidth(s) * 0.6;   // (a blade never thinner than about a pixel: far off they would vanish, not thin out)
    const float cells = 12.0;
    float at = (s - 0.04) / 0.92 * cells;
    int reach = int(min(ceil((0.13 + max(px, 0.0085)) / 0.92 * cells), 6.0));
    int c0 = int(clamp(floor(at), 0.0, cells - 1.0));
    for (int c = max(c0 - reach, 0); c <= min(c0 + reach, int(cells) - 1); ++c) {
        for (int j = 0; j < 3; ++j) {
            float k = float(c * 3 + j);
            vec2 h = srf_hash2(vec2(k * 1.618 + seed * 113.7, seed * 71.3 - k * 0.37));
            float h3 = srf_hash(vec2(k * 7.13 + seed * 29.1, 3.7));
            float top = 0.35 + 0.65 * h.y;
            if (t > top) continue;
            float q = t / top;
            float x = 0.04 + 0.92 * (float(c) + h.x) / cells + (h3 - 0.5) * 0.25 * q * q;   // its root, bending to one side
            float w = max(0.0075 * pow(1.0 - q, 0.6) + 0.001, px * (1.0 - q * 0.5));              // wide at its root, to a point
            if (abs(s - x) < w) { hit = 1.0; shade = mix(0.85, 1.3, h3) * mix(1.0, 0.85, step(0.5, fract(h.x * 7.0)) * (1.0 - abs(s - x) / w)); }
        }
    }
    return hit;
}
)";
}

const char* glslSurface() {
    static const std::string src = std::string(R"(
// What a material's own shader fills in (surface(inout Surface s)), and what its displace() gets (core/Material.h).
struct Surface {
    vec3 albedo;     // linear colour
    float metallic;
    float roughness;
    vec3 normal;     // world space, unit length
    vec3 emission;   // linear, added after lighting
    float ao;
    float alpha;
    vec2 uv;
    vec3 worldPos;
    vec3 viewDir;    // towards the viewer
    float layer;     // a layer over the surface: 0 at the bottom .. 1 the top one; a thing on it: how high up
    float part;      // 0 the surface, 1 one of its layers (grass, moss), 2 a thing strewn on it (a rock, a tuft), 3 a grass card
    float seed;      // a thing's own random number, 0 .. 1
    float height;    // the surface's height here, 0 .. 1 (its relief: stones' tops high, the cracks low)
};
struct Vertex { vec3 position; vec3 normal; vec2 uv; float pinned; };
// mt_tex() samples a map with the material's variation (its tiles shifted at random, blended so no seam shows and its
// contrast kept); srf_hash and srf_noise are random numbers.
uniform vec4 uVary;   // tiles shifted (1), their seed, colour variation 0 .. 1, its patches' size in tiles
)") + glslBlades() + R"(// How much of a material's texture a pixel takes in at uv (in its tiles: 1, a whole tile; the mip level it is drawn
// from follows). mt_detail: 1 where the fine detail of its maps (normal, occlusion) shows, fading to 0 once a pixel
// takes in a quarter of a tile (they are drawn from a few texels of the whole map then: past that they are left out).
float mt_footprint(vec2 uv) { vec2 dx = dFdx(uv), dy = dFdy(uv); return sqrt(max(dot(dx, dx), dot(dy, dy))); }
float mt_detail(vec2 uv) { return 1.0 - smoothstep(0.125, 0.25, mt_footprint(uv)); }
float srf_noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(srf_hash(i), srf_hash(i + vec2(1.0, 0.0)), f.x), mix(srf_hash(i + vec2(0.0, 1.0)), srf_hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
vec4 mt_tex(sampler2D t, vec2 uv) {
    if (uVary.x < 0.5) return texture(t, uv);
    vec2 dx = dFdx(uv), dy = dFdy(uv);
    // (a pixel over a whole tile of it or more: what the blend below gives is its last mip level, its mean, as it is)
    if (max(dot(dx, dx), dot(dy, dy)) >= 1.0) return textureLod(t, uv, 12.0);
    vec2 g = uv - 0.5, i = floor(g), f = smoothstep(0.2, 0.8, g - i);
    vec2 sd = vec2(uVary.y, uVary.y * 1.7);
    vec4 c00 = textureGrad(t, uv + srf_hash2(i + sd), dx, dy);
    vec4 c10 = textureGrad(t, uv + srf_hash2(i + vec2(1.0, 0.0) + sd), dx, dy);
    vec4 c01 = textureGrad(t, uv + srf_hash2(i + vec2(0.0, 1.0) + sd), dx, dy);
    vec4 c11 = textureGrad(t, uv + srf_hash2(i + vec2(1.0, 1.0) + sd), dx, dy);
    vec4 w = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    vec4 c = c00 * w.x + c10 * w.y + c01 * w.z + c11 * w.w;
    vec4 mean = textureLod(t, uv, 12.0);   // (blends keep the picture's contrast: no grey smudges where tiles meet)
    return clamp(mean + (c - mean) * mix(1.0, inversesqrt(dot(w, w)), 0.75), 0.0, 1.0);
}
)";
    return src.c_str();
}

const char* glslMask() {
    return R"(
// Material Brush paint (core/PaintMask.h): a layer drawn over a face's painted tiles shows its material as much as the
// mask says (over the materials below it, in id order, as maskLayerAlpha), or the colour painted over them.
// uv: the texel on the face's mask (from its tiles' box); region: where its tiles are in the index (first, tiles
// across, down); sel: the channel that is this layer's material; below: those that hold materials up to it (x < 0:
// the layer is the colour painted over them).
uniform bool uMask;
uniform sampler2D uMaskTex;     // the page: its cover for a material's layer, its colour for the colour's
uniform bool uMaskOne;          // (a page of one slot, a byte a texel: its texels are the layer's own channel)
uniform sampler2D uMaskIndex;   // the tiles' cells on it
const float kMaskTileF = 64.0, kMaskCellF = 66.0, kMaskPageF = 2112.0;
vec4 maskTexel(vec2 uv, vec4 region) {
    vec2 tile = floor(uv / kMaskTileF);
    if (tile.x < 0.0 || tile.y < 0.0 || tile.x >= region.y || tile.y >= region.z) return vec4(0.0);
    int i = int(region.x) + int(tile.y) * int(region.y) + int(tile.x);
    int w = textureSize(uMaskIndex, 0).x;
    vec4 e = texelFetch(uMaskIndex, ivec2(i % w, i / w), 0);
    if (e.a < 0.5) return vec4(0.0);
    vec2 cell = floor(e.rg * 255.0 + 0.5);
    // (level 0: the place on the page jumps from a tile to the next, which would make a level of detail of nothing)
    return textureLod(uMaskTex, (cell * kMaskCellF + 1.0 + uv - tile * kMaskTileF) / kMaskPageF, 0.0);
}
vec4 maskPaint(vec4 c, vec2 uv, vec4 region, vec4 sel, vec4 below) {
    if (!uMask) return c;
    vec4 m = maskTexel(uv, region);
    if (below.x < -0.5) return vec4(m.rgb, c.a * m.a);
    if (uMaskOne) m = sel * m.r;
    float cum = dot(m, below) + max(0.0, 1.0 - (m.r + m.g + m.b + m.a));
    return vec4(c.rgb, c.a * (cum > 1e-4 ? dot(m, sel) / cum : 0.0));
}
)";
}

const char* glslLights() {
    return R"(
// The scene's lights (the sun aside): the radiance arriving at p and the direction towards the light.
uniform int uLightCount;
uniform vec3 uLightPos[16];
uniform vec3 uLightDir[16];     // towards the light (directional and spot)
uniform vec3 uLightColor[16];
uniform vec3 uLightParam[16];   // type (0 point, 1 spot, 2 directional), range, cosine of the cone's half
uniform float uLightInner[16];  // a spot: the cosine where its edge starts fading
vec3 lightAt(int i, vec3 p, out vec3 L) {
    int type = int(uLightParam[i].x + 0.5);
    if (type == 2) { L = uLightDir[i]; return uLightColor[i]; }
    vec3 d = uLightPos[i] - p;
    float dist = max(length(d), 1e-4);
    L = d / dist;
    float k = dist / max(uLightParam[i].y, 1e-3);
    k = clamp(1.0 - k * k * k * k, 0.0, 1.0);
    float a = k * k / max(dist * dist, 0.01);
    if (type == 1) a *= smoothstep(uLightParam[i].z, uLightInner[i], dot(L, uLightDir[i]));
    return uLightColor[i] * a;
}
)";
}

const char* glslEnvironment() {
    return R"(
// The sun and the sky (Environment)
uniform vec3 uLight;          // towards the sun (or the modelling light)
uniform bool uSunOn;
uniform vec3 uSunColor; uniform vec3 uSkyAmbient; uniform vec3 uGroundAmbient;
uniform vec3 uEnvSky; uniform vec3 uEnvHorizon; uniform vec3 uEnvGround;
)";
}

const char* glslProbes() {
    return R"(
// Light probes (Source's cubemaps): the surroundings seen from a point, every direction folded into a square
// (octahedral), each kept as kProbeLevels layers of uProbes: reflections at roughness 0, 0.2 .. 1, then the light
// falling on a face (diffuse). Layer 0's: the sky alone; a probe for each square of the level near the eye after it
// (uProbePos: where it was taken, w its first layer; uProbeMin, uProbeMax: the box it serves, reflections corrected
// to it, but for its height: their w's, the level's. A body of water's probe serves only it, and comes first). Only the scene renderer's shaders have them (its faces: AN_PROBES).
vec2 an_octEncode(vec3 v) {
    v /= abs(v.x) + abs(v.y) + abs(v.z);
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return v.xy * 0.5 + 0.5;
}
vec3 an_octDecode(vec2 uv) {
    vec2 e = uv * 2.0 - 1.0;
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return normalize(v);
}
const int kProbeLevels = 7;
uniform bool uProbesOn;
uniform sampler2DArray uProbes;
uniform int uProbeCount;
uniform vec4 uProbePos[16]; uniform vec4 uProbeMin[16]; uniform vec4 uProbeMax[16];
// the probe serving p: its first layer, where it was taken and its box (none: the sky's, layer 0)
float an_probeAt(vec3 p, out vec3 at, out vec3 bmin, out vec3 bmax) {
    for (int i = 0; i < uProbeCount; ++i)
        if (all(greaterThanEqual(p, uProbeMin[i].xyz)) && all(lessThanEqual(p, uProbeMax[i].xyz))) {
            at = uProbePos[i].xyz, bmin = vec3(uProbeMin[i].xy, uProbeMin[i].w), bmax = vec3(uProbeMax[i].xy, uProbeMax[i].w);
            return uProbePos[i].w;
        }
    return 0.0;
}
vec3 an_probeRead(float layer, vec3 d) { return texture(uProbes, vec3(an_octEncode(d), layer)).rgb; }
// The light falling on a face facing n at p (linear), scaled so that the sky's on a face looking up is the style's
// sky ambient (the probes keep the level's brightness, the style its strength); sky: the baked sky light (the sky's
// probe only: a probe of its own already sees what shades p).
vec3 an_probeAmbient(vec3 n, vec3 p, float sky) {
    vec3 at, bmin, bmax;
    float base = an_probeAt(p, at, bmin, bmax);
    vec3 up = an_probeRead(float(kProbeLevels - 1), vec3(0.0, 0.0, 1.0));
    const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
    float k = dot(pow(max(uSkyAmbient, vec3(0.0)), vec3(2.2)), lum) / max(dot(up, lum), 1e-4);
    return an_probeRead(base + float(kProbeLevels - 1), n) * k * (base > 0.5 ? 1.0 : sky);
}
// What a face of this roughness reflects along R at p (linear): from the box the probe serves, as if R met its walls.
vec3 an_probeSpecular(vec3 R, vec3 p, float roughness, float sky) {
    vec3 at, bmin, bmax;
    float base = an_probeAt(p, at, bmin, bmax);
    vec3 d = R;
    if (base > 0.5) {
        vec3 far = max((bmax - p) / R, (bmin - p) / R);
        d = p + R * min(min(far.x, far.y), far.z) - at;
    }
    float l = clamp(roughness, 0.0, 1.0) * 5.0, l0 = floor(l);
    vec3 c = mix(an_probeRead(base + l0, d), an_probeRead(base + min(l0 + 1.0, 5.0), d), l - l0);
    return c * (base > 0.5 ? 1.0 : sky);
}
)";
}

const char* glslGi() {
    return R"(
// Global illumination (DDGI): a grid of probes round the eye, uGiDims of them uGiSpacing apart from uGiOrigin, each
// tracing rays into the scene every frame (the sun, the lamps, the light bounced there, the sky where they miss), its
// light kept for every direction (6 x 6 texels, octahedral, in uGiIrr) and how far it sees (uGiDepth: the mean and the
// mean square of the distance), so that light does not leak through walls. A closed room's goes to black; one with a
// way in, as much as comes in. Raw light, as the sky's probe holds it (an_giAmbient scales it as an_probeAmbient does).
uniform bool uGiOn;
uniform sampler2D uGiIrr, uGiDepth, uGiOff;   // (uGiOff: how far each probe has moved, out of walls, in cells)
uniform vec3 uGiOrigin; uniform float uGiSpacing; uniform vec3 uGiDims;
uniform vec3 uGiEye;
const int kGiTile = 6, kGiDepthTile = 16, kGiTilesRow = 128;
vec2 gi_oct(vec3 v) {
    v /= abs(v.x) + abs(v.y) + abs(v.z);
    if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return v.xy * 0.5 + 0.5;
}
vec2 gi_uv(int i, vec3 dir, vec2 size, int ts) {
    vec2 tile = vec2(float(i % kGiTilesRow), float(i / kGiTilesRow)) * float(ts);
    return (tile + clamp(gi_oct(dir) * float(ts), vec2(0.5), vec2(float(ts) - 0.5))) / size;
}
vec3 gi_probePos(int i) {
    ivec3 dm = ivec3(uGiDims + 0.5);
    return uGiOrigin + vec3(float(i % dm.x), float((i / dm.x) % dm.y), float(i / (dm.x * dm.y))) * uGiSpacing;
}
// The light falling on a face facing n at p (raw), seen from v (towards the eye), and how much the grid covers p (0
// outside it, fading at its edge). The point is taken off the face, out along its normal and towards the eye, so that
// the probes that count are those on the side it is seen from.
vec4 gi_irradiance(vec3 p, vec3 n, vec3 v) {
    if (!uGiOn) return vec4(0.0);
    vec3 sp = p + (n * 0.2 + v * 0.3) * uGiSpacing;
    vec3 q = (sp - uGiOrigin) / uGiSpacing, dm = uGiDims;
    vec3 edge = min(q, dm - 1.0 - q);
    float cover = clamp(min(min(edge.x, edge.y), edge.z), 0.0, 1.0);
    if (cover <= 0.0) return vec4(0.0);
    vec3 b = floor(min(q, dm - 1.001)), f = q - b;
    vec2 size = vec2(textureSize(uGiIrr, 0)), dsize = vec2(textureSize(uGiDepth, 0));
    vec3 sum = vec3(0.0);
    float ws = 0.0;
    for (int c = 0; c < 8; ++c) {
        vec3 off = vec3(float(c & 1), float((c >> 1) & 1), float((c >> 2) & 1));
        vec3 g = b + off;
        int i = int(g.x + g.y * dm.x + g.z * dm.x * dm.y + 0.5);
        vec3 dv = uGiOrigin + (g + texelFetch(uGiOff, ivec2(i % kGiTilesRow, i / kGiTilesRow), 0).xyz) * uGiSpacing - sp;
        float dist = length(dv);
        vec3 dir = dv / max(dist, 1e-4);
        vec3 t = mix(1.0 - f, f, off);
        float w = t.x * t.y * t.z;
        float bf = (dot(dir, n) + 1.0) * 0.5;
        w *= bf * bf + 0.2;
        vec2 m = texture(uGiDepth, gi_uv(i, -dir, dsize, kGiDepthTile)).rg;
        if (dist > m.x) {   // (behind what the probe sees that way: hidden from it, by Chebyshev)
            float v = abs(m.y - m.x * m.x), d = dist - m.x;
            float ch = v / (v + d * d);
            w *= ch * ch * ch;
        }
        vec4 e = texture(uGiIrr, gi_uv(i, n, size, kGiTile));
        w = max(w, 1e-6) * e.a;   // (a probe inside something counts for nothing)
        sum += e.rgb * w;
        ws += w;
    }
    return vec4(ws > 1e-7 ? sum / ws : vec3(0.0), cover);
}
// Raw light (the sky's probe's) to the style's: the sky's on a face looking up is its sky ambient.
float gi_k() {
    vec3 up = an_probeRead(float(kProbeLevels - 1), vec3(0.0, 0.0, 1.0));
    const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
    return dot(pow(max(uSkyAmbient, vec3(0.0)), vec3(2.2)), lum) / max(dot(up, lum), 1e-4);
}
// The light falling on a face facing n at p (linear, scaled as an_probeAmbient's), and the grid's cover there.
vec4 an_giAmbient(vec3 n, vec3 p) {
    vec3 v = uGiEye - p;
    vec4 g = gi_irradiance(p, n, v / max(length(v), 1e-4));
    if (g.a <= 0.0) return vec4(0.0);
    return vec4(g.rgb * gi_k(), g.a);
}
)";
}

const char* glslShade() {
    return R"(
uniform float uLayerDensity;  // the built-in grass: strands a texture tile across
uniform bool uMatte;          // no highlights nor reflections (foliage: lit as facing up, it would shine like a mirror)
uniform bool uRelief;         // the surface is moved by its height (shade its cracks)
const float PI = 3.14159265;
vec3 lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 unlin(vec3 c) { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }

// What the material's surface makes of s before its own shader runs: its colour varied in patches, its cracks in
// shade, a strewn thing tinted (tint: linear), the built-in grass of a layer, a grass card's blades (ng: the ground's
// normal, that the card is lit by).
void srf_finish(inout Surface s, vec3 tint, vec3 ng) {
    if (uVary.z > 0.0)   // (colour varied in patches across the surface)
        s.albedo *= mix(1.0 - uVary.z * 0.45, 1.0 + uVary.z * 0.3, srf_noise(s.uv / max(uVary.w, 1e-3)) * 0.65 + srf_noise(s.uv / max(uVary.w, 1e-3) * 3.1) * 0.35);
    if (uRelief && s.part < 0.5) s.ao *= mix(0.5, 1.0, smoothstep(0.0, 0.55, s.height));   // (its cracks in shade)
    if (s.part > 1.5) s.albedo *= tint;   // (a thing: tinted)
    if (s.part > 0.5 && s.part < 1.5) {
        // a layer: the built-in grass, a strand in each cell of a fine grid, tapering to its own height; where the
        // material is painted thinly, fewer strands. A shader of its own may draw anything else (s.layer, s.alpha).
        vec2 g = s.uv * uLayerDensity;
        vec2 cell = mod(floor(g), uLayerDensity);
        vec2 f = fract(g) - 0.5 + (srf_hash2(cell + 3.7) - 0.5) * 0.5;
        float top = 0.45 + 0.55 * srf_hash(cell);
        float there = step(srf_hash(cell + 19.19), s.alpha);
        float r = 0.36 * pow(max(1.0 - s.layer / top, 0.0), 0.7) + 0.04;   // (a strand: thick at its root, to a point)
        s.alpha = (s.layer <= top && length(f) < r) ? there : 0.0;
        s.ao *= mix(0.3, 1.0, s.layer);
        s.albedo *= mix(0.8, 1.15, srf_hash(cell + 7.1));
    }
    if (s.part > 2.5) {
        // a grass card: its blades, cut out of it; coloured as the ground where it stands, lighter to the tips, in
        // its own shade at the roots (in place of the ground's occlusion map), lit with the ground's normal
        float shade;
        if (srf_blades(s.height, s.layer, s.seed, shade) < 0.5) discard;
        s.albedo *= shade * mix(0.85, 1.1, s.layer);
        s.albedo = mix(s.albedo, s.albedo * vec3(1.15, 1.08, 0.7), s.layer * s.layer * 0.5);
        s.ao = mix(0.8, 1.0, s.layer);
        s.alpha = 1.0;
        s.normal = ng;
    }
}


// The plain look (a material with no maps, shader nor surface of its own): its display colour lit by the sky above,
// the ground's bounce, the sun and the lights. sky: how much of the sky reaches p (baked shadows), 1 all of it.
vec3 an_plainLit(vec3 base, vec3 n, vec3 p, float sky) {
    float diff = max(dot(n, uLight), 0.0);
    vec3 extra = vec3(0.0);
    for (int i = 0; i < uLightCount; ++i) {
        vec3 L;
        vec3 c = lightAt(i, p, L);
        float nl = max(dot(n, L), 0.0);
        if (nl > 0.0 && dot(c, c) > 1e-8) extra += c * nl * an_lightShadow(i, p, n);
    }
    if (uSunOn) {
        vec3 lit = mix(uGroundAmbient, uSkyAmbient, n.z * 0.5 + 0.5) * sky;
#ifdef AN_PROBES
        if (uProbesOn) {
            vec3 a = an_probeAmbient(n, p, sky);
            vec4 g = an_giAmbient(n, p);   // (traced: the dark of closed places)
            lit = unlin(mix(a, g.rgb, g.a));
        }
#endif
        float sh = diff > 0.0 ? an_sunShadow(p, n) : 1.0;
        lit += uSunColor * diff * sh + extra;
        return min(base * lit, vec3(1.0));
    }
    float light = 0.60 + 0.40 * diff;
    if (an_shadowed()) light = 0.50 + 0.50 * diff * (diff > 0.0 ? an_sunShadow(p, n) : 1.0);
    return min(base * (light * mix(0.6, 1.0, sky) + extra), vec3(1.0));
}

float distributionGGX(float NoH, float a) {
    float a2 = a * a;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}
float visibilitySmith(float NoV, float NoL, float a) {
    float k = a * 0.5;
    return 0.25 / max((NoV * (1.0 - k) + k) * (NoL * (1.0 - k) + k), 1e-4);
}
// one light's share: what is scattered (returned) and what is reflected (added to specular, whatever the opacity)
vec3 directLight(vec3 radiance, vec3 L, vec3 N, vec3 V, vec3 albedo, vec3 F0, float metallic, float a, inout vec3 specular) {
    float NoL = max(dot(N, L), 0.0);
    if (NoL <= 0.0) return vec3(0.0);
    vec3 H = normalize(L + V);
    float NoV = max(dot(N, V), 1e-3), NoH = max(dot(N, H), 0.0), VoH = max(dot(V, H), 0.0);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - VoH, 5.0);
    vec3 spec = F * distributionGGX(NoH, a) * visibilitySmith(NoV, NoL, a);
    // Scaled by PI so that a white surface facing a light of 1 comes out at 1.
    specular += spec * PI * radiance * NoL;
    return albedo * (1.0 - metallic) * (1.0 - F) * radiance * NoL;
}

// Physically based (metallic, roughness, GGX; the sky's gradient reflected): s lit at p, whose face's own normal is
// ng, seen from V. The display colour, and how opaque it is (reflections stay at full strength on glass).
vec4 an_shadePbr(Surface s, vec3 p, vec3 ng, vec3 V, float sky) {
    vec3 N = normalize(s.normal);
    float metallic = clamp(s.metallic, 0.0, 1.0);
    float roughness = clamp(s.roughness, 0.045, 1.0);
    float a = roughness * roughness;
    vec3 albedo = max(s.albedo, vec3(0.0));
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float NoV = max(dot(N, V), 1e-3);
    vec3 specular = vec3(0.0);

    // The plain look's display light, made linear: the light above the ambient keeps the same total at a surface
    // facing it.
    vec3 ambientDisplay = uSunOn ? mix(uGroundAmbient, uSkyAmbient, N.z * 0.5 + 0.5) : vec3(0.6);
    vec3 sunDisplay = uSunOn ? uSunColor : vec3(0.4);
    vec3 ambient = lin(ambientDisplay);
    vec3 sun = lin(ambientDisplay + sunDisplay) - ambient;
    // (a face turned from a light gets none of it, whatever its normal map bends its normal to: the face's own
    // normal decides, softly over its last few degrees so a rounded thing's edge does not step)
    float ngl = dot(ng, uLight);
    float sh = ngl > 0.0 ? an_sunShadow(p, ng) * smoothstep(0.0, 0.08, ngl) : 0.0;
    vec3 color = directLight(sun * sh, uLight, N, V, albedo, F0, metallic, a, specular);
    for (int i = 0; i < uLightCount; ++i) {
        vec3 L;
        vec3 c = lightAt(i, p, L);
        float nl = dot(ng, L);
        if (nl <= 0.0) continue;
        if (dot(c, c) > 1e-8) c *= an_lightShadow(i, p, ng) * smoothstep(0.0, 0.08, nl);
        color += directLight(c, L, N, V, albedo, F0, metallic, a, specular);
    }

    // Image based light from the sky gradient (Karis' analytic split-sum fit).
    vec3 R = reflect(-V, N);
    vec3 env = R.z >= 0.0 ? mix(uEnvHorizon, uEnvSky, pow(clamp(R.z, 0.0, 1.0), 0.45))
                          : mix(uEnvHorizon, uEnvGround, clamp(-R.z * 6.0, 0.0, 1.0));
    env = mix(lin(env), ambient, roughness * roughness);
#ifdef AN_PROBES
    if (uProbesOn && uSunOn) {
        ambient = an_probeAmbient(N, p, sky);
        env = an_probeSpecular(R, p, roughness, sky);
        vec4 g = an_giAmbient(N, p);
        if (g.a > 0.0) {   // (traced light: where little comes, little is reflected either)
            const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
            env *= mix(1.0, clamp(dot(g.rgb, lum) / max(dot(ambient, lum), 1e-4), 0.0, 1.0), g.a);
            ambient = mix(ambient, g.rgb, g.a);
        }
        sky = 1.0;   // (in the probes' light already)
    }
#endif
    vec4 r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    float a004 = min(r.x * r.x, exp(-9.28 * NoV)) * r.x + r.y;
    vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
    color += albedo * (1.0 - metallic) * ambient * s.ao * sky + s.emission;
    specular += env * (F0 * ab.x + ab.y) * s.ao * sky;
    if (uMatte) specular = vec3(0.0);   // (looked at across a forest towards the sun, every leaf glowed grey)

    float alpha = clamp(s.alpha, 0.0, 1.0);
    float reflected = clamp(max(specular.r, max(specular.g, specular.b)), 0.0, 1.0);
    float outAlpha = alpha + reflected * (1.0 - alpha);
    color = (color * alpha + specular) / max(outAlpha, 1e-3);
    return vec4(unlin(color), outAlpha);
}
)";
}

const char* glslSky() {
    return R"(
// The sky and the ground seen along dir (unit, Z up), display colours: the reflected sky's gradient (uEnv*: dimmed at
// night already), the sun's glow and disc.
vec3 an_skyColor(vec3 dir) {
    vec3 c;
    if (dir.z >= 0.0) c = mix(uEnvHorizon, uEnvSky, pow(clamp(dir.z, 0.0, 1.0), 0.45));
    else c = mix(mix(uEnvGround, uEnvHorizon, 0.35), uEnvGround, clamp(-dir.z * 6.0, 0.0, 1.0));
    if (!uSunOn) return c;
    float k = dot(dir, uLight);
    if (dir.z >= 0.0) {   // (a soft glow around a disc brighter than anything near it)
        float halo = pow(max(k, 0.0), 900.0) * 0.45 + pow(max(k, 0.0), 40.0) * 0.14;
        c += uSunColor * halo;
        float disc = smoothstep(0.99975, 0.99985, k);
        c = mix(c, vec3(1.0, 0.97, 0.84), disc * step(0.001, uLight.z + 0.03));
    } else {
        c *= mix(0.85, 1.05, clamp(uLight.z * 1.5, 0.0, 1.0));
    }
    return c;
}
)";
}

Vec3 modellingLight() { return Vec3(-0.3, -0.6, 0.75).normalized(); }

Environment environment(bool sunOn, const Vec3& sun, double intensity, const Color& sky, const Color& horizon, const Color& ground) {
    Environment e;
    e.sunOn = sunOn;
    e.light = sunOn ? sun : modellingLight();
    double keep = 1;
    if (sunOn) {
        // Warm and dim near the horizon, gone below it; the sky fades a little later.
        const double h = e.light.z;
        const double above = std::clamp((h + 0.02) / 0.12, 0.0, 1.0);
        const double high = std::clamp(h / 0.35, 0.0, 1.0);
        const double I = std::max(intensity, 0.0);
        const Vec3 warm(1.0, 0.55, 0.28), white(1.0, 0.93, 0.74);   // (low: orange; high: a warm yellow)
        e.sunColor = lerp(warm, white, high) * (0.62 * I * above * above * (3 - 2 * above));
        e.daylight = std::clamp((h + 0.12) / 0.45, 0.0, 1.0);
        const double amb = 0.22 + 0.78 * e.daylight;
        e.skyAmbient = Vec3(0.46, 0.50, 0.56) * amb;
        e.groundAmbient = Vec3(0.36, 0.34, 0.30) * amb;
        keep = 0.14 + 0.86 * e.daylight;
    }
    auto rgb = [&](const Color& c) { return Vec3(c.r * keep, c.g * keep, c.b * keep); };
    e.envSky = rgb(sky), e.envHorizon = rgb(horizon), e.envGround = rgb(ground);
    return e;
}

Environment environment(const RenderStyle& st) {
    return environment(st.sun, st.sunDirection(), st.sunIntensity, st.skyColor, st.horizonColor, st.groundColor);
}

LightUniforms packLights(std::vector<Light> lights) {
    lights.erase(std::remove_if(lights.begin(), lights.end(), [](const Light& l) { return !(l.intensity > 0); }), lights.end());
    std::stable_sort(lights.begin(), lights.end(), [](const Light& a, const Light& b) {
        const bool da = a.kind == Light::Directional, db = b.kind == Light::Directional;
        return da != db ? da : a.intensity > b.intensity;
    });
    LightUniforms u;
    u.count = std::min<int>((int)lights.size(), kMaxLights);
    for (int i = 0; i < u.count; ++i) {
        const Light& l = lights[i];
        Vec3 d = -l.aim;
        d = d.length2() > 1e-18 ? d.normalized() : Vec3(0, 0, 1);
        const double half = std::clamp(l.coneAngle, 1.0, 179.0) * 0.5 * kPi / 180;
        const double inner = half * (1 - std::clamp(l.softness, 0.0, 1.0));
        const float k = (float)l.intensity;
        const float vals[] = {(float)l.pos.x, (float)l.pos.y, (float)l.pos.z};
        const float dirs[] = {(float)d.x, (float)d.y, (float)d.z};
        const float cols[] = {l.color.r * k, l.color.g * k, l.color.b * k};
        const float par[] = {l.kind == Light::Spot ? 1.0f : l.kind == Light::Directional ? 2.0f : 0.0f,
                             (float)std::max(l.range, 1e-3), (float)std::cos(half)};
        std::copy(vals, vals + 3, u.pos + i * 3);
        std::copy(dirs, dirs + 3, u.dir + i * 3);
        std::copy(cols, cols + 3, u.color + i * 3);
        std::copy(par, par + 3, u.param + i * 3);
        u.inner[i] = (float)std::cos(inner);
    }
    return u;
}

std::vector<Light> sceneLights(const std::vector<SceneObject>& objects) {
    std::vector<Light> out;
    for (const SceneObject& o : objects) {
        if (!o.alive || o.hidden || !o.enabled || !o.isLight() || !(o.intensity > 0)) continue;
        Light l;
        l.kind = o.kind == SceneObject::SpotLight ? Light::Spot : o.kind == SceneObject::DirectionalLight ? Light::Directional : Light::Point;
        l.pos = o.pos;
        l.aim = o.aims() ? (o.target - o.pos) : Vec3(0, 0, -1);
        l.color = o.color;
        l.intensity = o.intensity, l.range = o.range, l.coneAngle = o.coneAngle, l.softness = o.softness;
        out.push_back(l);
    }
    return out;
}

} // namespace animus::shading
