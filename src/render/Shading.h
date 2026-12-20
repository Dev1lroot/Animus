// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// How a surface is shaded: one look for Forma's viewport and Spatia's world. The GLSL here is the same text in both
// (GL 3.3 core, Z up), and the numbers its uniforms take come from the same code. No GL calls: each program sets
// the uniforms its own way (Qt in Forma; GL 3.3 through Vulkan in Spatia).
//
// A fragment shader is put together from these chunks, in this order:
//   glslEnvironment() the sun and the sky's uniforms (Environment, below)
//   glslSurface()   the Surface and Vertex structs, srf_* and mt_tex(): what a material's own shader may call
//   glslMask()      Material Brush paint (core/PaintMask.h): maskPaint()
//   glslLights()    the scene's lights: lightAt()
//   (the program's own) bool an_shadowed(); float an_sunShadow(vec3 p, vec3 n); float an_lightShadow(int i, vec3 p, vec3 n)
//   glslShade()     srf_finish() (what a material's surface makes of it), an_plainLit(), an_shadePbr()
//   glslSky()       an_skyColor(): the sky and ground seen in a direction (needs glslEnvironment() only)
// with the program's own main() last. Colours in "display" are as on the screen (gamma 2.2); albedo, emission and
// light inside an_shadePbr are linear.

#include "core/Animus.h"
#include "core/Math.h"
#include "core/Material.h"

#include <vector>

namespace animus {

struct RenderStyle;
struct SceneObject;

namespace shading {

const char* glslEnvironment();
const char* glslSurface();
// srf_hash, srf_hash2 and srf_blades alone (in glslSurface too): a grass card's blades, for its shadow
const char* glslBlades();
const char* glslMask();
const char* glslLights();
const char* glslProbes();   // light probes (the scene renderer's): an_probeAmbient(), an_probeSpecular()
const char* glslGi();       // global illumination (after glslProbes): an_giAmbient()
const char* glslShade();
const char* glslSky();

// The light without a sun: from over the viewer's shoulder (the modelling light).
Vec3 modellingLight();

// The sun, the sky's light and what shiny things reflect. Uniforms: uLight, uSunOn, uSunColor, uSkyAmbient,
// uGroundAmbient, uEnvSky, uEnvHorizon, uEnvGround.
struct Environment {
    Vec3 light;              // towards the sun (or the modelling light)
    bool sunOn = false;
    Vec3 sunColor;           // display colour the sun adds facing it
    Vec3 skyAmbient, groundAmbient;
    Vec3 envSky, envHorizon, envGround;   // the sky's colours as reflected (dimmed at night)
    double daylight = 1;     // 0 night .. 1 day
};
// sun: towards the sun (unit, Z up); intensity as RenderStyle's; the sky's three colours
Environment environment(bool sunOn, const Vec3& sun, double intensity, const Color& sky, const Color& horizon, const Color& ground);
Environment environment(const RenderStyle& st);

// The scene's lights (no sun): the first kMaxLights of them, directional ones first, then the strongest.
constexpr int kMaxLights = 16;
struct Light {
    enum Kind { Point, Spot, Directional } kind = Point;
    Vec3 pos;
    Vec3 aim = Vec3(0, 0, -1);   // the way it shines (spot, directional)
    Color color;
    double intensity = 3, range = 15, coneAngle = 50, softness = 0.3;
};
// Uniforms: uLightCount, uLightPos[], uLightDir[] (towards the light), uLightColor[], uLightParam[] (type, range,
// cosine of the cone's half), uLightInner[] (where its edge starts fading)
struct LightUniforms {
    int count = 0;
    float pos[kMaxLights * 3] = {}, dir[kMaxLights * 3] = {}, color[kMaxLights * 3] = {}, param[kMaxLights * 3] = {};
    float inner[kMaxLights] = {};
};
LightUniforms packLights(std::vector<Light> lights);
std::vector<Light> sceneLights(const std::vector<SceneObject>& objects);   // a model's lights, alive, shown and on

} // namespace shading
} // namespace animus
