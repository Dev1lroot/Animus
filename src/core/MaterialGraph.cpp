// SPDX-License-Identifier: AGPL-3.0-or-later
#include "MaterialGraph.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <set>

namespace animus {

std::string NodeEmit::option(const std::string& key) const {
    if (!options) return {};
    auto it = options->find(key);
    return it == options->end() ? std::string() : it->second;
}

namespace {

// ---- GLSL bits ---------------------------------------------------------------------------------------------

std::string glslType(int size) {
    switch (size) {
    case 2: return "vec2";
    case 3: return "vec3";
    case 4: return "vec4";
    default: return "float";
    }
}

std::string num(double v) {
    if (!std::isfinite(v)) v = 0;
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    std::string s = buf;
    if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
    return s;
}

// An expression of size `from` as one of size `to`.
std::string convert(const std::string& e, int from, int to) {
    if (from == to) return e;
    if (from == 1) return glslType(to) + "(" + e + ")";
    if (to == 1) return "(" + e + ").x";
    if (to < from) return "(" + e + ")." + std::string("xyzw").substr(0, to);
    if (from == 2 && to == 3) return "vec3(" + e + ", 0.0)";
    if (from == 2 && to == 4) return "vec4(" + e + ", 0.0, 1.0)";
    return "vec4(" + e + ", 1.0)";   // (3 to 4)
}

float toLinear(float c) { return c <= 0 ? 0.f : std::pow(c, 2.2f); }

std::string literal(const std::array<float, 4>& v, int size, bool color) {
    std::array<float, 4> w = v;
    if (color)
        for (int i = 0; i < 3; ++i) w[i] = toLinear(w[i]);
    if (size == 1) return num(w[0]);
    std::string s = glslType(size) + "(";
    for (int i = 0; i < size; ++i) s += (i ? ", " : "") + num(w[i]);
    return s + ")";
}

// Shared functions the nodes call, by name, in the order they must appear (later ones use earlier ones).
const std::vector<std::pair<std::string, std::string>>& helperSources() {
    static const std::vector<std::pair<std::string, std::string>> h = {
        {"mt_hash", R"(float mt_hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
vec2 mt_hash2(vec2 p) {
    float n = mt_hash(p);
    return vec2(n, mt_hash(p + n * 17.17));
}
)"},
        {"mt_noise", R"(float mt_noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(mt_hash(i), mt_hash(i + vec2(1.0, 0.0)), u.x),
               mix(mt_hash(i + vec2(0.0, 1.0)), mt_hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
)"},
        {"mt_fbm", R"(float mt_fbm(vec2 p, float octaves) {
    float v = 0.0, a = 0.5, total = 0.0;
    for (int i = 0; i < 8; ++i) {
        if (float(i) >= octaves) break;
        v += a * mt_noise(p);
        total += a;
        p = p * 2.03 + vec2(17.0, 9.0);
        a *= 0.5;
    }
    return v / max(total, 1e-4);
}
)"},
        {"mt_voronoi", R"(vec2 mt_voronoi(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    float d = 8.0, cell = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            vec2 g = vec2(float(x), float(y));
            vec2 r = g + mt_hash2(i + g) - f;
            float dd = dot(r, r);
            if (dd < d) { d = dd; cell = mt_hash(i + g + vec2(7.1, 3.7)); }
        }
    return vec2(sqrt(d), cell);
}
)"},
        {"mt_bricks", R"(vec2 mt_bricks(vec2 uv, vec2 count, float mortar) {
    vec2 p = uv * count;
    if (fract(floor(p.y) * 0.5) > 0.25) p.x += 0.5;
    vec2 f = fract(p);
    vec2 d = min(f, 1.0 - f) / max(count, vec2(1e-4));
    float m = mortar / max(count.y, 1e-4);
    return vec2(smoothstep(m * 0.8, m, min(d.x, d.y)), mt_hash(floor(p) + vec2(3.3, 1.7)));
}
)"},
        {"mt_hsv", R"(vec3 mt_rgb2hsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-10)), d / (q.x + 1e-10), q.x);
}
vec3 mt_hsv2rgb(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
)"},
        {"mt_normalmap", R"(vec3 mt_normalMap(vec3 N, vec3 P, vec2 uv, vec3 t, float k) {
    vec3 dp1 = dFdx(P), dp2 = dFdy(P);
    vec2 du1 = dFdx(uv), du2 = dFdy(uv);
    vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
    vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
    float s = max(dot(T, T), dot(B, B));
    if (s < 1e-20) return N;
    s = inversesqrt(s);
    t = t * 2.0 - 1.0;
    t.xy *= k;
    return normalize(T * s * t.x + B * s * t.y + N * max(t.z, 1e-3));
}
)"},
        {"mt_bump", R"(vec3 mt_bump(vec3 N, vec3 P, float h, float k) {
    vec3 dpx = dFdx(P), dpy = dFdy(P);
    float dhx = dFdx(h), dhy = dFdy(h);
    vec3 r1 = cross(dpy, N), r2 = cross(N, dpx);
    float det = dot(dpx, r1);
    if (abs(det) < 1e-20) return N;
    vec3 g = sign(det) * (dhx * r1 + dhy * r2);
    return normalize(abs(det) * N - k * 0.1 * g);
}
)"},
    };
    return h;
}

// ---- the node library ----------------------------------------------------------------------------------------

PortDef in(const std::string& n, int size, std::array<float, 4> def = {0, 0, 0, 0}) {
    PortDef p;
    p.name = n, p.size = size, p.def = def;
    return p;
}
PortDef colorIn(const std::string& n, std::array<float, 4> def) {
    PortDef p = in(n, 3, def);
    p.color = true;
    return p;
}
PortDef implicitIn(const std::string& n, int size, const std::string& glsl) {
    PortDef p = in(n, size);
    p.implicit = glsl;
    return p;
}
PortDef valueOnly(const std::string& n, int size, std::array<float, 4> def, bool color = false) {
    PortDef p = in(n, size, def);
    p.socket = false;
    p.color = color;
    return p;
}
PortDef out(const std::string& n, int size) { return in(n, size); }
NodeOption choice(const std::string& key, const std::string& label, std::vector<std::string> choices, const std::string& def = "0") {
    NodeOption o;
    o.key = key, o.label = label, o.kind = NodeOption::Choice, o.choices = std::move(choices), o.def = def;
    return o;
}
NodeOption text(const std::string& key, const std::string& label, const std::string& def, NodeOption::Kind kind = NodeOption::Text) {
    NodeOption o;
    o.key = key, o.label = label, o.kind = kind, o.def = def;
    return o;
}

NodeCode one(const std::string& e) { return {{}, {e}}; }

const char* kMapSamplers[] = {"_BaseMap", "_NormalMap", "_MetallicMap", "_RoughnessMap", "_OcclusionMap", "_HeightMap", "_EmissionMap", "_OpacityMap"};

std::vector<NodeType> makeTypes() {
    std::vector<NodeType> t;
    auto add = [&](NodeType n) { t.push_back(std::move(n)); };

    // -- Output
    add({"output", "Surface Output", "Output", "What the surface is. Inputs left empty keep the material's own value (its colour, maps, sliders).",
         {colorIn("Albedo", {0.8f, 0.8f, 0.8f, 1}), in("Metallic", 1), in("Roughness", 1, {0.6f}), in("Normal", 3, {0, 0, 1, 0}),
          colorIn("Emission", {0, 0, 0, 1}), in("Occlusion", 1, {1}), in("Alpha", 1, {1})},
         {}, {}, {}, nullptr});

    // -- Input
    add({"surface", "Surface Inputs", "Input", "The material's own surface before the graph: its colour and maps, and where the pixel is.",
         {},
         {out("Albedo", 3), out("Metallic", 1), out("Roughness", 1), out("Normal", 3), out("Emission", 3), out("Occlusion", 1),
          out("Alpha", 1), out("UV", 2), out("Position", 3), out("View", 3)},
         {}, {},
         [](const NodeEmit&) {
             return NodeCode{{}, {"s.albedo", "s.metallic", "s.roughness", "s.normal", "s.emission", "s.ao", "s.alpha", "s.uv", "s.worldPos", "s.viewDir"}};
         }});
    add({"uv", "UV", "Input", "The texture coordinates (one tile is 0 .. 1).", {}, {out("UV", 2)}, {}, {}, [](const NodeEmit&) { return one("s.uv"); }});
    add({"position", "World Position", "Input", "Where the pixel is in the world, in metres.", {}, {out("Position", 3)}, {}, {},
         [](const NodeEmit&) { return one("s.worldPos"); }});
    add({"view", "View Direction", "Input", "From the surface towards the eye.", {}, {out("View", 3)}, {}, {},
         [](const NodeEmit&) { return one("s.viewDir"); }});
    add({"time", "Time", "Input", "Seconds since the start (keeps the view moving).", {in("Speed", 1, {1})}, {out("Time", 1), out("Sine", 1)}, {}, {},
         [](const NodeEmit& e) { return NodeCode{{}, {"_Time * " + e.in[0], "sin(_Time * " + e.in[0] + ")"}}; }});
    add({"fresnel", "Fresnel", "Input", "Bright at the grazing edges, dark facing the eye.",
         {in("Power", 1, {5}), implicitIn("Normal", 3, "s.normal")}, {out("Fresnel", 1)}, {}, {},
         [](const NodeEmit& e) { return one("pow(1.0 - clamp(dot(normalize(" + e.in[1] + "), s.viewDir), 0.0, 1.0), " + e.in[0] + ")"); }});

    // -- Constant
    add({"float", "Value", "Constant", "A number.", {valueOnly("Value", 1, {0.5f})}, {out("Value", 1)}, {}, {},
         [](const NodeEmit& e) { return one(e.in[0]); }});
    add({"color", "Colour", "Constant", "A colour.", {valueOnly("Colour", 3, {0.8f, 0.3f, 0.2f, 1}, true)}, {out("Colour", 3)}, {}, {},
         [](const NodeEmit& e) { return one(e.in[0]); }});
    add({"vec2", "Vector 2", "Constant", "Two numbers.", {valueOnly("Value", 2, {0, 0, 0, 0})}, {out("Vector", 2)}, {}, {},
         [](const NodeEmit& e) { return one(e.in[0]); }});
    add({"vec3", "Vector 3", "Constant", "Three numbers.", {valueOnly("Value", 3, {0, 0, 1, 0})}, {out("Vector", 3)}, {}, {},
         [](const NodeEmit& e) { return one(e.in[0]); }});
    add({"vec4", "Vector 4", "Constant", "Four numbers.", {valueOnly("Value", 4, {0, 0, 0, 1})}, {out("Vector", 4)}, {}, {},
         [](const NodeEmit& e) { return one(e.in[0]); }});

    // -- Parameter (a uniform: a slider or colour in Forma's material editor, per material)
    add({"param_float", "Number Parameter", "Parameter",
         "A slider in Forma's material editor (a uniform of the shader); its value here is the default.",
         {valueOnly("Default", 1, {0.5f})}, {out("Value", 1)},
         {text("name", "Name", "_Amount"), text("min", "Minimum", "0", NodeOption::Number), text("max", "Maximum", "1", NodeOption::Number)}, {},
         [](const NodeEmit& e) { return one(e.option("name")); }});
    add({"param_color", "Colour Parameter", "Parameter",
         "A colour in Forma's material editor (a uniform of the shader); its value here is the default.",
         {valueOnly("Default", 3, {1, 1, 1, 1}, true)}, {out("Colour", 3)}, {text("name", "Name", "_Tint")}, {},
         [](const NodeEmit& e) { return one("pow(max(" + e.option("name") + ", vec3(0.0)), vec3(2.2))"); }});

    // -- Texture
    add({"texture", "Texture Map", "Texture",
         "One of the material's pictures (set them in the Material panel). Base and Emission come out in linear light.",
         {implicitIn("UV", 2, "s.uv")}, {out("Colour", 3), out("Alpha", 1), out("Red", 1)},
         {choice("map", "Map", {"Base Colour", "Normal", "Metallic", "Roughness", "Occlusion", "Height", "Emission", "Opacity"})}, {},
         [](const NodeEmit& e) {
             int m = std::atoi(e.option("map").c_str());
             if (m < 0 || m > 7) m = 0;
             const std::string tx = e.var + "_t";
             NodeCode c;
             c.pre = "vec4 " + tx + " = texture(" + kMapSamplers[m] + ", " + e.in[0] + ");\n";
             const bool lin = m == 0 || m == 6;
             c.outs = {lin ? "pow(max(" + tx + ".rgb, vec3(0.0)), vec3(2.2))" : tx + ".rgb", tx + ".a", tx + ".r"};
             return c;
         }});
    add({"normal_map", "Normal Map", "Texture", "Turns a normal map's colour (from a Texture Map) into the surface's normal.",
         {in("Colour", 3, {0.5f, 0.5f, 1, 0}), in("Strength", 1, {1}), implicitIn("UV", 2, "s.uv"), implicitIn("Normal", 3, "s.normal")},
         {out("Normal", 3)}, {}, {"mt_normalmap"},
         [](const NodeEmit& e) { return one("mt_normalMap(" + e.in[3] + ", s.worldPos, " + e.in[2] + ", " + e.in[0] + ", " + e.in[1] + ")"); }});
    add({"bump", "Bump", "Texture", "Tilts the normal by a height (a noise, a map's red ...): bumps without a normal map.",
         {in("Height", 1), in("Strength", 1, {1}), implicitIn("Normal", 3, "s.normal")}, {out("Normal", 3)}, {}, {"mt_bump"},
         [](const NodeEmit& e) { return one("mt_bump(" + e.in[2] + ", s.worldPos, " + e.in[0] + ", " + e.in[1] + ")"); }});

    // -- Math (any size)
    auto binary = [&](const std::string& id, const std::string& title, const std::string& help, float a, float b,
                      std::function<std::string(const std::string&, const std::string&)> f) {
        add({id, title, "Math", help, {in("A", 0, {a, a, a, a}), in("B", 0, {b, b, b, b})}, {out("Result", 0)}, {}, {},
             [f](const NodeEmit& e) { return one(f(e.in[0], e.in[1])); }});
    };
    auto unary = [&](const std::string& id, const std::string& title, const std::string& help,
                     std::function<std::string(const std::string&, const NodeEmit&)> f) {
        add({id, title, "Math", help, {in("In", 0)}, {out("Result", 0)}, {}, {}, [f](const NodeEmit& e) { return one(f(e.in[0], e)); }});
    };
    binary("add", "Add", "A + B", 0, 0, [](auto a, auto b) { return "(" + a + " + " + b + ")"; });
    binary("subtract", "Subtract", "A - B", 0, 0, [](auto a, auto b) { return "(" + a + " - " + b + ")"; });
    binary("multiply", "Multiply", "A x B", 1, 1, [](auto a, auto b) { return "(" + a + " * " + b + ")"; });
    binary("divide", "Divide", "A / B (never by zero)", 1, 1, [](auto a, auto b) { return "(" + a + " / max(abs(" + b + "), 1e-6) * sign(" + b + " + 1e-12))"; });
    binary("power", "Power", "A to the power B", 1, 2, [](auto a, auto b) { return "pow(max(" + a + ", 0.0), " + b + ")"; });
    binary("min", "Minimum", "The smaller of A and B", 0, 1, [](auto a, auto b) { return "min(" + a + ", " + b + ")"; });
    binary("max", "Maximum", "The larger of A and B", 0, 1, [](auto a, auto b) { return "max(" + a + ", " + b + ")"; });
    binary("mod", "Modulo", "What is left of A after taking B out as often as it goes", 0, 1, [](auto a, auto b) { return "mod(" + a + ", " + b + ")"; });
    add({"mix", "Mix", "Math", "From A (at T = 0) to B (at T = 1).", {in("A", 0), in("B", 0, {1, 1, 1, 1}), in("T", 1, {0.5f})},
         {out("Result", 0)}, {}, {}, [](const NodeEmit& e) { return one("mix(" + e.in[0] + ", " + e.in[1] + ", " + e.in[2] + ")"); }});
    add({"clamp", "Clamp", "Math", "Kept between Minimum and Maximum.", {in("In", 0), in("Minimum", 1, {0}), in("Maximum", 1, {1})},
         {out("Result", 0)}, {}, {}, [](const NodeEmit& e) { return one("clamp(" + e.in[0] + ", " + e.in[1] + ", " + e.in[2] + ")"); }});
    add({"remap", "Remap", "Math", "From one range to another.",
         {in("In", 0), in("From Min", 1, {0}), in("From Max", 1, {1}), in("To Min", 1, {0}), in("To Max", 1, {1})}, {out("Result", 0)}, {}, {},
         [](const NodeEmit& e) {
             return one("(" + e.in[3] + " + (" + e.in[0] + " - " + e.in[1] + ") * (" + e.in[4] + " - " + e.in[3] + ") / max(" + e.in[2] + " - " + e.in[1] + ", 1e-6))");
         }});
    add({"step", "Step", "Math", "0 below Edge, 1 from it on.", {in("Edge", 1, {0.5f}), in("In", 0)}, {out("Result", 0)}, {}, {},
         [](const NodeEmit& e) { return one("step(" + e.in[0] + ", " + e.in[1] + ")"); }});
    add({"smoothstep", "Smooth Step", "Math", "0 below Edge 1, 1 above Edge 2, smoothly between.",
         {in("Edge 1", 1, {0}), in("Edge 2", 1, {1}), in("In", 0)}, {out("Result", 0)}, {}, {},
         [](const NodeEmit& e) { return one("smoothstep(" + e.in[0] + ", " + e.in[1] + ", " + e.in[2] + ")"); }});
    unary("one_minus", "One Minus", "1 - In", [](auto a, auto&) { return "(1.0 - " + a + ")"; });
    unary("negate", "Negate", "-In", [](auto a, auto&) { return "(-" + a + ")"; });
    unary("abs", "Absolute", "Without its sign", [](auto a, auto&) { return "abs(" + a + ")"; });
    unary("floor", "Floor", "Rounded down", [](auto a, auto&) { return "floor(" + a + ")"; });
    unary("fract", "Fraction", "What is after the point", [](auto a, auto&) { return "fract(" + a + ")"; });
    unary("sin", "Sine", "sin(In), In in radians", [](auto a, auto&) { return "sin(" + a + ")"; });
    unary("cos", "Cosine", "cos(In), In in radians", [](auto a, auto&) { return "cos(" + a + ")"; });
    unary("sqrt", "Square Root", "sqrt(In)", [](auto a, auto&) { return "sqrt(max(" + a + ", 0.0))"; });
    unary("saturate", "Saturate", "Kept between 0 and 1", [](auto a, auto&) { return "clamp(" + a + ", 0.0, 1.0)"; });

    // -- Vector
    add({"split", "Split", "Vector", "A vector's parts.", {in("Vector", 4)}, {out("X", 1), out("Y", 1), out("Z", 1), out("W", 1)}, {}, {},
         [](const NodeEmit& e) {
             const std::string v = e.var + "_v";
             return NodeCode{"vec4 " + v + " = " + e.in[0] + ";\n", {v + ".x", v + ".y", v + ".z", v + ".w"}};
         }});
    add({"combine", "Combine", "Vector", "A vector from its parts.", {in("X", 1), in("Y", 1), in("Z", 1), in("W", 1, {1})},
         {out("Vector", 4), out("RGB", 3), out("XY", 2)}, {}, {},
         [](const NodeEmit& e) {
             const std::string v = e.var + "_v";
             return NodeCode{"vec4 " + v + " = vec4(" + e.in[0] + ", " + e.in[1] + ", " + e.in[2] + ", " + e.in[3] + ");\n", {v, v + ".xyz", v + ".xy"}};
         }});
    add({"dot", "Dot Product", "Vector", "A . B", {in("A", 3, {0, 0, 1, 0}), in("B", 3, {0, 0, 1, 0})}, {out("Result", 1)}, {}, {},
         [](const NodeEmit& e) { return one("dot(" + e.in[0] + ", " + e.in[1] + ")"); }});
    add({"cross", "Cross Product", "Vector", "A x B", {in("A", 3, {1, 0, 0, 0}), in("B", 3, {0, 1, 0, 0})}, {out("Result", 3)}, {}, {},
         [](const NodeEmit& e) { return one("cross(" + e.in[0] + ", " + e.in[1] + ")"); }});
    unary("normalize", "Normalize", "Made one long", [](auto a, auto& e) { return e.width == 1 ? std::string("sign(" + a + ")") : "normalize(" + a + ")"; });
    add({"length", "Length", "Vector", "How long a vector is.", {in("In", 0)}, {out("Length", 1)}, {}, {},
         [](const NodeEmit& e) { return one("length(" + e.in[0] + ")"); }});
    add({"distance", "Distance", "Vector", "How far A is from B.", {in("A", 0), in("B", 0)}, {out("Distance", 1)}, {}, {},
         [](const NodeEmit& e) { return one("distance(" + e.in[0] + ", " + e.in[1] + ")"); }});
    // the any-size ones above sit in Math; these are vectors
    for (NodeType& n : t)
        if (n.id == "normalize") n.category = "Vector";

    // -- Colour
    add({"gradient", "Gradient", "Colour", "From colour A (at T = 0) to colour B (at T = 1).",
         {in("T", 1, {0.5f}), colorIn("A", {0.1f, 0.1f, 0.1f, 1}), colorIn("B", {0.9f, 0.9f, 0.9f, 1})}, {out("Colour", 3)}, {}, {},
         [](const NodeEmit& e) { return one("mix(" + e.in[1] + ", " + e.in[2] + ", clamp(" + e.in[0] + ", 0.0, 1.0))"); }});
    add({"hsv", "Hue / Saturation / Value", "Colour", "Turns the hue (0 .. 1 a whole turn), scales saturation and brightness.",
         {colorIn("Colour", {0.8f, 0.3f, 0.2f, 1}), in("Hue", 1, {0}), in("Saturation", 1, {1}), in("Value", 1, {1})}, {out("Colour", 3)}, {}, {"mt_hsv"},
         [](const NodeEmit& e) {
             const std::string h = e.var + "_h";
             return NodeCode{"vec3 " + h + " = mt_rgb2hsv(" + e.in[0] + ");\n",
                             {"mt_hsv2rgb(vec3(fract(" + h + ".x + " + e.in[1] + "), clamp(" + h + ".y * " + e.in[2] + ", 0.0, 1.0), " + h + ".z * " + e.in[3] + "))"}};
         }});
    add({"grayscale", "Grayscale", "Colour", "A colour's brightness.", {colorIn("Colour", {0.8f, 0.3f, 0.2f, 1})}, {out("Value", 1)}, {}, {},
         [](const NodeEmit& e) { return one("dot(" + e.in[0] + ", vec3(0.2126, 0.7152, 0.0722))"); }});
    add({"contrast", "Brightness / Contrast", "Colour", "Brighter and with more contrast.",
         {colorIn("Colour", {0.5f, 0.5f, 0.5f, 1}), in("Brightness", 1, {0}), in("Contrast", 1, {1})}, {out("Colour", 3)}, {}, {},
         [](const NodeEmit& e) { return one("max((" + e.in[0] + " - 0.18) * " + e.in[2] + " + 0.18 + " + e.in[1] + ", vec3(0.0))"); }});

    // -- UV
    add({"tiling", "Tiling and Offset", "UV", "More tiles and shifted.", {implicitIn("UV", 2, "s.uv"), in("Tiling", 2, {1, 1}), in("Offset", 2, {0, 0})},
         {out("UV", 2)}, {}, {}, [](const NodeEmit& e) { return one("(" + e.in[0] + " * " + e.in[1] + " + " + e.in[2] + ")"); }});
    add({"rotate_uv", "Rotate UV", "UV", "Turned about a centre (degrees).", {implicitIn("UV", 2, "s.uv"), in("Centre", 2, {0.5f, 0.5f}), in("Angle", 1, {45})},
         {out("UV", 2)}, {}, {},
         [](const NodeEmit& e) {
             const std::string a = e.var + "_a";
             return NodeCode{"float " + a + " = radians(" + e.in[2] + ");\n",
                             {"(mat2(cos(" + a + "), sin(" + a + "), -sin(" + a + "), cos(" + a + ")) * (" + e.in[0] + " - " + e.in[1] + ") + " + e.in[1] + ")"}};
         }});
    add({"panner", "Panner", "UV", "Slides over time (tiles a second).", {implicitIn("UV", 2, "s.uv"), in("Speed", 2, {0.1f, 0})}, {out("UV", 2)}, {}, {},
         [](const NodeEmit& e) { return one("(" + e.in[0] + " + " + e.in[1] + " * _Time)"); }});
    add({"world_uv", "World Projection", "UV", "Coordinates from where the pixel is in the world, seen along an axis (metres).",
         {in("Scale", 1, {1})}, {out("UV", 2)}, {choice("axis", "Seen along", {"Z (from above)", "X", "Y"})}, {},
         [](const NodeEmit& e) {
             const std::string a = e.option("axis");
             const std::string sw = a == "1" ? "yz" : a == "2" ? "xz" : "xy";
             return one("(s.worldPos." + sw + " * " + e.in[0] + ")");
         }});

    // -- Procedural
    add({"noise", "Noise", "Procedural", "Smooth random values, 0 .. 1.", {implicitIn("UV", 2, "s.uv"), in("Scale", 1, {8})}, {out("Value", 1)}, {},
         {"mt_hash", "mt_noise"}, [](const NodeEmit& e) { return one("mt_noise(" + e.in[0] + " * " + e.in[1] + ")"); }});
    add({"fbm", "Cloud Noise", "Procedural", "Noise on noise (fractal): clouds, marble, dirt. 0 .. 1.",
         {implicitIn("UV", 2, "s.uv"), in("Scale", 1, {4}), in("Detail", 1, {5})}, {out("Value", 1)}, {}, {"mt_hash", "mt_noise", "mt_fbm"},
         [](const NodeEmit& e) { return one("mt_fbm(" + e.in[0] + " * " + e.in[1] + ", " + e.in[2] + ")"); }});
    add({"voronoi", "Cells", "Procedural", "Voronoi cells: the distance to the nearest point, and a random value per cell.",
         {implicitIn("UV", 2, "s.uv"), in("Scale", 1, {6})}, {out("Distance", 1), out("Cell", 1)}, {}, {"mt_hash", "mt_voronoi"},
         [](const NodeEmit& e) {
             const std::string v = e.var + "_c";
             return NodeCode{"vec2 " + v + " = mt_voronoi(" + e.in[0] + " * " + e.in[1] + ");\n", {v + ".x", v + ".y"}};
         }});
    add({"checker", "Checker", "Procedural", "A chessboard of 0 and 1.", {implicitIn("UV", 2, "s.uv"), in("Scale", 1, {4})}, {out("Value", 1)}, {}, {},
         [](const NodeEmit& e) {
             const std::string p = e.var + "_p";
             return NodeCode{"vec2 " + p + " = floor(" + e.in[0] + " * " + e.in[1] + ");\n", {"mod(" + p + ".x + " + p + ".y, 2.0)"}};
         }});
    add({"bricks", "Bricks", "Procedural", "A wall of bricks: 1 on the bricks, 0 in the mortar, and a random value per brick.",
         {implicitIn("UV", 2, "s.uv"), in("Count", 2, {2, 4}), in("Mortar", 1, {0.08f})}, {out("Brick", 1), out("Random", 1)}, {},
         {"mt_hash", "mt_bricks"},
         [](const NodeEmit& e) {
             const std::string v = e.var + "_b";
             return NodeCode{"vec2 " + v + " = mt_bricks(" + e.in[0] + ", " + e.in[1] + ", " + e.in[2] + ");\n", {v + ".x", v + ".y"}};
         }});
    add({"waves", "Waves", "Procedural", "Stripes that rise and fall smoothly, 0 .. 1.",
         {implicitIn("UV", 2, "s.uv"), in("Scale", 1, {4}), in("Angle", 1, {0}), in("Distortion", 1, {0})}, {out("Value", 1)}, {}, {"mt_hash", "mt_noise"},
         [](const NodeEmit& e) {
             const std::string a = e.var + "_a";
             return NodeCode{"float " + a + " = radians(" + e.in[2] + ");\n",
                             {"(0.5 + 0.5 * sin((dot(" + e.in[0] + ", vec2(cos(" + a + "), sin(" + a + "))) * " + e.in[1] + " + " + e.in[3] + " * mt_noise(" +
                              e.in[0] + " * " + e.in[1] + ")) * 6.2831853))"}};
         }});

    // -- Custom code
    add({"custom", "Custom Code", "Custom",
         "Your own GLSL: an expression of A, B, C, D (each a vec4), or a function body ending in return. Gives a vec4.",
         {in("A", 4, {0, 0, 0, 0}), in("B", 4, {0, 0, 0, 0}), in("C", 4, {0, 0, 0, 0}), in("D", 4, {0, 0, 0, 0})},
         {out("Result", 4), out("RGB", 3), out("X", 1)}, {text("code", "Code", "A * B", NodeOption::Code)}, {},
         [](const NodeEmit& e) {
             const std::string v = e.var + "_r";
             return NodeCode{"vec4 " + v + " = mt_" + e.var + "(" + e.in[0] + ", " + e.in[1] + ", " + e.in[2] + ", " + e.in[3] + ");\n", {v, v + ".xyz", v + ".x"}};
         }});
    return t;
}

bool validName(const std::string& n) {
    if (n.empty() || n.size() > 48) return false;
    if (!(std::isalpha((unsigned char)n[0]) || n[0] == '_')) return false;
    for (char c : n)
        if (!(std::isalnum((unsigned char)c) || c == '_')) return false;
    if (n.rfind("gl_", 0) == 0 || n.rfind("mt_", 0) == 0 || (n.size() > 1 && n[0] == 'u' && std::isupper((unsigned char)n[1]))) return false;
    static const std::set<std::string> reserved = {"_Time", "_BaseMap", "_NormalMap", "_MetallicMap", "_RoughnessMap", "_OcclusionMap", "_HeightMap",
                                                   "_EmissionMap", "_OpacityMap", "s", "PI", "lin", "main", "surface", "Surface"};
    return !reserved.count(n);
}

// (a Number Parameter's default)
float v0(const GraphNode& n) { return n.values.empty() ? 0.f : n.values[0][0]; }

double numberOption(const GraphNode& n, const char* key, double def) {
    auto it = n.options.find(key);
    if (it == n.options.end()) return def;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    return end && end != it->second.c_str() && std::isfinite(v) ? v : def;
}

} // namespace

// ---- the library -------------------------------------------------------------------------------------------------

const std::vector<NodeType>& nodeTypes() {
    static const std::vector<NodeType> types = makeTypes();
    return types;
}

const NodeType* nodeType(const std::string& id) {
    for (const NodeType& t : nodeTypes())
        if (t.id == id) return &t;
    return nullptr;
}

std::vector<std::string> nodeCategories() {
    std::vector<std::string> out;
    for (const NodeType& t : nodeTypes())
        if (std::find(out.begin(), out.end(), t.category) == out.end()) out.push_back(t.category);
    return out;
}

const char* graphShaderMark() { return "// Materia node graph"; }

// ---- the graph -----------------------------------------------------------------------------------------------------

GraphNode* MaterialGraph::node(int id) {
    for (GraphNode& n : nodes)
        if (n.id == id) return &n;
    return nullptr;
}

const GraphNode* MaterialGraph::node(int id) const {
    for (const GraphNode& n : nodes)
        if (n.id == id) return &n;
    return nullptr;
}

int MaterialGraph::add(const std::string& type, double x, double y) {
    const NodeType* t = nodeType(type);
    if (!t) return 0;
    for (const GraphNode& n : nodes) nextId = std::max(nextId, n.id + 1);
    GraphNode n;
    n.id = nextId++;
    n.type = type;
    n.x = x, n.y = y;
    for (const PortDef& p : t->inputs) n.values.push_back(p.def);
    for (const NodeOption& o : t->options) n.options[o.key] = o.def;
    nodes.push_back(n);
    return n.id;
}

void MaterialGraph::remove(int id) {
    std::erase_if(nodes, [id](const GraphNode& n) { return n.id == id; });
    std::erase_if(links, [id](const GraphLink& l) { return l.from == id || l.to == id; });
}

const GraphLink* MaterialGraph::linkInto(int to, int in) const {
    for (const GraphLink& l : links)
        if (l.to == to && l.in == in) return &l;
    return nullptr;
}

void MaterialGraph::disconnect(int to, int in) {
    std::erase_if(links, [&](const GraphLink& l) { return l.to == to && l.in == in; });
}

bool MaterialGraph::reaches(int from, int to) const {
    std::vector<int> todo{from};
    std::set<int> seen;
    while (!todo.empty()) {
        const int n = todo.back();
        todo.pop_back();
        if (n == to) return true;
        if (!seen.insert(n).second) continue;
        for (const GraphLink& l : links)
            if (l.from == n) todo.push_back(l.to);
    }
    return false;
}

bool MaterialGraph::connect(int from, int out, int to, int in, std::string* why) {
    auto fail = [&](const char* w) {
        if (why) *why = w;
        return false;
    };
    const GraphNode* a = node(from);
    const GraphNode* b = node(to);
    if (!a || !b) return fail("no such node");
    const NodeType* ta = nodeType(a->type);
    const NodeType* tb = nodeType(b->type);
    if (!ta || !tb || out < 0 || out >= (int)ta->outputs.size() || in < 0 || in >= (int)tb->inputs.size() || !tb->inputs[size_t(in)].socket)
        return fail("no such socket");
    if (from == to || reaches(to, from)) return fail("that would make a loop");
    disconnect(to, in);
    links.push_back({from, out, to, in});
    return true;
}

int MaterialGraph::outputNode() const {
    for (const GraphNode& n : nodes)
        if (n.type == "output") return n.id;
    return 0;
}

void MaterialGraph::normalize() {
    for (GraphNode& n : nodes) {
        nextId = std::max(nextId, n.id + 1);
        const NodeType* t = nodeType(n.type);
        if (!t) continue;
        for (size_t i = n.values.size(); i < t->inputs.size(); ++i) n.values.push_back(t->inputs[i].def);
        n.values.resize(t->inputs.size());
        for (const NodeOption& o : t->options)
            if (!n.options.count(o.key)) n.options[o.key] = o.def;
    }
    // links that name nothing are dropped
    std::erase_if(links, [&](const GraphLink& l) {
        const GraphNode* a = node(l.from);
        const GraphNode* b = node(l.to);
        const NodeType* ta = a ? nodeType(a->type) : nullptr;
        const NodeType* tb = b ? nodeType(b->type) : nullptr;
        return !ta || !tb || l.out < 0 || l.out >= (int)ta->outputs.size() || l.in < 0 || l.in >= (int)tb->inputs.size();
    });
}

std::map<int, std::vector<int>> MaterialGraph::outputSizes() const {
    std::map<int, std::vector<int>> sizes;
    std::set<int> busy;
    std::function<const std::vector<int>&(int)> of = [&](int id) -> const std::vector<int>& {
        static const std::vector<int> none;
        if (auto it = sizes.find(id); it != sizes.end()) return it->second;
        const GraphNode* n = node(id);
        const NodeType* t = n ? nodeType(n->type) : nullptr;
        if (!t || !busy.insert(id).second) return none;   // (a loop: sizes of 1)
        int width = 1;
        for (size_t i = 0; i < t->inputs.size(); ++i) {
            if (t->inputs[i].size != 0) continue;
            if (const GraphLink* l = linkInto(id, (int)i)) {
                const std::vector<int>& s = of(l->from);
                if (l->out >= 0 && l->out < (int)s.size()) width = std::max(width, s[size_t(l->out)]);
            }
        }
        std::vector<int> outs;
        for (const PortDef& p : t->outputs) outs.push_back(p.size == 0 ? width : p.size);
        busy.erase(id);
        return sizes[id] = outs;
    };
    for (const GraphNode& n : nodes) of(n.id);
    return sizes;
}

// ---- the shader -----------------------------------------------------------------------------------------------------

bool compileGraph(const MaterialGraph& g, std::string& glsl, std::string* error) {
    auto fail = [&](const std::string& w) {
        if (error) *error = w;
        return false;
    };
    const int outId = g.outputNode();
    if (!outId) return fail("The graph has no Surface Output node.");

    // The nodes the output needs, each after what it needs.
    std::vector<int> order;
    std::set<int> done, busy;
    bool loop = false;
    std::function<void(int)> visit = [&](int id) {
        if (done.count(id) || loop) return;
        if (!busy.insert(id).second) {
            loop = true;
            return;
        }
        for (const GraphLink& l : g.links)
            if (l.to == id) visit(l.from);
        busy.erase(id);
        done.insert(id);
        order.push_back(id);
    };
    visit(outId);
    if (loop) return fail("The graph has a loop: a node feeds itself.");

    const auto sizes = g.outputSizes();
    std::set<std::string> helpers;
    std::map<std::string, std::string> uniforms;   // name -> its declaration
    std::string functions, body;

    for (int id : order) {
        const GraphNode& n = *g.node(id);
        const NodeType* t = nodeType(n.type);
        if (!t) return fail("Unknown node \"" + n.type + "\": made by a newer Materia?");
        const std::string var = "n" + std::to_string(id);

        int width = 1;
        for (size_t i = 0; i < t->inputs.size(); ++i)
            if (t->inputs[i].size == 0)
                if (const GraphLink* l = g.linkInto(id, (int)i)) {
                    const auto& s = sizes.at(l->from);
                    if (l->out < (int)s.size()) width = std::max(width, s[size_t(l->out)]);
                }

        NodeEmit e;
        e.width = width;
        e.type = glslType(width);
        e.var = var;
        e.options = &n.options;
        for (size_t i = 0; i < t->inputs.size(); ++i) {
            const PortDef& p = t->inputs[i];
            const int need = p.size == 0 ? width : p.size;
            const std::array<float, 4> v = i < n.values.size() ? n.values[i] : p.def;
            if (const GraphLink* l = g.linkInto(id, (int)i); l && p.socket) {
                const auto& s = sizes.at(l->from);
                const int have = l->out < (int)s.size() ? s[size_t(l->out)] : 1;
                e.in.push_back(convert("n" + std::to_string(l->from) + "_" + std::to_string(l->out), have, need));
            } else if (!p.implicit.empty()) {
                e.in.push_back(p.implicit);
            } else {
                e.in.push_back(literal(v, need, p.color));
            }
        }

        if (n.type == "output") {
            static const char* fields[] = {"albedo", "metallic", "roughness", "normal", "emission", "ao", "alpha"};
            for (size_t i = 0; i < t->inputs.size() && i < 7; ++i)
                if (g.linkInto(id, (int)i)) body += "    s." + std::string(fields[i]) + " = " + e.in[i] + ";\n";
            continue;
        }

        if (n.type == "param_float" || n.type == "param_color") {
            const std::string name = e.option("name");
            if (!validName(name)) return fail("\"" + name + "\" cannot be a parameter's name: use letters, digits and _ (as _Speed).");
            std::string decl;
            if (n.type == "param_float") {
                const double lo = numberOption(n, "min", 0), hi = numberOption(n, "max", 1);
                decl = "uniform float " + name + "; // range(" + num(lo) + ", " + num(std::max(hi, lo + 1e-6)) + ") default(" + num(v0(n)) + ")";
            } else {
                const auto& c = n.values.empty() ? std::array<float, 4>{1, 1, 1, 1} : n.values[0];
                decl = "uniform vec3 " + name + "; // color default(" + num(c[0]) + ", " + num(c[1]) + ", " + num(c[2]) + ")";
            }
            auto [it, fresh] = uniforms.emplace(name, decl);
            if (!fresh && it->second.substr(0, it->second.find(';')) != decl.substr(0, decl.find(';')))
                return fail("Two parameters are called " + name + " but are not of the same kind.");
        }
        if (n.type == "custom") {
            std::string code = e.option("code");
            if (code.find("return") == std::string::npos) code = "    return vec4(" + code + ");";
            functions += "vec4 mt_" + var + "(vec4 A, vec4 B, vec4 C, vec4 D) {\n" + code + "\n}\n";
        }
        for (const std::string& h : t->helpers) helpers.insert(h);

        const NodeCode c = t->generate ? t->generate(e) : NodeCode{};
        if (!c.pre.empty()) {
            size_t at = 0;
            while (at < c.pre.size()) {
                size_t nl = c.pre.find('\n', at);
                if (nl == std::string::npos) nl = c.pre.size();
                body += "    " + c.pre.substr(at, nl - at) + "\n";
                at = nl + 1;
            }
        }
        const auto& outSizes = sizes.at(id);
        for (size_t k = 0; k < c.outs.size() && k < outSizes.size(); ++k)
            body += "    " + glslType(outSizes[k]) + " " + var + "_" + std::to_string(k) + " = " + c.outs[k] + ";\n";
    }

    std::string src = std::string(graphShaderMark()) + ": this code is made from the material's graph. Edit the graph in Materia.\n";
    for (const auto& [name, decl] : uniforms) src += decl + "\n";
    if (helpers.count("mt_noise") || helpers.count("mt_voronoi") || helpers.count("mt_bricks") || helpers.count("mt_fbm")) helpers.insert("mt_hash");
    for (const auto& [name, code] : helperSources())
        if (helpers.count(name)) src += code;
    src += functions;
    src += "void surface(inout Surface s) {\n" + body + "}\n";
    glsl = src;
    if (error) error->clear();
    return true;
}

// ---- starting points -------------------------------------------------------------------------------------------------

MaterialGraph defaultGraph() {
    MaterialGraph g;
    const int in = g.add("surface", -320, 0);
    const int out = g.add("output", 120, 0);
    for (int i = 0; i < 7; ++i) g.connect(in, i, out, i);
    return g;
}

std::vector<std::string> graphTemplates() {
    return {"Plain", "Glow Pulse", "Fresnel Rim", "Bricks", "Marble", "Cells", "Scrolling Lava", "Bumpy Noise"};
}

MaterialGraph graphTemplate(const std::string& name) {
    MaterialGraph g;
    auto set = [&](int id, int input, std::array<float, 4> v) { g.node(id)->values[size_t(input)] = v; };
    auto opt = [&](int id, const char* k, const std::string& v) { g.node(id)->options[k] = v; };
    const int sIn = g.add("surface", -700, -40);
    const int out = g.add("output", 260, 0);
    if (name == "Glow Pulse") {
        const int col = g.add("param_color", -460, 160);
        opt(col, "name", "_GlowColor");
        set(col, 0, {0.2f, 0.8f, 1, 1});
        const int speed = g.add("param_float", -700, 300);
        opt(speed, "name", "_Speed"), opt(speed, "max", "10");
        set(speed, 0, {2, 0, 0, 0});
        const int time = g.add("time", -460, 300);
        g.connect(speed, 0, time, 0);
        const int rm = g.add("remap", -240, 300);
        set(rm, 1, {-1}), set(rm, 3, {0.05f}), set(rm, 4, {0.6f});
        g.connect(time, 1, rm, 0);
        const int mul = g.add("multiply", 0, 200);
        g.connect(col, 0, mul, 0), g.connect(rm, 0, mul, 1);
        g.connect(sIn, 0, out, 0), g.connect(sIn, 2, out, 2), g.connect(mul, 0, out, 4);
    } else if (name == "Fresnel Rim") {
        const int fr = g.add("fresnel", -460, 180);
        const int col = g.add("param_color", -460, 320);
        opt(col, "name", "_RimColor");
        set(col, 0, {1, 0.45f, 0.1f, 1});
        const int mul = g.add("multiply", -200, 220);
        g.connect(fr, 0, mul, 0), g.connect(col, 0, mul, 1);
        g.connect(sIn, 0, out, 0), g.connect(sIn, 2, out, 2), g.connect(mul, 0, out, 4);
    } else if (name == "Bricks") {
        const int br = g.add("bricks", -460, 0);
        const int tint = g.add("remap", -240, 160);
        set(tint, 3, {0.75f}), set(tint, 4, {1.1f});
        g.connect(br, 1, tint, 0);
        const int brick = g.add("color", -460, -160);
        set(brick, 0, {0.62f, 0.25f, 0.17f, 1});
        const int brickT = g.add("multiply", -20, -120);
        g.connect(brick, 0, brickT, 0), g.connect(tint, 0, brickT, 1);
        const int mortar = g.add("color", -240, -260);
        set(mortar, 0, {0.72f, 0.70f, 0.66f, 1});
        const int mix = g.add("mix", 60, 40);
        g.connect(mortar, 0, mix, 0), g.connect(brickT, 0, mix, 1), g.connect(br, 0, mix, 2);
        const int rough = g.add("remap", 60, 220);
        set(rough, 3, {0.95f}), set(rough, 4, {0.7f});
        g.connect(br, 0, rough, 0);
        const int bump = g.add("bump", 60, 380);
        set(bump, 1, {2});
        g.connect(br, 0, bump, 0);
        g.connect(mix, 0, out, 0), g.connect(rough, 0, out, 2), g.connect(bump, 0, out, 3);
    } else if (name == "Marble") {
        const int uv = g.add("uv", -700, 200);
        const int waves = g.add("waves", -260, 200);
        set(waves, 1, {3}), set(waves, 2, {30}), set(waves, 3, {4});
        g.connect(uv, 0, waves, 0);
        const int pw = g.add("power", -60, 200);
        set(pw, 1, {3, 3, 3, 3});
        g.connect(waves, 0, pw, 0);
        const int gr = g.add("gradient", 60, 0);
        set(gr, 1, {0.93f, 0.92f, 0.9f, 1}), set(gr, 2, {0.25f, 0.27f, 0.3f, 1});
        g.connect(pw, 0, gr, 0);
        const int r = g.add("float", 60, 220);
        set(r, 0, {0.18f});
        g.connect(gr, 0, out, 0), g.connect(r, 0, out, 2);
    } else if (name == "Cells") {
        const int vo = g.add("voronoi", -460, 0);
        const int gr = g.add("gradient", -200, -80);
        set(gr, 1, {0.1f, 0.3f, 0.2f, 1}), set(gr, 2, {0.5f, 0.9f, 0.4f, 1});
        g.connect(vo, 1, gr, 0);
        const int edge = g.add("remap", -200, 160);   // (darker towards the cells' borders)
        set(edge, 1, {0.2f}), set(edge, 2, {0.9f}), set(edge, 3, {1}), set(edge, 4, {0.35f});
        const int sat = g.add("saturate", 20, 160);
        g.connect(vo, 0, edge, 0), g.connect(edge, 0, sat, 0);
        const int mul = g.add("multiply", 40, 0);
        g.connect(gr, 0, mul, 0), g.connect(sat, 0, mul, 1);
        g.connect(mul, 0, out, 0), g.connect(sIn, 2, out, 2);
    } else if (name == "Scrolling Lava") {
        const int pan = g.add("panner", -700, 140);
        set(pan, 1, {0.05f, 0.02f});
        const int fbm = g.add("fbm", -480, 140);
        g.connect(pan, 0, fbm, 0);
        const int hot = g.add("gradient", -220, 220);
        set(hot, 1, {0.3f, 0.02f, 0, 1}), set(hot, 2, {1, 0.75f, 0.2f, 1});
        const int sharp = g.add("power", -220, 60);
        set(sharp, 1, {3, 3, 3, 3});
        g.connect(fbm, 0, sharp, 0), g.connect(sharp, 0, hot, 0);
        const int glow = g.add("multiply", 20, 220);
        set(glow, 1, {3, 3, 3, 3});
        g.connect(hot, 0, glow, 0);
        const int dark = g.add("color", 20, -60);
        set(dark, 0, {0.05f, 0.04f, 0.04f, 1});
        const int r = g.add("float", 20, 80);
        set(r, 0, {0.85f});
        g.connect(dark, 0, out, 0), g.connect(r, 0, out, 2), g.connect(glow, 0, out, 4);
    } else if (name == "Bumpy Noise") {
        const int fbm = g.add("fbm", -460, 160);
        set(fbm, 1, {6});
        const int bump = g.add("bump", -200, 200);
        set(bump, 1, {3});
        g.connect(fbm, 0, bump, 0);
        g.connect(sIn, 0, out, 0), g.connect(sIn, 2, out, 2), g.connect(bump, 0, out, 3);
    } else {   // Plain
        return defaultGraph();
    }
    return g;
}

} // namespace animus
