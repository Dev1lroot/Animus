// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - materials: colour, texture image (stored as encoded bytes), PBR maps
// and an optional custom surface shader.
#pragma once

#include "MaterialGraph.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace animus {

struct Color {
    float r = 1, g = 1, b = 1, a = 1;
    Color() = default;
    Color(float r_, float g_, float b_, float a_ = 1) : r(r_), g(g_), b(b_), a(a_) {}
    static Color rgb8(int r, int g, int b, int a = 255) { return {r / 255.f, g / 255.f, b / 255.f, a / 255.f}; }
    bool operator==(const Color& o) const { return r == o.r && g == o.g && b == o.b && a == o.a; }
};

struct Texture {
    // Original encoded image file bytes (PNG/JPEG/...). Kept as-is so exporters can
    // write the file unchanged and the native format can embed it losslessly.
    std::shared_ptr<const std::vector<uint8_t>> data;
    std::string mime = "image/png"; // image/png, image/jpeg, ...
    int pixelWidth = 0, pixelHeight = 0;
    double worldWidth = 1.0, worldHeight = 1.0; // real-world size of one tile (meters)
    uint64_t revision = 0;                     // changes whenever the image changes
    bool valid() const { return data && !data->empty(); }
    bool operator==(const Texture& b) const {
        return data == b.data && worldWidth == b.worldWidth && worldHeight == b.worldHeight;
    }
    std::string fileExtension() const {
        if (mime == "image/jpeg") return "jpg";
        if (mime == "image/webp") return "webp";
        if (mime == "image/bmp") return "bmp";
        return "png";
    }
};

// PBR maps besides the base colour image (Material::texture).
enum MapSlot { MapNormal, MapMetallic, MapRoughness, MapOcclusion, MapHeight, MapEmission, MapOpacity, MapSlotCount };

// One PBR channel: an optional image and how strongly it acts. Without an image
// the strength of Metallic and Roughness is the plain value of the channel; with
// one it multiplies the image.
struct MaterialMap {
    Texture tex;
    float strength = 1.0f;
    bool operator==(const MaterialMap&) const = default;
};

inline std::array<MaterialMap, MapSlotCount> defaultMaterialMaps() {
    std::array<MaterialMap, MapSlotCount> m;
    m[MapMetallic].strength = 0.0f;
    m[MapRoughness].strength = 0.6f;
    m[MapHeight].strength = 0.5f;
    return m;
}

// What a material adds to a surface besides its look: a material is a surface, not only a picture
// (FORMATS.md, material.json's "surface"). All of it is worked out from the material's numbers and its seeds, so
// Forma, Materia and Spatia make the very same thing (core/SurfaceGen); Forma's Bake Materials turns it into plain
// geometry and pictures.
//  * relief: the surface really moved by its height (the Height map, or a pattern of its own), subdivided finely
//  * layers: thin 2D layers stacked above it (grass, moss, fur, carpet); its shader sees which (s.layer, s.part)
//  * scatter: things strewn over it (rocks, pebbles, tufts), by a seed, as dense as asked, in patches if asked
//  * variation: its tiles shifted at random and its colour varied in patches, so it never shows repeating
struct SurfaceScatter {
    // Grass: cards (upright quads at random turns) the shader draws a dozen blades on; Tuft: three crossed cards
    enum Shape { Rock, Pebble, Tuft, Grass };
    int shape = Rock;
    double density = 1.5;                    // things a square metre
    double sizeMin = 0.08, sizeMax = 0.3;    // metres across (grass and tufts: tall)
    double sink = 0.35;                      // the share of a thing's height below the surface
    double clump = 0;                        // 0 evenly strewn .. 1 only in patches
    double clumpScale = 4;                   // metres: the patches' size
    uint32_t seed = 1;
    Color tint = Color(1, 1, 1);             // multiplies the material's colour on them
    bool operator==(const SurfaceScatter&) const = default;
};

// A prop a surface plants (the Surface Painter): trees, bushes, boulders, crystals, made by a generator plugin
// (Draw > Nature) in a few variants and put down as components, each turned and sized at random. Unlike scatter,
// they are real instances in the model once planted (Spatia and every reader see plain components).
struct SurfaceProp {
    std::string generator = "Tree Generator";   // a generator plugin's command name
    std::string kind;                           // one of its kinds ("Conifer", "Bush", "Boulder" ...); empty: its first
    double density = 1;                         // props a hundred square metres, where painted fully
    double sizeMin = 0.8, sizeMax = 1.25;       // times the size the generator makes it
    int variants = 4;                           // different ones made (and shared by all that are planted)
    uint32_t seed = 1;
    // a component of the model (its uid) planted as it is, in place of a generator's (generator, kind, variants unused)
    std::string component;
    // its turn about each axis (X, Y, Z: Z up): random up to plus or minus `angle` degrees, or exactly `angle`
    // (a tree: X and Y fixed at 0, Z random 180, so it stands up, turned any way)
    bool random[3] = {false, false, true};
    double angle[3] = {0, 0, 180};
    bool followGround = false;   // stood square to the slope, not upright
    bool collides = false;       // walked on and into (rocks), else only seen (trees, bushes)
    bool operator==(const SurfaceProp&) const = default;
};

struct SurfaceSpec {
    enum Pattern { HeightMap, Noise, Stones, Ripples };
    double relief = 0;                       // metres the height moves the surface (0: flat)
    double midlevel = 0.5;                   // the height that stays where the face is
    double detail = 0.1;                     // metres: the longest edge of the subdivided surface
    int pattern = HeightMap;                 // where the height comes from (a pattern: no map needed)
    double patternScale = 0.6;               // metres: the size of the pattern's stones, bumps or waves
    uint32_t seed = 1;
    int layers = 0;                          // 2D layers over the surface (0: none)
    double layerHeight = 0.06;               // metres from the surface to the top layer
    double layerDensity = 90;                // blades (strands) a metre across, for the built-in grass
    std::vector<SurfaceScatter> scatter;
    std::vector<SurfaceProp> props;          // planted by the Surface Painter (not made live)
    bool vary = false;                       // tiles shifted at random (no repeating)
    uint32_t varySeed = 1;
    double varyTint = 0;                     // 0 .. 1: colour varied in patches
    double varyScale = 6;                    // metres: those patches' size
    bool hasRelief() const { return relief > 0; }
    bool geometry() const { return relief > 0 || layers > 0 || !scatter.empty(); }
    bool any() const { return geometry() || vary || varyTint > 0 || !props.empty(); }
    bool operator==(const SurfaceSpec&) const = default;
};

struct Material {
    std::string name;
    Color color = Color::rgb8(200, 200, 200);
    float opacity = 1.0f;
    Texture texture; // optional base colour image

    // Physically based shading (only used when advanced() is true; everything
    // else keeps the plain SketchUp-like shading).
    bool pbr = false;
    float baseStrength = 1.0f; // 0 = colour only, 1 = image only
    std::array<MaterialMap, MapSlotCount> maps = defaultMaterialMaps();
    Color emission = Color(0, 0, 0); // multiplied by the Emission map and strength
    bool flipNormalY = false;        // DirectX style normal map (green points down)
    bool blend = false;              // alpha blended even at full opacity (custom shaders)

    // Custom surface shader (GLSL, see surfaceShaderTemplate()).
    bool shaderOn = false;
    std::string shader;
    // Values of the shader's `uniform` properties, by name.
    std::map<std::string, std::array<float, 4>> shaderProps;
    // Made in Materia's node editor: the graph `shader` was compiled from (empty: the code is hand-written).
    // Readers that only draw need the shader alone; editors keep the graph so it can be edited again.
    MaterialGraph graph;
    // Relief, layers, scattered things and variation (above).
    SurfaceSpec surface;
    bool cutout = false;             // holes where its picture's alpha is under a half (baked grass layers)
    bool foliage = false;            // shaded as facing up, from either side: lit as the ground it grows on (baked grass)
    // Only its surface (relief, layers, strewn things), none of its own colour: painted on (by Bake Materials, for
    // what was kept live) it moves, grows and strews what it says where it is painted, and is never drawn over the
    // face itself. Its colour and pictures are its layers' and things'.
    bool surfaceOnly = false;

    bool hasTexture() const { return texture.valid(); }
    bool hasMap(MapSlot s) const { return maps[s].tex.valid(); }
    bool hasAnyMap() const {
        for (const MaterialMap& m : maps)
            if (m.tex.valid()) return true;
        return false;
    }
    bool customShader() const { return shaderOn && !shader.empty(); }
    bool fromGraph() const { return !graph.empty(); }
    // Needs the PBR renderer rather than the plain one.
    bool advanced() const { return pbr || hasAnyMap() || customShader() || surface.any() || cutout; }
    // Drawn with blending because of more than its opacity.
    bool blended() const { return advanced() && (blend || hasMap(MapOpacity)); }
    // Real-world size of one tile; the base image decides, then the first map.
    void tileSize(double& w, double& h) const;
    void setTileSize(double w, double h);
    bool operator==(const Material&) const = default;
};

// Same look, comparing images by content (for merging materials across files).
bool sameMaterial(const Material& a, const Material& b);

// Which map an image is, judging by its file name ("oak_Roughness_2k.png" ...).
// Returns MapSlotCount for the base colour and -1 when the name says nothing.
int guessMapSlot(const std::string& fileName);
const char* mapSlotName(MapSlot s);
const char* mapSlotKey(MapSlot s); // stable key in files

// One property of a custom shader, declared as an ordinary uniform:
//   uniform float _Speed;  // range(0, 10) default(2)
//   uniform vec3 _Tint;    // color default(1, 0.5, 0.2)
struct ShaderProp {
    std::string name;
    int components = 1; // 1..4
    bool isColor = false;
    float min = 0, max = 1;
    std::array<float, 4> def{0, 0, 0, 1};
};
std::vector<ShaderProp> parseShaderProps(const std::string& source);
// A custom shader may move its surface's vertices as well as colour it: `void displace(inout Vertex v)` (waves, a
// Height map). Flat faces have no vertices to move, so a material whose shader displaces has its faces cut finely
// (core/SurfaceGen, as relief is cut) with this many metres between vertices: its `_Detail` property (a slider like any
// other: `uniform float _Detail; // range(0.05, 2) default(0.25)`), else 0.25. 0: the shader doesn't displace.
bool shaderDisplaces(const std::string& source);
double shaderDisplaceDetail(const std::string& source, const std::map<std::string, std::array<float, 4>>& props);
inline double shaderDisplaceDetail(const Material& m) { return m.customShader() ? shaderDisplaceDetail(m.shader, m.shaderProps) : 0.0; }
// The shader's code for the vertex stage: its `surface()` blanked out (the fragment stage's: its derivatives and
// discard are not allowed there), the rest (uniforms, helpers, displace()) kept, on the same lines.
std::string shaderVertexCode(const std::string& source);
// Declarations a vertex stage gives displace() (after its own inputs): the maps, _Time, Vertex and Surface. Every
// renderer that runs Forma's shaders (Forma, Materia, Spatia) uses these, so the same code compiles in each.
const char* shaderVertexDecls();
// Starting point for a new custom shader.
const char* surfaceShaderTemplate();

// SketchUp-like default colours for faces without a material.
inline Color defaultFrontColor() { return Color::rgb8(255, 255, 255); }
// Back faces are red (and dotted white where nothing is painted on them) so
// they cannot be mistaken for a shaded front.
inline Color defaultBackColor() { return Color::rgb8(208, 64, 64); }
// The grey-blue back colour of files saved before (moved to the red one on load).
inline Color legacyBackColor() { return Color::rgb8(164, 178, 187); }

} // namespace animus
