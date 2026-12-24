// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// The scene renderer: a document's model as Forma's viewport shows it, drawn on Animus' GPU layer (render/Gpu.h:
// Vulkan, or OpenGL 3.3 where there is none). Its faces come from the mesh builder (render/MeshDraw.h), lit by the
// shared shading (render/Shading.h), with the Material Brush's paint, the materials' pictures and their own shaders,
// sun shadows (a map of the whole model; Game Mode's soft map near the camera; ray traced in the cinematic style),
// the sky, ambient occlusion, light rays, and the editor's lines and overlays.
//
// No windowing and no image decoding: the program gives the device and a way to read a material's pictures. What it
// draws goes into the device's screen or into textures (thumbnails); render() leaves the frame open, so the program
// may draw over it (its own overlay) before it ends the frame.

#include "core/Animus.h"
#include "core/Document.h"
#include "render/Camera.h"
#include "render/Gpu.h"
#include "render/RayScene.h"
#include "render/Shading.h"

#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace animus {

struct HeightImage;   // (core/SurfaceGen.h)

enum class Dash { None = 0, Dashed = 1, Dotted = 2 };

// Transient drawing produced by the active tool (rubber bands, ghosts, ...).
struct Preview {
    struct Line {
        Vec3 a, b;
        Color color;
        float width = 1.0f;
        Dash dash = Dash::None;
        bool depthTest = false;
    };
    struct Poly {
        std::vector<Vec3> pts;
        Color color;
    };
    enum class MarkerKind { Endpoint, Midpoint, OnEdge, OnFace, Origin, Intersection, Guide, Center, Plain, Grip, GripHot };
    struct Marker {
        Vec3 p;
        MarkerKind kind = MarkerKind::Plain;
    };
    struct Label {
        Vec3 p;
        std::string text;
    };
    std::vector<Line> lines;
    std::vector<Poly> polys;
    std::vector<Marker> markers;
    std::vector<Label> labels; // drawn next to the cursor-ish world point
    std::set<Id> highlightFaces, highlightEdges;
    std::set<Id> highlightInstances;
    bool hideFaceSelection = false; // no selection pattern over the faces (it would hide their texture)
    void clear() { *this = Preview(); }
    void line(const Vec3& a, const Vec3& b, const Color& c, float w = 1.0f, Dash d = Dash::None, bool depth = false) {
        lines.push_back({a, b, c, w, d, depth});
    }
    // a bone as Spatia's Creator Companion shows it: a see-through tetrahedron, its base round the head (the side laid
    // to its parent), its point at the tail; c's alpha its see-through-ness
    void bone(const Vec3& head, const Vec3& tail, const Color& c) {
        Vec3 dir = tail - head;
        const double len = dir.length();
        if (len < 1e-9) return;
        dir = dir / len;
        const Vec3 u = (std::fabs(dir.z) < 0.9 ? dir.cross(Vec3(0, 0, 1)) : dir.cross(Vec3(1, 0, 0))).normalized(), v = dir.cross(u);
        const double r = len * 0.14;
        const Vec3 base = head + dir * (len * 0.12);
        Vec3 k[3];
        for (int i = 0; i < 3; ++i) k[i] = base + (u * std::cos(i * 2.0943951) + v * std::sin(i * 2.0943951)) * r;
        for (int i = 0; i < 3; ++i) {
            polys.push_back({{head, k[i], k[(i + 1) % 3]}, c});
            polys.push_back({{k[i], k[(i + 1) % 3], tail}, c});
        }
    }
};

// A picture's see-through pixels (alpha < 8) given the colour of the nearest opaque ones, so its mipmaps keep the
// colour of what shows (a cut-out's far leaves); done to material pictures before they go to the GPU.
void bleedTransparent(std::vector<uint8_t>& rgba, int w, int h);

class SceneRenderer {
public:
    // A material's picture as RGBA8, rows from the bottom (as the GPU keeps them), scaled down to at most maxSide
    // pixels a side; false when it has none or it cannot be read.
    using Decode = std::function<bool(const Texture& t, int maxSide, std::vector<uint8_t>& rgba, int& w, int& h)>;

    SceneRenderer(gpu::Device& device, Decode decode);
    ~SceneRenderer();
    bool initialize(std::string* log = nullptr);
    void cleanup();
    gpu::Device& device() { return dev_; }

    // Where a frame goes: the device's screen (no textures), or an RGBA8 colour texture with a Depth32F one.
    struct Target {
        gpu::Texture color, depth;
    };
    // The model as the camera sees it (cam.width x cam.height points, dpr pixels a point). Its passes go to the GPU
    // in the device's frame (or outside one, into a target): the shadow maps and the depth for ambient occlusion
    // first, then the target's pass, ended before it returns.
    void render(const Document& doc, const Camera& cam, const Preview& preview, double dpr, const Target& target = {});

    // A picture over what render() drew (the program's own overlay: Forma's markers and labels, painted by Qt):
    // RGBA8 with its alpha premultiplied, rows from the top, stretched over the target. Its own pass, in the frame.
    // The rows with anything painted on them (first, past the last; 0, 0: none): only those go to the GPU.
    std::pair<int, int> drawOverlay(const void* rgba, int width, int height, const Target& target = {});

    // the bone whose weights the Bone Weight Paint style shows (kNone: none)
    void setHeatBone(Id b) { heatBone_ = b; }
    // Forgets per-document GPU data, for rendering a different document next.
    void invalidate();
    // Compiles a custom surface shader; false and the compiler's message when it does not build.
    bool compileSurfaceShader(const std::string& source, std::string* log = nullptr);
    // The last frame drew a custom shader that uses _Time: keep repainting.
    bool animated() const { return animated_; }
    // "Real" sun shadows (Game Mode): a sharp map around the camera with soft, contact-hardening edges on top of
    // the whole-model one. radius: meters around the camera it covers.
    void setSoftShadows(bool on, double radius = 40.0) { softShadows_ = on; nearShadowRadius_ = radius; }
    // the sun's shadow maps' sides, in texels (the whole model's, and the soft one near the eye): 512 .. 8192, 4096 as
    // Forma draws; smaller is faster (Spatia's Video settings)
    void setShadowMapSize(int whole, int nearEye);
    // Level of detail for a world walked in (Spatia; Forma's Game Mode), never while modelling: func_detail (trees and
    // rocks the Surface Painter planted) drawn only within kDetailReachPerMetre metres a metre of its size (20 ..
    // 2400 m), a surface's grass cards within kShellReach and strewn things within kThingsReach (its layers, the
    // colour seen from afar, always); each thinning out over its reach's last 30%
    // (dithered: nothing pops), and left out beyond it, shadow too.
    // Reflections and the light around (Source's cubemaps): a light probe for each kProbeCell-wide square of the
    // level, taken where the eye is near (the kProbeSlots nearest), a face a frame, again when the level or the sky
    // changes; and one of the sky alone. A body of water (func_water) has one of its own instead, taken above the
    // middle of its surface, that serves all of it (no square that is only water gets one). size: each probe's side
    // in texels (32 .. 512), 0: none (the sky's gradient).
    void setReflections(int size);
    int reflections() const { return probeSize_; }
    // Global illumination (needs the light probes: their sky's): a grid of probes round the eye tracing rays into the
    // scene every frame (DDGI), so that shade is lit by what light reaches it, bounced; closed places dark. rays: each
    // probe's a frame (8 .. 128), 0: none.
    void setGlobalIllumination(int rays) { giRays_ = rays <= 0 ? 0 : std::clamp(rays, 8, 128); }
    int globalIllumination() const { return giRays_; }
    static constexpr int kGiDims[3] = {32, 32, 12};
    // every probe near the last frame's eye taken (a picture drawn once draws until then)
    bool probesSettled() const {
        if (probeSize_ <= 0) return true;
        if (!skyProbeReady_ || probeBusy_ >= 0) return false;
        for (const ProbeSlot& q : probes_)
            if (q.used && q.face < 6) return false;
        return true;
    }
    static constexpr double kProbeCell = 50;
    static constexpr int kProbeSlots = 16;
    static constexpr int kProbeLevels = 7;   // (Shading.cpp's: roughness 0, 0.2 .. 1, then diffuse)
    void setDetailReach(bool on) { detailReach_ = on; }
    bool detailReach() const { return detailReach_; }
    // (Spatia's: a tree 10 m tall goes at 550 m, a 1 m bush at 55 m, thinning out over the last 30%)
    static constexpr double kDetailReachPerMetre = 55;
    static constexpr float kShellReach = 70;    // grass cards
    static constexpr float kThingsReach = 35;   // strewn things (a surface's stones, tufts)
    // grass cards cast their shadows this far round the eye (the near map's, then a few millimetres a texel), even
    // without soft shadows: in the whole level's map a blade is thinner than a texel
    static constexpr double kGrassShadowReach = 12;
    bool softShadows() const { return softShadows_; }

    // Bake Materials: triangles drawn flat onto a page, once for each of the pictures a baked material keeps. Each
    // vertex is (position, normal, uv front, uv back, colour front, colour back, surface: 22 floats) and then its
    // place on the page (2 floats, 0 .. 1).
    struct BakeBatch {
        Id material = kNone;   // the model's material (kNone: `fallback`)
        Material fallback;
        bool front = true;     // the side it is (which of its uv and colour count)
        bool blend = false;    // painted over what is drawn before it
        std::vector<float> verts;
    };
    static constexpr int kBakeStride = 24;
    // out[k]: RGBA, rows from the top, of 1 albedo (sRGB, alpha its cover), 2 normal (in the page's frame),
    // 3 roughness, metallic and occlusion, 4 emission (sRGB), 5 opacity (alpha 1 where anything was drawn).
    // Outside a frame.
    bool bakePage(const Document& doc, int size, const std::vector<BakeBatch>& batches, std::array<std::vector<uint8_t>, 5>& out,
                  int passes = 5);
    // A material's Height map on the CPU (its relief is made from it), read once per picture.
    const HeightImage* heightImage(const Document& doc, Id mat);

    static Color axisColor(int axis);
    static constexpr int kMaxLights = shading::kMaxLights;

private:
    // ---- programs and their pipelines (one per state they are drawn in)
    enum class Layout : uint8_t { Face, Mask, Bake, Line, Edge, Flat, Screen, Position };   // (Position: the faces' positions only)
    struct State {
        gpu::Blend blend = gpu::Blend::None;
        bool depthTest = true, depthWrite = true, bias = false;
        gpu::Compare compare = gpu::Compare::LessEqual;
        gpu::Cull cull = gpu::Cull::None;
        gpu::Format color = gpu::Format::RGBA8, depth = gpu::Format::Depth32F;
        bool colorWrite = true;
        int samples = 1;
        using Key = std::tuple<int, bool, bool, bool, int, int, int, int, bool, int>;
        Key key() const;
    };
    struct Program {
        std::string vertex, fragment;
        Layout layout = Layout::Face;
        std::map<State::Key, gpu::Pipeline> pipes;
    };
    // the pipeline of a program in a state (made the first time); false: it does not build
    gpu::Pipeline pipeline(Program& p, const State& s, std::string* error = nullptr);
    // bound; true when it has not had this frame's uniforms yet (then set them)
    bool use(gpu::Pipeline p);
    std::map<uint32_t, uint64_t> pipeFrame_;   // pipeline: the frame its frame uniforms were set in
    uint64_t frame_ = 1;
    void freeProgram(Program& p);

    struct Batch {
        int first = 0, count = 0;
        Id matFront = kNone, matBack = kNone;
        bool texFront = false, texBack = false;
        bool transparent = false;
        bool paint = false;
        bool advFront = false, advBack = false;
        bool shell = false, oneSided = false, bothSides = false, cutout = false;
        int surfaceKind = 0;   // (DrawBatch's: 2 grass cards, 3 strewn things are near detail)
        int phase = 0;
        bool mask = false, maskColour = false;
        int maskPage = -1;
    };
    static constexpr int kPhases = 6;
    struct GpuTex {
        gpu::Texture tex;
        uint64_t revision = 0;
    };
    struct Geometry {
        gpu::Buffer vertices, indices;   // (no indices: the batch is a run of the vertices)
    };
    // A big mesh is drawn in chunks, its faces grouped by where they are (a grid), so a local change (a brush
    // stroke's step: Mesh::LocalChange) builds again only the chunks it touched, and chunks out of view are skipped.
    struct MeshChunk {
        gpu::Buffer vbo, ibo, maskVbo;   // (the faces' batches are runs of ibo, the masks' of maskVbo's vertices)
        std::vector<Batch> batches;
        std::vector<Id> faces;
        Vec3 fmin, fmax;
        bool fany = false;
        Vec3 bmin, bmax;
        bool bany = false;
    };
    struct MeshGpu {
        uint64_t revision = 0, matRevision = 0, heatKey = 0;
        // the mesh's revision when its shape last changed (not only its faces' paint): what its shadows and rays go by
        uint64_t geomRevision = 0;
        std::vector<MeshChunk> chunks;
        std::vector<int> faceChunk;
        std::unordered_map<uint64_t, int> cellChunk;
        double cell = 0;
        std::vector<std::vector<float>> faceTris;
        const Mesh* source = nullptr;   // (its mesh, as of the frame: albedoOf)
        mutable std::vector<std::array<float, 3>> faceAlbedo;   // each face's display colour (traced rays find it)
        mutable uint64_t albedoKey = 0;
        Vec3 bmin, bmax;
        bool bany = false;
        struct MaskPage {
            gpu::Texture cover, color;   // (color: only once a colour is painted on a tile there)
            bool one = false;            // a byte a texel: one slot (core/PaintMask.h, maskOneSlot)
        };
        struct MaskSlot {
            int page = 0, at = 0;        // its cell: the page, and the cell on it
            int slot = -1;               // the slot it holds alone (its page's of one), -1 the four
            uint64_t key = 0;
        };
        std::vector<MaskPage> maskPages;
        std::map<std::tuple<Id, int, int>, MaskSlot> maskSlots;
        int maskFilling[2] = {-1, -1}, maskFilled[2] = {0, 0};      // by kind (four, one): the page being filled, its cells used
        std::vector<std::pair<int, int>> maskFreeCells[2];          // by kind: cells given back (page, cell on it)
        struct MaskRegion {
            int base = 0, size = 0;
        };
        gpu::Texture maskIndex;
        int maskIndexRows = 0;
        std::vector<uint8_t> maskIndexData;
        std::map<Id, std::vector<MaskRegion>> maskRegions;
        std::multimap<int, int> maskFree;   // runs of the index free to be used again: size, first
        int maskIndexDirtyFrom = -1, maskIndexDirtyTo = -1;
        // Its edges, kept on the GPU (sendEdges): one instance each, in order of what can be drawn of them (EdgeClass),
        // then by where they are (the chunk of a face they bound), so what is out of view is skipped
        struct EdgeGroup {
            Vec3 mn, mx;
            int first[4] = {}, count[4] = {};   // its edges of each class
        };
        gpu::Buffer edges;
        std::vector<EdgeGroup> edgeGroups;
        std::vector<Id> oddEdges;   // those of more than two faces (their culling is told on the CPU)
        uint64_t edgeRevision = 0;  // the geomRevision they were made of
    };
    using Casters = std::vector<std::pair<const MeshGpu*, Mat4>>;
    static double boxDistance(const Vec3& lo, const Vec3& hi, const Mat4& xf, const Vec3& eye);
    static float detailReachOf(const Vec3& lo, const Vec3& hi, const Mat4& xf);
    void setFarCut(const Camera& cam);
    bool detailReach_ = false;
    float drawReach_ = 0;   // (the component being drawn: its reach)
    float farCut_ = 0;      // (the batch being drawn: its reach, as uFarCut)
    bool outsideView(const MeshGpu& g, const Mat4& xf, const Mat4& viewProj) const;
    static bool outsideBox(const Vec3& mn, const Vec3& mx, const Mat4& mvp);
    // what lines and overlays are drawn with (their depth test, writing and blending)
    struct Over {
        bool depthTest = true, depthWrite = true, blend = false;
        gpu::Compare compare = gpu::Compare::LessEqual;
        float bias = 0;   // polygon offset (overlay faces: -1)
        bool cullBack = false;
    };
    // A mesh's edges are sorted by what they can be: shown and never on the outline (its two faces lie the same way),
    // shown and maybe on it, soft (drawn only where on it), and neither (hidden, or soft inside a flat face)
    enum EdgeClass { EdgeFlat, EdgeSharp, EdgeSoft, EdgeUnseen };
    enum class EdgePass { Normal, Profile, Hidden, Selected };
    // a mesh with its edges on the GPU, as placed
    struct EdgeDraw {
        const MeshGpu* g = nullptr;
        Mat4 model;
        Color color;
        bool active = false;   // (the mesh being edited: its selected edges are drawn apart)
        bool faded = false;
    };
    struct EdgeLists {
        std::vector<float> normal, profile, selected, hidden, faded, fadedProfile;
        std::vector<EdgeDraw> kept;
    };
    // smaller meshes' edges are gathered into one draw instead (collectEdges): thousands of little components would be
    // thousands of draws
    static constexpr size_t kEdgesKept = 512;
    void sendEdges(MeshGpu& g, const Mesh& m);
    void drawEdges(const EdgeLists& el, EdgePass pass, bool faded, const RenderStyle& st, const Camera& cam, float width, Dash dash,
                   double dpr, const Over& o);
    // which of the active mesh's edges are selected (or lit up by the tool): a texel each, for the edges' shader
    void sendSelectedEdges(const Mesh& m, const std::set<Id>& selected, const std::set<Id>& lit);
    gpu::Texture selectedEdges_;
    uint64_t selectedKey_ = 0;
    int selectedRows_ = 0;
    gpu::Buffer edgeCorners_;

    // changed: only what lies in that box changed (masksOnly: only faces' masks there, so only their layers are made
    // again)
    void buildMesh(MeshGpu& g, const Mesh& m, const Document& doc, Id def = kNone, const std::pair<Vec3, Vec3>* changed = nullptr,
                   bool masksOnly = false);
    // the cell of face f's tile (its page, the cell on it), sent again if it changed; slot: the mask's one slot
    // (maskOneSlot), -1 none
    std::pair<int, int> maskSlot(MeshGpu& g, Id f, const FaceMask& mask, const MaskTileKey& key, int slot);
    void freeMaskSlots(MeshGpu& g, Id f, const FaceMask* keep);
    MeshGpu::MaskRegion maskRegion(MeshGpu& g, Id f, int size);
    void freeMaskRegions(MeshGpu& g, Id f);
    void sendMaskIndex(MeshGpu& g);
    void freeMaskPages(MeshGpu& g);
    gpu::Texture curMaskTex_, curMaskIndex_;
    bool curMaskOne_ = false;   // (the page being drawn from is of one slot)
    uint64_t heatKey(const Document& doc, Id def) const;
    Id heatBone_ = kNone;
    void freeMesh(MeshGpu& g);
    MeshGpu& meshGpu(const Document& doc, Id def);
    void syncTextures(const Document& doc);
    void drawBackground(const Document& doc, const Camera& cam);
    void drawMeshFaces(const MeshGpu& g, const Document& doc, const Camera& cam, const Mat4& model, float fade);
    // only: those edges alone
    void collectEdges(const Mesh& m, const Mat4& model, const Document& doc, const Camera& cam, const Preview& preview,
                      bool active, bool faded, EdgeLists& out, bool solid = false, const std::vector<Id>* only = nullptr);
    static Color edgeColor(const RenderStyle& st, bool solid, bool faded);
    void drawOverlayFaces(gpu::Buffer tris, int corners, const Camera& cam, const Color& c, bool stipple, const Over& o);
    gpu::Buffer selFaces_;   // the selected (and lit up) faces' triangles
    uint64_t selFacesKey_ = 0;
    int selFacesCount_ = 0;
    void drawOverlayFaces(const std::vector<float>& tris, const Camera& cam, const Color& c, bool stipple, const Over& o);
    void drawLines(const std::vector<float>& data, const Camera& cam, float width, Dash dash, double dpr, const Over& o);
    static void pushLine(std::vector<float>& d, const Vec3& a, const Vec3& b, const Color& c);
    gpu::Buffer stream(const std::vector<float>& data);   // a buffer for this frame's drawing (from a pool)
    std::vector<gpu::Buffer> streams_;
    size_t streamUsed_ = 0;
    std::map<Id, std::pair<uint64_t, std::shared_ptr<HeightImage>>> heights_;
    int bakeOut_ = 0;
    bool bakeFront_ = true, bakeBlend_ = false;
    gpu::Texture textureFor(Id mat, int slot = -1) const;
    Program* surfaceProgram(const Material& m, Layout layout);
    Program* displaceDepthProgram(const Material& m);
    // one side of a batch with the physically based shader (or the material's own)
    void drawSurfaceSide(const Batch& b, const Geometry& at, const Material& mat, Id matId, const Camera& cam, const Mat4& model, float fade,
                         float alpha, Layout layout, const State& st);
    void setShaderProps(const Material& mat, Id matId, bool bindMaps);
    void updateLights(const ModelState& ms);
    void setFrameUniforms();   // the bound pipeline's: shadows, lights, the sun and the sky
    void drawObjects(const Document& doc, const Camera& cam, double dpr);
    void renderShadowMap(const Casters& casters, const Vec3& mn, const Vec3& mx);
    void uploadRayScene(const Casters& casters);
    bool renderSceneDepth(const Casters& meshes, const Camera& cam);
    void drawLightRays(const Camera& cam, const RenderStyle& st);
    // cards: the surfaces' grass cards cast too, their blades cut out (the near map: they are finer than the far one's texels)
    void drawShadowCasters(gpu::Texture depth, int size, const Mat4& vp, const Casters& casters, bool cards = false);
    // depth only, moved as its material's shader moves it (else the plain depth program); vp: the view's
    void drawBatch(const Batch& b, const Geometry& at);
    void drawBatchDepth(const Batch& b, const Geometry& at, const Mat4& vp, const Mat4& xf, gpu::Cull cull);
    bool ensureNearShadowMap();
    // radius: how far round the eye it reaches (the soft shadows' reach, or kGrassShadowReach for the grass alone)
    void renderNearShadowMap(const Casters& casters, const Camera& cam, const Vec3& mn, const Vec3& mx, double radius);
    void updateSun(const RenderStyle& st);
    void computeAmbientOcclusion(const Camera& cam);   // (before the target's pass: into aoTex_)
    void blendAmbientOcclusion(const Camera& cam);     // (in it: multiplied over the faces)
    bool ensureAoTargets(int w, int h);
    void freeAoTargets();
    void fullScreen();   // a triangle over the pass

    gpu::Device& dev_;
    Decode decode_;
    Program face_, faceMask_, line_, edge_, sky_, flat_, depth_, cardDepth_, ao_, aoBlend_, volume_, overlay_;
    // Light probes (setReflections)
    Program probeSky_, probePack_, probeFilter_;
    struct ProbeSlot {
        bool used = false, ready = false;   // (ready: its layers hold a capture, maybe an older one)
        int cx = 0, cy = 0;                 // its square
        Id water = kNone;                   // or the body of water it is above (its func_water instance)
        Vec3 pos, bmin, bmax;               // where it is taken, the box it serves
        double zmin = 0, zmax = 0;          // the height its reflections are corrected to (the level's)
        int face = 0;                       // the next face to draw (6: up to date)
    };
    std::array<ProbeSlot, kProbeSlots> probes_{};
    int probeSize_ = 0, probeMade_ = 0, probeBusy_ = -1;
    gpu::Texture probeArray_, probeFaces_, probeDepth_, probeBase_[3], probeNone_;
    bool skyProbeReady_ = false, capturing_ = false;
    uint64_t skyKey_ = 0, sceneKey_ = 0, sceneKeySeen_ = 0;
    std::chrono::steady_clock::time_point sceneChanged_{};
    // a body of water: its func_water instance, its box (the model's coordinates), its meshes where they stand
    struct WaterBody {
        Id id = kNone;
        Vec3 bmin, bmax;
        Casters meshes;
    };
    void updateProbes(const Document& doc, const Camera& cam, const Casters& casters, const std::vector<WaterBody>& waters,
                      const Vec3& mn, const Vec3& mx);
    // whether a square of the level is only water (its middle and its corners: the water above whatever is under it)
    bool squareIsWater(const Casters& casters, const std::vector<WaterBody>& waters, int cx, int cy);
    std::map<std::pair<int, int>, bool> probeWet_;   // (squareIsWater's, till the level changes)
    bool makeProbeTextures();
    void freeProbes();
    void captureSkyProbe(const Document& doc);
    void filterProbe(int firstLayer);
    double groundUnder(const Casters& casters, double x, double y, double top) const;
    void setProbeUniforms();
    // global illumination (setGlobalIllumination)
    Program giTrace_, giBlend_;
    int giRays_ = 0, giCur_ = 0, giCell_[3] = {0, 0, 0};
    bool giActive_ = false, giValid_ = false;
    double giSpacing_ = 0;
    Vec3 giOrigin_, giEye_;
    static constexpr int kGiTile = 6, kGiDepthTile = 16;   // a probe's texels a side: its light, its distances (as Shading's)
    uint64_t giFrames_ = 0, giKey_ = 0;
    int giStill_ = 0;
    static constexpr int kGiSettle = 90;   // frames alike, after which its light is gathered (no more rays till a change)
    gpu::Texture giRayTex_, giIrr_[2], giDepth_[2], giOff_[2], giNone_;
    void updateGi(const Casters& all, const Camera& cam, const Vec3& mn, const Vec3& mx);
    void freeGi();
    const std::vector<std::array<float, 3>>& albedoOf(const MeshGpu& g);
    std::unordered_map<const void*, std::array<float, 3>> texAverage_;   // a picture's average colour (by its bytes)
    uint64_t boundsKey_ = 0;   // (render's sceneBounds: the model's, kept while nothing in it changes)
    Vec3 boundsMin_, boundsMax_;
    bool boundsAny_ = false;
    gpu::Texture overlayTex_;
    std::pair<int, int> overlayRows_{0, 0};   // (of the picture it holds: those not empty)
    std::map<std::pair<std::string, int>, std::unique_ptr<Program>> surfaceProgs_;   // by (source, layout); "" the standard
    std::map<std::string, std::string> surfaceLogs_;                               // by source: a shader that does not build
    std::map<std::string, std::vector<ShaderProp>> surfaceProps_;
    std::map<std::string, std::unique_ptr<Program>> displaceDepthProgs_;
    gpu::Buffer screenTri_;
    RayScene rayScene_;
    gpu::Texture rtTex_[3];
    // the GPU's own ray tracing (ray queries: uploadHwRays), where the device has it, in place of rayScene_
    bool hwRays_ = false;
    struct HwMesh {
        gpu::Accel accel;
        uint64_t rev = 0;
        bool made = false, used = false;
        uint32_t base = 0;            // its first triangle's in hwTris_
        std::vector<float> table;     // each triangle's colour and normal
    };
    std::unordered_map<const void*, HwMesh> hwMeshes_;
    gpu::Accel hwScene_;
    gpu::Texture hwTris_;
    uint64_t hwSceneKey_ = 0;
    size_t hwCount_ = 0;
    double rtRadius_ = 1;
    void uploadHwRays(const Casters& casters);
    bool rtEmpty() const;
    uint64_t rtUploadedRev_ = 0;
    int rtInstBase_ = 0;
    bool rtOn_ = false;
    double rtEps_ = 1e-3;
    gpu::Texture aoDepthTex_, aoTex_;
    int aoW_ = 0, aoH_ = 0;
    bool aoOn_ = false, sceneDepthOn_ = false;
    gpu::Texture shadowTex_;
    bool shadowsOn_ = false;
    Mat4 lightVP_;
    shading::Environment env_;
    Vec3 lightDir_;
    bool sunOn_ = false;
    Vec3 sunColor_;
    double daylight_ = 1;
    bool culling_ = false;
    float depthBias_[2] = {1, 1};   // the depth passes' (constant, slope)
    double shadowBias_ = 0;
    bool softShadows_ = false, nearOn_ = false;
    double nearShadowRadius_ = 40.0, nearBias_ = 0, penumbra_ = 0, shadowSearch_ = 0;
    Mat4 nearVP_;
    gpu::Texture nearTex_;
    int shadowSize_ = 4096, nearSize_ = 4096, shadowMade_ = 0, nearMade_ = 0;   // (wanted, and as made)
    // what each shadow map was last drawn with (its casters, where they are, its view): drawn again only when that
    // changes (the sun stands still in a world walked in: the whole model's is drawn once)
    uint64_t shadowKey_ = 0, nearKey_ = 0;
    static uint64_t castersKey(const Casters& casters, const Mat4& vp);
    bool initialized_ = false;
    int vpW_ = 1, vpH_ = 1;
    gpu::Format targetColor_ = gpu::Format::RGBA8, targetDepth_ = gpu::Format::Depth32F;
    int targetSamples_ = 1;
    // antialiasing's multisampled frame (resolved into the target)
    gpu::Texture msColor_, msDepth_;
    int msW_ = 0, msH_ = 0, msSamples_ = 0;
    bool ensureMultisample(int w, int h, int samples);
    void freeMultisample();
    uint64_t builtMatRevision_ = 0;
    MeshGpu top_;
    std::map<Id, MeshGpu> defs_;
    std::map<std::pair<Id, int>, GpuTex> textures_;
    const Document* frameDoc_ = nullptr;
    std::chrono::steady_clock::time_point clock_ = std::chrono::steady_clock::now();
    bool animated_ = false;
    int lightCount_ = 0;
    shading::LightUniforms lights_;
};

} // namespace animus
