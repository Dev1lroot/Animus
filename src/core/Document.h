// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - document: geometry, materials, guides, selection and undo history.
#pragma once

#include "Material.h"
#include "Mesh.h"
#include "Skeleton.h"
#include "Timeline.h"
#include "Units.h"

#include <cmath>
#include <functional>
#include <set>
#include <memory>
#include <string>
#include <vector>

namespace animus {

struct Guide {
    enum Kind { Line, Point };
    Kind kind = Line;
    Vec3 p;   // point on the line / the point
    Vec3 dir; // unit direction (lines)
};

struct Selection {
    std::set<Id> faces, edges; // in the active mesh
    std::set<Id> instances;    // component instances, at the level being edited
    std::set<Id> objects;      // lights and cameras in the world
    std::set<Id> bones;        // bones of the skeleton (Move and Rotate move them; in Pose Mode, pose them)
    std::set<Id> verts;        // single vertices of the active mesh (Select with Shift held: their dots)
    bool empty() const { return faces.empty() && edges.empty() && instances.empty() && objects.empty() && bones.empty() && verts.empty(); }
    size_t count() const { return faces.size() + edges.size() + instances.size() + objects.size() + bones.size() + verts.size(); }
    void clear() { faces.clear(); edges.clear(); instances.clear(); objects.clear(); bones.clear(); verts.clear(); }
    bool onlyVerts() const { return !verts.empty() && faces.empty() && edges.empty() && instances.empty() && objects.empty() && bones.empty(); }
    bool operator==(const Selection&) const = default;
};

// A saved pose of a component's geometry (F5 while it is open): where each
// vertex is, in the definition's own coordinates.
struct AnimState {
    std::string name;
    std::vector<Id> verts;
    std::vector<Vec3> pos;
    // Where the components inside it are: (instance, transform in the definition).
    std::vector<std::pair<Id, Mat4>> children;
};

// One thing an entity fires, some time after it was fired.
struct EntityTarget {
    std::string name;
    double delay = 0; // seconds
    bool operator==(const EntityTarget&) const = default;
};

// What makes an instance a live thing in Game Mode, in the manner of Valve
// Hammer entities: a class, a name others can target, a target of its own.
struct EntityProps {
    std::string classname;  // func_door, func_button, func_actor; empty = plain geometry
    std::string targetname; // what buttons refer to
    std::vector<EntityTarget> targets; // which entities fire() triggers, and when
    std::string startState; // empty = the first state
    std::string script;     // JavaScript; see core/Animation.h and io/EntityScript.h
    std::string shader;     // func_water: GLSL, how Spatia shows the world from inside it; empty = Strata's underwater look
    // func_water: the colour of the water seen from inside it (uWaterColor; off: the water's material's colour)
    // and how far one sees through it (uVisibility), in metres.
    bool waterTinted = false;
    Color waterColor = Color::rgb8(40, 110, 130);
    double waterVisibility = 16;
    // Game Mode: it falls, slides and tumbles as a rigid body.
    bool physics = false;
    double mass = 10;     // kg
    double friction = 0.5;
    double bounce = 0.1;
    bool isEntity() const { return !classname.empty(); }
    // Anything that gets moving parts in Game Mode.
    bool isLive() const { return isEntity() || physics; }
    // Still where it is, whatever its class: func_detail (trees, rocks the Surface Painter planted: drawn only while
    // near enough, Spatia's level of detail) and func_water (a volume: swum in, never walked into)
    bool still() const { return classname == "func_detail" || classname == "func_water"; }
    bool water() const { return classname == "func_water"; }
    bool detail() const { return classname == "func_detail"; }
    // What Game Mode takes apart into moving parts (an entity that moves, or a body with physics)
    bool moves() const { return (isEntity() && !still()) || physics; }
    bool operator==(const EntityProps&) const = default;
};

// A component definition: geometry shared by all of its instances, in the
// definition's own coordinates.
struct ComponentDef {
    std::string name;
    std::string uid; // stable identity (lets pasted copies stay linked)
    Mesh mesh;
    std::vector<AnimState> states;
    std::string prefab; // the prefab it was placed from, for showing that
    // Its own bones (a rig packed with its geometry, cloned with it): in the definition's coordinates (baked like
    // its mesh while it is open), weights by its mesh's vertices, bindings of the instances inside it.
    Skeleton skeleton;
    // What a file format keeps with it that Forma has no place for (JSON text,
    // saved with the model): an Open Block Model group's tags and cubes, for one.
    std::string extra;
    // Made or remade by Bake Materials (relief, strewn things, grass layers as faces): kept in a .scena as a .forma
    // of its own (parts/), the bulk of the file, apart from the rest of the body.
    bool baked = false;
};

// One placement of a component definition.
struct Instance {
    Id def = kNone;
    Mat4 xf; // definition -> world
    bool alive = true;
    bool hidden = false;
    bool locked = false;  // seen, but selection passes it by (Hierarchy's lock)
    EntityProps entity;
    Id parent = kNone;    // the definition this one is inside; kNone = the model itself
    bool dynamic = false; // Game Mode: collides as a moving body, not as static geometry
    // Something to walk on and into (Game Mode, Spatia): off for what is only seen (grass, foliage, a sculpture
    // overhead). What is inside it goes with it.
    bool collides = true;
    // Turned by hand since the Animator last posed it (for its next keyframe; not saved).
    std::vector<HandTurn> turns;
};

// A light source, a camera or a spawn point placed in the world. A spawn point is where players come into the
// world in Spatia (and where Game Mode starts): its position on the ground, facing its target.
struct SceneObject {
    enum Kind { PointLight, SpotLight, DirectionalLight, ViewCamera, SpawnPoint };
    Kind kind = PointLight;
    std::string name;
    Vec3 pos;
    Vec3 target;            // where spot lights, directional lights and cameras aim
    bool alive = true;
    bool enabled = true;    // lights: switched on
    bool hidden = false;    // not shown; a hidden light does not shine
    bool locked = false;    // seen, but selection passes it by
    Color color = Color(1.0f, 0.95f, 0.85f);
    double intensity = 3;   // lights; point and spot lights at 1 m
    double range = 15;      // point and spot: meters until the light has faded out
    double coneAngle = 50;  // spot: full angle in degrees
    double softness = 0.3;  // spot: 0 hard edge .. 1 fades from the centre
    double fov = 35;        // camera: vertical field of view in degrees
    bool perspective = true;
    bool isLight() const { return kind != ViewCamera && kind != SpawnPoint; }
    bool isCamera() const { return kind == ViewCamera; }
    bool aims() const { return kind != PointLight; }
};
const char* sceneObjectTypeName(SceneObject::Kind k);

// Everything that participates in undo/redo.
struct BakeData;   // (Bake.h)

struct ModelState {
    Mesh mesh; // top-level loose geometry
    std::vector<Material> materials;
    std::vector<Guide> guides;
    std::vector<ComponentDef> defs;
    std::vector<Instance> instances;
    std::vector<SceneObject> objects;
    Timeline timeline; // the Animator's layers and keyframes
    Skeleton skeleton; // the model's own bones (Skeleton.h): what its instances and loose vertices follow when posed
    // What a file format (a plugin) keeps with the whole model that Forma has
    // no place for: JSON text, saved with it (see ComponentDef::extra).
    std::string extra;
    // The loose top-level geometry is locked (Hierarchy): seen, but selection passes it by.
    bool geometryLocked = false;
    // Texels a metre of Material Brush paint on a face painted for the first time (PaintMask.h; Model Info).
    double maskDensity = kMaskDensity;
    // Its baked shadows (Bake.h), if baked: kept as baked (not undone), saved while they still fit the geometry
    std::shared_ptr<const BakeData> bake;
    // Instance open for editing (kNone = top level). While open, its
    // definition mesh and the transforms of the components inside it hold world
    // coordinates (the instance transform is baked in) so every tool edits it
    // in place; see Components.h.
    Id editing = kNone;
    std::vector<Id> outerOpen; // the ones open around it, outermost first

    Id activeDef() const { return editing == kNone ? kNone : instances[editing].def; }
    // The bones of the level being edited: the model's own, or those of the component open.
    Skeleton& activeSkeleton() { return editing == kNone ? skeleton : defs[instances[editing].def].skeleton; }
    const Skeleton& activeSkeleton() const { return editing == kNone ? skeleton : defs[instances[editing].def].skeleton; }

    Mesh& activeMesh() { return editing == kNone ? mesh : defs[instances[editing].def].mesh; }
    const Mesh& activeMesh() const { return editing == kNone ? mesh : defs[instances[editing].def].mesh; }
};

struct RenderStyle {
    // BoneWeights: the bone picked (Bones panel, Bone or Weight Paint tool) as a heat map over what it moves:
    // blue (none of it) .. green .. yellow .. red (all of it)
    // Wireframe: no faces. Shaded: faces, drawn as colors/textures/shaders
    // say. ShadedTextures and Monochrome are the older exclusive styles (files,
    // scripts): normalizeFaceStyle() turns them into Shaded and the toggles.
    enum FaceStyle { Wireframe, HiddenLine, Shaded, ShadedTextures, Monochrome, BoneWeights };
    FaceStyle faceStyle = Shaded;
    // What the faces show, each on its own (the Styles toolbar): the materials'
    // colours (off: white fronts and the back colour), their images, and their
    // surface shaders (PBR maps, waves, displacement; they need the images).
    bool colors = true;
    bool textures = true;
    bool shaders = true;
    void normalizeFaceStyle() {
        if (faceStyle == ShadedTextures) colors = textures = true, faceStyle = Shaded;
        else if (faceStyle == Monochrome) colors = textures = false, faceStyle = Shaded;
    }
    // A style that draws the faces in their materials (not wireframe, hidden
    // line or the bone weight heat map).
    bool materialFaces() const { return faceStyle == Shaded || faceStyle == ShadedTextures || faceStyle == Monochrome; }
    bool showColors() const { return materialFaces() && colors && faceStyle != Monochrome; }
    bool showTextures() const { return materialFaces() && faceStyle != Monochrome && (textures || faceStyle == ShadedTextures); }
    bool showShaders() const { return shaders && showTextures() && showColors(); }
    bool xray = false;
    bool edges = true;
    bool backEdges = false;
    bool profiles = true;
    float profileWidth = 2.5f;
    bool showAxes = true;
    bool showGuides = true;
    bool showObjects = true;   // light and camera markers
    bool showHidden = false;
    bool sky = true;
    bool ground = true;
    bool shadows = false;      // sun shadows on faces and the ground
    // Cinematic lighting: ray traced soft shadows from the sun and every light,
    // and light rays (volumetric shafts) of the given strength 0..1.
    bool cinematic = false;
    double lightRays = 0.5;
    bool ambientOcclusion = false; // darkening in creases and corners (screen space)
    bool antialiasing = true;  // multisampling
    bool backfaceCulling = false; // the back of a face is not drawn or picked
    bool highlightSolids = true;  // edges of solid components drawn in green
    bool sun = true;           // sunlight and the sun in the sky
    double sunAzimuth = 207;   // degrees clockwise from +Y (north, green axis)
    double sunAltitude = 48;   // degrees above the horizon
    double sunIntensity = 1.0;
    // Unit vector towards the sun.
    Vec3 sunDirection() const {
        const double az = sunAzimuth * kPi / 180, alt = sunAltitude * kPi / 180;
        return {std::sin(az) * std::cos(alt), std::cos(az) * std::cos(alt), std::sin(alt)};
    }
    Color background = Color::rgb8(255, 255, 255);
    Color skyColor = defaultSkyColor();
    Color horizonColor = Color::rgb8(196, 220, 243);
    // The sky's colour before it was made deeper (166, 205, 236): a file that kept it kept the default of its time,
    // and is read as having today's.
    static Color defaultSkyColor() { return Color::rgb8(98, 160, 232); }
    static bool formerDefaultSky(const Color& c) {
        auto near = [](float a, int b) { return std::abs(a * 255.0f - float(b)) < 0.6f; };
        return near(c.r, 166) && near(c.g, 205) && near(c.b, 236);
    }
    Color groundColor = Color::rgb8(206, 202, 190);
    Color edgeColor = Color::rgb8(0, 0, 0);
    Color frontColor = defaultFrontColor();
    Color backColor = defaultBackColor();
};

class Document {
public:
    Document();

    ModelState state;
    Selection selection;
    RenderStyle style;
    Units units;
    std::string filePath;
    std::shared_ptr<const void> seal;   // how its file is protected: the program's own (Forma: io/SceneCrypt.h); null: not
    bool modified = false;
    uint64_t materialsRevision = 1;
    Id currentMaterial = kNone; // paint bucket material (kNone = default)

    // The mesh being edited: the top-level geometry, or the definition of the
    // component that is open for editing.
    Mesh& mesh() { return state.activeMesh(); }
    const Mesh& mesh() const { return state.activeMesh(); }
    bool editingComponent() const { return state.editing != kNone; }
    // Opens a component instance for editing in place / returns to the top level.
    void openComponent(Id instance);
    void closeComponent();
    std::vector<Material>& materials() { return state.materials; }
    const Material* material(Id m) const {
        return (m >= 0 && m < (Id)state.materials.size()) ? &state.materials[m] : nullptr;
    }

    // Undo protocol: beginOp() snapshots the state; commitOp() keeps the change;
    // cancelOp() restores the snapshot. Nested begins are ignored.
    // What is locked (Hierarchy) is immutable: a step that changed something locked before it and still locked
    // after it (a component, what is inside it, its definition, a light or camera, a bone, the loose geometry while
    // locked) is not kept: commitOp() undoes it, says why through onRefused, and returns false. Only hiding,
    // showing and the lock itself change what is locked.
    bool commitOp();
    // Why this step could not be kept: empty if it can (what it changed of what is locked, by name).
    static std::string lockViolation(const ModelState& before, const ModelState& after);
    std::function<void(const std::string&)> onRefused;
    void beginOp(const std::string& name);
    void cancelOp();
    bool inOp() const { return opDepth_ > 0; }
    bool undo();
    bool redo();
    bool canUndo() const { return !undo_.empty(); }
    size_t undoStackSize() const { return undo_.size(); }
    bool canRedo() const { return !redo_.empty(); }
    std::string undoName() const { return undo_.empty() ? std::string() : undo_.back().name; }
    std::string redoName() const { return redo_.empty() ? std::string() : redo_.back().name; }
    std::string undoAuthor() const { return undo_.empty() ? std::string() : undo_.back().author; }
    void clearHistory();
    // Who the steps begun from now on are credited to (the History panel shows it with each step).
    std::string author;
    // The whole history, oldest first: the steps done (historyIndex() of them), then the undone ones.
    struct HistoryEntry {
        std::string name, author;
    };
    std::vector<HistoryEntry> history() const;
    size_t historyIndex() const { return undo_.size(); }
    // Undoes or redoes until `done` steps are done (0: back to the start). False when it cannot (mid-edit, out of
    // range).
    bool jumpTo(size_t done);
    void reset(); // new empty document

    Id addMaterial(const Material& m);
    std::string uniqueMaterialName(const std::string& base) const;
    // Adds a light or camera with a unique name; returns its id.
    Id addObject(SceneObject o);
    void validateSelection();
    // Takes out of s what is locked (Hierarchy): locked components, lights, cameras and bones, and the loose
    // geometry while it is locked and edited at the top level. Selecting passes them by.
    void dropLocked(Selection& s) const;
    bool boneLocked(Id b) const;

    // Pose Mode: the model as its bones pose it. The model at rest is kept aside (poseRest); each bone has a turn
    // (in its own frame, after its rest: Skeleton::posedTurns), and what is shown (state) is the rest bent by them,
    // parts bound to bones moved whole, weighted vertices blended. Nothing posed goes into the undo history or the
    // file: any edit (beginOp), undo, redo, or leaving Pose Mode puts the model back at rest.
    bool posing() const { return posing_; }
    void enterPose();
    void exitPose();
    void setPoseTurns(std::vector<Mat4> turns);   // (one a bone; shown at once)
    const std::vector<Mat4>& poseTurns() const { return poseTurns_; }
    const std::vector<Mat4>& poseMatrices() const { return poseXf_; }   // each bone: rest -> posed (model coordinates)
    const ModelState& poseRest() const { return poseRest_; }
    // a bone's head and tail as shown (posed in Pose Mode, else at rest)
    Vec3 boneHead(Id b) const;
    Vec3 boneTail(Id b) const;
    std::function<void()> onPoseChanged;   // (entered or left)

    // Change notification hooks (set by the UI).
    std::function<void()> onChanged;
    // What happened to the history: "did <name>", "undid <name>", "redid <name>" (the log follows it).
    std::function<void(const std::string&)> onHistory;
    std::function<void()> onSelectionChanged;
    void notifyChanged() { if (onChanged) onChanged(); }
    void notifySelection() { if (onSelectionChanged) onSelectionChanged(); }

private:
    void restored(); // after the state was replaced by an undo snapshot
    struct Step {
        std::string name, author;
        ModelState state;
    };
    std::vector<Step> undo_, redo_;
    int opDepth_ = 0;
    bool posing_ = false;
    ModelState poseRest_;
    std::vector<Mat4> poseTurns_, poseXf_;
    static constexpr size_t kMaxUndo = 200;
};

} // namespace animus
