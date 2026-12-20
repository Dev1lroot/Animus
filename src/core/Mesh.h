// SPDX-License-Identifier: AGPL-3.0-or-later
// Forma - boundary-representation mesh with SketchUp-like semantics:
//  * edges are first-class, faces are planar n-gons (outer loop + holes),
//  * drawing an edge splits other edges at intersections and automatically
//    creates faces for every closed planar loop (and splits/merges faces),
//  * nothing is triangulated in the model.
#pragma once

#include "Material.h"
#include "Math.h"
#include "PaintMask.h"

#include <cstdint>
#include <set>
#include <unordered_map>
#include <vector>

namespace animus {

using Id = int32_t;
constexpr Id kNone = -1;

// Process-wide revision counter: a revision number identifies one mesh state,
// so caches keyed by it stay valid across copies, undo and other meshes.
uint64_t nextMeshRevision();

// Planar texture mapping: uv = ((p - origin) . u, (p - origin) . v).
// u and v lie in the face plane and are pre-scaled (1 / tile size).
struct TexMap {
    bool valid = false;
    Vec3 origin, u, v;
    // One of a shared map (Texture > Shared UV Map): the faces it was made over show the texture as one
    // surface. Painting another material rescales it to the new tile size instead of dropping it.
    bool shared = false;
    // Projected from a frame (Texture > Map Texture: planar or box): kept, rescaled, when painted over too.
    bool projected = false;
    // A UV map laid over curved faces as one surface: at each corner of the face (its position, the outer loop and
    // then the holes, cornerLoops long each), how far the texture there is from the plane map above. Exact at the
    // corners, blended between them, so neighbouring faces meet without a break. Empty: the plane map alone.
    std::vector<Vec3> cornerPos;
    std::vector<Vec2> cornerFix;
    std::vector<int> cornerLoops;
    bool hasCorners() const { return !cornerFix.empty() && cornerFix.size() == cornerPos.size(); }
    // The geometry under it moved: by d, or by xf (and the map with it).
    void translate(const Vec3& d);
    void transform(const Mat4& xf);
};

struct FaceSide {
    Id material = kNone;
    TexMap tex; // explicit mapping (invalid = default world-aligned projection)
    // Direction the default projection looks along (zero = this side's normal).
    // Faces of a sculpted terrain share one axis so the texture runs across
    // their triangles without seams.
    Vec3 axis;
};

// Texture painted onto the surface around a vertex (Material Brush). Weights
// of one vertex add up to at most 1; the rest shows the faces' own material.
struct PaintWeight {
    Id material = kNone;
    float weight = 0;
    float scale = 1;   // a surface's size here (the Surface Painter); textures ignore it
};

struct Vertex {
    Vec3 p;
    bool alive = true;
    std::vector<PaintWeight> paint;
};

struct Edge {
    Id v[2] = {kNone, kNone};
    bool alive = true;
    bool soft = false;   // soft edges are not drawn and are "smoothed" by default
    bool smooth = false; // smooth shading across this edge
    bool hidden = false;
    Id curve = kNone;    // edges of the same arc/circle share a curve id
    Id other(Id vtx) const { return v[0] == vtx ? v[1] : v[0]; }
    bool has(Id vtx) const { return v[0] == vtx || v[1] == vtx; }
};

struct Face {
    std::vector<Id> outer;              // CCW around normal
    std::vector<std::vector<Id>> holes; // CW around normal
    Vec3 normal;                        // unit normal (front side)
    bool alive = true;
    bool hidden = false;
    FaceSide front, back;
    // Material Brush paint over it, as a picture (PaintMask.h); shared, so a change makes a new one. Null: none.
    std::shared_ptr<const FaceMask> mask;
};

// A face's geometry captured independently of vertex ids (used to carry
// materials over when faces are split or merged).
struct FaceSnapshot {
    std::vector<std::vector<Vec3>> loops; // outer first
    Vec3 normal;
    FaceSide front, back;
    bool hidden = false;
    double area = 0;
    std::shared_ptr<const FaceMask> mask;
};

class Mesh {
public:
    std::vector<Vertex> vertices;
    std::vector<Edge> edges;
    std::vector<Face> faces;

    // Incremented on every change; renderers use it to invalidate caches.
    uint64_t revision = nextMeshRevision();
    // The revision its shape last had: the same as revision, unless only faces' masks (the Material Brush's paint)
    // changed since (Mesh::LocalChange::masksOnly). What depends on the shape alone (picking, snapping, whether it is
    // a solid, shadows) goes by this, and is not made again at every dab of paint.
    uint64_t shapeRevision() const { return revision == masksRevision_ ? shapeRevision_ : revision; }
    // Camera position; new faces without other orientation cues face the camera.
    Vec3 viewHint = Vec3(10, -10, 10);
    // New faces on the ground plane face down (SketchUp convention) instead of the camera.
    bool groundFacesDown = true;

    // ---- queries -------------------------------------------------------------
    const Vec3& pos(Id v) const { return vertices[v].p; }
    Id findVertex(const Vec3& p, double tol = kTol) const;
    Id findEdge(Id a, Id b) const;
    const std::vector<Id>& vertexEdges(Id v) const;
    const std::vector<Id>& edgeFaces(Id e) const;
    std::vector<Id> faceEdges(Id f) const;
    std::vector<Id> faceVertices(Id f) const; // all loops
    Plane facePlane(Id f) const;
    double faceArea(Id f) const;
    double edgeLength(Id e) const;
    Vec3 faceInteriorPoint(Id f) const;
    bool pointInFace(Id f, const Vec3& p, bool includeBoundary = true) const;
    bool rayFace(Id f, const Ray& r, double& t) const;
    // +1 if face f traverses a->b, -1 if b->a, 0 if not at all.
    int faceEdgeDirection(Id f, Id a, Id b) const;
    bool isFreeFace(Id f) const; // no boundary edge shared with another face
    // The edges joined to e in a row without anything branching off: the
    // chain continues through points where exactly two edges meet if they
    // belong to one curve (circle, arc) or turn by at most maxTurn degrees
    // (a circle whose curve was lost); a third edge at a point divides it.
    std::set<Id> edgeChain(Id e, double maxTurn = 30) const;
    // The smooth surface face f is part of: the faces joined to it, one
    // after another, across edges that are not drawn (soft or hidden), as a
    // cylinder's side or a sphere. `inner` (if given) receives those edges.
    std::set<Id> smoothSurface(Id f, std::set<Id>* inner = nullptr) const;
    // A ray from the face into its back side leaves a closed solid (odd hits).
    bool solidBehind(Id f) const;
    int aliveVertexCount() const;
    int aliveEdgeCount() const;
    int aliveFaceCount() const;
    void bounds(Vec3& mn, Vec3& mx, bool& any) const;
    FaceSnapshot snapshot(Id f) const;

    // ---- low level construction (no automatic intersection / face finding) ----
    Id addVertex(const Vec3& p);    // merges with an existing vertex within kTol
    Id addVertexRaw(const Vec3& p); // always creates
    Id addEdgeRaw(Id a, Id b, Id curve = kNone); // returns existing edge if present
    // Creates a face. Loops are re-oriented so that the outer loop is CCW around
    // the resulting normal; normalHint (if non-zero) selects which side is front.
    Id addFaceRaw(const std::vector<Id>& outer, const std::vector<std::vector<Id>>& holes,
                  const Vec3& normalHint = Vec3());
    Id newCurveId() { return nextCurve_++; }

    // ---- SketchUp-like editing -------------------------------------------------
    // Draws a line: welds endpoints to existing vertices, splits crossing edges,
    // then finds/splits faces. Returns ids of the edges that make up the line.
    std::vector<Id> drawLine(const Vec3& a, const Vec3& b, Id curve = kNone);
    // Draws several segments with a single face-inference pass at the end.
    // Edges drawn over hidden ones show them again.
    std::vector<Id> drawSegments(const std::vector<std::pair<Vec3, Vec3>>& segs, Id curve = kNone);
    std::vector<Id> drawSegmentsKeepHidden(const std::vector<std::pair<Vec3, Vec3>>& segs, Id curve = kNone);
    std::vector<Id> drawPolyline(const std::vector<Vec3>& pts, bool closed, Id curve = kNone);
    // A line drawn over existing edges in its direction replaces them: the
    // edges of the drawn line (what drawLine returned) take the new line's
    // look (shown, hard, `curve`), and pieces in a row become one edge
    // wherever nothing else meets them and they bound the same faces.
    // Returns the line's edges afterwards.
    std::vector<Id> overwriteLine(const std::vector<Id>& lineEdges, Id curve = kNone);

    // Inserts vertex v into edge e. `inFaces` (all faces using e) limits the
    // loop fix-up to those faces instead of scanning the whole mesh.
    void splitEdge(Id e, Id v, const std::vector<Id>* inFaces = nullptr);
    // Splits edge e at every vertex lying on it (inside its length).
    void splitEdgeAtVertices(Id e);
    void eraseFace(Id f);
    // Erases an edge and the faces it bounds. With heal=true, two coplanar faces
    // sharing the edge are merged into one instead (SketchUp eraser behaviour).
    void eraseEdge(Id e, bool heal = true);
    void removeOrphanVertices();
    // Removes faces that are not real: zero area, fewer than 3 corners, a hole
    // that is the outline itself, or a second copy of a face facing the same
    // way. Returns how many went. Run after every committed edit.
    int removeDegenerateFaces();
    // Edges lying on a face without being part of it (moved, pasted or
    // exploded onto it) are joined to it: they split its outline where they
    // touch it and the face where they cross it, as if drawn there.
    void attachLyingEdges(const std::vector<Id>& candidates);
    // Removes those of the given edges that no longer bound any face (one
    // adjacency pass, for bulk edits).
    void removeEdgesWithoutFaces(const std::vector<Id>& candidates);
    void reverseFace(Id f);

    // Push/pull a face along its normal by dist. keepOriginal leaves the starting
    // face in place (Ctrl modifier). Returns the moved face id (or kNone).
    Id pushPull(Id f, double dist, bool keepOriginal = false);
    // Push/pull several faces at once, each along its own normal by dist.
    // Neighbouring coplanar faces in the set move together as one region (no
    // walls between them); their shared edges are kept. Pieces of such a
    // region facing the other way are turned round first (see
    // pushPullFlips), so a flat cut into pieces always moves as one.
    // Returns the moved faces.
    std::vector<Id> pushPullFaces(const std::set<Id>& fs, double dist, bool keepOriginal = false, Id reference = kNone);
    // The faces of fs that face the other way than the rest of their region
    // (selected faces in one plane joined by edges): in the region holding
    // `reference` those opposite to it, elsewhere those opposite to the
    // region's largest face.
    std::set<Id> pushPullFlips(const std::set<Id>& fs, Id reference = kNone) const;

    // Applies a transform to a set of vertices, keeps texture mappings of fully
    // transformed faces attached, refreshes normals and welds coincident vertices.
    void transformVertices(const std::set<Id>& verts, const Mat4& m, bool weldAfter = true);
    // Duplicates the given faces/edges (and their vertices). Returns new ids.
    void duplicate(const std::set<Id>& faceIds, const std::set<Id>& edgeIds,
                   std::set<Id>& newFaces, std::set<Id>& newEdges, std::set<Id>& newVerts);

    // Merges vertices within tolerance of each other (only those in `candidates`,
    // or all vertices if empty), fixing up edges and faces.
    void weld(const std::set<Id>& candidates = {});
    // Keeps the topology exact where an edit put points: the given vertices
    // (all when empty) are rounded to a grid of `step` meters (0 = no
    // rounding), coincident points become one (weld), every edge a point lies
    // on is split there (so lines laid over each other become one line, never
    // two overlapping ones) and faces whose outline that left running back
    // over itself are rebuilt from the edges of their plane.
    // Returns how many vertices moved, merged or split an edge.
    int alignVertices(const std::set<Id>& verts, double step);
    // Merges two collinear edges meeting at v when nothing else uses v.
    bool mergeCollinearAt(Id v);
    // Runs face inference for the given new edges (planes derived from them).
    void inferFaces(const std::vector<Id>& newEdges);
    void recomputeNormal(Id f);

    // Removes dead entities and renumbers. Returns old->new vertex/edge/face maps.
    void compact(std::vector<Id>* vmap = nullptr, std::vector<Id>* emap = nullptr,
                 std::vector<Id>* fmap = nullptr);

    void touch() { revision = nextMeshRevision(); adjDirty_ = true; }
    void markGeometryMoved() { revision = nextMeshRevision(); gridDirty_ = true; }

    // A change that stays inside a box (a brush stroke's step): every revision it makes, from beginLocalChange()
    // to endLocalChange(), is described by that box, so a renderer can rebuild only what lies in it. The box holds
    // every vertex moved (where it was and where it is), painted or added, and every corner of a face changed.
    struct LocalChange {
        uint64_t from = 0, to = 0;   // the revision before and after
        Vec3 mn, mx;
        bool masksOnly = false;      // only faces' masks changed (the Material Brush): their paint is drawn again, not the faces
    };
    void beginLocalChange() { localFrom_ = revision; }
    // topology: edges or faces were added or changed (the adjacency is built again when asked for). masksOnly:
    // nothing changed but faces' masks (PaintMask.h).
    void endLocalChange(const Vec3& mn, const Vec3& mx, bool topology, bool masksOnly = false);
    // The latest local changes, oldest first (a few dozen are kept).
    const std::vector<LocalChange>& localChanges() const { return localChanges_; }

    struct Region {
        std::vector<Id> outer;
        std::vector<std::vector<Id>> holes;
        double area = 0;
    };
    // Bounded regions of the planar arrangement formed by `planeEdges`.
    std::vector<Region> computeRegions(const Plane& P, const std::vector<Id>& planeEdges) const;

private:
    void insertSegment(const Vec3& a, const Vec3& b, Id curve, std::vector<Id>& created, std::vector<Id>& touched);
    void splitEdgesThrough(Id v);
    void cancelCoincident(const std::vector<Id>& created);
    void healCoplanar(Id f);
    void rebuildPlane(const Plane& P, const std::set<Id>& newEdges, std::vector<FaceSnapshot> extraDirty);
    Vec3 chooseNormal(const std::vector<Id>& outerCCW, const Plane& P) const;
    Vec3 regionInteriorPoint(const Plane& P, const Region& r) const;
    static bool snapshotContains(const FaceSnapshot& s, const Vec3& p);
    void ensureAdjacency() const;
    bool adjacencyInSync() const {
        return !adjDirty_ && vEdges_.size() == vertices.size() && eFaces_.size() == edges.size();
    }
    void ensureGrid() const;
    void gridInsert(Id v) const;
    void edgeMapInsert(Id e);
    void edgeMapErase(Id e);
    static uint64_t edgeKey(Id a, Id b) {
        if (a > b) std::swap(a, b);
        return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
    }

    std::unordered_map<uint64_t, Id> edgeMap_;
    mutable std::vector<std::vector<Id>> vEdges_, eFaces_;
    mutable bool adjDirty_ = true;
    struct CellKey {
        int64_t x, y, z;
        bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const {
            return size_t(k.x * 73856093LL) ^ size_t(k.y * 19349663LL) ^ size_t(k.z * 83492791LL);
        }
    };
    mutable std::unordered_map<CellKey, std::vector<Id>, CellHash> grid_;
    mutable bool gridDirty_ = true;
    Id nextCurve_ = 1;
    uint64_t localFrom_ = 0;
    uint64_t masksRevision_ = 0, shapeRevision_ = 0;   // (the revision a masks-only change made, and the shape's under it)
    std::vector<LocalChange> localChanges_;

    friend struct MeshSerializer;
public:
    void setNextCurve(Id c) { nextCurve_ = c; }
    Id nextCurve() const { return nextCurve_; }
};

// Texture coordinate for a point on a face side (default world-aligned
// projection unless the side has an explicit mapping).
Vec2 faceTexCoord(const Face& f, bool frontSide, const Vec3& p, const Material* m);
// The default projection only (ignores an explicit mapping): how a texture
// painted over the face with the Material Brush lies on it.
Vec2 projectedTexCoord(const Face& f, bool frontSide, const Vec3& p, const Material* m);
// Explicit mapping that stretches one copy of the texture over the face extents.
TexMap fitTextureToFace(const Mesh& mesh, Id f, bool frontSide);

} // namespace animus
