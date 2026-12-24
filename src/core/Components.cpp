// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Components.h"
#include "TextureMapping.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <unordered_map>

namespace animus {

namespace {

void bakeTransform(Mesh& m, const Mat4& xf) {
    if (xf.isIdentity()) return;
    std::set<Id> verts;
    for (Id v = 0; v < (Id)m.vertices.size(); ++v)
        if (m.vertices[v].alive) verts.insert(v);
    m.transformVertices(verts, xf, false);
    m.touch();
}

// Textured sides that use the default projection (world-aligned, in the coordinates of the mesh they are in)
// get it as their own mapping, so the texture stays put on them when their geometry changes coordinates:
// packed into a component, exploded out of it, opened for editing and closed again.
void freezeProjections(Mesh& m, const ModelState& st, const std::set<Id>* only = nullptr) {
    bool any = false;
    auto one = [&](Id f) {
        Face& F = m.faces[f];
        if (!F.alive) return;
        for (bool front : {true, false}) {
            FaceSide& s = front ? F.front : F.back;
            if (s.tex.valid || s.material < 0 || s.material >= (Id)st.materials.size() || !st.materials[s.material].hasTexture()) continue;
            s.tex = explicitTexMap(F, front, &st.materials[s.material]);
            any = true;
        }
    };
    if (only)
        for (Id f : *only) one(f);
    else
        for (Id f = 0; f < (Id)m.faces.size(); ++f) one(f);
    if (any) m.touch();
}

void grow(Vec3& mn, Vec3& mx, bool& any, const Vec3& p) {
    if (!any) mn = mx = p;
    for (int i = 0; i < 3; ++i) {
        mn[i] = std::min(mn[i], p[i]);
        mx[i] = std::max(mx[i], p[i]);
    }
    any = true;
}

// The box of a mesh's vertices moved by xf (null: of its edges, as Mesh::bounds), added to a box. Kept, for a big mesh,
// by the mesh's revision (copies of it share both) and xf.
void growByMesh(Vec3& mn, Vec3& mx, bool& any, const Mesh& m, const Mat4* xf, bool kept) {
    struct Box {
        uint64_t revision = 0;
        bool edges = false, any = false;
        Mat4 xf;
        Vec3 mn, mx;
    };
    auto measure = [&](Vec3& lo, Vec3& hi, bool& some) {
        if (!xf) return m.bounds(lo, hi, some);
        for (const Vertex& v : m.vertices)
            if (v.alive) grow(lo, hi, some, xf->transformPoint(v.p));
    };
    if (!kept || m.vertices.size() < 1024) {
        if (xf) return measure(mn, mx, any);
        Vec3 lo, hi;
        bool some = false;
        measure(lo, hi, some);
        if (some) grow(mn, mx, any, lo), grow(mn, mx, any, hi);
        return;
    }
    static std::mutex lock;
    static std::unordered_map<uint64_t, Box> known;   // by a hash of what the box is of
    Box b;
    b.revision = m.shapeRevision();
    b.edges = !xf;
    if (xf) b.xf = *xf;
    uint64_t key = (1469598103934665603ull ^ b.revision) * 1099511628211ull ^ uint64_t(b.edges);
    for (double x : b.xf.m) {
        uint64_t bits;
        std::memcpy(&bits, &x, 8);
        key = (key ^ bits ^ (bits >> 29)) * 1099511628211ull;
    }
    bool have = false;
    {
        std::lock_guard<std::mutex> g(lock);
        auto it = known.find(key);
        if (it != known.end() && it->second.revision == b.revision && it->second.edges == b.edges &&
            std::equal(std::begin(b.xf.m), std::end(b.xf.m), std::begin(it->second.xf.m)))
            b = it->second, have = true;
    }
    if (!have) {
        measure(b.mn, b.mx, b.any);
        std::lock_guard<std::mutex> g(lock);
        if (known.size() > 4096) known.clear();
        known[key] = b;
    }
    if (b.any) grow(mn, mx, any, b.mn), grow(mn, mx, any, b.mx);
}

bool aliveInstance(const ModelState& st, Id i) {
    return i >= 0 && i < (Id)st.instances.size() && st.instances[i].alive && st.instances[i].def >= 0 &&
           st.instances[i].def < (Id)st.defs.size();
}

} // namespace

namespace {

// What is baked into a definition's coordinates just now.
Mat4 bakeOf(const ModelState& st, Id def) {
    if (st.editing != kNone && st.instances[st.editing].def == def) return st.instances[st.editing].xf;
    for (Id o : st.outerOpen)
        if (st.instances[o].def == def) return st.instances[o].xf;
    return Mat4();
}

std::map<Id, std::vector<Id>> childMap(const ModelState& st) {
    std::map<Id, std::vector<Id>> kids;
    for (Id i = 0; i < (Id)st.instances.size(); ++i)
        if (st.instances[i].parent != kNone && aliveInstance(st, i)) kids[st.instances[i].parent].push_back(i);
    return kids;
}

} // namespace

std::vector<Id> childrenOf(const ModelState& st, Id def) {
    std::vector<Id> out;
    for (Id i = 0; i < (Id)st.instances.size(); ++i)
        if (st.instances[i].parent == def && aliveInstance(st, i)) out.push_back(i);
    return out;
}

Mat4 instanceWorldXf(const ModelState& st, Id inst) {
    const Instance& I = st.instances[inst];
    // Mesh -> the coordinates I.xf maps into, which at the edited level are the world's.
    return I.xf * bakeOf(st, I.def).inverted();
}

std::vector<PlacedInstance> placedInstances(const ModelState& st) {
    std::vector<PlacedInstance> out;
    const auto kids = childMap(st);
    std::function<void(Id, const Mat4&, bool, Id, int, bool)> walk = [&](Id i, const Mat4& outer, bool active, Id root, int depth, bool solid) {
        const Instance& I = st.instances[i];
        if (!I.alive || I.hidden || I.def < 0 || I.def >= (Id)st.defs.size() || depth > 32) return;
        const Mat4 xf = outer * I.xf * bakeOf(st, I.def).inverted();
        solid = solid && I.collides && !I.entity.water();   // (water: swum in, not walked into)
        out.push_back({i, I.def, xf, active, root, solid});
        auto it = kids.find(I.def);
        if (it == kids.end()) return;
        for (Id c : it->second) {
            if (i == st.editing) walk(c, xf, true, c, depth + 1, solid);
            else walk(c, xf, active, root, depth + 1, solid);
        }
    };
    for (Id i = 0; i < (Id)st.instances.size(); ++i) {
        if (st.instances[i].parent != kNone) continue;
        if (st.editing == kNone) walk(i, Mat4(), true, i, 0, true);
        else walk(i, Mat4(), false, kNone, 0, true);
    }
    return out;
}

void definitionBounds(const ModelState& st, Id def, Vec3& mn, Vec3& mx, bool& any, bool kept) {
    const Mat4 toLocal = bakeOf(st, def).inverted();
    growByMesh(mn, mx, any, st.defs[def].mesh, &toLocal, kept);
    for (Id c : childrenOf(st, def)) {
        if (st.instances[c].hidden) continue;
        Vec3 a, b;
        bool sub = false;
        definitionBounds(st, st.instances[c].def, a, b, sub, kept);
        if (!sub) continue;
        const Mat4 xf = toLocal * st.instances[c].xf;
        for (int k = 0; k < 8; ++k) grow(mn, mx, any, xf.transformPoint(Vec3((k & 1) ? b.x : a.x, (k & 2) ? b.y : a.y, (k & 4) ? b.z : a.z)));
    }
}

bool definitionContains(const ModelState& st, Id def, Id to) {
    if (def == to) return true;
    for (Id c : childrenOf(st, def))
        if (definitionContains(st, st.instances[c].def, to)) return true;
    return false;
}

bool canPlaceInActive(const ModelState& st, Id def) {
    if (st.editing == kNone) return true;
    if (definitionContains(st, def, st.instances[st.editing].def)) return false;
    for (Id o : st.outerOpen)
        if (definitionContains(st, def, st.instances[o].def)) return false;
    return true;
}

bool instanceBoxCorners(const ModelState& st, Id inst, Vec3 corners[8], bool kept) {
    if (!aliveInstance(st, inst)) return false;
    const Instance& I = st.instances[inst];
    // Box in the definition's own axes.
    Vec3 mn, mx;
    bool any = false;
    definitionBounds(st, I.def, mn, mx, any, kept);
    if (!any) return false;
    for (int i = 0; i < 8; ++i)
        corners[i] = I.xf.transformPoint(Vec3((i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : mn.z));
    return true;
}

bool instanceBounds(const ModelState& st, Id inst, Vec3& mn, Vec3& mx, bool kept) {
    Vec3 c[8];
    if (!instanceBoxCorners(st, inst, c, kept)) return false;
    bool any = false;
    for (const Vec3& p : c) grow(mn, mx, any, p);
    return any;
}

void modelBounds(const ModelState& st, Vec3& mn, Vec3& mx, bool& any, bool kept) {
    any = false;
    mn = Vec3(1e300, 1e300, 1e300);
    mx = Vec3(-1e300, -1e300, -1e300);
    growByMesh(mn, mx, any, st.mesh, nullptr, kept);
    for (const PlacedInstance& p : placedInstances(st)) growByMesh(mn, mx, any, st.defs[p.def].mesh, &p.xf, kept);
}

int instanceCount(const ModelState& st, Id def) {
    int n = 0;
    for (const Instance& I : st.instances) n += I.alive && I.def == def;
    return n;
}

void appendMesh(Mesh& dst, const Mesh& src, const Mat4& xf, const std::set<Id>* faces, const std::set<Id>* edges,
                bool weld, Selection* created, std::map<Id, Id>* vertexMap) {
    std::set<Id> fs, es;
    if (!faces && !edges) {
        for (Id f = 0; f < (Id)src.faces.size(); ++f)
            if (src.faces[f].alive) fs.insert(f);
        for (Id e = 0; e < (Id)src.edges.size(); ++e)
            if (src.edges[e].alive) es.insert(e);
    } else {
        if (faces)
            for (Id f : *faces)
                if (src.faces[f].alive) fs.insert(f);
        if (edges)
            for (Id e : *edges)
                if (src.edges[e].alive) es.insert(e);
        for (Id f : fs)
            for (Id e : src.faceEdges(f)) es.insert(e);
    }
    const bool identity = xf.isIdentity();
    std::map<Id, Id> vm;
    auto mapV = [&](Id v) {
        auto it = vm.find(v);
        if (it != vm.end()) return it->second;
        Vec3 p = xf.transformPoint(src.pos(v));
        Id nv = weld ? dst.addVertex(p) : dst.addVertexRaw(p);
        if (dst.vertices[nv].paint.empty()) dst.vertices[nv].paint = src.vertices[v].paint;
        vm[v] = nv;
        return nv;
    };
    std::map<Id, Id> curveMap;
    for (Id e : es) {
        const Edge& E = src.edges[e];
        Id a = mapV(E.v[0]), b = mapV(E.v[1]);
        if (a == b) continue;
        Id ne = dst.addEdgeRaw(a, b);
        if (ne == kNone) continue;
        Edge& N = dst.edges[ne];
        N.soft = E.soft;
        N.smooth = E.smooth;
        N.hidden = E.hidden;
        if (E.curve != kNone) {
            auto it = curveMap.find(E.curve);
            if (it == curveMap.end()) it = curveMap.emplace(E.curve, dst.newCurveId()).first;
            N.curve = it->second;
        }
        if (created) created->edges.insert(ne);
    }
    for (Id f : fs) {
        const Face& F = src.faces[f];
        std::vector<Id> outer;
        for (Id v : F.outer) outer.push_back(mapV(v));
        std::vector<std::vector<Id>> holes;
        for (const auto& h : F.holes) {
            holes.emplace_back();
            for (Id v : h) holes.back().push_back(mapV(v));
        }
        Vec3 n = identity ? F.normal : transformCovector(xf, F.normal).normalized();
        Id nf = dst.addFaceRaw(outer, holes, n);
        if (nf == kNone) continue;
        Face& N = dst.faces[nf];
        N.front = F.front;
        N.back = F.back;
        N.hidden = F.hidden;
        N.mask = identity ? F.mask : movedMask(F.mask, xf);
        if (!identity)
            for (FaceSide* s : {&N.front, &N.back}) {
                if (s->axis.length2() > 0.5) s->axis = xf.transformDir(s->axis).normalized();
                if (s->tex.valid) s->tex.transform(xf);
            }
        if (created) created->faces.insert(nf);
    }
    if (vertexMap) vertexMap->insert(vm.begin(), vm.end());
    dst.touch();
    dst.markGeometryMoved();
}

std::string uniqueComponentName(const ModelState& st, const std::string& base) {
    auto taken = [&](const std::string& n) {
        for (Id d = 0; d < (Id)st.defs.size(); ++d)
            if (st.defs[d].name == n && instanceCount(st, d) > 0) return true;
        return false;
    };
    if (!taken(base)) return base;
    for (int i = 2;; ++i) {
        std::string n = base + "#" + std::to_string(i);
        if (!taken(n)) return n;
    }
}

std::string newComponentUid() {
    static std::mt19937_64 rng{std::random_device{}()};
    static const char* hex = "0123456789abcdef";
    std::string s;
    uint64_t a = rng(), b = rng();
    for (int i = 0; i < 16; ++i) s += hex[(a >> (i * 4)) & 15];
    for (int i = 0; i < 16; ++i) s += hex[(b >> (i * 4)) & 15];
    return s;
}

Id makeComponent(ModelState& st, const Selection& sel, const std::string& name) {
    Mesh& top = st.activeMesh();
    std::set<Id> faces, edges, insts;
    for (Id f : sel.faces)
        if (f >= 0 && f < (Id)top.faces.size() && top.faces[f].alive) faces.insert(f);
    for (Id e : sel.edges)
        if (e >= 0 && e < (Id)top.edges.size() && top.edges[e].alive) edges.insert(e);
    for (Id i : sel.instances)
        if (aliveInstance(st, i) && st.instances[i].parent == st.activeDef()) insts.insert(i);
    for (Id f : faces)
        for (Id e : top.faceEdges(f)) edges.insert(e);
    std::set<Id> bones;   // (bones of the level being edited: packed with the rest)
    {
        const Skeleton& sk = st.activeSkeleton();
        for (Id b : sel.bones)
            if (b >= 0 && b < (Id)sk.bones.size() && sk.bones[b].alive) bones.insert(b);
    }
    if (edges.empty() && insts.empty() && bones.empty()) return kNone;

    // Component axes at the minimum corner of the bounding box.
    Vec3 mn, mx;
    bool any = false;
    for (Id e : edges)
        for (Id v : top.edges[e].v) grow(mn, mx, any, top.pos(v));
    for (Id i : insts) {
        Vec3 a, b;
        if (instanceBounds(st, i, a, b)) {
            grow(mn, mx, any, a);
            grow(mn, mx, any, b);
        }
    }
    for (Id b : bones) {
        grow(mn, mx, any, st.activeSkeleton().bones[b].head);
        grow(mn, mx, any, st.activeSkeleton().bones[b].tail);
    }

    ComponentDef def;
    def.name = uniqueComponentName(st, name.empty() ? std::string("Component") : name);
    def.uid = newComponentUid();
    freezeProjections(top, st, &faces);
    if (!edges.empty()) appendMesh(def.mesh, top, Mat4::translation(-mn), &faces, &edges);
    const Id parentBefore = st.activeDef();
    st.defs.push_back(std::move(def));
    const Id newDef = (Id)st.defs.size() - 1;

    // The bones go in (their weights matched by position, their bound parts that go in staying bound); parts that
    // go in without their bone are let go of it.
    {
        Skeleton& outer = st.activeSkeleton();
        if (!bones.empty())
            outer.moveInto(st.defs[newDef].skeleton, bones, Mat4::translation(-mn), &st.activeMesh(), &st.defs[newDef].mesh, &insts);
        std::erase_if(outer.bindings, [&](const BoneBinding& x) { return insts.count(x.instance) > 0; });
    }

    // Remove the geometry from where it was. Edges still bounding faces that
    // were not selected stay, so the surrounding geometry is left intact.
    Mesh& from = st.activeMesh();
    for (Id f : faces) from.eraseFace(f);
    for (Id e : edges) {
        bool used = false;
        for (Id f : from.edgeFaces(e)) used = used || from.faces[f].alive;
        if (!used) from.eraseEdge(e, false);
    }
    from.removeOrphanVertices();
    from.touch();
    // The components go inside the new one.
    const Mat4 toLocal = Mat4::translation(-mn);
    for (Id i : insts) {
        st.instances[i].parent = newDef;
        st.instances[i].xf = toLocal * st.instances[i].xf;
    }

    Instance inst;
    inst.def = newDef;
    inst.parent = parentBefore;
    inst.xf = Mat4::translation(mn);
    st.instances.push_back(inst);
    return (Id)st.instances.size() - 1;
}

Id cloneInstance(ModelState& st, Id inst) {
    if (!aliveInstance(st, inst)) return kNone;
    Instance c = st.instances[inst];
    st.instances.push_back(c);
    return (Id)st.instances.size() - 1;
}

void explodeInstance(ModelState& st, Id inst, Selection* out) {
    if (!aliveInstance(st, inst)) return;
    if (st.instances[inst].parent != st.activeDef()) closeAllComponents(st);
    const Instance I = st.instances[inst];
    const Mat4 place = I.xf * bakeOf(st, I.def).inverted();
    {
        Mesh inside = st.defs[I.def].mesh; // (the definition itself unchanged: other placements share it)
        freezeProjections(inside, st);
        appendMesh(st.activeMesh(), inside, place, nullptr, nullptr, true, out);
    }
    // What is inside comes out, as copies: other placements keep theirs.
    std::map<Id, Id> kids;
    std::set<Id> newKids;
    for (Id c : childrenOf(st, I.def)) {
        Instance copy = st.instances[c];
        copy.parent = st.activeDef();
        copy.xf = place * copy.xf;
        st.instances.push_back(copy);
        kids[c] = (Id)st.instances.size() - 1;
        newKids.insert(kids[c]);
        if (out) out->instances.insert((Id)st.instances.size() - 1);
    }
    // its bones too, as copies (weights onto the geometry that came out, bound parts onto their copies)
    if (!st.defs[I.def].skeleton.empty()) {
        Skeleton rig = st.defs[I.def].skeleton;
        rig.remapInstances(kids);
        std::set<Id> all;
        for (Id b = 0; b < (Id)rig.bones.size(); ++b)
            if (rig.bones[b].alive) all.insert(b);
        const std::map<Id, Id> made = rig.moveInto(st.activeSkeleton(), all, place, &st.defs[I.def].mesh, &st.activeMesh(), &newKids);
        if (out)
            for (const auto& [o, n] : made) out->bones.insert(n);
    }
    st.instances[inst].alive = false;
}

namespace {
// The children of `from` copied into definition `to`; returns old -> new instance.
std::map<Id, Id> copyChildren(ModelState& st, Id from, Id to) {
    std::map<Id, Id> m;
    for (Id c : childrenOf(st, from)) {
        Instance copy = st.instances[c];
        copy.parent = to;
        st.instances.push_back(copy);
        m[c] = (Id)st.instances.size() - 1;
    }
    return m;
}
void remapStateChildren(ComponentDef& d, const std::map<Id, Id>& m) {
    for (AnimState& s : d.states)
        for (auto& [id, xf] : s.children) {
            auto it = m.find(id);
            id = it == m.end() ? kNone : it->second;
        }
}
// Copies a definition and what is inside it into dst.
Id copyDefInto(ModelState& dst, const ModelState& src, Id d, std::map<Id, Id>& defMap) {
    auto done = defMap.find(d);
    if (done != defMap.end()) return done->second;
    dst.defs.push_back(src.defs[d]);
    const Id nd = (Id)dst.defs.size() - 1;
    defMap[d] = nd;
    std::map<Id, Id> instMap;
    for (Id c : childrenOf(src, d)) {
        const Id childDef = copyDefInto(dst, src, src.instances[c].def, defMap);
        Instance copy = src.instances[c];
        copy.def = childDef;
        copy.parent = nd;
        dst.instances.push_back(copy);
        instMap[c] = (Id)dst.instances.size() - 1;
    }
    remapStateChildren(dst.defs[nd], instMap);
    dst.defs[nd].skeleton.remapInstances(instMap);
    dst.defs[nd].mesh.touch();
    return nd;
}
} // namespace

void makeUnique(ModelState& st, const std::set<Id>& insts) {
    std::map<Id, std::vector<Id>> byDef;
    for (Id i : insts)
        if (aliveInstance(st, i)) byDef[st.instances[i].def].push_back(i);
    for (auto& [d, list] : byDef) {
        if ((int)list.size() >= instanceCount(st, d)) continue;
        ComponentDef copy = st.defs[d];
        copy.name = uniqueComponentName(st, st.defs[d].name);
        copy.uid = newComponentUid();
        copy.mesh.touch();
        st.defs.push_back(std::move(copy));
        const Id nd = (Id)st.defs.size() - 1;
        const std::map<Id, Id> kids = copyChildren(st, d, nd);
        remapStateChildren(st.defs[nd], kids);
        st.defs[nd].skeleton.remapInstances(kids);
        for (Id i : list) st.instances[i].def = nd;
    }
}

ModelState extractSelection(const ModelState& st, const Selection& sel) {
    ModelState clip;
    {
        std::map<Id, Id> defMap;
        for (Id i : sel.instances) copyInstanceInto(clip, st, i, defMap);
    }
    for (Id o : sel.objects) clip.objects.push_back(st.objects[o]);
    clip.mesh = st.activeMesh();
    Mesh& m = clip.mesh;
    std::set<Id> keepEdges = sel.edges;
    for (Id f : sel.faces)
        for (Id e : m.faceEdges(f)) keepEdges.insert(e);
    for (Id f = 0; f < (Id)m.faces.size(); ++f)
        if (!sel.faces.count(f)) m.faces[f].alive = false;
    for (Id e = 0; e < (Id)m.edges.size(); ++e)
        if (!keepEdges.count(e)) m.edges[e].alive = false;
    m.removeOrphanVertices();
    m.compact();
    // Only the materials the copied faces use.
    std::map<Id, Id> matMap;
    std::vector<Face*> clipFaces;
    for (Face& f : m.faces) clipFaces.push_back(&f);
    for (ComponentDef& d : clip.defs)
        for (Face& f : d.mesh.faces) clipFaces.push_back(&f);
    auto mapMaterial = [&](Id& mat) {
        if (mat < 0 || mat >= (Id)st.materials.size()) {
            mat = kNone;
            return;
        }
        auto it = matMap.find(mat);
        if (it == matMap.end()) {
            it = matMap.emplace(mat, (Id)clip.materials.size()).first;
            clip.materials.push_back(st.materials[mat]);
        }
        mat = it->second;
    };
    for (Face* fp : clipFaces)
        for (FaceSide* s : {&fp->front, &fp->back}) mapMaterial(s->material);
    // Textures painted with the Material Brush.
    std::vector<Mesh*> clipMeshes = {&m};
    for (ComponentDef& d : clip.defs) clipMeshes.push_back(&d.mesh);
    for (Mesh* cm : clipMeshes)
        for (Vertex& v : cm->vertices) {
            for (PaintWeight& w : v.paint) mapMaterial(w.material);
            std::erase_if(v.paint, [](const PaintWeight& w) { return w.material == kNone; });
        }
    return clip;
}

Id copyInstanceInto(ModelState& dst, const ModelState& src, Id inst, std::map<Id, Id>& defMap) {
    if (!aliveInstance(src, inst)) return kNone;
    // The instance first: a file's first instance is what a prefab places.
    dst.instances.push_back(src.instances[inst]);
    const Id at = (Id)dst.instances.size() - 1;
    const Id nd = copyDefInto(dst, src, src.instances[inst].def, defMap);
    dst.instances[at].def = nd;
    dst.instances[at].parent = kNone;
    return at;
}

ModelState extractDefinition(const ModelState& stIn, Id def) {
    ModelState out;
    const ModelState st = closedState(stIn);
    if (def < 0 || def >= (Id)st.defs.size()) return out;
    Instance in;
    in.def = 0;
    out.instances.push_back(in);
    std::map<Id, Id> defMap;
    copyDefInto(out, st, def, defMap);
    // Only the materials used, renumbered.
    std::map<Id, Id> matMap;
    auto mapMat = [&](Id& mat) {
        if (mat < 0 || mat >= (Id)st.materials.size()) {
            mat = kNone;
            return;
        }
        auto it = matMap.find(mat);
        if (it == matMap.end()) {
            it = matMap.emplace(mat, (Id)out.materials.size()).first;
            out.materials.push_back(st.materials[mat]);
        }
        mat = it->second;
    };
    for (ComponentDef& d : out.defs) {
        for (Face& f : d.mesh.faces) {
            mapMat(f.front.material);
            mapMat(f.back.material);
        }
        for (Vertex& v : d.mesh.vertices) {
            for (PaintWeight& w : v.paint) mapMat(w.material);
            std::erase_if(v.paint, [](const PaintWeight& w) { return w.material == kNone; });
        }
    }
    return out;
}

Id importDefinition(Document& doc, const ModelState& src, Id def) {
    if (def < 0 || def >= (Id)src.defs.size()) return kNone;
    const ComponentDef& sd = src.defs[def];
    if (!sd.uid.empty())
        for (Id d = 0; d < (Id)doc.state.defs.size(); ++d)
            if (doc.state.defs[d].uid == sd.uid) return d;
    std::map<Id, Id> matMap;
    auto mapMat = [&](Id id) -> Id {
        if (id < 0 || id >= (Id)src.materials.size()) return kNone;
        auto it = matMap.find(id);
        if (it != matMap.end()) return it->second;
        Id found = kNone;
        for (Id j = 0; j < (Id)doc.state.materials.size() && found == kNone; ++j)
            if (sameMaterial(doc.state.materials[j], src.materials[id])) found = j;
        if (found == kNone) found = doc.addMaterial(src.materials[id]);
        matMap[id] = found;
        return found;
    };
    ComponentDef nd = sd;
    for (Face& f : nd.mesh.faces) {
        f.front.material = mapMat(f.front.material);
        f.back.material = mapMat(f.back.material);
    }
    for (Vertex& v : nd.mesh.vertices) {
        for (PaintWeight& w : v.paint) w.material = mapMat(w.material);
        std::erase_if(v.paint, [](const PaintWeight& w) { return w.material == kNone; });
    }
    nd.name = uniqueComponentName(doc.state, sd.name);
    if (nd.uid.empty()) nd.uid = newComponentUid();
    nd.mesh.touch();
    doc.state.defs.push_back(std::move(nd));
    const Id made = (Id)doc.state.defs.size() - 1;
    // What is inside it, recursively.
    std::map<Id, Id> instMap;
    for (Id c : childrenOf(src, def)) {
        const Id childDef = importDefinition(doc, src, src.instances[c].def);
        if (childDef == kNone) continue;
        Instance copy = src.instances[c];
        copy.def = childDef;
        copy.parent = made;
        doc.state.instances.push_back(copy);
        instMap[c] = (Id)doc.state.instances.size() - 1;
    }
    remapStateChildren(doc.state.defs[made], instMap);
    doc.state.defs[made].skeleton.remapInstances(instMap);
    return made;
}

bool packRigInto(ModelState& st, Id inst, const std::set<Id>& bonesIn) {
    if (!aliveInstance(st, inst) || st.instances[inst].parent != st.activeDef()) return false;
    Skeleton& outer = st.activeSkeleton();
    std::set<Id> bones;
    for (Id b : bonesIn)
        if (b >= 0 && b < (Id)outer.bones.size() && outer.bones[b].alive) bones.insert(b);
    if (bones.empty()) return false;
    ComponentDef& d = st.defs[st.instances[inst].def];
    outer.moveInto(d.skeleton, bones, st.instances[inst].xf.inverted());
    std::erase_if(outer.bindings, [&](const BoneBinding& x) { return x.instance == inst; });   // (skinned now, not a rigid part)
    d.skeleton.autoWeights(d.mesh);
    return true;
}

Mat4 affineInverse(const Mat4& m) {
    // [A t]^-1 = [A^-1  -A^-1 t]
    const double a = m.at(0, 0), b = m.at(0, 1), c = m.at(0, 2), d = m.at(1, 0), e = m.at(1, 1), f = m.at(1, 2), g = m.at(2, 0),
                 h = m.at(2, 1), i = m.at(2, 2);
    const double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    double det = a * A + b * B + c * C;
    if (std::fabs(det) < 1e-300) det = 1e-300;
    Mat4 r;
    r.at(0, 0) = A / det, r.at(0, 1) = -(b * i - c * h) / det, r.at(0, 2) = (b * f - c * e) / det;
    r.at(1, 0) = B / det, r.at(1, 1) = (a * i - c * g) / det, r.at(1, 2) = -(a * f - c * d) / det;
    r.at(2, 0) = C / det, r.at(2, 1) = -(a * h - b * g) / det, r.at(2, 2) = (a * e - b * d) / det;
    const Vec3 t(m.at(0, 3), m.at(1, 3), m.at(2, 3));
    for (int k = 0; k < 3; ++k) r.at(k, 3) = -(r.at(k, 0) * t.x + r.at(k, 1) * t.y + r.at(k, 2) * t.z);
    return r;
}

Mat4 pathTransform(const ModelState& st, const std::vector<Id>& path) {
    Mat4 xf;
    for (Id i : path)
        if (i >= 0 && i < (Id)st.instances.size()) xf = xf * st.instances[i].xf;
    return xf;
}

bool moveInstanceInto(ModelState& st, Id inst, const std::vector<Id>& from, const std::vector<Id>& into) {
    if (st.editing != kNone || !aliveInstance(st, inst)) return false;
    for (Id i : into)
        if (!aliveInstance(st, i) || i == inst) return false;
    Instance& I = st.instances[inst];
    const Id target = into.empty() ? kNone : st.instances[into.back()].def;
    if (target == I.parent) return false;
    if (target != kNone && (target == I.def || definitionContains(st, I.def, target))) return false;   // (into itself)
    I.xf = affineInverse(pathTransform(st, into)) * pathTransform(st, from) * I.xf;
    I.parent = target;
    return true;
}

bool moveLooseGeometryInto(ModelState& st, const std::vector<Id>& into) {
    if (st.editing != kNone || into.empty()) return false;
    for (Id i : into)
        if (!aliveInstance(st, i)) return false;
    if (st.mesh.aliveFaceCount() == 0 && st.mesh.aliveEdgeCount() == 0) return false;
    Mesh& dst = st.defs[st.instances[into.back()].def].mesh;
    freezeProjections(st.mesh, st);
    appendMesh(dst, st.mesh, affineInverse(pathTransform(st, into)));
    dst.touch();
    Mesh& m = st.mesh;   // (emptied in place: what caches it by its revision sees the change)
    for (Id f = 0; f < (Id)m.faces.size(); ++f)
        if (m.faces[f].alive) m.eraseFace(f);
    for (Id e = 0; e < (Id)m.edges.size(); ++e)
        if (m.edges[e].alive) m.eraseEdge(e, false);
    m.removeOrphanVertices();
    m.touch();
    st.skeleton.weights.clear();   // (they were by the loose vertices' numbers)
    return true;
}

void openComponent(ModelState& st, Id inst) {
    if (st.editing == inst) return;
    if (!aliveInstance(st, inst)) return;
    // Only what is at the level being edited opens directly.
    while (st.editing != kNone && st.instances[inst].parent != st.activeDef()) closeComponent(st);
    if (st.instances[inst].parent != st.activeDef()) return;
    const Mat4 xf = st.instances[inst].xf;
    const Id def = st.instances[inst].def;
    if (!xf.isIdentity()) freezeProjections(st.defs[def].mesh, st);
    bakeTransform(st.defs[def].mesh, xf);
    st.defs[def].skeleton.transform(xf);
    for (Id c : childrenOf(st, def)) st.instances[c].xf = xf * st.instances[c].xf;
    if (st.editing != kNone) st.outerOpen.push_back(st.editing);
    st.editing = inst;
}

void closeComponent(ModelState& st) {
    if (st.editing == kNone) return;
    const Instance I = st.instances[st.editing];
    const Mat4 inv = I.xf.inverted();
    if (!inv.isIdentity()) freezeProjections(st.defs[I.def].mesh, st); // (what was drawn while it was open)
    bakeTransform(st.defs[I.def].mesh, inv);
    st.defs[I.def].skeleton.transform(inv);
    for (Id c : childrenOf(st, I.def)) st.instances[c].xf = inv * st.instances[c].xf;
    if (st.outerOpen.empty()) {
        st.editing = kNone;
    } else {
        st.editing = st.outerOpen.back();
        st.outerOpen.pop_back();
    }
}

void closeAllComponents(ModelState& st) {
    while (st.editing != kNone) closeComponent(st);
}

ModelState closedState(const ModelState& st) {
    ModelState c = st;
    closeAllComponents(c);
    return c;
}

Mesh flattenModel(const ModelState& st) {
    Mesh out = st.mesh;
    for (const PlacedInstance& p : placedInstances(st)) appendMesh(out, st.defs[p.def].mesh, p.xf);
    return out;
}

} // namespace animus
