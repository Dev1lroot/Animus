// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Document.h"

#include "Components.h"

#include <cmath>

namespace animus {

Document::Document() = default;

void Document::beginOp(const std::string& name) {
    if (posing_ && opDepth_ == 0) exitPose();   // (an edit: on the model at rest)
    if (opDepth_++ > 0) return;
    undo_.push_back({name, author, state});
    if (undo_.size() > kMaxUndo) undo_.erase(undo_.begin());
}

bool Document::commitOp() {
    if (opDepth_ == 0) return true;
    if (--opDepth_ > 0) return true;
    // what is locked stays as it is: the step is undone
    if (!undo_.empty()) {
        const std::string why = lockViolation(undo_.back().state, state);
        if (!why.empty()) {
            state = std::move(undo_.back().state);
            undo_.pop_back();
            restored();
            validateSelection();
            notifyChanged();
            if (onRefused) onRefused(why);
            return false;
        }
    }
    // Clean up faces an edit left behind that cannot be seen or picked
    // (zero-area, duplicates): they would otherwise never go away.
    if (!undo_.empty()) {
        const ModelState& before = undo_.back().state;
        Mesh& m = state.activeMesh();
        const Mesh& old = before.editing == state.editing ? before.activeMesh() : m;
        if (&old == &m || old.revision != m.revision) {
            // Edges new or moved by this edit that lie on a face get joined to it.
            if (&old != &m) {
                // Points new or moved by this edit: on the grid, one per place,
                // and splitting the edges they lie on.
                std::set<Id> touched;
                for (Id v = 0; v < (Id)m.vertices.size(); ++v)
                    if (m.vertices[v].alive && (v >= (Id)old.vertices.size() || !old.vertices[v].alive ||
                                                !old.vertices[v].p.nearlyEquals(m.vertices[v].p, 1e-12)))
                        touched.insert(v);
                // ...and the old points that moved ones were welded into.
                for (Id e = 0; e < (Id)m.edges.size(); ++e) {
                    const Edge& E = m.edges[e];
                    if (E.alive && (e >= (Id)old.edges.size() || !old.edges[e].alive || old.edges[e].v[0] != E.v[0] ||
                                    old.edges[e].v[1] != E.v[1]))
                        touched.insert(E.v, E.v + 2);
                }
                if (!touched.empty() && touched.size() < 200000) m.alignVertices(touched, units.alignStep);
                std::vector<Id> changed;
                for (Id e = 0; e < (Id)m.edges.size() && changed.size() < 20000; ++e) {
                    const Edge& E = m.edges[e];
                    if (!E.alive) continue;
                    bool moved = e >= (Id)old.edges.size() || !old.edges[e].alive || old.edges[e].v[0] != E.v[0] || old.edges[e].v[1] != E.v[1];
                    for (Id v : E.v)
                        moved = moved || v >= (Id)old.vertices.size() || !old.vertices[v].p.nearlyEquals(m.vertices[v].p, 1e-12);
                    if (moved) changed.push_back(e);
                }
                if (!changed.empty()) m.attachLyingEdges(changed);
            }
            m.removeDegenerateFaces();
        }
    }
    redo_.clear();
    modified = true;
    if (onHistory && !undo_.empty()) onHistory("did " + undo_.back().name);
    validateSelection();
    notifyChanged();
    return true;
}

namespace {

bool sameXf(const Mat4& a, const Mat4& b) {
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k)
            if (std::fabs(a.at(r, k) - b.at(r, k)) > 1e-12) return false;
    return true;
}

bool sameBone(const Bone& a, const Bone& b) {
    return a.name == b.name && a.parent == b.parent && a.head.nearlyEquals(b.head, 1e-12) && a.tail.nearlyEquals(b.tail, 1e-12) &&
           a.roll == b.roll && a.alive == b.alive && a.physics == b.physics && a.stiffness == b.stiffness && a.damping == b.damping &&
           a.gravity == b.gravity;
}

// a skeleton's bones locked before and after: as they were
std::string bonesChanged(const Skeleton& before, const Skeleton& after, bool whole) {
    for (size_t b = 0; b < before.bones.size(); ++b) {
        const Bone& o = before.bones[b];
        const bool locked = whole || (o.locked && b < after.bones.size() && after.bones[b].locked);
        if (!locked || !o.alive) continue;
        if (b >= after.bones.size() || !sameBone(o, after.bones[b])) return "the bone " + o.name;
    }
    return {};
}

// the same geometry (hiding aside): what a step that only touched it leaves as it was
bool sameMap(const TexMap& a, const TexMap& b) {
    if (a.valid != b.valid || a.shared != b.shared || a.projected != b.projected || a.cornerLoops != b.cornerLoops) return false;
    if (!a.origin.nearlyEquals(b.origin, 1e-12) || !a.u.nearlyEquals(b.u, 1e-12) || !a.v.nearlyEquals(b.v, 1e-12)) return false;
    if (a.cornerPos.size() != b.cornerPos.size() || a.cornerFix.size() != b.cornerFix.size()) return false;
    for (size_t k = 0; k < a.cornerPos.size(); ++k)
        if (!a.cornerPos[k].nearlyEquals(b.cornerPos[k], 1e-12)) return false;
    for (size_t k = 0; k < a.cornerFix.size(); ++k)
        if (a.cornerFix[k].x != b.cornerFix[k].x || a.cornerFix[k].y != b.cornerFix[k].y) return false;
    return true;
}
bool sameSide(const FaceSide& a, const FaceSide& b) { return a.material == b.material && a.axis.nearlyEquals(b.axis, 1e-12) && sameMap(a.tex, b.tex); }
bool sameMesh(const Mesh& a, const Mesh& b) {
    if (a.revision == b.revision) return true;
    if (a.vertices.size() != b.vertices.size() || a.edges.size() != b.edges.size() || a.faces.size() != b.faces.size()) return false;
    for (size_t i = 0; i < a.vertices.size(); ++i) {
        const Vertex &x = a.vertices[i], &y = b.vertices[i];
        if (x.alive != y.alive || (x.alive && !x.p.nearlyEquals(y.p, 1e-12)) || x.paint.size() != y.paint.size()) return false;
        for (size_t k = 0; k < x.paint.size(); ++k)
            if (x.paint[k].material != y.paint[k].material || x.paint[k].weight != y.paint[k].weight || x.paint[k].scale != y.paint[k].scale) return false;
    }
    for (size_t i = 0; i < a.edges.size(); ++i) {
        const Edge &x = a.edges[i], &y = b.edges[i];
        if (x.alive != y.alive || (x.alive && (x.v[0] != y.v[0] || x.v[1] != y.v[1] || x.soft != y.soft || x.smooth != y.smooth))) return false;
    }
    for (size_t i = 0; i < a.faces.size(); ++i) {
        const Face &x = a.faces[i], &y = b.faces[i];
        if (x.alive != y.alive) return false;
        if (x.alive && (x.outer != y.outer || x.holes != y.holes || !sameSide(x.front, y.front) || !sameSide(x.back, y.back) || x.mask != y.mask)) return false;
    }
    return true;
}

std::string defName(const ModelState& st, Id d) {
    return d >= 0 && d < (Id)st.defs.size() && !st.defs[d].name.empty() ? st.defs[d].name : std::string("a component");
}

} // namespace

std::string Document::lockViolation(const ModelState& before, const ModelState& after) {
    auto locked = [](const std::string& what) { return what + " is locked (unlock it in the Hierarchy to change it)"; };
    const Id nb = (Id)before.instances.size();
    // what is locked: the instances locked before and after, what is inside them (their definitions' instances,
    // all the way down), and those definitions
    std::vector<char> lockedInst(nb, 0), lockedDef(before.defs.size(), 0);
    for (Id i = 0; i < nb; ++i) {
        const Instance& I = before.instances[i];
        if (I.alive && I.locked && i < (Id)after.instances.size() && after.instances[i].locked) lockedInst[i] = 1;
    }
    for (bool grew = true; grew;) {   // (as many rounds as components nest: each adds at least one, or stops)
        grew = false;
        for (Id i = 0; i < nb; ++i) {
            const Instance& I = before.instances[i];
            if (!I.alive) continue;
            if (!lockedInst[i] && I.parent >= 0 && I.parent < (Id)lockedDef.size() && lockedDef[I.parent]) lockedInst[i] = 1, grew = true;
            if (lockedInst[i] && I.def >= 0 && I.def < (Id)lockedDef.size() && !lockedDef[I.def]) lockedDef[I.def] = 1, grew = true;
        }
    }
    for (Id i = 0; i < nb; ++i) {
        if (!lockedInst[i]) continue;
        const Instance& o = before.instances[i];
        const std::string name = defName(before, o.def);
        if (i >= (Id)after.instances.size() || !after.instances[i].alive) return locked(name) + ": it is not deleted";
        const Instance& n = after.instances[i];
        if (n.def != o.def || n.parent != o.parent) return locked(name);
        if (before.editing == after.editing && !sameXf(o.xf, n.xf)) return locked(name) + ": it is not moved";
        if (!(n.entity == o.entity) || n.dynamic != o.dynamic || n.collides != o.collides) return locked(name);
    }
    for (Id d = 0; d < (Id)lockedDef.size(); ++d) {
        if (!lockedDef[d]) continue;
        if (d >= (Id)after.defs.size()) return locked(defName(before, d));
        const ComponentDef& o = before.defs[d];
        const ComponentDef& n = after.defs[d];
        if (!sameMesh(o.mesh, n.mesh) || o.name != n.name || o.extra != n.extra)
            return locked(defName(before, d)) + " (a copy of it is): it is not edited";
        if (std::string b = bonesChanged(o.skeleton, n.skeleton, true); !b.empty()) return locked(b);
    }
    for (size_t k = 0; k < before.objects.size(); ++k) {
        const SceneObject& o = before.objects[k];
        if (!o.alive || !o.locked || k >= after.objects.size() || !after.objects[k].locked) continue;
        const SceneObject& n = after.objects[k];
        if (!n.alive) return locked(o.name) + ": it is not deleted";
        if (n.kind != o.kind || n.name != o.name || !n.pos.nearlyEquals(o.pos, 1e-12) || !n.target.nearlyEquals(o.target, 1e-12) ||
            n.enabled != o.enabled || !(n.color == o.color) || n.intensity != o.intensity || n.range != o.range ||
            n.coneAngle != o.coneAngle || n.softness != o.softness || n.fov != o.fov || n.perspective != o.perspective)
            return locked(o.name);
    }
    if (std::string b = bonesChanged(before.skeleton, after.skeleton, false); !b.empty()) return locked(b);
    for (size_t d = 0; d < before.defs.size() && d < after.defs.size(); ++d)
        if (std::string b = bonesChanged(before.defs[d].skeleton, after.defs[d].skeleton, false); !b.empty()) return locked(b);
    if (before.geometryLocked && after.geometryLocked && !sameMesh(before.mesh, after.mesh)) return locked("The loose geometry");
    return {};
}

void Document::cancelOp() {
    if (opDepth_ == 0) return;
    if (--opDepth_ > 0) return;
    if (!undo_.empty()) {
        state = std::move(undo_.back().state);
        undo_.pop_back();
        restored();
    }
    validateSelection();
    notifyChanged();
}

bool Document::undo() {
    if (posing_ && opDepth_ == 0) exitPose();
    if (undo_.empty() || opDepth_ > 0) return false;
    if (onHistory) onHistory("undid " + undo_.back().name);
    redo_.push_back({undo_.back().name, undo_.back().author, std::move(state)});
    state = std::move(undo_.back().state);
    undo_.pop_back();
    restored();
    modified = true;
    selection.clear();
    notifySelection();
    notifyChanged();
    return true;
}

bool Document::redo() {
    if (posing_ && opDepth_ == 0) exitPose();
    if (redo_.empty() || opDepth_ > 0) return false;
    if (onHistory) onHistory("redid " + redo_.back().name);
    undo_.push_back({redo_.back().name, redo_.back().author, std::move(state)});
    state = std::move(redo_.back().state);
    redo_.pop_back();
    restored();
    modified = true;
    selection.clear();
    notifySelection();
    notifyChanged();
    return true;
}

void Document::restored() {
    auto refresh = [](Mesh& m) {
        m.touch();
        m.markGeometryMoved();
    };
    refresh(state.mesh);
    for (ComponentDef& d : state.defs) refresh(d.mesh);
    ++materialsRevision;
}

void Document::openComponent(Id instance) {
    if (opDepth_ > 0 || instance < 0 || instance >= (Id)state.instances.size() || !state.instances[instance].alive) return;
    if (state.instances[instance].locked) return;   // (locked: not opened, its inside is locked too)
    animus::openComponent(state, instance);
    selection.clear();
    notifySelection();
    notifyChanged();
}

void Document::closeComponent() {
    if (opDepth_ > 0 || state.editing == kNone) return;
    Id inst = state.editing;
    animus::closeComponent(state);
    selection.clear();
    selection.instances.insert(inst);
    notifySelection();
    notifyChanged();
}

std::vector<Document::HistoryEntry> Document::history() const {
    std::vector<HistoryEntry> out;
    out.reserve(undo_.size() + redo_.size());
    for (const Step& s : undo_) out.push_back({s.name, s.author});
    for (auto it = redo_.rbegin(); it != redo_.rend(); ++it) out.push_back({it->name, it->author});
    return out;
}

bool Document::jumpTo(size_t done) {
    if (opDepth_ > 0 || done > undo_.size() + redo_.size()) return false;
    while (undo_.size() > done)
        if (!undo()) return false;
    while (undo_.size() < done)
        if (!redo()) return false;
    return true;
}

void Document::clearHistory() {
    undo_.clear();
    redo_.clear();
    opDepth_ = 0;
}

void Document::reset() {
    if (posing_) posing_ = false, poseTurns_.clear(), poseXf_.clear(), poseRest_ = ModelState();
    state = ModelState();
    selection.clear();
    filePath.clear();
    seal.reset();
    modified = false;
    currentMaterial = kNone;
    ++materialsRevision;
    clearHistory();
    notifySelection();
    notifyChanged();
}

std::string Document::uniqueMaterialName(const std::string& base) const {
    auto taken = [&](const std::string& n) {
        for (const auto& m : state.materials)
            if (m.name == n) return true;
        return false;
    };
    if (!taken(base)) return base;
    for (int i = 1;; ++i) {
        std::string n = base + "_" + std::to_string(i);
        if (!taken(n)) return n;
    }
}

Id Document::addMaterial(const Material& m) {
    Material c = m;
    c.name = uniqueMaterialName(m.name.empty() ? "Material" : m.name);
    state.materials.push_back(c);
    ++materialsRevision;
    return (Id)state.materials.size() - 1;
}

const char* sceneObjectTypeName(SceneObject::Kind k) {
    switch (k) {
    case SceneObject::PointLight: return "Point Light";
    case SceneObject::SpotLight: return "Spot Light";
    case SceneObject::DirectionalLight: return "Directional Light";
    case SceneObject::ViewCamera: return "Camera";
    case SceneObject::SpawnPoint: return "Spawn Point";
    }
    return "Object";
}

Id Document::addObject(SceneObject o) {
    const std::string base = o.name.empty() ? std::string(sceneObjectTypeName(o.kind)) : o.name;
    auto taken = [&](const std::string& n) {
        for (const SceneObject& e : state.objects)
            if (e.alive && e.name == n) return true;
        return false;
    };
    o.name = base;
    for (int i = 2; taken(o.name); ++i) o.name = base + " " + std::to_string(i);
    state.objects.push_back(std::move(o));
    return (Id)state.objects.size() - 1;
}

void Document::validateSelection() {
    Selection before = selection;
    const Mesh& m = state.activeMesh();
    for (auto it = selection.faces.begin(); it != selection.faces.end();)
        it = (*it < 0 || *it >= (Id)m.faces.size() || !m.faces[*it].alive) ? selection.faces.erase(it) : ++it;
    for (auto it = selection.edges.begin(); it != selection.edges.end();)
        it = (*it < 0 || *it >= (Id)m.edges.size() || !m.edges[*it].alive) ? selection.edges.erase(it) : ++it;
    for (auto it = selection.verts.begin(); it != selection.verts.end();)
        it = (*it < 0 || *it >= (Id)m.vertices.size() || !m.vertices[*it].alive) ? selection.verts.erase(it) : ++it;
    const auto& insts = state.instances;
    for (auto it = selection.instances.begin(); it != selection.instances.end();)
        it = (*it < 0 || *it >= (Id)insts.size() || !insts[*it].alive || insts[*it].parent != state.activeDef()) ? selection.instances.erase(it) : ++it;
    const auto& objs = state.objects;
    for (auto it = selection.objects.begin(); it != selection.objects.end();)
        it = (state.editing != kNone || *it < 0 || *it >= (Id)objs.size() || !objs[*it].alive) ? selection.objects.erase(it) : ++it;
    const auto& bones = state.activeSkeleton().bones;
    for (auto it = selection.bones.begin(); it != selection.bones.end();)
        it = (*it < 0 || *it >= (Id)bones.size() || !bones[*it].alive) ? selection.bones.erase(it) : ++it;
    if (!(before == selection)) notifySelection();
}

bool Document::boneLocked(Id b) const {
    const auto& bones = state.activeSkeleton().bones;
    return b >= 0 && b < (Id)bones.size() && (bones[b].locked || bones[b].hidden);
}

void Document::dropLocked(Selection& s) const {
    if (state.editing == kNone && state.geometryLocked) {
        s.faces.clear();
        s.edges.clear();
        s.verts.clear();
    }
    for (auto it = s.instances.begin(); it != s.instances.end();)
        it = *it >= 0 && *it < (Id)state.instances.size() && state.instances[*it].locked ? s.instances.erase(it) : ++it;
    for (auto it = s.objects.begin(); it != s.objects.end();)
        it = *it >= 0 && *it < (Id)state.objects.size() && state.objects[*it].locked ? s.objects.erase(it) : ++it;
    for (auto it = s.bones.begin(); it != s.bones.end();) it = boneLocked(*it) ? s.bones.erase(it) : ++it;
}

void Document::enterPose() {
    if (posing_ || opDepth_ > 0 || state.activeSkeleton().bones.empty()) return;
    poseRest_ = state;
    posing_ = true;
    setPoseTurns(std::vector<Mat4>(state.activeSkeleton().bones.size()));
    if (onPoseChanged) onPoseChanged();
}

void Document::exitPose() {
    if (!posing_) return;
    posing_ = false;
    const Selection sel = selection;
    state = std::move(poseRest_);
    poseRest_ = ModelState();
    poseTurns_.clear(), poseXf_.clear();
    state.mesh.markGeometryMoved();
    for (ComponentDef& d : state.defs) d.mesh.markGeometryMoved();
    selection = sel;
    validateSelection();
    if (onPoseChanged) onPoseChanged();
    notifyChanged();
}

void Document::setPoseTurns(std::vector<Mat4> turns) {
    if (!posing_) return;
    const Skeleton& sk = poseRest_.activeSkeleton();   // (the bones of the level being edited)
    turns.resize(sk.bones.size());
    poseTurns_ = std::move(turns);
    poseXf_ = sk.posedTurns(poseTurns_);
    // the rest, bent: bound parts whole (their bone's matrix before their own), weighted vertices blended
    ModelState st = poseRest_;
    for (const BoneBinding& x : sk.bindings)
        if (x.instance >= 0 && x.instance < (Id)st.instances.size() && x.bone >= 0 && x.bone < (Id)poseXf_.size())
            st.instances[x.instance].xf = poseXf_[x.bone] * st.instances[x.instance].xf;
    for (const VertexWeights& w : sk.weights) {
        if (w.vertex < 0 || w.vertex >= (Id)st.activeMesh().vertices.size()) continue;
        const Vec3 p0 = poseRest_.activeMesh().vertices[w.vertex].p;
        Vec3 p;
        float sum = 0;
        for (int k = 0; k < 4; ++k)
            if (w.bone[k] >= 0 && w.bone[k] < (Id)poseXf_.size() && w.weight[k] > 0) p = p + poseXf_[w.bone[k]].transformPoint(p0) * w.weight[k], sum += w.weight[k];
        if (sum > 0) st.activeMesh().vertices[w.vertex].p = p / sum;
    }
    for (Id f = 0; f < (Id)st.activeMesh().faces.size(); ++f)
        if (st.activeMesh().faces[f].alive) st.activeMesh().recomputeNormal(f);
    const Selection sel = selection;
    const Id editing = state.editing;
    state = std::move(st);
    state.editing = editing;
    state.activeMesh().markGeometryMoved();
    selection = sel;
    notifyChanged();
}

Vec3 Document::boneHead(Id b) const {
    const auto& bones = state.activeSkeleton().bones;
    if (b < 0 || b >= (Id)bones.size()) return {};
    return posing_ && b < (Id)poseXf_.size() ? poseXf_[b].transformPoint(bones[b].head) : bones[b].head;
}

Vec3 Document::boneTail(Id b) const {
    const auto& bones = state.activeSkeleton().bones;
    if (b < 0 || b >= (Id)bones.size()) return {};
    return posing_ && b < (Id)poseXf_.size() ? poseXf_[b].transformPoint(bones[b].tail) : bones[b].tail;
}

} // namespace animus
