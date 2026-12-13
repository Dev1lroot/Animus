// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Skeleton.h"
#include <cstdio>

#include <algorithm>
#include <cmath>
#include <functional>

namespace animus {

Mat4 rigidInverse(const Mat4& m) {
    // [R t]^-1 = [R^T  -R^T t]
    Mat4 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.at(i, j) = m.at(j, i);
    const Vec3 t(m.at(0, 3), m.at(1, 3), m.at(2, 3));
    for (int i = 0; i < 3; ++i) r.at(i, 3) = -(r.at(i, 0) * t.x + r.at(i, 1) * t.y + r.at(i, 2) * t.z);
    return r;
}

bool Skeleton::setParent(Id bone, Id parent) {
    auto ok = [&](Id b) { return b >= 0 && b < (Id)bones.size() && bones[b].alive; };
    if (!ok(bone) || (parent != kNone && !ok(parent)) || bones[bone].parent == parent) return false;
    for (Id up = parent; ok(up); up = bones[up].parent)
        if (up == bone) return false;
    bones[bone].parent = parent;
    return true;
}

bool Skeleton::empty() const {
    for (const Bone& b : bones)
        if (b.alive) return false;
    return true;
}

Id Skeleton::find(const std::string& name) const {
    for (Id i = 0; i < (Id)bones.size(); ++i)
        if (bones[i].alive && bones[i].name == name) return i;
    return kNone;
}

Id Skeleton::add(Bone b) {
    if (b.name.empty()) b.name = "bone";
    const std::string base = b.name;
    for (int n = 2; find(b.name) != kNone; ++n) b.name = base + "." + std::to_string(n);
    if (b.parent != kNone && (b.parent < 0 || b.parent >= (Id)bones.size() || !bones[b.parent].alive)) b.parent = kNone;
    b.alive = true;
    bones.push_back(std::move(b));
    return (Id)bones.size() - 1;
}

void Skeleton::remove(Id bone) {
    if (bone < 0 || bone >= (Id)bones.size() || !bones[bone].alive) return;
    const Id up = bones[bone].parent;
    for (Bone& b : bones)
        if (b.parent == bone) b.parent = up;
    bones[bone].alive = false;
    std::erase_if(bindings, [&](const BoneBinding& x) { return x.bone == bone; });
    for (VertexWeights& w : weights)
        for (int k = 0; k < 4; ++k)
            if (w.bone[k] == bone) w.bone[k] = kNone, w.weight[k] = 0;
    std::erase_if(weights, [](const VertexWeights& w) { return w.bone[0] == kNone && w.bone[1] == kNone && w.bone[2] == kNone && w.bone[3] == kNone; });
}

void Skeleton::bind(Id instance, Id bone) {
    std::erase_if(bindings, [&](const BoneBinding& x) { return x.instance == instance; });
    if (bone != kNone && bone >= 0 && bone < (Id)bones.size() && bones[bone].alive) bindings.push_back({instance, bone});
}

Id Skeleton::boneOf(Id instance) const {
    for (const BoneBinding& x : bindings)
        if (x.instance == instance) return x.bone;
    return kNone;
}

const VertexWeights* Skeleton::weightsOf(Id vertex) const {
    for (const VertexWeights& w : weights)
        if (w.vertex == vertex) return &w;
    return nullptr;
}

void Skeleton::setWeight(Id vertex, Id bone, float w) {
    auto it = std::find_if(weights.begin(), weights.end(), [&](const VertexWeights& x) { return x.vertex == vertex; });
    if (it == weights.end()) {
        if (w <= 0) return;
        VertexWeights nw;
        nw.vertex = vertex;
        weights.push_back(nw);
        it = weights.end() - 1;
    }
    // this bone gets w (at most 1); the others share what is left, in the proportions they had
    w = std::min(w, 1.0f);
    std::vector<std::pair<Id, float>> all;
    float others = 0;
    for (int k = 0; k < 4; ++k)
        if (it->bone[k] != kNone && it->bone[k] != bone) all.push_back({it->bone[k], it->weight[k]}), others += it->weight[k];
    if (others > 0)
        for (auto& [b, x] : all) x *= (w > 0 ? 1 - w : 1) / others;
    if (w > 0) all.push_back({bone, all.empty() ? 1.0f : w});
    std::erase_if(all, [](auto& a) { return !(a.second > 0); });
    std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.second > b.second; });
    if (all.size() > 4) all.resize(4);
    float sum = 0;
    for (auto& [b, x] : all) sum += x;
    for (int k = 0; k < 4; ++k) {
        it->bone[k] = k < (int)all.size() ? all[k].first : kNone;
        it->weight[k] = k < (int)all.size() && sum > 0 ? all[k].second / sum : 0;
    }
    if (all.empty()) weights.erase(it);
}

static double segmentDistance(const Vec3& p, const Vec3& a, const Vec3& b) {
    const Vec3 ab = b - a;
    const double l2 = ab.dot(ab);
    const double t = l2 > 1e-20 ? std::clamp((p - a).dot(ab) / l2, 0.0, 1.0) : 0.0;
    return (p - (a + ab * t)).length();
}

void Skeleton::autoWeights(const Mesh& mesh) {
    weights.clear();
    for (Id v = 0; v < (Id)mesh.vertices.size(); ++v) {
        if (!mesh.vertices[v].alive) continue;
        std::vector<std::pair<double, Id>> near;
        for (Id b = 0; b < (Id)bones.size(); ++b)
            if (bones[b].alive) near.push_back({segmentDistance(mesh.vertices[v].p, bones[b].head, bones[b].tail), b});
        if (near.empty()) continue;
        std::sort(near.begin(), near.end());
        // (the reach grows with the bone's length too: a vertex on a joint, as near to both bones, shares them)
        const Bone& nb = bones[near[0].second];
        const double d0 = near[0].first, reach = d0 * 1.5 + 0.05 * (nb.tail - nb.head).length() + 1e-9;
        VertexWeights w;
        w.vertex = v;
        float sum = 0;
        for (size_t k = 0; k < near.size() && k < 4 && near[k].first <= reach; ++k) {
            // full weight at the nearest distance, none at 1.5 times it
            const double t = std::clamp((reach - near[k].first) / (reach - d0), 0.0, 1.0);
            if (t <= 1e-6) continue;
            w.bone[k] = near[k].second, w.weight[k] = float(t * t), sum += w.weight[k];
        }
        if (sum <= 0) continue;
        for (float& x : w.weight) x /= sum;
        weights.push_back(w);
    }
}

void Skeleton::transform(const Mat4& xf) {
    for (Bone& b : bones) b.head = xf.transformPoint(b.head), b.tail = xf.transformPoint(b.tail);
}

std::map<Id, Id> Skeleton::moveInto(Skeleton& to, const std::set<Id>& which, const Mat4& xf, const Mesh* fromMesh, const Mesh* toMesh,
                                    const std::set<Id>* bindInto) {
    std::map<Id, Id> m;
    for (Id b : order()) {   // (parents first: a parent moved has its new id when its child is placed)
        if (!which.count(b) || !bones[b].alive) continue;
        Bone nb = bones[b];
        nb.head = xf.transformPoint(nb.head), nb.tail = xf.transformPoint(nb.tail);
        auto pit = m.find(nb.parent);
        nb.parent = pit == m.end() ? kNone : pit->second;
        m[b] = to.add(nb);
    }
    if (fromMesh && toMesh)
        for (const VertexWeights& w : weights) {
            if (w.vertex < 0 || w.vertex >= (Id)fromMesh->vertices.size() || !fromMesh->vertices[w.vertex].alive) continue;
            VertexWeights nw;
            float sum = 0;
            for (int k = 0, n = 0; k < 4; ++k) {
                auto it = m.find(w.bone[k]);
                if (it == m.end() || w.weight[k] <= 0) continue;
                nw.bone[n] = it->second, nw.weight[n] = w.weight[k], sum += w.weight[k], ++n;
            }
            if (sum <= 0) continue;
            nw.vertex = toMesh->findVertex(xf.transformPoint(fromMesh->vertices[w.vertex].p), 1e-6);
            if (nw.vertex == kNone) continue;
            for (float& x : nw.weight) x /= sum;
            std::erase_if(to.weights, [&](const VertexWeights& o) { return o.vertex == nw.vertex; });
            to.weights.push_back(nw);
        }
    if (bindInto)
        for (const BoneBinding& x : bindings) {
            auto it = m.find(x.bone);
            if (it != m.end() && bindInto->count(x.instance)) to.bind(x.instance, it->second);
        }
    for (const auto& [b, nb] : m) remove(b);
    return m;
}

void Skeleton::remapInstances(const std::map<Id, Id>& m) {
    std::vector<BoneBinding> out;
    for (const BoneBinding& x : bindings)
        if (auto it = m.find(x.instance); it != m.end()) out.push_back({it->second, x.bone});
    bindings = std::move(out);
}

std::vector<Id> Skeleton::order() const {
    std::vector<Id> out;
    std::vector<int> state(bones.size(), 0); // 0 unseen, 1 on the path, 2 done
    std::function<void(Id)> visit = [&](Id b) {
        if (state[b] == 2) return;
        if (state[b] == 1) return; // (a loop: the caller treats it as a root)
        state[b] = 1;
        const Id p = bones[b].parent;
        if (p >= 0 && p < (Id)bones.size() && bones[p].alive && state[p] != 1) visit(p);
        state[b] = 2;
        out.push_back(b);
    };
    for (Id b = 0; b < (Id)bones.size(); ++b)
        if (bones[b].alive) visit(b);
    return out;
}

Mat4 Skeleton::restFrame(Id bone) const {
    const Bone& b = bones[bone];
    Vec3 y = b.tail - b.head;
    if (y.length2() < 1e-20) y = Vec3(0, 0, 1);
    y = y.normalized();
    // X: perpendicular to Y, as near the model's X as can be, then turned by roll about Y
    Vec3 ref = std::fabs(y.x) < 0.9 ? Vec3(1, 0, 0) : Vec3(0, 1, 0);
    Vec3 x = (ref - y * ref.dot(y)).normalized();
    if (b.roll != 0) x = Mat4::rotation(y, b.roll).transformDir(x);
    const Vec3 z = x.cross(y);
    Mat4 m;
    m.at(0, 0) = x.x, m.at(1, 0) = x.y, m.at(2, 0) = x.z;
    m.at(0, 1) = y.x, m.at(1, 1) = y.y, m.at(2, 1) = y.z;
    m.at(0, 2) = z.x, m.at(1, 2) = z.y, m.at(2, 2) = z.z;
    m.at(0, 3) = b.head.x, m.at(1, 3) = b.head.y, m.at(2, 3) = b.head.z;
    return m;
}

std::vector<Mat4> Skeleton::posed(const std::vector<BonePose>& pose) const {
    std::vector<Mat4> turns(bones.size());
    for (Id b = 0; b < (Id)bones.size() && b < (Id)pose.size(); ++b) {
        const BonePose& bp = pose[b];
        turns[b] = Mat4::translation(bp.offset);
        if (bp.angle != 0 && bp.axis.length2() > 1e-20) turns[b] = turns[b] * Mat4::rotation(bp.axis, bp.angle);
    }
    return posedTurns(turns);
}

std::vector<std::pair<Id, int>> Skeleton::pointsAt(const Vec3& p, double tol) const {
    std::vector<std::pair<Id, int>> out;
    for (Id b = 0; b < (Id)bones.size(); ++b) {
        if (!bones[b].alive) continue;
        if (bones[b].head.nearlyEquals(p, tol)) out.push_back({b, 0});
        if (bones[b].tail.nearlyEquals(p, tol)) out.push_back({b, 1});
    }
    return out;
}

std::vector<Mat4> Skeleton::posedTurns(const std::vector<Mat4>& turnsIn) const {
    std::vector<Mat4> rest(bones.size()), world(bones.size()), out(bones.size());
    std::vector<bool> done(bones.size(), false);
    for (Id b : order()) {
        rest[b] = restFrame(b);
        Mat4 local = rest[b]; // the bone's rest frame relative to its parent's
        Mat4 parentWorld;
        const Id p = bones[b].parent;
        if (p >= 0 && p < (Id)bones.size() && done[p]) {
            local = rigidInverse(rest[p]) * rest[b];
            parentWorld = world[p];
        }
        const Mat4 turn = b < (Id)turnsIn.size() ? turnsIn[b] : Mat4();
        world[b] = parentWorld * local * turn;
        out[b] = world[b] * rigidInverse(rest[b]);
        done[b] = true;
    }
    return out;
}

namespace humanoid {

std::string fingerName(int finger, int segment, bool left) {
    char b[32];
    std::snprintf(b, sizeof b, "%s.%02d.%s", kFingers[std::clamp(finger, 0, 4)], std::clamp(segment, 0, 2) + 1, left ? "L" : "R");
    return b;
}

int addHumanoid(Skeleton& sk, const Vec3& base, double height) {
    const double k = height / 1.75;   // (made for 1.75 m, then sized)
    auto at = [&](double x, double y, double z) { return base + Vec3(x, y, z) * k; };
    int added = 0;
    auto bone = [&](const std::string& name, const std::string& parent, const Vec3& h, const Vec3& t) {
        const Id p = parent.empty() ? kNone : sk.find(parent);
        Id b = sk.find(name);
        if (b == kNone) {
            Bone bn;
            bn.name = name, bn.head = h, bn.tail = t, bn.parent = p;
            b = sk.add(bn);
            ++added;
        } else if (sk.bones[b].parent == kNone && p != kNone && p != b) {
            sk.bones[b].parent = p;
        }
        return b;
    };
    // the body (it faces +Y; its left is -X)
    bone(kHips, "", at(0, 0, 0.95), at(0, 0, 1.05));
    bone(kSpine, kHips, at(0, 0, 1.05), at(0, 0, 1.22));
    bone(kChest, kSpine, at(0, 0, 1.22), at(0, 0, 1.42));
    bone(kNeck, kChest, at(0, 0, 1.42), at(0, 0, 1.55));
    bone(kHead, kNeck, at(0, 0, 1.55), at(0, 0, 1.75));
    for (int side = 0; side < 2; ++side) {
        const bool left = side == 0;
        const double sx = left ? -1 : 1;
        const char* L = left ? "L" : "R";
        auto n = [&](const char* b) { return std::string(b) + "." + L; };
        // the arm, out level (a T-pose)
        bone(n("shoulder"), kChest, at(sx * 0.03, 0, 1.40), at(sx * 0.17, 0, 1.40));
        bone(n("upper_arm"), n("shoulder"), at(sx * 0.17, 0, 1.40), at(sx * 0.45, 0, 1.40));
        bone(n("lower_arm"), n("upper_arm"), at(sx * 0.45, 0, 1.40), at(sx * 0.70, 0, 1.40));
        bone(n("hand"), n("lower_arm"), at(sx * 0.70, 0, 1.40), at(sx * 0.78, 0, 1.40));
        // the fingers: three segments each, from the hand; the thumb forward and out, the others side by side
        static const double across[5] = {0.035, 0.025, 0.008, -0.009, -0.025};   // (along Y: forward of the hand's line)
        static const double seg[5][3] = {{0.035, 0.03, 0.025}, {0.04, 0.025, 0.02}, {0.045, 0.028, 0.022}, {0.042, 0.026, 0.02}, {0.033, 0.02, 0.018}};
        for (int f = 0; f < 5; ++f) {
            Vec3 p = f == 0 ? at(sx * 0.72, 0.03, 1.39) : at(sx * 0.785, across[f], 1.40);
            const Vec3 dir = f == 0 ? Vec3(sx * 0.6, 0.8, -0.1).normalized() : Vec3(sx, 0, 0);
            std::string parent = n("hand");
            for (int s = 0; s < 3; ++s) {
                const Vec3 q = p + dir * (seg[f][s] * k);
                const std::string name = fingerName(f, s, left);
                bone(name, parent, p, q);
                parent = name, p = q;
            }
        }
        // the leg
        bone(n("upper_leg"), kHips, at(sx * 0.10, 0, 0.95), at(sx * 0.10, 0, 0.52));
        bone(n("lower_leg"), n("upper_leg"), at(sx * 0.10, 0, 0.52), at(sx * 0.10, 0, 0.10));
        bone(n("foot"), n("lower_leg"), at(sx * 0.10, 0, 0.10), at(sx * 0.10, 0.13, 0.02));
        bone(n("toes"), n("foot"), at(sx * 0.10, 0.13, 0.02), at(sx * 0.10, 0.20, 0.02));
    }
    return added;
}

} // namespace humanoid

} // namespace animus
