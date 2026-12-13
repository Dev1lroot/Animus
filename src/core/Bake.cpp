// SPDX-License-Identifier: AGPL-3.0-or-later
#include "Bake.h"

#include "Components.h"
#include "Triangulate.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cmath>
#include <thread>

namespace animus {

const BakeChart* BakeData::chart(Id root, Id instance, Id face) const {
    for (const BakeChart& c : charts)
        if (c.root == root && c.instance == instance && c.face == face) return &c;
    return nullptr;
}

namespace {

uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 1099511628211ull; }
uint64_t mixD(uint64_t h, double d) {
    uint64_t b;
    std::memcpy(&b, &d, sizeof b);
    return mix(h, b);
}

struct Tri { Vec3 a, b, c; };

// a bounding volume tree over triangles: rays that only ask whether anything is in the way
class Bvh {
public:
    void build(std::vector<Tri> tris) {
        tris_ = std::move(tris);
        idx_.resize(tris_.size());
        for (size_t i = 0; i < idx_.size(); ++i) idx_[i] = (uint32_t)i;
        nodes_.clear();
        if (!tris_.empty()) make(0, (uint32_t)idx_.size());
    }
    // anything between o and o + d * tMax (d of unit length)?
    bool blocked(const Vec3& o, const Vec3& d, double tMax) const {
        if (nodes_.empty()) return false;
        const Vec3 inv(1 / (std::fabs(d.x) > 1e-12 ? d.x : 1e-12), 1 / (std::fabs(d.y) > 1e-12 ? d.y : 1e-12),
                       1 / (std::fabs(d.z) > 1e-12 ? d.z : 1e-12));
        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp) {
            const Node& n = nodes_[stack[--sp]];
            if (!hitBox(n, o, inv, tMax)) continue;
            if (n.count) {
                for (uint32_t k = 0; k < n.count; ++k)
                    if (hitTri(tris_[idx_[n.first + k]], o, d, tMax)) return true;
            } else if (sp < 62) {
                stack[sp++] = n.first, stack[sp++] = n.first + 1;
            }
        }
        return false;
    }

private:
    struct Node { Vec3 mn, mx; uint32_t first = 0, count = 0; };   // (count 0: children at first, first + 1)
    std::vector<Tri> tris_;
    std::vector<uint32_t> idx_;
    std::vector<Node> nodes_;
    uint32_t make(uint32_t begin, uint32_t end) {
        const uint32_t me = (uint32_t)nodes_.size();
        nodes_.emplace_back();
        Vec3 mn(1e300, 1e300, 1e300), mx(-1e300, -1e300, -1e300), cmn = mn, cmx = mx;
        for (uint32_t i = begin; i < end; ++i) {
            const Tri& t = tris_[idx_[i]];
            for (const Vec3& p : {t.a, t.b, t.c})
                mn = Vec3(std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z)), mx = Vec3(std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z));
            const Vec3 c = (t.a + t.b + t.c) / 3.0;
            cmn = Vec3(std::min(cmn.x, c.x), std::min(cmn.y, c.y), std::min(cmn.z, c.z)), cmx = Vec3(std::max(cmx.x, c.x), std::max(cmx.y, c.y), std::max(cmx.z, c.z));
        }
        nodes_[me].mn = mn, nodes_[me].mx = mx;
        if (end - begin <= 4) {
            nodes_[me].first = begin, nodes_[me].count = end - begin;
            return me;
        }
        const Vec3 e = cmx - cmn;
        const int axis = e.x > e.y && e.x > e.z ? 0 : e.y > e.z ? 1 : 2;
        const uint32_t mid = (begin + end) / 2;
        std::nth_element(idx_.begin() + begin, idx_.begin() + mid, idx_.begin() + end, [&](uint32_t a, uint32_t b) {
            const Tri &ta = tris_[a], &tb = tris_[b];
            return (ta.a[axis] + ta.b[axis] + ta.c[axis]) < (tb.a[axis] + tb.b[axis] + tb.c[axis]);
        });
        const uint32_t kids = (uint32_t)nodes_.size();
        nodes_.emplace_back(), nodes_.emplace_back();   // (the two children side by side)
        const uint32_t l = make(begin, mid), r = make(mid, end);
        // (made where make put them: copied into the pair kept for them)
        nodes_[kids] = nodes_[l], nodes_[kids + 1] = nodes_[r];
        nodes_[me].first = kids, nodes_[me].count = 0;
        return me;
    }
    static bool hitBox(const Node& n, const Vec3& o, const Vec3& inv, double tMax) {
        double t0 = 0, t1 = tMax;
        for (int a = 0; a < 3; ++a) {
            double ta = (n.mn[a] - o[a]) * inv[a], tb = (n.mx[a] - o[a]) * inv[a];
            if (ta > tb) std::swap(ta, tb);
            t0 = std::max(t0, ta), t1 = std::min(t1, tb);
            if (t0 > t1) return false;
        }
        return true;
    }
    static bool hitTri(const Tri& T, const Vec3& o, const Vec3& d, double tMax) {
        const Vec3 e1 = T.b - T.a, e2 = T.c - T.a, h = d.cross(e2);
        const double det = e1.dot(h);
        if (std::fabs(det) < 1e-14) return false;
        const Vec3 s = o - T.a;
        const double u = s.dot(h) / det;
        if (u < 0 || u > 1) return false;
        const Vec3 q = s.cross(e1);
        const double v = d.dot(q) / det;
        if (v < 0 || u + v > 1) return false;
        const double t = e2.dot(q) / det;
        return t > 1e-6 && t < tMax;
    }
};

// a face to bake: its world points (outer, then holes), its plane, its chart's size
struct Job {
    Id root, instance, face;
    std::vector<std::vector<Vec3>> loops;
    Vec3 n, u, v;
    double minU = 0, minV = 0, plane = 0, texel = 0.125;
    int w = 2, h = 2, page = 0, x = 0, y = 0;
};

bool inside(const std::vector<std::vector<Vec2>>& loops, double x, double y) {   // (even-odd: holes are out)
    bool in = false;
    for (const auto& L : loops)
        for (size_t i = 0, j = L.size() - 1; i < L.size(); j = i++)
            if ((L[i].y > y) != (L[j].y > y) && x < (L[j].x - L[i].x) * (y - L[i].y) / (L[j].y - L[i].y) + L[i].x) in = !in;
    return in;
}

} // namespace

uint64_t bakeSignature(const ModelState& st) {
    uint64_t h = 1469598103934665603ull;
    auto meshSig = [&](const Mesh& m) {   // (its points and faces as they are: revisions differ from run to run)
        for (const Vertex& v : m.vertices)
            if (v.alive) h = mixD(mixD(mixD(h, v.p.x), v.p.y), v.p.z);
        for (const Face& f : m.faces) {
            h = mix(h, f.alive ? 1 + f.hidden : 0);
            if (f.alive)
                for (Id id : f.outer) h = mix(h, (uint64_t)id);
        }
    };
    meshSig(st.mesh);
    for (const ComponentDef& d : st.defs) meshSig(d.mesh);
    for (const Instance& in : st.instances) {
        h = mix(mix(mix(h, in.alive), in.hidden), (uint64_t)(in.def + 2));
        h = mix(h, (uint64_t)(in.parent + 2));
        for (double v : in.xf.m) h = mixD(h, v);
    }
    return h;
}

bool bakeShadows(const ModelState& st, const BakeSettings& s, BakeData& out, const std::function<bool(double)>& progress, std::string* error) {
    if (st.editing != kNone) {
        if (error) *error = "close the component being edited first";
        return false;
    }
    // what blocks light: everything visible
    std::vector<Tri> tris;
    std::vector<Job> jobs;
    auto gather = [&](const Mesh& m, const Mat4* xf, Id root, Id instance) {
        for (Id f = 0; f < (Id)m.faces.size(); ++f) {
            const Face& F = m.faces[f];
            if (!F.alive || F.hidden || F.outer.size() < 3) continue;
            // (cut-out faces, as baked grass layers: mostly holes; they neither shade nor need shadows of their own)
            auto cut = [&](Id mat) { return mat >= 0 && mat < (Id)st.materials.size() && st.materials[mat].cutout; };
            if (cut(F.front.material) && (F.back.material < 0 || cut(F.back.material))) continue;
            Job j;
            j.root = root, j.instance = instance, j.face = f;
            auto loop = [&](const std::vector<Id>& L) {
                j.loops.emplace_back();
                for (Id id : L) j.loops.back().push_back(xf ? xf->transformPoint(m.pos(id)) : m.pos(id));
            };
            loop(F.outer);
            for (const auto& hole : F.holes) loop(hole);
            j.n = xf ? transformCovector(*xf, F.normal).normalized() : F.normal;
            // (the side that faces up: a face on the ground faces down in Forma till it is turned, its top its back;
            // a wall, its front)
            if (j.n.z < -0.01) j.n = -j.n;
            planeBasis(j.n, j.u, j.v);
            std::vector<std::vector<Vec2>> flat;
            for (const auto& L : j.loops) {
                flat.emplace_back();
                for (const Vec3& p : L) flat.back().emplace_back(p.dot(j.u), p.dot(j.v));
            }
            for (const auto& t : triangulatePolygon(flat)) {
                Vec3 c[3];
                for (int k = 0; k < 3; ++k) {
                    int idx = t[k];
                    for (const auto& L : j.loops) {
                        if (idx < (int)L.size()) {
                            c[k] = L[idx];
                            break;
                        }
                        idx -= (int)L.size();
                    }
                }
                tris.push_back({c[0], c[1], c[2]});
            }
            jobs.push_back(std::move(j));
        }
    };
    gather(st.mesh, nullptr, kNone, kNone);
    for (const PlacedInstance& p : placedInstances(st)) gather(st.defs[p.def].mesh, &p.xf, p.root, p.inst);
    if (jobs.empty()) {
        if (error) *error = "there is nothing to bake";
        return false;
    }
    Bvh bvh;
    bvh.build(tris);
    // charts: as many texels a metre as asked (a face too big for a quarter page gets fewer), packed onto pages in
    // shelves; too many pages, and everything a little coarser
    const int P = std::clamp(s.pageSize, 256, 8192), maxChart = P / 4;
    double density = std::max(0.25, s.texelsPerMeter);
    std::vector<size_t> order(jobs.size());
    for (int attempt = 0;; ++attempt) {
        for (Job& j : jobs) {
            double mnU = 1e300, mxU = -1e300, mnV = 1e300, mxV = -1e300;
            for (const auto& L : j.loops)
                for (const Vec3& p : L) mnU = std::min(mnU, p.dot(j.u)), mxU = std::max(mxU, p.dot(j.u)), mnV = std::min(mnV, p.dot(j.v)), mxV = std::max(mxV, p.dot(j.v));
            j.texel = 1 / density;
            const double span = std::max(mxU - mnU, mxV - mnV);
            if (span / j.texel + 2 > maxChart) j.texel = span / (maxChart - 2);
            j.minU = mnU - j.texel, j.minV = mnV - j.texel, j.plane = j.loops[0][0].dot(j.n);
            j.w = std::max(2, (int)std::ceil((mxU - mnU) / j.texel) + 2), j.h = std::max(2, (int)std::ceil((mxV - mnV) / j.texel) + 2);
        }
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return jobs[a].h > jobs[b].h; });
        int page = 0, x = 0, y = 0, shelf = 0;
        for (size_t i : order) {
            Job& j = jobs[i];
            if (x + j.w > P) x = 0, y += shelf, shelf = 0;
            if (y + j.h > P) ++page, x = 0, y = 0, shelf = 0;
            j.page = page, j.x = x, j.y = y;
            x += j.w, shelf = std::max(shelf, j.h);
        }
        if (page < 16 || attempt > 12) {
            out.pages.assign((size_t)page + 1, std::vector<uint8_t>());
            break;
        }
        density *= 0.7;
    }
    for (auto& pg : out.pages) {
        pg.assign((size_t)P * P * 4, 0);
        for (size_t k = 0; k < pg.size(); k += 4) pg[k] = 255, pg[k + 1] = 255, pg[k + 3] = 255;
    }
    // the rays, a face at a time on every thread
    const Vec3 sun = s.sun.normalized();
    Vec3 su, sv;
    planeBasis(sun, su, sv);
    const double cone = std::tan(std::clamp(s.sunSoftness, 0.0, 20.0) * kPi / 180);
    const int sunRays = std::clamp(s.sunRays, 1, 256), skyRays = std::clamp(s.skyRays, 0, 512);
    std::atomic<size_t> next{0}, done{0};
    std::atomic<bool> stop{false};
    auto work = [&] {
        for (size_t i; !stop && (i = next++) < jobs.size();) {
            Job& j = jobs[i];
            std::vector<std::vector<Vec2>> flat;
            for (const auto& L : j.loops) {
                flat.emplace_back();
                for (const Vec3& p : L) flat.back().emplace_back(p.dot(j.u), p.dot(j.v));
            }
            std::vector<uint8_t>& pg = out.pages[(size_t)j.page];
            std::vector<int8_t> in((size_t)j.w * j.h, 0);
            const double lift = std::max(0.003, j.texel * 0.15);
            Vec3 nu, nv;
            planeBasis(j.n, nu, nv);
            for (int ty = 0; ty < j.h; ++ty)
                for (int tx = 0; tx < j.w; ++tx) {
                    const double cu = j.minU + (tx + 0.5) * j.texel, cv = j.minV + (ty + 0.5) * j.texel;
                    if (!inside(flat, cu, cv)) continue;
                    in[(size_t)ty * j.w + tx] = 1;
                    const Vec3 p = j.u * cu + j.v * cv + j.n * (j.plane + lift);
                    const uint32_t seed = (uint32_t)(tx * 73856093u ^ ty * 19349663u ^ (uint32_t)i * 83492791u);
                    const double rot = (seed % 1024) / 1024.0 * 2 * kPi;
                    double sunLit = 0;
                    if (j.n.dot(sun) > 0)
                        for (int k = 0; k < sunRays; ++k) {   // (points across the sun's disc: a Fibonacci spiral, turned per texel)
                            const double r = cone * std::sqrt((k + 0.5) / sunRays), a = k * 2.3999632 + rot;
                            const Vec3 d = (sun + su * (r * std::cos(a)) + sv * (r * std::sin(a))).normalized();
                            sunLit += bvh.blocked(p, d, 1e5) ? 0 : 1;
                        }
                    double sky = 1;
                    if (skyRays > 0) {   // (cosine-weighted over the half-sphere above the face)
                        int open = 0;
                        for (int k = 0; k < skyRays; ++k) {
                            const double r = std::sqrt((k + 0.5) / skyRays), a = k * 2.3999632 + rot;
                            const double z = std::sqrt(std::max(0.0, 1 - r * r));
                            const Vec3 d = (nu * (r * std::cos(a)) + nv * (r * std::sin(a)) + j.n * z).normalized();
                            open += bvh.blocked(p, d, s.skyDistance) ? 0 : 1;
                        }
                        sky = double(open) / skyRays;
                    }
                    uint8_t* px = &pg[((size_t)(j.y + ty) * P + (j.x + tx)) * 4];
                    px[0] = (uint8_t)std::lround(sunLit / sunRays * 255), px[1] = (uint8_t)std::lround(sky * 255);
                }
            // (the texels round it take the nearest inside ones': no seams where a face's edge is sampled)
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<int8_t> was = in;
                for (int ty = 0; ty < j.h; ++ty)
                    for (int tx = 0; tx < j.w; ++tx) {
                        if (was[(size_t)ty * j.w + tx]) continue;
                        int r = 0, g = 0, n = 0;
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int xx = tx + dx, yy = ty + dy;
                                if (xx < 0 || yy < 0 || xx >= j.w || yy >= j.h || !was[(size_t)yy * j.w + xx]) continue;
                                const uint8_t* q = &pg[((size_t)(j.y + yy) * P + (j.x + xx)) * 4];
                                r += q[0], g += q[1], ++n;
                            }
                        if (!n) continue;
                        uint8_t* px = &pg[((size_t)(j.y + ty) * P + (j.x + tx)) * 4];
                        px[0] = (uint8_t)(r / n), px[1] = (uint8_t)(g / n);
                        in[(size_t)ty * j.w + tx] = 1;
                    }
            }
            ++done;
        }
    };
    const int nt = s.threads > 0 ? s.threads : std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) pool.emplace_back(work);
    while (done < jobs.size() && !stop) {
        if (progress && !progress(double(done) / double(jobs.size()))) stop = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    for (auto& t : pool) t.join();
    if (stop) {
        if (error) *error = "stopped";
        out = BakeData();
        return false;
    }
    // the charts: where a world point is on its page
    out.charts.clear();
    for (const Job& j : jobs) {
        BakeChart c;
        c.root = j.root, c.instance = j.instance, c.face = j.face, c.page = j.page;
        const double k = 1 / (j.texel * P);
        // (p - origin) . u = ((p . u) - minU) / texel + x, over P: origin on the plane, moved back by the chart's place
        const Vec3 o = j.u * j.minU + j.v * j.minV + j.n * j.plane;
        c.u = j.u * k, c.v = j.v * k;
        c.origin = o - j.u * (j.x * j.texel) - j.v * (j.y * j.texel);
        out.charts.push_back(c);
    }
    out.sun = sun, out.texelsPerMeter = density, out.pageSize = P, out.signature = bakeSignature(st);
    if (progress) progress(1);
    return true;
}

} // namespace animus
