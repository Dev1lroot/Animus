// SPDX-License-Identifier: AGPL-3.0-or-later
#include "BodyFile.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>

namespace animus {

static_assert(std::endian::native == std::endian::little, "the binary .forma is read and written as it lies in memory");

namespace {

constexpr char kMagic[8] = {char(0x89), 'F', 'O', 'R', 'M', 'A', '\r', '\n'};

template <class T> void put(std::string& out, T v) { out.append(reinterpret_cast<const char*>(&v), sizeof(T)); }
template <class T> T get(std::string_view b, size_t at) {
    T v;
    std::memcpy(&v, b.data() + at, sizeof(T));
    return v;
}
size_t padded(size_t n) { return (n + 7) & ~size_t(7); }

// A mesh chunk: eleven u32 (Head), then its columns, each a run of numbers of one kind: u8, u32, f32 or f64. A column
// has its numbers' first bytes together, then all their second ones ... (much alike: a zip then packs them well);
// whole numbers are each kept as the step from the one before (zigzag: 0, -1, 1, -2, 2 ...).
struct Head {
    uint32_t vertices, edges, faces, holes, corners;   // (corners: of all faces' loops)
    uint32_t uvs, axes, bent, bentCorners, bentLoops;  // (maps, projection axes, and maps with corner corrections)
    uint32_t paint, nextCurve;
};
static_assert(sizeof(Head) == 48);

enum SideFlags : uint8_t { kUv = 1, kShared = 2, kProjected = 4, kAxis = 8, kBent = 16, kOpposite = 32 };   // (kOpposite: the front's axis, turned round)

class Writer {
public:
    std::string out;
    template <class T> void column(const std::vector<T>& v) {
        const size_t at = out.size(), n = v.size();
        out.resize(at + n * sizeof(T));
        const char* in = reinterpret_cast<const char*>(v.data());
        for (size_t b = 0; b < sizeof(T); ++b)
            for (size_t i = 0; i < n; ++i) out[at + b * n + i] = in[i * sizeof(T) + b];
    }
    void whole(const std::vector<int32_t>& v) {
        std::vector<uint32_t> d(v.size());
        uint32_t last = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t step = uint32_t(v[i]) - last;
            d[i] = (step << 1) ^ (step >> 31 ? 0xFFFFFFFFu : 0u);
            last = uint32_t(v[i]);
        }
        column(d);
    }
    void vectors(const std::vector<Vec3>& v) {
        std::vector<double> c(v.size());
        for (int k = 0; k < 3; ++k) {
            for (size_t i = 0; i < v.size(); ++i) c[i] = v[i][k];
            column(c);
        }
    }
};

class Reader {
public:
    explicit Reader(std::string_view b, size_t at) : b_(b), at_(at) {}
    template <class T> std::vector<T> column(size_t n) {   // (the lengths were checked: sizeOf)
        std::vector<T> v(n);
        char* o = reinterpret_cast<char*>(v.data());
        const char* in = b_.data() + at_;
        for (size_t b = 0; b < sizeof(T); ++b)
            for (size_t i = 0; i < n; ++i) o[i * sizeof(T) + b] = in[b * n + i];
        at_ += n * sizeof(T);
        return v;
    }
    std::vector<int32_t> whole(size_t n) {
        const std::vector<uint32_t> d = column<uint32_t>(n);
        std::vector<int32_t> v(n);
        uint32_t last = 0;
        for (size_t i = 0; i < n; ++i) {
            last += (d[i] >> 1) ^ (0u - (d[i] & 1));
            v[i] = int32_t(last);
        }
        return v;
    }
    std::vector<double> reals(size_t n) {
        std::vector<double> v = column<double>(n);
        for (double& x : v)
            if (!std::isfinite(x)) x = 0;
        return v;
    }
    std::vector<Vec3> vectors(size_t n) {
        std::vector<Vec3> v(n);
        for (int k = 0; k < 3; ++k) {
            const std::vector<double> c = reals(n);
            for (size_t i = 0; i < n; ++i) v[i][k] = c[i];
        }
        return v;
    }

private:
    std::string_view b_;
    size_t at_;
};

uint64_t sizeOf(const Head& h) {
    return sizeof(Head) + uint64_t(h.vertices) * 24 + uint64_t(h.edges) * 13 + uint64_t(h.faces) * (8 + 24 + 1 + 2 * 5) + uint64_t(h.holes) * 4 +
           uint64_t(h.corners) * 4 + uint64_t(h.uvs) * 4 + uint64_t(h.axes) * 24 + uint64_t(h.bent) * 8 + uint64_t(h.bentCorners) * 40 +
           uint64_t(h.bentLoops) * 4 + uint64_t(h.paint) * 16;
}

bool fail(std::string* error, const char* why) {
    if (error) *error = why;
    return false;
}

// (the header, then the number of different maps, then them)
bool readHead(std::string_view b, Head& h, uint32_t& maps) {
    if (b.size() < sizeof(Head) + 8) return false;
    h = get<Head>(b, 0);
    maps = get<uint32_t>(b, sizeof(Head));
    return sizeOf(h) + 8 + uint64_t(maps) * 72 == b.size() && h.vertices <= INT32_MAX && h.edges <= INT32_MAX && h.faces <= INT32_MAX &&
           h.uvs <= uint64_t(h.faces) * 2 && h.bent <= h.uvs && h.axes <= uint64_t(h.faces) * 2;
}

} // namespace

bool isBodyFile(std::string_view b) { return b.size() >= 16 && std::memcmp(b.data(), kMagic, 8) == 0; }

bool readBodyFile(std::string_view b, BodyFile& out, std::string* error) {
    out = BodyFile();
    if (!isBodyFile(b)) return fail(error, "not a binary .forma");
    if (get<uint32_t>(b, 8) != kBodyVersion) return fail(error, "this .forma was saved by a newer version");
    const uint32_t chunks = get<uint32_t>(b, 12);
    size_t at = 16;
    for (uint32_t i = 0; i < chunks; ++i) {
        if (b.size() - at < 16) return fail(error, "the .forma is cut short");
        const uint64_t n = get<uint64_t>(b, at + 8);
        const std::string_view what = b.substr(at, 4);
        at += 16;
        if (n > b.size() - at) return fail(error, "the .forma is cut short");
        if (what == "JSON") out.json = b.substr(at, size_t(n));
        else if (what == "MESH") out.meshes.push_back(b.substr(at, size_t(n)));
        at = std::min(b.size(), at + padded(size_t(n)));
    }
    return !out.json.empty() || fail(error, "the .forma has nothing in it");
}

std::string writeBodyFile(std::string_view json, const std::vector<std::string_view>& meshes) {
    std::string out(kMagic, 8);
    size_t total = 32 + padded(json.size());
    for (std::string_view m : meshes) total += 16 + padded(m.size());
    out.reserve(total);
    put(out, kBodyVersion);
    put(out, uint32_t(meshes.size() + 1));
    auto chunk = [&](const char* what, std::string_view data) {
        out.append(what, 4);
        put(out, uint32_t(0));
        put(out, uint64_t(data.size()));
        out.append(data);
        out.resize(padded(out.size()), '\0');
    };
    chunk("JSON", json);
    for (std::string_view m : meshes) chunk("MESH", m);
    return out;
}

bool packedCounts(std::string_view bytes, MeshCounts& out) {
    Head h;
    uint32_t maps;
    if (!readHead(bytes, h, maps)) return false;
    out = {h.vertices, h.edges, h.faces};
    return true;
}

std::string packMesh(const Mesh& m) {
    std::vector<Id> at(m.vertices.size(), kNone);
    std::vector<Vec3> pos;
    std::vector<int32_t> paintV, paintM;
    std::vector<float> paintW, paintS;
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        const Vertex& v = m.vertices[i];
        if (!v.alive) continue;
        at[i] = Id(pos.size());
        pos.push_back(v.p);
        for (const PaintWeight& w : v.paint)
            paintV.push_back(at[i]), paintM.push_back(w.material), paintW.push_back(w.weight), paintS.push_back(w.scale);
    }
    std::vector<int32_t> ea, eb, curve;
    std::vector<uint8_t> eflags;
    for (const Edge& e : m.edges) {
        if (!e.alive || at[e.v[0]] == kNone || at[e.v[1]] == kNone) continue;
        ea.push_back(at[e.v[0]]), eb.push_back(at[e.v[1]]), curve.push_back(e.curve);
        eflags.push_back(uint8_t(e.soft | e.smooth << 1 | e.hidden << 2));
    }
    std::vector<int32_t> size, holes, holeSize, corners, material[2], uvOf, bentCorners, bentLoops, loops;
    std::vector<uint8_t> fflags, sflags[2];
    std::vector<Vec3> normal, axes, bentPos, mapV[3];
    std::vector<double> bentFix[2];
    std::map<std::array<double, 9>, int32_t> maps;   // (many faces share one: kept once)
    for (const Face& f : m.faces) {
        if (!f.alive) continue;
        bool ok = true;
        for (Id v : f.outer) ok = ok && at[v] != kNone;
        for (const auto& h : f.holes)
            for (Id v : h) ok = ok && at[v] != kNone;
        if (!ok) continue;
        size.push_back(int32_t(f.outer.size())), holes.push_back(int32_t(f.holes.size()));
        for (Id v : f.outer) corners.push_back(at[v]);
        for (const auto& h : f.holes) {
            holeSize.push_back(int32_t(h.size()));
            for (Id v : h) corners.push_back(at[v]);
        }
        normal.push_back(f.normal), fflags.push_back(f.hidden);
        for (int s = 0; s < 2; ++s) {
            const FaceSide& side = s ? f.back : f.front;
            const TexMap& t = side.tex;
            uint8_t fl = 0;
            if (t.valid) {
                fl |= kUv | (t.shared ? kShared : 0) | (t.projected ? kProjected : 0);
                const std::array<double, 9> key{t.origin.x, t.origin.y, t.origin.z, t.u.x, t.u.y, t.u.z, t.v.x, t.v.y, t.v.z};
                const auto [it, fresh] = maps.emplace(key, int32_t(maps.size()));
                if (fresh) mapV[0].push_back(t.origin), mapV[1].push_back(t.u), mapV[2].push_back(t.v);
                uvOf.push_back(it->second);
                if (t.hasCorners()) {
                    fl |= kBent;
                    bentCorners.push_back(int32_t(t.cornerPos.size())), bentLoops.push_back(int32_t(t.cornerLoops.size()));
                    for (size_t k = 0; k < t.cornerPos.size(); ++k)
                        bentPos.push_back(t.cornerPos[k]), bentFix[0].push_back(t.cornerFix[k].x), bentFix[1].push_back(t.cornerFix[k].y);
                    for (int L : t.cornerLoops) loops.push_back(L);
                }
            }
            if (side.axis.length2() > 0.5) {
                const Vec3 &a = side.axis, &b = f.front.axis;
                if (s && b.length2() > 0.5 && a.x == -b.x && a.y == -b.y && a.z == -b.z) fl |= kOpposite;
                else fl |= kAxis, axes.push_back(a);
            }
            sflags[s].push_back(fl), material[s].push_back(side.material);
        }
    }
    Writer w;
    const Head h{uint32_t(pos.size()), uint32_t(ea.size()), uint32_t(size.size()), uint32_t(holeSize.size()), uint32_t(corners.size()),
                 uint32_t(uvOf.size()), uint32_t(axes.size()), uint32_t(bentCorners.size()), uint32_t(bentPos.size()), uint32_t(loops.size()),
                 uint32_t(paintV.size()), uint32_t(m.nextCurve())};
    put(w.out, h);
    put(w.out, uint32_t(mapV[0].size()));
    put(w.out, uint32_t(0));
    w.vectors(pos);
    w.whole(ea), w.whole(eb), w.whole(curve), w.column(eflags);
    w.whole(size), w.whole(holes), w.whole(holeSize), w.whole(corners);
    w.vectors(normal), w.column(fflags);
    for (int s = 0; s < 2; ++s) w.whole(material[s]), w.column(sflags[s]);
    w.whole(uvOf);
    for (const auto& v : mapV) w.vectors(v);
    w.vectors(axes);
    w.whole(bentCorners), w.whole(bentLoops), w.vectors(bentPos), w.column(bentFix[0]), w.column(bentFix[1]), w.whole(loops);
    w.whole(paintV), w.whole(paintM), w.column(paintW), w.column(paintS);
    return std::move(w.out);
}

bool unpackMesh(std::string_view bytes, Mesh& m, std::vector<Id>* faces, std::string* error) {
    m = Mesh();
    if (faces) faces->clear();
    Head h;
    uint32_t maps;
    if (!readHead(bytes, h, maps)) return fail(error, "a mesh in the .forma is damaged");
    Reader r(bytes, sizeof(Head) + 8);
    const Id nv = Id(h.vertices);
    {
        const std::vector<Vec3> pos = r.vectors(h.vertices);
        m.vertices.resize(pos.size());
        for (size_t i = 0; i < pos.size(); ++i) m.vertices[i].p = pos[i];
    }
    {
        const std::vector<int32_t> a = r.whole(h.edges), b = r.whole(h.edges), curve = r.whole(h.edges);
        const std::vector<uint8_t> flags = r.column<uint8_t>(h.edges);
        m.edges.reserve(h.edges);
        for (size_t i = 0; i < h.edges; ++i) {
            if (a[i] < 0 || b[i] < 0 || a[i] >= nv || b[i] >= nv || a[i] == b[i]) continue;
            Edge e;
            e.v[0] = a[i], e.v[1] = b[i];
            e.soft = flags[i] & 1, e.smooth = flags[i] & 2, e.hidden = flags[i] & 4;
            e.curve = curve[i] >= 0 && curve[i] < INT32_MAX ? curve[i] : kNone;
            m.edges.push_back(e);
        }
    }
    const std::vector<int32_t> size = r.whole(h.faces), holes = r.whole(h.faces), holeSize = r.whole(h.holes), corners = r.whole(h.corners);
    const std::vector<Vec3> normal = r.vectors(h.faces);
    const std::vector<uint8_t> fflags = r.column<uint8_t>(h.faces);
    std::vector<int32_t> material[2];
    std::vector<uint8_t> sflags[2];
    for (int s = 0; s < 2; ++s) material[s] = r.whole(h.faces), sflags[s] = r.column<uint8_t>(h.faces);
    const std::vector<int32_t> uvOf = r.whole(h.uvs);
    const std::vector<Vec3> origin = r.vectors(maps), mu = r.vectors(maps), mv = r.vectors(maps), axes = r.vectors(h.axes);
    const std::vector<int32_t> bentCorners = r.whole(h.bent), bentLoops = r.whole(h.bent);
    const std::vector<Vec3> bentPos = r.vectors(h.bentCorners);
    const std::vector<double> fixU = r.reals(h.bentCorners), fixV = r.reals(h.bentCorners);
    const std::vector<int32_t> loops = r.whole(h.bentLoops), paintV = r.whole(h.paint), paintM = r.whole(h.paint);
    const std::vector<float> paintW = r.column<float>(h.paint), paintS = r.column<float>(h.paint);

    auto damaged = [&] {
        m = Mesh();
        if (faces) faces->clear();
        return fail(error, "a mesh in the .forma is damaged");
    };
    // (counts that run past what they count: the columns no longer fit each other, so nothing after can be told)
    size_t corner = 0, hole = 0, uv = 0, axis = 0, bent = 0, bentAt = 0, loopAt = 0;
    m.faces.reserve(h.faces);
    for (size_t i = 0; i < h.faces; ++i) {
        Face f;
        bool ok = size[i] >= 3;
        auto loop = [&](int32_t n, std::vector<Id>& L) {
            if (n < 0 || size_t(n) > corners.size() - corner) return false;
            L.assign(corners.begin() + ptrdiff_t(corner), corners.begin() + ptrdiff_t(corner + size_t(n)));
            corner += size_t(n);
            for (Id v : L) ok = ok && v >= 0 && v < nv;
            return true;
        };
        if (!loop(size[i], f.outer) || holes[i] < 0 || size_t(holes[i]) > holeSize.size() - hole) return damaged();
        f.holes.resize(size_t(holes[i]));
        for (auto& L : f.holes)
            if (!loop(holeSize[hole++], L)) return damaged();
        f.normal = normal[i];
        if (const double l = f.normal.length2(); std::fabs(l - 1) > 1e-12) f.normal = f.normal.normalized();
        f.hidden = fflags[i] & 1;
        for (int s = 0; s < 2; ++s) {
            FaceSide& side = s ? f.back : f.front;
            const uint8_t fl = sflags[s][i];
            side.material = material[s][i] >= 0 ? material[s][i] : kNone;
            if (fl & kUv) {
                if (uv >= uvOf.size() || uvOf[uv] < 0 || size_t(uvOf[uv]) >= maps) return damaged();
                const size_t k = size_t(uvOf[uv++]);
                side.tex.valid = true, side.tex.shared = fl & kShared, side.tex.projected = fl & kProjected;
                side.tex.origin = origin[k], side.tex.u = mu[k], side.tex.v = mv[k];
                if (fl & kBent) {
                    if (bent >= bentCorners.size()) return damaged();
                    const int32_t nc = bentCorners[bent], nl = bentLoops[bent];
                    ++bent;
                    if (nc < 0 || nl < 0 || size_t(nc) > bentPos.size() - bentAt || size_t(nl) > loops.size() - loopAt) return damaged();
                    for (int32_t c = 0; c < nc; ++c, ++bentAt) side.tex.cornerPos.push_back(bentPos[bentAt]), side.tex.cornerFix.emplace_back(fixU[bentAt], fixV[bentAt]);
                    int64_t sum = 0;
                    bool fits = true;
                    for (int32_t c = 0; c < nl; ++c, ++loopAt) side.tex.cornerLoops.push_back(loops[loopAt]), sum += loops[loopAt], fits = fits && loops[loopAt] > 0;
                    if (nl && (!fits || sum != nc)) side.tex.cornerPos.clear(), side.tex.cornerFix.clear(), side.tex.cornerLoops.clear();
                }
            }
            if (fl & kAxis) {
                if (axis >= axes.size()) return damaged();
                side.axis = axes[axis++];
                if (const double l = side.axis.length2(); std::fabs(l - 1) > 1e-12) side.axis = side.axis.normalized();
            } else if (s && (fl & kOpposite)) {
                side.axis = -f.front.axis;
            }
        }
        if (faces) faces->push_back(ok ? Id(m.faces.size()) : kNone);
        if (ok) m.faces.push_back(std::move(f));
    }
    for (size_t i = 0; i < h.paint; ++i) {
        const float w = paintW[i], s = paintS[i];
        if (paintV[i] < 0 || paintV[i] >= nv || !(w > 0) || !std::isfinite(w)) continue;
        m.vertices[size_t(paintV[i])].paint.push_back({paintM[i] >= 0 ? paintM[i] : kNone, std::min(w, 1.0f), std::isfinite(s) ? std::clamp(s, 0.05f, 20.0f) : 1.0f});
    }
    m.setNextCurve(h.nextCurve < uint32_t(INT32_MAX) ? std::max<Id>(1, Id(h.nextCurve)) : 1);
    return true;
}

} // namespace animus
