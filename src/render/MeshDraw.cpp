// SPDX-License-Identifier: AGPL-3.0-or-later
#include "render/MeshDraw.h"

#include "core/SurfaceMesh.h"

#include <algorithm>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace animus {

namespace {

using PaintList = std::vector<std::pair<int, float>>;

// Layers are composited over each other in material id order, so a vertex's normalised weights turn into "over"
// opacities.
float paintAlpha(const PaintList& P, Id L) {
    double rest = 1;
    for (const auto& [mat, w] : P) rest -= w;
    double cum = std::max(rest, 0.0);
    for (Id mat = -1;;) {
        Id next = std::numeric_limits<Id>::max();   // next material id above `mat` present at this vertex
        float wn = 0;
        for (const auto& [pm, w] : P)
            if (pm > mat && pm < next) next = pm, wn = w;
        if (next == std::numeric_limits<Id>::max()) return 0.0f;
        cum += wn;
        if (next == L) return cum > 1e-9 ? (float)(wn / cum) : 0.0f;
        mat = next;
    }
}

DrawVertex vertexAt(const Vec3& p, const Vec3& n, const Vec2& uf, const Vec2& ub, const Color& cf, const Color& cb, float layer, float part,
                    float seed, float height, Id face, Id vid) {
    DrawVertex v;
    v.p = p, v.n = n, v.uvF = uf, v.uvB = ub, v.colF = cf, v.colB = cb;
    v.surf[0] = layer, v.surf[1] = part, v.surf[2] = seed, v.surf[3] = height;
    v.face = face, v.vertex = vid;
    return v;
}

// The Material Brush's paint over the faces' masks (core/PaintMask.h): a layer for each material on a mask, then the
// colour painted over them, drawn over the face on its painted tiles (appended to out: by material, then colours)
void appendMaskLayers(const MeshDrawSource& src, const std::vector<Id>& faces, const std::unordered_map<Id, std::vector<std::array<Id, 3>>>& triIds,
                      const std::unordered_map<uint64_t, Vec3>& smoothN, std::vector<DrawBatch>& out) {
    const Mesh& m = *src.mesh;
    const std::vector<Material>& mats = *src.materials;
    auto material = [&](Id id) -> const Material* { return id >= 0 && id < (Id)mats.size() ? &mats[id] : nullptr; };
    auto colorOf = [&](Id mat) {
        const Material* mm = material(mat);
        if (!mm) return src.frontColor;
        Color c = mm->color;
        c.a = mm->opacity;
        return c;
    };
    std::map<std::pair<Id, int>, DrawBatch> maskGroups;   // (material, page): drawn in material id order
    std::map<int, DrawBatch> colourGroups;                // by page
    if (src.placeMask)
        for (Id f : faces) {
            const Face& F = m.faces[f];
            auto ti = triIds.find(f);
            if (ti == triIds.end()) continue;
            const auto& tris = ti->second;
            if (!F.mask || F.mask->tiles.empty() || F.hidden || tris.empty()) continue;
            const FaceMask& mk = *F.mask;
            auto normalAt = [&](Id vid) {   // (smooth across soft edges, as the face itself is drawn)
                auto it = smoothN.find(vertexFaceKey(vid, f));
                return it != smoothN.end() ? it->second : F.normal;
            };
            for (const MaskAtlas::Region& r : src.placeMask(f, mk)) {
                const float region[4] = {(float)r.base, (float)r.w, (float)r.h, 0};
                auto putLayer = [&](DrawBatch& b, const Material* ml, const Color& c, const float* sel, const float* below) {
                    for (const auto& T : tris)
                        for (int i = 0; i < 3; ++i) {
                            const Vec3 p = m.pos(T[i]);
                            DrawVertex v = vertexAt(p, normalAt(T[i]), projectedTexCoord(F, true, p, ml), projectedTexCoord(F, false, p, ml), c, c, 0, 0, 0,
                                                    0.5f, f, T[i]);
                            maskCornerTexel(mk, r, p, v.maskUv);
                            std::copy(sel, sel + 4, v.maskSel);
                            std::copy(below, below + 4, v.maskBelow);
                            std::copy(region, region + 4, v.maskRegion);
                            b.verts.push_back(v);
                        }
                };
                for (int k = 0; k < kMaskSlots; ++k) {
                    const Id L = mk.mats[k];
                    if (L < 0 || !r.has[k]) continue;
                    const Material* ml = material(L);
                    if (ml && ml->surfaceOnly) continue;   // (what its surface makes, never a colour over the face)
                    DrawBatch& e = maskGroups[{L, r.page}];
                    const bool tex = ml && ml->hasTexture(), adv = ml && ml->advanced();
                    e.matFront = e.matBack = (tex || adv) ? L : kNone;
                    e.texFront = e.texBack = tex;
                    e.advFront = e.advBack = adv;
                    e.paint = e.mask = true;
                    e.maskPage = r.page;
                    e.phase = 4;
                    float sel[4] = {0, 0, 0, 0}, below[4] = {0, 0, 0, 0};
                    sel[k] = 1;
                    for (int j = 0; j < kMaskSlots; ++j) below[j] = mk.mats[j] >= 0 && mk.mats[j] <= L ? 1.0f : 0.0f;
                    putLayer(e, ml, colorOf(L), sel, below);
                }
                if (r.colour) {
                    DrawBatch& e = colourGroups[r.page];
                    e.paint = e.mask = e.maskColour = true;
                    e.maskPage = r.page;
                    e.phase = 4;
                    const float sel[4] = {0, 0, 0, 0}, below[4] = {-1, 0, 0, 0};
                    putLayer(e, nullptr, Color(1, 1, 1, 1), sel, below);
                }
            }
        }
    for (auto& [k, en] : maskGroups)
        if (!en.verts.empty()) out.push_back(std::move(en));
    for (auto& [k, en] : colourGroups)
        if (!en.verts.empty()) out.push_back(std::move(en));
}

} // namespace

MeshDraw buildMeshDraw(const MeshDrawSource& src) {
    std::vector<Id> faces;
    for (Id f = 0; f < (Id)src.mesh->faces.size(); ++f)
        if (src.mesh->faces[f].alive) faces.push_back(f);
    return buildMeshDraw(src, faces, faces);
}

MeshDraw buildMeshDraw(const MeshDrawSource& src, const std::vector<Id>& faceList, const std::vector<Id>& aroundIn) {
    MeshDraw out;
    if (!src.mesh || !src.materials) return out;
    const Mesh& m = *src.mesh;
    const std::vector<Material>& mats = *src.materials;
    const bool heat = bool(src.heat);
    auto material = [&](Id id) -> const Material* { return id >= 0 && id < (Id)mats.size() ? &mats[id] : nullptr; };
    auto colorOf = [&](Id mat, bool front) {
        const Material* mm = material(mat);
        if (!mm) return front ? src.frontColor : src.backColor;
        Color c = mm->color;
        c.a = mm->opacity;
        return c;
    };
    std::vector<Id> faces;
    for (Id f : faceList)
        if (f >= 0 && f < (Id)m.faces.size() && m.faces[f].alive) faces.push_back(f);
    const std::vector<Id>& around = aroundIn.empty() ? faces : aroundIn;
    if (faces.empty()) return out;
    std::unordered_set<Id> mine(faces.begin(), faces.end());

    std::unordered_map<Id, std::vector<std::array<Id, 3>>> triIds;
    std::vector<std::vector<std::array<Id, 3>>> faceTriIds;   // (by face: what generateMeshSurface reads)
    for (Id f : faces) triIds[f] = faceTriangles(m, f);
    const std::unordered_map<uint64_t, Vec3> smoothN = smoothVertexNormals(m, faces, around);
    std::unordered_map<Id, PaintList> paintOf;
    for (Id f : faces)
        for (const auto& t : triIds[f])
            for (Id vid : t) {
                PaintList& P = paintOf[vid];
                P.clear();
                for (const PaintWeight& w : m.vertices[vid].paint) P.push_back({w.material, w.weight});
            }

    // what the materials' surfaces make (relief is cut across the faces' border: those sharing a corner come too)
    SurfaceOut surf;
    if (!heat && src.surfaces && materialsMakeSurface(mats)) {
        bool relief = false;
        for (const Material& mm : mats) relief = relief || mm.surface.hasRelief() || shaderDisplaceDetail(mm) > 0;
        std::vector<Id> given = faces;
        if (relief && around.size() > faces.size()) {
            std::unordered_set<Id> corner;
            for (Id f : faces)
                for (Id v : m.faces[f].outer) corner.insert(v);
            for (Id h : around) {
                if (mine.count(h) || h < 0 || h >= (Id)m.faces.size() || !m.faces[h].alive) continue;
                for (Id v : m.faces[h].outer)
                    if (corner.count(v)) {
                        given.push_back(h);
                        triIds[h] = faceTriangles(m, h);
                        break;
                    }
            }
        }
        faceTriIds.assign(m.faces.size(), {});
        for (Id f : given) faceTriIds[f] = triIds[f];
        generateMeshSurface(m, mats, given, faceTriIds, smoothN, src.heightOf ? src.heightOf : std::function<const HeightImage*(Id)>(), surf,
                            src.limits);
        faceTriIds.clear();
    }

    struct Corner {
        Vec3 p, rest, n;   // drawn here; its texture taken at rest (on the face, before its relief moved it)
        const PaintList* paint;
        Id vid;            // (kNone: made by the relief)
        float height;
        float pinned = 0;  // (a cut vertex a shader's displace() must leave: aSurf's seed)
    };
    std::map<std::tuple<int, int, int>, DrawBatch> groups;
    std::map<Id, DrawBatch> paintGroups;   // per painted material, drawn in id order
    std::map<Id, DrawBatch> shellGroups, thingGroups, cardGroups;   // the surfaces' layers, things and grass cards, per material
    std::vector<Corner> cs;
    for (Id f : faces) {
        const Face& F = m.faces[f];
        const auto& tris = triIds[f];
        if (F.hidden || tris.empty()) continue;
        const Material* mf = heat ? nullptr : material(F.front.material);
        const Material* mb = heat ? nullptr : material(F.back.material);
        const bool texF = mf && mf->hasTexture(), texB = mb && mb->hasTexture();
        const bool advF = mf && mf->advanced(), advB = mb && mb->advanced();
        Color cf = colorOf(F.front.material, true), cb = colorOf(F.back.material, false);
        if (heat) {
            Color h;
            if (src.heat(f, kNone, h)) cf = cb = h;
        }
        const bool transparent = !heat && (cf.a < 0.999f || cb.a < 0.999f || (mf && mf->blended()) || (mb && mb->blended()));
        if (!mb) cb.a = -1.0f;   // (nothing painted on the back: the face shader dots it)
        const bool keyF = texF || advF, keyB = texB || advB;
        DrawBatch& en = groups[std::make_tuple(keyF ? F.front.material : -1, keyB ? F.back.material : -1, transparent ? 1 : 0)];
        en.matFront = keyF ? F.front.material : kNone;
        en.matBack = keyB ? F.back.material : kNone;
        en.texFront = texF, en.texBack = texB;
        en.advFront = advF, en.advBack = advB;
        en.transparent = transparent;
        en.phase = transparent ? 5 : 0;
        en.cutout = (mf && mf->cutout) || (mb && mb->cutout);

        cs.clear();
        if (auto rit = surf.faceTris.find(f); rit != surf.faceTris.end()) {
            for (const auto& t : rit->second)
                for (uint32_t k : t) {
                    const SurfaceVertex& sv = surf.verts[k];
                    cs.push_back({sv.p, sv.rest, sv.n, &surf.paint[k], kNone, sv.height, sv.seed});
                }
        } else {
            for (const auto& t : tris)
                for (Id vid : t) {
                    Vec3 n = F.normal;
                    if (auto it = smoothN.find(vertexFaceKey(vid, f)); it != smoothN.end()) n = it->second;
                    cs.push_back({m.pos(vid), m.pos(vid), n, &paintOf[vid], vid, 0.5f});
                }
        }
        std::vector<float> ft;
        ft.reserve(cs.size() * 3);
        for (const Corner& c : cs) {
            const Vec2 uf = faceTexCoord(F, true, c.rest, mf), ub = faceTexCoord(F, false, c.rest, mb);
            if (heat) {
                Color h;
                if (src.heat(f, c.vid, h)) cf = cb = h;
            }
            en.verts.push_back(vertexAt(c.p, c.n, uf, ub, cf, cb, 0, 0, c.pinned, c.height, f, c.vid));
            ft.push_back((float)c.p.x), ft.push_back((float)c.p.y), ft.push_back((float)c.p.z);
        }
        out.faceTris.emplace_back(f, std::move(ft));

        // painted textures: one blended layer per material over this face (a surface-only material: what its
        // surface makes, never a colour over the face)
        std::vector<Id> layers;
        for (const Corner& c : cs)
            for (const auto& [pm, w] : *c.paint)
                if (std::find(layers.begin(), layers.end(), pm) == layers.end() && !(material(pm) && material(pm)->surfaceOnly)) layers.push_back(pm);
        for (Id L : layers) {
            const Material* ml = material(L);
            const bool tex = ml && ml->hasTexture();
            const Color c = colorOf(L, true);
            DrawBatch& pe = paintGroups[L];
            const bool adv = ml && ml->advanced();
            pe.matFront = pe.matBack = (tex || adv) ? L : kNone;
            pe.texFront = pe.texBack = tex;
            pe.advFront = pe.advBack = adv;
            pe.paint = true;
            pe.phase = 4;
            for (size_t t = 0; t + 2 < cs.size(); t += 3) {
                float a[3];
                for (int i = 0; i < 3; ++i) a[i] = paintAlpha(*cs[t + i].paint, L);
                if (a[0] <= 0 && a[1] <= 0 && a[2] <= 0) continue;
                for (int i = 0; i < 3; ++i) {
                    const Corner& k = cs[t + i];
                    const Vec2 uf = projectedTexCoord(F, true, k.rest, ml), ub = projectedTexCoord(F, false, k.rest, ml);
                    Color ca = c;
                    ca.a = c.a * a[i];
                    DrawVertex v = vertexAt(k.p, k.n, uf, ub, ca, ca, 0, 0, 0, k.height, f, k.vid);
                    v.cover = a[i];
                    pe.verts.push_back(v);
                }
            }
        }
    }

    // the surfaces' layers (alpha tested, over the ground) and things (solid)
    for (const SurfacePiece& pc : surf.pieces) {
        if (!mine.count(pc.face)) continue;   // (a neighbour's, given for its relief)
        const Face& F = m.faces[pc.face];
        const Material* mat = material(pc.material);
        const Color c = colorOf(pc.material, true);
        const bool layer = pc.kind == SurfacePiece::Layers;
        DrawBatch& e = (layer ? shellGroups : pc.cards ? cardGroups : thingGroups)[pc.material];
        e.matFront = e.matBack = pc.material;
        e.texFront = e.texBack = mat && mat->hasTexture();
        e.advFront = e.advBack = mat && mat->advanced();
        e.shell = layer || pc.cards;
        e.surfaceKind = layer ? 1 : pc.cards ? 2 : 3;
        e.oneSided = true;
        e.bothSides = pc.cards;
        e.phase = layer ? 3 : pc.cards ? 2 : 1;
        const Color tint(pc.tint.r, pc.tint.g, pc.tint.b);
        for (const SurfaceVertex& v : pc.tris) {
            const Vec2 uv = pc.painted ? projectedTexCoord(F, pc.front, v.rest, mat) : faceTexCoord(F, pc.front, v.rest, mat);
            Color ca = c;
            ca.a = c.a * v.cover;
            const Color shown = layer ? ca : Color(c.r * tint.r, c.g * tint.g, c.b * tint.b, c.a);
            DrawVertex dv = vertexAt(v.p, v.n, uv, uv, shown, layer ? ca : tint, v.layer, v.part, v.seed, v.height, pc.face, kNone);
            dv.cover = layer ? v.cover : 1;
            e.verts.push_back(dv);
        }
    }

    // opaque first (with the things on the surfaces), the surfaces' layers, painted layers over them, transparent
    // last; then the masks' layers
    auto push = [&](DrawBatch& b) {
        if (!b.verts.empty()) out.batches.push_back(std::move(b));
    };
    for (auto& [k, en] : groups)
        if (!en.transparent) push(en);
    for (auto& [k, en] : thingGroups) push(en);
    for (auto& [k, en] : cardGroups) push(en);
    for (auto& [k, en] : shellGroups) push(en);
    for (auto& [k, en] : paintGroups) push(en);
    for (auto& [k, en] : groups)
        if (en.transparent) push(en);
    if (!heat) appendMaskLayers(src, faces, triIds, smoothN, out.batches);
    return out;
}

MeshDraw buildMaskDraw(const MeshDrawSource& src, const std::vector<Id>& faceList, const std::vector<Id>& aroundIn) {
    MeshDraw out;
    if (!src.mesh || !src.materials || src.heat || !src.placeMask) return out;
    const Mesh& m = *src.mesh;
    // (only the faces with paint: their triangles, and their corners' normals as the faces have them)
    std::vector<Id> faces;
    for (Id f : faceList)
        if (f >= 0 && f < (Id)m.faces.size() && m.faces[f].alive && m.faces[f].mask && !m.faces[f].mask->tiles.empty()) faces.push_back(f);
    if (faces.empty()) return out;
    std::unordered_map<Id, std::vector<std::array<Id, 3>>> triIds;
    for (Id f : faces) triIds[f] = faceTriangles(m, f);
    const std::unordered_map<uint64_t, Vec3> smoothN = smoothVertexNormals(m, faces, aroundIn.empty() ? faces : aroundIn);
    appendMaskLayers(src, faces, triIds, smoothN, out.batches);
    return out;
}

} // namespace animus
