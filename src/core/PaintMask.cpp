// SPDX-License-Identifier: AGPL-3.0-or-later
#include "PaintMask.h"

#include "Mesh.h"
#include "Terrain.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace animus {

namespace {

uint64_t nextTileRevision() {
    static std::atomic<uint64_t> counter{0};
    return ++counter;
}

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

uint8_t toByte(double x) { return (uint8_t)std::clamp(std::lround(x), 0L, 255L); }

} // namespace

bool MaskTile::empty() const {
    for (size_t i = 0; i < cover.size(); ++i)
        if (cover[i] || (i % 4 == 3 && color[i])) return false;
    return true;
}

void FaceMask::transform(const Mat4& xf) {
    origin = xf.transformPoint(origin);
    u = transformCovector(xf, u);
    v = transformCovector(xf, v);
}

bool paintFaceMask(Mesh& m, Id f, const MaskBrush& b, double density, MaskOwned& owned, Vec3& mn, Vec3& mx) {
    if (f < 0 || f >= (Id)m.faces.size()) return false;
    Face& F = m.faces[f];
    if (!F.alive || F.hidden || F.outer.size() < 3 || b.amount <= 0 || b.radius <= 0) return false;
    if (b.kind == MaskBrush::Erase && (!F.mask || F.mask->tiles.empty())) return false;
    if (b.kind == MaskBrush::Material && b.material < 0) return false;
    // (the brush is a sphere: it reaches the face's plane where it is nearer than its radius)
    const Vec3 corner0 = m.pos(F.outer[0]);
    if (std::fabs((b.center - corner0).dot(F.normal)) >= b.radius) return false;

    FaceMask mask;
    if (F.mask) {
        mask = *F.mask;
    } else {
        Vec3 u, v;
        planeBasis(F.normal, u, v);
        mask.origin = corner0;
        mask.u = u * density;
        mask.v = v * density;
    }
    // the texels to look at: those under the brush's disc on the face (and two round its outline, so it blends
    // smoothly up to its edges)
    const Vec2 cc = mask.texel(b.center);
    const double rr = b.radius * mask.density();
    double fx0 = 1e300, fy0 = 1e300, fx1 = -1e300, fy1 = -1e300;
    for (Id vid : F.outer) {
        const Vec2 t = mask.texel(m.pos(vid));
        fx0 = std::min(fx0, t.x), fy0 = std::min(fy0, t.y), fx1 = std::max(fx1, t.x), fy1 = std::max(fy1, t.y);
    }
    const int x0 = (int)std::floor(std::max(cc.x - rr, fx0 - 2)), x1 = (int)std::ceil(std::min(cc.x + rr, fx1 + 2));
    const int y0 = (int)std::floor(std::max(cc.y - rr, fy0 - 2)), y1 = (int)std::ceil(std::min(cc.y + rr, fy1 + 2));
    if (x0 > x1 || y0 > y1) return false;

    auto writable = [&](std::shared_ptr<const MaskTile>& sp) -> MaskTile* {
        if (!sp || !owned.ptrs.count(sp.get())) {
            auto t = sp ? std::make_shared<MaskTile>(*sp) : std::make_shared<MaskTile>();
            owned.ptrs.insert(t.get());
            owned.keep.push_back(t);
            sp = t;
        }
        return const_cast<MaskTile*>(sp.get());
    };
    std::set<MaskTile*> touched;

    // the material's slot: its own, a free one, else the one that shows least (wiped for it)
    int k = -1;
    if (b.kind == MaskBrush::Material) {
        for (int i = 0; i < kMaskSlots && k < 0; ++i)
            if (mask.mats[i] == b.material) k = i;
        for (int i = 0; i < kMaskSlots && k < 0; ++i)
            if (mask.mats[i] < 0) k = i;
        if (k < 0) {
            double least = 1e300;
            for (int i = 0; i < kMaskSlots; ++i) {
                double sum = 0;
                for (const auto& [key, t] : mask.tiles)
                    for (size_t j = i; j < t->cover.size(); j += 4) sum += t->cover[j];
                if (sum < least) least = sum, k = i;
            }
            for (auto& [key, t] : mask.tiles) {
                MaskTile* w = writable(t);
                for (size_t j = k; j < w->cover.size(); j += 4) w->cover[j] = 0;
                touched.insert(w);
            }
        }
        mask.mats[k] = b.material;
    }

    bool any = false;
    MaskTileKey lastKey{INT32_MIN, INT32_MIN};
    MaskTile* tile = nullptr;
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            const Vec3 p = mask.point(x + 0.5, y + 0.5);
            const double w = terrainFalloff((p - b.center).length(), b.radius, b.hardness) * std::min(b.amount, 1.0);
            if (w <= 0) continue;
            const MaskTileKey key{floorDiv(x, kMaskTile), floorDiv(y, kMaskTile)};
            if (key != lastKey) {
                lastKey = key;
                tile = nullptr;
                auto it = mask.tiles.find(key);
                if (it == mask.tiles.end() && b.kind == MaskBrush::Erase) continue;   // (nothing there to wipe)
                tile = writable(mask.tiles[key]);
                touched.insert(tile);
            }
            if (!tile) continue;
            const size_t i = (size_t(y - key.second * kMaskTile) * kMaskTile + size_t(x - key.first * kMaskTile)) * 4;
            uint8_t* c = &tile->cover[i];
            uint8_t* col = &tile->color[i];
            switch (b.kind) {
            case MaskBrush::Material: {
                // (what it paints over fades: the other materials, and the colour over them)
                double ch[4];
                for (int j = 0; j < 4; ++j) ch[j] = c[j] * (1 - w);
                ch[k] += 255 * w;
                double sum = ch[0] + ch[1] + ch[2] + ch[3];
                if (sum > 255) for (double& x : ch) x *= 255 / sum;
                for (int j = 0; j < 4; ++j) c[j] = toByte(ch[j]);
                col[3] = toByte(col[3] * (1 - w));
                break;
            }
            case MaskBrush::Colour: {
                const double a0 = col[3] / 255.0, a = w + a0 * (1 - w);
                for (int j = 0; j < 3; ++j) col[j] = toByte(a > 0 ? (b.color[j] * 255 * w + col[j] * a0 * (1 - w)) / a : 0);
                col[3] = toByte(a * 255);
                break;
            }
            case MaskBrush::Erase:
                for (int j = 0; j < 4; ++j) c[j] = toByte(c[j] * (1 - w));
                col[3] = toByte(col[3] * (1 - w));
                break;
            }
            any = true;
        }
    if (!any && touched.empty()) return false;
    for (MaskTile* t : touched) t->revision = nextTileRevision();
    if (b.kind == MaskBrush::Erase)   // (tiles wiped clean go)
        for (auto it = mask.tiles.begin(); it != mask.tiles.end();)
            it = it->second->empty() ? mask.tiles.erase(it) : std::next(it);
    F.mask = mask.tiles.empty() ? nullptr : std::make_shared<const FaceMask>(std::move(mask));
    // (the face's corners: the renderer rebuilds what holds them)
    for (Id vid : F.outer) {
        const Vec3& p = m.pos(vid);
        mn = Vec3(std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z));
        mx = Vec3(std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z));
    }
    return true;
}

void maskTileWithBorder(const FaceMask& mask, const MaskTileKey& key, bool cover, uint8_t* out) {
    constexpr int S = kMaskTile + 2;
    std::memset(out, 0, size_t(S) * S * 4);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            auto it = mask.tiles.find({key.first + dx, key.second + dy});
            if (it == mask.tiles.end()) continue;
            const uint8_t* src = cover ? it->second->cover.data() : it->second->color.data();
            // the texels of that tile that fall in the picture (the whole tile, or its edge next to this one)
            for (int y = 0; y < kMaskTile; ++y) {
                const int oy = y + dy * kMaskTile + 1;
                if (oy < 0 || oy >= S) continue;
                for (int x = 0; x < kMaskTile; ++x) {
                    const int ox = x + dx * kMaskTile + 1;
                    if (ox < 0 || ox >= S) continue;
                    std::memcpy(out + (size_t(oy) * S + ox) * 4, src + (size_t(y) * kMaskTile + x) * 4, 4);
                }
            }
        }
}

std::vector<MaskAtlas::Region> MaskAtlas::add(const FaceMask& mask) {
    constexpr int perPage = kMaskPageCells * kMaskPageCells;
    std::map<int, Region> pages;
    std::vector<std::pair<MaskTileKey, int>> placed;   // (tile, cell)
    std::vector<uint8_t> px(size_t(kMaskCell) * kMaskCell * 4);
    for (const auto& [key, tile] : mask.tiles) {
        const int cell = cells++;
        const int page = cell / perPage, at = cell % perPage;
        while ((int)cover.size() <= page) {
            cover.emplace_back(size_t(kMaskPageSize) * kMaskPageSize * 4, 0);
            color.emplace_back(size_t(kMaskPageSize) * kMaskPageSize * 4, 0);
        }
        for (const bool c : {true, false}) {
            maskTileWithBorder(mask, key, c, px.data());
            std::vector<uint8_t>& pg = c ? cover[page] : color[page];
            const int ox = (at % kMaskPageCells) * kMaskCell, oy = (at / kMaskPageCells) * kMaskCell;
            for (int y = 0; y < kMaskCell; ++y)
                std::memcpy(pg.data() + (size_t(oy + y) * kMaskPageSize + ox) * 4, px.data() + size_t(y) * kMaskCell * 4, size_t(kMaskCell) * 4);
        }
        Region& r = pages.try_emplace(page).first->second;
        if (r.w == 0) r.page = page, r.x0 = key.first, r.y0 = key.second, r.w = r.h = 1;
        const int x1 = std::max(r.x0 + r.w - 1, key.first), y1 = std::max(r.y0 + r.h - 1, key.second);
        r.x0 = std::min(r.x0, key.first), r.y0 = std::min(r.y0, key.second);
        r.w = x1 - r.x0 + 1, r.h = y1 - r.y0 + 1;
        for (size_t i = 0; i < tile->cover.size(); i += 4) {
            for (int k = 0; k < kMaskSlots; ++k) r.has[k] = r.has[k] || tile->cover[i + size_t(k)];
            r.colour = r.colour || tile->color[i + 3];
        }
        placed.push_back({key, cell});
    }
    std::vector<Region> out;
    for (auto& [page, r] : pages) {
        r.base = used;
        used += r.w * r.h;
        const size_t rows = (size_t(used) + kMaskIndexWidth - 1) / kMaskIndexWidth;
        index.resize(rows * kMaskIndexWidth * 4, 0);
        for (const auto& [key, cell] : placed) {
            if (cell / perPage != page) continue;
            const int at = cell % perPage;
            uint8_t* e = index.data() + (size_t(r.base) + size_t(key.second - r.y0) * size_t(r.w) + size_t(key.first - r.x0)) * 4;
            e[0] = uint8_t(at % kMaskPageCells), e[1] = uint8_t(at / kMaskPageCells), e[3] = 255;
        }
        out.push_back(r);
    }
    return out;
}

} // namespace animus
