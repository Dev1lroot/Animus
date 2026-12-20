// SPDX-License-Identifier: AGPL-3.0-or-later
#include "PaintMask.h"

#include "Mesh.h"
#include "Terrain.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <tuple>

namespace animus {

namespace {

uint64_t nextTileRevision() {
    static std::atomic<uint64_t> counter{0};
    return ++counter;
}

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

uint8_t toByte(double x) { return (uint8_t)std::clamp(std::lround(x), 0L, 255L); }

// How far round a face its mask reaches, in texels: the texels a face shows blend into their neighbours (drawn
// smoothly), so a tile this near its outline is still needed.
constexpr double kFaceMargin = 2;

// Whether the box [x0, x1] x [y0, y1] meets the polygon `poly` (in order, either way round).
bool boxMeetsPolygon(double x0, double y0, double x1, double y1, const std::vector<Vec2>& poly) {
    const size_t n = poly.size();
    if (n == 0) return false;
    double px0 = 1e300, py0 = 1e300, px1 = -1e300, py1 = -1e300;
    for (const Vec2& p : poly) {
        if (p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1) return true;   // (a corner in the box)
        px0 = std::min(px0, p.x), py0 = std::min(py0, p.y), px1 = std::max(px1, p.x), py1 = std::max(py1, p.y);
    }
    if (px1 < x0 || px0 > x1 || py1 < y0 || py0 > y1) return false;
    // the box's centre inside the polygon (the box may lie wholly in it)
    const Vec2 c{(x0 + x1) / 2, (y0 + y1) / 2};
    bool in = false;
    for (size_t i = 0, j = n - 1; i < n; j = i++)
        if ((poly[i].y > c.y) != (poly[j].y > c.y) && c.x < (poly[j].x - poly[i].x) * (c.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x)
            in = !in;
    if (in) return true;
    // an edge of the polygon across the box (clipped to it, Liang-Barsky)
    for (size_t i = 0; i < n; ++i) {
        const Vec2 a = poly[i], d = poly[(i + 1) % n] - a;
        double t0 = 0, t1 = 1;
        auto clip = [&](double p, double q) {
            if (std::fabs(p) < 1e-300) return q >= 0;
            const double r = q / p;
            if (p < 0) t0 = std::max(t0, r);
            else t1 = std::min(t1, r);
            return t0 <= t1;
        };
        if (clip(-d.x, a.x - x0) && clip(d.x, x1 - a.x) && clip(-d.y, a.y - y0) && clip(d.y, y1 - a.y)) return true;
    }
    return false;
}

// Whether tile `key` of a mask is near enough to the face (its outline in texels) to be needed: a point of the face
// is drawn from the texels round it (blended), so from those up to a texel past its edge, never further (a face
// whose edge only touches a tile does not need it).
constexpr double kSampleMargin = 1 - 1e-6;
bool tileNeeded(const MaskTileKey& key, const std::vector<Vec2>& poly) {
    const double x0 = double(key.first) * kMaskTile, y0 = double(key.second) * kMaskTile;
    return boxMeetsPolygon(x0 - kSampleMargin, y0 - kSampleMargin, x0 + kMaskTile + kSampleMargin, y0 + kMaskTile + kSampleMargin, poly);
}

std::vector<Vec2> texelOutline(const FaceMask& mask, const std::vector<Vec3>& corners) {
    std::vector<Vec2> poly;
    poly.reserve(corners.size());
    for (const Vec3& p : corners) poly.push_back(mask.texel(p));
    return poly;
}

// The texels (dx, dy) whole that move a mask's origin so the face's box (and its margin) starts at a tile's corner.
void alignShift(const std::vector<Vec2>& poly, int& dx, int& dy) {
    double x0 = 1e300, y0 = 1e300;
    for (const Vec2& p : poly) x0 = std::min(x0, p.x), y0 = std::min(y0, p.y);
    // (a hair over: a mask laid out so already gives (0, 0) again, not a texel off by rounding)
    dx = (int)std::floor(x0 - kFaceMargin + 1e-6), dy = (int)std::floor(y0 - kFaceMargin + 1e-6);
}

// The origin that takes (dx, dy) texels off where every point is on the mask.
Vec3 shiftedOrigin(const FaceMask& m, int dx, int dy) { return m.point(dx, dy); }

} // namespace

void MaskTile::coverRGBA(size_t texel, size_t n, uint8_t* out) const {
    std::memset(out, 0, n * 4);
    for (int k = 0; k < kMaskSlots; ++k) {
        if (planes[k].empty()) continue;
        const uint8_t* s = planes[k].data() + texel;
        for (size_t i = 0; i < n; ++i) out[i * 4 + size_t(k)] = s[i];
    }
}

void MaskTile::setCoverRGBA(size_t texel, size_t n, const uint8_t* in) {
    for (int k = 0; k < kMaskSlots; ++k) {
        bool any = !planes[k].empty();
        for (size_t i = 0; i < n && !any; ++i) any = in[i * 4 + size_t(k)] != 0;
        if (!any) continue;
        uint8_t* d = slotWritable(k) + texel;
        for (size_t i = 0; i < n; ++i) d[i] = in[i * 4 + size_t(k)];
    }
}

size_t MaskTile::bytes() const {
    size_t b = color.size();
    for (const auto& s : planes) b += s.size();
    return b;
}

void MaskTile::summarize() {
    uint8_t h = 0;
    for (int k = 0; k < kMaskSlots; ++k) {
        if (planes[k].empty()) continue;
        if (std::any_of(planes[k].begin(), planes[k].end(), [](uint8_t c) { return c != 0; })) h |= uint8_t(1u << k);
        else std::vector<uint8_t>().swap(planes[k]);
    }
    if (!color.empty()) {
        for (size_t i = 3; i < color.size(); i += 4)
            if (color[i]) {
                h |= kMaskHasColour;
                break;
            }
        if (!(h & kMaskHasColour)) std::vector<uint8_t>().swap(color);
    }
    has = h;
}

bool MaskTile::empty() const {
    for (const auto& sl : planes)
        for (uint8_t c : sl)
            if (c) return false;
    for (size_t i = 3; i < color.size(); i += 4)
        if (color[i]) return false;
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

    std::vector<Vec3> corners;
    corners.reserve(F.outer.size());
    for (Id vid : F.outer) corners.push_back(m.pos(vid));
    FaceMask mask;
    if (F.mask) {
        mask = *F.mask;
    } else {
        // across along the face's longest side (a triangle's box is then as small as it can be), from the corner of
        // its box, so it takes as few tiles as it can
        Vec3 u, v;
        double longest = 0;
        for (size_t i = 0; i < corners.size(); ++i) {
            Vec3 d = corners[(i + 1) % corners.size()] - corners[i];
            d = d - F.normal * d.dot(F.normal);
            if (d.length2() > longest) longest = d.length2(), u = d;
        }
        if (longest < 1e-18) planeBasis(F.normal, u, v);
        else u = u.normalized(), v = F.normal.cross(u).normalized();
        mask.origin = corner0;
        mask.u = u * density;
        mask.v = v * density;
        int dx, dy;
        alignShift(texelOutline(mask, corners), dx, dy);
        mask.origin = shiftedOrigin(mask, dx, dy);
    }
    // where the face is on its mask: tiles are made only near it
    const std::vector<Vec2> outline = texelOutline(mask, corners);
    // the texels to look at: those under the brush's disc on the face (and two round its outline, so it blends
    // smoothly up to its edges)
    const Vec2 cc = mask.texel(b.center);
    const double rr = b.radius * mask.density();
    double fx0 = 1e300, fy0 = 1e300, fx1 = -1e300, fy1 = -1e300;
    for (const Vec2& t : outline) fx0 = std::min(fx0, t.x), fy0 = std::min(fy0, t.y), fx1 = std::max(fx1, t.x), fy1 = std::max(fy1, t.y);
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
                    for (uint8_t c : t->planes[i]) sum += c;
                if (sum < least) least = sum, k = i;
            }
            for (auto& [key, t] : mask.tiles) {
                if (t->planes[k].empty()) continue;
                MaskTile* w = writable(t);
                std::vector<uint8_t>().swap(w->planes[k]);
                touched.insert(w);
            }
        }
        mask.mats[k] = b.material;
    }

    bool any = false;
    MaskTileKey lastKey{INT32_MIN, INT32_MIN};
    MaskTile* tile = nullptr;
    // (a texel's centre: corner + across * x + down * y, its offset from the brush's centre likewise)
    const Vec3 c0 = mask.point(0.5, 0.5) - b.center, across = mask.point(1.5, 0.5) - mask.point(0.5, 0.5),
               down = mask.point(0.5, 1.5) - mask.point(0.5, 0.5);
    const double r2 = b.radius * b.radius, amount = std::min(b.amount, 1.0);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            const Vec3 d = c0 + across * double(x) + down * double(y);
            const double d2 = d.length2();
            if (d2 >= r2) continue;   // (outside the brush)
            const double w = terrainFalloff(std::sqrt(d2), b.radius, b.hardness) * amount;
            if (w <= 0) continue;
            const MaskTileKey key{floorDiv(x, kMaskTile), floorDiv(y, kMaskTile)};
            if (key != lastKey) {
                lastKey = key;
                tile = nullptr;
                auto it = mask.tiles.find(key);
                // (nothing there to wipe; nor a tile made where the face is not)
                if (it == mask.tiles.end() && (b.kind == MaskBrush::Erase || !tileNeeded(key, outline))) continue;
                tile = writable(mask.tiles[key]);
                touched.insert(tile);
            }
            if (!tile) continue;
            const size_t texel = size_t(y - key.second * kMaskTile) * kMaskTile + size_t(x - key.first * kMaskTile), i = texel * 4;
            // (the slots there; the material painted gets its own)
            uint8_t* c[4];
            for (int j = 0; j < 4; ++j)
                c[j] = b.kind == MaskBrush::Material && j == k ? tile->slotWritable(j) + texel : tile->planes[j].empty() ? nullptr : tile->planes[j].data() + texel;
            // (the colour plane: made only for a colour; materials and wiping fade one that is there)
            uint8_t* col = b.kind == MaskBrush::Colour ? tile->colorWritable() + i : tile->hasColour() ? tile->color.data() + i : nullptr;
            switch (b.kind) {
            case MaskBrush::Material: {
                // (what it paints over fades: the other materials, and the colour over them)
                double ch[4];
                for (int j = 0; j < 4; ++j) ch[j] = c[j] ? *c[j] * (1 - w) : 0;
                ch[k] += 255 * w;
                double sum = ch[0] + ch[1] + ch[2] + ch[3];
                if (sum > 255) for (double& x : ch) x *= 255 / sum;
                for (int j = 0; j < 4; ++j)
                    if (c[j]) *c[j] = toByte(ch[j]);
                if (col) col[3] = toByte(col[3] * (1 - w));
                break;
            }
            case MaskBrush::Colour: {
                const double a0 = col[3] / 255.0, a = w + a0 * (1 - w);
                for (int j = 0; j < 3; ++j) col[j] = toByte(a > 0 ? (b.color[j] * 255 * w + col[j] * a0 * (1 - w)) / a : 0);
                col[3] = toByte(a * 255);
                break;
            }
            case MaskBrush::Erase:
                for (int j = 0; j < 4; ++j)
                    if (c[j]) *c[j] = toByte(*c[j] * (1 - w));
                if (col) col[3] = toByte(col[3] * (1 - w));
                break;
            }
            any = true;
        }
    if (!any && touched.empty()) return false;
    for (MaskTile* t : touched) {
        t->revision = nextTileRevision();
        t->summarize();
    }
    if (b.kind == MaskBrush::Erase)   // (tiles wiped clean go)
        for (auto it = mask.tiles.begin(); it != mask.tiles.end();)
            it = it->second->has == 0 && touched.count(const_cast<MaskTile*>(it->second.get())) ? mask.tiles.erase(it) : std::next(it);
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
            const MaskTile& t = *it->second;
            const uint8_t* src = cover ? nullptr : t.colorData();
            if (!cover && !src) continue;   // (no colour on it: transparent)
            // the texels of that tile that fall in the picture (the whole tile, or its edge next to this one), a run
            // of a row at a time
            const int x0 = std::max(0, -1 - dx * kMaskTile), x1 = std::min(kMaskTile, S - 1 - dx * kMaskTile);
            if (x0 >= x1) continue;
            for (int y = 0; y < kMaskTile; ++y) {
                const int oy = y + dy * kMaskTile + 1;
                if (oy < 0 || oy >= S) continue;
                uint8_t* o = out + (size_t(oy) * S + size_t(x0 + dx * kMaskTile + 1)) * 4;
                const size_t from = size_t(y) * kMaskTile + size_t(x0), n = size_t(x1 - x0);
                if (cover) t.coverRGBA(from, n, o);
                else std::memcpy(o, src + from * 4, n * 4);
            }
        }
}

int maskOneSlot(const FaceMask& mask) {
    uint8_t slots = 0;
    for (const auto& [key, t] : mask.tiles) slots |= t->has & 0xF;
    if (slots == 0) return 0;
    if (slots & (slots - 1)) return -1;
    int k = 0;
    while (!(slots >> k & 1)) ++k;
    return k;
}

void maskCell(const FaceMask& mask, const MaskTileKey& key, bool colour, int slot, uint8_t* out) {
    if (colour || slot < 0) return maskTileWithBorder(mask, key, !colour, out);
    std::vector<uint8_t> rgba(size_t(kMaskCell) * kMaskCell * 4);
    maskTileWithBorder(mask, key, true, rgba.data());
    for (size_t i = 0; i < size_t(kMaskCell) * kMaskCell; ++i) out[i] = rgba[i * 4 + size_t(slot)];
}

std::vector<MaskAtlas::Region> MaskAtlas::add(const FaceMask& mask) {
    constexpr int perPage = kMaskPageCells * kMaskPageCells;
    const int slot = maskOneSlot(mask);
    const int kind = slot >= 0 ? 1 : 0;
    const size_t texelBytes = kind ? 1 : 4;
    std::map<int, Region> regions;
    std::vector<std::tuple<MaskTileKey, int, int>> placed;   // (tile, page, cell on it)
    std::vector<uint8_t> px(size_t(kMaskCell) * kMaskCell * 4);
    auto blit = [&](std::vector<uint8_t>& pg, int at, size_t bytes) {
        const int ox = (at % kMaskPageCells) * kMaskCell, oy = (at / kMaskPageCells) * kMaskCell;
        for (int y = 0; y < kMaskCell; ++y)
            std::memcpy(pg.data() + (size_t(oy + y) * kMaskPageSize + size_t(ox)) * bytes, px.data() + size_t(y) * kMaskCell * bytes,
                        size_t(kMaskCell) * bytes);
    };
    for (const auto& [key, tile] : mask.tiles) {
        if (filling[kind] < 0 || filled[kind] == perPage) {   // (a new page of its kind)
            filling[kind] = (int)pages.size(), filled[kind] = 0;
            Page pg;
            pg.one = kind == 1;
            pg.cover.assign(size_t(kMaskPageSize) * kMaskPageSize * texelBytes, 0);
            pages.push_back(std::move(pg));
        }
        const int page = filling[kind], at = filled[kind]++;
        Page& pg = pages[size_t(page)];
        maskCell(mask, key, false, slot, px.data());
        blit(pg.cover, at, texelBytes);
        // (its colour, where it or a neighbour has some: the page's colour made the first time)
        bool colour = false;
        for (int dy = -1; dy <= 1 && !colour; ++dy)
            for (int dx = -1; dx <= 1 && !colour; ++dx) {
                auto t = mask.tiles.find({key.first + dx, key.second + dy});
                colour = t != mask.tiles.end() && (t->second->has & kMaskHasColour);
            }
        if (colour) {
            if (pg.color.empty()) pg.color.assign(size_t(kMaskPageSize) * kMaskPageSize * 4, 0);
            maskCell(mask, key, true, -1, px.data());
            blit(pg.color, at, 4);
        }
        Region& r = regions.try_emplace(page).first->second;
        if (r.w == 0) r.page = page, r.x0 = key.first, r.y0 = key.second, r.w = r.h = 1, r.one = kind == 1;
        const int x1 = std::max(r.x0 + r.w - 1, key.first), y1 = std::max(r.y0 + r.h - 1, key.second);
        r.x0 = std::min(r.x0, key.first), r.y0 = std::min(r.y0, key.second);
        r.w = x1 - r.x0 + 1, r.h = y1 - r.y0 + 1;
        for (int k = 0; k < kMaskSlots; ++k) r.has[k] = r.has[k] || (tile->has >> k & 1);
        r.colour = r.colour || (tile->has & kMaskHasColour);
        placed.push_back({key, page, at});
    }
    std::vector<Region> out;
    for (auto& [page, r] : regions) {
        r.base = used;
        used += r.w * r.h;
        const size_t rows = (size_t(used) + kMaskIndexWidth - 1) / kMaskIndexWidth;
        index.resize(rows * kMaskIndexWidth * 4, 0);
        for (const auto& [key, pg, at] : placed) {
            if (pg != page) continue;
            uint8_t* e = index.data() + (size_t(r.base) + size_t(key.second - r.y0) * size_t(r.w) + size_t(key.first - r.x0)) * 4;
            e[0] = uint8_t(at % kMaskPageCells), e[1] = uint8_t(at / kMaskPageCells), e[3] = 255;
        }
        out.push_back(r);
    }
    return out;
}

std::vector<uint8_t> maskPicture(const FaceMask& mask, size_t p, int& w, int& h) {
    const int n = maskPictureTiles(mask.tiles.size(), p);
    maskPictureSize(n, w, h);
    std::vector<uint8_t> img(size_t(w) * size_t(h) * 4, 0);
    if (n == 0) return img;
    auto it = mask.tiles.begin();
    std::advance(it, p * kMaskPictureTiles);
    for (int i = 0; i < n; ++i, ++it) {
        const MaskTile& t = *it->second;
        const int x = (i % kMaskPictureAcross) * kMaskTile, y = (i / kMaskPictureAcross) * 2 * kMaskTile;
        for (int r = 0; r < kMaskTile; ++r) {
            t.coverRGBA(size_t(r) * kMaskTile, kMaskTile, img.data() + (size_t(y + r) * size_t(w) + size_t(x)) * 4);
            if (t.hasColour())
                std::memcpy(img.data() + (size_t(y + kMaskTile + r) * size_t(w) + size_t(x)) * 4, t.color.data() + size_t(r) * kMaskTile * 4, kMaskTile * 4);
        }
    }
    return img;
}

std::shared_ptr<FaceMask> maskFromFrame(const Vec3& origin, const Vec3& u, const Vec3& v, const std::array<int, kMaskSlots>& mats, int materials) {
    const double du = u.length(), dv = v.length();
    if (!(du > 1e-3 && du < 1e5 && dv > 1e-3 && dv < 1e5) || !std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z) ||
        origin.length() > 1e9)
        return nullptr;
    auto mk = std::make_shared<FaceMask>();
    mk->origin = origin, mk->u = u, mk->v = v;
    for (int k = 0; k < kMaskSlots; ++k) mk->mats[k] = mats[k] >= 0 && mats[k] < materials ? mats[k] : -1;
    return mk;
}

bool readMaskPicture(FaceMask& mask, const std::vector<MaskTileKey>& keys, size_t p, const uint8_t* rgba, int w, int h, size_t rowBytes) {
    const int n = maskPictureTiles(keys.size(), p);
    int ww, hh;
    maskPictureSize(n, ww, hh);
    if (n == 0 || !rgba || w != ww || h != hh || rowBytes < size_t(w) * 4) return false;
    for (int i = 0; i < n; ++i) {
        const MaskTileKey& key = keys[p * kMaskPictureTiles + size_t(i)];
        if (key == kNoMaskKey) continue;
        const int x = (i % kMaskPictureAcross) * kMaskTile, y = (i / kMaskPictureAcross) * 2 * kMaskTile;
        auto row = [&](int r) { return rgba + size_t(r) * rowBytes + size_t(x) * 4; };
        auto t = std::make_shared<MaskTile>();
        bool colour = false;   // (a colour plane only for a tile with some colour on it)
        for (int r = 0; r < kMaskTile && !colour; ++r) {
            const uint8_t* col = row(y + kMaskTile + r);
            for (int c = 0; c < kMaskTile && !colour; ++c) colour = col[c * 4 + 3] != 0;
        }
        for (int r = 0; r < kMaskTile; ++r) {
            t->setCoverRGBA(size_t(r) * kMaskTile, kMaskTile, row(y + r));
            if (colour) std::memcpy(t->colorWritable() + size_t(r) * kMaskTile * 4, row(y + kMaskTile + r), kMaskTile * 4);
        }
        t->summarize();
        if (t->has == 0) continue;
        t->revision = nextTileRevision();
        mask.tiles[key] = std::move(t);
    }
    return true;
}

bool MaskBudget::take(size_t bytes) {
    size_t now = left.load();
    while (now >= bytes)
        if (left.compare_exchange_weak(now, now - bytes)) return true;
    over = true;
    return false;
}

std::shared_ptr<const FaceMask> finishedMask(const std::shared_ptr<FaceMask>& mask, const std::vector<Vec3>& corners, MaskBudget& budget) {
    if (!mask || mask->tiles.empty()) return nullptr;
    std::shared_ptr<const FaceMask> out = mask;
    if (!corners.empty()) out = compactedMask(*mask, corners);
    if (!out) return nullptr;
    size_t bytes = 0;
    for (const auto& [key, t] : out->tiles) bytes += t->bytes();
    return budget.take(bytes) ? out : nullptr;
}

std::shared_ptr<const FaceMask> compactedMask(const FaceMask& mask, const std::vector<Vec3>& corners) {
    if (corners.size() < 3) return nullptr;
    const std::vector<Vec2> outline = texelOutline(mask, corners);
    int dx, dy;
    alignShift(outline, dx, dy);
    auto out = std::make_shared<FaceMask>(mask);
    out->tiles.clear();
    out->origin = shiftedOrigin(mask, dx, dy);
    if (floorDiv(dx, kMaskTile) * kMaskTile == dx && floorDiv(dy, kMaskTile) * kMaskTile == dy) {
        // (moved by whole tiles: the same tiles, under other keys)
        for (const auto& [key, t] : mask.tiles) {
            if (!tileNeeded(key, outline) || t->has == 0) continue;
            if (t->hasColour() && !(t->has & kMaskHasColour)) {   // (a transparent colour plane: dropped)
                auto c = std::make_shared<MaskTile>(*t);
                c->summarize();
                out->tiles[{key.first - dx / kMaskTile, key.second - dy / kMaskTile}] = std::move(c);
            } else {
                out->tiles[{key.first - dx / kMaskTile, key.second - dy / kMaskTile}] = t;
            }
        }
    } else {
        // the texels of the tiles it needs, moved (dx, dy) on new tiles: each old row lands on at most two of them
        std::map<MaskTileKey, std::shared_ptr<MaskTile>> made;
        auto at = [&](int x, int y) -> MaskTile& {
            const MaskTileKey k{floorDiv(x, kMaskTile), floorDiv(y, kMaskTile)};
            auto& t = made[k];
            if (!t) t = std::make_shared<MaskTile>();
            return *t;
        };
        for (const auto& [key, t] : mask.tiles) {
            if (!tileNeeded(key, outline) || t->has == 0) continue;
            const uint8_t* col = (t->has & kMaskHasColour) ? t->colorData() : nullptr;
            const uint8_t* slot[kMaskSlots];
            for (int k = 0; k < kMaskSlots; ++k) slot[k] = (t->has >> k & 1) ? t->planes[k].data() : nullptr;
            for (int r = 0; r < kMaskTile; ++r) {
                const int y = key.second * kMaskTile + r - dy;
                int x = key.first * kMaskTile - dx, done = 0;
                while (done < kMaskTile) {
                    MaskTile& d = at(x, y);
                    const int lx = x - floorDiv(x, kMaskTile) * kMaskTile, ly = y - floorDiv(y, kMaskTile) * kMaskTile;
                    const int n = std::min(kMaskTile - done, kMaskTile - lx);
                    const size_t to = size_t(ly) * kMaskTile + size_t(lx), from = size_t(r) * kMaskTile + size_t(done);
                    for (int k = 0; k < kMaskSlots; ++k)
                        if (slot[k]) std::memcpy(d.slotWritable(k) + to, slot[k] + from, size_t(n));
                    if (col) std::memcpy(d.colorWritable() + to * 4, col + from * 4, size_t(n) * 4);
                    done += n, x += n;
                }
            }
        }
        const std::vector<Vec2> moved = texelOutline(*out, corners);
        for (auto& [key, t] : made) {
            if (!tileNeeded(key, moved)) continue;
            t->summarize();
            if (t->has == 0) continue;
            t->revision = nextTileRevision();
            out->tiles[key] = std::move(t);
        }
    }
    return out->tiles.empty() ? nullptr : out;
}

std::pair<size_t, size_t> compactMasks(Mesh& m) {
    size_t before = 0, after = 0;
    std::vector<Vec3> corners;
    for (Face& F : m.faces) {
        if (!F.alive || !F.mask) continue;
        before += F.mask->tiles.size();
        corners.clear();
        for (Id vid : F.outer) corners.push_back(m.pos(vid));
        F.mask = compactedMask(*F.mask, corners);
        after += F.mask ? F.mask->tiles.size() : 0;
    }
    return {before, after};
}

} // namespace animus
