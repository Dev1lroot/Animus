// SPDX-License-Identifier: AGPL-3.0-or-later
// render/Gpu.h on OpenGL 3.3 core, where Vulkan is not to be had. Its functions are found through the program's own
// getProc (GLFW's, Qt's context's), so it needs no loader and no GL headers of its own beyond these few declarations.
#include "render/Gpu.h"

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <map>
#include <tuple>
#include <unordered_map>

#if defined(_WIN32)
#define AN_GLAPI __stdcall
#else
#define AN_GLAPI
#endif

namespace animus::gpu {

namespace {

using GLenum = unsigned;
using GLuint = unsigned;
using GLint = int;
using GLsizei = int;
using GLboolean = unsigned char;
using GLbitfield = unsigned;
using GLfloat = float;
using GLchar = char;
using GLsizeiptr = std::ptrdiff_t;
using GLintptr = std::ptrdiff_t;

enum : GLenum {
    GL_ARRAY_BUFFER = 0x8892, GL_ELEMENT_ARRAY_BUFFER = 0x8893, GL_STATIC_DRAW = 0x88E4,
    GL_TEXTURE_2D = 0x0DE1, GL_TEXTURE_2D_ARRAY = 0x8C1A, GL_TEXTURE0 = 0x84C0,
    GL_TEXTURE_MIN_FILTER = 0x2801, GL_TEXTURE_MAG_FILTER = 0x2800, GL_TEXTURE_WRAP_S = 0x2802, GL_TEXTURE_WRAP_T = 0x2803,
    GL_TEXTURE_MAX_LEVEL = 0x813D, GL_TEXTURE_COMPARE_MODE = 0x884C, GL_TEXTURE_COMPARE_FUNC = 0x884D, GL_COMPARE_REF_TO_TEXTURE = 0x884E,
    GL_TEXTURE_MAX_ANISOTROPY = 0x84FE,
    GL_NEAREST = 0x2600, GL_LINEAR = 0x2601, GL_LINEAR_MIPMAP_LINEAR = 0x2703, GL_REPEAT = 0x2901, GL_CLAMP_TO_EDGE = 0x812F,
    GL_RGBA = 0x1908, GL_RED = 0x1903, GL_RG = 0x8227, GL_DEPTH_COMPONENT = 0x1902, GL_UNSIGNED_BYTE = 0x1401, GL_FLOAT = 0x1406,
    GL_HALF_FLOAT = 0x140B, GL_UNSIGNED_INT = 0x1405,
    GL_RGBA8 = 0x8058, GL_R8 = 0x8229, GL_RG8 = 0x822B, GL_RGBA16F = 0x881A, GL_R32F = 0x822E, GL_RGBA32F = 0x8814, GL_DEPTH_COMPONENT32F = 0x8CAC,
    GL_VERTEX_SHADER = 0x8B31, GL_FRAGMENT_SHADER = 0x8B30, GL_COMPILE_STATUS = 0x8B81, GL_LINK_STATUS = 0x8B82, GL_INFO_LOG_LENGTH = 0x8B84,
    GL_ACTIVE_UNIFORMS = 0x8B86,
    GL_FLOAT_MAT3 = 0x8B5B, GL_FLOAT_MAT4 = 0x8B5C, GL_INT = 0x1404, GL_BOOL = 0x8B56, GL_SAMPLER_2D = 0x8B5E, GL_SAMPLER_2D_ARRAY = 0x8DC1,
    GL_SAMPLER_2D_SHADOW = 0x8B62, GL_SAMPLER_2D_ARRAY_SHADOW = 0x8DC4,
    GL_FRAMEBUFFER = 0x8D40, GL_READ_FRAMEBUFFER = 0x8CA8, GL_DRAW_FRAMEBUFFER = 0x8CA9, GL_TEXTURE_2D_MULTISAMPLE = 0x9100,
    GL_MAX_SAMPLES = 0x8D57, GL_MAX_COLOR_TEXTURE_SAMPLES = 0x910E, GL_MAX_DEPTH_TEXTURE_SAMPLES = 0x910F, GL_COLOR_ATTACHMENT0 = 0x8CE0, GL_DEPTH_ATTACHMENT = 0x8D00, GL_NONE = 0,
    GL_DEPTH_TEST = 0x0B71, GL_CULL_FACE = 0x0B44, GL_BLEND = 0x0BE2, GL_SCISSOR_TEST = 0x0C11, GL_POLYGON_OFFSET_FILL = 0x8037,
    GL_BACK = 0x0405, GL_FRONT = 0x0404, GL_CCW = 0x0901, GL_CW = 0x0900,
    GL_NEVER = 0x0200, GL_LESS = 0x0201, GL_EQUAL = 0x0202, GL_LEQUAL = 0x0203, GL_GREATER = 0x0204, GL_GEQUAL = 0x0206, GL_ALWAYS = 0x0207,
    GL_ZERO = 0, GL_ONE = 1, GL_SRC_ALPHA = 0x0302, GL_ONE_MINUS_SRC_ALPHA = 0x0303, GL_DST_COLOR = 0x0306,
    GL_COLOR_BUFFER_BIT = 0x4000, GL_DEPTH_BUFFER_BIT = 0x0100,
    GL_TRIANGLES = 0x0004, GL_LINES = 0x0001, GL_POINTS = 0x0000,
    GL_PACK_ALIGNMENT = 0x0D05, GL_UNPACK_ALIGNMENT = 0x0CF5, GL_VERSION = 0x1F02, GL_RENDERER = 0x1F01, GL_PROGRAM_POINT_SIZE = 0x8642,
};

#define AN_GL_FUNCS(X)                                                                                         \
    X(void, GenBuffers, (GLsizei, GLuint*))                                                                    \
    X(void, DeleteBuffers, (GLsizei, const GLuint*))                                                           \
    X(void, BindBuffer, (GLenum, GLuint))                                                                      \
    X(void, BufferData, (GLenum, GLsizeiptr, const void*, GLenum))                                             \
    X(void, GenTextures, (GLsizei, GLuint*))                                                                   \
    X(void, DeleteTextures, (GLsizei, const GLuint*))                                                          \
    X(void, BindTexture, (GLenum, GLuint))                                                                     \
    X(void, ActiveTexture, (GLenum))                                                                           \
    X(void, TexImage2D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*))          \
    X(void, TexImage3D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*)) \
    X(void, TexSubImage2D, (GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*))       \
    X(void, TexSubImage3D, (GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void*)) \
    X(void, TexParameteri, (GLenum, GLenum, GLint))                                                            \
    X(void, GenerateMipmap, (GLenum))                                                                          \
    X(void, GenSamplers, (GLsizei, GLuint*))                                                                   \
    X(void, DeleteSamplers, (GLsizei, const GLuint*))                                                          \
    X(void, BindSampler, (GLuint, GLuint))                                                                     \
    X(void, SamplerParameteri, (GLuint, GLenum, GLint))                                                        \
    X(void, SamplerParameterf, (GLuint, GLenum, GLfloat))                                                      \
    X(GLuint, CreateShader, (GLenum))                                                                          \
    X(void, DeleteShader, (GLuint))                                                                            \
    X(void, ShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*))                               \
    X(void, CompileShader, (GLuint))                                                                           \
    X(void, GetShaderiv, (GLuint, GLenum, GLint*))                                                             \
    X(void, GetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*))                                            \
    X(GLuint, CreateProgram, ())                                                                               \
    X(void, DeleteProgram, (GLuint))                                                                           \
    X(void, AttachShader, (GLuint, GLuint))                                                                    \
    X(void, LinkProgram, (GLuint))                                                                             \
    X(void, GetProgramiv, (GLuint, GLenum, GLint*))                                                            \
    X(void, GetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*))                                           \
    X(void, UseProgram, (GLuint))                                                                              \
    X(GLint, GetUniformLocation, (GLuint, const GLchar*))                                                      \
    X(GLint, GetAttribLocation, (GLuint, const GLchar*))                                                       \
    X(void, GetActiveUniform, (GLuint, GLuint, GLsizei, GLsizei*, GLint*, GLenum*, GLchar*))                   \
    X(void, Uniform1fv, (GLint, GLsizei, const GLfloat*))                                                      \
    X(void, Uniform2fv, (GLint, GLsizei, const GLfloat*))                                                      \
    X(void, Uniform3fv, (GLint, GLsizei, const GLfloat*))                                                      \
    X(void, Uniform4fv, (GLint, GLsizei, const GLfloat*))                                                      \
    X(void, UniformMatrix3fv, (GLint, GLsizei, GLboolean, const GLfloat*))                                     \
    X(void, UniformMatrix4fv, (GLint, GLsizei, GLboolean, const GLfloat*))                                     \
    X(void, Uniform1i, (GLint, GLint))                                                                         \
    X(void, Uniform1iv, (GLint, GLsizei, const GLint*))                                                                         \
    X(void, GenVertexArrays, (GLsizei, GLuint*))                                                               \
    X(void, DeleteVertexArrays, (GLsizei, const GLuint*))                                                      \
    X(void, BindVertexArray, (GLuint))                                                                         \
    X(void, EnableVertexAttribArray, (GLuint))                                                                 \
    X(void, DisableVertexAttribArray, (GLuint))                                                                \
    X(void, VertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void*))                     \
    X(void, GenFramebuffers, (GLsizei, GLuint*))                                                               \
    X(void, DeleteFramebuffers, (GLsizei, const GLuint*))                                                      \
    X(void, BindFramebuffer, (GLenum, GLuint))                                                                 \
    X(void, FramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint))                                     \
    X(void, FramebufferTextureLayer, (GLenum, GLenum, GLuint, GLint, GLint))                                   \
    X(void, DrawBuffers, (GLsizei, const GLenum*))                                                             \
    X(void, ReadBuffer, (GLenum))                                                                              \
    X(void, Viewport, (GLint, GLint, GLsizei, GLsizei))                                                        \
    X(void, Scissor, (GLint, GLint, GLsizei, GLsizei))                                                         \
    X(void, Enable, (GLenum))                                                                                  \
    X(void, Disable, (GLenum))                                                                                 \
    X(void, ClearColor, (GLfloat, GLfloat, GLfloat, GLfloat))                                                  \
    X(void, ClearDepth, (double))                                                                              \
    X(void, Clear, (GLbitfield))                                                                               \
    X(void, DepthFunc, (GLenum))                                                                               \
    X(void, DepthMask, (GLboolean))                                                                            \
    X(void, ColorMask, (GLboolean, GLboolean, GLboolean, GLboolean))                                           \
    X(void, CullFace, (GLenum))                                                                                \
    X(void, FrontFace, (GLenum))                                                                               \
    X(void, BlendFuncSeparate, (GLenum, GLenum, GLenum, GLenum))                                               \
    X(void, PolygonOffset, (GLfloat, GLfloat))                                                                 \
    X(void, LineWidth, (GLfloat))                                                                              \
    X(void, DrawArrays, (GLenum, GLint, GLsizei))                                                              \
    X(void, DrawArraysInstanced, (GLenum, GLint, GLsizei, GLsizei))                                            \
    X(void, VertexAttribDivisor, (GLuint, GLuint))                                                             \
    X(void, DrawElementsBaseVertex, (GLenum, GLsizei, GLenum, const void*, GLint))                             \
    X(void, ReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*))                               \
    X(void, PixelStorei, (GLenum, GLint))                                                                      \
    X(void, Finish, ())                                                                                        \
    X(void, TexImage2DMultisample, (GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean))                       \
    X(void, BlitFramebuffer, (GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum))       \
    X(void, GetIntegerv, (GLenum, GLint*))                                                                       \
    X(const unsigned char*, GetString, (GLenum))

struct GL {
#define AN_GL_DECL(ret, name, args) ret(AN_GLAPI* name) args = nullptr;
    AN_GL_FUNCS(AN_GL_DECL)
#undef AN_GL_DECL
};

struct Formats {
    GLint internal;
    GLenum format, type;
};
Formats glFormat(Format f) {
    switch (f) {
    case Format::RGBA8: return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case Format::R8: return {GL_R8, GL_RED, GL_UNSIGNED_BYTE};
    case Format::RG8: return {GL_RG8, GL_RG, GL_UNSIGNED_BYTE};
    case Format::RGBA16F: return {GL_RGBA16F, GL_RGBA, GL_FLOAT};
    case Format::R32F: return {GL_R32F, GL_RED, GL_FLOAT};
    case Format::RGBA32F: return {GL_RGBA32F, GL_RGBA, GL_FLOAT};
    case Format::Depth32F: return {GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT};
    default: return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    }
}
GLenum glCompare(Compare c) {
    static const GLenum ops[] = {GL_NEVER, GL_LESS, GL_LEQUAL, GL_EQUAL, GL_GREATER, GL_GEQUAL, GL_ALWAYS};
    return ops[int(c)];
}

struct GTex {
    GLuint name = 0;
    TextureDesc desc;
};
struct GPipe {
    GLuint program = 0;
    PipelineDesc desc;
    struct Attr {
        GLint location;
        int floats, offset;
        bool instance;
    };
    std::vector<Attr> attrs;
    struct Uni {
        GLint location;
        GLenum type;
        int size;
    };
    std::unordered_map<std::string, Uni> uniforms;
    std::unordered_map<std::string, int> samplerAt;   // its unit
    std::vector<std::pair<Texture, Sampler>> textures;
};

class GLDevice final : public Device {
public:
    ~GLDevice() override;
    bool init(const GLSetup& s, std::string& error);
    Backend backend() const override { return Backend::OpenGL; }
    std::string description() const override { return desc_; }

    Buffer createBuffer(const void* data, size_t bytes, bool index) override {
        GLuint b = 0;
        gl_.GenBuffers(1, &b);
        const uint32_t id = next_++;
        bufs_[id] = {b, index};
        updateBuffer({id}, data, bytes);
        return {id};
    }
    void updateBuffer(Buffer h, const void* data, size_t bytes) override {
        auto it = bufs_.find(h.id);
        if (it == bufs_.end()) return;
        const GLenum target = it->second.second ? GL_ELEMENT_ARRAY_BUFFER : GL_ARRAY_BUFFER;
        if (target == GL_ELEMENT_ARRAY_BUFFER) gl_.BindVertexArray(0);
        gl_.BindBuffer(target, it->second.first);
        gl_.BufferData(target, GLsizeiptr(bytes), data, GL_STATIC_DRAW);
        gl_.BindBuffer(target, 0);
    }
    void destroy(Buffer h) override {
        auto it = bufs_.find(h.id);
        if (it == bufs_.end()) return;
        gl_.DeleteBuffers(1, &it->second.first);
        bufs_.erase(it);
    }
    Texture createTexture(const TextureDesc& d, const void* pixels) override;
    void updateTexture(Texture t, const void* pixels, int layer, int x, int y, int w, int h) override;
    void destroy(Texture h) override {
        auto it = texs_.find(h.id);
        if (it == texs_.end()) return;
        for (auto f = fbos_.begin(); f != fbos_.end();)
            if (std::get<0>(f->first) == h.id || std::get<1>(f->first) == h.id) gl_.DeleteFramebuffers(1, &f->second), f = fbos_.erase(f);
            else ++f;
        gl_.DeleteTextures(1, &it->second.name);
        texs_.erase(it);
    }
    TextureDesc describe(Texture t) const override {
        auto it = texs_.find(t.id);
        return it != texs_.end() ? it->second.desc : TextureDesc();
    }
    int maxSamples() const override { return maxSamples_; }
    void screenSize(int& w, int& h) const override { w = screenW_, h = screenH_; }
    Pipeline createPipeline(const PipelineDesc& d, std::string& error) override;
    void destroy(Pipeline h) override {
        auto it = pipes_.find(h.id);
        if (it == pipes_.end()) return;
        if (bound_ == &it->second) bound_ = nullptr;
        gl_.DeleteProgram(it->second.program);
        pipes_.erase(it);
    }

    bool beginFrame(int& width, int& height) override {
        int w = 0, h = 0;
        if (setup_.size) setup_.size(w, h);
        if (w <= 0 || h <= 0) return false;
        screenW_ = w, screenH_ = h;
        width = w, height = h;
        return true;
    }
    void endFrame() override {
        if (inPass_) endPass();
    }
    void beginPass(const Pass& p) override;
    void endPass() override;
    void bind(Pipeline p) override;
    void vertices(Buffer b, size_t offset) override;
    void indices(Buffer b) override {
        auto it = bufs_.find(b.id);
        if (it != bufs_.end()) gl_.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, it->second.first);
    }
    void uniform(const char* name, const float* v, int floats, int count, int first) override;
    void uniformInt(const char* name, int v) override {
        if (!bound_) return;
        auto it = bound_->uniforms.find(name);
        if (it != bound_->uniforms.end()) gl_.Uniform1i(it->second.location, v);
    }
    void texture(const char* name, Texture t, const Sampler& s) override {
        if (!bound_) return;
        auto it = bound_->samplerAt.find(name);
        if (it != bound_->samplerAt.end()) bound_->textures[size_t(it->second)] = {t, s};
    }
    void cull(Cull c) override { setCull(c); }
    void frontFace(bool clockwise) override { gl_.FrontFace(clockwise ? GL_CW : GL_CCW); }
    void depthBias(float constant, float slope) override {
        gl_.Enable(GL_POLYGON_OFFSET_FILL);
        gl_.PolygonOffset(slope, constant);
    }
    void scissor(int x, int y, int w, int h) override {
        if (w < 0) return gl_.Disable(GL_SCISSOR_TEST);
        gl_.Enable(GL_SCISSOR_TEST);
        gl_.Scissor(x, y, w, h);
    }
    void draw(int first, int count) override {
        if (count <= 0 || !flush()) return;
        gl_.DrawArrays(topology(), first, count);
    }
    void drawIndexed(int first, int count, int baseVertex) override {
        if (count <= 0 || !flush()) return;
        gl_.DrawElementsBaseVertex(topology(), count, GL_UNSIGNED_INT, reinterpret_cast<const void*>(size_t(first) * 4), baseVertex);
    }
    void instances(Buffer b) override { instances_ = b; }
    void drawInstanced(int first, int count, int firstInstance, int copies) override;
    bool readPixels(Texture t, std::vector<uint8_t>& rgba, int& width, int& height) override;
    void finish() override { gl_.Finish(); }

private:
    GLenum topology() const {
        if (!bound_) return GL_TRIANGLES;
        return bound_->desc.topology == Topology::Lines ? GL_LINES : bound_->desc.topology == Topology::Points ? GL_POINTS : GL_TRIANGLES;
    }
    void setCull(Cull c) {
        if (c == Cull::None) return gl_.Disable(GL_CULL_FACE);
        gl_.Enable(GL_CULL_FACE);
        gl_.CullFace(c == Cull::Back ? GL_BACK : GL_FRONT);
    }
    GLuint sampler(const Sampler& s, bool shadow);
    bool flush();
    GLuint fbo(Texture c, Texture d, int layer);

    GLSetup setup_;
    GL gl_;
    std::string desc_;
    std::unordered_map<uint32_t, std::pair<GLuint, bool>> bufs_;
    std::unordered_map<uint32_t, GTex> texs_;
    std::unordered_map<uint32_t, GPipe> pipes_;
    std::map<std::tuple<uint32_t, uint32_t, int>, GLuint> fbos_;
    std::map<std::tuple<int, int, int, bool>, GLuint> samplers_;
    uint32_t next_ = 1;
    GLuint vao_ = 0;
    GPipe* bound_ = nullptr;
    Buffer instances_;
    bool inPass_ = false;
    int screenW_ = 0, screenH_ = 0;
    int maxSamples_ = 1;
    Pass pass_;            // (the pass drawn in: what it resolves into)
    GLuint passFbo_ = 0;
    GLuint black2D_ = 0, blackArray_ = 0;
};

GLDevice::~GLDevice() {
    if (!gl_.DeleteTextures) return;
    for (auto& [id, t] : texs_) gl_.DeleteTextures(1, &t.name);
    for (auto& [id, b] : bufs_) gl_.DeleteBuffers(1, &b.first);
    for (auto& [id, p] : pipes_) gl_.DeleteProgram(p.program);
    for (auto& [k, f] : fbos_) gl_.DeleteFramebuffers(1, &f);
    for (auto& [k, s] : samplers_) gl_.DeleteSamplers(1, &s);
    if (vao_) gl_.DeleteVertexArrays(1, &vao_);
    if (black2D_) gl_.DeleteTextures(1, &black2D_);
    if (blackArray_) gl_.DeleteTextures(1, &blackArray_);
}

bool GLDevice::init(const GLSetup& s, std::string& error) {
    setup_ = s;
    if (!s.getProc) return error = "no way to find OpenGL's functions", false;
#define AN_GL_LOAD(ret, name, args)                                                              \
    gl_.name = reinterpret_cast<ret(AN_GLAPI*) args>(s.getProc("gl" #name));                    \
    if (!gl_.name) return error = "OpenGL 3.3 has no gl" #name " here", false;
    AN_GL_FUNCS(AN_GL_LOAD)
#undef AN_GL_LOAD
    const unsigned char* v = gl_.GetString(GL_VERSION);
    const unsigned char* r = gl_.GetString(GL_RENDERER);
    desc_ = std::string("OpenGL ") + (v ? reinterpret_cast<const char*>(v) : "?") + ": " + (r ? reinterpret_cast<const char*>(r) : "?");
    gl_.GenVertexArrays(1, &vao_);
    gl_.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
    gl_.PixelStorei(GL_PACK_ALIGNMENT, 1);
    gl_.Enable(GL_PROGRAM_POINT_SIZE);
    GLint ms = 1, mc = 1, md = 1;
    gl_.GetIntegerv(GL_MAX_SAMPLES, &ms);
    gl_.GetIntegerv(GL_MAX_COLOR_TEXTURE_SAMPLES, &mc);
    gl_.GetIntegerv(GL_MAX_DEPTH_TEXTURE_SAMPLES, &md);
    maxSamples_ = std::clamp(std::min({ms, mc, md}), 1, 8);
    const uint8_t black[4] = {0, 0, 0, 0};
    gl_.GenTextures(1, &black2D_);
    gl_.BindTexture(GL_TEXTURE_2D, black2D_);
    gl_.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, black);
    gl_.GenTextures(1, &blackArray_);
    gl_.BindTexture(GL_TEXTURE_2D_ARRAY, blackArray_);
    gl_.TexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 1, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, black);
    return true;
}

Texture GLDevice::createTexture(const TextureDesc& d, const void* pixels) {
    GTex t;
    t.desc = d;
    t.desc.width = std::max(1, d.width), t.desc.height = std::max(1, d.height);
    gl_.GenTextures(1, &t.name);
    const Formats f = glFormat(d.format);
    if (d.samples > 1 && d.target && d.layers == 0) {   // (multisampled: drawn into, resolved, nothing more)
        t.desc.samples = std::min(d.samples, maxSamples_);
        if (t.desc.samples > 1) {
            gl_.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, t.name);
            gl_.TexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, t.desc.samples, f.internal, t.desc.width, t.desc.height, 1);
            t.desc.mipmaps = false;
            const uint32_t id = next_++;
            texs_[id] = t;
            return {id};
        }
    }
    t.desc.samples = 1;
    const GLenum target = d.layers > 0 ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D;
    gl_.BindTexture(target, t.name);
    if (d.layers > 0)
        gl_.TexImage3D(target, 0, f.internal, t.desc.width, t.desc.height, d.layers, 0, f.format, f.type, pixels);
    else
        gl_.TexImage2D(target, 0, f.internal, t.desc.width, t.desc.height, 0, f.format, f.type, pixels);
    if (!d.mipmaps) gl_.TexParameteri(target, GL_TEXTURE_MAX_LEVEL, 0);
    else if (pixels) gl_.GenerateMipmap(target);
    const uint32_t id = next_++;
    texs_[id] = t;
    return {id};
}

void GLDevice::updateTexture(Texture h, const void* pixels, int layer, int x, int y, int w, int hh) {
    auto it = texs_.find(h.id);
    if (it == texs_.end() || !pixels) return;
    GTex& t = it->second;
    if (w < 0) w = t.desc.width - x;
    if (hh < 0) hh = t.desc.height - y;
    if (w <= 0 || hh <= 0 || x < 0 || y < 0 || x + w > t.desc.width || y + hh > t.desc.height || layer < 0 || layer >= std::max(1, t.desc.layers)) return;
    const Formats f = glFormat(t.desc.format);
    const GLenum target = t.desc.layers > 0 ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D;
    gl_.BindTexture(target, t.name);
    if (t.desc.layers > 0) gl_.TexSubImage3D(target, 0, x, y, layer, w, hh, 1, f.format, f.type, pixels);
    else gl_.TexSubImage2D(target, 0, x, y, w, hh, f.format, f.type, pixels);
    if (t.desc.mipmaps) gl_.GenerateMipmap(target);
}

Pipeline GLDevice::createPipeline(const PipelineDesc& d, std::string& error) {
    const std::string head = "#version 330 core\n#line 1\n";
    auto compile = [&](GLenum type, const std::string& body) -> GLuint {
        const GLuint s = gl_.CreateShader(type);
        const std::string text = head + body;
        const char* src = text.c_str();
        gl_.ShaderSource(s, 1, &src, nullptr);
        gl_.CompileShader(s);
        GLint ok = 0;
        gl_.GetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            GLint n = 0;
            gl_.GetShaderiv(s, GL_INFO_LOG_LENGTH, &n);
            std::string log(size_t(std::max(n, 1)), '\0');
            gl_.GetShaderInfoLog(s, n, nullptr, log.data());
            error = std::string(type == GL_VERTEX_SHADER ? "vertex shader: " : "fragment shader: ") + log.c_str();
            gl_.DeleteShader(s);
            return 0;
        }
        return s;
    };
    const GLuint vs = compile(GL_VERTEX_SHADER, d.vertex);
    if (!vs) return {};
    const GLuint fs = compile(GL_FRAGMENT_SHADER, d.fragment);
    if (!fs) return gl_.DeleteShader(vs), Pipeline{};
    GPipe p;
    p.desc = d;
    p.program = gl_.CreateProgram();
    gl_.AttachShader(p.program, vs);
    gl_.AttachShader(p.program, fs);
    gl_.LinkProgram(p.program);
    gl_.DeleteShader(vs);
    gl_.DeleteShader(fs);
    GLint ok = 0;
    gl_.GetProgramiv(p.program, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint n = 0;
        gl_.GetProgramiv(p.program, GL_INFO_LOG_LENGTH, &n);
        std::string log(size_t(std::max(n, 1)), '\0');
        gl_.GetProgramInfoLog(p.program, n, nullptr, log.data());
        error = std::string("linking: ") + log.c_str();
        gl_.DeleteProgram(p.program);
        return {};
    }
    for (const VertexAttr& a : d.attrs) {
        const GLint loc = gl_.GetAttribLocation(p.program, a.name.c_str());
        if (loc >= 0) p.attrs.push_back({loc, a.floats, a.offset, a.instance});
    }
    GLint n = 0;
    gl_.GetProgramiv(p.program, GL_ACTIVE_UNIFORMS, &n);
    gl_.UseProgram(p.program);
    int unit = 0;
    for (GLint i = 0; i < n; ++i) {
        char name[256];
        GLsizei len = 0;
        GLint size = 0;
        GLenum type = 0;
        gl_.GetActiveUniform(p.program, GLuint(i), sizeof name, &len, &size, &type, name);
        std::string nm(name, size_t(std::max(len, 0)));
        if (nm.size() > 3 && nm.compare(nm.size() - 3, 3, "[0]") == 0) nm.resize(nm.size() - 3);
        const GLint loc = gl_.GetUniformLocation(p.program, nm.c_str());
        if (type == GL_SAMPLER_2D || type == GL_SAMPLER_2D_ARRAY || type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_2D_ARRAY_SHADOW) {
            gl_.Uniform1i(loc, unit);
            p.samplerAt[nm] = unit++;
            p.uniforms[nm] = {loc, type, size};
            continue;
        }
        p.uniforms[nm] = {loc, type, size};
    }
    gl_.UseProgram(0);
    p.textures.resize(size_t(unit));
    const uint32_t id = next_++;
    pipes_[id] = std::move(p);
    return {id};
}

GLuint GLDevice::fbo(Texture c, Texture d, int layer) {
    const auto key = std::make_tuple(c.id, d.id, layer);
    if (auto it = fbos_.find(key); it != fbos_.end()) return it->second;
    GLuint f = 0;
    gl_.GenFramebuffers(1, &f);
    gl_.BindFramebuffer(GL_FRAMEBUFFER, f);
    auto attach = [&](Texture t, GLenum at) {
        auto it = texs_.find(t.id);
        if (it == texs_.end()) return false;
        if (it->second.desc.layers > 0) gl_.FramebufferTextureLayer(GL_FRAMEBUFFER, at, it->second.name, 0, layer);
        else gl_.FramebufferTexture2D(GL_FRAMEBUFFER, at, it->second.desc.samples > 1 ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D, it->second.name, 0);
        return true;
    };
    const bool hasColor = attach(c, GL_COLOR_ATTACHMENT0);
    attach(d, GL_DEPTH_ATTACHMENT);
    const GLenum buf = hasColor ? GL_COLOR_ATTACHMENT0 : GL_NONE;
    gl_.DrawBuffers(1, &buf);
    gl_.ReadBuffer(buf);
    fbos_[key] = f;
    return f;
}

void GLDevice::beginPass(const Pass& p) {
    inPass_ = true;
    bound_ = nullptr;
    int w = screenW_, h = screenH_;
    pass_ = p;
    passFbo_ = 0;
    if (p.color || p.depth) {
        gl_.BindFramebuffer(GL_FRAMEBUFFER, passFbo_ = fbo(p.color, p.depth, p.layer));
        const TextureDesc d = describe(p.color ? p.color : p.depth);
        w = d.width, h = d.height;
    } else {
        gl_.BindFramebuffer(GL_FRAMEBUFFER, setup_.screen ? setup_.screen() : 0);
    }
    if (p.viewport[2] > 0) gl_.Viewport(p.viewport[0], p.viewport[1], p.viewport[2], p.viewport[3]);
    else gl_.Viewport(0, 0, w, h);
    gl_.Disable(GL_SCISSOR_TEST);
    GLbitfield clear = 0;
    if (p.clearColor) gl_.ClearColor(p.clear[0], p.clear[1], p.clear[2], p.clear[3]), gl_.ColorMask(1, 1, 1, 1), clear |= GL_COLOR_BUFFER_BIT;
    if (p.clearDepth) gl_.ClearDepth(p.clearDepthTo), gl_.DepthMask(1), clear |= GL_DEPTH_BUFFER_BIT;
    if (clear) gl_.Clear(clear);
}

void GLDevice::endPass() {
    if (inPass_ && passFbo_ && pass_.color && (pass_.resolve || pass_.resolveScreen)) {   // (the samples averaged into one)
        const TextureDesc d = describe(pass_.color);
        GLuint to = 0;
        int tw = d.width, th = d.height;
        GLbitfield what = GL_COLOR_BUFFER_BIT;
        if (pass_.resolve) {
            to = fbo(pass_.resolve, pass_.resolveDepth, 0);
            if (pass_.depth && pass_.resolveDepth) what |= GL_DEPTH_BUFFER_BIT;
            const TextureDesc r = describe(pass_.resolve);
            tw = r.width, th = r.height;
        } else {
            to = setup_.screen ? setup_.screen() : 0;
            tw = screenW_, th = screenH_;
        }
        gl_.Disable(GL_SCISSOR_TEST);
        gl_.BindFramebuffer(GL_READ_FRAMEBUFFER, passFbo_);
        gl_.BindFramebuffer(GL_DRAW_FRAMEBUFFER, to);
        if (tw == d.width && th == d.height) gl_.BlitFramebuffer(0, 0, d.width, d.height, 0, 0, tw, th, what, GL_NEAREST);
        gl_.BindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    inPass_ = false;
    bound_ = nullptr;
    passFbo_ = 0;
    gl_.Disable(GL_SCISSOR_TEST);
}

void GLDevice::bind(Pipeline h) {
    auto it = pipes_.find(h.id);
    bound_ = it != pipes_.end() ? &it->second : nullptr;
    if (!bound_) return;
    const PipelineDesc& d = bound_->desc;
    gl_.UseProgram(bound_->program);
    gl_.BindVertexArray(vao_);
    if (d.depthTest && d.depth != Format::None) gl_.Enable(GL_DEPTH_TEST), gl_.DepthFunc(glCompare(d.depthCompare));
    else gl_.Disable(GL_DEPTH_TEST);
    gl_.DepthMask(d.depthWrite ? 1 : 0);
    gl_.ColorMask(d.colorWrite, d.colorWrite, d.colorWrite, d.colorWrite);
    gl_.FrontFace(GL_CCW);
    setCull(d.cull);
    if (d.depthBias) gl_.Enable(GL_POLYGON_OFFSET_FILL), gl_.PolygonOffset(1, 1);
    else gl_.Disable(GL_POLYGON_OFFSET_FILL);
    gl_.LineWidth(d.lineWidth);
    switch (d.blend) {
    case Blend::None: gl_.Disable(GL_BLEND); break;
    case Blend::Alpha: gl_.Enable(GL_BLEND), gl_.BlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA); break;
    case Blend::Premultiplied: gl_.Enable(GL_BLEND), gl_.BlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA); break;
    case Blend::Additive: gl_.Enable(GL_BLEND), gl_.BlendFuncSeparate(GL_SRC_ALPHA, GL_ONE, GL_ZERO, GL_ONE); break;
    case Blend::Multiply: gl_.Enable(GL_BLEND), gl_.BlendFuncSeparate(GL_DST_COLOR, GL_ZERO, GL_ZERO, GL_ONE); break;
    }
}

void GLDevice::vertices(Buffer b, size_t offset) {
    auto it = bufs_.find(b.id);
    if (it == bufs_.end() || !bound_) return;
    gl_.BindVertexArray(vao_);
    gl_.BindBuffer(GL_ARRAY_BUFFER, it->second.first);
    for (GLuint i = 0; i < 16; ++i) gl_.DisableVertexAttribArray(i);
    for (const GPipe::Attr& a : bound_->attrs) {
        if (a.instance) continue;   // (drawInstanced's)
        gl_.EnableVertexAttribArray(GLuint(a.location));
        gl_.VertexAttribDivisor(GLuint(a.location), 0);
        gl_.VertexAttribPointer(GLuint(a.location), a.floats, GL_FLOAT, 0, bound_->desc.stride, reinterpret_cast<const void*>(offset + size_t(a.offset)));
    }
}

// (OpenGL 3.3 has no first instance: the attributes are read from where it lies)
void GLDevice::drawInstanced(int first, int count, int firstInstance, int copies) {
    auto it = bufs_.find(instances_.id);
    if (count <= 0 || copies <= 0 || it == bufs_.end() || !flush()) return;
    gl_.BindVertexArray(vao_);
    gl_.BindBuffer(GL_ARRAY_BUFFER, it->second.first);
    const size_t from = size_t(firstInstance) * size_t(bound_->desc.instanceStride);
    for (const GPipe::Attr& a : bound_->attrs) {
        if (!a.instance) continue;
        gl_.EnableVertexAttribArray(GLuint(a.location));
        gl_.VertexAttribDivisor(GLuint(a.location), 1);
        gl_.VertexAttribPointer(GLuint(a.location), a.floats, GL_FLOAT, 0, bound_->desc.instanceStride, reinterpret_cast<const void*>(from + size_t(a.offset)));
    }
    gl_.DrawArraysInstanced(topology(), first, count, copies);
}

void GLDevice::uniform(const char* name, const float* v, int floats, int count, int first) {
    if (!bound_) return;
    auto it = bound_->uniforms.find(name);
    if (it == bound_->uniforms.end()) return;
    GLint loc = it->second.location;
    if (first > 0) {
        loc = gl_.GetUniformLocation(bound_->program, (std::string(name) + "[" + std::to_string(first) + "]").c_str());
        if (loc < 0) return;
    }
    count = std::min(count, it->second.size - first);
    if (count <= 0) return;
    switch (it->second.type) {
    case GL_FLOAT_MAT4: gl_.UniformMatrix4fv(loc, count, 0, v); return;
    case GL_FLOAT_MAT3: gl_.UniformMatrix3fv(loc, count, 0, v); return;
    case GL_INT:
    case GL_BOOL: {   // (an array of them: each its own)
        std::vector<GLint> n(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) n[size_t(i)] = GLint(v[size_t(i) * size_t(std::max(floats, 1))]);
        gl_.Uniform1iv(loc, count, n.data());
        return;
    }
    default: break;
    }
    switch (floats) {
    case 1: gl_.Uniform1fv(loc, count, v); break;
    case 2: gl_.Uniform2fv(loc, count, v); break;
    case 3: gl_.Uniform3fv(loc, count, v); break;
    default: gl_.Uniform4fv(loc, count, v); break;
    }
}

GLuint GLDevice::sampler(const Sampler& s, bool shadow) {
    const bool compare = s.compare || shadow;
    const auto key = std::make_tuple(int(s.filter), int(s.wrap), int(s.anisotropy * 4), compare);
    if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
    GLuint out = 0;
    gl_.GenSamplers(1, &out);
    gl_.SamplerParameteri(out, GL_TEXTURE_MIN_FILTER, s.filter == Filter::Nearest ? GL_NEAREST : s.filter == Filter::Linear ? GL_LINEAR : GL_LINEAR_MIPMAP_LINEAR);
    gl_.SamplerParameteri(out, GL_TEXTURE_MAG_FILTER, s.filter == Filter::Nearest ? GL_NEAREST : GL_LINEAR);
    const GLint wrap = s.wrap == Wrap::Repeat ? GL_REPEAT : GL_CLAMP_TO_EDGE;
    gl_.SamplerParameteri(out, GL_TEXTURE_WRAP_S, wrap);
    gl_.SamplerParameteri(out, GL_TEXTURE_WRAP_T, wrap);
    if (s.filter == Filter::Mipmap && s.anisotropy > 1) gl_.SamplerParameterf(out, GL_TEXTURE_MAX_ANISOTROPY, s.anisotropy);
    if (compare) gl_.SamplerParameteri(out, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE), gl_.SamplerParameteri(out, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    samplers_[key] = out;
    return out;
}

bool GLDevice::flush() {
    if (!bound_) return false;
    for (const auto& [name, unit] : bound_->samplerAt) {
        const auto& [t, s] = bound_->textures[size_t(unit)];
        const GLenum type = bound_->uniforms[name].type;
        const bool array = type == GL_SAMPLER_2D_ARRAY || type == GL_SAMPLER_2D_ARRAY_SHADOW;
        const bool shadow = type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_2D_ARRAY_SHADOW;
        gl_.ActiveTexture(GL_TEXTURE0 + GLenum(unit));
        auto it = texs_.find(t.id);
        if (it != texs_.end() && (it->second.desc.layers > 0) == array) gl_.BindTexture(array ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D, it->second.name);
        else gl_.BindTexture(array ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D, array ? blackArray_ : black2D_);
        gl_.BindSampler(GLuint(unit), sampler(s, shadow));
    }
    gl_.ActiveTexture(GL_TEXTURE0);
    return true;
}

bool GLDevice::readPixels(Texture h, std::vector<uint8_t>& rgba, int& width, int& height) {
    if (h) {
        auto it = texs_.find(h.id);
        if (it == texs_.end() || it->second.desc.format != Format::RGBA8) return false;
        gl_.BindFramebuffer(GL_FRAMEBUFFER, fbo(h, {}, 0));
        width = it->second.desc.width, height = it->second.desc.height;
    } else {
        gl_.BindFramebuffer(GL_FRAMEBUFFER, setup_.screen ? setup_.screen() : 0);
        width = screenW_, height = screenH_;
    }
    rgba.resize(size_t(width) * size_t(height) * 4);
    gl_.ReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    return true;
}

} // namespace

std::unique_ptr<Device> createOpenGL(const GLSetup& s, std::string& error) {
    auto d = std::make_unique<GLDevice>();
    if (!d->init(s, error)) return nullptr;
    return d;
}

} // namespace animus::gpu
