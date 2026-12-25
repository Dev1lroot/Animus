// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// The GPU, as Forma and Spatia both draw on it: Vulkan (render/GpuVulkan.cpp), or OpenGL 3.3 where there is no Vulkan
// (render/GpuGL.cpp: Windows builds, old GPUs, virtual machines, VR on OpenGL). One way of drawing for both backends:
//
//   - resources: buffers (vertices, indices), textures (2D or arrays of layers; some drawn into), pipelines (a vertex
//     and a fragment shader with how they draw: blending, depth, culling, the vertices' layout)
//   - a frame: beginFrame(), passes (each into the screen or into textures, cleared or not), endFrame() shows it
//   - in a pass: a pipeline bound, its vertices and indices, its uniforms and textures set by name, then draws
//
// Shaders are GLSL as OpenGL 3.3 takes it, without its #version: loose uniforms (`uniform vec3 uLight;`), samplers,
// `in`/`out` matched by name, the fragment's colour `out vec4` (location 0). Vulkan takes the same text (glslang's
// relaxed rules: the loose uniforms gathered in one block). So render/Shading.h's chunks go into both as they are.
//
// Pictures are kept as OpenGL keeps them: a texture's first row is its bottom (v = 0), and what a pass draws lies the
// same way in its textures (NDC y = -1 is the first row). Clip space is OpenGL's (z from -1 to 1) on both, faces wound
// counter-clockwise are in front. A uniform keeps its value in its pipeline until set again, as in OpenGL.
//
// Not thread safe: one thread draws.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace animus::gpu {

enum class Backend { Vulkan, OpenGL };

enum class Format : uint8_t {
    None,
    RGBA8,     // colours, 0..1 (pictures: as they are, no sRGB conversion either way)
    R8,        // one channel, 0..1
    RG8,
    RGBA16F,   // colours beyond 1 (light before exposure)
    R32F,
    RGBA32F,
    Depth32F,  // depth (a pass's, a shadow map's)
};
size_t formatBytes(Format f);   // a texel's

enum class Filter : uint8_t { Nearest, Linear, Mipmap };   // Mipmap: trilinear, through the texture's mip levels
enum class Wrap : uint8_t { Repeat, Clamp };
struct Sampler {
    Filter filter = Filter::Mipmap;
    Wrap wrap = Wrap::Repeat;
    float anisotropy = 8;     // (1: none)
    bool compare = false;     // a depth texture read by sampler2DShadow (less or equal)
    bool operator==(const Sampler&) const = default;
};

struct TextureDesc {
    int width = 1, height = 1;
    int layers = 0;           // 0: a 2D texture (sampler2D); else an array of them (sampler2DArray)
    Format format = Format::RGBA8;
    bool mipmaps = false;     // its mip levels made from level 0 whenever it is given pixels
    bool target = false;      // drawn into by a pass
    // a multisampled target (2, 4, 8; as many as the GPU has, at most): drawn into by passes whose pipelines have
    // as many, its colour resolved into another (Pass::resolve), never sampled or read back
    int samples = 1;
};

enum class Topology : uint8_t { Triangles, Lines, Points };
enum class Cull : uint8_t { None, Back, Front };
enum class Blend : uint8_t {
    None,
    Alpha,          // src·a + dst·(1 - a)
    Premultiplied,  // src + dst·(1 - a)
    Additive,       // src·a + dst
    Multiply,       // src·dst
};
enum class Compare : uint8_t { Never, Less, LessEqual, Equal, Greater, GreaterEqual, Always };

struct VertexAttr {
    std::string name;   // the vertex shader's `in`
    int floats = 4;     // 1..4 floats
    int offset = 0;     // bytes into a vertex (or an instance)
    bool instance = false;   // from the instances' buffer: one a copy drawn (drawInstanced), not one a vertex
};

struct PipelineDesc {
    std::string vertex, fragment;   // GLSL bodies, without #version
    std::vector<VertexAttr> attrs;
    int stride = 0;                 // bytes a vertex
    int instanceStride = 0;         // bytes an instance (attributes with `instance`)
    Topology topology = Topology::Triangles;
    Cull cull = Cull::Back;
    bool depthTest = true;
    Compare depthCompare = Compare::Less;
    bool depthWrite = true;
    bool depthBias = false;         // offset by depthBias() (shadow maps; lines over faces)
    Blend blend = Blend::None;
    bool colorWrite = true;
    float lineWidth = 1;
    // what it draws into (the screen: Format::RGBA8 and Format::Depth32F); a pass it is drawn in must match
    Format color = Format::RGBA8;   // None: depth only
    Format depth = Format::Depth32F;
    int samples = 1;                // the pass's targets' (TextureDesc::samples, as the device made them)
};

// Handles: 0 is none. A handle of one device means nothing to another.
struct Buffer { uint32_t id = 0; explicit operator bool() const { return id != 0; } };
struct Texture { uint32_t id = 0; explicit operator bool() const { return id != 0; } bool operator==(const Texture&) const = default; };
struct Pipeline { uint32_t id = 0; explicit operator bool() const { return id != 0; } };
struct Accel { uint32_t id = 0; explicit operator bool() const { return id != 0; } };   // a ray-traced mesh or scene
// A mesh placed in a ray-traced scene: its transform (3 rows of 4: the mesh's points to the scene's), and a number
// the shader is given with each hit on it (rayQueryGetIntersectionInstanceCustomIndexEXT; 24 bits).
struct AccelInstance {
    Accel mesh;
    float transform[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    uint32_t custom = 0;
};

struct Pass {
    Texture color;      // none, and no depth: the screen (its own depth with it)
    Texture depth;      // none for none; alone (no colour): a depth pass (shadow maps)
    int layer = 0;      // a texture array's layer drawn into
    bool clearColor = true;
    float clear[4] = {0, 0, 0, 1};
    bool clearDepth = true;
    float clearDepthTo = 1;
    int viewport[4] = {0, 0, 0, 0};   // x, y (from the bottom), w, h; w 0: all of it
    // a multisampled colour's average, written at the pass's end into this target (its size, one sample), or into
    // the screen (resolveScreen)
    Texture resolve;
    bool resolveScreen = false;
    // with resolve: the multisampled depth's first sample, written into this one (its size and format, one sample):
    // for whoever draws on over the picture, hidden by what is in it
    Texture resolveDepth;
};

class Device {
public:
    virtual ~Device() = default;
    virtual Backend backend() const = 0;
    virtual std::string description() const = 0;   // "Vulkan 1.3: <GPU>" ...

    // ---- resources (made and changed between frames or in them; changing what a frame in flight reads is safe)
    virtual Buffer createBuffer(const void* data, size_t bytes, bool index = false) = 0;
    virtual void updateBuffer(Buffer b, const void* data, size_t bytes) = 0;   // all of it, maybe another size
    virtual void destroy(Buffer b) = 0;
    virtual Texture createTexture(const TextureDesc& d, const void* pixels = nullptr) = 0;   // pixels: all layers', rows from the bottom
    // pixels into a rectangle of a layer (x, y from the bottom); its mip levels made again if it has them
    virtual void updateTexture(Texture t, const void* pixels, int layer = 0, int x = 0, int y = 0, int w = -1, int h = -1) = 0;
    virtual void destroy(Texture t) = 0;
    virtual TextureDesc describe(Texture t) const = 0;   // (samples: as made, maybe fewer than asked)
    virtual int maxSamples() const = 0;                    // a multisampled target's most (1: none)
    virtual void screenSize(int& width, int& height) const = 0;   // the screen's, as of beginFrame (0: none)
    // The window's surface is going (its toolkit destroys and makes it again, as Qt does when a widget is moved to
    // another parent): what is shown on it given up, the surface forgotten (not destroyed: it is the window's). The
    // next frame asks VulkanSetup::surface for the new one. (OpenGL: nothing.)
    virtual void surfaceLost() {}
    virtual Pipeline createPipeline(const PipelineDesc& d, std::string& error) = 0;
    virtual void destroy(Pipeline p) = 0;
    // ---- hardware ray tracing (Vulkan's ray queries, where the GPU has them; never on OpenGL)
    // A fragment shader may then declare `layout(binding = n) uniform accelerationStructureEXT name;` (n from 20 up)
    // and trace through a scene with rayQueryEXT: one of meshes, each built once (createMeshAccel: its triangles, 9
    // floats each, corners counter-clockwise from the front) and placed (createSceneAccel, built again whenever
    // anything moves). A build happens before the frame's drawing; one destroyed stays till frames in flight are done.
    virtual bool rayQueries() const { return false; }
    virtual Accel createMeshAccel(const float* /*triangles*/, size_t /*count*/) { return {}; }
    virtual Accel createSceneAccel(const std::vector<AccelInstance>& /*instances*/) { return {}; }
    virtual void destroy(Accel /*a*/) {}

    // ---- a frame
    virtual bool beginFrame(int& width, int& height) = 0;   // the screen's size; false: nothing to draw into (minimised)
    virtual void endFrame() = 0;                            // shown
    virtual void beginPass(const Pass& p) = 0;
    virtual void endPass() = 0;
    virtual void bind(Pipeline p) = 0;
    virtual void vertices(Buffer b, size_t offset = 0) = 0;
    virtual void indices(Buffer b) = 0;                     // uint32 each
    // the bound pipeline's uniforms, by name (one not in its shaders: ignored); an array's elements from `first`
    virtual void uniform(const char* name, const float* v, int floats, int count = 1, int first = 0) = 0;
    virtual void uniformInt(const char* name, int v) = 0;   // int, bool
    virtual void texture(const char* name, Texture t, const Sampler& s = {}) = 0;
    virtual void accel(const char* /*name*/, Accel /*scene*/) {}   // a scene (createSceneAccel) the shader traces
    virtual void cull(Cull c) = 0;                          // instead of the pipeline's, till it is bound again
    virtual void depthBias(float constant, float slope) = 0;
    // which winding is the front till the next bind (false: counter-clockwise, as pipelines start); a mirroring
    // transform's triangles are wound the other way, and gl_FrontFacing follows this
    virtual void frontFace(bool clockwise) = 0;
    virtual void scissor(int x, int y, int w, int h) = 0;   // w < 0: none
    virtual void draw(int first, int count) = 0;
    virtual void drawIndexed(int first, int count, int baseVertex = 0) = 0;
    // The same few vertices drawn over and over, each copy with its own attributes (VertexAttr::instance) out of the
    // instances' buffer: copies firstInstance .. firstInstance + copies - 1
    virtual void instances(Buffer b) = 0;
    virtual void drawInstanced(int first, int count, int firstInstance, int copies) = 0;

    // ---- outside a pass
    // a colour texture's (none: the screen's last frame) pixels, RGBA8, rows from the bottom
    virtual bool readPixels(Texture t, std::vector<uint8_t>& rgba, int& width, int& height) = 0;
    virtual void finish() = 0;   // everything asked of it done

    // helpers
    void uniform1(const char* n, float a) { uniform(n, &a, 1); }
    void uniform3(const char* n, float a, float b, float c) { const float v[3] = {a, b, c}; uniform(n, v, 3); }
    void uniform4(const char* n, float a, float b, float c, float d) { const float v[4] = {a, b, c, d}; uniform(n, v, 4); }
    void uniformMat4(const char* n, const float* m) { uniform(n, m, 16); }   // column major
};

// Vulkan on a window, or with none (pictures only: tests, thumbnails). The window is the program's (GLFW's, Qt's):
// what instance extensions its surface needs, the surface made on the instance (a VkSurfaceKHR as a uint64), and its
// size in pixels.
struct VulkanSetup {
    std::vector<std::string> instanceExtensions;
    std::function<uint64_t(void* instance)> surface;   // empty: no window
    // the surface given back (after the swapchain, before the instance goes); empty: vkDestroySurfaceKHR (Qt's
    // QVulkanInstance destroys the surfaces it made itself)
    std::function<void(void* instance, uint64_t surface)> destroySurface;
    std::function<void(int& w, int& h)> size;
    bool vsync = true;
    bool validation = false;   // Khronos' validation layer, when it is installed
    bool software = false;     // the CPU's (llvmpipe) before a GPU's
    // A device another made and keeps (a host's own renderer: Spatia's): used as it is, never destroyed. It must be
    // Vulkan 1.3 with dynamic rendering, synchronization2 and VK_KHR_push_descriptor; wideLines and anisotropy: whether
    // it has those on. No window (surface is not asked); the host's work and ours go to the same queue, ours first
    // (each frame submitted at endFrame), the host's barrier before it reads what we drew. Handles as void*.
    struct Shared {
        void *instance = nullptr, *physicalDevice = nullptr, *device = nullptr, *queue = nullptr;
        uint32_t queueFamily = 0;
        bool wideLines = false, anisotropy = false;
        // VK_KHR_acceleration_structure, VK_KHR_ray_query (and bufferDeviceAddress) on: Device::rayQueries
        bool rayQuery = false;
    };
    Shared shared;   // (device null: a device of our own)
};
bool vulkanBuilt();   // this build has Vulkan
std::unique_ptr<Device> createVulkan(const VulkanSetup& s, std::string& error);
// What a Vulkan texture of a device is, for a host sharing the device (VulkanSetup::shared) to read it: its VkImage and
// VkImageView (of all of it), as integers; the layout it is kept in (VK_IMAGE_LAYOUT_GENERAL for targets). false: not
// a Vulkan device's, or no such texture.
bool vulkanImage(Device& device, Texture t, uint64_t& image, uint64_t& view, int& layout);
// A Vulkan device's own handles, as another device would share them (VulkanSetup::shared). false: not Vulkan.
bool vulkanHandles(Device& device, VulkanSetup::Shared& out);

// OpenGL 3.3 core, its context the program's and current on the drawing thread: its functions found by getProc, the
// screen being the framebuffer `screen` gives (Qt's widget has its own), its size; the program swaps.
struct GLSetup {
    std::function<void*(const char* name)> getProc;
    std::function<unsigned()> screen;   // empty: 0
    std::function<void(int& w, int& h)> size;
};
std::unique_ptr<Device> createOpenGL(const GLSetup& s, std::string& error);

} // namespace animus::gpu
