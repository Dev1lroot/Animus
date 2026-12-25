// SPDX-License-Identifier: AGPL-3.0-or-later
// render/Gpu.h on Vulkan 1.3: dynamic rendering, synchronization2, push descriptors; memory through AMD's
// VulkanMemoryAllocator (MIT licence).
//
// How it keeps Gpu.h's promises:
//   - two frames in flight, each with its command buffers (uploads first, then drawing), its uniforms' ring and what it
//     must free once the GPU is done with it; a buffer or texture given new contents while a frame reads it is a new
//     one (buffers) or written after a barrier (textures)
//   - the screen is a colour and a depth image of the device's own, drawn as any texture is and blitted onto the
//     swapchain's image, turned the right way up, when the frame ends: so every picture lies as OpenGL's (its first row
//     at the bottom) and faces wind as they do there
//   - textures drawn into are kept in the GENERAL layout; others in SHADER_READ_ONLY_OPTIMAL once given pixels; a
//     barrier between passes makes what one drew there for the next
#include "render/Gpu.h"

#ifdef ANIMUS_VULKAN
#include "render/GpuShader.h"

#ifndef ANIMUS_NO_VMA_IMPLEMENTATION   // (a host that compiles VMA itself: Spatia)
#define VMA_IMPLEMENTATION
#endif
#define VMA_STATIC_VULKAN_FUNCTIONS 1
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#include <vulkan/vulkan.h>
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wparentheses"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#include <vk_mem_alloc.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <unordered_map>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"   // (Vulkan's structures: sType given, the rest zero)
#endif

namespace animus::gpu {

bool vulkanBuilt() { return true; }

namespace {

constexpr int kFrames = 2;

VkFormat vkFormat(Format f) {
    switch (f) {
    case Format::RGBA8: return VK_FORMAT_R8G8B8A8_UNORM;
    case Format::R8: return VK_FORMAT_R8_UNORM;
    case Format::RG8: return VK_FORMAT_R8G8_UNORM;
    case Format::RGBA16F: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case Format::R32F: return VK_FORMAT_R32_SFLOAT;
    case Format::RGBA32F: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case Format::Depth32F: return VK_FORMAT_D32_SFLOAT;
    default: return VK_FORMAT_UNDEFINED;
    }
}
VkCompareOp vkCompare(Compare c) {
    static const VkCompareOp ops[] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_LESS_OR_EQUAL, VK_COMPARE_OP_EQUAL,
                                      VK_COMPARE_OP_GREATER, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS};
    return ops[int(c)];
}
VkCullModeFlags vkCull(Cull c) { return c == Cull::Back ? VK_CULL_MODE_BACK_BIT : c == Cull::Front ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_NONE; }
int mipLevels(int w, int h) {
    int n = 1;
    while ((w > 1 || h > 1) && n < 16) w = std::max(1, w / 2), h = std::max(1, h / 2), ++n;
    return n;
}
std::string vkError(const char* what, VkResult r) { return std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")"; }

struct Buf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    size_t size = 0;
    bool index = false;
};
struct Tex {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkImageView view = VK_NULL_HANDLE;                // all of it (2D, or the array)
    std::vector<VkImageView> layerViews;              // a target array's layers, each drawn into
    VkImageView attachView = VK_NULL_HANDLE;          // a target's level 0 (2D)
    TextureDesc desc;
    VkFormat format = VK_FORMAT_UNDEFINED;
    int mips = 1;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool depth = false;
};
struct Pipe {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    PipelineDesc desc;
    CompiledShader shader;
    std::unordered_map<std::string, size_t> uniformAt, samplerAt;
    std::vector<uint8_t> block;   // the uniforms' values
    bool dirty = true;
    VkDeviceSize blockOffset = 0;   // where the values last went in the frame's ring
    VkBuffer blockBuffer = VK_NULL_HANDLE;
    struct Bound {
        Texture tex;
        Sampler sampler;
    };
    std::vector<Bound> textures;   // by samplerAt
    std::vector<Accel> accels;     // by shader.accels
};
struct AccelRec {   // a ray-traced mesh or scene: its structure, the buffer it lives in
    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    VkDeviceAddress address = 0;
};
struct Frame {
    VkCommandBuffer upload = VK_NULL_HANDLE, draw = VK_NULL_HANDLE;
    bool uploading = false, drawing = false;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
    std::vector<std::function<void()>> garbage;
    // the staging buffers of its uploads (freed with the garbage, or sooner: flushUploads), and their bytes
    std::vector<std::function<void()>> staging;
    VkDeviceSize staged = 0;
    // the uniforms' ring
    VkBuffer ring = VK_NULL_HANDLE;
    VmaAllocation ringAlloc = nullptr;
    uint8_t* ringPtr = nullptr;
    VkDeviceSize ringSize = 0, ringUsed = 0;
};

class VulkanDevice final : public Device {
public:
    ~VulkanDevice() override;
    bool init(const VulkanSetup& s, std::string& error);
    void handles(VulkanSetup::Shared& o) const {
        o.instance = instance_, o.physicalDevice = gpu_, o.device = device_, o.queue = queue_;
        o.queueFamily = family_, o.wideLines = wideLines_, o.anisotropy = anisotropy_, o.rayQuery = rayQuery_;
    }
    bool imageOf(Texture h, uint64_t& image, uint64_t& view, int& layout) {
        auto it = texs_.find(h.id);
        if (it == texs_.end()) return false;
        image = uint64_t(it->second.image), view = uint64_t(it->second.view), layout = int(it->second.layout);
        return true;
    }

    Backend backend() const override { return Backend::Vulkan; }
    std::string description() const override { return desc_; }

    Buffer createBuffer(const void* data, size_t bytes, bool index) override;
    void updateBuffer(Buffer b, const void* data, size_t bytes) override;
    void destroy(Buffer b) override;
    Texture createTexture(const TextureDesc& d, const void* pixels) override;
    void updateTexture(Texture t, const void* pixels, int layer, int x, int y, int w, int h) override;
    void destroy(Texture t) override;
    int maxSamples() const override { return maxSamples_; }
    void screenSize(int& w, int& h) const override { w = screenW_, h = screenH_; }
    void surfaceLost() override {
        if (!surface_) return;
        vkDeviceWaitIdle(device_);
        destroySwapchain();
        surface_ = VK_NULL_HANDLE;
    }
    TextureDesc describe(Texture t) const override {
        auto it = texs_.find(t.id);
        return it != texs_.end() ? it->second.desc : TextureDesc();
    }
    Pipeline createPipeline(const PipelineDesc& d, std::string& error) override;
    void destroy(Pipeline p) override;

    bool beginFrame(int& width, int& height) override;
    void endFrame() override;
    void beginPass(const Pass& p) override;
    void endPass() override;
    void bind(Pipeline p) override;
    void vertices(Buffer b, size_t offset) override;
    void indices(Buffer b) override;
    void uniform(const char* name, const float* v, int floats, int count, int first) override;
    void uniformInt(const char* name, int v) override;
    void texture(const char* name, Texture t, const Sampler& s) override;
    bool rayQueries() const override { return rayQuery_; }
    Accel createMeshAccel(const float* triangles, size_t count) override;
    Accel createSceneAccel(const std::vector<AccelInstance>& instances) override;
    void destroy(Accel a) override;
    void accel(const char* name, Accel scene) override;
    void cull(Cull c) override;
    void depthBias(float constant, float slope) override;
    void frontFace(bool clockwise) override;
    void scissor(int x, int y, int w, int h) override;
    void draw(int first, int count) override;
    void drawIndexed(int first, int count, int baseVertex) override;
    void instances(Buffer b) override;
    void drawInstanced(int first, int count, int firstInstance, int copies) override;
    bool readPixels(Texture t, std::vector<uint8_t>& rgba, int& width, int& height) override;
    void finish() override;

private:
    VkCommandBuffer uploadCmd();
    void submitAndWait();   // what is recorded, outside a frame: done
    void beginDraw();       // the frame's drawing commands begun (outside a frame: a frame of its own)
    void collect(Frame& f);
    void later(std::function<void()> f) { frames_[cur_].garbage.push_back(std::move(f)); }
    void transition(VkCommandBuffer cmd, Tex& t, VkImageLayout to);
    void barrierAll(VkCommandBuffer cmd);
    bool makeScreen(int w, int h);
    bool makeSwapchain(std::string& error);
    void destroySwapchain();
    VkSampler sampler(const Sampler& s, bool shadow);
    bool flushDraw();   // the bound pipeline's uniforms and textures pushed; false: it cannot draw
    void* stage(VkDeviceSize bytes, VkBuffer& buffer);   // a staging buffer for this frame, mapped
    void flushUploads();   // the uploads recorded so far: sent, done, and their staging buffers freed
    void genMips(VkCommandBuffer cmd, Tex& t);

    VulkanSetup setup_;
    bool owned_ = true;   // (the device and instance ours; false: VulkanSetup::shared's)
    bool initShared(std::string& error);
    bool finishInit(std::string& error);
    std::string desc_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice gpu_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t family_ = 0;
    VmaAllocator vma_ = nullptr;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    PFN_vkCmdPushDescriptorSetKHR pushDescriptors_ = nullptr;
    bool wideLines_ = false, anisotropy_ = false;
    // ray queries (Device::rayQueries)
    bool rayQuery_ = false;
    VkDeviceSize scratchAlign_ = 256;
    std::unordered_map<uint32_t, AccelRec> accels_;
    Accel emptyScene_;   // (bound where a shader traces and nothing was given)
    PFN_vkGetAccelerationStructureBuildSizesKHR asSizes_ = nullptr;
    PFN_vkCreateAccelerationStructureKHR asCreate_ = nullptr;
    PFN_vkDestroyAccelerationStructureKHR asDestroy_ = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR asBuild_ = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR asAddress_ = nullptr;
    bool loadRayQueries();
    VkBuffer hostBuffer(const void* data, VkDeviceSize bytes, VkBufferUsageFlags usage, VmaAllocation& alloc);
    Accel buildAccel(VkAccelerationStructureTypeKHR type, const VkAccelerationStructureGeometryKHR& geom, uint32_t primitives);
    std::map<std::pair<std::string, std::string>, CompiledShader> compiled_;   // by vertex and fragment source
    float maxAniso_ = 1;
    int maxSamples_ = 1;

    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D swapExtent_{0, 0};
    std::vector<VkImage> swapImages_;
    std::vector<VkSemaphore> swapDone_;   // per swapchain image: drawn, may be shown
    uint32_t swapIndex_ = 0;
    bool swapAcquired_ = false;
    Texture screenColor_, screenDepth_;
    int screenW_ = 0, screenH_ = 0;

    Frame frames_[kFrames];
    int cur_ = 0;
    bool inFrame_ = false;
    uint64_t frameCount_ = 0;

    std::unordered_map<uint32_t, Buf> bufs_;
    std::unordered_map<uint32_t, Tex> texs_;
    std::unordered_map<uint32_t, Pipe> pipes_;
    uint32_t next_ = 1;
    std::map<std::tuple<int, int, int, bool, bool>, VkSampler> samplers_;

    // in a pass
    bool inPass_ = false;
    Pass pass_;
    Pipe* bound_ = nullptr;
    int passW_ = 0, passH_ = 0;
    VkBuffer indexBuffer_ = VK_NULL_HANDLE;
};

VulkanDevice::~VulkanDevice() {
    if (!device_ && !owned_) return;
    if (!device_) {
        if (surface_ && setup_.destroySurface) setup_.destroySurface(instance_, uint64_t(surface_));
        else if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
        if (instance_) vkDestroyInstance(instance_, nullptr);
        return;
    }
    vkDeviceWaitIdle(device_);
    for (Frame& f : frames_) collect(f);
    for (auto& [id, p] : pipes_) {
        vkDestroyPipeline(device_, p.pipeline, nullptr);
        vkDestroyPipelineLayout(device_, p.layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, p.setLayout, nullptr);
    }
    for (auto& [id, b] : bufs_) vmaDestroyBuffer(vma_, b.buffer, b.alloc);
    for (auto& [id, a] : accels_) asDestroy_(device_, a.as, nullptr), vmaDestroyBuffer(vma_, a.buffer, a.alloc);
    for (auto& [id, t] : texs_) {
        for (VkImageView v : t.layerViews) vkDestroyImageView(device_, v, nullptr);
        if (t.attachView) vkDestroyImageView(device_, t.attachView, nullptr);
        vkDestroyImageView(device_, t.view, nullptr);
        vmaDestroyImage(vma_, t.image, t.alloc);
    }
    for (auto& [k, s] : samplers_) vkDestroySampler(device_, s, nullptr);
    for (Frame& f : frames_) {
        if (f.ring) vmaDestroyBuffer(vma_, f.ring, f.ringAlloc);
        vkDestroyFence(device_, f.fence, nullptr);
        vkDestroySemaphore(device_, f.acquired, nullptr);
    }
    destroySwapchain();
    vkDestroyCommandPool(device_, pool_, nullptr);
    vmaDestroyAllocator(vma_);
    if (!owned_) return;   // (the device and the instance are the host's)
    vkDestroyDevice(device_, nullptr);
    if (surface_) {
        if (setup_.destroySurface) setup_.destroySurface(instance_, uint64_t(surface_));
        else vkDestroySurfaceKHR(instance_, surface_, nullptr);
    }
    vkDestroyInstance(instance_, nullptr);
}

bool VulkanDevice::init(const VulkanSetup& s, std::string& error) {
    setup_ = s;
    if (s.shared.device) return initShared(error);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Animus";
    app.pEngineName = "Animus";
    app.apiVersion = VK_API_VERSION_1_3;
    std::vector<const char*> exts, layers;
    for (const std::string& e : s.instanceExtensions) exts.push_back(e.c_str());
    if (s.validation) {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> have(n);
        vkEnumerateInstanceLayerProperties(&n, have.data());
        for (const VkLayerProperties& l : have)
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = uint32_t(exts.size());
    ici.ppEnabledExtensionNames = exts.data();
    ici.enabledLayerCount = uint32_t(layers.size());
    ici.ppEnabledLayerNames = layers.data();
    if (VkResult r = vkCreateInstance(&ici, nullptr, &instance_); r != VK_SUCCESS) return error = vkError("vkCreateInstance", r), false;
    if (s.surface) {
        surface_ = VkSurfaceKHR(s.surface(instance_));
        if (!surface_) return error = "the window's Vulkan surface could not be made", false;
    }

    // the GPU: Vulkan 1.3 with push descriptors (and the window's surface); a discrete one first (the CPU's if asked)
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(instance_, &n, gpus.data());
    int best = -1;
    for (VkPhysicalDevice g : gpus) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(g, &p);
        if (p.apiVersion < VK_API_VERSION_1_3) continue;
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(g, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> de(ne);
        vkEnumerateDeviceExtensionProperties(g, nullptr, &ne, de.data());
        auto has = [&](const char* e) { return std::any_of(de.begin(), de.end(), [&](const VkExtensionProperties& x) { return std::strcmp(x.extensionName, e) == 0; }); };
        if (!has(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) || (surface_ && !has(VK_KHR_SWAPCHAIN_EXTENSION_NAME))) continue;
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(g, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qs(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(g, &nq, qs.data());
        int fam = -1;
        for (uint32_t q = 0; q < nq && fam < 0; ++q) {
            VkBool32 present = VK_TRUE;
            if (surface_) vkGetPhysicalDeviceSurfaceSupportKHR(g, q, surface_, &present);
            if ((qs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) fam = int(q);
        }
        if (fam < 0) continue;
        const bool cpu = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        if (cpu) score = s.software ? 4 : 0;
        if (score > best) best = score, gpu_ = g, family_ = uint32_t(fam);
    }
    if (!gpu_) return error = "no GPU with Vulkan 1.3 and push descriptors", false;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu_, &props);
    desc_ = std::string("Vulkan ") + std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) +
            ": " + props.deviceName;
    VkPhysicalDeviceFeatures have{};
    vkGetPhysicalDeviceFeatures(gpu_, &have);
    wideLines_ = have.wideLines, anisotropy_ = have.samplerAnisotropy;
    maxAniso_ = props.limits.maxSamplerAnisotropy;
    {   // the most samples a target may have, colour and depth alike
        const VkSampleCountFlags both = props.limits.framebufferColorSampleCounts & props.limits.framebufferDepthSampleCounts;
        maxSamples_ = (both & VK_SAMPLE_COUNT_8_BIT) ? 8 : (both & VK_SAMPLE_COUNT_4_BIT) ? 4 : (both & VK_SAMPLE_COUNT_2_BIT) ? 2 : 1;
    }

    const float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f13;
    f2.features.wideLines = have.wideLines;
    f2.features.samplerAnisotropy = have.samplerAnisotropy;
    f2.features.fillModeNonSolid = have.fillModeNonSolid;
    std::vector<const char*> dexts = {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
    if (surface_) dexts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    // ray queries, where the GPU has them (and ANIMUS_NO_RAY_QUERY does not say otherwise)
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR fas{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR frq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(gpu_, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> de(ne);
        vkEnumerateDeviceExtensionProperties(gpu_, nullptr, &ne, de.data());
        auto has = [&](const char* e) { return std::any_of(de.begin(), de.end(), [&](const VkExtensionProperties& x) { return std::strcmp(x.extensionName, e) == 0; }); };
        if (!std::getenv("ANIMUS_NO_RAY_QUERY") && has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && has(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
            has(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
            VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceAccelerationStructureFeaturesKHR qas{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
            VkPhysicalDeviceRayQueryFeaturesKHR qrq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
            q12.pNext = &qas, qas.pNext = &qrq;
            VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            q.pNext = &q12;
            vkGetPhysicalDeviceFeatures2(gpu_, &q);
            if (q12.bufferDeviceAddress && qas.accelerationStructure && qrq.rayQuery) {
                f12.bufferDeviceAddress = VK_TRUE;
                fas.accelerationStructure = VK_TRUE;
                frq.rayQuery = VK_TRUE;
                f13.pNext = &f12, f12.pNext = &fas, fas.pNext = &frq;
                dexts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
                dexts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
                dexts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
                rayQuery_ = true;
            }
        }
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(dexts.size());
    dci.ppEnabledExtensionNames = dexts.data();
    if (VkResult r = vkCreateDevice(gpu_, &dci, nullptr, &device_); r != VK_SUCCESS) return error = vkError("vkCreateDevice", r), false;
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    pushDescriptors_ = PFN_vkCmdPushDescriptorSetKHR(vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));

    return finishInit(error);
}

// a device another made (VulkanSetup::shared): used, never destroyed
bool VulkanDevice::initShared(std::string& error) {
    const VulkanSetup::Shared& sh = setup_.shared;
    if (!sh.instance || !sh.physicalDevice || !sh.device || !sh.queue) return error = "the shared Vulkan device is not all there", false;
    owned_ = false;
    instance_ = VkInstance(sh.instance);
    gpu_ = VkPhysicalDevice(sh.physicalDevice);
    device_ = VkDevice(sh.device);
    queue_ = VkQueue(sh.queue);
    family_ = sh.queueFamily;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu_, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) return error = "the shared device is not Vulkan 1.3", false;
    desc_ = std::string("Vulkan ") + std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) +
            ": " + props.deviceName + " (shared)";
    wideLines_ = sh.wideLines, anisotropy_ = sh.anisotropy;
    maxAniso_ = props.limits.maxSamplerAnisotropy;
    const VkSampleCountFlags both = props.limits.framebufferColorSampleCounts & props.limits.framebufferDepthSampleCounts;
    maxSamples_ = (both & VK_SAMPLE_COUNT_8_BIT) ? 8 : (both & VK_SAMPLE_COUNT_4_BIT) ? 4 : (both & VK_SAMPLE_COUNT_2_BIT) ? 2 : 1;
    pushDescriptors_ = PFN_vkCmdPushDescriptorSetKHR(vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
    if (!pushDescriptors_) return error = "the shared device has no VK_KHR_push_descriptor", false;
    rayQuery_ = sh.rayQuery && !std::getenv("ANIMUS_NO_RAY_QUERY");
    return finishInit(error);
}

// what every device has of its own: the memory allocator, command buffers, fences (and the swapchain, with a window)
bool VulkanDevice::finishInit(std::string& error) {
    VmaAllocatorCreateInfo aci{};
    aci.physicalDevice = gpu_;
    aci.device = device_;
    aci.instance = instance_;
    aci.vulkanApiVersion = VK_API_VERSION_1_3;
    if (rayQuery_ && !loadRayQueries()) rayQuery_ = false;
    if (rayQuery_) aci.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (VkResult r = vmaCreateAllocator(&aci, &vma_); r != VK_SUCCESS) return error = vkError("vmaCreateAllocator", r), false;
    if (rayQuery_) desc_ += " (ray queries)";

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family_;
    vkCreateCommandPool(device_, &pci, nullptr, &pool_);
    for (Frame& f : frames_) {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device_, &cai, &f.upload);
        vkAllocateCommandBuffers(device_, &cai, &f.draw);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(device_, &fci, nullptr, &f.fence);
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device_, &sci, nullptr, &f.acquired);
    }
    if (surface_ && !makeSwapchain(error)) return false;
    return true;
}

// ---- the swapchain and the screen's images

bool VulkanDevice::makeSwapchain(std::string& error) {
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_, surface_, &caps);
    int w = 0, h = 0;
    if (setup_.size) setup_.size(w, h);
    if (caps.currentExtent.width != UINT32_MAX) w = int(caps.currentExtent.width), h = int(caps.currentExtent.height);
    if (w <= 0 || h <= 0) return true;   // (minimised: none till it has a size)
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(nf);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &nf, fmts.data());
    VkSurfaceFormatKHR fmt = fmts.empty() ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : fmts[0];
    for (const VkSurfaceFormatKHR& f : fmts)   // (unorm: the shaders write the colours shown, as OpenGL's window takes them)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) fmt = f;
    uint32_t nm = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_, surface_, &nm, nullptr);
    std::vector<VkPresentModeKHR> modes(nm);
    vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_, surface_, &nm, modes.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!setup_.vsync)
        for (VkPresentModeKHR m : modes)
            if (m == VK_PRESENT_MODE_MAILBOX_KHR || (m == VK_PRESENT_MODE_IMMEDIATE_KHR && mode != VK_PRESENT_MODE_MAILBOX_KHR)) mode = m;
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = std::max(caps.minImageCount, std::min(3u, caps.maxImageCount ? caps.maxImageCount : 3u));
    sci.imageFormat = fmt.format;
    sci.imageColorSpace = fmt.colorSpace;
    sci.imageExtent = {uint32_t(w), uint32_t(h)};
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                                                                           : VkCompositeAlphaFlagBitsKHR(caps.supportedCompositeAlpha & -caps.supportedCompositeAlpha);
    sci.presentMode = mode;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = swapchain_;
    VkSwapchainKHR made = VK_NULL_HANDLE;
    if (VkResult r = vkCreateSwapchainKHR(device_, &sci, nullptr, &made); r != VK_SUCCESS) return error = vkError("vkCreateSwapchainKHR", r), false;
    destroySwapchain();
    swapchain_ = made;
    swapFormat_ = fmt.format;
    swapExtent_ = sci.imageExtent;
    uint32_t ni = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &ni, nullptr);
    swapImages_.resize(ni);
    vkGetSwapchainImagesKHR(device_, swapchain_, &ni, swapImages_.data());
    swapDone_.resize(ni);
    for (VkSemaphore& s : swapDone_) {
        VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device_, &semi, nullptr, &s);
    }
    return true;
}

void VulkanDevice::destroySwapchain() {
    if (!swapchain_) return;
    vkDeviceWaitIdle(device_);
    for (VkSemaphore s : swapDone_) vkDestroySemaphore(device_, s, nullptr);
    swapDone_.clear();
    vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
    swapImages_.clear();
}

bool VulkanDevice::makeScreen(int w, int h) {
    if (screenColor_ && screenW_ == w && screenH_ == h) return true;
    if (screenColor_) destroy(screenColor_), destroy(screenDepth_);
    TextureDesc c;
    c.width = w, c.height = h, c.format = Format::RGBA8, c.target = true;
    screenColor_ = createTexture(c, nullptr);
    c.format = Format::Depth32F;
    screenDepth_ = createTexture(c, nullptr);
    screenW_ = w, screenH_ = h;
    return screenColor_ && screenDepth_;
}

// ---- frames

void VulkanDevice::collect(Frame& f) {
    for (auto& g : f.garbage) g();
    f.garbage.clear();
    for (auto& g : f.staging) g();
    f.staging.clear();
    f.staged = 0;
    f.ringUsed = 0;
}

VkCommandBuffer VulkanDevice::uploadCmd() {
    Frame& f = frames_[cur_];
    if (!f.uploading) {
        if (!inFrame_ && !f.drawing) {   // (outside a frame: this slot's last use done first)
            vkWaitForFences(device_, 1, &f.fence, VK_TRUE, UINT64_MAX);
        }
        vkResetCommandBuffer(f.upload, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(f.upload, &bi);
        f.uploading = true;
    }
    return f.upload;
}

void VulkanDevice::beginDraw() {
    Frame& f = frames_[cur_];
    if (f.drawing) return;
    if (!inFrame_ && !f.uploading) vkWaitForFences(device_, 1, &f.fence, VK_TRUE, UINT64_MAX);   // (a picture of its own: the slot free)
    vkResetCommandBuffer(f.draw, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(f.draw, &bi);
    f.drawing = true;
}

void VulkanDevice::barrierAll(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

void VulkanDevice::transition(VkCommandBuffer cmd, Tex& t, VkImageLayout to) {
    if (t.layout == to) return;
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = t.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = {VkImageAspectFlags(t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, uint32_t(t.mips), 0,
                          uint32_t(std::max(1, t.desc.layers))};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
    t.layout = to;
}

void VulkanDevice::submitAndWait() {
    Frame& f = frames_[cur_];
    std::vector<VkCommandBuffer> cmds;
    if (f.uploading) {
        barrierAll(f.upload);
        vkEndCommandBuffer(f.upload), cmds.push_back(f.upload), f.uploading = false;
    }
    if (f.drawing) vkEndCommandBuffer(f.draw), cmds.push_back(f.draw), f.drawing = false;
    if (!cmds.empty()) {
        vkResetFences(device_, 1, &f.fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = uint32_t(cmds.size());
        si.pCommandBuffers = cmds.data();
        vkQueueSubmit(queue_, 1, &si, f.fence);
    }
    vkQueueWaitIdle(queue_);
    for (Frame& fr : frames_) collect(fr);
}

bool VulkanDevice::beginFrame(int& width, int& height) {
    cur_ = int(frameCount_ % kFrames);
    Frame& f = frames_[cur_];
    if (!f.uploading) vkWaitForFences(device_, 1, &f.fence, VK_TRUE, UINT64_MAX), collect(f);
    int w = 0, h = 0;
    if (setup_.size) setup_.size(w, h);
    swapAcquired_ = false;
    if (!surface_ && setup_.surface && device_) {   // (a window whose surface was lost: its new one, if it has one yet)
        surface_ = VkSurfaceKHR(setup_.surface(instance_));
        VkBool32 present = VK_FALSE;
        if (surface_) vkGetPhysicalDeviceSurfaceSupportKHR(gpu_, family_, surface_, &present);
        if (!present) surface_ = VK_NULL_HANDLE;
        if (!surface_) return false;
    }
    if (surface_) {
        if (!swapchain_ || int(swapExtent_.width) != w || int(swapExtent_.height) != h) {
            std::string err;
            if (w > 0 && h > 0 && !makeSwapchain(err)) return false;
        }
        if (!swapchain_) return false;
        VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, f.acquired, VK_NULL_HANDLE, &swapIndex_);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            std::string err;
            makeSwapchain(err);
            return false;
        }
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return false;
        swapAcquired_ = true;
        w = int(swapExtent_.width), h = int(swapExtent_.height);
    }
    if (w <= 0 || h <= 0) w = std::max(w, 1), h = std::max(h, 1);
    if (!makeScreen(w, h)) return false;
    width = w, height = h;
    inFrame_ = true;
    beginDraw();
    return true;
}

void VulkanDevice::endFrame() {
    if (!inFrame_) return;
    if (inPass_) endPass();
    Frame& f = frames_[cur_];
    beginDraw();
    VkCommandBuffer cmd = f.draw;
    if (swapAcquired_) {   // the screen's image onto the swapchain's, the right way up
        Tex& sc = texs_.at(screenColor_.id);
        barrierAll(cmd);
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = swapImages_[swapIndex_];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = {0, screenH_, 0};
        blit.srcOffsets[1] = {screenW_, 0, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = {0, 0, 0};
        blit.dstOffsets[1] = {int32_t(swapExtent_.width), int32_t(swapExtent_.height), 1};
        vkCmdBlitImage(cmd, sc.image, sc.layout, swapImages_[swapIndex_], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
        b.srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        vkCmdPipelineBarrier2(cmd, &di);
    }
    std::vector<VkCommandBuffer> cmds;
    if (f.uploading) {
        barrierAll(f.upload);
        vkEndCommandBuffer(f.upload), cmds.push_back(f.upload), f.uploading = false;
    }
    vkEndCommandBuffer(f.draw), cmds.push_back(f.draw), f.drawing = false;
    vkResetFences(device_, 1, &f.fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (swapAcquired_) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &f.acquired;
        si.pWaitDstStageMask = &waitStage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &swapDone_[swapIndex_];
    }
    si.commandBufferCount = uint32_t(cmds.size());
    si.pCommandBuffers = cmds.data();
    vkQueueSubmit(queue_, 1, &si, f.fence);
    if (swapAcquired_) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &swapDone_[swapIndex_];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &swapIndex_;
        const VkResult r = vkQueuePresentKHR(queue_, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
            std::string err;
            makeSwapchain(err);
        }
    }
    swapAcquired_ = false;
    inFrame_ = false;
    ++frameCount_;
    cur_ = int(frameCount_ % kFrames);
}

void VulkanDevice::finish() {
    if (inFrame_) return;
    submitAndWait();
}

// ---- resources

void VulkanDevice::flushUploads() {
    Frame& f = frames_[cur_];
    if (!f.uploading) return;
    barrierAll(f.upload);
    vkEndCommandBuffer(f.upload);
    f.uploading = false;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.upload;
    vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue_);
    for (auto& g : f.staging) g();
    f.staging.clear();
    f.staged = 0;
}

void* VulkanDevice::stage(VkDeviceSize bytes, VkBuffer& buffer) {
    // (uploads past kStageFlush in one frame, as a big model's first one has: those so far sent and their staging
    // freed, rather than gigabytes of it held until the frame is done)
    constexpr VkDeviceSize kStageFlush = VkDeviceSize(64) << 20;
    if (frames_[cur_].staged + bytes > kStageFlush) flushUploads();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<VkDeviceSize>(bytes, 4);
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocation alloc;
    VmaAllocationInfo info;
    if (vmaCreateBuffer(vma_, &bci, &aci, &buffer, &alloc, &info) != VK_SUCCESS) return nullptr;
    VmaAllocator vma = vma_;
    VkBuffer b = buffer;
    Frame& f = frames_[cur_];
    f.staging.push_back([vma, b, alloc] { vmaDestroyBuffer(vma, b, alloc); });
    f.staged += bci.size;
    return info.pMappedData;
}

Buffer VulkanDevice::createBuffer(const void* data, size_t bytes, bool index) {
    const uint32_t id = next_++;
    Buf& b = bufs_[id];
    b.index = index;
    updateBuffer({id}, data, bytes);
    return {id};
}

void VulkanDevice::updateBuffer(Buffer h, const void* data, size_t bytes) {
    auto it = bufs_.find(h.id);
    if (it == bufs_.end()) return;
    Buf& b = it->second;
    if (b.buffer) {   // (a frame may be reading it: a new one, the old freed after)
        VmaAllocator vma = vma_;
        VkBuffer old = b.buffer;
        VmaAllocation a = b.alloc;
        later([vma, old, a] { vmaDestroyBuffer(vma, old, a); });
        b.buffer = VK_NULL_HANDLE;
    }
    b.size = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<size_t>(bytes, 4);
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | (b.index ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT : VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(vma_, &bci, &aci, &b.buffer, &b.alloc, nullptr) != VK_SUCCESS) return;
    if (data && bytes) {
        VkBuffer staging;
        void* p = stage(bytes, staging);
        if (!p) return;
        std::memcpy(p, data, bytes);
        VkBufferCopy c{0, 0, bytes};
        vkCmdCopyBuffer(uploadCmd(), staging, b.buffer, 1, &c);
    }
}

void VulkanDevice::destroy(Buffer h) {
    auto it = bufs_.find(h.id);
    if (it == bufs_.end()) return;
    VmaAllocator vma = vma_;
    VkBuffer b = it->second.buffer;
    VmaAllocation a = it->second.alloc;
    if (b) later([vma, b, a] { vmaDestroyBuffer(vma, b, a); });
    bufs_.erase(it);
}

Texture VulkanDevice::createTexture(const TextureDesc& d, const void* pixels) {
    Tex t;
    t.desc = d;
    t.desc.width = std::max(1, d.width), t.desc.height = std::max(1, d.height);
    t.format = vkFormat(d.format);
    t.depth = d.format == Format::Depth32F;
    t.desc.samples = d.target && d.layers == 0 ? std::clamp(d.samples, 1, maxSamples_) : 1;
    while (t.desc.samples & (t.desc.samples - 1)) --t.desc.samples;   // (2, 4 or 8)
    const bool multi = t.desc.samples > 1;
    if (multi) t.desc.mipmaps = false;
    t.mips = t.desc.mipmaps && !t.depth ? mipLevels(t.desc.width, t.desc.height) : 1;
    const uint32_t layers = uint32_t(std::max(1, d.layers));
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = t.format;
    ici.extent = {uint32_t(t.desc.width), uint32_t(t.desc.height), 1};
    ici.mipLevels = uint32_t(t.mips);
    ici.arrayLayers = layers;
    ici.samples = VkSampleCountFlagBits(t.desc.samples);
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = multi ? 0 : VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (d.target) ici.usage |= t.depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(vma_, &ici, &aci, &t.image, &t.alloc, nullptr) != VK_SUCCESS) return {};
    const VkImageAspectFlags aspect = t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = t.image;
    vci.viewType = d.layers > 0 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vci.format = t.format;
    vci.subresourceRange = {aspect, 0, uint32_t(t.mips), 0, layers};
    vkCreateImageView(device_, &vci, nullptr, &t.view);
    if (d.target) {
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.subresourceRange = {aspect, 0, 1, 0, 1};
        if (d.layers > 0)
            for (uint32_t l = 0; l < layers; ++l) {
                vci.subresourceRange.baseArrayLayer = l;
                VkImageView v;
                vkCreateImageView(device_, &vci, nullptr, &v);
                t.layerViews.push_back(v);
            }
        else
            vkCreateImageView(device_, &vci, nullptr, &t.attachView);
    }
    const uint32_t id = next_++;
    Tex& in = texs_[id] = t;
    VkCommandBuffer cmd = uploadCmd();
    transition(cmd, in, d.target ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (pixels)
        for (uint32_t l = 0; l < layers; ++l)
            updateTexture({id}, static_cast<const uint8_t*>(pixels) + size_t(l) * formatBytes(d.format) * size_t(t.desc.width) * size_t(t.desc.height), int(l), 0, 0, -1, -1);
    else if (!d.target) {   // (nothing in it yet: clear, so it reads as black, not as what memory held)
        transition(cmd, in, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue cv{};
        VkImageSubresourceRange r{aspect, 0, uint32_t(t.mips), 0, layers};
        vkCmdClearColorImage(cmd, in.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &r);
        transition(cmd, in, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    return {id};
}

void VulkanDevice::genMips(VkCommandBuffer cmd, Tex& t) {
    if (t.mips <= 1) return;
    const uint32_t layers = uint32_t(std::max(1, t.desc.layers));
    int w = t.desc.width, h = t.desc.height;
    for (int m = 1; m < t.mips; ++m) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = t.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m - 1), 1, 0, layers};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &di);
        const int nw = std::max(1, w / 2), nh = std::max(1, h / 2);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m - 1), 0, layers};
        blit.srcOffsets[1] = {w, h, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, layers};
        blit.dstOffsets[1] = {nw, nh, 1};
        vkCmdBlitImage(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        w = nw, h = nh;
    }
    // (all levels but the last are TRANSFER_SRC now: all to TRANSFER_DST, as transition() takes them)
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, uint32_t(t.mips - 1), 0, layers};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

void VulkanDevice::updateTexture(Texture h, const void* pixels, int layer, int x, int y, int w, int hh) {
    auto it = texs_.find(h.id);
    if (it == texs_.end() || !pixels || it->second.desc.samples > 1) return;
    Tex& t = it->second;
    if (w < 0) w = t.desc.width - x;
    if (hh < 0) hh = t.desc.height - y;
    if (w <= 0 || hh <= 0 || x < 0 || y < 0 || x + w > t.desc.width || y + hh > t.desc.height || layer < 0 || layer >= std::max(1, t.desc.layers)) return;
    const size_t bytes = formatBytes(t.desc.format) * size_t(w) * size_t(hh);
    VkBuffer staging;
    void* p = stage(bytes, staging);
    if (!p) return;
    std::memcpy(p, pixels, bytes);
    VkCommandBuffer cmd = uploadCmd();
    const VkImageLayout back = t.layout;
    transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{};
    c.imageSubresource = {VkImageAspectFlags(t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, uint32_t(layer), 1};
    c.imageOffset = {x, y, 0};
    c.imageExtent = {uint32_t(w), uint32_t(hh), 1};
    vkCmdCopyBufferToImage(cmd, staging, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    genMips(cmd, t);
    transition(cmd, t, back == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void VulkanDevice::destroy(Texture h) {
    auto it = texs_.find(h.id);
    if (it == texs_.end()) return;
    Tex t = it->second;
    texs_.erase(it);
    VkDevice dev = device_;
    VmaAllocator vma = vma_;
    later([dev, vma, t] {
        for (VkImageView v : t.layerViews) vkDestroyImageView(dev, v, nullptr);
        if (t.attachView) vkDestroyImageView(dev, t.attachView, nullptr);
        vkDestroyImageView(dev, t.view, nullptr);
        vmaDestroyImage(vma, t.image, t.alloc);
    });
}

VkSampler VulkanDevice::sampler(const Sampler& s, bool shadow) {
    const bool compare = s.compare || shadow;
    const auto key = std::make_tuple(int(s.filter), int(s.wrap), int(s.anisotropy * 4), compare, false);
    if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = s.filter == Filter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    sci.minFilter = sci.magFilter;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.maxLod = s.filter == Filter::Mipmap ? VK_LOD_CLAMP_NONE : 0.0f;
    const VkSamplerAddressMode mode = s.wrap == Wrap::Repeat ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = mode;
    if (anisotropy_ && s.anisotropy > 1 && s.filter == Filter::Mipmap) sci.anisotropyEnable = VK_TRUE, sci.maxAnisotropy = std::min(s.anisotropy, maxAniso_);
    if (compare) sci.compareEnable = VK_TRUE, sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkSampler out = VK_NULL_HANDLE;
    vkCreateSampler(device_, &sci, nullptr, &out);
    samplers_[key] = out;
    return out;
}

Pipeline VulkanDevice::createPipeline(const PipelineDesc& d, std::string& error) {
    Pipe p;
    p.desc = d;
    {   // (the same shaders in another pipeline's state: compiled once)
        auto key = std::make_pair(d.vertex, d.fragment);
        auto c = compiled_.find(key);
        if (c == compiled_.end()) {
            CompiledShader cs;
            if (!compileShader(d.vertex, d.fragment, cs, error)) return {};
            if (compiled_.size() > 256) compiled_.clear();
            c = compiled_.emplace(std::move(key), std::move(cs)).first;
        }
        p.shader = c->second;
    }
    for (size_t i = 0; i < p.shader.uniforms.size(); ++i) p.uniformAt[p.shader.uniforms[i].name] = i;
    for (size_t i = 0; i < p.shader.samplers.size(); ++i) p.samplerAt[p.shader.samplers[i].name] = i;
    p.block.assign(p.shader.blockSize, 0);
    p.textures.resize(p.shader.samplers.size());

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    if (p.shader.blockSize) bindings.push_back({0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    for (const ShaderSampler& s : p.shader.samplers)
        bindings.push_back({s.binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    if (!p.shader.accels.empty() && !rayQuery_) return error = "this GPU has no ray queries", Pipeline{};
    for (const ShaderAccel& a : p.shader.accels)
        bindings.push_back({a.binding, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr});
    p.accels.resize(p.shader.accels.size());
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    dl.bindingCount = uint32_t(bindings.size());
    dl.pBindings = bindings.data();
    vkCreateDescriptorSetLayout(device_, &dl, nullptr, &p.setLayout);
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &p.setLayout;
    vkCreatePipelineLayout(device_, &pl, nullptr, &p.layout);

    VkShaderModule mods[2];
    const std::vector<uint32_t>* code[2] = {&p.shader.vertex, &p.shader.fragment};
    for (int i = 0; i < 2; ++i) {
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = code[i]->size() * 4;
        mci.pCode = code[i]->data();
        vkCreateShaderModule(device_, &mci, nullptr, &mods[i]);
    }
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT, stages[0].module = mods[0], stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT, stages[1].module = mods[1], stages[1].pName = "main";

    const VkVertexInputBindingDescription vb[2] = {{0, uint32_t(std::max(d.stride, 4)), VK_VERTEX_INPUT_RATE_VERTEX},
                                                   {1, uint32_t(std::max(d.instanceStride, 4)), VK_VERTEX_INPUT_RATE_INSTANCE}};
    std::vector<VkVertexInputAttributeDescription> attrs;
    for (const VertexAttr& a : d.attrs)
        for (const ShaderInput& in : p.shader.inputs)
            if (in.name == a.name) {
                static const VkFormat fmts[] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT,
                                                VK_FORMAT_R32G32B32A32_SFLOAT};
                attrs.push_back({in.location, a.instance ? 1u : 0u, fmts[std::clamp(a.floats, 1, 4)], uint32_t(a.offset)});
            }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = d.attrs.empty() ? 0 : d.instanceStride > 0 ? 2 : 1;
    vi.pVertexBindingDescriptions = vb;
    vi.vertexAttributeDescriptionCount = uint32_t(attrs.size());
    vi.pVertexAttributeDescriptions = attrs.data();
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = d.topology == Topology::Lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                  : d.topology == Topology::Points ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                                   : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1, vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = vkCull(d.cull);
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;   // (Vulkan's area has the other sign: unflipped, OpenGL's counter-clockwise front is this)
    rs.depthBiasEnable = d.depthBias;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    int samples = std::clamp(d.samples, 1, maxSamples_);
    while (samples & (samples - 1)) --samples;   // (as a target's: 1, 2, 4 or 8)
    ms.rasterizationSamples = VkSampleCountFlagBits(samples);
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = d.depthTest && d.depth != Format::None;
    ds.depthWriteEnable = d.depthWrite && d.depth != Format::None;
    ds.depthCompareOp = vkCompare(d.depthCompare);
    VkPipelineColorBlendAttachmentState cb{};
    cb.colorWriteMask = d.colorWrite ? 0xF : 0;
    if (d.blend != Blend::None) {
        cb.blendEnable = VK_TRUE;
        cb.colorBlendOp = cb.alphaBlendOp = VK_BLEND_OP_ADD;
        switch (d.blend) {
        case Blend::Alpha:
            cb.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, cb.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cb.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, cb.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            break;
        case Blend::Premultiplied:
            cb.srcColorBlendFactor = VK_BLEND_FACTOR_ONE, cb.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cb.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, cb.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            break;
        case Blend::Additive:
            cb.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, cb.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cb.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO, cb.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        case Blend::Multiply:
            cb.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR, cb.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            cb.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO, cb.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        default: break;
        }
    }
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = d.color != Format::None ? 1 : 0;
    cbs.pAttachments = &cb;
    std::vector<VkDynamicState> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_DEPTH_BIAS,
                                         VK_DYNAMIC_STATE_FRONT_FACE};
    if (wideLines_) dyn.push_back(VK_DYNAMIC_STATE_LINE_WIDTH);
    VkPipelineDynamicStateCreateInfo dys{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dys.dynamicStateCount = uint32_t(dyn.size());
    dys.pDynamicStates = dyn.data();
    const VkFormat colorFmt = vkFormat(d.color);
    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rci.colorAttachmentCount = d.color != Format::None ? 1 : 0;
    rci.pColorAttachmentFormats = &colorFmt;
    rci.depthAttachmentFormat = vkFormat(d.depth);
    VkGraphicsPipelineCreateInfo gci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gci.pNext = &rci;
    gci.stageCount = 2;
    gci.pStages = stages;
    gci.pVertexInputState = &vi;
    gci.pInputAssemblyState = &ia;
    gci.pViewportState = &vp;
    gci.pRasterizationState = &rs;
    gci.pMultisampleState = &ms;
    gci.pDepthStencilState = &ds;
    gci.pColorBlendState = &cbs;
    gci.pDynamicState = &dys;
    gci.layout = p.layout;
    const VkResult r = vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gci, nullptr, &p.pipeline);
    vkDestroyShaderModule(device_, mods[0], nullptr);
    vkDestroyShaderModule(device_, mods[1], nullptr);
    if (r != VK_SUCCESS) {
        vkDestroyPipelineLayout(device_, p.layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, p.setLayout, nullptr);
        error = vkError("vkCreateGraphicsPipelines", r);
        return {};
    }
    const uint32_t id = next_++;
    pipes_[id] = std::move(p);
    return {id};
}

void VulkanDevice::destroy(Pipeline h) {
    auto it = pipes_.find(h.id);
    if (it == pipes_.end()) return;
    if (bound_ == &it->second) bound_ = nullptr;
    VkDevice dev = device_;
    VkPipeline p = it->second.pipeline;
    VkPipelineLayout l = it->second.layout;
    VkDescriptorSetLayout s = it->second.setLayout;
    later([dev, p, l, s] {
        vkDestroyPipeline(dev, p, nullptr);
        vkDestroyPipelineLayout(dev, l, nullptr);
        vkDestroyDescriptorSetLayout(dev, s, nullptr);
    });
    pipes_.erase(it);
}

// ---- passes and draws

void VulkanDevice::beginPass(const Pass& p) {
    if (!inFrame_) {   // (a picture without a window: a frame of its own, ended by finish())
        beginDraw();
    }
    if (inPass_) endPass();
    Frame& f = frames_[cur_];
    beginDraw();
    VkCommandBuffer cmd = f.draw;
    barrierAll(cmd);
    pass_ = p;
    Texture ct = p.color, dt = p.depth;
    if (!ct && !dt) ct = screenColor_, dt = screenDepth_;   // (the screen; a depth texture alone: no colour)
    Tex* c = ct ? &texs_.at(ct.id) : nullptr;
    Tex* d = dt ? &texs_.at(dt.id) : nullptr;
    if (!p.color && !p.depth && !screenColor_) return;
    if (c && !c->desc.target) c = nullptr;
    if (d && !d->desc.target) d = nullptr;
    const Tex* size = c ? c : d;
    if (!size) return;
    passW_ = size->desc.width, passH_ = size->desc.height;
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    auto viewOf = [&](Tex& t) { return t.desc.layers > 0 ? t.layerViews.at(size_t(std::clamp(p.layer, 0, t.desc.layers - 1))) : t.attachView; };
    if (c) {
        transition(cmd, *c, VK_IMAGE_LAYOUT_GENERAL);
        ca.imageView = viewOf(*c);
        ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca.loadOp = p.clearColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        std::copy(p.clear, p.clear + 4, ca.clearValue.color.float32);
        // (multisampled: averaged into another target, or the screen, at the pass's end)
        Texture rt = p.resolve ? p.resolve : p.resolveScreen ? screenColor_ : Texture{};
        if (c->desc.samples > 1 && rt) {
            Tex& r = texs_.at(rt.id);
            if (r.desc.target && r.desc.samples == 1 && r.desc.width == c->desc.width && r.desc.height == c->desc.height && r.format == c->format) {
                transition(cmd, r, VK_IMAGE_LAYOUT_GENERAL);
                ca.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                ca.resolveImageView = r.desc.layers > 0 ? r.layerViews.at(0) : r.attachView;
                ca.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
        }
    }
    if (d) {
        transition(cmd, *d, VK_IMAGE_LAYOUT_GENERAL);
        da.imageView = viewOf(*d);
        da.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        da.loadOp = p.clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = p.clearDepthTo;
        if (d->desc.samples > 1 && p.resolveDepth) {   // (its first sample: the one way every device has)
            Tex& r = texs_.at(p.resolveDepth.id);
            if (r.desc.target && r.desc.samples == 1 && r.desc.width == d->desc.width && r.desc.height == d->desc.height && r.format == d->format) {
                transition(cmd, r, VK_IMAGE_LAYOUT_GENERAL);
                da.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
                da.resolveImageView = r.desc.layers > 0 ? r.layerViews.at(0) : r.attachView;
                da.resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
        }
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {uint32_t(passW_), uint32_t(passH_)}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = c ? 1 : 0;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = d ? &da : nullptr;
    vkCmdBeginRendering(cmd, &ri);
    inPass_ = true;
    int vx = 0, vy = 0, vw = passW_, vh = passH_;
    if (p.viewport[2] > 0) vx = p.viewport[0], vy = p.viewport[1], vw = p.viewport[2], vh = p.viewport[3];
    // (no flip: NDC y = -1 is the first row, as in OpenGL's textures; the screen is turned when shown)
    VkViewport v{float(vx), float(vy), float(vw), float(vh), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &v);
    VkRect2D sc{{0, 0}, {uint32_t(passW_), uint32_t(passH_)}};
    vkCmdSetScissor(cmd, 0, 1, &sc);
    bound_ = nullptr;
}

void VulkanDevice::endPass() {
    if (!inPass_) return;
    vkCmdEndRendering(frames_[cur_].draw);
    inPass_ = false;
    bound_ = nullptr;
}

void VulkanDevice::bind(Pipeline h) {
    auto it = pipes_.find(h.id);
    bound_ = it != pipes_.end() ? &it->second : nullptr;
    if (!bound_ || !inPass_) return;
    VkCommandBuffer cmd = frames_[cur_].draw;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bound_->pipeline);
    vkCmdSetCullMode(cmd, vkCull(bound_->desc.cull));
    vkCmdSetFrontFace(cmd, VK_FRONT_FACE_CLOCKWISE);
    vkCmdSetDepthBias(cmd, bound_->desc.depthBias ? 1.0f : 0.0f, 0, bound_->desc.depthBias ? 1.0f : 0.0f);
    if (wideLines_) vkCmdSetLineWidth(cmd, bound_->desc.lineWidth);
    bound_->dirty = true;
}

void VulkanDevice::vertices(Buffer h, size_t offset) {
    auto it = bufs_.find(h.id);
    if (it == bufs_.end() || !inPass_) return;
    const VkDeviceSize off = offset;
    vkCmdBindVertexBuffers(frames_[cur_].draw, 0, 1, &it->second.buffer, &off);
}

void VulkanDevice::indices(Buffer h) {
    auto it = bufs_.find(h.id);
    if (it == bufs_.end() || !inPass_) return;
    vkCmdBindIndexBuffer(frames_[cur_].draw, it->second.buffer, 0, VK_INDEX_TYPE_UINT32);
}

void VulkanDevice::uniform(const char* name, const float* v, int floats, int count, int first) {
    if (!bound_) return;
    auto it = bound_->uniformAt.find(name);
    if (it == bound_->uniformAt.end()) return;
    const ShaderUniform& u = bound_->shader.uniforms[it->second];
    uint8_t* block = bound_->block.data();
    for (int e = 0; e < count && first + e < u.count; ++e) {
        const float* src = v + size_t(e) * size_t(floats);
        uint8_t* dst = block + u.offset + size_t(first + e) * u.stride;
        if (u.columns > 0) {   // (a matrix: each column 16 bytes apart)
            for (int c = 0; c < u.columns; ++c) {
                const int n = std::min(u.rows, std::max(0, floats - c * u.rows));
                if (n > 0 && dst + c * 16 + n * 4 <= block + bound_->block.size()) std::memcpy(dst + c * 16, src + c * u.rows, size_t(n) * 4);
            }
        } else if (u.integer) {
            for (int k = 0; k < floats; ++k) {
                const int32_t iv = int32_t(src[k]);
                if (dst + k * 4 + 4 <= block + bound_->block.size()) std::memcpy(dst + k * 4, &iv, 4);
            }
        } else if (dst + size_t(floats) * 4 <= block + bound_->block.size()) {
            std::memcpy(dst, src, size_t(floats) * 4);
        }
    }
    bound_->dirty = true;
}

void VulkanDevice::uniformInt(const char* name, int v) {
    const float f = float(v);
    uniform(name, &f, 1, 1, 0);
}

void VulkanDevice::texture(const char* name, Texture t, const Sampler& s) {
    if (!bound_) return;
    auto it = bound_->samplerAt.find(name);
    if (it == bound_->samplerAt.end()) return;
    bound_->textures[it->second] = {t, s};
    bound_->dirty = true;
}

// ---- ray queries

bool VulkanDevice::loadRayQueries() {
    asSizes_ = PFN_vkGetAccelerationStructureBuildSizesKHR(vkGetDeviceProcAddr(device_, "vkGetAccelerationStructureBuildSizesKHR"));
    asCreate_ = PFN_vkCreateAccelerationStructureKHR(vkGetDeviceProcAddr(device_, "vkCreateAccelerationStructureKHR"));
    asDestroy_ = PFN_vkDestroyAccelerationStructureKHR(vkGetDeviceProcAddr(device_, "vkDestroyAccelerationStructureKHR"));
    asBuild_ = PFN_vkCmdBuildAccelerationStructuresKHR(vkGetDeviceProcAddr(device_, "vkCmdBuildAccelerationStructuresKHR"));
    asAddress_ = PFN_vkGetAccelerationStructureDeviceAddressKHR(vkGetDeviceProcAddr(device_, "vkGetAccelerationStructureDeviceAddressKHR"));
    VkPhysicalDeviceAccelerationStructurePropertiesKHR ap{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &ap;
    vkGetPhysicalDeviceProperties2(gpu_, &p2);
    scratchAlign_ = std::max<VkDeviceSize>(ap.minAccelerationStructureScratchOffsetAlignment, 1);
    return asSizes_ && asCreate_ && asDestroy_ && asBuild_ && asAddress_;
}

// a buffer the CPU writes once and a build reads (freed with the frame)
VkBuffer VulkanDevice::hostBuffer(const void* data, VkDeviceSize bytes, VkBufferUsageFlags usage, VmaAllocation& alloc) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<VkDeviceSize>(bytes, 16);
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info;
    VkBuffer b = VK_NULL_HANDLE;
    if (vmaCreateBufferWithAlignment(vma_, &bci, &aci, 16, &b, &alloc, &info) != VK_SUCCESS) return VK_NULL_HANDLE;
    if (bytes) std::memcpy(info.pMappedData, data, size_t(bytes));
    vmaFlushAllocation(vma_, alloc, 0, VK_WHOLE_SIZE);
    return b;
}

static VkDeviceAddress bufferAddress(VkDevice d, VkBuffer b) {
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ai.buffer = b;
    return vkGetBufferDeviceAddress(d, &ai);
}

Accel VulkanDevice::buildAccel(VkAccelerationStructureTypeKHR type, const VkAccelerationStructureGeometryKHR& geom, uint32_t primitives) {
    VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = type;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &geom;
    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    asSizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &primitives, &sz);
    AccelRec r;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz.accelerationStructureSize;
    bci.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(vma_, &bci, &aci, &r.buffer, &r.alloc, nullptr) != VK_SUCCESS) return {};
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = r.buffer;
    ci.size = sz.accelerationStructureSize;
    ci.type = type;
    if (asCreate_(device_, &ci, nullptr, &r.as) != VK_SUCCESS) {
        vmaDestroyBuffer(vma_, r.buffer, r.alloc);
        return {};
    }
    VkBuffer scratch = VK_NULL_HANDLE;
    VmaAllocation scratchAlloc = nullptr;
    bci.size = std::max<VkDeviceSize>(sz.buildScratchSize, 16);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (vmaCreateBufferWithAlignment(vma_, &bci, &aci, scratchAlign_, &scratch, &scratchAlloc, nullptr) != VK_SUCCESS) {
        asDestroy_(device_, r.as, nullptr);
        vmaDestroyBuffer(vma_, r.buffer, r.alloc);
        return {};
    }
    bi.dstAccelerationStructure = r.as;
    bi.scratchData.deviceAddress = bufferAddress(device_, scratch);
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = primitives;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    VkCommandBuffer cmd = uploadCmd();
    barrierAll(cmd);   // (the meshes a scene places built first; what it is built from written)
    asBuild_(cmd, 1, &bi, &ranges);
    barrierAll(cmd);
    VmaAllocator vma = vma_;
    later([vma, scratch, scratchAlloc] { vmaDestroyBuffer(vma, scratch, scratchAlloc); });
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = r.as;
    r.address = asAddress_(device_, &ai);
    const uint32_t id = next_++;
    accels_[id] = r;
    return Accel{id};
}

Accel VulkanDevice::createMeshAccel(const float* triangles, size_t count) {
    if (!rayQuery_ || !triangles || count == 0 || count > (1u << 28)) return {};
    VmaAllocation va = nullptr;
    VkBuffer vb = hostBuffer(triangles, VkDeviceSize(count) * 9 * sizeof(float), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, va);
    if (!vb) return {};
    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& t = g.geometry.triangles;
    t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = bufferAddress(device_, vb);
    t.vertexStride = 3 * sizeof(float);
    t.maxVertex = uint32_t(count * 3 - 1);
    t.indexType = VK_INDEX_TYPE_NONE_KHR;
    const Accel a = buildAccel(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, g, uint32_t(count));
    VmaAllocator vma = vma_;
    later([vma, vb, va] { vmaDestroyBuffer(vma, vb, va); });
    return a;
}

Accel VulkanDevice::createSceneAccel(const std::vector<AccelInstance>& instances) {
    if (!rayQuery_) return {};
    std::vector<VkAccelerationStructureInstanceKHR> in;
    in.reserve(instances.size());
    for (const AccelInstance& i : instances) {
        auto it = accels_.find(i.mesh.id);
        if (it == accels_.end()) continue;
        VkAccelerationStructureInstanceKHR v{};
        std::memcpy(v.transform.matrix, i.transform, sizeof(v.transform.matrix));
        v.instanceCustomIndex = i.custom & 0xFFFFFFu;
        v.mask = 0xFF;
        v.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        v.accelerationStructureReference = it->second.address;
        in.push_back(v);
    }
    VmaAllocation ia = nullptr;
    VkBuffer ib = hostBuffer(in.data(), VkDeviceSize(in.size() * sizeof(VkAccelerationStructureInstanceKHR)),
                             VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, ia);
    if (!ib) return {};
    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    g.geometry.instances.data.deviceAddress = bufferAddress(device_, ib);
    const Accel a = buildAccel(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, g, uint32_t(in.size()));
    VmaAllocator vma = vma_;
    later([vma, ib, ia] { vmaDestroyBuffer(vma, ib, ia); });
    return a;
}

void VulkanDevice::destroy(Accel h) {
    auto it = accels_.find(h.id);
    if (it == accels_.end()) return;
    const AccelRec r = it->second;
    accels_.erase(it);
    VkDevice dev = device_;
    VmaAllocator vma = vma_;
    PFN_vkDestroyAccelerationStructureKHR d = asDestroy_;
    later([dev, vma, d, r] {
        d(dev, r.as, nullptr);
        vmaDestroyBuffer(vma, r.buffer, r.alloc);
    });
}

void VulkanDevice::accel(const char* name, Accel scene) {
    if (!bound_) return;
    for (size_t i = 0; i < bound_->shader.accels.size(); ++i)
        if (bound_->shader.accels[i].name == name) {
            bound_->accels[i] = scene;
            bound_->dirty = true;
        }
}

void VulkanDevice::cull(Cull c) {
    if (inPass_) vkCmdSetCullMode(frames_[cur_].draw, vkCull(c));
}

void VulkanDevice::frontFace(bool clockwise) {   // (Vulkan's sense is the other: see createPipeline)
    if (inPass_) vkCmdSetFrontFace(frames_[cur_].draw, clockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
}

void VulkanDevice::depthBias(float constant, float slope) {
    if (inPass_) vkCmdSetDepthBias(frames_[cur_].draw, constant, 0, slope);
}

void VulkanDevice::scissor(int x, int y, int w, int h) {
    if (!inPass_) return;
    VkRect2D sc{{0, 0}, {uint32_t(passW_), uint32_t(passH_)}};
    if (w >= 0) {
        const int x0 = std::clamp(x, 0, passW_), y0 = std::clamp(y, 0, passH_);
        sc = {{x0, y0}, {uint32_t(std::clamp(x + w, x0, passW_) - x0), uint32_t(std::clamp(y + h, y0, passH_) - y0)}};
    }
    vkCmdSetScissor(frames_[cur_].draw, 0, 1, &sc);
}

bool VulkanDevice::flushDraw() {
    if (!bound_ || !inPass_) return false;
    if (!bound_->dirty) return true;
    Frame& f = frames_[cur_];
    VkCommandBuffer cmd = f.draw;
    std::vector<VkWriteDescriptorSet> writes;
    VkDescriptorBufferInfo bi{};
    if (bound_->shader.blockSize) {
        const VkDeviceSize need = (bound_->shader.blockSize + 255) & ~VkDeviceSize(255);
        if (f.ringUsed + need > f.ringSize) {   // (a bigger ring; the old one freed with the frame)
            if (f.ring) {
                VmaAllocator vma = vma_;
                VkBuffer b = f.ring;
                VmaAllocation a = f.ringAlloc;
                later([vma, b, a] { vmaDestroyBuffer(vma, b, a); });
            }
            f.ringSize = std::max<VkDeviceSize>(f.ringSize * 2, std::max<VkDeviceSize>(need * 64, 1 << 20));
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = f.ringSize;
            bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            VmaAllocationInfo info;
            if (vmaCreateBuffer(vma_, &bci, &aci, &f.ring, &f.ringAlloc, &info) != VK_SUCCESS) return false;
            f.ringPtr = static_cast<uint8_t*>(info.pMappedData);
            f.ringUsed = 0;
        }
        std::memcpy(f.ringPtr + f.ringUsed, bound_->block.data(), bound_->block.size());
        bi.buffer = f.ring, bi.offset = f.ringUsed, bi.range = bound_->shader.blockSize;
        f.ringUsed += need;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &bi;
        writes.push_back(w);
    }
    std::vector<VkDescriptorImageInfo> images(bound_->shader.samplers.size());
    for (size_t i = 0; i < bound_->shader.samplers.size(); ++i) {
        const ShaderSampler& s = bound_->shader.samplers[i];
        const Pipe::Bound& b = bound_->textures[i];
        auto it = texs_.find(b.tex.id);
        if (it == texs_.end() || (it->second.desc.layers > 0) != s.array) {   // (nothing fit bound: a texture of the right kind, black)
            static const uint8_t black[4] = {0, 0, 0, 0};
            const uint32_t key = s.array ? 0xFFFFFFF0u : 0xFFFFFFF1u;
            if (!texs_.count(key)) {
                TextureDesc d;
                d.layers = s.array ? 1 : 0;
                d.format = s.shadow ? Format::Depth32F : Format::RGBA8;
                d.target = s.shadow;
                Texture made = createTexture(d, s.shadow ? nullptr : black);
                texs_[key] = texs_.at(made.id);
                texs_.erase(made.id);
            }
            it = texs_.find(key);
        }
        images[i].sampler = sampler(b.sampler, s.shadow);
        images[i].imageView = it->second.view;
        images[i].imageLayout = it->second.layout == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = s.binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &images[i];
        writes.push_back(w);
    }
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> asw(bound_->shader.accels.size());
    std::vector<VkAccelerationStructureKHR> ash(bound_->shader.accels.size());
    for (size_t i = 0; i < bound_->shader.accels.size(); ++i) {
        auto it = accels_.find(bound_->accels[i].id);
        if (it == accels_.end()) {   // (none given: an empty scene, made once)
            if (!emptyScene_) emptyScene_ = createSceneAccel({});
            it = accels_.find(emptyScene_.id);
            if (it == accels_.end()) return false;
        }
        ash[i] = it->second.as;
        asw[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asw[i].accelerationStructureCount = 1;
        asw[i].pAccelerationStructures = &ash[i];
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.pNext = &asw[i];
        w.dstBinding = bound_->shader.accels[i].binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes.push_back(w);
    }
    if (!writes.empty()) pushDescriptors_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bound_->layout, 0, uint32_t(writes.size()), writes.data());
    bound_->dirty = false;
    return true;
}

void VulkanDevice::draw(int first, int count) {
    if (count <= 0 || !flushDraw()) return;
    vkCmdDraw(frames_[cur_].draw, uint32_t(count), 1, uint32_t(first), 0);
}

void VulkanDevice::drawIndexed(int first, int count, int baseVertex) {
    if (count <= 0 || !flushDraw()) return;
    vkCmdDrawIndexed(frames_[cur_].draw, uint32_t(count), 1, uint32_t(first), baseVertex, 0);
}

void VulkanDevice::instances(Buffer h) {
    auto it = bufs_.find(h.id);
    if (it == bufs_.end() || !inPass_) return;
    const VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(frames_[cur_].draw, 1, 1, &it->second.buffer, &off);
}

void VulkanDevice::drawInstanced(int first, int count, int firstInstance, int copies) {
    if (count <= 0 || copies <= 0 || !flushDraw()) return;
    vkCmdDraw(frames_[cur_].draw, uint32_t(count), uint32_t(copies), uint32_t(first), uint32_t(firstInstance));
}

bool VulkanDevice::readPixels(Texture h, std::vector<uint8_t>& rgba, int& width, int& height) {
    if (inPass_ || inFrame_) return false;
    if (!h) h = screenColor_;
    auto it = texs_.find(h.id);
    if (it == texs_.end() || it->second.desc.format != Format::RGBA8 || it->second.desc.samples > 1) return false;
    Tex& t = it->second;
    width = t.desc.width, height = t.desc.height;
    const size_t bytes = size_t(width) * size_t(height) * 4;
    VkBuffer staging;
    void* p = stage(bytes, staging);
    if (!p) return false;
    VkCommandBuffer cmd = uploadCmd();
    barrierAll(cmd);
    if (frames_[cur_].drawing) {   // (what was drawn first: its commands go before the copy)
        Frame& f = frames_[cur_];
        vkEndCommandBuffer(f.upload);
        f.uploading = false;
        std::vector<VkCommandBuffer> cmds = {f.upload};
        vkEndCommandBuffer(f.draw), cmds.push_back(f.draw), f.drawing = false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = uint32_t(cmds.size());
        si.pCommandBuffers = cmds.data();
        vkResetFences(device_, 1, &f.fence);
        vkQueueSubmit(queue_, 1, &si, f.fence);
        vkQueueWaitIdle(queue_);
        cmd = uploadCmd();
    }
    const VkImageLayout back = t.layout;
    transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {uint32_t(width), uint32_t(height), 1};
    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, &c);
    transition(cmd, t, back);
    std::vector<uint8_t> copy;
    // (the staging buffer is freed by submitAndWait's collect: read it first)
    Frame& f = frames_[cur_];
    barrierAll(cmd);
    vkEndCommandBuffer(f.upload);
    f.uploading = false;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.upload;
    vkResetFences(device_, 1, &f.fence);
    vkQueueSubmit(queue_, 1, &si, f.fence);
    vkQueueWaitIdle(queue_);
    rgba.assign(static_cast<uint8_t*>(p), static_cast<uint8_t*>(p) + bytes);
    for (Frame& fr : frames_) collect(fr);
    return true;
}

} // namespace

std::unique_ptr<Device> createVulkan(const VulkanSetup& s, std::string& error) {
    auto d = std::make_unique<VulkanDevice>();
    if (!d->init(s, error)) return nullptr;
    return d;
}

bool vulkanImage(Device& device, Texture t, uint64_t& image, uint64_t& view, int& layout) {
    auto* v = dynamic_cast<VulkanDevice*>(&device);
    return v && v->imageOf(t, image, view, layout);
}

bool vulkanHandles(Device& device, VulkanSetup::Shared& out) {
    auto* v = dynamic_cast<VulkanDevice*>(&device);
    if (!v) return false;
    v->handles(out);
    return true;
}

} // namespace animus::gpu

#else

namespace animus::gpu {
bool vulkanBuilt() { return false; }
std::unique_ptr<Device> createVulkan(const VulkanSetup&, std::string& error) {
    error = "this build has no Vulkan";
    return nullptr;
}
bool vulkanImage(Device&, Texture, uint64_t&, uint64_t&, int&) { return false; }
bool vulkanHandles(Device&, VulkanSetup::Shared&) { return false; }
} // namespace animus::gpu

#endif

namespace animus::gpu {
size_t formatBytes(Format f) {
    switch (f) {
    case Format::RGBA8: return 4;
    case Format::R8: return 1;
    case Format::RG8: return 2;
    case Format::RGBA16F: return 8;
    case Format::R32F: return 4;
    case Format::RGBA32F: return 16;
    case Format::Depth32F: return 4;
    default: return 0;
    }
}
} // namespace animus::gpu
