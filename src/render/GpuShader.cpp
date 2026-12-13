// SPDX-License-Identifier: AGPL-3.0-or-later
#ifdef ANIMUS_VULKAN
#include "render/GpuShader.h"

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <SPIRV/GlslangToSpv.h>

#include <mutex>
#include <regex>

namespace animus::gpu {

namespace {

constexpr int GL_FLOAT_MAT2 = 0x8B5A, GL_FLOAT_MAT3 = 0x8B5B, GL_FLOAT_MAT4 = 0x8B5C;
constexpr int GL_INT = 0x1404, GL_BOOL = 0x8B56, GL_INT_VEC2 = 0x8B53, GL_INT_VEC3 = 0x8B54, GL_INT_VEC4 = 0x8B55;
constexpr int GL_SAMPLER_2D = 0x8B5E, GL_SAMPLER_3D = 0x8B5F, GL_SAMPLER_CUBE = 0x8B60, GL_SAMPLER_BUFFER = 0x8DC2;
constexpr int GL_SAMPLER_2D_ARRAY = 0x8DC1, GL_SAMPLER_2D_SHADOW = 0x8B62, GL_SAMPLER_2D_ARRAY_SHADOW = 0x8DC4;

void initGlslang() {
    static std::once_flag once;
    std::call_once(once, [] { glslang::InitializeProcess(); });
}

std::string stripIndex(std::string n) {
    if (n.size() > 3 && n.compare(n.size() - 3, 3, "[0]") == 0) n.resize(n.size() - 3);
    return n;
}

} // namespace

bool compileShader(const std::string& vertexIn, const std::string& fragmentIn, CompiledShader& out, std::string& error) {
    initGlslang();
    // OpenGL's clip space (z from -1 to 1) turned into Vulkan's (0 to 1) after the vertex shader's own main
    static const std::regex mainRe(R"(\bvoid\s+main\s*\(\s*(void)?\s*\))");
    std::string vertex = std::regex_replace(vertexIn, mainRe, "void an_vertexMain()", std::regex_constants::format_first_only);
    vertex += "\nvoid main() { an_vertexMain(); gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5; }\n";
    const std::string head = "#version 450\n#define AN_VULKAN 1\n#line 1\n";
    const std::string vs = head + vertex, fs = head + fragmentIn;

    glslang::TShader v(EShLangVertex), f(EShLangFragment);
    glslang::TShader* shaders[2] = {&v, &f};
    const char* texts[2] = {vs.c_str(), fs.c_str()};
    const EShMessages msgs = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
    for (int i = 0; i < 2; ++i) {
        glslang::TShader& s = *shaders[i];
        s.setStrings(&texts[i], 1);
        s.setEnvInput(glslang::EShSourceGlsl, i ? EShLangFragment : EShLangVertex, glslang::EShClientVulkan, 100);
        s.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
        s.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
        s.setEnvInputVulkanRulesRelaxed();
        s.setGlobalUniformBlockName("AnUniforms");
        s.setGlobalUniformSet(0);
        s.setGlobalUniformBinding(0);
        s.setAutoMapBindings(true);
        s.setAutoMapLocations(true);
        s.setShiftBinding(glslang::EResSampler, 1);
        s.setShiftBinding(glslang::EResTexture, 1);
        if (!s.parse(GetDefaultResources(), 450, ECoreProfile, false, false, msgs)) {
            error = std::string(i ? "fragment shader: " : "vertex shader: ") + s.getInfoLog();
            return false;
        }
    }
    glslang::TProgram prog;
    prog.addShader(&v);
    prog.addShader(&f);
    if (!prog.link(msgs) || !prog.mapIO()) {
        error = std::string("linking: ") + prog.getInfoLog();
        return false;
    }
    if (!prog.buildReflection(EShReflectionDefault | EShReflectionSeparateBuffers | EShReflectionAllBlockVariables)) {
        error = "reflection failed";
        return false;
    }
    out = CompiledShader();
    glslang::SpvOptions opt;
    opt.disableOptimizer = false;
    glslang::GlslangToSpv(*prog.getIntermediate(EShLangVertex), out.vertex, &opt);
    glslang::GlslangToSpv(*prog.getIntermediate(EShLangFragment), out.fragment, &opt);

    int block = -1;
    for (int i = 0; i < prog.getNumUniformBlocks(); ++i) {
        const glslang::TObjectReflection& b = prog.getUniformBlock(i);
        if (b.name == "AnUniforms") block = i, out.blockSize = uint32_t(b.size);
    }
    for (int i = 0; i < prog.getNumUniformVariables(); ++i) {
        const glslang::TObjectReflection& u = prog.getUniform(i);
        const bool isSampler = u.glDefineType == GL_SAMPLER_2D || u.glDefineType == GL_SAMPLER_2D_ARRAY || u.glDefineType == GL_SAMPLER_2D_SHADOW ||
                               u.glDefineType == GL_SAMPLER_2D_ARRAY_SHADOW || u.glDefineType == GL_SAMPLER_3D || u.glDefineType == GL_SAMPLER_CUBE ||
                               u.glDefineType == GL_SAMPLER_BUFFER;
        if (isSampler) {
            ShaderSampler s;
            s.name = stripIndex(u.name);
            s.binding = uint32_t(u.getBinding());
            s.array = u.glDefineType == GL_SAMPLER_2D_ARRAY || u.glDefineType == GL_SAMPLER_2D_ARRAY_SHADOW;
            s.shadow = u.glDefineType == GL_SAMPLER_2D_SHADOW || u.glDefineType == GL_SAMPLER_2D_ARRAY_SHADOW;
            out.samplers.push_back(s);
            continue;
        }
        if (u.index != block || u.offset < 0) continue;
        ShaderUniform m;
        m.name = stripIndex(u.name);
        const size_t dot = m.name.find("AnUniforms.");
        if (dot == 0) m.name = m.name.substr(11);
        m.offset = uint32_t(u.offset);
        m.count = std::max(1, u.size);
        m.stride = u.arrayStride > 0 ? uint32_t(u.arrayStride) : 0;
        if (u.glDefineType == GL_FLOAT_MAT4) m.columns = m.rows = 4;
        if (u.glDefineType == GL_FLOAT_MAT3) m.columns = m.rows = 3;
        if (u.glDefineType == GL_FLOAT_MAT2) m.columns = m.rows = 2;
        m.integer = u.glDefineType == GL_INT || u.glDefineType == GL_BOOL || u.glDefineType == GL_INT_VEC2 || u.glDefineType == GL_INT_VEC3 ||
                    u.glDefineType == GL_INT_VEC4;
        out.uniforms.push_back(m);
    }
    for (int i = 0; i < prog.getNumPipeInputs(); ++i) {
        const glslang::TObjectReflection& in = prog.getPipeInput(i);
        const unsigned loc = in.layoutLocation();
        if (loc >= 0xFFFu || in.name.rfind("gl_", 0) == 0) continue;
        out.inputs.push_back({in.name, uint32_t(loc)});
    }
    return true;
}

} // namespace animus::gpu
#endif
