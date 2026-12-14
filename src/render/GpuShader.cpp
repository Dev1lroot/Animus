// SPDX-License-Identifier: AGPL-3.0-or-later
#ifdef ANIMUS_VULKAN
#include "render/GpuShader.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <SPIRV/GlslangToSpv.h>

#include <map>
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

// The varyings given locations by name, the same in both stages: glslang's own numbering is each stage's, so a
// fragment shader that leaves out one of the vertex shader's outputs would read the others from the wrong places.
// Each `out` of the vertex shader (and the matching `in` of the fragment shader) gets layout(location = n), declared
// one a statement; a fragment input the vertex shader does not have gets one past them all.
struct Varyings {
    std::map<std::string, int> at;
    int next = 0;
};

std::string placeVaryings(const std::string& src, const char* dir, Varyings& v, bool assign) {
    static const std::regex declRe(R"(()()((?:(?:flat|smooth|noperspective|centroid)\s+)*)\b(in|out)\s+(\w+)\s+([^;(){}]+);)");
    static const std::regex nameRe(R"(^\s*(\w+)\s*(?:\[\s*(\d+)\s*\])?\s*$)");
    std::string out;
    auto it = std::sregex_iterator(src.begin(), src.end(), declRe);
    size_t last = 0;
    for (; it != std::sregex_iterator(); ++it) {
        const std::smatch& m = *it;
        if (m[4].str() != dir) continue;
        {   // (a declaration of its own: at the start, or after a statement or a brace; not a function's parameter)
            size_t b = size_t(m.position(0));
            while (b > 0 && (src[b - 1] == ' ' || src[b - 1] == '\t' || src[b - 1] == '\r')) --b;
            if (b > 0 && src[b - 1] != ';' && src[b - 1] != '{' && src[b - 1] != '}' && src[b - 1] != '\n') continue;
        }
        const std::string type = m[5].str();
        if (type == "layout") continue;
        // its names, each a word with an array size maybe
        std::vector<std::pair<std::string, int>> names;
        bool ok = true;
        std::string list = m[6].str();
        size_t from = 0;
        while (ok && from <= list.size()) {
            const size_t comma = list.find(',', from);
            const std::string one = list.substr(from, comma == std::string::npos ? std::string::npos : comma - from);
            std::smatch nm;
            if (!std::regex_match(one, nm, nameRe)) ok = false;
            else names.push_back({nm[1].str(), nm[2].matched ? std::max(1, std::atoi(nm[2].str().c_str())) : 1});
            if (comma == std::string::npos) break;
            from = comma + 1;
        }
        if (!ok || names.empty()) continue;
        const int slots = type == "mat4" ? 4 : type == "mat3" ? 3 : type == "mat2" ? 2 : 1;
        std::string decl;
        for (const auto& [name, count] : names) {
            auto f = v.at.find(name);
            int loc;
            if (f != v.at.end()) loc = f->second;
            else {
                loc = v.next;
                v.next += slots * count;
                if (assign) v.at[name] = loc;
            }
            decl += "layout(location = " + std::to_string(loc) + ") " + m[3].str() + dir + " " + type + " " + name;
            if (count > 1) decl += "[" + std::to_string(count) + "]";
            decl += ";";
        }
        const size_t start = size_t(m.position(0)) + m[1].length();
        out += src.substr(last, start - last) + m[2].str() + decl;
        last = size_t(m.position(0)) + size_t(m.length(0));
    }
    out += src.substr(last);
    return out;
}

} // namespace

bool compileShader(const std::string& vertexIn, const std::string& fragmentIn, CompiledShader& out, std::string& error) {
    initGlslang();
    // OpenGL's clip space (z from -1 to 1) turned into Vulkan's (0 to 1) after the vertex shader's own main
    static const std::regex mainRe(R"(\bvoid\s+main\s*\(\s*(void)?\s*\))");
    std::string vertex = std::regex_replace(vertexIn, mainRe, "void an_vertexMain()", std::regex_constants::format_first_only);
    vertex += "\nvoid main() { an_vertexMain(); gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5; }\n";
    const std::string head = "#version 450\n#define AN_VULKAN 1\n#line 1\n";
    Varyings vary;
    vertex = placeVaryings(vertex, "out", vary, true);
    const std::string fragment = placeVaryings(fragmentIn, "in", vary, false);
    // (ray queries: the extension declared before anything else; the scenes they trace, by their bindings)
    static const std::regex accelRe(R"(layout\s*\(\s*binding\s*=\s*(\d+)\s*\)\s*uniform\s+accelerationStructureEXT\s+(\w+)\s*;)");
    const bool rays = fragment.find("rayQueryEXT") != std::string::npos || fragment.find("accelerationStructureEXT") != std::string::npos;
    const std::string vhead = rays ? "#version 460\n#define AN_VULKAN 1\n#line 1\n" : head;
    const std::string fhead = rays ? "#version 460\n#extension GL_EXT_ray_query : require\n#define AN_VULKAN 1\n#line 1\n" : head;
    const std::string vs = vhead + vertex, fs = fhead + fragment;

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
        if (!s.parse(GetDefaultResources(), rays ? 460 : 450, ECoreProfile, false, false, msgs)) {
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
    for (auto it = std::sregex_iterator(fragment.begin(), fragment.end(), accelRe); it != std::sregex_iterator(); ++it)
        out.accels.push_back({(*it)[2].str(), uint32_t(std::atoi((*it)[1].str().c_str()))});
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
        // (the loose uniforms' block is std140: an array's elements 16 bytes apart at least, whatever the reflection
        // says of an array of scalars)
        if (m.count > 1) m.stride = (std::max<uint32_t>(m.stride, 16) + 15) & ~15u;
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
