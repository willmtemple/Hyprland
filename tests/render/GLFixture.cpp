#include "GLFixture.hpp"

#include <cstdlib>
#include <filesystem>
#include <map>

#include <EGL/eglext.h>

#include <render/shaders/Shaders.hpp>

using namespace Render;
using namespace Render::Test;

// Where the shader sources live relative to the source tree. CShaderLoader takes a directory
// and prefers it over the sources baked into Shaders.hpp, so the tests exercise the files a
// developer is actually editing rather than whatever was compiled in.
static std::string shaderSourceDir() {
    if (const auto OVERRIDE = std::getenv("HYPRLAND_SHADER_DIR"); OVERRIDE)
        return OVERRIDE;

    return std::string{HYPRLAND_SOURCE_DIR} + "/src/render/shaders/glsl";
}

static EGLDisplay g_display = EGL_NO_DISPLAY;
static EGLContext g_context = EGL_NO_CONTEXT;

static bool       initEGL() {
    if (g_context != EGL_NO_CONTEXT)
        return true;

    const auto GET_PLATFORM_DISPLAY = rc<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    if (!GET_PLATFORM_DISPLAY)
        return false;

    g_display = GET_PLATFORM_DISPLAY(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
    if (g_display == EGL_NO_DISPLAY)
        return false;

    if (!eglInitialize(g_display, nullptr, nullptr))
        return false;

    if (!eglBindAPI(EGL_OPENGL_ES_API))
        return false;

    // A config is still required to create a context even though nothing is ever presented.
    EGLint    configAttribs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
    EGLConfig config          = nullptr;
    EGLint    configCount     = 0;
    if (!eglChooseConfig(g_display, configAttribs, &config, 1, &configCount) || configCount == 0)
        return false;

    EGLint contextAttribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 0, EGL_NONE};
    g_context               = eglCreateContext(g_display, config, EGL_NO_CONTEXT, contextAttribs);
    if (g_context == EGL_NO_CONTEXT)
        return false;

    return eglMakeCurrent(g_display, EGL_NO_SURFACE, EGL_NO_SURFACE, g_context);
}

bool CGLTestFixture::available() {
    static const bool AVAILABLE = initEGL();
    return AVAILABLE;
}

void CGLTestFixture::SetUp() {
    if (!available())
        GTEST_SKIP() << "no surfaceless EGL device available (try LIBGL_ALWAYS_SOFTWARE=1)";

    if (!std::filesystem::exists(shaderSourceDir()))
        GTEST_SKIP() << "shader sources not found at " << shaderSourceDir();

    eglMakeCurrent(g_display, EGL_NO_SURFACE, EGL_NO_SURFACE, g_context);

    m_loader = makeUnique<CShaderLoader>(SHADER_INCLUDES, FRAG_SHADERS, shaderSourceDir());

    glGenFramebuffers(1, &m_fbo);
    glGenTextures(1, &m_targetTex);
    glGenTextures(1, &m_mirrorTex);
    glGenTextures(1, &m_inputTex);
    glGenVertexArrays(1, &m_vao);
    glGenBuffers(1, &m_vbo);
}

void CGLTestFixture::TearDown() {
    if (!available())
        return;

    for (const auto& [key, program] : m_programs) {
        glDeleteProgram(program);
    }
    m_programs.clear();

    glDeleteBuffers(1, &m_vbo);
    glDeleteVertexArrays(1, &m_vao);
    glDeleteTextures(1, &m_inputTex);
    glDeleteTextures(1, &m_mirrorTex);
    glDeleteTextures(1, &m_targetTex);
    glDeleteFramebuffers(1, &m_fbo);

    m_loader.reset();
}

static GLuint compile(GLenum stage, const std::string& source, std::string& error) {
    const GLuint SHADER = glCreateShader(stage);
    const char*  SRC    = source.c_str();
    glShaderSource(SHADER, 1, &SRC, nullptr);
    glCompileShader(SHADER);

    GLint ok = 0;
    glGetShaderiv(SHADER, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint length = 0;
        glGetShaderiv(SHADER, GL_INFO_LOG_LENGTH, &length);
        std::string log(std::max(length, 1), '\0');
        glGetShaderInfoLog(SHADER, length, nullptr, log.data());
        error = log;
        glDeleteShader(SHADER);
        return 0;
    }

    return SHADER;
}

GLuint CGLTestFixture::programFor(ePreparedFragmentShader frag, ShaderFeatureFlags features) {
    const auto KEY = std::pair{sc<int>(frag), features};
    if (m_programs.contains(KEY))
        return m_programs.at(KEY);

    // process() rather than getVariantSource(): the latter reads render:cm_enabled from the
    // config singleton, which does not exist in a unit test. The define block is otherwise
    // identical because both go through CShaderLoader::getDefines().
    const auto                         DEFINES = CShaderLoader::getDefines(features);

    std::map<std::string, std::string> defines;
    for (size_t pos = 0; pos < DEFINES.size();) {
        const auto LINE_END = DEFINES.find('\n', pos);
        const auto LINE     = DEFINES.substr(pos, LINE_END - pos);
        pos                 = LINE_END == std::string::npos ? DEFINES.size() : LINE_END + 1;

        // "#define NAME VALUE"
        const auto NAME_START = LINE.find(' ');
        if (NAME_START == std::string::npos)
            continue;
        const auto NAME_END = LINE.find(' ', NAME_START + 1);
        if (NAME_END == std::string::npos)
            continue;

        defines[LINE.substr(NAME_START + 1, NAME_END - NAME_START - 1)] = LINE.substr(NAME_END + 1);
    }

    const std::string& FRAG_FILE = FRAG_SHADERS[frag];
    const std::string  VERT_SRC  = m_loader->process("tex300.vert");
    const std::string  FRAG_SRC  = m_loader->process(FRAG_FILE, defines);

    std::string        error;
    const GLuint       VERT = compile(GL_VERTEX_SHADER, VERT_SRC, error);
    EXPECT_NE(VERT, 0u) << "vertex shader failed to compile: " << error;
    const GLuint FRAG = compile(GL_FRAGMENT_SHADER, FRAG_SRC, error);
    EXPECT_NE(FRAG, 0u) << FRAG_FILE << " (features " << features << ") failed to compile: " << error;

    if (!VERT || !FRAG)
        return 0;

    const GLuint PROGRAM = glCreateProgram();
    glAttachShader(PROGRAM, VERT);
    glAttachShader(PROGRAM, FRAG);
    glBindAttribLocation(PROGRAM, 0, "pos");
    glBindAttribLocation(PROGRAM, 1, "texcoord");
    glLinkProgram(PROGRAM);
    glDeleteShader(VERT);
    glDeleteShader(FRAG);

    GLint linked = 0;
    glGetProgramiv(PROGRAM, GL_LINK_STATUS, &linked);
    if (!linked) {
        GLint length = 0;
        glGetProgramiv(PROGRAM, GL_INFO_LOG_LENGTH, &length);
        std::string log(std::max(length, 1), '\0');
        glGetProgramInfoLog(PROGRAM, length, nullptr, log.data());
        ADD_FAILURE() << "link failed: " << log;
        glDeleteProgram(PROGRAM);
        return 0;
    }

    m_programs[KEY] = PROGRAM;
    return PROGRAM;
}

void CGLTestFixture::makeTarget(size_t width) {
    if (m_targetWidth == width)
        return;

    glBindTexture(GL_TEXTURE_2D, m_targetTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, 1, 0, GL_RGBA, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // Attachment 1 is the mirror: SH_FEAT_MIRROR declares a second output, and a shader that
    // writes an attachment the framebuffer does not have has its writes discarded, so the
    // mirror has to exist for the capture path to be testable at all.
    glBindTexture(GL_TEXTURE_2D, m_mirrorTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, 1, 0, GL_RGBA, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_targetTex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, m_mirrorTex, 0);

    m_targetWidth = width;
}

static void setUniform1i(GLuint program, const char* name, int value) {
    const auto LOC = glGetUniformLocation(program, name);
    if (LOC >= 0)
        glUniform1i(LOC, value);
}

static void setUniform1f(GLuint program, const char* name, float value) {
    const auto LOC = glGetUniformLocation(program, name);
    if (LOC >= 0)
        glUniform1f(LOC, value);
}

static void setUniform2f(GLuint program, const char* name, const std::array<float, 2>& value) {
    const auto LOC = glGetUniformLocation(program, name);
    if (LOC >= 0)
        glUniform2f(LOC, value[0], value[1]);
}

static void setUniform4f(GLuint program, const char* name, const std::array<float, 4>& value) {
    const auto LOC = glGetUniformLocation(program, name);
    if (LOC >= 0)
        glUniform4f(LOC, value[0], value[1], value[2], value[3]);
}

// Uploads a row-major 3x3 the same way CHyprOpenGLImpl::passCMUniforms does, so the tests see
// the same orientation the renderer produces. Getting this wrong is precisely the class of bug
// F-01 was, so it deliberately reuses the renderer's convention rather than inventing one.
static void setUniformMat3(GLuint program, const char* name, const std::array<float, 9>& rowMajor) {
    const auto LOC = glGetUniformLocation(program, name);
    if (LOC < 0)
        return;

    const std::array<float, 9> COLUMN_MAJOR = {
        rowMajor[0], rowMajor[3], rowMajor[6], //
        rowMajor[1], rowMajor[4], rowMajor[7], //
        rowMajor[2], rowMajor[5], rowMajor[8], //
    };
    glUniformMatrix3fv(LOC, 1, GL_FALSE, COLUMN_MAJOR.data());
}

std::vector<SPixel> CGLTestFixture::run(ePreparedFragmentShader frag, ShaderFeatureFlags features, const SShaderInvocation& settings, const std::vector<SPixel>& inputs) {
    const GLuint PROGRAM = programFor(frag, features);
    if (!PROGRAM)
        return {};

    makeTarget(inputs.size());

    glBindTexture(GL_TEXTURE_2D, m_inputTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, inputs.size(), 1, 0, GL_RGBA, GL_FLOAT, inputs.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
    const std::array<GLenum, 2> DRAW_BUFFERS = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers((features & SH_FEAT_MIRROR) ? 2 : 1, DRAW_BUFFERS.data());
    glViewport(0, 0, inputs.size(), 1);
    glDisable(GL_BLEND);
    glUseProgram(PROGRAM);

    // Identity projection: the vertex shader multiplies pos by proj, so feeding it clip-space
    // coordinates directly keeps the mapping from input texel to output texel exact.
    const std::array<float, 9> IDENTITY = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    setUniformMat3(PROGRAM, "proj", IDENTITY);

    setUniform1i(PROGRAM, "tex", 0);
    setUniform1f(PROGRAM, "alpha", settings.alpha);
    setUniform1i(PROGRAM, "sourceTF", settings.sourceTF);
    setUniform1i(PROGRAM, "targetTF", settings.targetTF);
    setUniform2f(PROGRAM, "srcTFRange", settings.srcTFRange);
    setUniform2f(PROGRAM, "dstTFRange", settings.dstTFRange);
    setUniformMat3(PROGRAM, "convertMatrix", settings.convertMatrix);
    setUniformMat3(PROGRAM, "targetPrimariesXYZ", settings.targetPrimariesXYZ);
    setUniformMat3(PROGRAM, "clientCTM", settings.clientCTM);
    setUniform1f(PROGRAM, "srcRefLuminance", settings.srcRefLuminance);
    setUniform1f(PROGRAM, "dstRefLuminance", settings.dstRefLuminance);
    setUniform1f(PROGRAM, "maxLuminance", settings.maxLuminance);
    setUniform1f(PROGRAM, "dstMaxLuminance", settings.dstMaxLuminance);
    setUniform4f(PROGRAM, "eetfParams", settings.eetfParams);
    setUniform4f(PROGRAM, "mirrorEetfParams", settings.mirrorEetfParams);
    setUniform1f(PROGRAM, "mirrorSrcPeak", settings.mirrorSrcPeak);
    setUniform1f(PROGRAM, "mirrorGamutKnee", settings.mirrorGamutKnee);
    setUniform1i(PROGRAM, "tonemapMode", settings.tonemapMode);
    setUniform1f(PROGRAM, "sdrSaturation", settings.sdrSaturation);
    setUniform1f(PROGRAM, "sdrBrightnessMultiplier", settings.sdrBrightness);
    setUniform1f(PROGRAM, "radius", 0.F);
    setUniform1f(PROGRAM, "roundingPower", 2.F);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_inputTex);

    // Fullscreen triangle strip in clip space, with texcoords running 0..1 across it.
    const std::array<float, 16> QUAD = {
        -1.F, -1.F, 0.F, 0.F, //
        1.F,  -1.F, 1.F, 0.F, //
        -1.F, 1.F,  0.F, 1.F, //
        1.F,  1.F,  1.F, 1.F, //
    };

    glBindVertexArray(m_vao);
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(QUAD), QUAD.data(), GL_STREAM_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), rc<void*>(2 * sizeof(float)));

    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    std::vector<SPixel> out(inputs.size());
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(0, 0, inputs.size(), 1, GL_RGBA, GL_FLOAT, out.data());

    m_lastMirror.assign(inputs.size(), SPixel{});
    if (features & SH_FEAT_MIRROR) {
        glReadBuffer(GL_COLOR_ATTACHMENT1);
        glReadPixels(0, 0, inputs.size(), 1, GL_RGBA, GL_FLOAT, m_lastMirror.data());
    }
    glReadBuffer(GL_COLOR_ATTACHMENT0);

    glBindVertexArray(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    return out;
}
