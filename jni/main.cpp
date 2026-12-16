#include <mod/amlmod.h>
#include <mod/logger.h>
#include <mod/config.h>

#include <EGL/egl.h>
#include <GLES3/gl3.h>

#include <sys/stat.h>
#include <strings.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

MYMODCFGNAME(net.custom.smoothcargfx, SmoothCarGFX, 1.0, CustomBuild, SmoothCarGFX)
NEEDGAME(com.rockstargames.gtasa)

struct GfxSettings {
    bool enabled = true;
    float exposure = 1.04f;
    float contrast = 1.02f;
    float saturation = 0.96f;
    float vibrance = 0.14f;
    float shadowLift = 0.065f;
    float highlightRolloff = 0.42f;
    float tintR = 0.97f;
    float tintG = 0.99f;
    float tintB = 1.03f;
    float soften = 0.12f;
    float vignette = 0.08f;
    float dither = 1.0f;
    bool liveReload = true;
};

static GfxSettings g_cfg;
static char g_iniPath[512] = {0};
static time_t g_lastMtime = 0;
static time_t g_lastCheck = 0;

static GLuint g_program = 0;
static GLuint g_vao = 0;
static GLuint g_sceneTex = 0;
static int g_texW = 0;
static int g_texH = 0;
static bool g_shaderFailed = false;

static GLint u_scene = -1;
static GLint u_invRes = -1;
static GLint u_exposure = -1;
static GLint u_contrast = -1;
static GLint u_saturation = -1;
static GLint u_vibrance = -1;
static GLint u_shadowLift = -1;
static GLint u_highlightRolloff = -1;
static GLint u_tint = -1;
static GLint u_soften = -1;
static GLint u_vignette = -1;
static GLint u_dither = -1;

static const char* kVertSrc = R"GLSL(#version 300 es
precision highp float;
out vec2 vUV;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                    (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

static const char* kFragSrc = R"GLSL(#version 300 es
precision highp float;

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uScene;
uniform vec2 uInvRes;
uniform float uExposure;
uniform float uContrast;
uniform float uSaturation;
uniform float uVibrance;
uniform float uShadowLift;
uniform float uHighlightRolloff;
uniform vec3 uTint;
uniform float uSoften;
uniform float uVignette;
uniform float uDither;

float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 acesApprox(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float ignNoise(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    vec3 c = texture(uScene, vUV).rgb;

    if (uSoften > 0.001) {
        vec3 n = texture(uScene, vUV + vec2(0.0,  uInvRes.y)).rgb;
        vec3 s = texture(uScene, vUV + vec2(0.0, -uInvRes.y)).rgb;
        vec3 e = texture(uScene, vUV + vec2( uInvRes.x, 0.0)).rgb;
        vec3 w = texture(uScene, vUV + vec2(-uInvRes.x, 0.0)).rgb;
        vec3 avg = (n + s + e + w) * 0.25;
        float lc = luma(c);
        float edge = abs(luma(n) - lc) + abs(luma(s) - lc) + abs(luma(e) - lc) + abs(luma(w) - lc);
        float weight = clamp(edge * 2.2, 0.0, 1.0) * uSoften;
        c = mix(c, avg, weight);
    }

    c *= uExposure;
    c *= uTint;

    float l = luma(c);
    float shadowMask = (1.0 - smoothstep(0.0, 0.55, l));
    c += vec3(uShadowLift) * shadowMask * shadowMask;

    vec3 mapped = acesApprox(c * 1.12);
    c = mix(c, mapped, clamp(uHighlightRolloff, 0.0, 1.0));

    c = clamp((c - 0.5) * uContrast + 0.5, 0.0, 1.0);

    float lm = luma(c);
    c = mix(vec3(lm), c, uSaturation);
    float maxCh = max(c.r, max(c.g, c.b));
    float minCh = min(c.r, min(c.g, c.b));
    float satAmt = maxCh - minCh;
    float vibFactor = (1.0 - clamp(satAmt * 1.5, 0.0, 1.0)) * uVibrance;
    c = mix(vec3(luma(c)), c, 1.0 + vibFactor);

    if (uVignette > 0.001) {
        vec2 d = vUV - 0.5;
        float vig = 1.0 - dot(d, d) * 1.45 * uVignette;
        c *= clamp(vig, 0.72, 1.0);
    }

    if (uDither > 0.5) {
        c += (ignNoise(gl_FragCoord.xy) - 0.5) / 255.0;
    }

    fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
)GLSL";

static float ClampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static void ParseIniFile(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) return;

    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ';' || *p == '#' || *p == '[' || *p == '\0' || *p == '\r' || *p == '\n') continue;

        char key[64] = {0};
        char val[64] = {0};
        if (sscanf(p, " %63[^= ] = %63[^\r\n]", key, val) != 2) continue;

        if (strcmp(key, "Enabled") == 0) g_cfg.enabled = (atoi(val) != 0 || strcasecmp(val, "true") == 0);
        else if (strcmp(key, "Exposure") == 0) g_cfg.exposure = ClampF((float)atof(val), 0.5f, 1.8f);
        else if (strcmp(key, "Contrast") == 0) g_cfg.contrast = ClampF((float)atof(val), 0.7f, 1.4f);
        else if (strcmp(key, "Saturation") == 0) g_cfg.saturation = ClampF((float)atof(val), 0.5f, 1.5f);
        else if (strcmp(key, "Vibrance") == 0) g_cfg.vibrance = ClampF((float)atof(val), -0.3f, 0.6f);
        else if (strcmp(key, "ShadowLift") == 0) g_cfg.shadowLift = ClampF((float)atof(val), 0.0f, 0.25f);
        else if (strcmp(key, "HighlightRolloff") == 0) g_cfg.highlightRolloff = ClampF((float)atof(val), 0.0f, 1.0f);
        else if (strcmp(key, "TintR") == 0) g_cfg.tintR = ClampF((float)atof(val), 0.7f, 1.3f);
        else if (strcmp(key, "TintG") == 0) g_cfg.tintG = ClampF((float)atof(val), 0.7f, 1.3f);
        else if (strcmp(key, "TintB") == 0) g_cfg.tintB = ClampF((float)atof(val), 0.7f, 1.3f);
        else if (strcmp(key, "Soften") == 0) g_cfg.soften = ClampF((float)atof(val), 0.0f, 0.6f);
        else if (strcmp(key, "Vignette") == 0) g_cfg.vignette = ClampF((float)atof(val), 0.0f, 0.5f);
        else if (strcmp(key, "Dither") == 0) g_cfg.dither = (atoi(val) != 0 || strcasecmp(val, "true") == 0) ? 1.0f : 0.0f;
        else if (strcmp(key, "LiveReload") == 0) g_cfg.liveReload = (atoi(val) != 0 || strcasecmp(val, "true") == 0);
    }
    fclose(fp);
}

static void CheckLiveReload() {
    if (!g_cfg.liveReload || g_iniPath[0] == '\0') return;
    time_t now = time(NULL);
    if (now - g_lastCheck < 2) return;
    g_lastCheck = now;

    struct stat st;
    if (stat(g_iniPath, &st) == 0 && st.st_mtime != g_lastMtime) {
        g_lastMtime = st.st_mtime;
        ParseIniFile(g_iniPath);
        logger->Info("Reloaded SmoothCarGFX.ini (Enabled=%d)", g_cfg.enabled ? 1 : 0);
    }
}

static GLuint CompileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(s, sizeof(log) - 1, NULL, log);
        logger->Error("Shader compile error: %s", log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static bool InitGLResources() {
    if (g_program != 0) return true;
    if (g_shaderFailed) return false;

    GLuint vs = CompileShader(GL_VERTEX_SHADER, kVertSrc);
    GLuint fs = CompileShader(GL_FRAGMENT_SHADER, kFragSrc);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        g_shaderFailed = true;
        return false;
    }

    g_program = glCreateProgram();
    glAttachShader(g_program, vs);
    glAttachShader(g_program, fs);
    glLinkProgram(g_program);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint linked = 0;
    glGetProgramiv(g_program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(g_program, sizeof(log) - 1, NULL, log);
        logger->Error("Program link error: %s", log);
        glDeleteProgram(g_program);
        g_program = 0;
        g_shaderFailed = true;
        return false;
    }

    u_scene = glGetUniformLocation(g_program, "uScene");
    u_invRes = glGetUniformLocation(g_program, "uInvRes");
    u_exposure = glGetUniformLocation(g_program, "uExposure");
    u_contrast = glGetUniformLocation(g_program, "uContrast");
    u_saturation = glGetUniformLocation(g_program, "uSaturation");
    u_vibrance = glGetUniformLocation(g_program, "uVibrance");
    u_shadowLift = glGetUniformLocation(g_program, "uShadowLift");
    u_highlightRolloff = glGetUniformLocation(g_program, "uHighlightRolloff");
    u_tint = glGetUniformLocation(g_program, "uTint");
    u_soften = glGetUniformLocation(g_program, "uSoften");
    u_vignette = glGetUniformLocation(g_program, "uVignette");
    u_dither = glGetUniformLocation(g_program, "uDither");

    glGenVertexArrays(1, &g_vao);
    glGenTextures(1, &g_sceneTex);

    logger->Info("SmoothCarGFX GLES 3.0 post-pass ready");
    return true;
}

static void EnsureSceneTexture(int w, int h) {
    if (g_texW == w && g_texH == h) return;
    g_texW = w;
    g_texH = h;
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

DECL_HOOK(EGLBoolean, eglSwapBuffers_Hook, EGLDisplay dpy, EGLSurface surface) {
    CheckLiveReload();

    if (g_cfg.enabled && dpy != EGL_NO_DISPLAY && surface != EGL_NO_SURFACE &&
        eglGetCurrentContext() != EGL_NO_CONTEXT) {
        EGLint w = 0, h = 0;
        eglQuerySurface(dpy, surface, EGL_WIDTH, &w);
        eglQuerySurface(dpy, surface, EGL_HEIGHT, &h);

        if (w >= 320 && h >= 200 && InitGLResources()) {
            GLint prevProg = 0, prevVAO = 0, prevBuf = 0;
            GLint prevReadFBO = 0, prevDrawFBO = 0, prevActiveTex = 0, prevTex2D = 0;
            GLint prevVP[4] = {0, 0, 0, 0};
            GLboolean prevColorMask[4] = {GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE};

            glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
            glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVAO);
            glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevBuf);
            glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFBO);
            glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFBO);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
            glGetIntegerv(GL_VIEWPORT, prevVP);
            glGetBooleanv(GL_COLOR_WRITEMASK, prevColorMask);

            GLboolean wasDepth = glIsEnabled(GL_DEPTH_TEST);
            GLboolean wasCull = glIsEnabled(GL_CULL_FACE);
            GLboolean wasBlend = glIsEnabled(GL_BLEND);
            GLboolean wasScissor = glIsEnabled(GL_SCISSOR_TEST);
            GLboolean wasStencil = glIsEnabled(GL_STENCIL_TEST);

            glActiveTexture(GL_TEXTURE0);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2D);

            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glBindTexture(GL_TEXTURE_2D, g_sceneTex);
            EnsureSceneTexture(w, h);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);

            glDisable(GL_DEPTH_TEST);
            glDisable(GL_CULL_FACE);
            glDisable(GL_BLEND);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_STENCIL_TEST);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glViewport(0, 0, w, h);

            glUseProgram(g_program);
            glBindVertexArray(g_vao);
            glBindBuffer(GL_ARRAY_BUFFER, 0);

            glUniform1i(u_scene, 0);
            glUniform2f(u_invRes, 1.0f / (float)w, 1.0f / (float)h);
            glUniform1f(u_exposure, g_cfg.exposure);
            glUniform1f(u_contrast, g_cfg.contrast);
            glUniform1f(u_saturation, g_cfg.saturation);
            glUniform1f(u_vibrance, g_cfg.vibrance);
            glUniform1f(u_shadowLift, g_cfg.shadowLift);
            glUniform1f(u_highlightRolloff, g_cfg.highlightRolloff);
            glUniform3f(u_tint, g_cfg.tintR, g_cfg.tintG, g_cfg.tintB);
            glUniform1f(u_soften, g_cfg.soften);
            glUniform1f(u_vignette, g_cfg.vignette);
            glUniform1f(u_dither, g_cfg.dither);

            glDrawArrays(GL_TRIANGLES, 0, 3);

            glBindTexture(GL_TEXTURE_2D, (GLuint)prevTex2D);
            glActiveTexture((GLenum)prevActiveTex);
            glBindBuffer(GL_ARRAY_BUFFER, (GLuint)prevBuf);
            glBindVertexArray((GLuint)prevVAO);
            glUseProgram((GLuint)prevProg);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)prevReadFBO);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevDrawFBO);
            glViewport(prevVP[0], prevVP[1], prevVP[2], prevVP[3]);
            glColorMask(prevColorMask[0], prevColorMask[1], prevColorMask[2], prevColorMask[3]);

            if (wasDepth) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
            if (wasCull) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);
            if (wasBlend) glEnable(GL_BLEND); else glDisable(GL_BLEND);
            if (wasScissor) glEnable(GL_SCISSOR_TEST); else glDisable(GL_SCISSOR_TEST);
            if (wasStencil) glEnable(GL_STENCIL_TEST); else glDisable(GL_STENCIL_TEST);
        }
    }

    return eglSwapBuffers_Hook(dpy, surface);
}

ON_MOD_LOAD() {
    logger->SetTag("SmoothCarGFX");

    g_cfg.enabled = cfg->Bind("Enabled", true, "General")->GetBool();
    g_cfg.liveReload = cfg->Bind("LiveReload", true, "General")->GetBool();
    g_cfg.exposure = cfg->Bind("Exposure", 1.04f, "Grading")->GetFloat();
    g_cfg.contrast = cfg->Bind("Contrast", 1.02f, "Grading")->GetFloat();
    g_cfg.saturation = cfg->Bind("Saturation", 0.96f, "Grading")->GetFloat();
    g_cfg.vibrance = cfg->Bind("Vibrance", 0.14f, "Grading")->GetFloat();
    g_cfg.shadowLift = cfg->Bind("ShadowLift", 0.065f, "Grading")->GetFloat();
    g_cfg.highlightRolloff = cfg->Bind("HighlightRolloff", 0.42f, "Grading")->GetFloat();
    g_cfg.tintR = cfg->Bind("TintR", 0.97f, "WhiteBalance")->GetFloat();
    g_cfg.tintG = cfg->Bind("TintG", 0.99f, "WhiteBalance")->GetFloat();
    g_cfg.tintB = cfg->Bind("TintB", 1.03f, "WhiteBalance")->GetFloat();
    g_cfg.soften = cfg->Bind("Soften", 0.12f, "Polish")->GetFloat();
    g_cfg.vignette = cfg->Bind("Vignette", 0.08f, "Polish")->GetFloat();
    g_cfg.dither = cfg->Bind("Dither", true, "Polish")->GetBool() ? 1.0f : 0.0f;
    cfg->Save();

    snprintf(g_iniPath, sizeof(g_iniPath), "%s/SmoothCarGFX.ini", aml->GetConfigPath());
    struct stat st;
    if (stat(g_iniPath, &st) == 0) g_lastMtime = st.st_mtime;

    void* hEGL = aml->GetLibHandle("libEGL.so");
    if (hEGL) {
        HOOKSYM(eglSwapBuffers_Hook, hEGL, "eglSwapBuffers");
        logger->Info("Hooked eglSwapBuffers successfully");
    } else {
        logger->Error("Failed to find libEGL.so");
    }
}
