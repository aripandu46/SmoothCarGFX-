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

MYMODCFGNAME(net.custom.smoothcargfx, SmoothCarGFX, 1.1, CustomBuild, SmoothCarGFX)
NEEDGAME(com.rockstargames.gtasa)

struct GfxSettings {
    bool enabled = true;
    bool liveReload = true;
    float exposure = 1.04f;
    float blackPoint = 0.015f;
    float shadowLift = 0.022f;
    float highlightBoost = 0.22f;
    float highlightRolloff = 0.42f;
    float contrast = 1.08f;
    float saturation = 0.95f;
    float vibrance = 0.14f;
    float clarity = 0.28f;
    float tintR = 0.98f;
    float tintG = 1.00f;
    float tintB = 1.02f;
    float vignette = 0.05f;
    float dither = 1.0f;
};

static GfxSettings g_cfg;
static char g_iniPath[512] = {0};
static time_t g_lastMtime = 0;
static time_t g_lastCheck = 0;

// GL resources (tracked per EGLContext)
static EGLContext g_ctx = EGL_NO_CONTEXT;
static GLuint g_program = 0;
static GLuint g_vao = 0;
static GLuint g_vbo = 0;
static GLuint g_sceneTex = 0;
static int g_texW = 0;
static int g_texH = 0;
static bool g_shaderFailed = false;
static bool g_loggedCopyFail = false;

// Uniform locations
static GLint u_scene = -1;
static GLint u_invRes = -1;
static GLint u_exposure = -1;
static GLint u_blackPoint = -1;
static GLint u_shadowLift = -1;
static GLint u_highlightBoost = -1;
static GLint u_highlightRolloff = -1;
static GLint u_contrast = -1;
static GLint u_saturation = -1;
static GLint u_vibrance = -1;
static GLint u_clarity = -1;
static GLint u_tint = -1;
static GLint u_vignette = -1;
static GLint u_dither = -1;

static const GLfloat kTriVerts[6] = {
    -1.0f, -1.0f,
     3.0f, -1.0f,
    -1.0f,  3.0f
};

static const char* kVertSrc = R"GLSL(#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUV;
void main() {
    vUV = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)GLSL";

static const char* kFragSrc = R"GLSL(#version 300 es
precision highp float;

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uScene;
uniform vec2 uInvRes;
uniform float uExposure;
uniform float uBlackPoint;
uniform float uShadowLift;
uniform float uHighlightBoost;
uniform float uHighlightRolloff;
uniform float uContrast;
uniform float uSaturation;
uniform float uVibrance;
uniform float uClarity;
uniform vec3 uTint;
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

    // 1. Local Clarity halus (menegaskan kilau cat, velg, dan aspal basah tanpa bintik kasar)
    if (uClarity > 0.001) {
        vec2 o = uInvRes * 1.5;
        vec3 b = (
            texture(uScene, vUV + vec2( o.x,  o.y)).rgb +
            texture(uScene, vUV + vec2(-o.x,  o.y)).rgb +
            texture(uScene, vUV + vec2( o.x, -o.y)).rgb +
            texture(uScene, vUV + vec2(-o.x, -o.y)).rgb
        ) * 0.25;
        vec3 detail = clamp(c - b, vec3(-0.18), vec3(0.18));
        c = max(c + detail * uClarity, vec3(0.0));
    }

    // 2. Exposure & white balance overcast sejuk-bersih
    c *= uExposure * uTint;

    // 3. Soft black point (buang kabut abu-abu tipis agar kontras jernih)
    c = clamp((c - vec3(uBlackPoint)) / max(1.0 - uBlackPoint, 0.001), 0.0, 2.0);

    // 4. Angkat tipis bayangan paling gelap agar detail velg tetap terlihat
    float l = luma(c);
    float shadowMask = 1.0 - smoothstep(0.0, 0.30, l);
    c += vec3(uShadowLift) * shadowMask * shadowMask;

    // 5. Specular / highlight sheen boost (kilau pantulan langit di bodi & genangan)
    float l2 = luma(c);
    float hiMask = smoothstep(0.45, 0.90, l2);
    c *= (1.0 + uHighlightBoost * hiMask);

    // 6. ACES highlight rolloff halus
    vec3 mapped = acesApprox(c * 1.15);
    c = clamp(mix(c, mapped, clamp(uHighlightRolloff, 0.0, 1.0)), 0.0, 1.0);

    // 7. Contrast midtone tegas ala showroom
    c = clamp((c - 0.5) * uContrast + 0.5, 0.0, 1.0);

    // 8. Saturation + smart vibrance
    float lm = luma(c);
    c = mix(vec3(lm), c, uSaturation);
    float satAmt = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float vibFactor = (1.0 - clamp(satAmt * 1.5, 0.0, 1.0)) * uVibrance;
    c = mix(vec3(luma(c)), c, 1.0 + vibFactor);

    // 9. Vignette tipis
    if (uVignette > 0.001) {
        vec2 d = vUV - 0.5;
        float vig = 1.0 - dot(d, d) * 1.35 * uVignette;
        c *= clamp(vig, 0.78, 1.0);
    }

    // 10. Dither anti-banding
    if (uDither > 0.5) {
        c += (ignNoise(gl_FragCoord.xy) - 0.5) / 255.0;
    }

    fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
)GLSL";

static float ClampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static void ClearGLErrors() {
    for (int i = 0; i < 8; ++i) {
        if (glGetError() == GL_NO_ERROR) break;
    }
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
        else if (strcmp(key, "LiveReload") == 0) g_cfg.liveReload = (atoi(val) != 0 || strcasecmp(val, "true") == 0);
        else if (strcmp(key, "Exposure") == 0) g_cfg.exposure = ClampF((float)atof(val), 0.5f, 1.8f);
        else if (strcmp(key, "BlackPoint") == 0) g_cfg.blackPoint = ClampF((float)atof(val), 0.0f, 0.15f);
        else if (strcmp(key, "ShadowLift") == 0) g_cfg.shadowLift = ClampF((float)atof(val), 0.0f, 0.20f);
        else if (strcmp(key, "HighlightBoost") == 0) g_cfg.highlightBoost = ClampF((float)atof(val), 0.0f, 1.2f);
        else if (strcmp(key, "HighlightRolloff") == 0) g_cfg.highlightRolloff = ClampF((float)atof(val), 0.0f, 1.0f);
        else if (strcmp(key, "Contrast") == 0) g_cfg.contrast = ClampF((float)atof(val), 0.7f, 1.5f);
        else if (strcmp(key, "Saturation") == 0) g_cfg.saturation = ClampF((float)atof(val), 0.5f, 1.5f);
        else if (strcmp(key, "Vibrance") == 0) g_cfg.vibrance = ClampF((float)atof(val), -0.3f, 0.6f);
        else if (strcmp(key, "Clarity") == 0) g_cfg.clarity = ClampF((float)atof(val), 0.0f, 1.0f);
        else if (strcmp(key, "TintR") == 0) g_cfg.tintR = ClampF((float)atof(val), 0.7f, 1.3f);
        else if (strcmp(key, "TintG") == 0) g_cfg.tintG = ClampF((float)atof(val), 0.7f, 1.3f);
        else if (strcmp(key, "TintB") == 0) g_cfg.tintB = ClampF((float)atof(val), 0.7f, 1.3f);
        else if (strcmp(key, "Vignette") == 0) g_cfg.vignette = ClampF((float)atof(val), 0.0f, 0.5f);
        else if (strcmp(key, "Dither") == 0) g_cfg.dither = (atoi(val) != 0 || strcasecmp(val, "true") == 0) ? 1.0f : 0.0f;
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

static void ResetGLHandlesForNewContext(EGLContext curCtx) {
    g_ctx = curCtx;
    g_program = 0;
    g_vao = 0;
    g_vbo = 0;
    g_sceneTex = 0;
    g_texW = 0;
    g_texH = 0;
    g_shaderFailed = false;
    g_loggedCopyFail = false;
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
    u_blackPoint = glGetUniformLocation(g_program, "uBlackPoint");
    u_shadowLift = glGetUniformLocation(g_program, "uShadowLift");
    u_highlightBoost = glGetUniformLocation(g_program, "uHighlightBoost");
    u_highlightRolloff = glGetUniformLocation(g_program, "uHighlightRolloff");
    u_contrast = glGetUniformLocation(g_program, "uContrast");
    u_saturation = glGetUniformLocation(g_program, "uSaturation");
    u_vibrance = glGetUniformLocation(g_program, "uVibrance");
    u_clarity = glGetUniformLocation(g_program, "uClarity");
    u_tint = glGetUniformLocation(g_program, "uTint");
    u_vignette = glGetUniformLocation(g_program, "uVignette");
    u_dither = glGetUniformLocation(g_program, "uDither");

    glGenVertexArrays(1, &g_vao);
    glGenBuffers(1, &g_vbo);
    glBindVertexArray(g_vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kTriVerts), kTriVerts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(GLfloat), (void*)0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGenTextures(1, &g_sceneTex);

    logger->Info("SmoothCarGFX v1.1 GLES 3.0 ready");
    return true;
}

static bool CopyBackbufferToTexture(int w, int h) {
    ClearGLErrors();

    if (g_texW != w || g_texH != h) {
        g_texW = w;
        g_texH = h;
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    }

    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
    GLenum err = glGetError();
    if (err == GL_NO_ERROR) return true;

    // Fallback: coba alokasi + salin langsung via glCopyTexImage2D
    ClearGLErrors();
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 0, 0, w, h, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    err = glGetError();
    if (err == GL_NO_ERROR) return true;

    if (!g_loggedCopyFail) {
        g_loggedCopyFail = true;
        logger->Error("Backbuffer copy failed (GL error 0x%x), passing through", err);
    }
    g_texW = 0;
    g_texH = 0;
    return false;
}

DECL_HOOK(EGLBoolean, eglSwapBuffers_Hook, EGLDisplay dpy, EGLSurface surface) {
    CheckLiveReload();

    EGLContext curCtx = eglGetCurrentContext();
    if (g_cfg.enabled && dpy != EGL_NO_DISPLAY && surface != EGL_NO_SURFACE &&
        curCtx != EGL_NO_CONTEXT) {

        if (curCtx != g_ctx) {
            ResetGLHandlesForNewContext(curCtx);
        }

        EGLint w = 0, h = 0;
        eglQuerySurface(dpy, surface, EGL_WIDTH, &w);
        eglQuerySurface(dpy, surface, EGL_HEIGHT, &h);

        if (w >= 320 && h >= 200) {
            // Simpan seluruh state GL termasuk sampler & pixel unpack buffer
            GLint prevProg = 0, prevVAO = 0, prevBuf = 0, prevUnpackBuf = 0;
            GLint prevReadFBO = 0, prevDrawFBO = 0, prevReadBuf = GL_BACK;
            GLint prevActiveTex = 0, prevTex2D = 0, prevSampler0 = 0;
            GLint prevVP[4] = {0, 0, 0, 0};
            GLboolean prevColorMask[4] = {GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE};

            glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
            glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVAO);
            glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevBuf);
            glGetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &prevUnpackBuf);
            glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFBO);
            glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFBO);
            if (prevReadFBO == 0) glGetIntegerv(GL_READ_BUFFER, &prevReadBuf);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
            glGetIntegerv(GL_VIEWPORT, prevVP);
            glGetBooleanv(GL_COLOR_WRITEMASK, prevColorMask);

            GLboolean wasDepth = glIsEnabled(GL_DEPTH_TEST);
            GLboolean wasCull = glIsEnabled(GL_CULL_FACE);
            GLboolean wasBlend = glIsEnabled(GL_BLEND);
            GLboolean wasScissor = glIsEnabled(GL_SCISSOR_TEST);
            GLboolean wasStencil = glIsEnabled(GL_STENCIL_TEST);
            GLboolean wasSampleAlpha = glIsEnabled(GL_SAMPLE_ALPHA_TO_COVERAGE);
            GLboolean wasSampleCov = glIsEnabled(GL_SAMPLE_COVERAGE);

            glActiveTexture(GL_TEXTURE0);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2D);
            glGetIntegerv(GL_SAMPLER_BINDING, &prevSampler0);

            if (InitGLResources()) {
                // Lepas sampler object & unpack buffer agar tekstur unit 0 terbaca valid
                glBindSampler(0, 0);
                glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
                glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
                glReadBuffer(GL_BACK);
                glBindTexture(GL_TEXTURE_2D, g_sceneTex);

                // Hanya render jika penyalinan backbuffer berhasil
                if (CopyBackbufferToTexture(w, h)) {
                    glDisable(GL_DEPTH_TEST);
                    glDisable(GL_CULL_FACE);
                    glDisable(GL_BLEND);
                    glDisable(GL_SCISSOR_TEST);
                    glDisable(GL_STENCIL_TEST);
                    glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
                    glDisable(GL_SAMPLE_COVERAGE);
                    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glViewport(0, 0, w, h);

                    glUseProgram(g_program);
                    glBindVertexArray(g_vao);

                    glUniform1i(u_scene, 0);
                    glUniform2f(u_invRes, 1.0f / (float)w, 1.0f / (float)h);
                    glUniform1f(u_exposure, g_cfg.exposure);
                    glUniform1f(u_blackPoint, g_cfg.blackPoint);
                    glUniform1f(u_shadowLift, g_cfg.shadowLift);
                    glUniform1f(u_highlightBoost, g_cfg.highlightBoost);
                    glUniform1f(u_highlightRolloff, g_cfg.highlightRolloff);
                    glUniform1f(u_contrast, g_cfg.contrast);
                    glUniform1f(u_saturation, g_cfg.saturation);
                    glUniform1f(u_vibrance, g_cfg.vibrance);
                    glUniform1f(u_clarity, g_cfg.clarity);
                    glUniform3f(u_tint, g_cfg.tintR, g_cfg.tintG, g_cfg.tintB);
                    glUniform1f(u_vignette, g_cfg.vignette);
                    glUniform1f(u_dither, g_cfg.dither);

                    glDrawArrays(GL_TRIANGLES, 0, 3);
                }
            }

            // Kembalikan seluruh state GL seperti semula
            glBindSampler(0, (GLuint)prevSampler0);
            glBindTexture(GL_TEXTURE_2D, (GLuint)prevTex2D);
            glActiveTexture((GLenum)prevActiveTex);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, (GLuint)prevUnpackBuf);
            glBindBuffer(GL_ARRAY_BUFFER, (GLuint)prevBuf);
            glBindVertexArray((GLuint)prevVAO);
            glUseProgram((GLuint)prevProg);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)prevReadFBO);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevDrawFBO);
            if (prevReadFBO == 0 && (prevReadBuf == GL_BACK || prevReadBuf == GL_NONE)) {
                glReadBuffer((GLenum)prevReadBuf);
            }
            glViewport(prevVP[0], prevVP[1], prevVP[2], prevVP[3]);
            glColorMask(prevColorMask[0], prevColorMask[1], prevColorMask[2], prevColorMask[3]);

            if (wasDepth) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
            if (wasCull) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);
            if (wasBlend) glEnable(GL_BLEND); else glDisable(GL_BLEND);
            if (wasScissor) glEnable(GL_SCISSOR_TEST); else glDisable(GL_SCISSOR_TEST);
            if (wasStencil) glEnable(GL_STENCIL_TEST); else glDisable(GL_STENCIL_TEST);
            if (wasSampleAlpha) glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE); else glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
            if (wasSampleCov) glEnable(GL_SAMPLE_COVERAGE); else glDisable(GL_SAMPLE_COVERAGE);
        }
    }

    return eglSwapBuffers_Hook(dpy, surface);
}

ON_MOD_LOAD() {
    logger->SetTag("SmoothCarGFX");

    g_cfg.enabled = cfg->Bind("Enabled", true, "General")->GetBool();
    g_cfg.liveReload = cfg->Bind("LiveReload", true, "General")->GetBool();
    g_cfg.exposure = cfg->Bind("Exposure", 1.04f, "Grading")->GetFloat();
    g_cfg.blackPoint = cfg->Bind("BlackPoint", 0.015f, "Grading")->GetFloat();
    g_cfg.shadowLift = cfg->Bind("ShadowLift", 0.022f, "Grading")->GetFloat();
    g_cfg.highlightBoost = cfg->Bind("HighlightBoost", 0.22f, "Grading")->GetFloat();
    g_cfg.highlightRolloff = cfg->Bind("HighlightRolloff", 0.42f, "Grading")->GetFloat();
    g_cfg.contrast = cfg->Bind("Contrast", 1.08f, "Grading")->GetFloat();
    g_cfg.saturation = cfg->Bind("Saturation", 0.95f, "Grading")->GetFloat();
    g_cfg.vibrance = cfg->Bind("Vibrance", 0.14f, "Grading")->GetFloat();
    g_cfg.clarity = cfg->Bind("Clarity", 0.28f, "Polish")->GetFloat();
    g_cfg.vignette = cfg->Bind("Vignette", 0.05f, "Polish")->GetFloat();
    g_cfg.dither = cfg->Bind("Dither", true, "Polish")->GetBool() ? 1.0f : 0.0f;
    g_cfg.tintR = cfg->Bind("TintR", 0.98f, "WhiteBalance")->GetFloat();
    g_cfg.tintG = cfg->Bind("TintG", 1.00f, "WhiteBalance")->GetFloat();
    g_cfg.tintB = cfg->Bind("TintB", 1.02f, "WhiteBalance")->GetFloat();
    cfg->Save();

    snprintf(g_iniPath, sizeof(g_iniPath), "%s/SmoothCarGFX.ini", aml->GetConfigPath());
    struct stat st;
    if (stat(g_iniPath, &st) == 0) g_lastMtime = st.st_mtime;

    void* hEGL = aml->GetLibHandle("libEGL.so");
    if (hEGL) {
        HOOKSYM(eglSwapBuffers_Hook, hEGL, "eglSwapBuffers");
        logger->Info("Hooked eglSwapBuffers successfully (v1.1)");
    } else {
        logger->Error("Failed to find libEGL.so");
    }
}
