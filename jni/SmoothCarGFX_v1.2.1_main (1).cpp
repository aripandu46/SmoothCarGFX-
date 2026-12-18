#include <mod/amlmod.h>
#include <mod/logger.h>
#include <mod/config.h>

#include <EGL/egl.h>
#include <GLES3/gl3.h>

#include <pthread.h>
#include <sys/stat.h>
#include <strings.h>
#include <time.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

MYMODCFGNAME(net.custom.smoothcargfx, SmoothCarGFX, 1.2.1, CustomBuild, SmoothCarGFX)
NEEDGAME(com.rockstargames.gtasa)

struct GfxSettings {
    // [General]
    bool enabled = true;
    bool liveReload = true;
    float liveReloadIntervalSec = 3.0f;
    float startupDelaySec = 6.0f;

    // [Grading]
    float exposure = 1.02f;
    float blackPoint = 0.012f;
    float shadowLift = 0.020f;
    float shadowDepth = 0.055f;
    float highlightBoost = 0.30f;    // Clearcoat specular sheen strength
    float highlightRolloff = 0.58f;  // 0.0=tajam (knee 0.92), 1.0=lembut (knee 0.70)
    float contrast = 1.07f;
    float contrastPivot = 0.42f;
    float saturation = 1.06f;
    float vibrance = 0.16f;

    // [Clearcoat]
    float coatThreshold = 0.56f;     // Ambang terang munculnya kilap clearcoat
    float coatWhitening = 0.22f;     // Pantulan langit putih tipis pada puncak highlight
    float coatGlow = 0.08f;          // Micro-glint 4-tap gratis (0 extra texture fetch)

    // [Polish]
    float clarity = 0.20f;
    float clarityRadius = 1.00f;
    float vignette = 0.045f;
    float dither = 1.0f;

    // [WhiteBalance]
    float tintR = 0.990f;
    float tintG = 1.000f;
    float tintB = 1.016f;
};

static GfxSettings g_cfg;
static char g_iniPath[512] = {0};
static time_t g_lastMtime = 0;
static double g_lastReloadCheck = 0.0;

// Thread-safety & anti-ANR gating
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
static thread_local bool t_inHook = false;

struct HookFlagGuard {
    bool& flag;
    explicit HookFlagGuard(bool& f) : flag(f) { flag = true; }
    ~HookFlagGuard() { flag = false; }
};

static double g_firstSwapSec = 0.0;
static double g_prevSwapSec = 0.0;
static int g_smoothFrames = 0;
static int g_cooldownFrames = 0;
static int g_hitchStreak = 0;
static unsigned long g_frameCounter = 0;

// Multi-context cache (prevents handle leaks & recompile thrashing across live EGLContexts)
struct ContextSlot {
    EGLContext ctx = EGL_NO_CONTEXT;
    bool es3Checked = false;
    bool es3Supported = false;
    bool shaderFailed = false;
    bool copyVerified = false;
    bool copyFailed = false;
    bool useRGB8Fallback = false;
    bool uniformsDirty = true;

    GLuint program = 0;
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint sceneTex = 0;
    int texW = 0;
    int texH = 0;
    int uniW = 0;
    int uniH = 0;
    int cooldownFrames = 0;
    int smoothFrames = 0;
    unsigned long lastUsedFrame = 0;

    // Packed uniform locations (7 total instead of 14)
    GLint uScene = -1;
    GLint uInvRes = -1;
    GLint uGradeA = -1;     // (exposure, blackPoint, shadowLift, shadowDepth)
    GLint uGradeB = -1;     // (contrast, contrastPivot, highlightBoost, shoulderKnee)
    GLint uCoat = -1;       // (coatThreshold, coatWhitening, coatGlow, saturation)
    GLint uPolish = -1;     // (vibrance, clarity, clarityRadius, vignette)
    GLint uTintDither = -1; // (tintR, tintG, tintB, dither)
};

static constexpr int kMaxContexts = 4;
static ContextSlot g_ctxSlots[kMaxContexts];
static EGLContext g_lastCtx = EGL_NO_CONTEXT;

static const GLfloat kTriVerts[6] = {
    -1.0f, -1.0f,
     3.0f, -1.0f,
    -1.0f,  3.0f
};

static const char* kVertSrc = R"GLSL(#version 300 es
precision mediump float;
layout(location = 0) in vec2 aPos;
out highp vec2 vUV;
void main() {
    vUV = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)GLSL";

static const char* kFragSrc = R"GLSL(#version 300 es
precision mediump float;

in highp vec2 vUV;
out vec4 fragColor;

uniform sampler2D uScene;
uniform highp vec2 uInvRes;
uniform vec4 uGradeA;      // x=exposure, y=blackPoint, z=shadowLift, w=shadowDepth
uniform vec4 uGradeB;      // x=contrast, y=pivot, z=coatBoost, w=shoulderKnee
uniform vec4 uCoat;        // x=coatThreshold, y=coatWhitening, z=coatGlow, w=saturation
uniform vec4 uPolish;      // x=vibrance, y=clarity, z=clarityRadius, w=vignette
uniform vec4 uTintDither;  // xyz=tint, w=dither

float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// High-precision Interleaved Gradient Noise (mencegah garis banding FP16 di GPU Mali)
highp float ignNoise(highp vec2 p) {
    const highp vec2 kMagic = vec2(0.06711056, 0.00583715);
    return fract(52.9829189 * fract(dot(p, kMagic)));
}

// C1-smooth exponential highlight shoulder: identitas di bawah knee, rolloff halus hingga 1.0
vec3 softShoulder(vec3 x, float knee) {
    float span = max(1.0 - knee, 0.001);
    return min(x, vec3(knee)) + span * (1.0 - exp(-max(x - vec3(knee), vec3(0.0)) / span));
}

void main() {
    vec3 c = texture(uScene, vUV).rgb;
    float baseLuma = luma(c);

    // 1. Adaptive Local Clarity + Micro Clearcoat Glint (4 tap diagonal, 0 pass tambahan)
    if (uPolish.y > 0.001 || uCoat.z > 0.001) {
        highp vec2 o = uInvRes * uPolish.z;
        vec3 b = (
            texture(uScene, vUV + vec2( o.x,  o.y)).rgb +
            texture(uScene, vUV + vec2(-o.x,  o.y)).rgb +
            texture(uScene, vUV + vec2( o.x, -o.y)).rgb +
            texture(uScene, vUV + vec2(-o.x, -o.y)).rgb
        ) * 0.25;

        if (uPolish.y > 0.001) {
            vec3 detail = c - b;
            float edgeMag = max(abs(detail.r), max(abs(detail.g), abs(detail.b)));
            // Redam halo di tepi teks HUD tajam & redam noise di bayangan gelap
            float edgeGuard = 1.0 - smoothstep(0.14, 0.38, edgeMag);
            float clarityMask = smoothstep(0.05, 0.25, baseLuma) * edgeGuard;
            detail = clamp(detail, vec3(-0.10), vec3(0.10));
            c = max(c + detail * (uPolish.y * clarityMask), vec3(0.0));
        }

        if (uCoat.z > 0.001) {
            // Zero-cost wet clearcoat glint halo dari rata-rata tetangga yang sudah terbaca
            float bPeak = max(b.r, max(b.g, b.b));
            float glowStart = min(uCoat.x + 0.14, 0.96);
            float bGlint = smoothstep(glowStart, 1.0, bPeak);
            c += b * (bGlint * bGlint * uCoat.z);
        }
    }

    // 2. Exposure & white balance showroom bersih
    c *= uGradeA.x * uTintDither.xyz;

    // 3. Soft black point (hapus kabut abu GTA SA)
    float invBlack = 1.0 / max(1.0 - uGradeA.y, 0.001);
    c = clamp((c - vec3(uGradeA.y)) * invBlack, 0.0, 3.0);

    // 4. Shadow toe + lacquer depth (cat gelap dalam tanpa menghancurkan detail kolong mobil)
    float l = luma(c);
    float floorMask = 1.0 - smoothstep(0.0, 0.24, l);
    c += vec3(uGradeA.z) * (floorMask * floorMask);

    float depthMask = smoothstep(0.06, 0.22, l) * (1.0 - smoothstep(0.28, 0.54, l));
    c *= (1.0 - uGradeA.w * depthMask);

    // 5. Contrast S-curve ringan (menjaga separasi warna gelap agar tidak flat)
    float lPre = luma(c);
    vec3 cCon = (c - uGradeB.y) * uGradeB.x + uGradeB.y;
    float conMask = smoothstep(0.02, 0.16, lPre);
    c = max(mix(c, cCon, conMask), vec3(0.0));

    // 6. Clearcoat Specular Pop (deteksi puncak warna + luma agar kilap metalik & langit hidup)
    float l2 = luma(c);
    float peak = max(c.r, max(c.g, c.b));
    float specL = 0.55 * peak + 0.45 * l2;
    float hi = smoothstep(uCoat.x, 0.96, specL);
    float hiTight = hi * (0.40 + 0.60 * hi);
    c = c * (1.0 + hiTight * uGradeB.z * 0.60)
      + vec3(0.98, 0.995, 1.02) * (hiTight * hi * uGradeB.z * 0.14);

    // Pantulan lapisan pernis bening (mencegah cat merah/biru berubah neon saat kena silau)
    float newMax = max(c.r, max(c.g, c.b));
    float newL = luma(c);
    float wMask = smoothstep(0.80, 1.18, newMax) * uCoat.y;
    vec3 lacquer = vec3(max(newL, newMax * 0.95)) * vec3(0.985, 0.995, 1.015);
    c = mix(c, lacquer, wMask);

    // 7. Saturation + smart vibrance (warna livery lebih pekat & basah, redam di highlight ekstrem)
    float lm = luma(c);
    c = max(mix(vec3(lm), c, uCoat.w), vec3(0.0));
    float satAmt = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float vibFactor = (1.0 - clamp(satAmt * 1.35, 0.0, 1.0)) * (1.0 - 0.65 * hi) * uPolish.x;
    float lm2 = luma(c);
    c = max(mix(vec3(lm2), c, 1.0 + vibFactor), vec3(0.0));

    // 8. Soft exponential highlight shoulder (midtone tetap tegas, highlight tetap berkilau 0.94-0.98)
    c = softShoulder(clamp(c, 0.0, 4.0), uGradeB.w);

    // 9. Vignette tipis (highp agar mulus di sudut layar)
    if (uPolish.w > 0.001) {
        highp vec2 d = vUV - 0.5;
        float vig = 1.0 - float(dot(d, d)) * 1.35 * uPolish.w;
        c *= clamp(vig, 0.80, 1.0);
    }

    // 10. High-precision IGN Dither anti-banding
    if (uTintDither.w > 0.5) {
        c += (ignNoise(gl_FragCoord.xy) - 0.5) / 255.0;
    }

    fragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
)GLSL";

static double NowMonotonicSec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float ClampF(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static void TrimInPlace(char* s) {
    if (!s) return;
    char* start = s;
    while (*start && isspace((unsigned char)*start)) ++start;
    if (start != s) memmove(s, start, strlen(start) + 1);
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
}

static void StripInlineComment(char* s) {
    if (!s) return;
    for (char* p = s; *p; ++p) {
        if (*p == ';' || *p == '#') {
            *p = '\0';
            return;
        }
    }
}

static bool ParseBoolStr(const char* val, bool fallback) {
    if (!val || !*val) return fallback;
    if (strcasecmp(val, "true") == 0 || strcasecmp(val, "yes") == 0 || strcasecmp(val, "on") == 0 || strcmp(val, "1") == 0)
        return true;
    if (strcasecmp(val, "false") == 0 || strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0 || strcmp(val, "0") == 0)
        return false;
    return fallback;
}

static bool ParseFloatSafe(const char* val, float& outVal) {
    if (!val || !*val) return false;
    errno = 0;
    char* end = nullptr;
    float v = strtof(val, &end);
    if (errno != 0 || end == val || *end != '\0' || !std::isfinite(v)) return false;
    outVal = v;
    return true;
}

static void ClampSettings() {
    g_cfg.liveReloadIntervalSec = ClampF(g_cfg.liveReloadIntervalSec, 1.0f, 30.0f);
    g_cfg.startupDelaySec = ClampF(g_cfg.startupDelaySec, 0.0f, 30.0f);
    g_cfg.exposure = ClampF(g_cfg.exposure, 0.5f, 1.8f);
    g_cfg.blackPoint = ClampF(g_cfg.blackPoint, 0.0f, 0.15f);
    g_cfg.shadowLift = ClampF(g_cfg.shadowLift, 0.0f, 0.20f);
    g_cfg.shadowDepth = ClampF(g_cfg.shadowDepth, 0.0f, 0.25f);
    g_cfg.highlightBoost = ClampF(g_cfg.highlightBoost, 0.0f, 1.2f);
    g_cfg.highlightRolloff = ClampF(g_cfg.highlightRolloff, 0.0f, 1.0f);
    g_cfg.contrast = ClampF(g_cfg.contrast, 0.7f, 1.5f);
    g_cfg.contrastPivot = ClampF(g_cfg.contrastPivot, 0.25f, 0.65f);
    g_cfg.saturation = ClampF(g_cfg.saturation, 0.5f, 1.5f);
    g_cfg.vibrance = ClampF(g_cfg.vibrance, -0.3f, 0.6f);
    g_cfg.coatThreshold = ClampF(g_cfg.coatThreshold, 0.30f, 0.85f);
    g_cfg.coatWhitening = ClampF(g_cfg.coatWhitening, 0.0f, 0.55f);
    g_cfg.coatGlow = ClampF(g_cfg.coatGlow, 0.0f, 0.45f);
    g_cfg.clarity = ClampF(g_cfg.clarity, 0.0f, 1.0f);
    g_cfg.clarityRadius = ClampF(g_cfg.clarityRadius, 0.5f, 2.5f);
    g_cfg.vignette = ClampF(g_cfg.vignette, 0.0f, 0.5f);
    g_cfg.tintR = ClampF(g_cfg.tintR, 0.7f, 1.3f);
    g_cfg.tintG = ClampF(g_cfg.tintG, 0.7f, 1.3f);
    g_cfg.tintB = ClampF(g_cfg.tintB, 0.7f, 1.3f);
}

static void MarkAllUniformsDirty() {
    for (int i = 0; i < kMaxContexts; ++i) {
        g_ctxSlots[i].uniformsDirty = true;
    }
}

static void ApplyIniKey(const char* key, const char* val) {
    float fv = 0.0f;
    if (strcasecmp(key, "Enabled") == 0) g_cfg.enabled = ParseBoolStr(val, g_cfg.enabled);
    else if (strcasecmp(key, "LiveReload") == 0) g_cfg.liveReload = ParseBoolStr(val, g_cfg.liveReload);
    else if (strcasecmp(key, "LiveReloadIntervalSec") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.liveReloadIntervalSec = fv; }
    else if (strcasecmp(key, "StartupDelaySec") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.startupDelaySec = fv; }
    else if (strcasecmp(key, "Exposure") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.exposure = fv; }
    else if (strcasecmp(key, "BlackPoint") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.blackPoint = fv; }
    else if (strcasecmp(key, "ShadowLift") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.shadowLift = fv; }
    else if (strcasecmp(key, "ShadowDepth") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.shadowDepth = fv; }
    else if (strcasecmp(key, "HighlightBoost") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.highlightBoost = fv; }
    else if (strcasecmp(key, "HighlightRolloff") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.highlightRolloff = fv; }
    else if (strcasecmp(key, "Contrast") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.contrast = fv; }
    else if (strcasecmp(key, "ContrastPivot") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.contrastPivot = fv; }
    else if (strcasecmp(key, "Saturation") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.saturation = fv; }
    else if (strcasecmp(key, "Vibrance") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.vibrance = fv; }
    else if (strcasecmp(key, "CoatThreshold") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.coatThreshold = fv; }
    else if (strcasecmp(key, "CoatWhitening") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.coatWhitening = fv; }
    else if (strcasecmp(key, "CoatGlow") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.coatGlow = fv; }
    else if (strcasecmp(key, "Clarity") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.clarity = fv; }
    else if (strcasecmp(key, "ClarityRadius") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.clarityRadius = fv; }
    else if (strcasecmp(key, "TintR") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.tintR = fv; }
    else if (strcasecmp(key, "TintG") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.tintG = fv; }
    else if (strcasecmp(key, "TintB") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.tintB = fv; }
    else if (strcasecmp(key, "Vignette") == 0) { if (ParseFloatSafe(val, fv)) g_cfg.vignette = fv; }
    else if (strcasecmp(key, "Dither") == 0) g_cfg.dither = ParseBoolStr(val, g_cfg.dither > 0.5f) ? 1.0f : 0.0f;
}

static bool ParseIniFile(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) return false;

    char line[256];
    bool firstLine = true;
    while (fgets(line, sizeof(line), fp)) {
        char* p = line;
        if (firstLine) {
            firstLine = false;
            if ((unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF) {
                p += 3;
            }
        }
        TrimInPlace(p);
        if (*p == '\0' || *p == ';' || *p == '#' || *p == '[') continue;

        char* eq = strchr(p, '=');
        if (!eq) continue;
        *eq = '\0';
        char* key = p;
        char* val = eq + 1;
        TrimInPlace(key);
        StripInlineComment(val);
        TrimInPlace(val);
        if (*key == '\0' || *val == '\0') continue;

        ApplyIniKey(key, val);
    }
    fclose(fp);
    ClampSettings();
    MarkAllUniformsDirty();
    return true;
}

static void CheckLiveReload(double nowSec) {
    if (!g_cfg.liveReload || g_iniPath[0] == '\0') return;
    if ((nowSec - g_lastReloadCheck) < g_cfg.liveReloadIntervalSec) return;
    g_lastReloadCheck = nowSec;

    struct stat st;
    if (stat(g_iniPath, &st) == 0 && st.st_size > 0 && st.st_mtime != g_lastMtime) {
        g_lastMtime = st.st_mtime;
        if (ParseIniFile(g_iniPath)) {
            logger->Info("Reloaded SmoothCarGFX.ini (Enabled=%d, Coat=%.2f, Glow=%.2f)",
                         g_cfg.enabled ? 1 : 0, g_cfg.highlightBoost, g_cfg.coatGlow);
        }
    }
}

static void ResetSlotFields(ContextSlot* slot, EGLContext curCtx) {
    *slot = ContextSlot{};
    slot->ctx = curCtx;
    slot->cooldownFrames = 6;
    slot->lastUsedFrame = g_frameCounter;
}

static ContextSlot* AcquireContextSlot(EGLContext curCtx) {
    ContextSlot* found = nullptr;
    ContextSlot* empty = nullptr;
    ContextSlot* oldest = &g_ctxSlots[0];

    for (int i = 0; i < kMaxContexts; ++i) {
        if (g_ctxSlots[i].ctx == curCtx) {
            found = &g_ctxSlots[i];
            break;
        }
        if (g_ctxSlots[i].ctx == EGL_NO_CONTEXT && !empty) {
            empty = &g_ctxSlots[i];
        }
        if (g_ctxSlots[i].lastUsedFrame < oldest->lastUsedFrame) {
            oldest = &g_ctxSlots[i];
        }
    }

    if (!found) {
        found = empty ? empty : oldest;
        ResetSlotFields(found, curCtx);
        g_lastCtx = curCtx;
        return found;
    }

    // Jika Android sempat menghancurkan lalu membuat EGLContext baru pada alamat pointer yang sama
    if (curCtx != g_lastCtx) {
        if (found->program != 0 && (!glIsProgram(found->program) || !glIsVertexArray(found->vao) ||
                                    (found->sceneTex != 0 && !glIsTexture(found->sceneTex)))) {
            logger->Info("Detected recycled EGLContext handle, resetting slot");
            ResetSlotFields(found, curCtx);
        } else {
            found->uniformsDirty = true;
        }
        g_lastCtx = curCtx;
    }

    found->lastUsedFrame = g_frameCounter;
    return found;
}

static bool CheckES3Supported(ContextSlot* s) {
    if (s->es3Checked) return s->es3Supported;
    s->es3Checked = true;
    const char* ver = (const char*)glGetString(GL_VERSION);
    s->es3Supported = (ver && (strstr(ver, "OpenGL ES 3.") != nullptr || strstr(ver, "OpenGL ES 4.") != nullptr));
    if (!s->es3Supported) {
        logger->Error("GLES 3.0 not active on this context (%s), bypassing", ver ? ver : "null");
    }
    return s->es3Supported;
}

static GLuint CompileShader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(sh, sizeof(log) - 1, NULL, log);
        logger->Error("Shader compile error: %s", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static bool InitGLResources(ContextSlot* s) {
    if (s->program != 0) return true;
    if (s->shaderFailed) return false;

    GLuint vs = CompileShader(GL_VERTEX_SHADER, kVertSrc);
    GLuint fs = CompileShader(GL_FRAGMENT_SHADER, kFragSrc);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        s->shaderFailed = true;
        return false;
    }

    s->program = glCreateProgram();
    glAttachShader(s->program, vs);
    glAttachShader(s->program, fs);
    glLinkProgram(s->program);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint linked = 0;
    glGetProgramiv(s->program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(s->program, sizeof(log) - 1, NULL, log);
        logger->Error("Program link error: %s", log);
        glDeleteProgram(s->program);
        s->program = 0;
        s->shaderFailed = true;
        return false;
    }

    s->uScene = glGetUniformLocation(s->program, "uScene");
    s->uInvRes = glGetUniformLocation(s->program, "uInvRes");
    s->uGradeA = glGetUniformLocation(s->program, "uGradeA");
    s->uGradeB = glGetUniformLocation(s->program, "uGradeB");
    s->uCoat = glGetUniformLocation(s->program, "uCoat");
    s->uPolish = glGetUniformLocation(s->program, "uPolish");
    s->uTintDither = glGetUniformLocation(s->program, "uTintDither");

    // Set sampler unit sekali saja
    glUseProgram(s->program);
    glUniform1i(s->uScene, 0);

    glGenVertexArrays(1, &s->vao);
    glGenBuffers(1, &s->vbo);
    glBindVertexArray(s->vao);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kTriVerts), kTriVerts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(GLfloat), (void*)0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGenTextures(1, &s->sceneTex);
    s->uniformsDirty = true;
    s->uniW = 0;
    s->uniH = 0;

    logger->Info("SmoothCarGFX v1.2.1 GLES 3.0 ready (Clearcoat Gloss optimized)");
    return true;
}

static void ClearGLErrors() {
    for (int i = 0; i < 8; ++i) {
        if (glGetError() == GL_NO_ERROR) break;
    }
}

static void AllocateSceneTexture(ContextSlot* s, int w, int h) {
    if (s->sceneTex != 0) {
        glDeleteTextures(1, &s->sceneTex);
    }
    glGenTextures(1, &s->sceneTex);
    glBindTexture(GL_TEXTURE_2D, s->sceneTex);

    // Immutable 1-level storage lebih cepat di GPU TBDR Mali & bebas overhead validasi mipmap
    GLenum internalFmt = s->useRGB8Fallback ? GL_RGB8 : GL_RGBA8;
    glTexStorage2D(GL_TEXTURE_2D, 1, internalFmt, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    s->texW = w;
    s->texH = h;
}

static bool CopyBackbufferToTexture(ContextSlot* s, int w, int h) {
    if (s->copyFailed) return false;

    bool needVerify = !s->copyVerified;
    if (s->texW != w || s->texH != h) {
        needVerify = true;
        ClearGLErrors();
        AllocateSceneTexture(s, w, h);
        GLenum allocErr = glGetError();
        if (allocErr != GL_NO_ERROR) {
            if (!s->useRGB8Fallback) {
                s->useRGB8Fallback = true;
                ClearGLErrors();
                AllocateSceneTexture(s, w, h);
                allocErr = glGetError();
            }
            if (allocErr != GL_NO_ERROR) {
                s->copyFailed = true;
                logger->Error("Scene texture storage failed (0x%x), disabling pass on this context", allocErr);
                return false;
            }
        }
    } else {
        glBindTexture(GL_TEXTURE_2D, s->sceneTex);
    }

    if (needVerify) ClearGLErrors();

    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);

    // Cek glGetError hanya saat alokasi/resize agar pipeline GPU tidak stall tiap frame
    if (needVerify) {
        GLenum err = glGetError();
        if (err != GL_NO_ERROR && !s->useRGB8Fallback) {
            // Fallback sekali ke GL_RGB8 jika backbuffer tidak memiliki kanal alpha (RGB888/RGBX)
            s->useRGB8Fallback = true;
            ClearGLErrors();
            AllocateSceneTexture(s, w, h);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
            err = glGetError();
        }
        if (err != GL_NO_ERROR) {
            s->copyFailed = true;
            logger->Error("Backbuffer copy failed (0x%x) - cek jika MSAA aktif di config/ZyZzGfx", err);
            return false;
        }
        s->copyVerified = true;
    }

    return true;
}

static void UploadUniformsIfDirty(ContextSlot* s, int w, int h) {
    if (s->uniW != w || s->uniH != h) {
        s->uniW = w;
        s->uniH = h;
        glUniform2f(s->uInvRes, 1.0f / (float)w, 1.0f / (float)h);
    }
    if (!s->uniformsDirty) return;
    s->uniformsDirty = false;

    float shoulderKnee = 0.92f + (0.70f - 0.92f) * g_cfg.highlightRolloff;
    glUniform4f(s->uGradeA, g_cfg.exposure, g_cfg.blackPoint, g_cfg.shadowLift, g_cfg.shadowDepth);
    glUniform4f(s->uGradeB, g_cfg.contrast, g_cfg.contrastPivot, g_cfg.highlightBoost, shoulderKnee);
    glUniform4f(s->uCoat, g_cfg.coatThreshold, g_cfg.coatWhitening, g_cfg.coatGlow, g_cfg.saturation);
    glUniform4f(s->uPolish, g_cfg.vibrance, g_cfg.clarity, g_cfg.clarityRadius, g_cfg.vignette);
    glUniform4f(s->uTintDither, g_cfg.tintR, g_cfg.tintG, g_cfg.tintB, g_cfg.dither);
}

DECL_HOOK(EGLBoolean, eglSwapBuffers_Hook, EGLDisplay dpy, EGLSurface surface) {
    // Anti-rekursi RAII: t_inHook selalu aktif sampai panggilan eglSwapBuffers_Hook asli selesai
    if (t_inHook) {
        return eglSwapBuffers_Hook(dpy, surface);
    }
    HookFlagGuard guard(t_inHook);

    if (pthread_mutex_trylock(&g_mutex) != 0) {
        return eglSwapBuffers_Hook(dpy, surface);
    }

    ++g_frameCounter;
    double nowSec = NowMonotonicSec();
    if (g_firstSwapSec <= 0.0) {
        g_firstSwapSec = nowSec;
        g_prevSwapSec = nowSec;
    }
    double dt = nowSec - g_prevSwapSec;
    g_prevSwapSec = nowSec;

    // Bedakan lag spike sesaat (spawn mobil berat) vs loading screen / minimize asli
    if (dt > 1.50) {
        g_hitchStreak = 0;
        g_smoothFrames = 0;
        g_cooldownFrames = 8;
    } else if (dt > 0.35) {
        ++g_hitchStreak;
        if (g_hitchStreak >= 2) {
            g_smoothFrames = 0;
            g_cooldownFrames = 6;
        }
    } else {
        g_hitchStreak = 0;
        if (g_cooldownFrames > 0) {
            --g_cooldownFrames;
        } else if (g_smoothFrames < 1000) {
            ++g_smoothFrames;
        }
    }

    bool readyAfterLoad = (nowSec - g_firstSwapSec) >= g_cfg.startupDelaySec &&
                          g_smoothFrames >= 10 &&
                          g_cooldownFrames == 0;

    if (readyAfterLoad) {
        CheckLiveReload(nowSec);
    }

    EGLContext curCtx = eglGetCurrentContext();
    if (g_cfg.enabled && readyAfterLoad &&
        dpy != EGL_NO_DISPLAY && surface != EGL_NO_SURFACE &&
        curCtx != EGL_NO_CONTEXT &&
        eglGetCurrentSurface(EGL_DRAW) == surface) {

        ContextSlot* s = AcquireContextSlot(curCtx);
        if (s->cooldownFrames > 0) {
            --s->cooldownFrames;
        } else if (CheckES3Supported(s)) {
            EGLint w = 0, h = 0;
            eglQuerySurface(dpy, surface, EGL_WIDTH, &w);
            eglQuerySurface(dpy, surface, EGL_HEIGHT, &h);

            if (w >= 640 && h >= 360) {
                bool wasCreated = (s->program != 0);

                // Simpan hanya state minimal yang benar-benar disentuh
                GLint prevProg = 0, prevVAO = 0;
                GLint prevReadFBO = 0, prevDrawFBO = 0, prevReadBuf = GL_BACK;
                GLint prevActiveTex = 0, prevTex2D = 0, prevSampler0 = 0;
                GLint prevVP[4] = {0, 0, 0, 0};
                GLboolean prevColorMask[4] = {GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE};

                glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
                glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVAO);
                glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);

                if (prevActiveTex != GL_TEXTURE0) glActiveTexture(GL_TEXTURE0);
                glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2D);
                glGetIntegerv(GL_SAMPLER_BINDING, &prevSampler0);

                // Pisahkan compile shader (frame A) dan backbuffer copy (frame B) agar bebas stutter
                if (!wasCreated) {
                    GLint prevBuf = 0;
                    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prevBuf);
                    InitGLResources(s);
                    glBindBuffer(GL_ARRAY_BUFFER, (GLuint)prevBuf);
                } else if (!s->copyFailed) {
                    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFBO);
                    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFBO);
                    glGetIntegerv(GL_VIEWPORT, prevVP);
                    glGetBooleanv(GL_COLOR_WRITEMASK, prevColorMask);

                    GLboolean wasDepth = glIsEnabled(GL_DEPTH_TEST);
                    GLboolean wasCull = glIsEnabled(GL_CULL_FACE);
                    GLboolean wasBlend = glIsEnabled(GL_BLEND);
                    GLboolean wasScissor = glIsEnabled(GL_SCISSOR_TEST);
                    GLboolean wasStencil = glIsEnabled(GL_STENCIL_TEST);
                    GLboolean wasSampleAlpha = glIsEnabled(GL_SAMPLE_ALPHA_TO_COVERAGE);
                    GLboolean wasSampleCov = glIsEnabled(GL_SAMPLE_COVERAGE);
                    GLboolean wasDither = glIsEnabled(GL_DITHER);

                    if (prevSampler0 != 0) glBindSampler(0, 0);
                    if (prevReadFBO != 0) glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                    if (prevDrawFBO != 0) glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

                    glGetIntegerv(GL_READ_BUFFER, &prevReadBuf);
                    if (prevReadBuf != GL_BACK) glReadBuffer(GL_BACK);

                    if (CopyBackbufferToTexture(s, w, h)) {
                        if (wasDepth) glDisable(GL_DEPTH_TEST);
                        if (wasCull) glDisable(GL_CULL_FACE);
                        if (wasBlend) glDisable(GL_BLEND);
                        if (wasScissor) glDisable(GL_SCISSOR_TEST);
                        if (wasStencil) glDisable(GL_STENCIL_TEST);
                        if (wasSampleAlpha) glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
                        if (wasSampleCov) glDisable(GL_SAMPLE_COVERAGE);
                        if (wasDither && g_cfg.dither > 0.5f) glDisable(GL_DITHER);

                        bool maskChanged = (!prevColorMask[0] || !prevColorMask[1] || !prevColorMask[2] || !prevColorMask[3]);
                        if (maskChanged) glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

                        bool vpChanged = (prevVP[0] != 0 || prevVP[1] != 0 || prevVP[2] != w || prevVP[3] != h);
                        if (vpChanged) glViewport(0, 0, w, h);

                        glUseProgram(s->program);
                        glBindVertexArray(s->vao);
                        UploadUniformsIfDirty(s, w, h);

                        glDrawArrays(GL_TRIANGLES, 0, 3);

                        if (vpChanged) glViewport(prevVP[0], prevVP[1], prevVP[2], prevVP[3]);
                        if (maskChanged) glColorMask(prevColorMask[0], prevColorMask[1], prevColorMask[2], prevColorMask[3]);
                        if (wasDepth) glEnable(GL_DEPTH_TEST);
                        if (wasCull) glEnable(GL_CULL_FACE);
                        if (wasBlend) glEnable(GL_BLEND);
                        if (wasScissor) glEnable(GL_SCISSOR_TEST);
                        if (wasStencil) glEnable(GL_STENCIL_TEST);
                        if (wasSampleAlpha) glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE);
                        if (wasSampleCov) glEnable(GL_SAMPLE_COVERAGE);
                        if (wasDither && g_cfg.dither > 0.5f) glEnable(GL_DITHER);
                    }

                    if (prevReadBuf != GL_BACK) {
                        glReadBuffer((GLenum)prevReadBuf);
                    }
                    if (prevReadFBO != 0) glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)prevReadFBO);
                    if (prevDrawFBO != 0) glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)prevDrawFBO);
                    if (prevSampler0 != 0) glBindSampler(0, (GLuint)prevSampler0);
                }

                glBindTexture(GL_TEXTURE_2D, (GLuint)prevTex2D);
                if (prevActiveTex != GL_TEXTURE0) glActiveTexture((GLenum)prevActiveTex);
                glBindVertexArray((GLuint)prevVAO);
                glUseProgram((GLuint)prevProg);
            }
        }
    }

    pthread_mutex_unlock(&g_mutex);
    return eglSwapBuffers_Hook(dpy, surface);
}

ON_MOD_LOAD() {
    logger->SetTag("SmoothCarGFX");

    // Bind default agar AML membuat SmoothCarGFX.ini otomatis bila belum ada
    g_cfg.enabled = cfg->Bind("Enabled", true, "General")->GetBool();
    g_cfg.liveReload = cfg->Bind("LiveReload", true, "General")->GetBool();
    g_cfg.liveReloadIntervalSec = cfg->Bind("LiveReloadIntervalSec", 3.0f, "General")->GetFloat();
    g_cfg.startupDelaySec = cfg->Bind("StartupDelaySec", 6.0f, "General")->GetFloat();

    g_cfg.exposure = cfg->Bind("Exposure", 1.02f, "Grading")->GetFloat();
    g_cfg.blackPoint = cfg->Bind("BlackPoint", 0.012f, "Grading")->GetFloat();
    g_cfg.shadowLift = cfg->Bind("ShadowLift", 0.020f, "Grading")->GetFloat();
    g_cfg.shadowDepth = cfg->Bind("ShadowDepth", 0.055f, "Grading")->GetFloat();
    g_cfg.highlightBoost = cfg->Bind("HighlightBoost", 0.30f, "Grading")->GetFloat();
    g_cfg.highlightRolloff = cfg->Bind("HighlightRolloff", 0.58f, "Grading")->GetFloat();
    g_cfg.contrast = cfg->Bind("Contrast", 1.07f, "Grading")->GetFloat();
    g_cfg.contrastPivot = cfg->Bind("ContrastPivot", 0.42f, "Grading")->GetFloat();
    g_cfg.saturation = cfg->Bind("Saturation", 1.06f, "Grading")->GetFloat();
    g_cfg.vibrance = cfg->Bind("Vibrance", 0.16f, "Grading")->GetFloat();

    g_cfg.coatThreshold = cfg->Bind("CoatThreshold", 0.56f, "Clearcoat")->GetFloat();
    g_cfg.coatWhitening = cfg->Bind("CoatWhitening", 0.22f, "Clearcoat")->GetFloat();
    g_cfg.coatGlow = cfg->Bind("CoatGlow", 0.08f, "Clearcoat")->GetFloat();

    g_cfg.clarity = cfg->Bind("Clarity", 0.20f, "Polish")->GetFloat();
    g_cfg.clarityRadius = cfg->Bind("ClarityRadius", 1.00f, "Polish")->GetFloat();
    g_cfg.vignette = cfg->Bind("Vignette", 0.045f, "Polish")->GetFloat();
    g_cfg.dither = cfg->Bind("Dither", true, "Polish")->GetBool() ? 1.0f : 0.0f;

    g_cfg.tintR = cfg->Bind("TintR", 0.990f, "WhiteBalance")->GetFloat();
    g_cfg.tintG = cfg->Bind("TintG", 1.000f, "WhiteBalance")->GetFloat();
    g_cfg.tintB = cfg->Bind("TintB", 1.016f, "WhiteBalance")->GetFloat();
    cfg->Save();

    snprintf(g_iniPath, sizeof(g_iniPath), "%s/SmoothCarGFX.ini", aml->GetConfigPath());
    // Pakai satu parser yang sama saat startup & live reload agar perilaku selalu konsisten
    ParseIniFile(g_iniPath);
    struct stat st;
    if (stat(g_iniPath, &st) == 0) g_lastMtime = st.st_mtime;

    void* hEGL = aml->GetLibHandle("libEGL.so");
    if (hEGL) {
        HOOKSYM(eglSwapBuffers_Hook, hEGL, "eglSwapBuffers");
        logger->Info("Hooked eglSwapBuffers successfully (v1.2.1 Gloss)");
    } else {
        logger->Error("Failed to find libEGL.so");
    }
}
