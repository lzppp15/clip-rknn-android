//
// clip_encoder.cpp
//
// MobileCLIP / 任意 CLIP 图像编码器在 Rockchip RKNN 上的最小落地实现。
//
// 设计目标（相对原始工程的重构）：
//   1. 不再使用全局单例 g_clip —— 每个 encoder 一个句柄，支持多实例、显式释放。
//   2. 预处理（resize + center crop）完全在 C++ 侧完成，Java 只负责把原图
//      Bitmap 的 RGB 字节和宽高传进来，避免"采集端和识别端各缩一次"造成的
//      特征不一致。
//   3. 不用 JNI 符号名硬编码 —— 统一走 RegisterNatives，类名/包名可自由修改。
//   4. 输出维度不写死 512 —— 从模型输出张量自动推导。
//
// 坐标/通道约定（必须与训练侧一致）：
//   输入  : NHWC, uint8 RGB, 0~255（不 /255，不做 mean/std 归一化）
//   预处理: 短边等比 resize 到 256（双线性）-> 中心裁剪 256x256
//   输出  : float32 embedding，已做 L2 归一化，可直接点积 = 余弦相似度
//

#include <jni.h>
#include <android/log.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <memory>

#include "rknn_api.h"

#define LOG_TAG "ClipEncoder"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

// ---------------------------------------------------------------------------
// 预处理参数
// ---------------------------------------------------------------------------
// CLIP 标准预处理是「短边 resize 到 256，再 center crop 224」。
// 但很多 RKNN 转换脚本直接导出 224 输入、内部不再 crop，因此这里把
// "resize 尺寸" 和 "crop 尺寸" 拆开，默认两者都是 256（与原始工程一致）。
// 如果你的模型输入是 224，请改用 224 / 224；详见 README。
constexpr int kResizeShortSide = 256;
constexpr int kCropSize        = 256;

// ---------------------------------------------------------------------------
// 模型句柄
// ---------------------------------------------------------------------------
struct ClipEncoder {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr in_attr{};
    rknn_tensor_attr out_attr{};
    int  input_h = 0;
    int  input_w = 0;
    int  input_c = 0;
    int  output_dim = 0;
    bool loaded = false;

    // 推理用的复用缓冲，避免逐帧分配
    std::vector<float>   fbuf;   // 预处理后的 float 图
    std::vector<uint16_t> hbuf;  // FLOAT16 模型用
    std::vector<uint8_t> ubuf;   // INT8/UINT8 模型用

    std::string path;
};

// IEEE754 float32 -> float16（部分 RKNN 模型输入是 FP16）
inline uint16_t float_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) {                 // Inf / NaN
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    }
    if (exp <= 0) {                                    // 次正规数 / 下溢
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | (mant >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);  // 上溢
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

// 双线性 resize（保持比例缩放到短边 target），再中心裁剪 cropSize x cropSize。
// src: RGB uint8 连续内存，w*h*3。out: cropSize*cropSize*3 的 float，值域仍是 0~255。
void clip_preprocess(const uint8_t *src, int w, int h, int cropSize, std::vector<float> &out) {
    if (!src || w <= 0 || h <= 0) { out.assign((size_t)cropSize * cropSize * 3, 0.f); return; }

    const float scale = (float)kResizeShortSide / (float)std::min(w, h);
    int nw = (int)(w * scale + 0.5f);
    int nh = (int)(h * scale + 0.5f);
    if (nw < 1) nw = 1;
    if (nh < 1) nh = 1;

    std::vector<uint8_t> res((size_t)nw * nh * 3);
    for (int dy = 0; dy < nh; ++dy) {
        const float fy = ((float)dy + 0.5f) / nh * h - 0.5f;
        const int   y0 = (int)floorf(fy);
        const float wy = fy - y0;
        const int   ya = y0 < 0 ? 0 : (y0 > h - 1 ? h - 1 : y0);
        const int   yb = (y0 + 1) < 0 ? 0 : ((y0 + 1) > h - 1 ? h - 1 : (y0 + 1));
        for (int dx = 0; dx < nw; ++dx) {
            const float fx = ((float)dx + 0.5f) / nw * w - 0.5f;
            const int   x0 = (int)floorf(fx);
            const float wx = fx - x0;
            const int   xa = x0 < 0 ? 0 : (x0 > w - 1 ? w - 1 : x0);
            const int   xb = (x0 + 1) < 0 ? 0 : ((x0 + 1) > w - 1 ? w - 1 : (x0 + 1));

            const uint8_t *p00 = src + ((size_t)ya * w + xa) * 3;
            const uint8_t *p01 = src + ((size_t)ya * w + xb) * 3;
            const uint8_t *p10 = src + ((size_t)yb * w + xa) * 3;
            const uint8_t *p11 = src + ((size_t)yb * w + xb) * 3;
            for (int c = 0; c < 3; ++c) {
                const float v = p00[c] * (1.f - wx) * (1.f - wy) + p01[c] * wx * (1.f - wy) +
                                p10[c] * (1.f - wx) * wy       + p11[c] * wx * wy;
                res[((size_t)dy * nw + dx) * 3 + c] = (uint8_t)(v + 0.5f);
            }
        }
    }

    const int sx = std::max(0, (nw - cropSize) / 2);
    const int sy = std::max(0, (nh - cropSize) / 2);
    out.assign((size_t)cropSize * cropSize * 3, 0.f);
    for (int y = 0; y < cropSize; ++y) {
        const int srcY = std::min(sy + y, nh - 1);
        const uint8_t *srow = res.data() + ((size_t)srcY * nw) * 3;
        for (int x = 0; x < cropSize; ++x) {
            const int srcX = std::min(sx + x, nw - 1);
            const uint8_t *p = srow + (size_t)srcX * 3;
            float *o = &out[((size_t)y * cropSize + x) * 3];
            o[0] = (float)p[0];
            o[1] = (float)p[1];
            o[2] = (float)p[2];
        }
    }
}

// ---------------------------------------------------------------------------
// 生命周期
// ---------------------------------------------------------------------------
void destroy_encoder(ClipEncoder *e) {
    if (!e) return;
    if (e->ctx) rknn_destroy(e->ctx);
    *e = ClipEncoder{};
    delete e;
}

ClipEncoder *create_encoder(const char *path) {
    if (!path) { LOGE("null model path"); return nullptr; }

    FILE *fp = fopen(path, "rb");
    if (!fp) { LOGE("fopen fail %s", path); return nullptr; }
    fseek(fp, 0, SEEK_END);
    const long model_len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (model_len <= 0) { LOGE("empty model file %s", path); fclose(fp); return nullptr; }

    std::vector<uint8_t> model((size_t)model_len);
    const size_t got = fread(model.data(), 1, (size_t)model_len, fp);
    fclose(fp);
    if (got != (size_t)model_len) { LOGE("fread short %zu/%ld", got, model_len); return nullptr; }

    auto *e = new ClipEncoder();
    e->path = path;

    const int ret = rknn_init(&e->ctx, model.data(), (uint32_t)model.size(), 0, nullptr);
    if (ret < 0) { LOGE("rknn_init fail %d (path=%s)", ret, path); delete e; return nullptr; }

    if (rknn_query(e->ctx, RKNN_QUERY_IN_OUT_NUM, &e->io_num, sizeof(e->io_num)) < 0) {
        LOGE("rknn_query io_num fail");
        destroy_encoder(e);
        return nullptr;
    }
    if (e->io_num.n_input < 1 || e->io_num.n_output < 1) {
        LOGE("unexpected io: in=%u out=%u", e->io_num.n_input, e->io_num.n_output);
        destroy_encoder(e);
        return nullptr;
    }

    e->in_attr.index = 0;
    if (rknn_query(e->ctx, RKNN_QUERY_INPUT_ATTR, &e->in_attr, sizeof(e->in_attr)) < 0) {
        LOGE("rknn_query input attr fail");
        destroy_encoder(e);
        return nullptr;
    }
    // 兼容 NHWC / NCHW / 无 batch 维度
    if (e->in_attr.n_dims == 4) {
        if (e->in_attr.fmt == RKNN_TENSOR_NHWC) {
            e->input_h = e->in_attr.dims[1];
            e->input_w = e->in_attr.dims[2];
            e->input_c = e->in_attr.dims[3];
        } else {
            e->input_c = e->in_attr.dims[1];
            e->input_h = e->in_attr.dims[2];
            e->input_w = e->in_attr.dims[3];
        }
    } else if (e->in_attr.n_dims == 3) {
        if (e->in_attr.fmt == RKNN_TENSOR_NHWC) {
            e->input_h = e->in_attr.dims[0];
            e->input_w = e->in_attr.dims[1];
            e->input_c = e->in_attr.dims[2];
        } else {
            e->input_c = e->in_attr.dims[0];
            e->input_h = e->in_attr.dims[1];
            e->input_w = e->in_attr.dims[2];
        }
    }
    if (e->input_h <= 0 || e->input_w <= 0 || e->input_c <= 0) {
        LOGE("bad input shape h=%d w=%d c=%d", e->input_h, e->input_w, e->input_c);
        destroy_encoder(e);
        return nullptr;
    }

    e->out_attr.index = 0;
    if (rknn_query(e->ctx, RKNN_QUERY_OUTPUT_ATTR, &e->out_attr, sizeof(e->out_attr)) < 0) {
        LOGE("rknn_query output attr fail");
        destroy_encoder(e);
        return nullptr;
    }
    e->output_dim = (int)(e->out_attr.n_elems ? e->out_attr.n_elems
                                              : e->out_attr.size / sizeof(float));

    e->loaded = true;
    LOGI("loaded %s  input=%dx%dx%d type=%d  output_dim=%d  (crop=%d)",
         path, e->input_h, e->input_w, e->input_c, e->in_attr.type,
         e->output_dim, kCropSize);
    return e;
}

// ---------------------------------------------------------------------------
// 推理：RGB(w x h) -> L2 归一化的 embedding
// 返回 false 表示失败，out 保持不变
// ---------------------------------------------------------------------------
bool encode(ClipEncoder *e, const uint8_t *rgb, int w, int h, std::vector<float> &out) {
    if (!e || !e->loaded) { LOGE("encode: encoder not loaded"); return false; }
    if (!rgb || w <= 0 || h <= 0) { LOGE("encode: bad input %dx%d", w, h); return false; }

    // 1) 预处理：短边 resize + center crop，尺寸用模型自身输入尺寸
    clip_preprocess(rgb, w, h, e->input_w, e->fbuf);

    // 2) 按模型输入类型装箱
    rknn_input input;
    memset(&input, 0, sizeof(input));
    input.index = 0;
    input.fmt   = RKNN_TENSOR_NHWC;

    if (e->in_attr.type == RKNN_TENSOR_FLOAT32) {
        input.type = RKNN_TENSOR_FLOAT32;
        input.size = (uint32_t)(e->fbuf.size() * sizeof(float));
        input.buf  = e->fbuf.data();
    } else if (e->in_attr.type == RKNN_TENSOR_FLOAT16) {
        e->hbuf.resize(e->fbuf.size());
        for (size_t i = 0; i < e->fbuf.size(); ++i) e->hbuf[i] = float_to_half(e->fbuf[i]);
        input.type = RKNN_TENSOR_FLOAT16;
        input.size = (uint32_t)(e->hbuf.size() * sizeof(uint16_t));
        input.buf  = e->hbuf.data();
    } else {
        e->ubuf.resize(e->fbuf.size());
        for (size_t i = 0; i < e->fbuf.size(); ++i) {
            e->ubuf[i] = (uint8_t)std::min(255.f, std::max(0.f, e->fbuf[i] + 0.5f));
        }
        input.type = RKNN_TENSOR_UINT8;
        input.size = (uint32_t)e->ubuf.size();
        input.buf  = e->ubuf.data();
    }

    if (rknn_inputs_set(e->ctx, 1, &input) < 0) { LOGE("rknn_inputs_set fail"); return false; }
    if (rknn_run(e->ctx, nullptr) < 0)          { LOGE("rknn_run fail");         return false; }

    rknn_output output;
    memset(&output, 0, sizeof(output));
    output.index      = 0;
    output.want_float = 1;
    if (rknn_outputs_get(e->ctx, 1, &output, nullptr) < 0) {
        LOGE("rknn_outputs_get fail");
        return false;
    }

    // 3) L2 归一化
    const float *emb = (const float *)output.buf;
    const int dim = std::min((int)(output.size / sizeof(float)), e->output_dim);
    out.assign((size_t)dim, 0.f);
    if (dim > 0 && emb) {
        double norm = 0.0;
        for (int i = 0; i < dim; ++i) norm += (double)emb[i] * emb[i];
        norm = std::sqrt(norm);
        if (norm > 1e-9) {
            const float inv = (float)(1.0 / norm);
            for (int i = 0; i < dim; ++i) out[i] = emb[i] * inv;
        }
    }
    rknn_outputs_release(e->ctx, 1, &output);
    return dim > 0;
}

// ===========================================================================
// JNI 桥（RegisterNatives，不依赖符号名）
// ===========================================================================
jlong native_create(JNIEnv *env, jclass, jstring jPath) {
    if (!jPath) return 0;
    const char *p = env->GetStringUTFChars(jPath, nullptr);
    ClipEncoder *e = create_encoder(p);
    env->ReleaseStringUTFChars(jPath, p);
    return (jlong)(intptr_t)e;
}

void native_destroy(JNIEnv *, jclass, jlong handle) {
    destroy_encoder((ClipEncoder *)(intptr_t)handle);
}

// 返回 null 表示失败
jfloatArray native_encode(JNIEnv *env, jclass, jlong handle, jbyteArray jRgb, jint w, jint h) {
    auto *e = (ClipEncoder *)(intptr_t)handle;
    if (!e || !e->loaded) { LOGE("encode: invalid handle"); return nullptr; }
    if (!jRgb || w <= 0 || h <= 0) { LOGE("encode: invalid args"); return nullptr; }

    const jsize len = env->GetArrayLength(jRgb);
    const jsize expect = (jsize)((int64_t)w * h * 3);
    if (len != expect) {
        LOGE("encode: rgb length %d != %dx%dx3", (int)len, (int)w, (int)h);
        return nullptr;
    }

    std::vector<float> feat;
    jbyte *jbuf = env->GetByteArrayElements(jRgb, nullptr);
    if (!jbuf) { LOGE("encode: GetByteArrayElements fail"); return nullptr; }

    const bool ok = encode(e, (const uint8_t *)jbuf, w, h, feat);
    env->ReleaseByteArrayElements(jRgb, jbuf, JNI_ABORT);

    if (!ok || feat.empty()) return nullptr;

    jfloatArray res = env->NewFloatArray((jsize)feat.size());
    if (!res) { LOGE("encode: NewFloatArray failed"); return nullptr; }
    env->SetFloatArrayRegion(res, 0, (jsize)feat.size(), feat.data());
    return res;
}

jint native_outputDim(JNIEnv *, jclass, jlong handle) {
    auto *e = (ClipEncoder *)(intptr_t)handle;
    return e && e->loaded ? e->output_dim : -1;
}

jint native_inputSize(JNIEnv *, jclass, jlong handle) {
    auto *e = (ClipEncoder *)(intptr_t)handle;
    return e && e->loaded ? e->input_w : -1;
}

const JNINativeMethod kMethods[] = {
    {"nativeCreate",    "(Ljava/lang/String;)J",  (void *)native_create},
    {"nativeEncode",    "(J[BII)[F",              (void *)native_encode},
    {"nativeDestroy",   "(J)V",                   (void *)native_destroy},
    {"nativeOutputDim", "(J)I",                   (void *)native_outputDim},
    {"nativeInputSize", "(J)I",                   (void *)native_inputSize},
};

const char *kClassName = "com/example/cliprknn/ClipEncoder";

}  // namespace

JNIEXPORT jint JNI_OnLoad(JavaVM *vm, void *) {
    JNIEnv *env = nullptr;
    if (vm->GetEnv((void **)&env, JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;

    jclass cls = env->FindClass(kClassName);
    if (!cls) {
        LOGE("FindClass(%s) failed — 包名必须与 Java 中 ClipEncoder 一致", kClassName);
        return JNI_ERR;
    }
    if (env->RegisterNatives(cls, kMethods, sizeof(kMethods) / sizeof(kMethods[0])) != 0) {
        LOGE("RegisterNatives failed");
        return JNI_ERR;
    }
    LOGI("JNI_OnLoad ok");
    return JNI_VERSION_1_6;
}
