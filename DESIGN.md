# 交付设计文档 / Design Notes

这份文档说明 clip-rknn-android 的**设计取舍**，以及从原始工程迁移时**改了什么、为什么改**。
用于 code review，不面向普通使用者——入门请看 [README.md](README.md)。

---

## 1. 要解决的问题

原始工程（`hands det (offline)`）在一个 1661 行的 `native-lib.cpp` 里同时塞了：

- YOLOv5 检测 / 分割（`g_seg`、`g_det_palm`、`g_det_back`、`g_ring`）
- 分类模型链（`g_cls`、`g_cls_face`、`g_cls_face2`、`g_cls_palm`、`g_cls_back`）
- CLIP 编码器（`g_clip`）

而"拍照 → 录特征 → 离线识别"这条链路真正用到的只有约 300 行。本仓库把**这一条链路**单独抽出来，
其余检测/分割/业务代码全部剥离。

## 2. 五个关键改动

### 2.1 全局单例 → 每实例句柄

原工程：

```cpp
static ModelCtx g_clip;                 // 全局唯一
static float g_clip_center[2][16][512]; // 全局唯一
void nativeDeinit() { rknn_destroy(g_clip.ctx); ... }   // 无差别销毁所有人
```

问题：两个 Activity（采集页、识别页）同时使用时，任何一方 Churn 都会把对方的上下文销毁，
表现为"模型突然不工作"，原工程靠 Java 侧"失败后重建"硬补（`ClipInferenceWrapper.runRawRgb` 里的自愈分支）。

本库：

```cpp
struct ClipEncoder { rknn_context ctx; ... };
jlong native_create(jstring path);   // 返回句柄
void  native_destroy(jlong handle);  // 只销毁自己的
```

Java 侧 `ClipEncoder` 持有 `long mHandle`，多个实例互不影响。

### 2.2 硬编码符号 → RegisterNatives

原工程 JNI 入口名是 `Java_com_example_handsdetection_YoloDual_nativeClipExtractFeature`，
包名一改就 `UnsatisfiedLinkError`。本库用 `JNI_OnLoad` + `RegisterNatives`，
唯一需要同步的地方是 `clip_encoder.cpp` 里的 `kClassName = "com/example/cliprknn/ClipEncoder"`。

### 2.3 输出维度 → 自动推导

原工程 `float out[512]` 写死。本库 `output_dim = out_attr.n_elems`，
换 ViT-L/14（768 维）或 SigLIP 都能直接跑。

### 2.4 预处理归一

原工程两条路径的预处理不一致：

- `DataCollectActivity.saveBatch()`：送**原始 crop 尺寸**进 native
- `DatasetViewerActivity.buildCenter()`：Java 侧先 `createScaledBitmap(...,256,256)` 再送 native

native 里 `clip_preprocess()` 又会各自做一次"短边 resize + center crop"，于是同一张样本图
在两条路径上算出的 embedding **不相等**，类中心会偏移。

本库统一为：**Java 只负责把原图 RGB + 宽高送进来，resize/crop 全部在 native 做一次**。

### 2.5 存储格式

原工程两种：`text_features.bin` + `categories.json`（所有类一个文件，靠字典序对齐），
以及 `back_<key>.bin` / `palm_<key>.bin`（一类一文件）。本库只保留后者并简化：

```
centers/index.json   {"dim":512,"classes":[{"key":"cat","name":"猫"}]}
centers/cat.bin      512 × float32 LE
```

一类一文件，增删改互不影响；`key` 经 `safeKey()` 清洗，防目录穿越。

## 3. 通道顺序：原工程里有个坑

对比两个工程 —— **上一个工程（称重）是错的**：

```java
// 称重工程 ClipHelper.extractImageFeature()  :616
rgbData[i*3]     = (byte)(p & 0xFF);       // Blue！Android 是 0xAARRGGBB
rgbData[i*3 + 2] = (byte)((p >> 16) & 0xFF); // Red
```

```java
// hands det 工程（正确）
rgbBytes[p*3]     = (byte)((px[p] >> 16) & 0xFF); // R
rgbBytes[p*3 + 2] = (byte)(px[p] & 0xFF);         // B
```

本库采用**正确版本**（R 在低位地址）。如果你的模型是在错误的通道顺序下训练/转换的，
特征会整体偏移——**换模型时务必用一张纯红图验证**。

验证方法：

```java
Bitmap red = 纯红 224x224;
Bitmap blue = 纯蓝 224x224;
float sim = ClassCenterStore.cosine(enc.encode(red), enc.encode(blue));
// 正常: 应为无关（< 0.95 且不稳定）
// 通道反了: R/B 互换后与蓝图高度相关，说明顺序错了
```

## 4. 预处理约定与模型的对齐

本库假设：

```
0~255 RGB → 短边 resize 到 256 → center crop → 直接喂模型
```

大多数 CLIP 的官方预处理是 `resize 224~336 + crop 224 + /255 + mean/std`。
这部分**必须在转 RKNN 时烤进模型或由调用方补齐**，否则特征没有语义。

| 你的模型转换时 | 需要做什么 |
|---|---|
| `mean_values`/`std_values` 已写、含 `/255` | 保持默认 |
| 纯 `pixel_values` 0~255 直接输入 | 保持默认 |
| 没做归一化，期望输入是 ImageNet 标准化后的值 | 在 `clip_preprocess()` 末尾补 `(v/255 - m)/s` |
| 输入尺寸是 224 | 改 `kResizeShortSide` / `kCropSize` = 224 |

`kCropSize` 目前**直接取模型输入边长**（`create_encoder` 从 `in_attr.dims` 推导），
所以"输入是 224"这个情况其实会自动适配；只有"resize 到多少"这一项是常量，按需改。

## 5. 已知限制

1. **center crop 会丢掉边缘目标**。如果目标不在画面中心且占比较小，先自己裁剪再送 `encode()`，
   不要依赖内部 crop。
2. **单类多张样本直接取平均**。如果类内差异大（比如"猫"包含各种姿态），
   平均会得到很"糊"的中心，相似度整体偏低。这种情况应该改用多中心 / kNN（存所有样本特征，非平均）。
3. **没有做线程保护**。`ClipEncoder.encode()` 不是线程安全的，同一实例不要多线程并发调用；
   需要并发就建多个实例（每个实例一份 ctx，内存会更省不了）。
4. **librknnrt.so 必须与模型 RKNN 版本匹配**，本库只带了 RK3576 的。
5. **模型文件必须在可读路径**（`filesDir` / `cacheDir` / 外部存储），RKNN 只接受文件路径，不能从 assets 直接读。
6. 相似度绝对值随模型不同差别很大（ViT-B/32 和 MobileCLIP-S2 的分数分布不同），
   `minScore` 必须按自己的模型和数据重新标定。

## 6. 如果要继续扩展

- **多中心**：`ClassCenterStore` 改成存多个向量（一个类一个目录），`classify()` 取 max。
- **特征库复用**：`ClassCenterStore.readCenter(File)` 可以直接读外部给的 center，便于"公司端训练好，手机端导入"。
- **量化模型**：`encode()` 已支持 FLOAT32/FLOAT16/UINT8 三种输入类型，直接换模型即可。
