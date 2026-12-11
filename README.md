# clip-rknn-android
<<<<<<< HEAD

在 Android + Rockchip NPU（RKNN）上做 **CLIP 模型离线特征提取 + 零样本注册分类** 的最小实现。

拍照 → 提 512 维特征 → 存成类中心 → 下次直接认。**全程不联网、不训练、不开源任何模型文件**。

适用于任何 CLIP 图像编码器（MobileCLIP-S0/S1/S2、OpenAI CLIP ViT-B/32、Chinese-CLIP、SigLIP 的 image encoder……），只要转成 RKNN 就行。

---

## 它解决什么问题

传统要"认一个新东西"得重新训练模型。用 CLIP 的语义 embedding，你只需要：

1. 拍几张这个新东西的照片；
2. 每张提一个向量，求平均再归一化，得到**类中心**；
3. 以后新图片提完特征，跟所有类中心算余弦相似度，取最大。

这就是所谓的 **zero-shot / N-shot 注册**——不需要反向传播，不需要 GPU，手机上就能存。

## 项目结构

```
clip-rknn-android/
├── library/                          ← 可单独引用的核心库
│   ├── build.gradle
│   ├── CMakeLists.txt
│   └── src/main/
│       ├── cpp/
│       │   ├── clip_encoder.cpp      # 预处理 + RKNN 推理 + JNI（约 380 行）
│       │   └── rknn_api.h
│       ├── java/com/example/cliprknn/
│       │   ├── ClipEncoder.java      # JNI 封装，一实例一句柄
│       │   ├── ClassCenterStore.java # 类中心 bin 读写（★ 这就是"存储"）
│       │   └── ClipClassifier.java   # 录入 + 识别一体（★ 这就是"离线操作"）
│       ├── jniLibs/arm64-v8a/librknnrt.so
│       └── AndroidManifest.xml
└── app/                              ← 演示 App
    └── src/main/java/com/example/cliprknn/demo/MainActivity.java
```

## 相比原工程的改动

| 原工程 | 本库 | 原因 |
|---|---|---|
| 全局 `g_clip` 单例 | 每实例一个句柄 `jlong` | 两个页面同时用不会互相把对方 `rknn_destroy` 掉 |
| JNI 符号硬编码成 `Java_com_example_handsdetection_YoloDual_xxx` | `RegisterNatives` 动态注册 | 改包名、改类名不用动 C++ |
| 输出写死 512 | 从输出张量 `n_elems` 自动推导 | 换 ViT 的 768 维也能用 |
| Java 侧先缩到 256 再送 native | Java 只传原图 RGB + 宽高 | 避免"采集端 / 识别端各缩一次"导致特征不一致 |
| 一个 bin 装所有类别 | 一类别一个 `<key>.bin` + `index.json` | 增删单个类不影响别的类 |

## 核心约定（**换模型时必须对齐**）

预处理全在 `clip_encoder.cpp` 的 `clip_preprocess()`：

```
输入 RGB(w × h, 0~255) → 短边等比 resize 到 256（双线性）
                      → 中心裁剪 256×256
                      → float32，值域仍是 0~255（不 /255，不做 mean/std）
→ RKNN 推理 → 输出 embedding → L2 归一化
```

> ⚠️ **这套约定和大部分 CLIP 官方预处理不同。** 官方是「resize 短边 224~336 + center crop 224，再 /255 加 mean/std 归一化」，那部分通常被烤进 RKNN 模型里了。所以：
>
> - 你的 rknn 如果是**转换时已内置归一化**的 → 保持现状，直接把 0~255 送进去；
> - 你的 rknn 输入是 **224** 的 → 把 `clip_encoder.cpp` 顶部 `kResizeShortSide` / `kCropSize` 改成 `224`；
> - 如果模型**没内置归一化** → 在 `clip_preprocess()` 输出后补 `(v/255 - mean)/std`。
>
> 判断方法：拿一张纯红图和一张纯蓝图分别提特征，如果两者相似度过高（>0.99）或明显异常，说明预处理不匹配。

## 构建

需要 JDK 11、Android SDK（compileSdk 33）、NDK 21.4.7075529、CMake 3.10+。

```bash
# local.properties 里写自己的 SDK 路径
sdk.dir=D\:\\SDK

gradlew.bat assembleDebug
# 产物：app\build\outputs\apk\debug\app-debug.apk
```

## 放进模型

本库**不附带任何模型**。你需要自己准备一个 CLIP image encoder 的 `.rknn`：

```bash
# 示例：HuggingFace → ONNX → RKNN-Toolkit2
# 1) 导出 ONNX（transformers）
python -c "
import torch
from transformers import CLIPModel
m = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval()
torch.onnx.export(m.vision_model, (torch.zeros(1,3,224,224),), 'clip_vision.onnx',
                  input_names=['pixel_values'], output_names=['last_hidden_state'])
"
# 2) 用 RKNN-Toolkit2 转（注意：不同版本 API 不同，按你装的版本改）
#    mean_values/std_values 是否写，取决于模型里有没有 Already-Baked 归一化
python convert.py   # 参考 rknn_model_zoo/examples/clip
```

然后把文件放到：

```
app/src/main/assets/mobileclip_encoder.rknn
```

代码里 `ClipClassifier.stageAssetModel()` 首次运行会自动把它拷到 `filesDir/models/`。
想换名字就改 `ClipClassifier.MODEL_ASSET` 这一个常量，demo 会自动跟着变。

> **仓库不提供、也不托管任何模型文件。** 请按自己的模型和许可证自行转换，转换脚本不在本仓库范围内。

> **librknnrt.so 版本必须和模型的 RKNN 版本匹配。** 本库带的是 RK3576 的运行时；RK3566 / RK3588 请从对应 SDK 替换 `library/src/main/jniLibs/arm64-v8a/librknnrt.so`。

## 用在自家 App

```groovy
// settings.gradle
include ':clip-rknn'

// app/build.gradle
implementation project(':clip-rknn')
// 或者把 library 打成 AAR 后：
// implementation files('libs/clip-rknn-release.aar')
```

```java
File modelDir  = new File(ctx.getFilesDir(), "models");
File centerDir = new File(ctx.getFilesDir(), "centers");
ClipClassifier clf = new ClipClassifier(modelDir, centerDir);

// 1) 加载模型（耗时，放后台线程）
File model = ClipClassifier.stageAssetModel(ctx, "mobileclip_encoder.rknn");
clf.ensureModel(model);

// 2) 录入一个类别（多张样本，同步调用，放后台线程）
int used = clf.addSamples("cat", "猫", photos);   // 建议 3~10 张

// 3) 识别（放后台线程）
ClipClassifier.Result r = clf.classify(bitmap, 0.55f);
if (r != null) Log.i(TAG, "识别为 " + r.name + " sim=" + r.score);

// 4) 释放
clf.release();
```

### 只用底层编码器（自己存特征）

```java
ClipEncoder enc = new ClipEncoder();
enc.load("/sdcard/Download/clip.rknn");
float[] feat = enc.encode(bitmap);   // 已经 L2 归一化
float sim = ClassCenterStore.cosine(feat, otherFeat);
enc.release();
```

## 文件格式

```
centers/
├── index.json    {"dim":512,"classes":[{"key":"cat","name":"猫"},{"key":"dog","name":"狗"}]}
├── cat.bin       512 × float32，小端序，已 L2 归一化
└── dog.bin
```

- 一个类一个文件：加一个类不重写其它类
- 读回时会再归一化一次，文件被改坏也不会炸
- `key` 只允许 `[A-Za-z0-9_-]`，中文名放 `name` 字段（`ClassCenterStore.safeKey()` 会清洗）

## 阈值怎么调

`ClipClassifier.classify(bitmap, minScore)` 的 `minScore`：

- 先用 `rank(bitmap)` 打印所有类的相似度，看正样本和混淆样本的分布；
- CLIP 在**同类**图片上通常 0.7~0.9，**不同类** 0.2~0.45；
- demo 默认 `0.55`，按你的数据调。

相似度对光照、角度、背景很敏感。要更稳的话：
- 每类多拍几张、覆盖不同角度；
- 拍照前先裁出目标区域（本库的 center crop 会切掉边缘，目标不在中心会被裁到）。

## 性能参考（RK3576，MobileCLIP-S2，256×256）

| 环节 | 耗时 |
|---|---|
| 模型加载 | ~1~3 s（一次性） |
| 单张预处理（resize+crop） | ~5~10 ms |
| 单张推理 | ~30~80 ms |
| 录入 10 张 | ~0.5~1 s |

实际数字取决于模型和板子，请以你的 `adb logcat -s ClipEncoder` 为准。

## 许可

代码 MIT。`librknnrt.so` 来自 Rockchip SDK，遵循其原许可，不在本项目 MIT 范围内。

**本项目不附带任何模型权重。** 你自行准备的模型（OpenAI CLIP、MobileCLIP 等）各自受其原始许可约束（OpenAI CLIP 为 MIT，Apple MobileCLIP 需查阅其条例）。
=======
On-device CLIP feature extraction and zero-shot class registration on Rockchip RKNN, fully offline.
>>>>>>> 53d9d89ee1f01bc957f13a4ac60becf1757bd7f5
