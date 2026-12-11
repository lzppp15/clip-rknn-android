package com.example.cliprknn;

import android.graphics.Bitmap;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

/**
 * 零样本注册式分类器：拍照 → 提特征 → 存类中心 → 下次直接认。
 *
 * <pre>
 *   ClipClassifier clf = new ClipClassifier(context, "mobileclip.rknn");
 *   clf.ensureModel();                 // 首次自动把 assets 里的模型拷出来
 *   clf.addSamples("cat", "猫", photos);   // 录入（多张）
 *   Result r = clf.classify(bitmap);   // 识别
 * </pre>
 *
 * 该类只依赖一个 CLIP 图像编码器，<b>不需要联网、不需要训练</b>：
 * "训练"就是多张样本特征求平均。
 */
public class ClipClassifier {

    private static final String TAG = "ClipClassifier";
    /** assets 里默认的模型名；换模型时改这里，demo 也读这个常量 */
    public static final String MODEL_ASSET = "mobileclip_encoder.rknn";

    /** 识别结果 */
    public static final class Result {
        public final String key;
        public final String name;
        public final float score;

        public Result(String key, String name, float score) {
            this.key = key;
            this.name = name;
            this.score = score;
        }

        @Override
        public String toString() {
            return name + "(" + key + ") " + String.format("%.4f", score);
        }
    }

    private final ClipEncoder mEncoder = new ClipEncoder();
    private final ClassCenterStore mStore;
    private final File mModelDir;

    /** 是否在内存里缓存了已读出的中心向量 */
    private final List<float[]> mCenters = new ArrayList<>();
    private final List<ClassCenterStore.Entry> mEntries = new ArrayList<>();

    /**
     * @param modelDir 存放 rknn 模型的目录（建议 {@code new File(ctx.getFilesDir(), "models")}）
     * @param centerDir 存放类中心的目录（建议 {@code new File(ctx.getFilesDir(), "centers")}）
     */
    public ClipClassifier(File modelDir, File centerDir) {
        mModelDir = modelDir;
        mStore = new ClassCenterStore(centerDir);
    }

    // ------------------------------------------------------------------
    // 模型
    // ------------------------------------------------------------------
    /**
     * 确保模型已加载。
     *
     * @param modelFile 模型文件；不存在时会尝试从 assets/{@link #MODEL_ASSET} 解出
     */
    public synchronized boolean ensureModel(File modelFile) {
        if (mEncoder.isReady()) return true;
        if (modelFile == null || !modelFile.exists()) {
            Log.e(TAG, "模型文件不存在: " + modelFile);
            return false;
        }
        boolean ok = mEncoder.load(modelFile.getAbsolutePath());
        if (ok) reloadCenters();
        return ok;
    }

    /**
     * 从 assets 拷贝模型到 filesDir（assets 里的文件原生层读不了，必须先拷）。
     * 用文件长度做版本标记，换模型后会自动重拷。
     */
    public static File stageAssetModel(android.content.Context ctx, String assetName) throws IOException {
        File dir = new File(ctx.getFilesDir(), "models");
        if (!dir.exists() && !dir.mkdirs()) throw new IOException("无法创建 " + dir);
        File out = new File(dir, new File(assetName).getName());
        File tag = new File(dir, out.getName() + ".tag");

        // 长度标记一致就复用，换模型后自动重拷
        if (out.exists() && tag.exists() && String.valueOf(out.length()).equals(readText(tag))) {
            return out;
        }

        byte[] tmp = new byte[64 * 1024];
        try (InputStream is = ctx.getAssets().open(assetName);
             FileOutputStream fos = new FileOutputStream(out)) {
            int n;
            while ((n = is.read(tmp)) > 0) fos.write(tmp, 0, n);
        }
        try (FileOutputStream ts = new FileOutputStream(tag)) {
            ts.write(String.valueOf(out.length()).getBytes("UTF-8"));
        }
        return out;
    }

    private static String readText(File f) throws IOException {
        try (java.io.FileInputStream fis = new java.io.FileInputStream(f)) {
            byte[] b = new byte[(int) f.length()];
            int off = 0;
            while (off < b.length) {
                int n = fis.read(b, off, b.length - off);
                if (n < 0) break;
                off += n;
            }
            return new String(b, 0, off, "UTF-8");
        }
    }

    public ClipEncoder getEncoder() {
        return mEncoder;
    }

    public ClassCenterStore getStore() {
        return mStore;
    }

    // ------------------------------------------------------------------
    // 录入（"0 样本训练"）
    // ------------------------------------------------------------------
    /**
     * 用多张样本图注册一个类别。
     *
     * @param key    类别标识（文件名用，会自动 safeKey）
     * @param name   显示名
     * @param photos 同类样本，建议 3~10 张，同一背景/角度越多，类中心越稳
     * @return 成功提取特征并写入的图片张数，0 表示失败
     */
    public int addSamples(String key, String name, List<Bitmap> photos) throws IOException {
        if (!mEncoder.isReady()) {
            Log.e(TAG, "addSamples: 模型未加载");
            return 0;
        }
        if (photos == null || photos.isEmpty()) return 0;

        List<float[]> feats = new ArrayList<>();
        for (Bitmap bmp : photos) {
            if (bmp == null || bmp.isRecycled()) continue;
            float[] f = mEncoder.encode(bmp);
            if (f != null) feats.add(f);
        }
        if (feats.isEmpty()) {
            Log.e(TAG, "addSamples: 所有样本提特征失败");
            return 0;
        }
        boolean ok = mStore.putCenter(key, name, feats);
        if (!ok) return 0;
        reloadCenters();
        Log.i(TAG, "addSamples: " + key + " 用 " + feats.size() + "/" + photos.size() + " 张");
        return feats.size();
    }

    /** 删除一个类别。 */
    public boolean removeClass(String key) throws IOException {
        boolean ok = mStore.remove(key);
        reloadCenters();
        return ok;
    }

    // ------------------------------------------------------------------
    // 识别
    // ------------------------------------------------------------------
    /**
     * 识别一张图。db 为空或特征提取失败返回 null。
     *
     * @param minScore 相似度下限；低于它返回 null 当作"不认识"。建议先用 0.5~0.6 试。
     */
    public Result classify(Bitmap bitmap, float minScore) {
        if (!mEncoder.isReady()) {
            Log.e(TAG, "classify: 模型未加载");
            return null;
        }
        if (mEntries.isEmpty()) {
            Log.w(TAG, "classify: 还没有录入任何类别");
            return null;
        }
        float[] feat = mEncoder.encode(bitmap);
        if (feat == null) return null;

        int best = -1;
        float bestScore = -1f;
        for (int i = 0; i < mCenters.size(); i++) {
            float[] c = mCenters.get(i);
            if (c == null || c.length != feat.length) continue;
            float s = ClassCenterStore.cosine(feat, c);
            if (s > bestScore) {
                bestScore = s;
                best = i;
            }
        }
        if (best < 0 || bestScore < minScore) return null;

        ClassCenterStore.Entry e = mEntries.get(best);
        Log.i(TAG, "classify -> " + e.key + " " + String.format("%.4f", bestScore));
        return new Result(e.key, e.name, bestScore);
    }

    /** 返回所有类别的相似度，按分数降序，便于调试阈值。 */
    public List<Result> rank(Bitmap bitmap) {
        List<Result> out = new ArrayList<>();
        if (!mEncoder.isReady() || mEntries.isEmpty()) return out;
        float[] feat = mEncoder.encode(bitmap);
        if (feat == null) return out;
        for (int i = 0; i < mCenters.size(); i++) {
            float[] c = mCenters.get(i);
            if (c == null || c.length != feat.length) continue;
            ClassCenterStore.Entry e = mEntries.get(i);
            out.add(new Result(e.key, e.name, ClassCenterStore.cosine(feat, c)));
        }
        java.util.Collections.sort(out, (a, b) -> Float.compare(b.score, a.score));
        return out;
    }

    private void reloadCenters() {
        mCenters.clear();
        mEntries.clear();
        for (ClassCenterStore.Entry e : mStore.list()) {
            float[] c = ClassCenterStore.readCenter(e.binFile);
            if (c != null) {
                mCenters.add(c);
                mEntries.add(e);
            }
        }
        Log.i(TAG, "centers reloaded: " + mEntries.size() + " 类, dim=" + mStore.getDim());
    }

    public void release() {
        mEncoder.release();
        mCenters.clear();
        mEntries.clear();
    }
}
