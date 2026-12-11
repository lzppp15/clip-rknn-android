package com.example.cliprknn;

import android.graphics.Bitmap;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.Charset;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 类中心（prototype）读写。
 *
 * <p>这就是"0 样本注册"的存储层：每类拍 N 张图 → 逐张提 512 维特征 →
 * 求和取平均 → L2 归一化 → 存成一个 {@code <key>.bin}。识别时新图特征与
 * 所有中心算余弦相似度，取最大者。
 *
 * <h3>文件格式</h3>
 * <pre>
 *   centers/
 *   ├── index.json          {"dim":512,"classes":[{"key":"cat","name":"猫"}...]}
 *   └── cat.bin             512 * float32，小端序，已 L2 归一化
 * </pre>
 *
 * <p>刻意不用"一个 bin 塞所有类别"的格式：一个类别一个文件，增删改一个类
 * 不会影响其它类，也不依赖标签写入顺序。
 */
public final class ClassCenterStore {

    private static final String INDEX_FILE = "index.json";

    /** 一个类别的元信息 */
    public static final class Entry {
        public final String key;     // 文件名用，只允许 [A-Za-z0-9_-]
        public final String name;    // 显示名，可中文
        public final File   binFile;

        public Entry(String key, String name, File binFile) {
            this.key = key;
            this.name = name;
            this.binFile = binFile;
        }
    }

    private final File mDir;
    private final Map<String, Entry> mEntries = new LinkedHashMap<>();
    private int mDim = 0;

    public ClassCenterStore(File dir) {
        mDir = dir;
        load();
    }

    // ------------------------------------------------------------------
    // 元数据
    // ------------------------------------------------------------------
    public File getDir() {
        return mDir;
    }

    public int getDim() {
        return mDim;
    }

    /** 类名安全化：只保留字母数字下划线横线，防止路径穿越。 */
    public static String safeKey(String raw) {
        if (raw == null) return "";
        String s = raw.trim().replaceAll("[^A-Za-z0-9_\\-]", "_");
        return s.isEmpty() ? "cls" : s;
    }

    public synchronized List<Entry> list() {
        return new ArrayList<>(mEntries.values());
    }

    public synchronized Entry get(String key) {
        return mEntries.get(key);
    }

    // ------------------------------------------------------------------
    // 写入：一类的样本平均
    // ------------------------------------------------------------------
    /**
     * 由多张图的特征合成一个类中心并落盘。
     *
     * @param key      类别标识（会做 {@link #safeKey}）
     * @param name     显示名
     * @param features 每张图提出来的特征，不允许为 null 项
     * @return 写入成功返回 true
     */
    public synchronized boolean putCenter(String key, String name, List<float[]> features)
            throws IOException {
        if (features == null || features.isEmpty()) return false;

        final int dim = features.get(0).length;
        if (dim <= 0) return false;

        double[] sum = new double[dim];
        int used = 0;
        for (float[] f : features) {
            if (f == null || f.length != dim) continue;
            for (int i = 0; i < dim; i++) sum[i] += f[i];
            used++;
        }
        if (used == 0) return false;

        // 平均 -> L2 归一化
        double norm = 0.0;
        for (int i = 0; i < dim; i++) {
            sum[i] /= used;
            norm += sum[i] * sum[i];
        }
        norm = Math.sqrt(norm);
        if (norm <= 1e-9) return false;

        float[] center = new float[dim];
        for (int i = 0; i < dim; i++) center[i] = (float) (sum[i] / norm);

        return putCenterVector(key, name, center);
    }

    /** 直接写入一个已归一化的中心向量。 */
    public synchronized boolean putCenterVector(String key, String name, float[] center)
            throws IOException {
        if (center == null || center.length == 0) return false;
        final String k = safeKey(key);
        if (mDim != 0 && center.length != mDim) {
            throw new IOException("维度不一致: 现有 " + mDim + " 新增 " + center.length);
        }

        if (!mDir.exists() && !mDir.mkdirs()) {
            throw new IOException("无法创建目录: " + mDir);
        }
        final File bin = new File(mDir, k + ".bin");

        ByteBuffer buf = ByteBuffer.allocate(center.length * 4);
        buf.order(ByteOrder.LITTLE_ENDIAN);
        for (float v : center) buf.putFloat(v);
        try (FileOutputStream fos = new FileOutputStream(bin)) {
            fos.write(buf.array());
        }

        mDim = center.length;
        mEntries.put(k, new Entry(k, name == null ? k : name, bin));
        saveIndex();
        return true;
    }

    public synchronized boolean remove(String key) throws IOException {
        final String k = safeKey(key);
        Entry e = mEntries.remove(k);
        if (e == null) return false;
        //noinspection ResultOfMethodCallIgnored
        if (e.binFile.exists()) e.binFile.delete();
        if (mEntries.isEmpty()) mDim = 0;
        saveIndex();
        return true;
    }

    public synchronized boolean rename(String key, String newName) throws IOException {
        final String k = safeKey(key);
        Entry e = mEntries.get(k);
        if (e == null) return false;
        mEntries.put(k, new Entry(k, newName == null ? k : newName, e.binFile));
        saveIndex();
        return true;
    }

    // ------------------------------------------------------------------
    // 读取
    // ------------------------------------------------------------------
    /** 读回一个类中心（已 L2 归一化）。失败返回 null。 */
    public static float[] readCenter(File binFile) {
        if (binFile == null || !binFile.exists()) return null;
        final long len = binFile.length();
        if (len <= 0 || len % 4 != 0) return null;
        try (FileInputStream fis = new FileInputStream(binFile)) {
            byte[] raw = new byte[(int) len];
            int off = 0;
            while (off < raw.length) {
                int n = fis.read(raw, off, raw.length - off);
                if (n < 0) break;
                off += n;
            }
            ByteBuffer b = ByteBuffer.wrap(raw, 0, off).order(ByteOrder.LITTLE_ENDIAN);
            int dim = off / 4;
            float[] v = new float[dim];
            float norm = 0f;
            for (int i = 0; i < dim; i++) {
                v[i] = b.getFloat();
                norm += v[i] * v[i];
            }
            // 文件被改坏也兜底归一化一次
            norm = (float) Math.sqrt(norm);
            if (norm > 1e-9f) {
                for (int i = 0; i < dim; i++) v[i] /= norm;
            }
            return v;
        } catch (Exception e) {
            return null;
        }
    }

    /** 余弦相似度（两边都已归一化时点积即可）。 */
    public static float cosine(float[] a, float[] b) {
        if (a == null || b == null || a.length != b.length) return -1f;
        float dot = 0f;
        for (int i = 0; i < a.length; i++) dot += a[i] * b[i];
        return Math.max(-1f, Math.min(1f, dot));
    }

    // ------------------------------------------------------------------
    // index.json
    // ------------------------------------------------------------------
    private void load() {
        final File idx = new File(mDir, INDEX_FILE);
        if (!idx.exists()) return;
        try (FileInputStream fis = new FileInputStream(idx)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] tmp = new byte[4096];
            int n;
            while ((n = fis.read(tmp)) > 0) bos.write(tmp, 0, n);
            JSONObject root = new JSONObject(new String(bos.toByteArray(), Charset.forName("UTF-8")));
            mDim = root.optInt("dim", 0);
            JSONArray arr = root.optJSONArray("classes");
            if (arr == null) return;
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                final String key = safeKey(o.optString("key"));
                final String name = o.optString("name", key);
                final File bin = new File(mDir, key + ".bin");
                if (bin.exists()) mEntries.put(key, new Entry(key, name, bin));
            }
        } catch (Exception e) {
            // index 损坏就当空库，bin 文件还在的话可以重新扫描
        }
    }

    private void saveIndex() throws IOException {
        JSONObject root = new JSONObject();
        try {
            root.put("dim", mDim);
            JSONArray arr = new JSONArray();
            for (Entry e : mEntries.values()) {
                JSONObject o = new JSONObject();
                o.put("key", e.key);
                o.put("name", e.name);
                arr.put(o);
            }
            root.put("classes", arr);
        } catch (Exception e) {
            throw new IOException("序列化 index 失败", e);
        }
        if (!mDir.exists() && !mDir.mkdirs()) throw new IOException("无法创建目录: " + mDir);
        try (FileOutputStream fos = new FileOutputStream(new File(mDir, INDEX_FILE))) {
            fos.write(root.toString().getBytes(Charset.forName("UTF-8")));
        }
    }

    /** 仅用于调试输出 */
    public synchronized String describe() {
        StringBuilder sb = new StringBuilder("dim=").append(mDim).append(" classes=[");
        for (Entry e : mEntries.values()) sb.append(e.key).append('/').append(e.name).append(' ');
        return sb.append(']').toString();
    }

    public List<Entry> sortedList() {
        List<Entry> l = list();
        Collections.sort(l, (a, b) -> a.key.compareTo(b.key));
        return l;
    }
}
