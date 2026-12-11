package com.example.cliprknn;

import android.graphics.Bitmap;
import android.util.Log;

/**
 * CLIP 图像编码器的 JNI 封装。
 *
 * <p>一个实例对应一个 native encoder 句柄，<b>可以同时创建多个</b>
 * （与原工程的全局单例不同）。用完后必须调用 {@link #release()}。
 *
 * <pre>
 *   ClipEncoder enc = new ClipEncoder();
 *   if (!enc.load("/sdcard/model.rknn")) { ... }
 *   float[] feat = enc.encode(bitmap);   // L2 归一化后的向量
 *   enc.release();
 * </pre>
 *
 * 输入约定：{@link Bitmap} 会被转成 0~255 的 RGB 字节（不 /255、不做 mean/std），
 * resize 和 center crop 全部在 native 侧完成，Java 只管把原图送进去。
 */
public class ClipEncoder {

    private static final String TAG = "ClipEncoder";

    static {
        System.loadLibrary("cliprknn");
    }

    private long mHandle = 0;
    private int mDim = 0;
    private int mInputSize = 0;

    /**
     * 加载 RKNN 模型文件。
     *
     * @param modelPath rknn 文件绝对路径（不能放在 assets 里，需先拷到 filesDir/cacheDir）
     * @return 是否加载成功
     */
    public boolean load(String modelPath) {
        if (mHandle != 0) release();
        mHandle = nativeCreate(modelPath);
        if (mHandle == 0) {
            Log.e(TAG, "load failed: " + modelPath);
            return false;
        }
        mDim = nativeOutputDim(mHandle);
        mInputSize = nativeInputSize(mHandle);
        Log.i(TAG, "loaded, dim=" + mDim + ", inputSize=" + mInputSize);
        return true;
    }

    public boolean isReady() {
        return mHandle != 0;
    }

    /** 模型输出向量维度（从张量自动推导，通常是 512）。未加载返回 -1。 */
    public int getDim() {
        return mDim;
    }

    /** 模型输入边长。未加载返回 -1。 */
    public int getInputSize() {
        return mInputSize;
    }

    /**
     * 提特征。返回 L2 归一化后的 embedding；失败返回 null。
     *
     * <p>注意：这是同步调用，耗时通常在十几到几十毫秒，<b>不要放主线程</b>。
     */
    public float[] encode(Bitmap bitmap) {
        if (mHandle == 0) {
            Log.e(TAG, "encode: not loaded");
            return null;
        }
        if (bitmap == null || bitmap.isRecycled()) {
            Log.e(TAG, "encode: invalid bitmap");
            return null;
        }
        final int w = bitmap.getWidth();
        final int h = bitmap.getHeight();
        final int[] px = new int[w * h];
        bitmap.getPixels(px, 0, w, 0, 0, w, h);

        // 0xAARRGGBB -> RGB 顺序字节
        final byte[] rgb = new byte[w * h * 3];
        for (int i = 0; i < px.length; i++) {
            final int p = px[i];
            rgb[i * 3]     = (byte) ((p >> 16) & 0xFF);  // R
            rgb[i * 3 + 1] = (byte) ((p >> 8) & 0xFF);   // G
            rgb[i * 3 + 2] = (byte) (p & 0xFF);          // B
        }
        return nativeEncode(mHandle, rgb, w, h);
    }

    /** 释放 native 资源，可重复调用。 */
    public void release() {
        if (mHandle != 0) {
            nativeDestroy(mHandle);
            mHandle = 0;
            mDim = 0;
            mInputSize = 0;
        }
    }

    // ---- native ----
    private static native long nativeCreate(String path);
    private static native float[] nativeEncode(long handle, byte[] rgb, int w, int h);
    private static native void nativeDestroy(long handle);
    private static native int nativeOutputDim(long handle);
    private static native int nativeInputSize(long handle);
}
