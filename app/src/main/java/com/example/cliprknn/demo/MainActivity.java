package com.example.cliprknn.demo;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;

import com.example.cliprknn.ClassCenterStore;
import com.example.cliprknn.ClipClassifier;
import com.example.cliprknn.ClipEncoder;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 演示：拍照 → 提特征 → 存类中心 → 下次识别。
 *
 * <p>整个流程<b>不访问网络</b>，模型从 assets 拷到 filesDir 后完全本地推理。
 */
public class MainActivity extends AppCompatActivity {

    private static final int REQ_CAPTURE = 1001;
    private static final int REQ_GALLERY = 1002;
    private static final int REQ_CAMERA_PERM = 2001;

    /** 放模型文件的 assets 名，直接引用库里的常量，避免两处不一致 */
    private static final String MODEL_ASSET = ClipClassifier.MODEL_ASSET;
    /** 相似度下限，低于此值判为"不认识" */
    private static final float MIN_SCORE = 0.55f;

    private ClipClassifier mClf;
    private final ExecutorService mWork = Executors.newSingleThreadExecutor();
    private final Handler mUi = new Handler(Looper.getMainLooper());

    /** 待录入样本：类别 key -> 该类的 Bitmap 列表（仅在本次运行内存中） */
    private final Map<String, List<Bitmap>> mPending = new HashMap<>();

    private Bitmap mCurrent;

    private ImageView mIvImage;
    private TextView mTvResult, mTvLog, mTvModel;
    private EditText mEtName;
    private ScrollView mSvLog;

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        mIvImage = findViewById(R.id.ivImage);
        mTvResult = findViewById(R.id.tvResult);
        mTvLog = findViewById(R.id.tvLog);
        mTvModel = findViewById(R.id.tvModel);
        mEtName = findViewById(R.id.etName);
        mSvLog = findViewById(R.id.svLog);

        File modelDir = new File(getFilesDir(), "models");
        File centerDir = new File(getFilesDir(), "centers");
        mClf = new ClipClassifier(modelDir, centerDir);

        findViewById(R.id.btnCapture).setOnClickListener(v -> capture());
        findViewById(R.id.btnGallery).setOnClickListener(v -> gallery());
        findViewById(R.id.btnAdd).setOnClickListener(v -> addCurrent());
        findViewById(R.id.btnTrain).setOnClickListener(v -> train());
        findViewById(R.id.btnClassify).setOnClickListener(v -> classify());
        findViewById(R.id.btnList).setOnClickListener(v -> showList());

        initModel();
    }

    // ==================================================================
    // 模型初始化
    // ==================================================================
    private void initModel() {
        log("正在加载模型...");
        mWork.execute(() -> {
            final String msg;
            try {
                File model = ClipClassifier.stageAssetModel(this, MODEL_ASSET);
                boolean ok = mClf.ensureModel(model);
                if (ok) {
                    ClipEncoder enc = mClf.getEncoder();
                    msg = "模型就绪  dim=" + enc.getDim() + "  input=" + enc.getInputSize();
                } else {
                    msg = "模型加载失败，请检查 assets/" + MODEL_ASSET;
                }
            } catch (IOException e) {
                mUi.post(() -> {
                    mTvModel.setText("模型：缺失 assets/" + MODEL_ASSET);
                    log("assets 里没有 " + MODEL_ASSET + "，把这个文件放到 app/src/main/assets/ 下");
                    log("  " + e.getMessage());
                });
                return;
            }
            mUi.post(() -> {
                mTvModel.setText(msg);
                log(msg);
                refreshCount();
            });
        });
    }

    // ==================================================================
    // 取图
    // ==================================================================
    private void capture() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA_PERM);
            return;
        }
        startActivityForResult(new Intent(MediaStore.ACTION_IMAGE_CAPTURE), REQ_CAPTURE);
    }

    private void gallery() {
        Intent i = new Intent(Intent.ACTION_GET_CONTENT);
        i.setType("image/*");
        startActivityForResult(i, REQ_GALLERY);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_CAMERA_PERM && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            capture();
        } else if (requestCode == REQ_CAMERA_PERM) {
            toast("没有相机权限，用「选图」代替");
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;

        if (requestCode == REQ_CAPTURE) {
            Object extra = data.getExtras() != null ? data.getExtras().get("data") : null;
            if (extra instanceof Bitmap) {
                setCurrent((Bitmap) extra);
                log("已拍照 " + mCurrent.getWidth() + "x" + mCurrent.getHeight());
            }
        } else if (requestCode == REQ_GALLERY) {
            Uri uri = data.getData();
            if (uri == null) return;
            mWork.execute(() -> {
                Bitmap bmp = decode(uri);
                if (bmp == null) return;
                mUi.post(() -> {
                    setCurrent(bmp);
                    log("已选图 " + bmp.getWidth() + "x" + bmp.getHeight());
                });
            });
        }
    }

    private Bitmap decode(Uri uri) {
        // 只解码前 2MB，避免超大图 OOM
        try (InputStream is = getContentResolver().openInputStream(uri)) {
            BitmapFactory.Options o = new BitmapFactory.Options();
            o.inJustDecodeBounds = true;
            BitmapFactory.decodeStream(is, null, o);
            if (o.outWidth <= 0) return null;
            int sample = 1;
            while (o.outWidth / (sample * 2) >= 1024) sample *= 2;
            try (InputStream is2 = getContentResolver().openInputStream(uri)) {
                BitmapFactory.Options o2 = new BitmapFactory.Options();
                o2.inSampleSize = sample;
                return BitmapFactory.decodeStream(is2, null, o2);
            }
        } catch (Exception e) {
            return null;
        }
    }

    private void setCurrent(Bitmap bmp) {
        if (mCurrent != null && mCurrent != bmp && !mCurrent.isRecycled()) mCurrent.recycle();
        mCurrent = bmp;
        mIvImage.setImageBitmap(bmp);
        mTvResult.setText("已载入图片，可录入或识别");
    }

    // ==================================================================
    // 录入 / 训练 / 识别
    // ==================================================================
    private String currentName() {
        String n = mEtName.getText().toString().trim();
        return n.isEmpty() ? "" : n;
    }

    private void addCurrent() {
        if (!checkImageReady()) return;
        final String name = currentName();
        if (name.isEmpty()) {
            toast("先填类别名");
            return;
        }
        final String key = ClassCenterStore.safeKey(name);
        // 记录到待录入列表
        List<Bitmap> list = mPending.get(key);
        if (list == null) {
            list = new ArrayList<>();
            mPending.put(key, list);
        }
        // 复制一份，避免用户接着换图时被回收
        list.add(mCurrent.copy(Bitmap.Config.ARGB_8888, false));
        log("➕ " + name + " 已加入第 " + list.size() + " 张样本（点「生成类中心」提交）");
    }

    private void train() {
        final String name = currentName();
        if (name.isEmpty()) {
            toast("先填类别名");
            return;
        }
        final String key = ClassCenterStore.safeKey(name);
        final List<Bitmap> samples = mPending.remove(key);
        if (samples == null || samples.isEmpty()) {
            toast("「" + name + "」还没有样本，先点「录入当前图片」");
            return;
        }
        log("开始生成 " + name + " 的类中心，共 " + samples.size() + " 张...");
        mWork.execute(() -> {
            String msg;
            try {
                int used = mClf.addSamples(key, name, samples);
                msg = used > 0
                        ? "✅ " + name + " 类中心已生成（" + used + "/" + samples.size() + " 张）"
                        : "❌ 生成失败：所有样本提特征都失败了";
            } catch (IOException e) {
                msg = "❌ 写入失败：" + e.getMessage();
            }
            final String m = msg;
            mUi.post(() -> {
                log(m);
                for (Bitmap b : samples) if (b != null && !b.isRecycled()) b.recycle();
                refreshCount();
            });
        });
    }

    private void classify() {
        if (!checkImageReady()) return;
        if (mClf.getStore().list().isEmpty()) {
            toast("还没有录入任何类别");
            return;
        }
        final Bitmap target = mCurrent;
        log("识别中...");
        mWork.execute(() -> {
            List<ClipClassifier.Result> all = mClf.rank(target);
            final StringBuilder sb = new StringBuilder();
            if (all.isEmpty()) {
                sb.append("识别失败（特征提取返回空）");
            } else {
                sb.append("匹配：").append(all.get(0).name)
                        .append(String.format("  sim=%.4f", all.get(0).score));
                if (all.get(0).score < MIN_SCORE) sb.append("  → 低于阈值判为「不认识」");
                sb.append("\n");
                for (int i = 0; i < Math.min(5, all.size()); i++) {
                    sb.append(String.format("  #%d %s %.4f%n", i + 1, all.get(i).name, all.get(i).score));
                }
            }
            mUi.post(() -> {
                mTvResult.setText(sb.toString().trim());
                log(sb.toString().trim());
            });
        });
    }

    private void showList() {
        List<ClassCenterStore.Entry> list = mClf.getStore().list();
        if (list.isEmpty()) {
            new AlertDialog.Builder(this).setTitle("已录入类别（0）")
                    .setMessage("还没有录入任何类别").setPositiveButton("好", null).show();
            return;
        }
        StringBuilder sb = new StringBuilder();
        for (ClassCenterStore.Entry e : list) {
            sb.append("• ").append(e.name).append("   [").append(e.key).append("]  ")
                    .append(e.binFile.length() / 4).append(" 维\n");
        }
        sb.append("\n目录：").append(mClf.getStore().getDir()).append("\n");
        sb.append("dim=").append(mClf.getStore().getDim());
        new AlertDialog.Builder(this)
                .setTitle("已录入类别（" + list.size() + "）")
                .setMessage(sb.toString())
                .setPositiveButton("好", null)
                .show();
    }

    // ==================================================================
    // 工具
    // ==================================================================
    private boolean checkImageReady() {
        if (!mClf.getEncoder().isReady()) {
            toast("模型还没加载好");
            return false;
        }
        if (mCurrent == null || mCurrent.isRecycled()) {
            toast("先拍照或选一张图");
            return false;
        }
        return true;
    }

    private void refreshCount() {
        log("当前已录入 " + mClf.getStore().list().size() + " 个类别");
    }

    private void log(String s) {
        mTvLog.append(s + "\n");
        mSvLog.post(() -> mSvLog.fullScroll(View.FOCUS_DOWN));
    }

    private void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_SHORT).show();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        mWork.execute(mClf::release);
        mWork.shutdown();
        for (List<Bitmap> l : mPending.values()) {
            for (Bitmap b : l) if (b != null && !b.isRecycled()) b.recycle();
        }
        if (mCurrent != null && !mCurrent.isRecycled()) mCurrent.recycle();
    }
}
