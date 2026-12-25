package com.videomax;
import android.app.Activity;
import android.content.Intent;
import android.graphics.*;
import android.net.Uri;
import android.os.*;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.util.*;

public class MainActivity extends Activity {
    static class Data implements Serializable {
        private static final long serialVersionUID = 1L;
        Net net = new Net();
        ArrayList<float[]> imgs = new ArrayList<>();
        ArrayList<String> caps = new ArrayList<>();
    }
    Data data = new Data();
    LinearLayout list;
    TextView status;
    EditText prompt;
    ImageView result;
    Button trainBtn;
    final ArrayList<EditText> edits = new ArrayList<>();
    volatile boolean training;
    Thread worker;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        try (ObjectInputStream in = new ObjectInputStream(new BufferedInputStream(openFileInput("model.bin")))) {
            data = (Data) in.readObject();
        } catch (Exception e) { /* ilk açılış */ }
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(40, 40, 40, 200);
        button(root, "1) Çöp adam fotoğrafı ekle", () -> {
            if (training) { toast("Önce eğitimi durdur"); return; }
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("image/*");
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(i, 1);
        });
        list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        root.addView(list);
        trainBtn = button(root, "2) Eğitimi başlat", this::toggle);
        status = new TextView(this);
        root.addView(status);
        prompt = new EditText(this);
        prompt.setHint("Prompt yaz");
        root.addView(prompt);
        button(root, "3) Üret", () -> {
            if (training) { toast("Önce eğitimi durdur"); return; }
            String p = prompt.getText().toString();
            if (data.net.steps == 0) { toast("Model henüz eğitilmedi"); return; }
            if (data.net.tokens(p, false).length == 0) toast("Bu kelimeler eğitimde yok");
            long seed = System.nanoTime();
            status.setText("Üretiliyor...");
            worker = new Thread(() -> {
                float[] img = data.net.sample(p, seed);
                runOnUiThread(() -> { show(result, img); status.setText("Bitti"); });
            });
            worker.start();
        });
        result = new ImageView(this);
        root.addView(result, new LinearLayout.LayoutParams(800, 800));
        button(root, "Modeli sıfırla (fotoğraflar kalır)", () -> {
            if (busy()) return;
            data.net = new Net();
            save();
            status.setText("Model sıfırlandı");
        });
        ScrollView scroll = new ScrollView(this);
        scroll.setFitsSystemWindows(true);
        scroll.addView(root);
        setContentView(scroll);
        refresh();
    }

    boolean busy() { return training || (worker != null && worker.isAlive()); }
    void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }

    Button button(LinearLayout parent, String text, Runnable action) {
        Button b = new Button(this);
        b.setText(text);
        b.setOnClickListener(v -> action.run());
        parent.addView(b);
        return b;
    }

    void show(ImageView view, float[] img) {
        int[] px = new int[Net.N];
        for (int i = 0; i < Net.N; i++) {
            int g = Math.max(0, Math.min(255, (int) ((1 - img[i]) * 127.5f)));
            px[i] = Color.rgb(g, g, g);
        }
        Bitmap small = Bitmap.createBitmap(px, Net.S, Net.S, Bitmap.Config.ARGB_8888);
        view.setImageBitmap(Bitmap.createScaledBitmap(small, 800, 800, true));
    }

    void refresh() {
        list.removeAllViews();
        edits.clear();
        for (int i = 0; i < data.imgs.size(); i++) {
            final int n = i;
            ImageView v = new ImageView(this);
            show(v, data.imgs.get(i));
            v.setOnLongClickListener(x -> {
                if (busy()) return true;
                readCaps();
                data.imgs.remove(n);
                data.caps.remove(n);
                save();
                refresh();
                return true;
            });
            list.addView(v, new LinearLayout.LayoutParams(300, 300));
            EditText e = new EditText(this);
            e.setHint("Bu fotoğrafın promtu (silmek için resme uzun bas)");
            e.setText(data.caps.get(i));
            list.addView(e);
            edits.add(e);
        }
    }

    void readCaps() {
        for (int i = 0; i < edits.size(); i++) data.caps.set(i, edits.get(i).getText().toString());
    }

    synchronized void save() {
        File tmp = new File(getFilesDir(), "model.tmp");
        try (ObjectOutputStream out = new ObjectOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
            out.writeObject(data);
        } catch (IOException e) { return; }
        tmp.renameTo(new File(getFilesDir(), "model.bin"));
    }

    void toggle() {
        if (training) { training = false; return; }
        if (busy()) return;
        readCaps();
        if (data.imgs.isEmpty()) { toast("Önce fotoğraf ekle"); return; }
        List<int[]> toks = new ArrayList<>();
        for (String c : data.caps) {
            int[] t = data.net.tokens(c, true);
            if (t.length == 0) { toast("Her fotoğrafın altına promt yaz"); return; }
            toks.add(t);
        }
        training = true;
        trainBtn.setText("Eğitimi durdur");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        worker = new Thread(() -> {
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND);
            for (int i = 1; i <= 48000 && training; i++) {
                float loss = data.net.train(data.imgs, toks);
                if (i % 20 == 0) {
                    String s = "Adım " + data.net.steps + "  hata " + String.format("%.4f", loss);
                    runOnUiThread(() -> status.setText(s));
                }
                if (i % 200 == 0) {
                    save();
                    float[] img = data.net.sample(data.caps.get(0), 1);
                    runOnUiThread(() -> show(result, img));
                }
                SystemClock.sleep(3);   // telefonu zorlamasın
            }
            save();
            training = false;
            runOnUiThread(() -> {
                trainBtn.setText("2) Eğitimi başlat");
                getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            });
        });
        worker.start();
    }

    @Override protected void onActivityResult(int code, int res, Intent d) {
        if (res != RESULT_OK || d == null) return;
        readCaps();
        ArrayList<Uri> uris = new ArrayList<>();
        if (d.getClipData() != null)
            for (int i = 0; i < d.getClipData().getItemCount(); i++) uris.add(d.getClipData().getItemAt(i).getUri());
        else uris.add(d.getData());
        for (Uri u : uris) {
            try {
                Bitmap b = ImageDecoder.decodeBitmap(ImageDecoder.createSource(getContentResolver(), u), (dec, info, src) -> {
                    dec.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                    float k = Math.min(1f, 400f / Math.max(info.getSize().getWidth(), info.getSize().getHeight()));
                    dec.setTargetSize(Math.max(1, (int) (info.getSize().getWidth() * k)), Math.max(1, (int) (info.getSize().getHeight() * k)));
                });
                int w = b.getWidth(), h = b.getHeight();
                int[] px = new int[w * h];
                b.getPixels(px, 0, w, 0, 0, w, h);
                float[] lum = new float[w * h];
                double mean = 0;
                for (int i = 0; i < px.length; i++) {
                    int c = px[i];
                    float a = Color.alpha(c) / 255f;
                    lum[i] = a * (.3f * Color.red(c) + .6f * Color.green(c) + .1f * Color.blue(c)) + (1 - a) * 255;
                    mean += lum[i] / (double) px.length;
                }
                boolean[] ink = new boolean[w * h];
                for (int i = 0; i < ink.length; i++) ink[i] = lum[i] < mean * .7;
                float[] img = Net.prepare(ink, w, h);
                if (img == null) { toast("Fotoğrafta çizgi bulunamadı"); continue; }
                data.imgs.add(img);
                data.caps.add("");
            } catch (IOException e) { toast("Fotoğraf açılamadı"); }
        }
        save();
        refresh();
    }

    @Override protected void onPause() {
        super.onPause();
        if (!busy()) { readCaps(); save(); }
    }
}
