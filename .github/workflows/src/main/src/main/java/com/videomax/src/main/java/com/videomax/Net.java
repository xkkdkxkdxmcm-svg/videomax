package com.videomax;
import java.util.*;
import java.io.Serializable;

/** Sıfırdan yazılmış metin koşullu difüzyon ağı. Hazır model ve kütüphane yok. */
public class Net implements Serializable {
    private static final long serialVersionUID = 1L;
    public static final int S = 32, N = S * S;
    static final int T = 16, E = 32, H = 256, V = 200, IN = N + T + E, B = 8;

    static class P implements Serializable {          // ağırlık + Adam durumu
        private static final long serialVersionUID = 1L;
        float[] v, g, m, s;
        P(int n, double scale, Random r) {
            v = new float[n]; g = new float[n]; m = new float[n]; s = new float[n];
            for (int i = 0; i < n; i++) v[i] = (float) (r.nextGaussian() * scale);
        }
        void step(float lr, float c1, float c2) {
            for (int i = 0; i < v.length; i++) {
                m[i] = .9f * m[i] + .1f * g[i];
                s[i] = .999f * s[i] + .001f * g[i] * g[i];
                v[i] -= lr * (m[i] / c1) / ((float) Math.sqrt(s[i] / c2) + 1e-8f);
                g[i] = 0;
            }
        }
    }

    final Random r = new Random();
    final P emb = new P(V * E, 1, r);
    final P w1 = new P(H * IN, 1 / Math.sqrt(IN), r), b1 = new P(H, 0, r);
    final P w2 = new P(H * H, 1 / Math.sqrt(H), r), b2 = new P(H, 0, r);
    final P w3 = new P(N * H, .1 / Math.sqrt(H), r), b3 = new P(N, 0, r);
    final HashMap<String, Integer> words = new HashMap<>();
    public int steps = 0;
    final float[] in = new float[IN], z1 = new float[H], h1 = new float[H],
            z2 = new float[H], h2 = new float[H], out = new float[N];

    public int[] tokens(String text, boolean add) {
        ArrayList<Integer> l = new ArrayList<>();
        for (String w : text.toLowerCase(new Locale("tr")).split("[^\\p{L}\\p{N}]+")) {
            if (w.isEmpty()) continue;
            if (add && !words.containsKey(w) && words.size() < V) words.put(w, words.size());
            if (words.containsKey(w)) l.add(words.get(w));
        }
        int[] a = new int[l.size()];
        for (int i = 0; i < a.length; i++) a[i] = l.get(i);
        return a;
    }

    static double abar(double u) {                    // kosinüs gürültü takvimi
        double c = Math.cos((u + .008) / 1.008 * Math.PI / 2);
        return c * c;
    }

    static float sig(float z) { return (float) (1 / (1 + Math.exp(-z))); }

    static void linear(P w, P b, float[] x, float[] y) {
        for (int i = 0, k = 0; i < y.length; i++) {
            float sum = b.v[i];
            for (int j = 0; j < x.length; j++) sum += w.v[k++] * x[j];
            y[i] = sum;
        }
    }

    static void back(P w, P b, float[] x, float[] dy, float[] dx) {
        for (int i = 0; i < dy.length; i++) {
            float d = dy[i];
            b.g[i] += d;
            for (int j = 0, k = i * x.length; j < x.length; j++, k++) {
                w.g[k] += d * x[j];
                dx[j] += d * w.v[k];
            }
        }
    }

    void forward(float[] x, double u, int[] tok) {
        System.arraycopy(x, 0, in, 0, N);
        for (int i = 0; i < T / 2; i++) {
            double f = u * Math.pow(2, i) * Math.PI / 2;
            in[N + 2 * i] = (float) Math.sin(f);
            in[N + 2 * i + 1] = (float) Math.cos(f);
        }
        Arrays.fill(in, N + T, IN, 0);
        for (int t : tok)
            for (int k = 0; k < E; k++) in[N + T + k] += emb.v[t * E + k] / (float) Math.sqrt(tok.length);
        linear(w1, b1, in, z1);
        for (int i = 0; i < H; i++) h1[i] = z1[i] * sig(z1[i]);
        linear(w2, b2, h1, z2);
        for (int i = 0; i < H; i++) h2[i] = z2[i] * sig(z2[i]) + h1[i];
        linear(w3, b3, h2, out);
    }

    static float dsilu(float z) { float s = sig(z); return s + z * s * (1 - s); }

    void backward(float[] dOut, int[] tok) {
        float[] d2h = new float[H], d2 = new float[H], d1 = new float[H], dIn = new float[IN];
        back(w3, b3, h2, dOut, d2h);
        for (int i = 0; i < H; i++) d2[i] = d2h[i] * dsilu(z2[i]);
        float[] d1h = d2h.clone();
        back(w2, b2, h1, d2, d1h);
        for (int i = 0; i < H; i++) d1[i] = d1h[i] * dsilu(z1[i]);
        back(w1, b1, in, d1, dIn);
        for (int t : tok)
            for (int k = 0; k < E; k++) emb.g[t * E + k] += dIn[N + T + k] / (float) Math.sqrt(tok.length);
    }

    /** Bir eğitim adımı (8 örnek). Ortalama hatayı döndürür. */
    public float train(List<float[]> imgs, List<int[]> toks) {
        float loss = 0;
        float[] x0 = new float[N], xt = new float[N], d = new float[N];
        for (int b = 0; b < B; b++) {
            int n = r.nextInt(imgs.size()), dx = r.nextInt(3) - 1, dy = r.nextInt(3) - 1;
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++) {
                    int sx = x - dx, sy = y - dy;
                    x0[y * S + x] = sx < 0 || sy < 0 || sx >= S || sy >= S ? -1 : imgs.get(n)[sy * S + sx];
                }
            double u = r.nextDouble(), a = abar(u);
            for (int i = 0; i < N; i++)
                xt[i] = (float) (Math.sqrt(a) * x0[i] + Math.sqrt(1 - a) * r.nextGaussian());
            int[] tok = r.nextInt(10) == 0 ? new int[0] : toks.get(n);   // koşulsuz eğitim
            forward(xt, u, tok);
            for (int i = 0; i < N; i++) {
                float e = out[i] - x0[i];
                loss += e * e / (N * B);
                d[i] = e / B;
            }
            backward(d, tok);
        }
        steps++;
        float c1 = (float) (1 - Math.pow(.9, steps)), c2 = (float) (1 - Math.pow(.999, steps));
        for (P p : new P[]{emb, w1, b1, w2, b2, w3, b3}) p.step(.001f, c1, c2);
        return loss;
    }

    /** Saf gürültüden 40 adımda görüntü üretir (DDIM). */
    public float[] sample(String prompt, long seed) {
        Random g = new Random(seed);
        int[] tok = tokens(prompt, false);
        float[] x = new float[N], c = new float[N];
        for (int i = 0; i < N; i++) x[i] = (float) g.nextGaussian();
        for (int s = 40; s > 0; s--) {
            double u = s / 40.0, a = abar(u), next = abar((s - 1) / 40.0);
            forward(x, u, tok);
            System.arraycopy(out, 0, c, 0, N);
            forward(x, u, new int[0]);
            for (int i = 0; i < N; i++) {
                double x0 = Math.max(-1, Math.min(1, out[i] + 2 * (c[i] - out[i])));
                double eps = (x[i] - Math.sqrt(a) * x0) / Math.sqrt(1 - a);
                x[i] = (float) (Math.sqrt(next) * x0 + Math.sqrt(1 - next) * eps);
            }
        }
        return x;
    }

    /** Siyah çizgileri kırpar, ortalar, 32x32'ye indirir. +1 mürekkep, -1 beyaz. */
    public static float[] prepare(boolean[] ink, int w, int h) {
        int l = w, t = h, rr = -1, bb = -1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (ink[y * w + x]) { l = Math.min(l, x); rr = Math.max(rr, x); t = Math.min(t, y); bb = Math.max(bb, y); }
        if (rr < 0) return null;
        float side = Math.max(rr - l, bb - t) * 1.15f + 1, ox = (l + rr - side) / 2, oy = (t + bb - side) / 2;
        float[] count = new float[N], img = new float[N];
        for (int y = t; y <= bb; y++)
            for (int x = l; x <= rr; x++)
                if (ink[y * w + x]) count[(int) ((y - oy) * S / side) * S + (int) ((x - ox) * S / side)]++;
        float area = (side / S) * (side / S);
        for (int i = 0; i < N; i++) img[i] = Math.min(1, 3 * count[i] / area) * 2 - 1;
        return img;
    }
}
