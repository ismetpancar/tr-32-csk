import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc

ALPHABET = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ .*"
CHAR_TO_IDX = {ch: i for i, ch in enumerate(ALPHABET)}
IDX_TO_CHAR = {i: ch for i, ch in enumerate(ALPHABET)}
M_SIZE = len(ALPHABET)

CP1254_BYTES = {
    ch: (
        {
            "Ç": 0xC7,
            "Ğ": 0xD0,
            "İ": 0xDD,
            "Ö": 0xD6,
            "Ş": 0xDE,
            "Ü": 0xDC,
        }[ch]
        if ch in "ÇĞİÖŞÜ"
        else ord(ch)
    )
    for ch in ALPHABET
}
BYTE_TO_CHAR = {v: k for k, v in CP1254_BYTES.items()}

V_RGB = np.array([[0.734, 0.265], [0.011, 0.733], [0.169, 0.007]], dtype=np.float64)
C_W = np.mean(V_RGB, axis=0)
M_MAT = np.vstack([V_RGB.T, np.ones(3, dtype=np.float64)])
M_INV = np.linalg.inv(M_MAT)

TRAIN_TEXT_DEFAULT = """
Görünür ışık haberleşmesi son yıllarda kablosuz iletişim alanında önemli bir araştırma konusu haline gelmiştir.
Radyo frekansı spektrumundaki yoğunluk arttıkça optik tabanlı kısa mesafeli veri aktarımı daha fazla dikkat çekmektedir.
Işık yayan diyotların hem aydınlatma hem de veri iletimi amacıyla birlikte kullanılması enerji verimliliği açısından büyük avantaj sunar.
Renk kaydırmalı anahtarlama yönteminde bilgi ışık şiddeti yerine üç temel rengin güç oranlarıyla temsil edilir.
Toplam optik gücün sabit tutulması sayesinde insan gözünü rahatsız eden titreşim ve parlaklık dalgalanması oluşmaz.
Türkçe sondan eklemeli yapısı ve ünlü uyumu nedeniyle güçlü bir istatistiksel karakter dağılımına sahiptir.
Günlük metinlerde sesli harfler ile belirli ünsüzler diğer harflere kıyasla çok daha yüksek sıklıkta kullanılır.
Haberleşme mühendisliğinde kanal gürültüsü altında hata oranını düşürmek için kaynak istatistiklerinden yararlanmak etkilidir.
Bilgisayar mühendisliği öğrencileri algoritma tasarımı, veri yapıları, ağ protokolleri ve sayısal işaret işleme alanlarında projeler geliştirir.
Kapalı mekanlarda çalışan kablosuz sensör ağları, hastane otomasyon sistemleri ve akıllı bina uygulamaları elektromanyetik girişime duyarlıdır.
Bu tür ortamlarda optik bağlantılar hem güvenli hem de kararlı bir iletişim kanalı oluşturur.
Alıcı tarafında bulunan fotodiyot dizisi gelen ışığın kırmızı, yeşil ve mavi bileşenlerini ölçerek renk koordinatlarını hesaplar.
Ortam ışığı ve elektronik devre ısıl gürültüsü ölçülen koordinatlarda sapmalara yol açabilir.
Dil modeli destekli çözücüler, ardışık harflerin birlikte görülme olasılıklarını kullanarak komşu renk karışıklıklarını düzeltebilir.
Viterbi algoritması dinamik programlama yaklaşımıyla tüm dizide en yüksek sonsal olasılığa sahip karakter dizisini verimli biçimde bulur.
Doğal dil işleme ve fiziksel katman haberleşmesinin birleşimi yeni nesil akıllı iletim protokollerine kapı aralamaktadır.
Türkiye kıyılarında yaz aylarında güneş ışığı yoğunluğu artarken kapalı alan aydınlatması yıl boyunca sabit kalır.
Üniversitelerde yürütülen bilimsel çalışmalar, deneysel simülasyonlar ve matematiksel modellerle desteklendiğinde uluslararası alanda karşılık bulur.
İskenderun, Ankara, İstanbul, İzmir, Bursa, Adana, Antalya, Konya, Kayseri ve Trabzon gibi şehirlerde teknoloji etkinlikleri düzenlenmektedir.
Mühendislik tasarımlarında basitlik, düşük donanım maliyeti ve tekrarlanabilir ölçüm sonuçları temel başarı ölçütleridir.
"""

TEST_TEXT_DEFAULT = """
Merhaba dünya. Görünür ışık haberleşmesi ile Türkçe mesajlaşma testi başarıyla yürütülmektedir.
Renk uzayında sık kullanılan harfler geniş karar bölgelerine yerleştirildiğinde gürültü dayanıklılığı belirgin biçimde yükselir.
Alıcı katmanında çalışan ikili harf geçişli çözücü, ek yedek bit göndermeden hatalı sembolleri bağlam yardımıyla onarır.
Kırmızı, yeşil ve mavi ışık kaynaklarının anlık güç dengesi korunduğu için aydınlatma kalitesi bozulmaz.
Önerilen yaklaşım standart on altı sembollü kodlamaya göre harf başına gereken darbe sayısını yarıya indirir.
Bilimsel değerlendirme sırasında farklı sinyal gürültü oranlarında karakter hata oranı ve kelime hata oranı birlikte ölçülür.
"""


def normalize_turkish(text):
    tr_map = str.maketrans("iıçğöşü", "İIÇĞÖŞÜ")
    text = text.translate(tr_map).upper()
    valid = set(ALPHABET)
    cleaned = "".join(ch if ch in valid else " " for ch in text)
    return " ".join(cleaned.split())


def load_corpora():
    if os.path.exists("train_corpus.txt"):
        with open("train_corpus.txt", "r", encoding="utf-8") as f:
            train_raw = f.read()
    else:
        train_raw = TRAIN_TEXT_DEFAULT
    if os.path.exists("test_corpus.txt"):
        with open("test_corpus.txt", "r", encoding="utf-8") as f:
            test_raw = f.read()
    else:
        test_raw = TEST_TEXT_DEFAULT
    return normalize_turkish(train_raw), normalize_turkish(test_raw)


def xy_to_uv_prime(xy):
    x = xy[..., 0]
    y = xy[..., 1]
    denom = -2.0 * x + 12.0 * y + 3.0
    u_p = 4.0 * x / denom
    v_p = 9.0 * y / denom
    return np.stack([u_p, v_p], axis=-1)


UV_W = xy_to_uv_prime(C_W)


def project_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def build_language_model(train_text, alpha=0.1):
    indices = np.array([CHAR_TO_IDX[ch] for ch in train_text], dtype=np.int32)
    unigram_counts = np.bincount(indices, minlength=M_SIZE).astype(np.float64)
    probs = (unigram_counts + alpha) / (np.sum(unigram_counts) + M_SIZE * alpha)
    trans_counts = np.zeros((M_SIZE, M_SIZE), dtype=np.float64)
    np.add.at(trans_counts, (indices[:-1], indices[1:]), 1.0)
    trans_probs = (trans_counts + alpha) / (
        np.sum(trans_counts, axis=1, keepdims=True) + M_SIZE * alpha
    )
    return probs, np.log(probs), np.log(trans_probs)


def build_ieee_16_csk():
    pts = []
    for i in range(4):
        for j in range(4 - i):
            k = 3 - i - j
            pts.append([i / 3.0, j / 3.0, k / 3.0])
    centroids = [
        [7 / 9, 1 / 9, 1 / 9],
        [1 / 9, 7 / 9, 1 / 9],
        [1 / 9, 1 / 9, 7 / 9],
        [4 / 9, 4 / 9, 1 / 9],
        [4 / 9, 1 / 9, 4 / 9],
        [1 / 9, 4 / 9, 4 / 9],
    ]
    pts.extend(centroids)
    P = np.array(pts, dtype=np.float64)
    return P @ V_RGB


def init_uniform_32_bary():
    pts = []
    for i in range(7):
        for j in range(7 - i):
            k = 6 - i - j
            pts.append([i / 6.0, j / 6.0, k / 6.0])
    extras = [
        [3.5 / 6.0, 1.25 / 6.0, 1.25 / 6.0],
        [1.25 / 6.0, 3.5 / 6.0, 1.25 / 6.0],
        [1.25 / 6.0, 1.25 / 6.0, 3.5 / 6.0],
        [2.5 / 6.0, 2.5 / 6.0, 1.0 / 6.0],
    ]
    pts.extend(extras)
    return np.array(pts, dtype=np.float64)


def init_tr32_bary(probs):
    order = np.argsort(probs)[::-1]
    P = np.zeros((M_SIZE, 3), dtype=np.float64)
    P[order[0]] = [1 / 3, 1 / 3, 1 / 3]
    corners = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for idx, c in zip(order[1:4], corners):
        P[idx] = c
    edges = [
        [2 / 3, 1 / 3, 0.0],
        [1 / 3, 2 / 3, 0.0],
        [0.0, 2 / 3, 1 / 3],
        [0.0, 1 / 3, 2 / 3],
        [1 / 3, 0.0, 2 / 3],
        [2 / 3, 0.0, 1 / 3],
    ]
    for idx, e in zip(order[4:10], edges):
        P[idx] = e
    interior = []
    for i in range(1, 8):
        for j in range(1, 9 - i):
            k = 9 - i - j
            if k >= 1 and not (i == 3 and j == 3 and k == 3):
                interior.append([i / 9.0, j / 9.0, k / 9.0])
    interior = np.array(interior, dtype=np.float64)
    d_center = np.linalg.norm(interior @ V_RGB - C_W, axis=1)
    interior = interior[np.argsort(d_center)[::-1]]
    pick = np.linspace(0, len(interior) - 1, M_SIZE - 10, dtype=int)
    for idx, pt in zip(order[10:], interior[pick]):
        P[idx] = pt
    return P


def constellation_cost(P, probs, sigma_opt, d_floor, eps_uv, w_white, w_dist):
    C = P @ V_RGB
    diff = C[:, None, :] - C[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
    np.fill_diagonal(dist, np.inf)
    q_mat = 0.5 * erfc(dist / (2.0 * np.sqrt(2.0) * sigma_opt))
    ser_bound = np.sum(probs[:, None] * q_mat)
    c_mean = probs @ C
    duv = np.linalg.norm(xy_to_uv_prime(c_mean) - UV_W)
    pen_white = w_white * max(0.0, duv - eps_uv) ** 2
    viol = np.maximum(0.0, d_floor - dist)
    pen_dist = w_dist * 0.5 * np.sum(viol * viol)
    return ser_bound + pen_white + pen_dist


def optimize_constellation(
    P_init,
    probs,
    sigma_opt=0.038,
    d_floor=0.055,
    eps_uv=0.004,
    w_white=8000.0,
    w_dist=2500.0,
    n_iter=8000,
    seed=42,
):
    rng = np.random.default_rng(seed)
    P = P_init.copy()
    best_P = P.copy()
    curr_cost = constellation_cost(P, probs, sigma_opt, d_floor, eps_uv, w_white, w_dist)
    best_cost = curr_cost
    t0, t1 = 0.05, 1e-5
    for step in range(n_iter):
        frac = step / float(n_iter)
        temp = t0 * ((t1 / t0) ** frac)
        scale = 0.14 * (1.0 - 0.85 * frac)
        k = rng.integers(0, M_SIZE)
        old_p = P[k].copy()
        P[k] = project_simplex(old_p + rng.normal(0.0, scale, size=3))
        new_cost = constellation_cost(P, probs, sigma_opt, d_floor, eps_uv, w_white, w_dist)
        delta = new_cost - curr_cost
        if delta < 0.0 or rng.random() < np.exp(-delta / temp):
            curr_cost = new_cost
            if new_cost < best_cost:
                best_cost = new_cost
                best_P = P.copy()
        else:
            P[k] = old_p
    return best_P @ V_RGB


def word_error_rate(ref_text, hyp_text):
    ref_words = ref_text.split()
    hyp_words = hyp_text.split()
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return 0.0
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return dp[n, m] / float(n)


def viterbi_decode(obs_xy, const_xy, log_prior, log_trans, sigma, lam):
    T = len(obs_xy)
    diff = obs_xy[:, None, :] - const_xy[None, :, :]
    emit = -np.sum(diff * diff, axis=2) / (2.0 * sigma * sigma)
    dp = lam * log_prior + emit[0]
    backptr = np.zeros((T, M_SIZE), dtype=np.int32)
    trans_w = lam * log_trans
    idx_range = np.arange(M_SIZE)
    for t in range(1, T):
        scores = dp[:, None] + trans_w
        best_prev = np.argmax(scores, axis=0)
        backptr[t] = best_prev
        dp = scores[best_prev, idx_range] + emit[t]
    path = np.zeros(T, dtype=np.int32)
    path[T - 1] = np.argmax(dp)
    for t in range(T - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]
    return path


def ml_decode(obs_xy, const_xy):
    diff = obs_xy[:, None, :] - const_xy[None, :, :]
    return np.argmin(np.sum(diff * diff, axis=2), axis=1)


def simulate_16csk(test_text, const_16, sigma, rng):
    bytes_arr = np.array([CP1254_BYTES[ch] for ch in test_text], dtype=np.int32)
    hi = bytes_arr >> 4
    lo = bytes_arr & 0x0F
    sym_idx = np.empty(2 * len(bytes_arr), dtype=np.int32)
    sym_idx[0::2] = hi
    sym_idx[1::2] = lo
    tx = const_16[sym_idx]
    rx = tx + rng.normal(0.0, sigma, size=tx.shape)
    hat_idx = ml_decode(rx, const_16)
    hat_bytes = (hat_idx[0::2] << 4) | hat_idx[1::2]
    cer = np.mean(hat_bytes != bytes_arr)
    hyp_text = "".join(BYTE_TO_CHAR.get(int(b), "?") for b in hat_bytes)
    wer = word_error_rate(test_text, hyp_text)
    duv = np.linalg.norm(xy_to_uv_prime(np.mean(tx, axis=0)) - UV_W)
    return cer, wer, duv


def simulate_32csk(
    test_text,
    test_idx,
    const_32,
    sigma,
    rng,
    log_prior=None,
    log_trans=None,
    lam=0.0,
):
    tx = const_32[test_idx]
    rx = tx + rng.normal(0.0, sigma, size=tx.shape)
    if lam > 0.0 and log_prior is not None and log_trans is not None:
        hat_idx = viterbi_decode(rx, const_32, log_prior, log_trans, sigma, lam)
    else:
        hat_idx = ml_decode(rx, const_32)
    cer = np.mean(hat_idx != test_idx)
    hyp_text = "".join(IDX_TO_CHAR[int(i)] for i in hat_idx)
    wer = word_error_rate(test_text, hyp_text)
    duv = np.linalg.norm(xy_to_uv_prime(np.mean(tx, axis=0)) - UV_W)
    return cer, wer, duv, hyp_text


def plot_constellations(const_unif, const_tr, probs, filename="fig1_constellations.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), dpi=300)
    gx = np.linspace(0.0, 0.75, 420)
    gy = np.linspace(0.0, 0.75, 420)
    XX, YY = np.meshgrid(gx, gy)
    pts = np.stack([XX.ravel(), YY.ravel(), np.ones(XX.size)], axis=1)
    bary = pts @ M_INV.T
    inside = np.all(bary >= -1e-6, axis=1).reshape(XX.shape)
    xy_grid = np.stack([XX.ravel(), YY.ravel()], axis=1)
    tri_closed = np.vstack([V_RGB, V_RGB[0]])

    titles = ["Tekdüze (Uniform) 32-CSK", "Önerilen TR-32-CSK (Türkçe Sıklık Uyarlamalı)"]
    for ax, const, title in zip(axes, [const_unif, const_tr], titles):
        dists = np.sum((xy_grid[:, None, :] - const[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(dists, axis=1).reshape(XX.shape)
        edge = np.zeros_like(inside, dtype=bool)
        edge[:-1, :] |= (nearest[:-1, :] != nearest[1:, :]) & inside[:-1, :] & inside[1:, :]
        edge[:, :-1] |= (nearest[:, :-1] != nearest[:, 1:]) & inside[:, :-1] & inside[:, 1:]
        bg = np.ones((XX.shape[0], XX.shape[1], 3), dtype=np.float64)
        bg[inside] = [0.95, 0.97, 0.99]
        bg[edge] = [0.55, 0.60, 0.68]
        ax.imshow(bg, origin="lower", extent=[0.0, 0.75, 0.0, 0.75], aspect="equal")
        ax.plot(tri_closed[:, 0], tri_closed[:, 1], "k-", linewidth=1.6)
        ax.scatter(C_W[0], C_W[1], marker="x", s=70, color="black", zorder=4, label="Beyaz Nokta (W)")
        sizes = 28 + 380 * probs
        sc = ax.scatter(
            const[:, 0],
            const[:, 1],
            s=sizes,
            c=probs,
            cmap="viridis",
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
        )
        for i, (cx, cy) in enumerate(const):
            lbl = "SP" if ALPHABET[i] == " " else ("SNK" if ALPHABET[i] == "*" else ALPHABET[i])
            ax.annotate(
                lbl,
                (cx, cy),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=7.5,
                fontweight="bold" if probs[i] > 0.045 else "normal",
                zorder=6,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("CIE 1931 x", fontsize=10)
        ax.set_ylabel("CIE 1931 y", fontsize=10)
        ax.set_xlim(0.0, 0.76)
        ax.set_ylim(0.0, 0.76)
        ax.grid(True, linestyle=":", alpha=0.35)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("Karakter Kullanım Olasılığı ($p_i$)", fontsize=9.5)
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_snr_cer(snr_db, results, filename="fig2_snr_cer.png"):
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)
    styles = [
        ("ASCII + IEEE 16-CSK (ML)", "o--", "#4c72b0"),
        ("Tekdüze 32-CSK (ML)", "s-.", "#dd8452"),
        ("TR-32-CSK (ML)", "^-", "#55a868"),
        ("TR-32-CSK + MAP-Viterbi", "D-", "#c44e52"),
    ]
    for name, fmt, color in styles:
        vals = np.maximum(results[name], 1e-5)
        ax.semilogy(snr_db, vals, fmt, color=color, linewidth=2.0, markersize=6, label=name)
    ax.set_xlabel("Sinyal-Gürültü Oranı — SNR (dB)", fontsize=11)
    ax.set_ylabel("Karakter Hata Oranı (CER)", fontsize=11)
    ax.set_title("AWGN Optik Kanalda SNR – CER Başarım Karşılaştırması", fontsize=11.5, fontweight="bold")
    ax.set_ylim(1e-4, 1.0)
    ax.set_xlim(snr_db[0], snr_db[-1])
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9.5)
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_lambda_sensitivity(lambdas, sens_dict, filename="fig3_lambda_sensitivity.png"):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    markers = ["o-", "s-", "^-"]
    for (snr, vals), mk in zip(sens_dict.items(), markers):
        ax.plot(lambdas, vals, mk, linewidth=2.0, markersize=6, label=f"SNR = {snr:.1f} dB")
    ax.set_xlabel("Dil Modeli Ağırlık Katsayısı ($\\lambda_{\\mathrm{dil}}$)", fontsize=11)
    ax.set_ylabel("Karakter Hata Oranı (CER)", fontsize=11)
    ax.set_title("MAP-Viterbi Çözücüde $\\lambda_{\\mathrm{dil}}$ Duyarlılık Analizi", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9.5)
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_example_decoding(orig, unif_out, tr_ml_out, tr_vit_out, snr_demo, filename="fig4_example_sentence.png"):
    fig, ax = plt.subplots(figsize=(10.5, 3.6), dpi=300)
    ax.axis("off")
    lines = [
        ("Orijinal Mesaj:", orig, "#1f2937"),
        (f"Tekdüze 32-CSK (ML, {snr_demo:.1f} dB):", unif_out, "#b45309"),
        (f"TR-32-CSK (ML, {snr_demo:.1f} dB):", tr_ml_out, "#15803d"),
        (f"TR-32-CSK + Viterbi ({snr_demo:.1f} dB):", tr_vit_out, "#b91c1c"),
    ]
    y_pos = 0.85
    for header, txt, col in lines:
        ax.text(0.01, y_pos, header, fontsize=10, fontweight="bold", color=col, family="monospace")
        ax.text(0.01, y_pos - 0.09, txt, fontsize=10.5, color="#111827", family="monospace")
        y_pos -= 0.23
    ax.set_title("Düşük/Orta SNR Koşulunda Örnek Türkçe Mesaj Çözüm Karşılaştırması", fontsize=11.5, fontweight="bold")
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    rng = np.random.default_rng(42)
    train_text, test_text = load_corpora()
    test_idx = np.array([CHAR_TO_IDX[ch] for ch in test_text], dtype=np.int32)
    probs, log_prior, log_trans = build_language_model(train_text, alpha=0.1)

    const_16 = build_ieee_16_csk()
    unif_probs = np.full(M_SIZE, 1.0 / M_SIZE, dtype=np.float64)
    const_unif = optimize_constellation(
        init_uniform_32_bary(),
        unif_probs,
        sigma_opt=0.038,
        d_floor=0.082,
        eps_uv=0.004,
        n_iter=8000,
        seed=101,
    )
    const_tr = optimize_constellation(
        init_tr32_bary(probs),
        probs,
        sigma_opt=0.038,
        d_floor=0.052,
        eps_uv=0.004,
        n_iter=10000,
        seed=202,
    )

    e_ref = float(np.mean(np.sum((const_unif - C_W) ** 2, axis=1)))
    snr_db = np.arange(0.0, 27.5, 2.5)
    n_trials = 60
    lam_opt = 1.0

    methods = [
        "ASCII + IEEE 16-CSK (ML)",
        "Tekdüze 32-CSK (ML)",
        "TR-32-CSK (ML)",
        "TR-32-CSK + MAP-Viterbi",
    ]
    cer_curve = {m: np.zeros(len(snr_db)) for m in methods}
    wer_15 = {m: 0.0 for m in methods}
    duv_vals = {m: 0.0 for m in methods}

    for s_i, snr in enumerate(snr_db):
        snr_lin = 10.0 ** (snr / 10.0)
        sigma = np.sqrt(e_ref / (2.0 * snr_lin))
        acc_cer = {m: 0.0 for m in methods}
        acc_wer = {m: 0.0 for m in methods}
        for _ in range(n_trials):
            c16, w16, d16 = simulate_16csk(test_text, const_16, sigma, rng)
            cu, wu, du, _ = simulate_32csk(test_text, test_idx, const_unif, sigma, rng)
            ct, wt, dt, _ = simulate_32csk(test_text, test_idx, const_tr, sigma, rng)
            cv, wv, dv, _ = simulate_32csk(
                test_text, test_idx, const_tr, sigma, rng, log_prior, log_trans, lam_opt
            )
            acc_cer[methods[0]] += c16
            acc_cer[methods[1]] += cu
            acc_cer[methods[2]] += ct
            acc_cer[methods[3]] += cv
            if np.isclose(snr, 15.0):
                acc_wer[methods[0]] += w16
                acc_wer[methods[1]] += wu
                acc_wer[methods[2]] += wt
                acc_wer[methods[3]] += wv
                duv_vals[methods[0]] = d16
                duv_vals[methods[1]] = du
                duv_vals[methods[2]] = dt
                duv_vals[methods[3]] = dv
        for m in methods:
            cer_curve[m][s_i] = acc_cer[m] / n_trials
            if np.isclose(snr, 15.0):
                wer_15[m] = acc_wer[m] / n_trials

    lambdas = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
    sens_snrs = [10.0, 12.5, 15.0]
    sens_dict = {}
    for snr in sens_snrs:
        sigma = np.sqrt(e_ref / (2.0 * (10.0 ** (snr / 10.0))))
        vals = []
        for lam in lambdas:
            c_acc = 0.0
            for _ in range(35):
                cv, _, _, _ = simulate_32csk(
                    test_text, test_idx, const_tr, sigma, rng, log_prior, log_trans, lam
                )
                c_acc += cv
            vals.append(c_acc / 35.0)
        sens_dict[snr] = np.array(vals)

    demo_sentence = normalize_turkish("MERHABA DÜNYA. GÖRÜNÜR IŞIK HABERLEŞMESİ İLE TÜRKÇE MESAJLAŞMA TESTİ.")
    demo_idx = np.array([CHAR_TO_IDX[ch] for ch in demo_sentence], dtype=np.int32)
    snr_demo = 12.5
    sigma_demo = np.sqrt(e_ref / (2.0 * (10.0 ** (snr_demo / 10.0))))
    demo_rng = np.random.default_rng(7)
    _, _, _, out_unif = simulate_32csk(demo_sentence, demo_idx, const_unif, sigma_demo, demo_rng)
    demo_rng = np.random.default_rng(7)
    _, _, _, out_tr_ml = simulate_32csk(demo_sentence, demo_idx, const_tr, sigma_demo, demo_rng)
    demo_rng = np.random.default_rng(7)
    _, _, _, out_tr_vit = simulate_32csk(
        demo_sentence, demo_idx, const_tr, sigma_demo, demo_rng, log_prior, log_trans, lam_opt
    )

    i10 = int(np.where(np.isclose(snr_db, 10.0))[0][0])
    i15 = int(np.where(np.isclose(snr_db, 15.0))[0][0])
    i20 = int(np.where(np.isclose(snr_db, 20.0))[0][0])

    print("\n| Yöntem | CER @ 10 dB | CER @ 15 dB | CER @ 20 dB | WER @ 15 dB | Ortalama Renk Sapması (Δu'v') |")
    print("|---|---|---|---|---|---|")
    for m in methods:
        print(
            f"| **{m}** | {cer_curve[m][i10]:.4f} | {cer_curve[m][i15]:.4f} | "
            f"{cer_curve[m][i20]:.4f} | {wer_15[m]:.4f} | {duv_vals[m]:.5f} |"
        )

    print("\nÖrnek Mesaj Karşılaştırması (SNR = 12.5 dB):")
    print("Orijinal        :", demo_sentence)
    print("Tekdüze 32-CSK  :", out_unif)
    print("TR-32-CSK (ML)  :", out_tr_ml)
    print("TR-32-CSK + Vit :", out_tr_vit)

    plot_constellations(const_unif, const_tr, probs)
    plot_snr_cer(snr_db, cer_curve)
    plot_lambda_sensitivity(lambdas, sens_dict)
    plot_example_decoding(demo_sentence, out_unif, out_tr_ml, out_tr_vit, snr_demo)


if __name__ == "__main__":
    main()