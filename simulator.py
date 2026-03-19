"""
STED Cluster Detection Simulator
=================================
パイプライン:
  実STED画像
  → Gaussian smoothing (σ=1px) → 光子レートマップ λ(x,y)
  → λ を検出器にかける → GT マスク（ノイズなし真値）
  → λ を Poisson sampling → 模擬STED画像（ノイズあり）
  → 模擬画像を検出器にかける → 検出マスク
  → GT マスク vs 検出マスク で TP/FP/FN 判定
  → N_TRIALS 回繰り返して recall / precision を集計

固定パラメータ:
  ピクセルサイズ : 20 nm/pixel
  PSF FWHM      : 65 nm
  PSF σ         : FWHM / (2√(2 ln2)) ≈ 1.38 px
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Yu Gothic"
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, label
from pathlib import Path

# ──────────────────────────────────────────────
# 固定パラメータ（変更禁止）
# ──────────────────────────────────────────────
PIXEL_NM     = 20.0
PSF_FWHM     = 65.0
PSF_SIGMA    = PSF_FWHM / (2 * np.sqrt(2 * np.log(2)))   # ≈ 27.6 nm
PSF_SIGMA_PX = PSF_SIGMA / PIXEL_NM                       # ≈ 1.38 px

N_TRIALS     = 30   # Poisson resample の試行回数


def load_or_dummy_image(path: Path, frame: int = 0) -> tuple[np.ndarray, bool]:
    """マルチTIFF の frame 番目を読み込む。失敗時はダミーを返す。"""
    try:
        from PIL import Image
        im = Image.open(path)
        im.seek(frame)
        img = np.asarray(im).astype(np.float64)
        im.close()
        return img[..., 0] if img.ndim == 3 else img, False
    except Exception:
        pass
    rng = np.random.default_rng(0)
    dummy = rng.poisson(50, size=(256, 256)).astype(np.float64)
    return dummy, True


def estimate_lambda(raw: np.ndarray, smooth_sigma: float = 1.0) -> np.ndarray:
    """
    Gaussian smoothing で光子レートマップ λ(x,y) を推定。
    σ=1.0px (=20nm) — ショットノイズだけを平均化する最小限の平滑化。
    """
    return np.clip(gaussian_filter(raw, sigma=smooth_sigma), 0, None)


def simulate_image(lam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Poisson sampling で模擬 STED 画像を生成。"""
    return rng.poisson(np.clip(lam, 0, None)).astype(np.float64)


def detect(img: np.ndarray) -> np.ndarray:
    """my_detector.py の detector 関数を呼び出す。"""
    from my_detector import detector
    return np.asarray(detector(img), dtype=bool)


def match_detections_mask(det_mask: np.ndarray,
                          gt_mask: np.ndarray) -> tuple[int, int, int]:
    """
    GT マスクの各 connected component が det_mask と重なるかで TP/FP/FN を判定。

    TP : GT component が det_mask と 1px 以上重なる
    FN : GT component が det_mask と重ならない
    FP : det component が GT mask と重ならない
    """
    gt_labeled,  n_gt  = label(gt_mask)
    det_labeled, n_det = label(det_mask)

    if n_gt == 0:
        return 0, n_det, 0

    matched_det = set()
    tp = fn = 0
    for gi in range(1, n_gt + 1):
        gt_region = gt_labeled == gi
        if det_mask[gt_region].any():
            tp += 1
            matched_det |= set(det_labeled[gt_region & det_mask].tolist()) - {0}
        else:
            fn += 1

    fp = n_det - len(matched_det)
    return tp, fp, fn


def save_trial_image(sim: np.ndarray,
                     det_mask: np.ndarray,
                     trial_no: int,
                     recall: float,
                     precision: float,
                     out_path: Path):
    """1 trial 分の模擬STED＋検出マスクを2パネルで保存。"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(sim, cmap="gray", origin="upper")
    axes[0].set_title("模擬STED", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(det_mask.astype(float), cmap="gray", origin="upper")
    axes[1].set_title("検出マスク", fontsize=9)
    axes[1].axis("off")
    fig.suptitle(
        f"trial {trial_no:02d}  recall={recall:.3f}  precision={precision:.3f}",
        fontsize=9
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def save_montage(sims: list, det_masks: list,
                 recalls: np.ndarray, precisions: np.ndarray,
                 out_path: Path, n_cols: int = 6):
    """全 trial の（模擬STED | 検出マスク）ペアをグリッド状に並べて保存。"""
    n = len(sims)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows * 2, n_cols,
                             figsize=(n_cols * 2.5, n_rows * 5))

    for t in range(n):
        row = (t // n_cols) * 2
        col = t % n_cols
        axes[row    ][col].imshow(sims[t],             cmap="gray", origin="upper")
        axes[row + 1][col].imshow(det_masks[t].astype(float), cmap="gray", origin="upper")
        axes[row    ][col].set_title(f"t{t+1:02d} sim", fontsize=7)
        axes[row + 1][col].set_title(
            f"R={recalls[t]:.2f} P={precisions[t]:.2f}", fontsize=7)

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"全{n}試行  Recall={recalls.mean():.3f}±{recalls.std():.3f}"
        f"  Precision={precisions.mean():.3f}±{precisions.std():.3f}",
        fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"  saved: {out_path}")


def save_variance_check(lam: np.ndarray,
                        mean_map: np.ndarray,
                        var_map: np.ndarray,
                        out_path: Path):
    """
    λ マップとリサンプリングから得た分散推定マップを比較する。
    Poisson が正しく動いていれば λ ≈ 分散 のはず。
    """
    # 相対分散 = var / mean（Poisson なら各ピクセルで 1.0 になるはず）
    safe_mean = np.where(mean_map > 0, mean_map, np.nan)
    rel_var   = var_map / safe_mean          # 理想値 = 1.0
    residual  = rel_var - 1.0               # 理想では 0

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    im0 = axes[0].imshow(lam,      cmap="inferno", origin="upper")
    axes[0].set_title("λ マップ（真値）", fontsize=9)
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(mean_map, cmap="inferno", origin="upper")
    axes[1].set_title("ピクセル平均（N 試行）", fontsize=9)
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    im2 = axes[2].imshow(rel_var, cmap="RdBu_r", origin="upper",
                         vmin=0, vmax=2)
    axes[2].set_title("相対分散 var/mean（理想=1.0）", fontsize=9)
    fig.colorbar(im2, ax=axes[2], shrink=0.8)

    vmax = np.nanpercentile(np.abs(residual), 99)
    im3 = axes[3].imshow(residual, cmap="RdBu_r", origin="upper",
                         vmin=-vmax, vmax=vmax)
    axes[3].set_title("相対分散 − 1（理想=0）", fontsize=9)
    fig.colorbar(im3, ax=axes[3], shrink=0.8)

    for ax in axes:
        ax.axis("off")

    rel_finite = rel_var[np.isfinite(rel_var)]
    fig.text(0.5, 0.01,
             f"相対分散 var/mean:  mean={rel_finite.mean():.3f}  "
             f"std={rel_finite.std():.3f}  "
             f"median={np.median(rel_finite):.3f}  "
             f"（Poisson なら全ピクセル 1.0）",
             ha="center", fontsize=8)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def run_evaluation(lam: np.ndarray,
                   gt_mask: np.ndarray,
                   out_dir: Path,
                   n_trials: int = N_TRIALS,
                   seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    λ を N_TRIALS 回 Poisson resample し、各試行の recall/precision を返す。
    各試行の画像を trials/ に保存し、モンタージュも出力する。
    """
    trials_dir = out_dir / "trials"
    trials_dir.mkdir(exist_ok=True)

    rng        = np.random.default_rng(seed)
    recalls    = []
    precisions = []
    sims       = []
    det_masks  = []

    for t in range(n_trials):
        sim      = simulate_image(lam, rng)
        det_mask = detect(sim)
        tp, fp, fn = match_detections_mask(det_mask, gt_mask)
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recalls.append(recall)
        precisions.append(precision)
        sims.append(sim)
        det_masks.append(det_mask)

        save_trial_image(sim, det_mask, t + 1, recall, precision,
                         trials_dir / f"trial_{t+1:02d}.png")
        print(f"  trial {t+1:2d}/{n_trials}  "
              f"TP={tp:4d} FP={fp:4d} FN={fn:4d}  "
              f"recall={recall:.3f}  precision={precision:.3f}")

    recalls    = np.array(recalls)
    precisions = np.array(precisions)
    save_montage(sims, det_masks, recalls, precisions,
                 out_dir / "montage.png")

    # ── ピクセルごとの分散マップを保存 ──────────────
    stack      = np.stack(sims, axis=0)          # shape: (N, H, W)
    var_map    = stack.var(axis=0)               # ピクセルごとの分散推定値
    save_variance_check(lam, stack.mean(axis=0), var_map,
                        out_dir / "variance_check.png")

    return recalls, precisions


def save_debug_panel(raw: np.ndarray,
                     lam: np.ndarray,
                     gt_mask: np.ndarray,
                     sim: np.ndarray,
                     det_mask: np.ndarray,
                     out_path: Path,
                     is_dummy: bool):
    """5パネルデバッグ画像を保存。"""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    titles = [
        "実STED画像" if not is_dummy else "ダミー画像",
        "λ マップ (σ=1px 平滑化)",
        "正解マスク (GT)",
        "模擬STED (Poisson)",
        "検出結果",
    ]
    imgs  = [raw, lam, gt_mask.astype(float), sim, det_mask.astype(float)]
    cmaps = ["gray", "inferno", "gray", "gray", "gray"]

    for ax, title, im, cm in zip(axes, titles, imgs, cmaps):
        ax.imshow(im, cmap=cm, origin="upper")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    if is_dummy:
        fig.text(0.5, 0.01,
                 "※ ダミー画像使用（Poisson noise, 256×256, λ=50）",
                 ha="center", color="red", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def save_summary(recalls: np.ndarray,
                 precisions: np.ndarray,
                 out_path: Path):
    """recall / precision の試行ごとの値と統計をまとめた図を保存。"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    trials = np.arange(1, len(recalls) + 1)

    for ax, vals, title, color in zip(
        axes,
        [recalls, precisions],
        ["Recall", "Precision"],
        ["steelblue", "tomato"],
    ):
        ax.bar(trials, vals, color=color, alpha=0.7)
        ax.axhline(vals.mean(), color="black", linestyle="--", linewidth=1.5,
                   label=f"mean={vals.mean():.3f}")
        ax.fill_between(
            [0.5, len(trials) + 0.5],
            vals.mean() - vals.std(), vals.mean() + vals.std(),
            color="black", alpha=0.1, label=f"±std={vals.std():.3f}"
        )
        ax.set_xlim(0.5, len(trials) + 0.5)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Trial")
        ax.set_ylabel(title)
        ax.set_title(f"{title}  (mean={vals.mean():.3f}, std={vals.std():.3f})")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def main():
    out_dir = Path(__file__).parent

    # ── 1. 画像読み込み ──────────────────────────
    KOBAYASHI_TIFF = out_dir.parent / "kobayashi_test" / "1_1_dSR_sted.tif"
    TIFF_FRAME = 1

    if KOBAYASHI_TIFF.exists():
        raw, is_dummy = load_or_dummy_image(KOBAYASHI_TIFF, frame=TIFF_FRAME)
        print(f"[INFO] 画像読み込み: {KOBAYASHI_TIFF.name}  "
              f"frame={TIFF_FRAME}  shape={raw.shape}")
    else:
        exclude = {"debug_example", "result_summary", "segmentation_result",
                   "test_image_preview"}
        candidates = [p for p in
                      list(out_dir.glob("*.tif")) + list(out_dir.glob("*.tiff"))
                      if p.stem not in exclude]
        path = candidates[0] if candidates else out_dir / "_none_.tif"
        raw, is_dummy = load_or_dummy_image(path, frame=0)
        if is_dummy:
            print("[INFO] 実STED画像なし → ダミー画像で代替")
        else:
            print(f"[INFO] 画像読み込み: {path.name}  shape={raw.shape}")

    # ── 2. λ マップ（真値ソース） ──────────────────
    lam = estimate_lambda(raw)

    # ── 3. GT マスク（ノイズなしλで検出器を走らせた結果） ──
    print("[INFO] GT マスク生成中（ノイズなし λ に検出器を適用）...")
    gt_mask = detect(lam)
    n_gt = label(gt_mask)[1]
    print(f"[INFO] GT クラスター数: {n_gt}")

    # ── 4. デバッグパネル（trial 1 の例） ─────────────
    rng0 = np.random.default_rng(0)
    sim0      = simulate_image(lam, rng0)
    det_mask0 = detect(sim0)
    save_debug_panel(raw, lam, gt_mask, sim0, det_mask0,
                     out_dir / "debug_example.png", is_dummy)

    # ── 5. N_TRIALS 回評価 ───────────────────────
    print(f"\n[INFO] 評価開始: {N_TRIALS} trials")
    recalls, precisions = run_evaluation(lam, gt_mask, out_dir)

    print(f"\n[RESULT] Recall    : {recalls.mean():.3f} ± {recalls.std():.3f}")
    print(f"[RESULT] Precision : {precisions.mean():.3f} ± {precisions.std():.3f}")

    # ── 6. サマリー画像保存 ───────────────────────
    save_summary(recalls, precisions, out_dir / "result_summary.png")

    print("\n[DONE] 完了")


if __name__ == "__main__":
    main()
