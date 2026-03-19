"""
make_test_image.py
==================
シミュレーター用のテスト画像を生成する。

構造:
  - 背景: Poisson(λ=30)
  - 400nm前後の楕円構造（ディスク状, 4個）
      各楕円内に 100nm前後のクラスター 2〜3個
  - 20〜40nm の小クラスターを数個散在
  - 密集領域: 3個のクラスターが ~150nm 以内

出力: test_image.tif（256×256, uint16）
"""

import numpy as np
from pathlib import Path

PIXEL_NM    = 20.0
PSF_FWHM    = 65.0
PSF_SIGMA   = PSF_FWHM / (2 * np.sqrt(2 * np.log(2)))   # nm
PSF_SIGMA_PX = PSF_SIGMA / PIXEL_NM                       # px


def gauss2d(shape, cx, cy, sx, sy, angle_deg, amplitude):
    """回転楕円Gaussian を返す（光子レートマップ用）。"""
    H, W = shape
    y = np.arange(H)[:, None] - cy
    x = np.arange(W)[None, :] - cx
    theta = np.deg2rad(angle_deg)
    xr =  x * np.cos(theta) + y * np.sin(theta)
    yr = -x * np.sin(theta) + y * np.cos(theta)
    return amplitude * np.exp(-0.5 * ((xr / sx)**2 + (yr / sy)**2))


def nm_to_sigma_px(diameter_nm):
    """クラスター直径[nm] → σ_apparent [px]（PSF畳み込み込み）。"""
    sigma_cluster_nm = (diameter_nm / 2) / np.sqrt(2 * np.log(2))
    sigma_cluster_px = sigma_cluster_nm / PIXEL_NM
    return np.sqrt(sigma_cluster_px**2 + PSF_SIGMA_PX**2)


def main():
    rng   = np.random.default_rng(7)
    H, W  = 256, 256
    lam   = np.full((H, W), 30.0)   # 背景

    # ── 大構造（楕円ディスク）の定義 ──────────────────────────────
    # (cx, cy, rx_nm, ry_nm, angle, brightness)
    large_structures = [
        ( 60,  60, 220, 180,  15, 25),   # 楕円A
        (155,  70, 200, 240,  -5, 20),   # 楕円B（縦長）
        ( 70, 175, 250, 200,  30, 22),   # 楕円C
        (175, 175, 180, 210,  10, 28),   # 楕円D
    ]

    for cx, cy, rx_nm, ry_nm, angle, amp in large_structures:
        rx_px = (rx_nm / 2) / PIXEL_NM
        ry_px = (ry_nm / 2) / PIXEL_NM
        lam += gauss2d((H, W), cx, cy, rx_px, ry_px, angle, amp)

    # ── 100nm前後クラスター（各楕円内に 2〜3個）────────────────────
    # (cx, cy, diameter_nm, peak_photons)
    clusters_100nm = [
        # 楕円A 内
        ( 52,  55, 110, 180),
        ( 68,  65,  90, 210),
        ( 57,  72, 100, 160),
        # 楕円B 内
        (148,  62, 105, 200),
        (162,  78,  95, 190),
        # 楕円C 内
        ( 65, 168, 100, 170),
        ( 78, 182,  90, 220),
        ( 60, 185, 110, 155),
        # 楕円D 内
        (170, 168,  95, 195),
        (182, 180, 100, 185),
        (175, 190,  85, 210),
    ]

    for cx, cy, diam, amp in clusters_100nm:
        s = nm_to_sigma_px(diam)
        lam += gauss2d((H, W), cx, cy, s, s, 0, amp)

    # ── 小クラスター（20〜40nm）──────────────────────────────────
    clusters_small = [
        (110,  45,  30, 120),
        (200,  90,  25, 100),
        ( 35, 130,  35, 110),
        (220, 140,  20,  90),
        (130, 220,  30, 130),
    ]

    for cx, cy, diam, amp in clusters_small:
        s = nm_to_sigma_px(diam)
        lam += gauss2d((H, W), cx, cy, s, s, 0, amp)

    # ── 密集領域: 3個が ~150nm（=7.5px）以内に集まる ────────────────
    dense_center = (125, 120)
    offsets = [(0, 0), (5, 3), (-4, 6)]   # px（≈100〜120nm間隔）
    for (dy, dx) in offsets:
        cx = dense_center[0] + dx
        cy = dense_center[1] + dy
        s  = nm_to_sigma_px(95)
        lam += gauss2d((H, W), cx, cy, s, s, 0, 200)

    # ── Poisson sampling → uint16 保存 ───────────────────────────
    img = rng.poisson(np.clip(lam, 0, None)).astype(np.uint16)

    out_path = Path(__file__).parent / "test_image.tif"
    try:
        from PIL import Image
        Image.fromarray(img).save(out_path)
        print(f"[OK] 保存: {out_path}  shape={img.shape}  max={img.max()}")
    except ImportError:
        # Pillow がなければ npy で保存
        np_path = out_path.with_suffix(".npy")
        np.save(np_path, img)
        print(f"[OK] Pillowなし → npy で保存: {np_path}")

    # ── プレビュー PNG ────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "Yu Gothic"
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].imshow(lam, cmap="inferno", origin="upper")
    axes[0].set_title("λ マップ（理想）", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(img, cmap="gray", origin="upper")
    axes[1].set_title("模擬STED画像（Poisson sampling）", fontsize=10)

    # 真値マーカー
    match_r = 2 * PSF_SIGMA_PX
    for cx, cy, *_ in clusters_100nm:
        axes[1].add_patch(plt.Circle((cx, cy), match_r,
                                     color="lime", fill=False, lw=1))
    for cx, cy, *_ in clusters_small:
        axes[1].add_patch(plt.Circle((cx, cy), match_r,
                                     color="cyan", fill=False, lw=1))
    for (dy, dx) in offsets:
        cx = dense_center[0] + dx
        cy = dense_center[1] + dy
        axes[1].add_patch(plt.Circle((cx, cy), match_r,
                                     color="yellow", fill=False, lw=1))

    legend = [
        mpatches.Patch(color="lime",   label="100nm クラスター"),
        mpatches.Patch(color="cyan",   label="20〜40nm クラスター"),
        mpatches.Patch(color="yellow", label="密集クラスター"),
    ]
    axes[1].legend(handles=legend, fontsize=7, loc="lower right")
    axes[1].axis("off")

    fig.tight_layout()
    preview_path = Path(__file__).parent / "test_image_preview.png"
    fig.savefig(preview_path, dpi=150)
    plt.close(fig)
    print(f"[OK] プレビュー: {preview_path}")


if __name__ == "__main__":
    main()
