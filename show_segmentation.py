"""
show_segmentation.py
====================
kobayashi_test の実STED画像に find_puncta を適用し、
セグメンテーション結果を可視化して保存する。

出力: segmentation_result.png
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Yu Gothic"
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from contextlib import redirect_stdout
from pathlib import Path
from PIL import Image

# psd_detection のパス
PSD_DIR = Path(__file__).parent.parent / "kobayashi_test"
sys.path.insert(0, str(PSD_DIR))
from psd_detection import find_puncta

TIFF_PATH  = PSD_DIR / "1_1_dSR_sted.tif"
TIFF_FRAME = 1
PIXEL_UM   = 0.02  # 20 nm/px


def load_frame(path: Path, frame: int) -> np.ndarray:
    im = Image.open(path)
    im.seek(frame)
    arr = np.asarray(im).astype(np.float32)
    im.close()
    return arr


def run_segmentation(img: np.ndarray):
    """find_puncta を実行してラベル配列を返す（stdout 抑制）。"""
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        label_array = find_puncta(
            img,
            px_length    = PIXEL_UM,
            synapse_size = 0.3,
            min_area_um2 = 0.003,
            max_area_um2 = 1.0,
            threshold_mode = "otsu",
            use_watershed  = False,
        )
    return label_array


def main():
    out_dir = Path(__file__).parent

    # ── 画像読み込み ───────────────────────────────
    img = load_frame(TIFF_PATH, TIFF_FRAME)
    n_total_frames = 0
    try:
        im_tmp = Image.open(TIFF_PATH)
        while True:
            n_total_frames += 1
            im_tmp.seek(im_tmp.tell() + 1)
    except EOFError:
        pass

    print(f"[INFO] 画像: {TIFF_PATH.name}  frame={TIFF_FRAME}/{n_total_frames-1}"
          f"  shape={img.shape}  range=[{img.min():.0f}, {img.max():.0f}]")

    # ── セグメンテーション ─────────────────────────
    print("[INFO] セグメンテーション実行中...")
    label_array = run_segmentation(img)
    n_clusters  = int(label_array.max())
    print(f"[INFO] 検出クラスター数: {n_clusters}")

    binary_mask = label_array > 0

    # ── 可視化 ────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # --- パネル1: 元画像 ---
    ax = axes[0]
    ax.imshow(img, cmap="gray", origin="upper")
    ax.set_title(f"STED 画像 (frame {TIFF_FRAME})", fontsize=10)
    ax.axis("off")

    # --- パネル2: セグメンテーションマスク ---
    ax = axes[1]
    ax.imshow(img, cmap="gray", origin="upper")
    # binary mask を半透明で重ねる
    mask_rgba = np.zeros((*img.shape, 4), dtype=np.float32)
    mask_rgba[binary_mask, 0] = 1.0   # R
    mask_rgba[binary_mask, 3] = 0.55  # alpha
    ax.imshow(mask_rgba, origin="upper")
    ax.set_title(f"セグメンテーション結果  ({n_clusters} 個)", fontsize=10)
    ax.axis("off")

    # --- パネル3: ラベルカラーマップ ---
    ax = axes[2]
    ax.imshow(img, cmap="gray", origin="upper")
    # ラベルごとに異なる色を割り当て
    if n_clusters > 0:
        rng = np.random.default_rng(0)
        colors = rng.uniform(0, 1, size=(n_clusters + 1, 3))
        colors[0] = [0, 0, 0]   # 背景は黒
        label_rgb = colors[label_array]
        label_rgba = np.concatenate(
            [label_rgb, np.where(label_array[..., None] > 0, 0.6, 0.0)],
            axis=-1
        ).astype(np.float32)
        ax.imshow(label_rgba, origin="upper")
    ax.set_title("ラベル（色別）", fontsize=10)
    ax.axis("off")

    fig.suptitle(
        f"{TIFF_PATH.name}  frame{TIFF_FRAME}  |  "
        f"synapse_size=0.3μm  min_area=0.003μm²  mode=otsu",
        fontsize=8, color="gray"
    )
    fig.tight_layout()

    out_path = out_dir / "segmentation_result.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] 保存: {out_path}")


if __name__ == "__main__":
    main()
