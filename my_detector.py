"""
my_detector.py — psd_detection.find_puncta ラッパー
=====================================================
インターフェース（固定）:
  入力 : 2D float64 numpy array（STED強度画像）
  出力 : binary mask（bool, 同サイズ） — True = クラスター検出領域

kobayashi_test/psd_detection.py の find_puncta を呼び出す。

find_puncta の主なアルゴリズム:
  1. σ_fine  = synapse_size * 0.04 / px_length = 0.3*0.04/0.02 = 0.6 px で平滑化
  2. σ_coarse = synapse_size * 0.4  / px_length = 0.3*0.4 /0.02 = 6.0 px で平滑化
  3. DoG (差分) → 大津法で二値化
  4. 面積フィルタ → ラベリング → label_array を返す
"""

import os
import sys
import numpy as np
from contextlib import redirect_stdout
from pathlib import Path

# psd_detection.py への参照パスを追加
_PSD_DIR = Path(__file__).parent.parent / "kobayashi_test"
if str(_PSD_DIR) not in sys.path:
    sys.path.insert(0, str(_PSD_DIR))

from psd_detection import find_puncta

_PIXEL_UM = 20.0 / 1000.0   # 0.02 μm/px（固定パラメータと整合）


def detector(img: np.ndarray) -> np.ndarray:
    """
    psd_detection.find_puncta によるクラスター検出器。

    Parameters
    ----------
    img : np.ndarray, shape (H, W), dtype float64
        STED強度画像（光子数スケール）

    Returns
    -------
    mask : np.ndarray, shape (H, W), dtype bool
        True = クラスター検出領域
    """
    # find_puncta は内部で大津法のたびに print するため stdout を抑制
    # px_length のみ固定パラメータに合わせ、他は psd_detection.py のデフォルトに従う
    #   synapse_size=0.3, min_area_um2=0.012, max_area_um2=1.0,
    #   threshold_mode="otsu", use_watershed=False
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        label_array = find_puncta(
            img.astype(np.float32),
            px_length = _PIXEL_UM,   # 0.02 μm/px（固定パラメータ）
        )

    return label_array > 0
