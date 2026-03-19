# STED Cluster Detection Simulator

実STED画像を用いてクラスター検出器の性能（recall / precision）を定量評価するシミュレーター。

---

## 概要

実STED画像を軽く平滑化した光子レートマップ λ を真値として、Poisson resampling でノイズ入り模擬画像を繰り返し生成する。各試行で検出器を走らせ、ノイズなし λ から得た正解マスク（GT）との照合により recall / precision を集計する。

```
実STED画像
  ↓ Gaussian smoothing (σ=1px)
  λ マップ（光子レートマップ）
  ↓ 検出器を適用（ノイズなし）
  GT マスク ←─────────────────── 正解
  ↓
  Poisson sampling × N_TRIALS
  模擬STED画像（ノイズあり）
  ↓ 検出器を適用
  検出マスク
  ↓ GT マスクと照合（connected component 重なり）
  TP / FP / FN → recall / precision
```

---

## 固定パラメータ

| パラメータ | 値 |
|---|---|
| ピクセルサイズ | 20 nm/pixel |
| PSF FWHM | 65 nm |
| PSF σ | FWHM / (2√(2 ln2)) ≈ 1.38 px |
| 試行回数 N_TRIALS | 30 |

---

## ファイル構成

```
image-test/
├── simulator.py          メインパイプライン
├── my_detector.py        検出器ラッパー（差し替え可）
├── make_test_image.py    テスト用合成画像生成
└── show_segmentation.py  実画像へのセグメンテーション可視化
```

検出器の実装は `../kobayashi_test/psd_detection.py` の `find_puncta` を使用する。

---

## セットアップ

```bash
pip install numpy scipy matplotlib Pillow scikit-image
```

画像ファイルは `../kobayashi_test/1_1_dSR_sted.tif`（マルチTIFF、frame 1 を使用）を参照する。

---

## 実行方法

### メインシミュレーター

```bash
python simulator.py
```

**出力ファイル：**

| ファイル | 内容 |
|---|---|
| `debug_example.png` | 元画像 / λマップ / GTマスク / 模擬STED / 検出結果 の5パネル |
| `trials/trial_01.png` 〜 `trial_30.png` | 各試行の（模擬STED \| 検出マスク）2パネル |
| `montage.png` | 全30試行のグリッド表示 |
| `result_summary.png` | recall / precision のバーチャート（mean ± std） |
| `variance_check.png` | Poisson 検証：相対分散 var/mean マップ（理想値 = 1.0） |

### テスト用合成画像の生成

実STED画像がない場合に使用する。400nm楕円構造・100nmクラスター・密集領域を含む合成画像を生成する。

```bash
python make_test_image.py
# → test_image.tif, test_image_preview.png
```

### セグメンテーション結果の可視化

実STED画像に検出器を直接適用して結果を確認する。

```bash
python show_segmentation.py
# → segmentation_result.png
```

---

## 検出器の差し替え

`my_detector.py` の `detector` 関数を実装することで任意の検出器に差し替えられる。インターフェースは固定。

```python
def detector(img: np.ndarray) -> np.ndarray:
    """
    Parameters
    ----------
    img : np.ndarray, shape (H, W), dtype float64
        STED強度画像（光子数スケール）

    Returns
    -------
    mask : np.ndarray, shape (H, W), dtype bool
        True = クラスター検出領域
    """
```

現在の実装は `psd_detection.find_puncta`（DoG + 大津法 + 面積フィルタ）を使用。`px_length` のみ固定パラメータに合わせ、その他は `psd_detection.py` のデフォルト値に従う。

---

## TP/FP/FN の定義

GT マスクと検出マスクの connected component を照合する。

- **TP**：GT の connected component が検出マスクと 1px 以上重なる
- **FN**：GT の connected component が検出マスクと重ならない
- **FP**：検出の connected component が GT マスクと重ならない
