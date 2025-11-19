import cv2
import numpy as np
import sys
import os

def crop_by_mask(image, mask):
    # マスクを二値化
    bin_mask = (mask > 0).astype(np.uint8)

    ys, xs = np.where(bin_mask == 1)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("マスク内にオブジェクトがありません")

    top = np.min(ys)
    bottom = np.max(ys)
    left = np.min(xs)
    right = np.max(xs)

    cropped = image[top:bottom+1, left:right+1]
    return cropped


if __name__ == "__main__":

    # ====== 入力は1つ（マスク画像のみ） ======
    if len(sys.argv) != 2:
        print("使い方: python trim.py <mask_image>")
        sys.exit(1)

    MASK_PATH = sys.argv[1]

    # --- マスク読み込み ---
    mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"マスクが読み込めません: {MASK_PATH}")

    # パス分解
    mask_dir  = os.path.dirname(MASK_PATH)
    mask_name = os.path.basename(MASK_PATH)
    base, mask_ext = os.path.splitext(mask_name)

    if not base.endswith("_region"):
        raise ValueError("マスク画像名は *_region で終わる必要があります")

    # 例: Lion_class_0_region → Lion_class_0
    core = base[:-7]  # "_region" を削る

    # 例: Lion_class_0 → Lion を優先的に元画像名候補にする
    prefix_from_class = core.split("_class_")[0]  # "Lion_class_0" → "Lion"

    # 探索するベース名候補（順番に優先）
    name_candidates = [prefix_from_class, core]

    # 探索する拡張子候補
    possible_exts = [".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".bmp", ".tif", ".tiff", ".webp"]

    IMAGE_PATH = None
    for name_base in name_candidates:
        for e in possible_exts:
            candidate = os.path.join(mask_dir, name_base + e)
            if os.path.exists(candidate):
                IMAGE_PATH = candidate
                break
        if IMAGE_PATH is not None:
            break

    if IMAGE_PATH is None:
        cand_str = ", ".join([nb + ext for nb in name_candidates for ext in possible_exts])
        raise FileNotFoundError(
            f"元画像が見つかりませんでした。\n"
            f"探した候補（同じフォルダ内）: {cand_str}"
        )

    print(f"使用する元画像: {IMAGE_PATH}")

    # --- 元画像読み込み ---
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"元画像を読み込めません: {IMAGE_PATH}")

    # ====== トリミング ======
    cropped = crop_by_mask(image, mask)

    # 出力名: core + "_trim" + 元画像の拡張子
    _, img_ext = os.path.splitext(IMAGE_PATH)
    output_name = core + "_trim" + img_ext
    OUTPUT_PATH = os.path.join(mask_dir, output_name)

    cv2.imwrite(OUTPUT_PATH, cropped)
    print(f"保存しました: {OUTPUT_PATH}")

