import os
import argparse
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import torch
import torchvision
from torchvision import transforms
from sklearn.cluster import KMeans

from composition_map_creation.modules import DinoFeaturizer

# SAM-HQ
from segment_anything_hq import (
    SamAutomaticMaskGenerator,
    sam_model_registry,
)


# -----------------------------
# Utils
# -----------------------------
def make_palette(n_colors=256):
    """適当なカラーのパレット（'P'モードPNG用）。"""
    rng = np.random.RandomState(42)
    pal = []
    for _ in range(n_colors):
        pal.extend(rng.randint(0, 255, size=3).tolist())
    return pal[:768]  # 256*3


def transform_to_mask_array(anns, H=256, W=256):
    """
    SAMの出力を (H, W, K) の0/1配列へ。
    既存チャネルの上書きをしない安全版。
    """
    if len(anns) == 0:
        return np.zeros((H, W, 0), dtype=np.uint8)

    # 面積の大きい順
    sorted_anns = sorted(anns, key=lambda x: x["area"], reverse=True)
    masks = []
    for ann in sorted_anns:
        if ann["area"] < 20:  # 小さすぎるマスクは捨てる
            continue
        m = ann["segmentation"].astype(np.uint8)
        if (m.shape[0] != H) or (m.shape[1] != W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        masks.append(m)

    if len(masks) == 0:
        return np.zeros((H, W, 0), dtype=np.uint8)

    mask_array = np.stack(masks, axis=-1)  # (H, W, K)
    return mask_array


def setup_sam(model_path, device="cuda"):
    sam_checkpoint = os.path.join(model_path, "sam_hq_vit_h.pth")
    model_type = "vit_h"

    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)

    # カバレッジを稼ぐ設定（黒穴を減らす）
    mask_generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=64,
        pred_iou_thresh=0.75,          # 少し緩め
        stability_score_thresh=0.85,   # HQ向け閾値
        min_mask_region_area=20,
        crop_n_layers=1,               # クロップ有効化で取りこぼし減
        crop_overlap_ratio=0.4,
        box_nms_thresh=0.6,
    )
    return mask_generator


def get_features(img_t, backbone, out_hw=(256, 256)):
    """
    img_t: (1,C,H,W) or (C,H,W) Tensor (normalized)
    backbone: DinoFeaturizer
    return: (H,W,768) numpy
    """
    if img_t.dim() == 3:  # (C,H,W)
        img_t = img_t.unsqueeze(0)

    with torch.no_grad():
        feats, _ = backbone(img_t)  # (B,768,h,w)

    feats = torchvision.transforms.Resize(out_hw)(feats)
    feats = feats.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # (H,W,768)
    return feats


def save_indexed_png(path, label2d, palette):
    label2d = label2d.astype(np.uint8)
    pi = Image.fromarray(label2d, 'P')
    pi.putpalette(palette + [0] * (768 - len(palette)))
    pi.save(path)


def save_mask_class_regions(images_tensor, masks, save_dirs, image_names, mean, std):
    """
    正規化済みテンソル(images_tensor)と対応するマスク(masks)を受け取り、
    クラスごとにマスクされた画像を保存する。
    """
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)

    for idx, (img_t, mask) in enumerate(zip(images_tensor, masks)):
        if mask.ndim != 2:
            raise ValueError("maskは(H, W)の2次元配列である必要があります。")
        mask = mask.astype(np.int64)
        unique_labels = np.unique(mask)
        img_np = img_t.numpy()
        out_dir = save_dirs[idx]
        os.makedirs(out_dir, exist_ok=True)
        base_name = image_names[idx]

        for label in unique_labels:
            if label < 0:
                continue
            region = (mask == label).astype(np.float32)
            if region.sum() == 0:
                continue

            # 正規化を解除した後にマスク外を完全に0(黒)へ
            unnormalized_full = img_np * std_t.numpy() + mean_t.numpy()
            masked = unnormalized_full * region[None, :, :]
            masked = np.clip(masked, 0.0, 1.0)
            img_uint8 = (masked.transpose(1, 2, 0) * 255).astype(np.uint8)

            out_path = os.path.join(out_dir, f"{base_name}_class_{label}_region.png")
            Image.fromarray(img_uint8).save(out_path)


# -----------------------------
# Refinement (SAMで境界整形 + 穴埋め)
# -----------------------------
def refine_with_sam(image_paths, dino_masks, save_dirs, model_path,
                    image_size=256, to_two_class=False):
    """
    dino_masks: (N,H,W) int32/64, 値は {0..K-1}（Kは引数のクラスタ数）
    未被覆画素は必ずDINOで埋めるので黒(未割当)は残らない。
    """
    H = W = image_size
    palette = make_palette()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mask_gen = setup_sam(model_path, device=device)

    refined = np.zeros_like(dino_masks, dtype=np.int64)

    for i, p in enumerate(image_paths):
        print(f"[Refine] image {i}")
        dino_lbl = dino_masks[i].astype(np.int64)  # (H,W)
        mask_dir = save_dirs[i]
        os.makedirs(mask_dir, exist_ok=True)
        base_name = Path(p).stem

        img = cv2.imread(p, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if (img.shape[0] != H) or (img.shape[1] != W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)

        with torch.no_grad():
            anns = mask_gen.generate(img)
        masks = transform_to_mask_array(anns, H, W)  # (H,W,K) or (H,W,0)

        if masks.shape[-1] == 0:
            # 全面DINO
            end_array = dino_lbl.copy()
        else:
            end_array = np.full((H, W), -1, dtype=np.int64)  # -1は未割当の番兵

            # 各SAM領域に最頻DINOラベルを貼る
            for j in range(masks.shape[-1]):
                curr = masks[:, :, j].astype(bool)
                if not np.any(curr):
                    continue
                lbl = dino_lbl[curr]
                most_common = np.bincount(lbl).argmax()
                end_array[curr] = most_common

            # 重要：SAM未被覆（-1）はDINOで穴埋め
            hole = (end_array < 0)
            if hole.any():
                end_array[hole] = dino_lbl[hole]

        # 必要に応じて2値化（面積最大=背景0、他=1）
        if to_two_class:
            uniq, cnt = np.unique(end_array, return_counts=True)
            bg_label = int(uniq[np.argmax(cnt)])
            bin_mask = np.zeros_like(end_array, dtype=np.uint8)
            bin_mask[end_array != bg_label] = 1  # 背景以外を前景
            refined[i] = bin_mask.astype(np.int64)

            # 保存（参考）
            save_indexed_png(os.path.join(mask_dir, f"{base_name}_refined_seg.png"), bin_mask, palette)
        else:
            refined[i] = end_array
            save_indexed_png(os.path.join(mask_dir, f"{base_name}_refined_seg.png"), end_array, palette)

        # 入力画像も保存（デバッグ用）
        cv2.imwrite(os.path.join(mask_dir, f"{base_name}_gt.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    return refined


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", required=True, help="Absolute paths to images")
    parser.add_argument("--pretrained-model-path", default="./pretrained_models/")
    parser.add_argument("--n-clusters", type=int, default=2, help="KMeans clusters")
    parser.add_argument("--sample-factor", type=int, default=500, help="larger -> fewer sampled pixels")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--two-class", action="store_true",
                        help="最終出力を2クラス(背景/前景)に統合して保存する")
    args = parser.parse_args()

    image_paths = args.images
    model_path = args.pretrained_model_path
    H = W = args.image_size

    output_root = Path("/home/taisei/research/main/result")
    mask_save_dirs = []
    image_names = []
    for img_path in image_paths:
        stem = Path(img_path).stem
        image_names.append(stem)
        mask_dir = output_root / stem / "extracted_masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_save_dirs.append(str(mask_dir))

    # 画像前処理
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    tf_img = transforms.Compose([
        transforms.Resize((H, W)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # 画像テンソル用意
    images_tensor = []
    for p in image_paths:
        pil_img = Image.open(p).convert("RGB")
        img_t = tf_img(pil_img)
        images_tensor.append(img_t)

    # DINO特徴抽出 & KMeans
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = DinoFeaturizer().to(device).eval()

    sample_size = (H * W) // args.sample_factor
    all_feats = np.zeros((len(images_tensor) * sample_size, 768), dtype=np.float32)

    for i in range(len(images_tensor)):
        img_t = images_tensor[i].to(device)
        feat_hw = get_features(img_t, backbone, out_hw=(H, W))  # (H,W,768)
        idx = np.arange(H * W)
        random_index = np.random.choice(idx, size=sample_size, replace=False)
        all_feats[i * sample_size: (i + 1) * sample_size, :] = feat_hw.reshape(-1, 768)[random_index, :]

    kmean = KMeans(init="k-means++", n_clusters=args.n_clusters, n_init="auto", random_state=0)
    kmean.fit(all_feats)

    # 全画素にDINOクラスタを割り当て（0..K-1）
    all_masks = np.zeros((len(images_tensor), H, W), dtype=np.int64)
    for i in range(len(images_tensor)):
        print(f"[DINO] image {i}")
        img_t = images_tensor[i].to(device)
        feat_hw = get_features(img_t, backbone, out_hw=(H, W)).reshape(H * W, 768).astype(np.float32)
        mask = kmean.predict(feat_hw).reshape(H, W)  # 0..K-1
        all_masks[i] = mask

    # SAMで境界整形＋穴埋め（必要なら2値化）
    refined_masks = refine_with_sam(
        image_paths=image_paths,
        dino_masks=all_masks,
        save_dirs=mask_save_dirs,
        model_path=model_path,
        image_size=H,
        to_two_class=args.two_class
    )

    save_mask_class_regions(
        images_tensor=images_tensor,
        masks=refined_masks,
        save_dirs=mask_save_dirs,
        image_names=image_names,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    print("Done.")


if __name__ == "__main__":
    main()
