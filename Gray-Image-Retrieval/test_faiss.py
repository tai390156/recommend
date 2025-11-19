import os, glob, argparse, shutil
import numpy as np, cv2, caffe
from search.faiss_search import FaissKnnSearch

def preprocess_gray_bgr(img, size=(224,224)):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype('float32')
    g = cv2.resize(g, size, interpolation=cv2.INTER_LINEAR)
    g = (g - 128.0)/128.0
    return np.stack([g,g,g], axis=0)  # (3,H,W)

def load_net(model_path, gpu_id):
    deploy = os.path.join(model_path, 'deploy.prototxt')
    if not os.path.exists(deploy):
        raise FileNotFoundError(deploy)
    # 代表的な caffemodel 名を順に探索
    weight = None
    for name in [
        'vgg19_bn_gray_ft_iter_150000.caffemodel',
        'vgg19_gray_bn.caffemodel',
        'vgg19_gray_bn_ft.caffemodel',
    ]:
        p = os.path.join(model_path, name)
        if os.path.exists(p):
            weight = p; break
    if weight is None:
        raise FileNotFoundError(f'*.caffemodel not found under {model_path}')

    if gpu_id >= 0:
        caffe.set_device(gpu_id); caffe.set_mode_gpu()
    else:
        caffe.set_mode_cpu()
    net = caffe.Net(deploy, weight, caffe.TEST)
    return net

def forward_feat(net, img, layer='pool5', size=(224,224)):
    blob = preprocess_gray_bgr(img, size)
    net.blobs['data'].reshape(1,3,size[0],size[1])
    net.blobs['data'].data[...] = blob
    _ = net.forward()
    f = net.blobs[layer].data.copy()
    # (N,C,H,W) → C のグローバル平均（or そのまま1D）
    f = f.reshape(f.shape[1], -1).mean(axis=1) if f.ndim == 4 else f.reshape(-1)
    f = f / (np.linalg.norm(f)+1e-12)
    return f.astype('float32')

def main(a):
    os.makedirs(a.out_path, exist_ok=True)
    # 入力画像列挙
    exts = ('.jpg','.jpeg','.png','.bmp','.JPG','.JPEG','.PNG','.BMP')
    q_paths = sorted(
        p for p in glob.glob(os.path.join(a.in_path, '**', '*'), recursive=True)
        if p.endswith(exts)
    )
    if not q_paths:
        raise RuntimeError('No images under ' + a.in_path)

    # 特徴DBの発見（features_det_val.npy か features.npy を探す）
    feat_path = None
    for cand in ['features_det_val.npy', 'features.npy']:
        p = os.path.join(a.imagenet_path, cand)
        if os.path.exists(p):
            feat_path = p; break
    if feat_path is None:
        raise FileNotFoundError('features_*.npy not found under ' + a.imagenet_path)
    pt_path = feat_path.replace('.npy', '.paths.txt')
    if not os.path.exists(pt_path):
        raise FileNotFoundError(pt_path)
    g_paths = [l.strip() for l in open(pt_path)]

    # 検索器
    knn = FaissKnnSearch(feat_path, use_gpu=(a.gpu_id>=0), gpu_id=max(a.gpu_id,0))

    # ネット
    net = load_net(a.model_path, a.gpu_id)

    # 出力CSV
    pairs_txt = os.path.join(a.out_path, 'pairs.csv')
    with open(pairs_txt, 'w') as w:
        w.write('query,ref,dist\n')
        for qi, qp in enumerate(q_paths, 1):
            img = cv2.imread(qp, cv2.IMREAD_COLOR)
            if img is None:
                continue
            q = forward_feat(net, img, layer=a.layer, size=(a.size,a.size))
            I,D = knn.search(q, topk=a.topk)
            idx = int(I[0][0]); dist = float(D[0][0])
            ref = g_paths[idx]
            # 参照画像コピー（確認用）
            ref_copy = os.path.join(a.out_path, f'{os.path.basename(qp)}__ref.jpg')
            try:
                shutil.copy(ref, ref_copy)
            except Exception:
                pass
            w.write(f'{qp},{ref},{dist:.6f}\n')
            if qi % 20 == 0:
                print(f'processed {qi}/{len(q_paths)}')
    print('Done. CSV:', pairs_txt)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--in_path', required=True)
    ap.add_argument('--out_path', required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--imagenet_path', required=True)
    ap.add_argument('--gpu_id', type=int, default=-1)
    ap.add_argument('--layer', default='pool5')
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--topk', type=int, default=1)
    a = ap.parse_args()
    main(a)
