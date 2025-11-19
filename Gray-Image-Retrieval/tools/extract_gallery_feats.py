import os, sys, numpy as np, cv2, argparse
import caffe

def preprocess_gray_bgr(img, size=(224,224)):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype('float32')
    g = cv2.resize(g, size, interpolation=cv2.INTER_LINEAR)
    g = (g - 128.0) / 128.0
    return np.stack([g, g, g], axis=0)  # (3,H,W)

def collect_paths(gallery_dir, exts=('.jpg','.jpeg','.png','.JPG','.JPEG','.PNG')):
    ps=[]
    for r,_,fs in os.walk(gallery_dir):
        for f in fs:
            if f.endswith(exts): ps.append(os.path.join(r,f))
    ps.sort(); return ps

def main(a):
    if a.gpu >= 0:
        caffe.set_device(a.gpu); caffe.set_mode_gpu()
    else:
        caffe.set_mode_cpu()

    if not os.path.exists(a.deploy):  raise FileNotFoundError(a.deploy)
    if not os.path.exists(a.weight):  raise FileNotFoundError(a.weight)

    net = caffe.Net(a.deploy, a.weight, caffe.TEST)
    paths = collect_paths(a.gallery_dir)
    if not paths: raise RuntimeError(f"No images under {a.gallery_dir}")

    B = a.batch
    H, W = a.size
    feats=[]; keep=[]
    net.blobs['data'].reshape(B, 3, H, W)

    for i in range(0, len(paths), B):
        chunk = paths[i:i+B]
        blob = np.zeros((B,3,H,W), dtype='float32')
        valid = 0
        for j,p in enumerate(chunk):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None: continue
            blob[j] = preprocess_gray_bgr(img, (H,W))
            valid += 1
        if valid == 0: continue

        net.blobs['data'].data[...] = blob
        _ = net.forward()
        f = net.blobs[a.layer].data[:valid]
        if f.ndim == 4:  # (N,C,h,w) -> GAP
            f = f.reshape(valid, f.shape[1], -1).mean(axis=2)
        else:
            f = f.reshape(valid, -1)
        f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
        feats.append(f.astype('float32')); keep += chunk
        if (i//B) % 20 == 0:
            print(f"progress: {i+valid}/{len(paths)}")

    feats = np.concatenate(feats, 0) if feats else np.zeros((0,1), dtype='float32')
    os.makedirs(os.path.dirname(a.out_npy), exist_ok=True)
    np.save(a.out_npy, feats)
    with open(a.out_npy.replace('.npy','.paths.txt'),'w') as w:
        w.write('\n'.join(keep))
    print('saved:', a.out_npy, feats.shape, 'paths:', len(keep))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gallery_dir', required=True)
    ap.add_argument('--out_npy', required=True)
    ap.add_argument('--deploy', default='model/vgg_19_gray_bn/deploy.prototxt')
    ap.add_argument('--weight', default='model/vgg_19_gray_bn/vgg19_bn_gray_ft_iter_150000.caffemodel')
    ap.add_argument('--layer',  default='pool5')
    ap.add_argument('--size',   type=int, nargs=2, default=[224,224], help='H W')
    ap.add_argument('--gpu',    type=int, default=-1, help='GPU id; -1 for CPU')
    ap.add_argument('--batch',  type=int, default=64)
    a = ap.parse_args()
    main(a)
