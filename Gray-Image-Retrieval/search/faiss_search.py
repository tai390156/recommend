import numpy as np, faiss

class FaissKnnSearch:
    def __init__(self, gallery_feat_path, use_gpu=True, gpu_id=0):
        self.feats = np.load(gallery_feat_path).astype('float32')
        index = faiss.IndexFlatL2(self.feats.shape[1])
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            co = faiss.GpuClonerOptions(); co.useFloat16 = False; co.device = int(gpu_id)
            index = faiss.index_cpu_to_gpu(res, int(gpu_id), index, co)
        index.add(self.feats)
        self.index = index

    def search(self, q_feat, topk=5):
        if q_feat.ndim == 1:
            q_feat = q_feat[None, :]
        D, I = self.index.search(q_feat.astype('float32'), topk)
        return I, D
