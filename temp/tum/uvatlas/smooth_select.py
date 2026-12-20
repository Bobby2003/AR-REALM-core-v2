"""Graph-diffused view selection + chart construction for the TUM fr1_room fine mesh.

Loads per-face keyframe unary scores [K,M] (select_kf.py), diffuses them over the face adjacency graph
(St = (1-alpha) S0 + alpha * A_norm St, several iterations) so that view labels become spatially
coherent regions, takes argmax, resolves never-observed faces from neighbours, builds connected
components of equal-view faces (charts) and merges tiny charts (<min_faces) into their dominant
neighbour chart.

Usage: python smooth_select.py --tag kf5 --alpha 0.65 --iters 5 --min-faces 30 [--sweep]
Outputs: view_final.npy int16[M], comp_final.npy int32[M], select_final.npz, select_stats.json
"""
import os, sys, time, argparse, json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon')
OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')


def build_adj(M):
    pa = np.load(os.path.join(OUT, '_adj_a.npy')).astype(np.int64)
    pb = np.load(os.path.join(OUT, '_adj_b.npy')).astype(np.int64)
    deg = np.bincount(pa, minlength=M) + np.bincount(pb, minlength=M)
    return pa, pb, deg.astype(np.float32)


def build_gpu_norm_adj(pa, pb, M, dev):
    rows = np.concatenate([pa, pb]); cols = np.concatenate([pb, pa])
    order = np.argsort(rows, kind='stable'); rows = rows[order]; cols = cols[order]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=M))]).astype(np.int64)
    deg = np.bincount(rows, minlength=M).astype(np.float32)
    vals = (1.0 / deg[rows]).astype(np.float32)
    A = torch.sparse_csr_tensor(torch.from_numpy(indptr).to(dev), torch.from_numpy(cols).to(dev), torch.from_numpy(vals).to(dev), size=(M, M), device=dev)
    return A


def smooth_scores(tag, alpha, iters, M, A, dev, chunk=64):
    """returns best_view int16[M], best_score f32[M] (smoothed max), using chunked GPU power iteration."""
    S_path = os.path.join(OUT, 'scores_%s.npy' % tag)
    S = np.load(S_path, mmap_mode='r')
    NK = S.shape[0]
    best_view = np.full(M, -1, np.int16); best_score = np.zeros(M, np.float32)
    for b0 in range(0, NK, chunk):
        b1 = min(NK, b0 + chunk)
        S0 = torch.from_numpy(np.asarray(S[b0:b1], dtype=np.float32)).t().contiguous().to(dev)  # [M, c]
        St = S0
        for it in range(iters):
            St = (1.0 - alpha) * S0 + alpha * torch.sparse.mm(A, St)
        mx, arg = St.max(dim=1)
        mxn = mx.cpu().numpy(); argn = arg.cpu().numpy()
        upd = mxn > best_score
        best_score[upd] = mxn[upd]; best_view[upd] = (b0 + argn[upd]).astype(np.int16)
        del S0, St, mx, arg
    return best_view, best_score


def propagate(view, pa, pb, deg, rounds=40):
    """Assign never-observed faces (-1) the most common label among resolved neighbours."""
    M = len(view)
    for r in range(rounds):
        un = view < 0
        if not un.any(): break
        ua = un[pa] & (view[pb] >= 0); ub = un[pb] & (view[pa] >= 0)
        src = np.concatenate([pa[ua], pb[ub]]); alt = np.concatenate([view[pb[ua]], view[pa[ub]]]).astype(np.int64)
        if len(src) == 0: break
        NL = 2000
        keys = src.astype(np.int64) * NL + alt
        uk, cnt = np.unique(keys, return_counts=True)
        face = uk // NL; al = (uk % NL).astype(np.int16)
        o = np.lexsort((-cnt, face)); face = face[o]; al = al[o]; cnt = cnt[o]
        first = np.ones(len(face), bool); first[1:] = face[1:] != face[:-1]
        view[face[first]] = al[first]
    return view


def comps(view, pa, pb, M):
    ok = view >= 0
    m = ok[pa] & ok[pb] & (view[pa] == view[pb])
    g = coo_matrix((np.ones(int(m.sum()), np.int8), (pa[m], pb[m])), shape=(M, M)).tocsr()
    nc, lab = connected_components(g, directed=False)
    return nc, lab.astype(np.int32)


def merge_tiny(view, pa, pb, M, min_faces=30, rounds=4):
    for r in range(rounds):
        nc, lab = comps(view, pa, pb, M)
        cnt = np.bincount(lab, minlength=nc)
        tiny = cnt < min_faces
        ca = lab[pa]; cb = lab[pb]; diff = ca != cb
        s1 = diff & tiny[ca]; s2 = diff & tiny[cb]
        k1 = ca[s1].astype(np.int64) * nc + cb[s1]
        k2 = cb[s2].astype(np.int64) * nc + ca[s2]
        keys = np.concatenate([k1, k2])
        if len(keys) == 0: break
        uk, cn = np.unique(keys, return_counts=True)
        src = uk // nc; dst = uk % nc
        priority = (~tiny[dst]).astype(np.int8)
        # per source: prefer non-tiny neighbour then highest edge count
        o = np.lexsort((-cn, -priority, src))
        src = src[o]; dst = dst[o]
        first = np.ones(len(src), bool); first[1:] = src[1:] != src[:-1]
        selsrc = src[first]; seldst = dst[first]
        chart_label = np.zeros(nc, np.int16); chart_label[lab] = view
        newlab = chart_label.copy(); newlab[selsrc] = chart_label[seldst]
        fm = tiny[lab]
        view = view.copy()
        view[fm] = newlab[lab[fm]]
        # print('    merge round %d: tiny charts %d -> merged %d' % (r, tiny.sum(), len(selsrc)))
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='kf5')
    ap.add_argument('--alpha', type=float, default=0.65)
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--min-faces', type=int, default=30)
    ap.add_argument('--merge-rounds', type=int, default=4)
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--save', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cuda')
    z = np.load(os.path.join(RECON, 'room_fine.npz'))
    M = len(z['F']); del z
    pa, pb, deg = build_adj(M)
    A = build_gpu_norm_adj(pa, pb, M, dev)
    print('adj built; nnz', int(A.values().numel()), flush=True)
    configs = [(a.alpha, a.iters)] if not a.sweep else [(0.5, 3), (0.6, 4), (0.65, 5), (0.7, 6), (0.8, 8)]
    res = None
    for (alpha, iters) in configs:
        t = time.time()
        view, score = smooth_scores(a.tag, alpha, iters, M, A, dev)
        valid0 = (view >= 0)
        view = propagate(view, pa, pb, deg, rounds=60)
        unresolved = int((view < 0).sum())
        view_m = merge_tiny(view, pa, pb, M, a.min_faces, a.merge_rounds)
        nc, lab = comps(view_m, pa, pb, M)
        cnt = np.bincount(lab, minlength=nc)
        big = cnt >= a.min_faces
        stats = dict(alpha=alpha, iters=iters, valid_before_prop=int(valid0.sum()), unresolved_after_prop=unresolved,
                     n_faces=int(M), n_charts=int(nc), n_charts_ge_min=int(big.sum()), faces_in_big=int(cnt[big].sum()), max_chart=int(cnt.max()),
                     med_big=float(np.median(cnt[big])) if big.any() else 0, tiny_charts=int((~big).sum()), tiny_faces=int(cnt[~big].sum()),
                     views_used=int(len(np.unique(view_m[view_m >= 0]))), score_changed=float((view_m != view).mean()))
        print('alpha %.2f iters %d: valid0 %d, unresolved-after-prop %d, charts %d (>=%d faces: %d covering %.3f of faces; max %d, med %.0f), tiny charts %d (%d faces), views used %d  (%.1fs)' % (
            alpha, iters, valid0.sum(), unresolved, nc, a.min_faces, big.sum(), cnt[big].sum() / M, cnt.max(), stats['med_big'], (~big).sum(), cnt[~big].sum(), stats['views_used'], time.time() - t), flush=True)
        res = (view_m, score, lab, nc, stats)
    if a.save:
        view_m, score, lab, nc, stats = res
        # labels are keyframe indices -> map to actual registered frame indices
        kf_frames = np.load(os.path.join(OUT, 'kf_info_%s.npz' % a.tag))['kf_frames']
        vf = np.where(view_m >= 0, kf_frames[np.clip(view_m, 0, len(kf_frames) - 1)], -1).astype(np.int16)
        view_m = vf
        np.save(os.path.join(OUT, 'view_final.npy'), view_m.astype(np.int16))
        np.save(os.path.join(OUT, 'comp_final.npy'), lab.astype(np.int32))
        np.savez(os.path.join(OUT, 'select_final.npz'), view=view_m.astype(np.int16), comp=lab.astype(np.int32), score=score.astype(np.float32), **stats)
        json.dump(stats, open(os.path.join(OUT, 'select_stats.json'), 'w'), indent=1)
        print('saved view_final.npy / comp_final.npy / select_stats.json')


if __name__ == '__main__':
    main()
