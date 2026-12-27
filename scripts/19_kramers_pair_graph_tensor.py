import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)
torch.set_num_threads(8)

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
UNORDERED = [(a, b) for a in range(6) for b in range(a, 6)]
EV_LOCAL = [0, 2, 3, 7]
OD_LOCAL = [1, 4, 5, 6]


def assembly_flat():
    flat = []
    for a in range(6):
        for b in range(6):
            for loc in (EV_LOCAL, OD_LOCAL):
                for i in range(4):
                    for j in range(4):
                        flat.append((a * 8 + loc[i]) * 48 + b * 8 + loc[j])
    return np.array(flat)


def extract_graph_features(X103, n_cfg):
    node = np.zeros((n_cfg, 4, 20))
    edge = np.zeros((n_cfg, 6, 50))
    for cid in range(n_cfg):
        rows = X103[cid * 36:(cid + 1) * 36].reshape(6, 6, 103)
        ppfeat = rows[:, 0, :50]
        edge[cid] = ppfeat
        for p in range(4):
            inc = [k for k, (a, b) in enumerate(PAIRS) if p in (a, b)]
            k0 = inc[0]
            a, b = PAIRS[k0]
            vec = ppfeat[k0]
            if p == a:
                occ = vec[6]
                site = vec[11:23]
            else:
                occ = vec[7]
                site = vec[23:35]
            params = vec[47:50]
            rank1 = np.zeros(4)
            rank1[p] = 1.0
            node[cid, p] = np.concatenate([[occ], site, params, rank1])
    return node, edge


class KramersPairGraphTensorNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.node_enc = nn.Sequential(nn.Linear(20, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.edge_enc = nn.Sequential(nn.Linear(50, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.msg_mlp = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.node_upd = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.edge_upd = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.block_mlp = nn.Sequential(nn.Linear(2 * hidden + 3, 128), nn.SiLU(),
                                       nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 32))
        idx_a = torch.tensor([a for a, b in UNORDERED], dtype=torch.long)
        idx_b = torch.tensor([b for a, b in UNORDERED], dtype=torch.long)
        rel = np.zeros((21, 3))
        for k, (a, b) in enumerate(UNORDERED):
            pa = set(PAIRS[a])
            pb = set(PAIRS[b])
            rel[k] = [1.0 if a == b else 0.0,
                      1.0 if len(pa & pb) == 1 else 0.0,
                      1.0 if len(pa & pb) == 0 else 0.0]
        self.register_buffer("idx_a", idx_a)
        self.register_buffer("idx_b", idx_b)
        self.register_buffer("rel", torch.tensor(rel))
        self.ev = torch.tensor(EV_LOCAL, dtype=torch.long)
        self.od = torch.tensor(OD_LOCAL, dtype=torch.long)
        self.incident = {p: torch.tensor([k for k, (a, b) in enumerate(PAIRS) if p in (a, b)], dtype=torch.long)
                         for p in range(4)}
        self.pa = torch.tensor([a for a, b in PAIRS], dtype=torch.long)
        self.pb = torch.tensor([b for a, b in PAIRS], dtype=torch.long)

    def forward(self, node, edge):
        B = node.shape[0]
        h = self.node_enc(node)
        e = self.edge_enc(edge)
        for _ in range(2):
            ha = h[:, self.pa]
            hb = h[:, self.pb]
            m = self.msg_mlp(torch.cat([ha, hb, e], dim=-1))
            agg = torch.zeros((B, 4, h.shape[-1]))
            for p in range(4):
                agg[:, p] = m[:, self.incident[p]].mean(dim=1)
            h = h + self.node_upd(torch.cat([h, agg], dim=-1))
            ha = h[:, self.pa]
            hb = h[:, self.pb]
            e = e + self.edge_upd(torch.cat([e, ha, hb], dim=-1))
        eP = e[:, self.idx_a]
        eR = e[:, self.idx_b]
        rel = self.rel.unsqueeze(0).expand(B, 21, 3)
        blk = self.block_mlp(torch.cat([eP, eR, rel], dim=-1))
        # 每个块 32 维：even 4x4 + odd 4x4
        C = torch.zeros((B, 48, 48))
        for k, (a, b) in enumerate(UNORDERED):
            v = blk[:, k, :]
            even = v[:, :16].reshape(B, 4, 4)
            odd = v[:, 16:].reshape(B, 4, 4)
            if a == b:
                even = 0.5 * (even + even.transpose(1, 2))
                odd = 0.5 * (odd + odd.transpose(1, 2))
            re = a * 8 + self.ev
            ce = b * 8 + self.ev
            ro = a * 8 + self.od
            co = b * 8 + self.od
            C[:, re[:, None], ce[None, :]] = even
            C[:, ro[:, None], co[None, :]] = odd
            if a != b:
                C[:, ce[:, None], re[None, :]] = even.transpose(1, 2)
                C[:, co[:, None], ro[None, :]] = odd.transpose(1, 2)
        return C, blk


def rel_err_per_config(C_pred, C_true):
    return np.linalg.norm(C_pred - C_true, axis=(1, 2)) / np.linalg.norm(C_true, axis=(1, 2))


def main():
    z = np.load("data/18_tail_extra_dataset.npz", allow_pickle=True)
    X103 = z["X"]
    YC = z["YC"]
    chi = z["chi_exact"]
    n_cfg = chi.shape[0]
    node_feat, edge_feat = extract_graph_features(X103, n_cfg)
    # 目标为无向块对 21×32
    YC4 = YC.reshape(n_cfg, 6, 6, 32)
    YU = np.zeros((n_cfg, 21, 32))
    for k, (a, b) in enumerate(UNORDERED):
        YU[:, k] = YC4[:, a, b]
    test_ids = [cid for cid in range(n_cfg) if cid % 6 == 5]
    val_ids = [cid for cid in range(n_cfg) if cid % 6 == 2]
    train_ids = [cid for cid in range(n_cfg) if cid not in set(test_ids) and cid not in set(val_ids)]
    print("split", len(train_ids), len(val_ids), len(test_ids))
    nmean = node_feat[train_ids].reshape(-1, 20).mean(0)
    nstd = node_feat[train_ids].reshape(-1, 20).std(0)
    nstd[nstd < 1e-12] = 1
    emean = edge_feat[train_ids].reshape(-1, 50).mean(0)
    estd = edge_feat[train_ids].reshape(-1, 50).std(0)
    estd[estd < 1e-12] = 1
    ymean = YU[train_ids].reshape(-1, 32).mean(0)
    ystd = YU[train_ids].reshape(-1, 32).std(0)
    ystd[ystd < 1e-12] = 1

    node_t = torch.tensor((node_feat - nmean) / nstd)
    edge_t = torch.tensor((edge_feat - emean) / estd)
    Ymean_t = torch.tensor(ymean)
    Ystd_t = torch.tensor(ystd)
    chi_t = torch.tensor(chi)
    tr_t = torch.tensor(train_ids, dtype=torch.long)
    va_t = torch.tensor(val_ids, dtype=torch.long)
    te_t = torch.tensor(test_ids, dtype=torch.long)
    C_true_te = chi[test_ids]
    C_true_va = chi[val_ids]

    def eval_ids(net, ids_t, ids_np):
        net.eval()
        with torch.no_grad():
            C, _ = net(node_t[ids_t], edge_t[ids_t])
            Cnp = C.numpy()
        err = rel_err_per_config(Cnp, chi[ids_np])
        return err, Cnp

    def unstand_blk(blk):
        return blk * Ystd_t + Ymean_t

    results = {}
    preds_test = []
    preds_val = []
    for seed in range(1):
        torch.manual_seed(seed)
        net = KramersPairGraphTensorNet(hidden=64)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        best_val = float("inf")
        best_state = None
        patience = 0
        for epoch in range(900):
            net.train()
            opt.zero_grad()
            C, _ = net(node_t[tr_t], edge_t[tr_t])
            d = C - chi_t[tr_t]
            rel2 = (torch.linalg.norm(d.reshape(len(train_ids), -1), dim=1) /
                    torch.linalg.norm(chi_t[tr_t].reshape(len(train_ids), -1), dim=1)) ** 2
            loss = torch.mean(rel2)
            loss.backward()
            opt.step()
            if epoch % 25 == 0:
                err_va, _ = eval_ids(net, va_t, val_ids)
                vr = float(err_va.mean())
                if vr < best_val * (1 - 1e-5):
                    best_val = vr
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
            if patience > 50:
                break
        net.load_state_dict(best_state)
        err_tr, _ = eval_ids(net, tr_t, train_ids)
        err_va, Cva = eval_ids(net, va_t, val_ids)
        err_te, Cte = eval_ids(net, te_t, test_ids)
        preds_test.append(Cte)
        preds_val.append(Cva)
        rec = {"seed": seed, "epochs": epoch,
               "train_mean": float(err_tr.mean()), "val_mean": float(err_va.mean()),
               "test_mean": float(err_te.mean()), "test_max": float(err_te.max()),
               "count_le_0p2": int(np.sum(err_te <= 0.2)),
               "test_per_config": err_te.tolist()}
        results[f"seed_{seed}"] = rec
        print("seed", seed, "ep", epoch, "train/val/test",
              round(rec["train_mean"], 4), round(rec["val_mean"], 4),
              round(rec["test_mean"], 4), "max", round(rec["test_max"], 4),
              "<=0.2", rec["count_le_0p2"])
    C_avg = np.mean(preds_test, axis=0)
    err_avg = rel_err_per_config(C_avg, C_true_te)
    tail_old = [113, 101, 89, 65]
    idx_map = {cid: i for i, cid in enumerate(test_ids)}
    results["single_seed_eval"] = {
        "test_mean": float(err_avg.mean()), "test_max": float(err_avg.max()),
        "count_le_0p2": int(np.sum(err_avg <= 0.2)),
        "median": float(np.median(err_avg)),
        "tail_old_errors": [float(err_avg[idx_map[c]]) for c in tail_old if c in idx_map],
        "test_per_config": err_avg.tolist(),
    }
    print("ensemble", round(float(err_avg.mean()), 4), round(float(err_avg.max()), 4),
          "<=0.2", int(np.sum(err_avg <= 0.2)), "median", round(float(np.median(err_avg)), 4))
    out = {"model": "Kramers-pair graph tensor net with T-block/quaternion basis and symmetry-shared block outputs (210 configs, single-seed 900-epoch run)",
           "n_configs": n_cfg, "train_ids": train_ids, "val_ids": val_ids, "test_ids": test_ids,
           "results": results}
    Path("data/19_kramers_pair_graph_tensor.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez("data/19_kramers_pair_graph_tensor.npz", chi_pred_test_ensemble=C_avg,
             chi_exact_test=C_true_te, test_ids=np.array(test_ids))


if __name__ == "__main__":
    main()
