# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dgl
import dgl.function as fn
import torch
import numpy as np
from helper import read_hgr

import os, argparse, itertools
import cma
import cupy as cp
from torch.utils.dlpack import to_dlpack, from_dlpack
from cupyx.scipy.sparse import coo_matrix
from cupyx.scipy.sparse.linalg import eigsh

# batch size dictionary
batch_size_dict = {
    "ibm01": 13000,
    "ibm02": 10000,
    "ibm03": 7000,
    "ibm04": 6000,
    "ibm05": 5000,
    "ibm06": 5000,
    "ibm07": 4000,
    "ibm08": 3500,
    "ibm09": 3500,
    "ibm10": 2600,
    "ibm11": 2200,
    "ibm12": 2000,
    "ibm13": 1500,
    "ibm14": 1200,
    "ibm15": 1000,
    "ibm16": 900,
    "ibm17": 900,
    "ibm18": 800,
    "sparcT1_core": 1860,
    "neuron": 1700,
    "stereo_vision": 1700,
    "des90": 1300,
    "SLAM_spheric": 1200,
    "cholesky_mc": 1300,
    "segmentation": 1060,
    "bitonic_mesh": 760,
    "dart": 760,
    "openCV": 660,
    "stap_qrd": 620,
    "minres": 600,
    "cholesky_bdti": 590,
    "denoise": 580,
    "sparcT2_core": 560,
    "gsm_switch": 420,
    "mes_noc": 380,
    "LU230": 380,
    "LU_Network": 360,
    "sparcT1_chip2": 300,
    "directrf": 240,
    "bitcoin_miner": 240,
    "Bump_2911.mtx": 180,
    "CurlCurl_4.mtx": 200,
    "Ga41As41H72.mtx": 200,
    "Geo_1438.mtx": 250,
    "HV15R.mtx": 130,
    "StocF-1465.mtx": 200,
    "circuit5M.mtx": 100,
    "dgreen.mtx": 300,
    "sha256": 1200,
    "aes": 1500,
    "part": 1500,
}

PARTITION_DTYPE = torch.uint8

# build bipartite Laplacian from dgl graph
def bipartite_L_from_dgl(g, etype=('cell', 'connect', 'net'), device="cuda:0", symmetric=False):
    u_cell, v_net = g.edges(etype=etype)
    u_cell = u_cell.to(device)
    v_net = v_net.to(device)

    n_cells = g.num_nodes(etype[0])
    n_nets = g.num_nodes(etype[2])
    n_total = n_cells + n_nets
    net_offset = n_cells

    # === 1️⃣ Compute net degrees |e| (how many cells per net)
    net_deg = torch.zeros(n_nets, device=device, dtype=torch.float32)
    net_deg.scatter_add_(0, v_net, torch.ones_like(v_net, dtype=torch.float32))
    net_deg = net_deg.clamp(min=1.0)

    # === 2️⃣ Edge weights normalization
    if symmetric:
        # symmetric scaling: 1/sqrt(|e|)
        w_edge = 1.0 / torch.sqrt(net_deg[v_net])
    else:
        # Zhou normalization: 1/|e|
        w_edge = 1.0 / net_deg[v_net]

    # Duplicate edges for undirected bipartite graph
    src_all = torch.cat([u_cell, v_net + net_offset], dim=0).long()
    dst_all = torch.cat([v_net + net_offset, u_cell], dim=0).long()
    data_all = torch.cat([w_edge, w_edge], dim=0).float()

    # === 3️⃣ Convert to CuPy COO for GPU sparse ops
    src_cp = cp.fromDlpack(to_dlpack(src_all))
    dst_cp = cp.fromDlpack(to_dlpack(dst_all))
    data_cp = cp.fromDlpack(to_dlpack(data_all))

    A_cp = coo_matrix((data_cp, (src_cp, dst_cp)), shape=(n_total, n_total), dtype=cp.float32)
    A_cp.sum_duplicates()

    # === 4️⃣ Degree
    deg_cp = cp.asarray(A_cp.sum(axis=1)).ravel()
    deg_inv_sqrt = 1.0 / cp.sqrt(deg_cp + 1e-12)

    # === 5️⃣ Normalize adjacency
    row_idx = A_cp.row.astype(cp.int64)
    col_idx = A_cp.col.astype(cp.int64)
    data_scaled = A_cp.data * deg_inv_sqrt[row_idx] * deg_inv_sqrt[col_idx]
    A_norm = coo_matrix((data_scaled, (row_idx, col_idx)), shape=(n_total, n_total), dtype=cp.float32)
    A_norm.sum_duplicates()
    A_norm = 0.5 * (A_norm + A_norm.T)  # enforce symmetry

    # === 6️⃣ Laplacian
    eye_idx = cp.arange(n_total, dtype=cp.int64)
    I_cp = coo_matrix((cp.ones(n_total, dtype=cp.float32), (eye_idx, eye_idx)), shape=(n_total, n_total))
    L_cp = I_cp - A_norm

    # === 7️⃣ Sanity checks
    ones = cp.ones(n_total, dtype=cp.float32)
    print("L*1 max abs:", float(cp.max(cp.abs(L_cp @ ones))))

    sqrt_deg = cp.sqrt(deg_cp + 1e-12)
    vec = sqrt_deg  # D^{1/2} * 1
    res = L_cp @ vec
    print("L_sym * D^{1/2}1 max abs:", float(cp.max(cp.abs(res))))

    return L_cp

# compute k smallest eigenvectors of bipartite Laplacian using cupyx eigsh
def bipartite_spectral_embeddings_from_dgl(g, etype=('cell','connect','net'), k=16, which='SA', tol=1e-6, maxiter=5000, device="cuda:0"):
    L_cp = bipartite_L_from_dgl(g, etype=etype, device=device)

    eigvals_cp, eigvecs_cp = eigsh(L_cp, k=k, which=which, tol=tol, maxiter=maxiter)

    n_cells = g.num_nodes(etype[0])
    eigvecs_cells_cp = eigvecs_cp[:n_cells, :]  # (n_cells, k)

    # Convert eigvecs_cells_cp to torch tensor via DLPack (zero-copy)
    eigvecs_cells_torch = from_dlpack(eigvecs_cells_cp.toDlpack()).to(device=device)
    eigvals_cp = from_dlpack(eigvals_cp.toDlpack()).to(device=device)

    # Return cupy eigenvalues and torch embeddings for cells
    return eigvals_cp, eigvecs_cells_torch


def load_driver_edges(path):
    """Driver to sink edges. Accepts a DAG dot file or a JSON list of [src, dst]."""
    text = open(path).read().strip()
    if text.startswith("{") or text.startswith("["):
        import json
        raw = json.loads(text)
        return [(int(a), int(b)) for a, b in raw]
    edges = []
    for line in text.splitlines():
        if "->" not in line:
            continue
        a, b = line.replace(";", "").split("->")
        edges.append((int(a), int(b)))
    return edges


def topo_from_edges(n, edges):
    succ = [[] for _ in range(n)]
    indeg = np.zeros(n, dtype=np.int32)
    for u, v in edges:
        if v not in succ[u]:
            succ[u].append(v)
            indeg[v] += 1
    for u in range(n):
        succ[u].sort()
    topo = [int(i) for i in np.flatnonzero(indeg == 0)]
    for u in topo:
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                topo.append(v)
    if len(topo) != n:
        raise ValueError(f"driver graph has a cycle, ordered {len(topo)}/{n}")
    return succ, topo


def envelopes_by_level(F, succ, topo, delta):
    """Ancestor-max / descendant-min, one topological level at a time.

    Runs on GPU. A node's level is one more than its deepest driver, so every
    driver is already finished when that level is updated.
    """
    n = F.shape[0]
    level = np.zeros(n, np.int32)
    for u in topo:
        lu = int(level[u])
        for v in succ[u]:
            nv = lu + 1
            if level[v] < nv:
                level[v] = nv
    eu = np.asarray([u for u, vs in enumerate(succ) for v in vs], dtype=np.int64)
    ev = np.asarray([v for vs in succ for v in vs], dtype=np.int64)
    if eu.size == 0:
        return F.copy(), F.copy()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    Ft = torch.as_tensor(np.ascontiguousarray(F), dtype=torch.float32, device=device)
    eu_t = torch.as_tensor(eu, dtype=torch.long, device=device)
    ev_t = torch.as_tensor(ev, dtype=torch.long, device=device)
    lv_t = torch.as_tensor(level, dtype=torch.long, device=device)
    delta_t = torch.as_tensor(np.ascontiguousarray(delta), dtype=torch.float32, device=device)
    U = Ft.clone()
    L = Ft.clone()
    max_lv = int(level.max())
    for lv in range(1, max_lv + 1):
        m = lv_t[ev_t] == lv
        if not bool(m.any()):
            continue
        src = U[eu_t[m]] + delta_t
        U.scatter_reduce_(0, ev_t[m][:, None].expand_as(src), src, reduce="amax", include_self=True)
    for lv in range(max_lv - 1, -1, -1):
        m = lv_t[eu_t] == lv
        if not bool(m.any()):
            continue
        src = L[ev_t[m]] - delta_t
        L.scatter_reduce_(0, eu_t[m][:, None].expand_as(src), src, reduce="amin", include_self=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return U.detach().cpu().numpy(), L.detach().cpu().numpy()


def parts_from_quantiles(S):
    """K=4 parts from one score column per candidate. S is [N, P] on GPU.

    Three thresholds, then a comparison. No sort index is built.
    """
    q = torch.quantile(S, torch.tensor([0.25, 0.50, 0.75], device=S.device, dtype=S.dtype), dim=0)
    return (S > q[0:1]).long() + (S > q[1:2]).long() + (S > q[2:3]).long()


def order_embedding_from_spectral(spec, edges, dim=8, standardize=True):
    """X = [X_spec | X_max | X_min] on the cell coordinates already on GPU.

    spec is the smallest nontrivial bipartite-Laplacian eigenvectors.
    Takes the first `dim` columns; output width is 3*dim.
    Sign is fixed so driver to sink increases.
    U/L are hard envelopes along the driver DAG (max forward / min backward).
    """
    if spec.shape[1] < dim:
        raise ValueError(f"need {dim} spectral columns, got {spec.shape[1]}")
    device = spec.device
    F = spec[:, :dim].detach().float().cpu().numpy()
    n = F.shape[0]
    succ, topo = topo_from_edges(n, edges)
    eu = np.asarray([u for u, vs in enumerate(succ) for v in vs], dtype=np.int64)
    ev = np.asarray([v for vs in succ for v in vs], dtype=np.int64)
    for j in range(F.shape[1]):
        if np.sum(F[ev, j] - F[eu, j]) < 0:
            F[:, j] *= -1.0
    ptp = np.maximum(np.ptp(F, axis=0), 1e-12)
    F = (F - F.min(0)) / ptp
    std = np.maximum(F.std(0), 1e-12)
    # delta only keeps the envelope strictly increasing. It is not column scaling.
    delta = 1e-4 * std
    U, L = envelopes_by_level(F, succ, topo, delta)
    Xo = np.concatenate((U, L), axis=1)
    if standardize:
        Xs = F / std
        Xo = Xo / np.maximum(Xo.std(0), 1e-12)
    else:
        # Caller will row-normalize. Column std would shrink the length gaps first.
        Xs = F
    X = np.concatenate((Xs, Xo), axis=1).astype(np.float32)
    return torch.from_numpy(X).to(device)


def augmented_spherical(X):
    """Row-normalize [X, 1]. Positive scale, so sign(x w + b) is unchanged.

    The bias is the last coordinate. Do not add another bias outside.
    """
    ones = torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)
    aug = torch.cat([X, ones], dim=1)
    nrm = torch.linalg.vector_norm(aug, dim=1, keepdim=True).clamp_min(1e-12)
    return aug / nrm, nrm.squeeze(1)

# main function to run the partitioner
def run_partitioner(design_root, design, device, tag, result_root, N_CMA_ITE, KWAY, UB, drivers_path=None, lambda_f=1.0):

    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    config = {
        "hgr_file": design_root + design + ".hgr",
        "hMetis_solution_head": "",
        "solution_file": result_root + tag + "_" + design + "_best_solution.pt",
        "score_file": result_root + tag + "_" + design + "_best_score.pt",
        "device": device,
        "use_weight": False,
        "N_batch": batch_size_dict[design],
        "K": KWAY,
        "e": UB
    }

    hgr_file = config["hgr_file"]
    use_weight = config["use_weight"]
    N_batch = config["N_batch"]
    if os.environ.get("HYSP_NBATCH"):
        N_batch = int(os.environ["HYSP_NBATCH"])
    K = config["K"]
    e = config["e"]

    g = read_hgr(hgr_file)
    cell_cnt, net_cnt = g.num_nodes("cell"), g.num_nodes("net")
    print(g)
    g = g.to(device)

    W = cell_cnt
    th_l = W*(1/K - e)
    th_u = W*(1/K + e)
    print("Partition size constraints: ", th_l, th_u)
    driver_of_net = None
    use_affine = False
    if drivers_path:
        succ = [set() for _ in range(cell_cnt)]
        for u, v in load_driver_edges(drivers_path):
            succ[u].add(v)
        cells_e, nets_e = g.edges(etype="connect")
        pins_of = [[] for _ in range(net_cnt)]
        for c, e in zip(cells_e.tolist(), nets_e.tolist()):
            pins_of[e].append(c)
        drv = [-1] * net_cnt
        known = 0
        for e, pins in enumerate(pins_of):
            hits = [p for p in pins if all(q == p or q in succ[p] for q in pins)]
            if len(hits) == 1:
                drv[e] = hits[0]
                known += 1
        driver_of_net = torch.tensor(drv, device=device, dtype=torch.long)
        # K=2: affine halfspace sign(Xw+b). K>2: HySpecPro argmax projection.
        use_affine = (K == 2)
        dec = "affine" if use_affine else f"proj-{K}"
        print(f"J = C + {lambda_f} * D_quot, drivers on {known}/{net_cnt} nets, decoder={dec}")

    # batch evaluation function
    def evaluation(g, population):
        cell_cnt, B = population.shape
        with torch.no_grad():
            pop = population.to(device=device)
            deg_col = g.nodes["net"].data.get("deg_col", None)
            if deg_col is None:
                deg = g.in_degrees(torch.arange(g.num_nodes('net'), device=device), etype='connect').to(torch.float32)
                deg_col = deg.view(-1, 1)
                g.nodes["net"].data["deg_col"] = deg_col

            if K == 2:
                # Fast binary path: part-1 pin counts.
                assign_b = pop.to(dtype=torch.float32)
                g.nodes["cell"].data["assign_b"] = assign_b
                g['connect'].update_all(fn.copy_u('assign_b', 'm'), fn.sum('m', 'net_sum1'), etype='connect')
                net_sum1 = g.nodes["net"].data["net_sum1"].to(torch.float32)
                net_cut = (net_sum1 > 0.0) & (net_sum1 < deg_col)
                N_cut = net_cut.sum(dim=0).to(torch.float32)
                if use_weight:
                    temp = torch.zeros([cell_cnt, B, K], device=device, dtype=torch.float32)
                    temp.scatter_(2, pop.unsqueeze(2).long(), 1)
                    w = torch.sum(g.nodes["cell"].data["weight"].reshape(-1, 1, 1) * temp, 0)
                    penalty = 50 * torch.sum(torch.relu(w - th_u) + torch.relu(th_l - w), 1)
                else:
                    ones_per_batch = assign_b.sum(dim=0)
                    zeros_per_batch = float(cell_cnt) - ones_per_batch
                    weight_mat = torch.stack([zeros_per_batch, ones_per_batch], dim=1)
                    penalty = 50.0 * torch.sum(torch.relu(weight_mat - th_u) + torch.relu(th_l - weight_mat), dim=1)
                feedback = torch.zeros(B, device=device)
                if driver_of_net is not None:
                    # D_quot: ordered part pairs with at least one driver->sink. K=2 so 0, 1, or 2.
                    known = driver_of_net >= 0
                    drv_part = assign_b[driver_of_net.clamp(min=0)]
                    known_b = known.unsqueeze(1)
                    has_01 = ((drv_part < 0.5) & (net_sum1 > 0.0) & known_b).any(dim=0)
                    has_10 = ((drv_part > 0.5) & (net_sum1 < deg_col) & known_b).any(dim=0)
                    feedback = (has_01.to(torch.float32) + has_10.to(torch.float32))
            else:
                # K-way cut: a net is cut if it touches more than one part.
                parts_present = []
                for k in range(K):
                    mask_k = (pop == k).to(torch.float32)
                    g.nodes["cell"].data["assign_k"] = mask_k
                    g['connect'].update_all(fn.copy_u('assign_k', 'm'), fn.sum('m', 'net_k'), etype='connect')
                    parts_present.append(g.nodes["net"].data["net_k"] > 0)
                n_parts = torch.stack(parts_present, dim=-1).sum(dim=-1)
                net_cut = n_parts > 1
                N_cut = net_cut.sum(dim=0).to(torch.float32)
                if use_weight:
                    temp = torch.zeros([cell_cnt, B, K], device=device, dtype=torch.float32)
                    temp.scatter_(2, pop.unsqueeze(2).long(), 1)
                    w = torch.sum(g.nodes["cell"].data["weight"].reshape(-1, 1, 1) * temp, 0)
                else:
                    w = torch.stack([(pop == k).to(torch.float32).sum(dim=0) for k in range(K)], dim=1)
                penalty = 50.0 * torch.sum(torch.relu(w - th_u) + torch.relu(th_l - w), dim=1)
                feedback = torch.zeros(B, device=device)
                if driver_of_net is not None:
                    # F_net = min over block orders. Exact for K<=7; else random sample.
                    known = driver_of_net >= 0
                    drv_cell = driver_of_net.clamp(min=0)
                    best_fb = None
                    if K <= 7:
                        perm_iter = itertools.permutations(range(K))
                    else:
                        rng = np.random.default_rng(0)
                        perm_iter = [tuple(range(K))] + [
                            tuple(rng.permutation(K).tolist()) for _ in range(64)
                        ]
                    for perm in perm_iter:
                        rank_of = torch.tensor(perm, device=device, dtype=torch.long)
                        cell_rank = rank_of[pop.long()]
                        g.nodes["cell"].data["rank"] = cell_rank.to(torch.float32)
                        g['connect'].update_all(fn.copy_u('rank', 'm'), fn.min('m', 'net_min_rank'), etype='connect')
                        net_min = g.nodes["net"].data["net_min_rank"]
                        drv_rank = cell_rank[drv_cell].to(torch.float32)
                        fb = ((net_min < drv_rank) & known.unsqueeze(1) & net_cut).sum(0).float()
                        best_fb = fb if best_fb is None else torch.minimum(best_fb, fb)
                    feedback = best_fb
            score = (N_cut + lambda_f * feedback + penalty).cpu()
            return score

    # conduct CMA-ES
    def _cma_one_embed(embed, x0=None, cma_stds=None, inject_pure_spec=None, tag=""):
        """One CMA run. Affine: params = [w | b]. Returns (best_sol, best_score, best_wb).

        Warm-start uses Hansen/pycma CMA_stds (per-coord multipliers of sigma0)
        and optional pure-spectral candidate injection into the first ask().
        """
        N_nodes, N_embed = embed.shape
        N_cma_ite = 50
        best_solution = None
        best_score = None
        best_wb = None
        best_wb_f = float("inf")
        sigma = 0.3
        Np = 3  # popsize = N_batch * Np * Ns
        Ns = 1
        Na = 1
        # ASN already stores b as the last column of a unit row. No second bias.
        asn = os.environ.get("HYSP_ASN", "0") == "1" and use_affine
        cma_dim = N_embed if asn else ((N_embed + 1) if use_affine else (N_embed * K * Na))
        if x0 is None:
            x0 = np.zeros(cma_dim, dtype=np.float64)
        else:
            x0 = np.asarray(x0, dtype=np.float64).reshape(-1)
            if x0.size != cma_dim:
                raise ValueError(f"x0 dim {x0.size} != cma_dim {cma_dim}")
        opts = {"popsize": N_batch * Np * Ns}
        if cma_stds is not None:
            stds = np.asarray(cma_stds, dtype=np.float64).reshape(-1)
            if stds.size != cma_dim:
                raise ValueError(f"CMA_stds dim {stds.size} != cma_dim {cma_dim}")
            opts["CMA_stds"] = stds
        if tag:
            print(f"CMA start {tag}: dim={cma_dim} sigma0={sigma} "
                  f"x0_norm={np.linalg.norm(x0):.4g} "
                  f"stds_UL={None if cma_stds is None else float(np.asarray(cma_stds).reshape(-1)[min(8, cma_dim-1)])}")
        es = cma.CMAEvolutionStrategy(x0, sigma, opts)
        unchange_cnt = 0
        global_min = 1e18
        injected_once = False
        for _it in range(N_cma_ite):
            if unchange_cnt >= 5:
                break
            assign_W = es.ask()
            # Hybrid candidate injection: force a few pure-spectral individuals
            # (UL weights = 0) into the first generation (Hansen-style inject).
            if (not injected_once) and inject_pure_spec is not None and use_affine:
                inj = np.asarray(inject_pure_spec, dtype=np.float64).reshape(-1)
                n_inj = min(8, len(assign_W))
                for i in range(n_inj):
                    assign_W[i] = inj.copy()
                injected_once = True
            assign_W_np = np.array(assign_W, dtype=np.float32)
            temp_score_list = []
            if use_affine:
                wb = torch.from_numpy(assign_W_np).to(device).float()
                if asn:
                    logits = embed @ wb.T
                else:
                    w = wb[:, :N_embed]
                    b = wb[:, N_embed]
                    logits = embed @ w.T + b
                    del w, b
                solution = (logits > 0).to(PARTITION_DTYPE)
                del wb, logits
                score = evaluation(g, solution)
                temp_score_list.append(score.detach())
                # track best continuous wb among this generation's discrete winners
                sc_cpu = score.detach().float().cpu()
                gen_best_i = int(torch.argmin(sc_cpu).item())
                gen_best_f = float(sc_cpu[gen_best_i].item())
                if gen_best_f < best_wb_f:
                    best_wb_f = gen_best_f
                    best_wb = assign_W_np[gen_best_i].astype(np.float64).copy()
                if best_score is None:
                    best_score = score.detach()
                    best_solution = solution.detach()
                else:
                    mask = score < best_score
                    best_score[mask] = score[mask]
                    best_solution[:, mask] = solution[:, mask].detach()
                    del mask
                del solution, score
            else:
                assign_W_torch = torch.from_numpy(assign_W_np).reshape(-1, Na, N_embed, K).to(device).float()
                for s in range(Ns):
                    assign_W_torch_s = assign_W_torch[N_batch * Np * s : N_batch * Np * (s + 1)]
                    if K == 2:
                        w_delta = (assign_W_torch_s[..., 1] - assign_W_torch_s[..., 0]).sum(dim=1)
                        logits_delta = embed @ w_delta.T
                        solution = (logits_delta > 0).to(PARTITION_DTYPE)
                        del w_delta, logits_delta
                    else:
                        logits = torch.einsum("ne,paek->pank", embed, assign_W_torch_s)
                        logits = logits.sum(dim=1)
                        logits = logits.permute(1, 0, 2)
                        solution = torch.argmax(logits, 2).to(PARTITION_DTYPE)
                        del logits
                    score = evaluation(g, solution)
                    temp_score_list.append(score.detach())
                    if best_score is None:
                        best_score = score.detach()
                        best_solution = solution.detach()
                    else:
                        mask = score < best_score
                        best_score[mask] = score[mask]
                        best_solution[:, mask] = solution[:, mask].detach()
                        del mask
                    del solution, score, assign_W_torch_s
                del assign_W_torch

            temp_score_list = torch.cat(temp_score_list, 0).cpu().tolist()
            temp_min = min(temp_score_list)
            if temp_min < global_min:
                global_min = temp_min
                unchange_cnt = 0
            else:
                unchange_cnt += 1
            es.tell(assign_W, temp_score_list)
            es.disp()
            del assign_W
        del es
        print("best score after CMA-ES: ", best_score.min())
        return best_solution, best_score, best_wb

    def CMA_ES_iterations(g, embed_list):
        best_solution_list = []
        best_score_list = []
        warm = os.environ.get("HYSP_WARMSTART", "0") == "1"
        ordim = int(os.environ.get("HYSP_ORDIM", "8"))

        for _ in range(N_CMA_ITE):
            for embed_idx, embed in enumerate(embed_list):
                print("embed_idx: ", embed_idx)
                with torch.no_grad():
                    N_nodes, N_embed = embed.shape
                    do_warm = (
                        warm and use_affine and drivers_path is not None
                        and N_embed == 3 * ordim
                        and os.environ.get("HYSP_SPEC_ONLY") != "1"
                        and os.environ.get("HYSP_ASN", "0") != "1"
                    )
                    if do_warm:
                        # Phase 1: spectral-only on X[:, :ordim] (== Xs of order X).
                        # Guarantees a basej-equivalent halfspace before touching U/L.
                        embed_spec = embed[:, :ordim]
                        print(f"warm-start phase1: spectral-only {tuple(embed_spec.shape)}")
                        sol1, sc1, wb1 = _cma_one_embed(embed_spec, tag="phase1-spec")
                        if wb1 is None:
                            wb1 = np.zeros(ordim + 1, dtype=np.float64)
                        w_spec, b_spec = wb1[:ordim], wb1[ordim]
                        # m0 = [w_spec*, 0_16, b*]; UL CMA_stds = 0.2 (Hansen CMA_stds).
                        x0 = np.concatenate([w_spec, np.zeros(2 * ordim), [b_spec]])
                        cma_stds = np.concatenate([
                            np.ones(ordim),
                            np.full(2 * ordim, 0.2),
                            np.ones(1),
                        ])
                        pure = x0.copy()  # UL already 0
                        print(
                            f"warm-start phase2: order {N_embed}-d "
                            f"from m0=[w_spec*,0_{2*ordim},b*] UL_stds=0.2"
                        )
                        sol2, sc2, _wb2 = _cma_one_embed(
                            embed, x0=x0, cma_stds=cma_stds,
                            inject_pure_spec=pure, tag="phase2-order",
                        )
                        # Keep phase1 discrete elites so cut floor is preserved.
                        best_solution = torch.cat([sol1, sol2], dim=1)
                        best_score = torch.cat([sc1, sc2], dim=0)
                    else:
                        best_solution, best_score, _ = _cma_one_embed(embed)

                scores_sorted, indices = torch.sort(best_score)
                best_score = best_score[indices[:3]]
                best_solution = best_solution[:, indices[:3]]
                del indices, scores_sorted

                best_solution_list.append(best_solution)
                best_score_list.append(best_score)

        best_solution_all = torch.cat(best_solution_list, 1)
        best_score_all = torch.cat(best_score_list, 0)
        return best_solution_all, best_score_all

    # conduct batched FM/KL refinement
    def fm_kl_refine_batch(g, assign_batch, th_l, th_u, max_passes=2, max_iters=1000):
        """
        Batched FM/KL refinement.
        - assign_batch: LongTensor [cell_cnt, B] of {0,1}
        Returns: (refined_assign_batch [cell_cnt, B], improved_mask [B])
        """
        assign_batch = assign_batch.to(dtype=PARTITION_DTYPE)
        device_local = assign_batch.device
        cell_cnt = g.num_nodes('cell')
        B = assign_batch.shape[1]

        # Baseline scores per head
        with torch.no_grad():
            baseline_scores = evaluation(g, assign_batch)
        baseline_cut = baseline_scores.to(device_local).float()  # [B]

        part0_sizes = (assign_batch == 0).sum(dim=0).float()  # [B]
        part1_sizes = (cell_cnt - part0_sizes)

        improved_any = torch.zeros(B, dtype=torch.bool, device=device_local)

        def compute_gains_batched(assign_b):
            # Build one-hot per head: [cell_cnt, B, 2]
            onehot = torch.zeros(cell_cnt, B, 2, device=device_local, dtype=torch.float32)
            onehot.scatter_(2, assign_b.long().unsqueeze(2), 1.0)
            g.nodes['cell'].data['part_onehot_b'] = onehot
            g['connect'].update_all(fn.copy_u('part_onehot_b','m'), fn.sum('m','net_counts_b'), etype='connect')
            net_counts = g.nodes['net'].data['net_counts_b']  # [net_cnt, B, 2]
            net_cut = (net_counts[:,:,0] > 0) & (net_counts[:,:,1] > 0)  # [net_cnt, B]
            pos0 = (net_cut & (net_counts[:,:,0] == 1)).to(torch.float32)
            neg0 = ((~net_cut) & (net_counts[:,:,1] == 0)).to(torch.float32)
            pos1 = (net_cut & (net_counts[:,:,1] == 1)).to(torch.float32)
            neg1 = ((~net_cut) & (net_counts[:,:,0] == 0)).to(torch.float32)

            cells_idx, nets_idx = g.in_edges(torch.arange(g.num_nodes('net'), device=device_local), etype='connect')
            # edge contributions [E,B]
            edge_c_pos0 = pos0[nets_idx, :]
            edge_c_neg0 = neg0[nets_idx, :]
            edge_c_pos1 = pos1[nets_idx, :]
            edge_c_neg1 = neg1[nets_idx, :]

            gain0 = torch.zeros(cell_cnt, B, device=device_local, dtype=torch.float32)
            gain1 = torch.zeros(cell_cnt, B, device=device_local, dtype=torch.float32)
            gain0.index_add_(0, cells_idx, (edge_c_pos0 - edge_c_neg0))
            gain1.index_add_(0, cells_idx, (edge_c_pos1 - edge_c_neg1))
            gains = torch.where(assign_b == 0, gain0, gain1)
            return gains

        for _pass in range(max_passes):
            moved = torch.zeros(cell_cnt, B, dtype=torch.bool, device=device_local)
            iters = 0
            while iters < max_iters:
                gains = compute_gains_batched(assign_batch)
                gains_masked = gains.masked_fill(moved, float('-inf'))
                best_gain, best_idx = torch.max(gains_masked, dim=0)  # [B]
                try_mask = best_gain > 0
                if not try_mask.any():
                    break

                cols = torch.arange(B, device=device_local)
                cur_part = assign_batch[best_idx, cols]

                # Balance check per head
                new_p0 = torch.where(cur_part == 0, part0_sizes - 1, part0_sizes + 1)
                new_p1 = cell_cnt - new_p0
                balance_ok = (new_p0 >= th_l) & (new_p0 <= th_u) & (new_p1 >= th_l) & (new_p1 <= th_u)
                cand_mask = try_mask & balance_ok
                if not cand_mask.any():
                    # mark tried as moved and continue
                    moved[best_idx[try_mask], cols[try_mask]] = True
                    iters += 1
                    continue

                # Tentatively flip all candidate heads in a copy and evaluate in one shot
                tentative = assign_batch.clone()
                flip_cols = cols[cand_mask]
                flip_rows = best_idx[cand_mask]
                tentative[flip_rows, flip_cols] = 1 - cur_part[cand_mask]

                with torch.no_grad():
                    new_scores = evaluation(g, tentative).to(device_local).float()

                accept_mask = cand_mask & (new_scores < baseline_cut)
                if accept_mask.any():
                    a_cols = cols[accept_mask]
                    a_rows = best_idx[accept_mask]
                    assign_batch[a_rows, a_cols] = 1 - assign_batch[a_rows, a_cols]
                    # update baselines and sizes for accepted
                    improved_any[accept_mask] = True
                    delta = torch.where(cur_part[accept_mask] == 0, -1.0, 1.0)
                    part0_sizes[accept_mask] = part0_sizes[accept_mask] + delta
                    part1_sizes[accept_mask] = cell_cnt - part0_sizes[accept_mask]
                    baseline_cut[accept_mask] = new_scores[accept_mask]
                    moved[a_rows, a_cols] = True
                else:
                    # None accepted; mark tried as moved to avoid reselecting
                    moved[best_idx[cand_mask], cols[cand_mask]] = True

                iters += 1

        return assign_batch, improved_any

    # construct embedding spaces
    embed_list = []
    # Compute spectral embedding from bipartite graph
    k = 48
    eigvals, eigvecs_cells_torch = bipartite_spectral_embeddings_from_dgl(g, etype=('cell','connect','net'), k=k, which='SA', device=device)
    print("Bipartite graph eigvals:", eigvals)
    mask = eigvals > 1e-6
    eigvals = eigvals[mask]
    eigvecs_cells_torch = eigvecs_cells_torch[:, mask]
    if drivers_path:
        _ordim = int(os.environ.get("HYSP_ORDIM", "8"))
        if os.environ.get("HYSP_SPEC_ONLY") == "1":
            # Ablation: same J / affine / drivers, but X is spectral only (no U/L).
            X = eigvecs_cells_torch[:, :_ordim]
            print(f"spectral-only X (no order): {tuple(X.shape)}")
        else:
            # dim spectral + hard U/L envelopes => 3*dim.
            asn_on = os.environ.get("HYSP_ASN", "0") == "1"
            X = order_embedding_from_spectral(
                eigvecs_cells_torch, load_driver_edges(drivers_path), dim=_ordim,
                standardize=not asn_on,
            )
            print(f"order embedding X: {tuple(X.shape)} standardize={not asn_on}")
        role_path = os.environ.get("HYSP_ROLE_NPY", "")
        id_path = os.path.join(design_root, "global_ids.npy")
        if role_path and os.path.exists(id_path):
            role = np.load(role_path)
            ids = np.load(id_path)
            if ids.shape[0] != X.shape[0]:
                raise ValueError(f"role ids {ids.shape[0]} != cells {X.shape[0]}")
            if int(ids.max()) >= role.shape[0]:
                raise ValueError("role id out of range")
            R = torch.from_numpy(np.asarray(role[ids], dtype=np.float32)).to(device)
            X = torch.cat([X, R], dim=1)
            print(f"appended global role: {tuple(R.shape)} -> X {tuple(X.shape)}")
        if os.environ.get("HYSP_ASN", "0") == "1":
            raw = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)], dim=1)
            raw_nrm = torch.linalg.vector_norm(raw, dim=1)
            X, _div = augmented_spherical(X)
            hat_nrm = torch.linalg.vector_norm(X, dim=1)
            print(
                f"ASN rows: n={X.shape[0]} D={X.shape[1]} "
                f"raw ||[x,1]|| min/med/max="
                f"{float(raw_nrm.min()):.3g}/{float(raw_nrm.median()):.3g}/{float(raw_nrm.max()):.3g} "
                f"after min/max={float(hat_nrm.min()):.6f}/{float(hat_nrm.max()):.6f}"
            )
            del raw, raw_nrm, hat_nrm
        embed_list += [X]
    else:
        if os.environ.get("HYSP_BASE8") == "1":
            embed_list += [eigvecs_cells_torch[:, :8]]
        else:
            embed_list += [eigvecs_cells_torch[:, :4], eigvecs_cells_torch[:, :8], eigvecs_cells_torch[:, :16], eigvecs_cells_torch[:, :24], eigvecs_cells_torch[:, :36]]

    best_solution, best_score = CMA_ES_iterations(g, embed_list)
    print("Best score after CMA-ES on all embedding spaces: ", best_score.min())

    scores_sorted, indices = torch.sort(best_score)
    best_solution = best_solution[:, indices]
    best_score = scores_sorted

    # FM/KL refinement on the best discrete solutions.
    total_edge_degree = int(g.num_edges(etype='connect'))
    topK = 32
    if total_edge_degree >= 100_000_000:
        topK = 2
    elif total_edge_degree >= 50_000_000:
        topK = 8

    if K != 2:
        print(f"FM/KL skipped for K={K} (binary-only refine)")
    else:
        print(f"FM/KL topK: {topK} (total_edge_degree={total_edge_degree})")
        best_assign = best_solution[:,:topK].to(device)
        try:
            refined_assign, did_improve = fm_kl_refine_batch(g, best_assign, th_l, th_u, max_passes=10)
        except torch.cuda.OutOfMemoryError as oom:
            print(f"FM/KL refinement skipped due to CUDA OOM: {oom}")
            torch.cuda.empty_cache()
            refined_assign = best_assign
            did_improve = torch.zeros(topK, dtype=torch.bool, device=device)
        if did_improve.sum() > 0:
            print("FM/KL refinement improved the solution. Re-evaluating...")
            best_solution[:,:topK] = refined_assign.to(best_solution.device)
            best_score[:topK] = evaluation(g, best_solution[:,:topK])
            print(f"Refined final score: {best_score.min(), best_score[0]}")

            scores_sorted, indices = torch.sort(best_score)
            best_solution = best_solution[:, indices]

    torch.save(best_solution[:,0].to("cpu"), config["solution_file"])
    torch.save(best_score.min().detach().cpu(), config["score_file"])
    return best_score.min().item()

def main():
    parser = argparse.ArgumentParser(description="HySpecPro")
    parser.add_argument("--design_root", type=str, default="./benchmark/Titan23_benchmark/", help="Root path to the hgr files")
    parser.add_argument("--design", type=str, default="sparcT1_core", help="Design name")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--tag", type=str, default="v1", help="Tag to differentiate different runs")
    parser.add_argument("--result_root", type=str, default="./results/", help="Root path to the results")
    parser.add_argument("--N_CMA_ITE", type=int, default=5, help="Number of CMA-ES iterations")
    parser.add_argument("--KWAY", type=int, default=2, help="Number of partitions")
    parser.add_argument("--UB", type=float, default=0.02, help="Upper bound for the partition size")
    parser.add_argument("--drivers", type=str, default="", help="Driver-to-sink dot or JSON. Builds the 24-d order embedding.")
    parser.add_argument("--lambda_f", type=float, default=1.0, help="Weight of F_net in J = C + lambda_f * F_net")
    args = parser.parse_args()

    best_score = run_partitioner(
        args.design_root, args.design, args.device, args.tag, args.result_root,
        args.N_CMA_ITE, args.KWAY, args.UB, args.drivers or None, args.lambda_f,
    )
    print(f"Final best score: {best_score}")

if __name__ == "__main__":
    main()