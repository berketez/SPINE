import sys, time, numpy as np, scipy.sparse as sp, pyamg
sys.path.insert(0, '/Users/apple/Desktop/dosyalar/SPINE/prototip/t1_operator')
import ortak as O
p = np.array([1.0, 0.10, 0.5, 0.5, 15.0])
model = O.make_model(p, 0.012); card = O.make_card(15.0)
fem = O.assemble(model, card)
print('dof', fem.K.shape[0], 'nv', fem.nv, 't_map', round(fem.t_map,3), 't_asm', round(fem.t_asm,3))
Kff = fem.K[fem.free][:, fem.free].tocsr(); fF = fem.f[fem.free]; B = O.rigid_modes(fem.doflocs[:, fem.free])
A = sp.bsr_matrix(Kff, blocksize=(2,2))
variants = {
 'energy_bgs': dict(symmetry="hermitian", strength=("symmetric", {"theta": 0.0}), smooth=("energy", {"krylov": "cg", "maxiter": 2, "degree": 1}), presmoother=("block_gauss_seidel", {"sweep": "symmetric"}), postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}), max_coarse=500),
 'jacobi_bgs': dict(symmetry="hermitian", strength=("symmetric", {"theta": 0.0}), smooth="jacobi", presmoother=("block_gauss_seidel", {"sweep": "symmetric"}), postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}), max_coarse=500),
 'jacobi_gs_default': dict(symmetry="hermitian", max_coarse=500),
 'jacobi_bgs_th02': dict(symmetry="hermitian", strength=("symmetric", {"theta": 0.02}), smooth="jacobi", presmoother=("block_gauss_seidel", {"sweep": "symmetric"}), postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}), max_coarse=500),
 'jacobi_bgs_th08': dict(symmetry="hermitian", strength=("symmetric", {"theta": 0.08}), smooth="jacobi", presmoother=("block_gauss_seidel", {"sweep": "symmetric"}), postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}), max_coarse=500),
}
for name, kw in variants.items():
    ts=[]
    for rep in range(2):
        t=time.perf_counter(); ml = pyamg.smoothed_aggregation_solver(A, B=B, **kw); t1=time.perf_counter()
        x, it, rr = O.pcg(Kff, fF, M=ml.aspreconditioner(cycle='V')); t2=time.perf_counter()
        ts.append((t1-t, t2-t1, it))
    print(name, [(round(a,3), round(b,3), c) for a,b,c in ts], 'levels', len(ml.levels), 'opcx', round(ml.operator_complexity(),2))
for permc in ("COLAMD","MMD_AT_PLUS_A","MMD_ATA"):
    t=time.perf_counter(); O.solve_lu(Kff, fF, permc); print('lu', permc, round(time.perf_counter()-t,3))
