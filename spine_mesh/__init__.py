"""
spine_mesh — SPINE'ın keyfi geometri / mesh katmanı (MESH_PLANI.md, aşama M0).

Alt modüller açıkça içe aktarılır:
    from spine_mesh.model import MeshModel, check_card_schema, SolveResult
Ortak arayüz `model.py`'dedir; değişikliği ana oturum yapar.

Bu paket ayrı ortamda çalışır: ~/SPINE-calisma/env (gmsh, meshio,
scikit-fem, torch-fem, pyamg, CalculiX 2.23). `spine.py` ve `materials.py`'ye
bağımlı değildir.
"""
