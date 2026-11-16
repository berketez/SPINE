"""
Hakem çözücü köprüleri (MESH_PLANI.md §7.2, M0 çıkış ölçütü 3).

İki bağımsız çözücü, aynı imzayla:

    from spine_mesh.referees import calculix, skfem
    res_c = calculix.solve(model, card)   # CalculiX 2.23 (dış süreç, .inp → .dat)
    res_s = skfem.solve(model, card)      # scikit-fem 12.0.2 (bellek içi)

İkisi de `spine_mesh.model.SolveResult` döndürür; karşılaştırma
`spine_mesh.model.relative_difference(res_c, res_s)` ile yapılır.

Bağımsızlık kuralı: iki köprü yük ve sınır koşulunu KENDİ mekanizmasıyla
uygular; ortak modül (`_common`) yalnız kart denetimi yapar. Ayrıntı ve
bilinen sınırlar her köprünün kendi açıklamasındadır.

Alt modüller açıkça içe aktarılır (scikit-fem yalnız ~/SPINE-calisma/env
ortamında kurulu; paketi içe aktarmak onu yüklemez).
"""
