"""
stiffness_scale tutarlılığı (denetim 2026-10-27, Ç11 / A12).

Hata: StaticNeuron.solve_navier'in stiffness_scale'i (ters problemde "E'yi s
katına çıkar" anlamında kullanılıyor) yalnız D'yi ölçekliyordu; Mindlin kayma
çarpanındaki G ve StressNeuron'un E'si taban değerde kalıyordu. Ölçek 1 → 2
olunca sabit yükte σ_vm 130,41 → 65,38 kPa düşüyordu; fizikte saf eğilme
gerilmesi E'den bağımsızdır.

Bağımsız referans: stiffness_scale = s ile çözüm, en baştan E' = s·E ile
kurulmuş modelin çözümüyle AYNI olmalı (ν, h sabit). Gerilmede de
E_scale = s, E' = s·E ile kurulmuş StressNeuron'la aynı olmalı; birlikte
kullanılınca saf eğilme gerilmesi s'den bağımsız çıkar.
"""

import pytest
import torch

from spine import MaterialProperties, StaticNeuron, StressNeuron

E, NU, H = 73.1e9, 0.33, 0.01
A, B, RES = 0.6, 0.3, 33


def _sn(E_val):
    return StaticNeuron(resolution=RES, Lx=A, Ly=B, material=MaterialProperties(E_val, NU, H),
                        n_modes=7, dtype=torch.float64)


@pytest.mark.parametrize("mindlin,pdelta,N", [(False, False, 0.0), (True, False, 0.0),
                                               (True, True, 2e5), (True, False, 2e5)])
@pytest.mark.parametrize("s", [0.5, 2.0])
def test_olcek_E_carpani_ile_ayni(mindlin, pdelta, N, s):
    olcekli = _sn(E).solve_navier(q=2780 * 9.81 * H, N_x=N, N_y=N, mindlin=mindlin,
                                  pdelta_mindlin=pdelta, n_modes=7,
                                  stiffness_scale=torch.tensor(s, dtype=torch.float64))
    dogrudan = _sn(s * E).solve_navier(q=2780 * 9.81 * H, N_x=N, N_y=N, mindlin=mindlin,
                                       pdelta_mindlin=pdelta, n_modes=7)
    for k in ("w", "kappa_xx", "kappa_xy"):
        fark = ((olcekli[k] - dogrudan[k]).abs().max() / dogrudan[k].abs().max()).item()
        assert fark < 1e-12, f"{k}: {fark:.3e}"


def test_gerilme_E_scale_ve_fiziksel_degismezlik():
    q = 2780 * 9.81 * H
    s = torch.tensor(2.0, dtype=torch.float64)
    st = StressNeuron(MaterialProperties(E, NU, H)).double()
    st2 = StressNeuron(MaterialProperties(2.0 * E, NU, H)).double()
    n1 = _sn(E).solve_navier(q=q, mindlin=True, n_modes=7)
    n2 = _sn(E).solve_navier(q=q, mindlin=True, n_modes=7, stiffness_scale=s)
    g1 = st.plate_surface_stress(n1["kappa_xx"], n1["kappa_yy"], n1["kappa_xy"], z=H / 2)
    g2 = st.plate_surface_stress(n2["kappa_xx"], n2["kappa_yy"], n2["kappa_xy"], z=H / 2, E_scale=s)
    g2_ref = st2.plate_surface_stress(n2["kappa_xx"], n2["kappa_yy"], n2["kappa_xy"], z=H / 2)
    assert torch.allclose(g2["sigma_vm"], g2_ref["sigma_vm"], rtol=1e-12, atol=0)
    # saf eğilme: gerilme E'den bağımsız
    assert torch.allclose(g2["sigma_vm"], g1["sigma_vm"], rtol=1e-6, atol=0)


def test_gerilme_E_scale_gradyan_akitir():
    s = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    st = StressNeuron(MaterialProperties(E, NU, H)).double()
    k = torch.full((4, 4), 1e-3, dtype=torch.float64)
    out = st.plate_surface_stress(k, k, 0 * k, z=H / 2, E_scale=s)
    out["sigma_vm"].sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad)
