"""
İki yüzey gerilme zarfı (denetim 2026-10-27, Ç4 / A3).

Hata: örnek 1-2 yüzey gerilmesini yalnız z = +h/2'de hesaplıyordu. Bası
membranı varken eğilme o yüzeyde çekme verip basıyı hafifletiyor; kritik
yüzey −h/2 hiç değerlendirilmiyordu. Örnek 2, ΔT = 36 K: +h/2'de 91,21 MPa
→ SF_akma 3,783 (raporlanan), −h/2'de 96,61 MPa → 3,571 (%5,6 güvensiz).

Kütüphane tarafı: StressNeuron.plate_surface_stress_envelope iki yüzeyi
birlikte hesaplar ve noktasal en büyük von Mises'i verir. Kirchhoff'ta
σ(z) = σ_membran + z·C·κ doğrusal olduğundan σ_vm(z)² z'de dışbükey bir
ikinci derece polinomdur; kalınlık boyunca en büyük değer yüzeylerden
birindedir. Bağımsız referans: Hooke formülü elle, z ∈ [−h/2, h/2]
aralığında 2001 noktalı tarama (yüzeyler dahil).

Tolerans 1e-6: StressNeuron'un öğrenilebilir E/ν çarpanları float32
Parameter olduğundan katsayılar float64 girdide de float32 yuvarlamasıyla
gelir (ayrı bilinen konu, denetim M12 sınıfı).
"""

import pytest
import torch

from spine import MaterialProperties, StressNeuron

E, NU, H = 70e9, 0.33, 2e-3
MAT = MaterialProperties(E=E, nu=NU, h=H)
RTOL = 1e-6


def _alanlar():
    g = torch.Generator().manual_seed(7)
    kxx = torch.randn(9, 11, generator=g, dtype=torch.float64) * 0.5
    kyy = torch.randn(9, 11, generator=g, dtype=torch.float64) * 0.5
    kxy = torch.randn(9, 11, generator=g, dtype=torch.float64) * 0.3
    return kxx, kyy, kxy


def _vm_el(kxx, kyy, kxy, z, mxx, myy):
    C = E / (1 - NU**2)
    G = E / (2 * (1 + NU))
    sxx = C * (z * kxx + NU * z * kyy) + mxx
    syy = C * (z * kyy + NU * z * kxx) + myy
    sxy = G * 2 * z * kxy
    return torch.sqrt(sxx**2 - sxx * syy + syy**2 + 3 * sxy**2)


@pytest.mark.parametrize("mxx,myy", [(0.0, 0.0), (-40e6, 0.0), (-25e6, -60e6), (30e6, -10e6)])
def test_zarf_kalinlik_taramasinin_maksimumu(mxx, myy):
    kxx, kyy, kxy = _alanlar()
    stress = StressNeuron(MAT)
    zarf = stress.plate_surface_stress_envelope(kxx, kyy, kxy, h=H,
                                                membrane_xx=mxx, membrane_yy=myy)
    zs = torch.linspace(-H / 2, H / 2, 2001, dtype=torch.float64)
    ref = torch.stack([_vm_el(kxx, kyy, kxy, z, mxx, myy) for z in zs]).max(dim=0).values
    assert torch.allclose(zarf["sigma_vm"], ref, rtol=RTOL, atol=0)
    ust = _vm_el(kxx, kyy, kxy, H / 2, mxx, myy)
    alt = _vm_el(kxx, kyy, kxy, -H / 2, mxx, myy)
    assert torch.allclose(zarf["top"]["sigma_vm"], ust, rtol=RTOL, atol=0)
    assert torch.allclose(zarf["bottom"]["sigma_vm"], alt, rtol=RTOL, atol=0)
    belirgin = (alt - ust).abs() > 1e-5 * torch.maximum(alt, ust)
    beklenen = torch.where(alt > ust, -1, 1).to(zarf["face"].dtype)
    assert torch.equal(zarf["face"][belirgin], beklenen[belirgin])


def test_basi_altinda_ust_yuzey_kritik_degeri_kacirir():
    """Örnek 2'nin mekanizması: bası membranı + pozitif eğrilik → üst yüzeyde
    eğilme çekmesi basıyı hafifletir, kritik yüzey alttır."""
    kxx = torch.full((3, 3), 0.02, dtype=torch.float64)
    sifir = torch.zeros_like(kxx)
    stress = StressNeuron(MAT)
    zarf = stress.plate_surface_stress_envelope(kxx, kxx, sifir, h=H, membrane_xx=-50e6,
                                                membrane_yy=-50e6)
    ust = _vm_el(kxx, kxx, sifir, H / 2, -50e6, -50e6)
    alt = _vm_el(kxx, kxx, sifir, -H / 2, -50e6, -50e6)
    assert (alt > ust).all()
    assert torch.allclose(zarf["sigma_vm"], alt, rtol=RTOL, atol=0)
    assert (zarf["face"] == -1).all()


def test_zarf_explain_iki_yuzeyi_yazar(capsys):
    kxx, kyy, kxy = _alanlar()
    StressNeuron(MAT).plate_surface_stress_envelope(kxx, kyy, kxy, h=H, membrane_xx=-40e6,
                                                    explain=True)
    cikti = capsys.readouterr().out
    assert "+h/2" in cikti and "−h/2" in cikti and "kritik" in cikti


def test_zarf_gradyan_akitir():
    kxx, kyy, kxy = _alanlar()
    kxx.requires_grad_(True)
    zarf = StressNeuron(MAT).plate_surface_stress_envelope(kxx, kyy, kxy, h=H, membrane_xx=-40e6)
    zarf["sigma_vm"].sum().backward()
    assert kxx.grad is not None and torch.isfinite(kxx.grad).all()
