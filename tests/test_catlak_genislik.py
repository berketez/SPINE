"""
CrackNeuron merkez çatlak: genişlik tanımı (denetim 2026-10-27, Ç6 / P6).

Hata: `width` docstring'de ve kenar çatlak polinomunda TAM numune genişliği
W; merkez çatlak ise √sec(πa/2W) kullanıyordu — bu Tada/Anderson'ın
YARI genişlik b ile yazdığı formdur (√sec(πa/2b)). Tam genişlik verilince
merkez çatlakta K_I düşük çıkıyordu: 2a/W = 0,5'te Y 1,040 (doğrusu ≈1,19,
%12–14 güvensiz). Fiziksel olarak en açık belirti: çatlak genişliğin %98'ini
keserken (2a = 0,98W) kod Y = 1,18 veriyordu; net kesit sıfıra giderken
K_I sonsuza gitmeli.

Bağımsız dayanaklar (formülü kendisiyle sınamadan):
  1. Net kesit limiti (fiziksel): 2a → W iken Y → ∞; 2a ≥ W tanımsız.
  2. Küçük çatlak limiti (Irwin, sonsuz plaka): a/W → 0 iken Y → 1.
  3. Feddersen sekant düzeltmesi, tam genişlikle: Y ≈ √sec(πa/W)
     (Feddersen 1966, ASTM STP 410; Broek, Elementary Engineering Fracture
     Mechanics). 2a/W ≤ 0,7'de birkaç binde birlik yaklaşım olarak bilinir;
     birincil metin bu oturumda okunamadı, tolerans %0,5 tutuldu (hata %12).
"""

import math
import warnings

import pytest

from spine import CrackNeuron, MaterialProperties

STEEL = MaterialProperties(E=200e9, nu=0.3, h=0.01)


def _Y_center(a, W):
    return CrackNeuron(STEEL, crack_length=a, width=W).geometry_factor_center(a / W)


def test_net_kesit_limitinde_Y_iraksar():
    """2a = 0,98W: kalan bağ %2 → Y büyük olmalı; eski kod 1,18 veriyordu."""
    W = 0.1
    assert _Y_center(0.49 * W, W) > 4.0
    # monoton artış ve ıraksama
    ys = [_Y_center(f * W, W) for f in (0.30, 0.40, 0.45, 0.49, 0.499)]
    assert all(b > a for a, b in zip(ys, ys[1:]))
    assert ys[-1] > 15.0


def test_catlak_panelden_uzunsa_hata():
    W = 0.1
    with pytest.raises(ValueError):
        _Y_center(0.5 * W, W)      # 2a = W
    with pytest.raises(ValueError):
        CrackNeuron(STEEL, crack_length=0.06, width=W).K_I(100e6, crack_type="center")


def test_kucuk_catlak_sonsuz_plaka_limiti():
    assert abs(_Y_center(1e-4, 0.1) - 1.0) < 1e-5


@pytest.mark.parametrize("iki_a_W", [0.2, 0.4, 0.5, 0.6, 0.7])
def test_feddersen_sekant_tam_genislikle(iki_a_W):
    W = 0.1
    a = iki_a_W * W / 2
    ref = math.sqrt(1 / math.cos(math.pi * a / W))
    Y = _Y_center(a, W)
    assert abs(Y / ref - 1) < 5e-3, f"2a/W={iki_a_W}: Y={Y:.4f}, sekant {ref:.4f}"


def test_merkez_Y_surekli():
    """Eski kod 0,7'de iki formül arasında sıçrıyordu; tek formül sürekli."""
    W = 0.1
    for iki_a_W in (0.35, 0.7, 0.9):
        a = iki_a_W * W / 2
        sol, sag = _Y_center(a * (1 - 1e-9), W), _Y_center(a * (1 + 1e-9), W)
        assert abs(sag - sol) / sol < 1e-6


def test_kenar_catlak_gecerlilik_disinda_uyarir():
    """Kenar çatlak polinomu (Tada, tek kenar çentikli çekme) a/W ≤ 0,6'da
    geçerlidir; ötesinde sessiz sayı yerine uyarı."""
    cn = CrackNeuron(STEEL, crack_length=0.07, width=0.1)
    with pytest.warns(UserWarning, match="0,6"):
        cn.K_I(100e6, crack_type="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CrackNeuron(STEEL, crack_length=0.05, width=0.1).K_I(100e6, crack_type="edge")
