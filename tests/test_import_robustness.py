"""
Import dayanıklılığı: opsiyonel bağımlılıklar `import spine`'ı düşürmemeli.

Bug geçmişi:
  * Denetim 2026-10-27 (M1): meshio kurulu değilken `import spine`
    NameError ile çöküyordu. spine_geometry'deki `meshio.Mesh` tip
    açıklaması sınıf tanımlanırken değerlendiriliyordu, spine.py ise yalnız
    ImportError yakalıyordu. Bu makinede meshio kurulu olduğu için diğer
    testler hatayı göremiyordu; burada meshio alt süreçte gizlenir.
  * Denetim 2026-07-11 (bulgu 6): spine ↔ spine_deformation döngüsel
    importu DEFORMATION_AVAILABLE'ı her import sırasında False yapıyordu.

Her senaryo ayrı alt süreçte koşar: modül önbelleği testler arasında
taşınmasın.
"""

import os
import subprocess
import sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _kos(kod: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", kod], cwd=KOK,
                          capture_output=True, text=True, timeout=180)


def test_meshio_yokken_import_spine_cokmez():
    r = _kos("import sys; sys.modules['meshio'] = None\n"
             "import spine\n"
             "print('GEO', spine.GEOMETRY_AVAILABLE)")
    assert r.returncode == 0, r.stderr[-2000:]
    # Geometri modülü meshio'suz da yüklenir; meshio isteyen çağrılar o an hata verir.
    assert "GEO True" in r.stdout, r.stdout


def test_deformasyon_bayragi_import_sirasindan_bagimsiz():
    for kod in ("import spine\n"
                "print('DEF', spine.DEFORMATION_AVAILABLE)",
                "import spine_deformation\nimport spine\n"
                "print('DEF', spine.DEFORMATION_AVAILABLE)"):
        r = _kos(kod)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "DEF True" in r.stdout, (kod, r.stdout)


def test_deformasyon_modulu_spine_sonrasi_kullanilabilir():
    r = _kos("import spine\n"
             "from spine_deformation import ComplexGeometrySolver\n"
             "print('OK')")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OK" in r.stdout
