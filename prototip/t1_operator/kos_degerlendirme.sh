#!/usr/bin/env bash
# T1 değerlendirme sırası: Evre A (paralel, doğruluk/sınır/geri dönüş), k seçimi (yalnız
# doğrulama), Evre B (sıralı, süre), özet. Ağır koşu: nice -n 10.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/SPINE-calisma/env/bin/python
D=~/SPINE-calisma/veri/t1
date +%H:%M:%S > $D/degerlendirme_baslangic.txt
for s in dogrulama test_id test_ood; do
  nice -n 10 $PY degerlendir.py A $s 6
done
K=$($PY -c "
import json, analiz
print(analiz.pick_k(json.load(open('$D/sonuc_A_dogrulama.json')))[0])")
echo "seçilen k = $K (doğrulama kuralı)"
nice -n 10 $PY degerlendir.py B test_id 15 $K > $D/sonuc_B_test_id.log
nice -n 10 $PY degerlendir.py B test_ood 8 $K > $D/sonuc_B_test_ood.log
$PY analiz.py > $D/ozet.log
date +%H:%M:%S > $D/degerlendirme_bitis.txt
echo bitti
