# Stripple Me This

Program stippling yang mengubah gambar apa pun menjadi susunan titik-titik kecil, memakai algoritma **Weighted Linde-Buzo-Gray (WLBG)** dari paper Deussen, Spicker & Zhang, *Weighted Linde-Buzo-Gray Stippling* (ACM TOG / SIGGRAPH Asia 2017).

Bagian komputasi terberatnya diparalelkan dengan lima cara berbeda supaya bisa dibandingkan:

| Backend | Teknik | Berkas |
|---|---|---|
| `serial` | Satu thread, dikompilasi Numba ke kode native | `src/stippling/assign_serial.py` |
| `cpu` | Multi-core, Numba `prange` (gaya OpenMP) | `src/stippling/assign_cpu.py` |
| `gpu` | Kernel CUDA tulisan tangan lewat CuPy `RawKernel` | `src/stippling/assign_gpu.py` |
| `simd` | C++ dengan intrinsik AVX2 (4 lajur double sekaligus) | `src/stippling/simd/avx2_assign.cpp` |
| `scalar_cpp` | Sumber, compiler, dan flag sama persis dengan `simd`, tapi ditulis skalar biasa. Ini pembanding jujur untuk bonus SIMD | `src/stippling/simd/avx2_assign.cpp` |

Kelima backend menghitung matematika yang **persis sama**, jadi waktunya bisa dibandingkan langsung. Yang berbeda hanya cara pekerjaan itu disebar ke perangkat keras.

## Batas pemakaian library

Ketentuannya: library pihak ketiga hanya boleh untuk image I/O, seluruh proses komputasi harus dari nol. Berikut pembagian yang dipakai program ini.

**Library hanya menyentuh berkas, tidak pernah menghitung:**

| Dipakai | Untuk apa | Kenapa ini I/O |
|---|---|---|
| `Image.open` / `img.load` | Membaca dan men-decode PNG atau JPEG jadi array piksel mentah | Membongkar format berkas |
| `Image.fromarray(...).save` | Menulis buffer piksel yang sudah jadi ke PNG | Menulis format berkas |
| `frames[0].save(..., save_all=True)` | Merangkai frame yang sudah jadi ke GIF | Encoding format berkas |

**Seluruh komputasi ditulis sendiri:**

| Langkah | Berkas | Catatan |
|---|---|---|
| Konversi grayscale | `resample.py` | Luma BT.601 dihitung manual, bukan `img.convert("L")` |
| Penskalaan gambar | `resample.py` | Resampling rata-rata area buatan sendiri, bukan `Image.resize` |
| Pembangkit acak | `rng.py` | SplitMix64 ditulis sendiri, bukan `np.random` |
| Sampling berbobot densitas | `rng.py` | Prefix sum dan binary search sendiri, bukan `cumsum` dan `searchsorted` |
| Penugasan piksel ke titik terdekat | `assign_*.py` | Inti algoritma, lima varian paralel |
| Reduksi statistik per sel | `reduce.py`, kernel CUDA di `assign_gpu.py` | Menggantikan `np.bincount` |
| Keputusan split, merge, histeresis | `lbg.py` | Inti WLBG |
| Rasterisasi titik dengan anti-aliasing | `raster.py` | Menggantikan `ImageDraw.ellipse` |
| Fold array (jumlah, maksimum, argmax, pencacahan) | `ops.py` | Menggantikan `.sum()`, `.max()`, `np.argmax` |

numpy tetap dipakai, tapi perannya dibatasi jadi **wadah array, penentuan tipe, dan aritmetika elemen per elemen** (penjumlahan, perkalian, `sqrt`, `clip`, penggabungan array). Setiap kali sebuah langkah berupa algoritma sungguhan, yaitu reduksi berdasarkan kunci, pengurutan, pencarian, resampling, rasterisasi, atau bahkan sekadar melipat array jadi satu angka, langkah itu ditulis tangan di modul-modul di atas. Numba dan CuPy dipakai sebagai kompiler dan runtime untuk kernel buatan sendiri, bukan sebagai penyedia algoritma jadi.

Satu-satunya pemanggilan `max()` yang tersisa di kode adalah builtin Python pada **dua skalar**, misalnya `max(1, target_points)` dan `max(w, h)`. Itu setara dengan `if a > b`, bukan reduksi array.

### Cara memverifikasi klaim ini

Audit AST ini memindai seluruh modul komputasi dan melaporkan setiap pemanggilan algoritma library maupun fold array yang tersisa. Hasilnya nol untuk keduanya:

```bash
python - <<'EOF'
import ast, os
# Algoritma library yang tidak boleh dipakai, plus fold array.
FORBIDDEN = {'bincount','cumsum','searchsorted','sort','argsort','histogram',
             'convolve','fft','dot','matmul','einsum','interp','unique','random',
             'default_rng','mean','std','median','linalg','resize','convert','ellipse'}
FOLDS = {'sum','max','min','argmax','argmin','any','all','count_nonzero'}

hits = []
for fn in sorted(os.listdir('src/stippling')):
    if not fn.endswith('.py'):
        continue
    tree = ast.parse(open(f'src/stippling/{fn}', encoding='utf-8').read())
    for node in ast.walk(tree):
        # Hanya pemanggilan bergaya `np.foo(...)` atau `array.foo()` yang dihitung.
        # `max(a, b)` builtin pada dua skalar bukan reduksi array, jadi dilewati.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            if name in FORBIDDEN or name in FOLDS:
                hits.append(f'{fn}:{node.lineno} {name}()')

print('\n'.join(hits) if hits else 'bersih: tidak ada algoritma library maupun fold array')
EOF
```

## Contoh hasil

Foto asli, target 12000 titik, ukuran titik adaptif, backend GPU. Berhenti sendiri di iterasi 44 karena sudah konvergen, total 5.3 detik:

![hasil foto](output/know_lbg.png)

```bash
python main.py --input samples/know.jpg --points 12000 --iterations 45 \
  --epsilon 0.3 --output output/know_lbg.png --backend gpu \
  --max-dim 500 --adaptive-point-size
```

Contoh kedua memakai bola bergradasi cahaya (gambar sintetis, lihat bagian "Gambar contoh"), target 4500 titik, 40 iterasi, backend GPU:

| Masukan | WLBG (ukuran titik tetap) | WLBG (ukuran titik adaptif) |
|---|---|---|
| ![masukan](samples/sphere_face.png) | ![keluaran](output/final_stipple.png) | ![adaptif](output/final_adaptive.png) |

Animasi konvergensinya (satu frame per iterasi) ada di `output/final_animation.gif`.

```bash
python main.py --input samples/sphere_face.png --points 4500 --iterations 40 \
  --epsilon 0.3 --output output/final_stipple.png --backend gpu \
  --animate output/final_animation.gif --max-dim 350
```

## Cara kerja algoritmanya

### Peta densitas

Gambar diubah ke grayscale lalu dibalik (`1 - kecerahan`), sehingga piksel gelap punya densitas tinggi. Densitas inilah yang berperan sebagai "tinta" yang harus diwakili oleh titik-titik.

### Inti WLBG

Bedanya dengan relaksasi Lloyd biasa: **jumlah titik tidak ditetapkan di awal**. Setiap iterasi memeriksa total massa tinta di dalam tiap sel Voronoi, lalu mengambil salah satu dari tiga keputusan:

1. **Split**, kalau sel membawa tinta lebih banyak daripada yang sanggup diwakili satu titik. Titik dipecah jadi dua.
2. **Merge (hapus)**, kalau sel membawa tinta terlalu sedikit sampai tidak pantas diberi titik.
3. **Pertahankan**, lalu geser titik ke centroid berbobot sel itu. Ini persis langkah Lloyd.

Ambang batasnya dihitung dari luas ideal satu titik, yaitu `pointArea = pi * (diameter / 2)^2`:

```
T_atas  = (1 + histeresis / 2) * pointArea
T_bawah = (1 - histeresis / 2) * pointArea
```

Nilai histeresis **melebar** setiap iterasi (`histeresis_awal + iterasi * delta`). Efeknya, pita "aman" makin lebar sehingga aktivitas split/merge mereda dengan sendirinya dan jumlah titik mengendap, tidak berosilasi selamanya.

### Arah pemecahan titik

Saat sebuah sel dipecah, dua titik anak diletakkan di sepanjang **sumbu utama** sel, dihitung dari momen kedua berbobot sel tersebut:

```
angle = 0.5 * arctan2(2 * v_xy, v_xx - v_yy)
offset = 0.5 * sqrt(luas_sel / pi)
```

Paper aslinya memakai arah acak. Saya sengaja memilih sumbu utama yang deterministik, alasannya ada di bagian jurnal.

### Menghormati parameter "jumlah titik"

Soal mewajibkan parameter jumlah titik, padahal WLBG justru menentukan jumlahnya sendiri. Kompromi yang saya pakai: `--points` diperlakukan sebagai **target**, lalu diameter titik diturunkan secara analitik supaya algoritma memang konvergen di sekitar angka itu.

Karena saat konvergen tiap sel kira-kira membawa satu porsi tinta, daerah dengan intensitas lokal `p` menyumbang sekitar `p / pointArea(p)` titik. Dijumlahkan ke seluruh piksel:

```
N = (4 / (pi * s^2)) * SUM [ p_i / (rmin + (rmax - rmin) * p_i)^2 ]
```

Rumus itu bisa dibalik jadi bentuk tertutup untuk diameter dasar `s`. Untuk titik berukuran tetap (`rmin = rmax = 1`) rumusnya menyederhana jadi `s = 2 * sqrt(total_massa / (pi * N))`.

Akurasi kalibrasi ini diukur langsung:

| Target | Ukuran tetap | Ukuran adaptif |
|---:|---:|---:|
| 1500 | 1576 (+5.1%) | 1750 (+16.7%) |
| 4500 | 4606 (+2.4%) | 4881 (+8.5%) |
| 9000 | 9113 (+1.3%) | 9592 (+6.6%) |

### Kenapa nearest-neighbor brute force

Langkah termahalnya adalah menandai **setiap piksel** dengan indeks titik terdekat, biayanya `O(W*H*N)`. Memakai KD-tree memang menurunkannya jadi `O(W*H*log N)`, tapi itu justru menghapus hampir semua pekerjaan yang bisa diparalelkan. Karena inti tugas ini adalah paralelisasi, pemindaian brute force dipertahankan dengan sengaja. Bagian inilah satu-satunya yang berbeda antar kelima backend.

## Strategi paralelisasi

Keempat kernel native menjalankan perulangan yang identik:

```
untuk setiap piksel (x, y):
    best = argmin_i  (px[i]-x)^2 + (py[i]-y)^2
    labels[y][x] = best
```

- **serial**: perulangan bersarang biasa, dikompilasi Numba (`@njit`) ke kode native, satu thread. Ini garis dasarnya.
- **cpu**: kode sama, tapi perulangan baris memakai `prange` dengan `parallel=True`. Tiap baris hanya membaca array titik dan menulis ke barisnya sendiri, jadi tidak ada race dan tidak perlu penguncian.
- **gpu**: kernel CUDA C (dikompilasi saat runtime oleh CuPy lewat NVRTC) menjalankan satu thread per piksel. Dengan `W*H` thread sekaligus, strukturnya sama embarrassingly parallel, hanya skalanya jauh lebih besar.
- **simd**: C++ dengan intrinsik AVX2. Satu thread memproses 4 piksel sekaligus lewat register `__m256d` 256 bit. Tetap satu thread, supaya bonus ini benar-benar mengukur efek vektorisasi, terpisah dari efek multi-core yang sudah diukur backend `cpu`.
- **scalar_cpp**: berkas C++ yang sama, flag yang sama (`-O3 -mavx2 -mfma`), tapi ditulis sebagai perulangan skalar biasa. Flagnya sengaja dibiarkan identik (bukan dimatikan dengan `-fno-tree-vectorize`), jadi yang diukur adalah "intrinsik tulisan tangan versus apa pun yang sanggup dilakukan compiler sendiri".

Yang penting: migrasi dari Lloyd ke WLBG **tidak mengubah satu baris pun** di kelima kernel itu. Langkah penugasan piksel tetap sama, jadi seluruh kerja paralelisasi terpakai utuh.

## Cara build dan menjalankan

### Kebutuhan

- Python 3.10 ke atas, lalu `pip install -r requirements.txt`.
- Compiler C++ dengan dukungan AVX2 di `PATH` untuk bonus SIMD. Diuji dengan `g++` dari MSYS2 / MinGW-w64 di Windows. DLL-nya dikompilasi otomatis saat backend `simd` pertama kali dipakai, lihat `src/stippling/simd/build.py`.
- GPU NVIDIA beserta drivernya untuk backend `gpu`. **Tidak perlu memasang CUDA Toolkit**, alasannya ada di jurnal.

```bash
pip install -r requirements.txt
```

Backend `gpu` dan `simd` sifatnya opsional. Kalau mesin tidak punya GPU atau compiler, backend lain tetap jalan normal.

### Menjalankan satu kali (5 parameter wajib)

```bash
python main.py --input samples/sphere_face.png --points 4500 --iterations 40 \
  --epsilon 0.3 --output output/hasil.png
```

Parameter wajib: `--input`, `--points`, `--iterations`, `--epsilon`, `--output`.

Parameter penting lainnya:

| Opsi | Fungsi |
|---|---|
| `--algorithm {lbg,lloyd}` | `lbg` (default) atau Lloyd berjumlah tetap untuk pembanding |
| `--backend {serial,cpu,gpu,simd,scalar_cpp}` | Backend langkah penugasan, default `cpu` |
| `--adaptive-point-size` | Ukuran titik ikut densitas lokal (mode adaptif di paper) |
| `--initial-points` | Jumlah titik awal sebelum pemecahan dimulai, default otomatis `target/16` |
| `--hysteresis`, `--hysteresis-delta` | Lebar pita aman dan laju pelebarannya |
| `--animate BERKAS.gif` | Bonus animasi, simpan GIF evolusi titik |
| `--max-dim`, `--dot-radius`, `--seed` | Ukuran maksimum gambar, jari-jari titik, seed acak |

### Mode benchmark

```bash
python main.py --input samples/sphere_face.png --points 6000 --iterations 20 \
  --epsilon 0.1 --output output/hasil.png --benchmark \
  --benchmark-backends serial scalar_cpp simd cpu gpu --repeats 2
```

Setiap backend dijalankan dengan jumlah iterasi **tetap**, epsilon dinonaktifkan secara internal supaya semuanya mengerjakan beban identik. Sebelum pengukuran ada satu pemanggilan pemanasan, supaya biaya sekali jalan (kompilasi JIT Numba, pemuatan DLL, kompilasi kernel CUDA) tidak ikut terhitung.

### TUI interaktif (bonus)

```bash
python main.py --tui
```

Menanyakan seluruh parameter lewat `rich`, menampilkan progress bar beserta jumlah titik dan aktivitas split/merge tiap iterasi, dan bisa juga menjalankan perbandingan benchmark secara interaktif.

## Tabel benchmark

Mesin uji: CPU 16 core logis, NVIDIA GeForce RTX 4060 Laptop (8 GB), Windows, g++ 14.2 dari MSYS2.

Metodologi: iterasi dipatok tetap dengan epsilon dinonaktifkan, ada pemanasan untuk semua backend sebelum stopwatch jalan, pengukuran dilakukan **bergantian antar backend** (round robin) lalu diambil waktu terbaik. Alasan detail pemilihan cara ini ada di jurnal.

Uji sanitasi yang dipakai untuk memvalidasi setiap tabel: `scalar_cpp` menjalankan algoritma yang identik dengan `serial`, jadi rasionya **wajib** mendekati 1.00x. Kalau meleset jauh, berarti pengukurannya yang bermasalah, bukan kodenya.

### Gambar 200x200 piksel, 1500 titik, 6 iterasi, 10 ulangan

| Backend | WLBG per iterasi (s) | Speedup | Lloyd per iterasi (s) | Speedup |
|---|---:|---:|---:|---:|
| serial | 0.021952 | 1.00x | 0.044507 | 1.00x |
| scalar_cpp | 0.022033 | 1.00x | 0.044548 | 1.00x |
| simd (AVX2) | 0.010779 | **2.04x** | 0.019625 | **2.27x** |
| cpu (prange) | 0.003193 | **6.87x** | 0.006333 | **7.03x** |
| gpu (CUDA) | 0.002490 | **8.82x** | 0.004391 | **10.14x** |

### Gambar 400x400 piksel, 6000 titik, 4 iterasi, 6 ulangan

| Backend | WLBG per iterasi (s) | Speedup | Lloyd per iterasi (s) | Speedup |
|---|---:|---:|---:|---:|
| serial | 0.167091 | 1.00x | 0.999045 | 1.00x |
| scalar_cpp | 0.164536 | 1.02x | 1.009204 | 0.99x |
| simd (AVX2) | 0.073200 | **2.28x** | 0.457980 | **2.18x** |
| cpu (prange) | 0.025175 | **6.64x** | 0.112852 | **8.85x** |
| gpu (CUDA) | 0.014609 | **11.44x** | 0.091659 | **10.90x** |

Catatan penting untuk membaca kolom WLBG dan Lloyd secara berdampingan: keduanya **tidak** setara dari sisi kualitas pada jumlah iterasi yang sama. WLBG memulai dari sedikit titik (target dibagi 16) lalu menumbuhkannya, jadi iterasi-iterasi awalnya memang jauh lebih murah karena `N` masih kecil. Kolom itu membandingkan ongkos per iterasi, bukan waktu untuk mencapai hasil yang sama bagusnya.

### Ukuran benchmark terpisah untuk kernel penugasan

Karena langkah penugasan adalah satu-satunya bagian yang berbeda antar backend, kernelnya juga diukur sendiri, terlepas dari sisa program (200x200, 1500 titik, terbaik dari 9, bergantian):

| Kernel | Waktu | Rasio |
|---|---:|---:|
| `assign_serial` | 43.68 ms | 1.00x |
| `assign_scalar_cpp` | 43.72 ms | 1.00x |
| `assign_simd` | 19.71 ms | **2.22x** |

Reduksi statistik selnya sendiri hanya memakan sekitar 0.18 ms, jadi memang bagian penugasan yang mendominasi, persis seperti yang diharapkan dari kompleksitas `O(W*H*N)` lawan `O(W*H)`.

### Bacaan dari angka-angka di atas

- `serial` dan `scalar_cpp` selisihnya di bawah 1 persen. Artinya keluaran JIT Numba dan kode native `g++ -O3` memang setara untuk perulangan numerik ketat semacam ini. Jadi percepatan di bawahnya benar-benar datang dari paralelisme, bukan sekadar dari pindah bahasa.
- AVX2 memberi sekitar 2.2x sampai 2.3x. Angka ini nyata tapi tidak sampai plafon teoretis 4x untuk 4 lajur double, karena bagian perbandingan dan pembaruan indeks argmin (`movemask` plus penulisan skalar) tidak ikut tervektorisasi. Hanya aritmetika jaraknya yang tervektorisasi.
- `cpu` dengan 16 core logis mencapai sekitar 6.6x sampai 8.9x, jauh di bawah 16x. Ini wajar, karena beban kerjanya terbatas bandwidth memori (semua thread menyapu array titik yang sama) dan hyperthread berbagi unit eksekusi.
- `gpu` paling kencang, dan pada WLBG rasionya **naik** seiring beban membesar (8.8x pada 200x200 menjadi 11.4x pada 400x400). Ini tanda khas GPU: ongkos tetap peluncuran kernel teramortisasi makin baik ketika jumlah thread dan beban per thread sama-sama bertambah.
- Percepatan GPU pada WLBG terlihat lebih kecil daripada pada Lloyd di ukuran kecil. Penyebabnya WLBG punya lebih banyak iterasi berjumlah titik sedikit, dan pada `N` kecil GPU-nya belum terpakai penuh sehingga ongkos peluncuran kernel relatif lebih terasa.

## Jurnal proses

### Memindahkan komputasi keluar dari library

Ketentuan "library hanya untuk image I/O" datang setelah program sudah jalan, jadi langkah pertamanya adalah audit: menandai setiap tempat yang diam-diam menyerahkan perhitungan ke library. Ada lima, dan tidak semuanya kelihatan seperti komputasi pada pandangan pertama.

**`np.bincount` ternyata adalah inti algoritmanya.** Ini yang paling gampang lolos dari perhatian, karena bentuknya cuma satu baris pemanggilan. Padahal reduce-by-key inilah separuh dari Lloyd dan WLBG: menjumlahkan massa, centroid, dan momen kedua per sel Voronoi. Sekarang ditulis sendiri di `reduce.py`.

Waktu menulis ulang, ada satu hal yang berubah lebih dari sekadar "ganti implementasi". Versi bincount memaksa **tujuh kali sapuan terpisah** ke seluruh gambar, satu untuk tiap akumulator. Versi buatan sendiri menyatukannya jadi **satu sapuan**: label dan densitas tiap piksel dibaca sekali, lalu ketujuh penjumlahan diperbarui selagi nilainya masih di register. Diukur pada 200x200 dengan 1500 sel, versi menyatu ini 0.376 ms sedangkan empat bincount saja sudah 0.479 ms dan tujuh bincount 0.814 ms. Jadi menulis sendiri justru **lebih cepat** dari library, bukan lebih lambat, karena kita bisa memilih pola akses memori yang library tidak punya kesempatan untuk pilih.

**Reduksi paralel harus dibuat deterministik dengan sengaja.** Penjumlahan floating point tidak asosiatif, jadi kalau versi multi-core menjumlahkan dalam urutan yang berbeda dari versi satu core, hasilnya beda di digit terakhir. Itu akan merusak alat verifikasi utama saya, yaitu perbandingan bit demi bit antar backend, dan lebih buruk lagi hasilnya jadi bergantung pada jumlah core mesin yang kebetulan dipakai.

Solusinya: gambar selalu dibagi ke **16 potongan baris tetap**, tidak peduli ada berapa thread, dan hasil parsial tiap potongan digabung dalam urutan yang selalu sama. Versi serial memakai struktur potongan yang persis sama. Hasilnya kedua versi bit-identical, dan tetap begitu di mesin dengan jumlah core berapa pun. Tiap potongan juga punya akumulator privat, jadi tidak perlu atomik ataupun penguncian.

**Di GPU, determinisme itu ternyata tidak bisa dipertahankan.** Kernel reduksi GPU memakai `atomicAdd`, dan urutan penambahan atomik antar thread tidak dijamin. Akibatnya hasil GPU beda tipis dari CPU, sekitar `1e-13` untuk Lloyd.

Yang menarik, pada WLBG selisih sekecil itu **teramplifikasi**. WLBG punya keputusan diskret: massa sel dibandingkan dengan ambang untuk memutuskan split atau merge. Sel yang massanya kebetulan duduk tepat di ambang bisa jatuh ke sisi berbeda hanya karena beda `1e-13`. Diuji di beberapa ukuran, hasilnya:

| Ukuran | Titik CPU | Titik GPU | Piksel berbeda |
|---|---:|---:|---:|
| 140x140, target 700 | 725 | 725 | 63 |
| 200x200, target 1500 | 1563 | 1563 | 232 |
| 250x250, target 2500 | 2586 | 2585 | 75 |
| 300x300, target 4000 | 4105 | 4104 | 112 |

Jadi mulai ukuran tertentu jumlah titiknya bisa meleset satu. Selisih pikselnya sendiri di bawah 0.4 persen dan semuanya berupa pergeseran anti-aliasing sub-piksel, tidak terlihat mata. Membuat reduksi GPU benar-benar deterministik butuh setiap slot akumulator ditulis oleh tepat satu thread dalam urutan tetap, dan itu memangkas paralelismenya sampai tinggal segelintir thread, yang justru menghilangkan alasan memakai GPU. Jadi jalur atomik dipertahankan, dan sifat ini dicatat apa adanya, bukan disembunyikan dengan melonggarkan toleransi perbandingan.

**Memindahkan reduksi ke GPU sekalian menghapus transfer terbesar.** Sebelumnya backend GPU menghitung label di GPU lalu menyalin seluruh array label kembali ke host untuk direduksi di CPU. Untuk gambar 400x400 itu 640 KB menyeberangi PCIe **setiap iterasi**. Setelah kernel reduksi ikut dipindah ke GPU, yang pulang tinggal tujuh array sepanjang jumlah titik, yang ukurannya ditentukan jumlah titik dan bukan jumlah piksel. Peta densitasnya juga di-cache di device supaya tidak diunggah ulang tiap iterasi.

**Rasterisasi titik dulu dikerjakan Pillow, dan cara lamanya boros.** `ImageDraw.ellipse` bukan I/O, itu menggambar. Versi lama juga menempuh jalan memutar untuk anti-aliasing: menggambar di kanvas 2x lebih besar lalu mengecilkannya, artinya mengalokasikan dan meresample gambar empat kali lebih besar.

Penggantinya di `raster.py` menghitung anti-aliasing secara analitik. Untuk tiap piksel, jarak ke pusat titik langsung memberi nilai liputan `clamp(radius + 0.5 - jarak, 0, 1)`, sehingga piksel di dalam lingkaran bernilai penuh, di luar nol, dan sebaris piksel di tepinya mendapat gradasi halus. Hasil tepinya sehalus cara lama, tapi yang disentuh hanya piksel yang memang ditutupi tiap titik. Titik yang bertumpuk digabung dengan `max`, bukan dijumlahkan, supaya tinta tidak menumpuk melewati hitam penuh di tempat dua titik bersinggungan.

**Resampling gambar: sengaja memilih rata-rata area, bukan meniru Lanczos.** Versi lama memakai `Image.resize` dengan filter Lanczos. Ketika menulis penggantinya, pilihan filter jadi keputusan sadar, dan Lanczos ternyata bukan pilihan yang tepat di sini. Lanczos punya lobe negatif sehingga bisa *overshoot*, dan pada peta densitas overshoot itu muncul sebagai pita terang atau gelap palsu di sekitar tepi yang kontras. Pita palsu itu kemudian benar-benar menarik atau mengusir titik, jadi artefaknya ikut tercetak di hasil akhir. Rata-rata area tidak bisa overshoot sama sekali dan memperhitungkan semua piksel sumber, yang justru sifat yang dibutuhkan saat memperkecil gambar. Diverifikasi: rata-rata gambar terjaga persis (selisih 0.00e+00) dan gambar konstan tetap konstan sampai `1.7e-16`.

**Fold array adalah sisa terakhir, dan menuliskannya sendiri justru memperbaiki akurasi.** Setelah lima langkah besar dipindahkan, yang tersisa memanggil library hanyalah operasi melipat array jadi satu angka: `.sum()`, `.max()`, `np.argmax`, dan pencacahan elemen bernilai benar. Ini sebenarnya area abu-abu, karena bisa dibilang aritmetika biasa dan bukan algoritma. Tetapi karena ketentuannya menyebut seluruh proses komputasi, semuanya dituliskan sendiri di `ops.py`.

Yang tidak saya duga, penjumlahannya jadi lebih baik. Menjumlahkan array panjang secara naif membuat akumulator tumbuh jauh lebih besar daripada tiap suku baru, sehingga bit-bit rendahnya terus dibuang dan galatnya menumpuk seiring panjang array. Versi buatan sendiri memakai penjumlahan terkompensasi Kahan-Babuska-Neumaier yang menyimpan sisa pembulatan itu di variabel kedua lalu mengembalikannya di akhir. Pada uji pembatalan katastrofik dengan array `[1e16, 1, -1e16, 1]` sebanyak 25000 kali, jawaban benarnya 50000 dan versi ini memberi tepat 50000, sedangkan `np.sum` memberi 65536. Untuk data normal keduanya sama saja (galat relatif `5e-16`), tapi penjumlahan inilah yang dipakai menghitung diameter titik dari seluruh piksel gambar, jadi ketahanannya memang berguna. Urutannya juga tetap dari kiri ke kanan sehingga deterministik, berbeda dari penjumlahan berpasangan numpy yang pengelompokannya adalah detail implementasi.

Mengganti penjumlahan ini sedikit menggeser kalibrasi jumlah titik, karena urutan penjumlahannya memang berbeda. Tabel kalibrasi di atas sudah memakai angka yang baru.

**Verifikasi tiap komponen terhadap acuan yang digantikannya.** Karena semuanya ditulis ulang, tiap bagian diuji terhadap perilaku library yang dulu dipakai: konversi grayscale sama persis dengan mode `L` Pillow (selisih maksimum 0.0000), ketujuh akumulator reduksi cocok dengan `bincount` sampai batas presisi mesin (kesalahan relatif sekitar `1e-15`, murni dari urutan penjumlahan), dan PRNG-nya diuji keseragaman dengan chi-square (nilai 8.32 untuk 10 bin, jauh di bawah ambang kritis 21.67), rata-rata 0.49911, simpangan baku 0.28872, reproducible dari seed yang sama, serta sampling berbobotnya menempatkan 100 persen sampel di daerah yang berdensitas.

### Benchmark yang menipu: bias urutan dan beban latar

Setelah semua komputasi dipindah ke kode sendiri, benchmark ulang menunjukkan percepatan SIMD **anjlok dari 2.19x jadi 1.41x**. Kesimpulan yang paling menggoda adalah reduksi buatan sendiri lebih lambat dari bincount sehingga mengencerkan keunggulan SIMD lewat hukum Amdahl. Hipotesis itu keliru, dan mengejarnya justru membuang waktu.

Pengukuran langsung membantahnya bertahap. Reduksinya sendiri malah lebih cepat dari bincount. Kernel penugasan mentahnya, diukur terpisah, tetap 2.22x. `cell_stats` lengkap juga tetap 2.22x, dengan ongkos reduksi cuma 0.6 sampai 0.9 ms. Bahkan `run_lloyd` utuh tetap 2.21x. Semua sehat, tapi tabel benchmark tetap bilang 1.41x.

Petunjuk yang membongkarnya ada di baris yang selama ini saya lewati: **`scalar_cpp` menunjukkan 0.74x sampai 0.92x**. Backend itu menjalankan algoritma yang identik dengan `serial`, jadi angkanya wajib 1.00x. Angka yang meleset itu bukan properti kodenya, melainkan bukti alat ukurnya rusak.

Ada dua penyebab yang menumpuk:

1. **Bias urutan.** Benchmark menyelesaikan satu backend sampai tuntas sebelum pindah ke berikutnya. Di laptop, beban berkelanjutan menurunkan boost clock setelah beberapa detik. Backend yang dijalankan pertama (`serial`) diukur saat mesin masih dingin, dan setiap backend berikutnya dihukum diam-diam. `scalar_cpp` kebetulan berjalan kedua, persis sesuai gejalanya.
2. **Beban latar.** Pemeriksaan proses menemukan Roblox, Discord, Firefox, dan VS Code sedang berjalan dengan CPU idle di 12 sampai 16 persen. Sampel yang panjang (satu sampel sekitar 1 detik) hampir mustahil mendapat jendela bebas interferensi.

Perbaikannya dua-duanya: pengukuran dilakukan **bergantian antar backend** dalam beberapa ronde lalu diambil yang terbaik, sehingga penurunan clock tersebar merata alih-alih menumpuk di backend yang giliran belakangan; dan sampelnya diperpendek (iterasi lebih sedikit, ulangan lebih banyak) supaya min-of-N punya peluang menangkap ronde yang bersih. Setelah itu `scalar_cpp` kembali ke 1.00x dan SIMD kembali ke 2.04x sampai 2.28x, cocok dengan pengukuran kernel terisolasi.

Pelajaran yang saya bawa dari sini: sediakan satu besaran di dalam benchmark yang **sudah diketahui jawabannya**. Tanpa `scalar_cpp` yang seharusnya bernilai 1.00x, saya kemungkinan besar akan menerima angka 1.41x itu apa adanya dan menuliskannya di laporan sebagai regresi yang sebenarnya tidak pernah ada.

### Dua kelemahan yang muncul saat dipakai orang lain

Program ini sempat dijalankan dengan 100000 titik pada gambar 600x337, 50 iterasi, membandingkan kelima backend sekaligus. Setelah lebih dari 10 menit tampilannya masih berupa spinner tanpa keterangan apa pun, sehingga wajar kalau dikira menggantung. Ternyata tidak menggantung, tapi dua kelemahan asli program langsung ketahuan.

**Beban kerjanya memang sebesar itu, dan program tidak pernah bilang.** Langkah penugasan berbiaya `O(W*H*N)`, jadi permintaan tadi berarti 202200 kali 100000 sama dengan sekitar 2.0 x 10^10 perhitungan jarak untuk **satu** iterasi. Diukur langsung: `serial` butuh 15.6 detik per iterasi, dan karena benchmark menjalankan kelima backend masing-masing 50 iterasi ditambah pemanasan, totalnya sekitar 38 menit. Angka itu benar, bukan gejala kerusakan. Masalahnya program membiarkan orang menunggu tanpa memberi tahu apa yang sedang dikerjakan atau berapa lama lagi.

Perbaikannya dua. Pertama, ada estimasi waktu yang dihitung di muka dari throughput terukur tiap backend, ditampilkan sebelum benchmark dimulai, lengkap dengan saran membuang backend satu thread kalau estimasinya panjang. Kedua, benchmark sekarang melaporkan kemajuannya: di CLI setiap tahap dicetak, di TUI ada progress bar yang menyebut backend dan ronde yang sedang berjalan. Spinner tanpa informasi itu sepenuhnya salah rancangan saya.

**Parameternya sendiri sebenarnya mustahil, dan itu jauh lebih penting daripada lamanya.** Dengan 100000 titik berjari-jari 1.3 piksel, total luas tinta adalah 100000 dikali pi dikali 1.3 kuadrat sama dengan sekitar 531000 piksel persegi, sedangkan kanvasnya hanya 202200 piksel persegi. Tintanya kelebihan 2.6 kali lipat, jadi hasilnya dijamin berupa blok hitam pekat, bukan stippling. Ukuran lain yang sama gawatnya: 202200 dibagi 100000 hanya menyisakan 2.02 piksel per sel Voronoi, padahal sel sekecil itu tidak sanggup membawa informasi densitas apa pun.

Artinya, seandainya benchmark 38 menit itu dibiarkan selesai, hasil akhirnya tetap gambar yang tidak berguna. Menunggu selama itu untuk hasil yang sudah bisa dipastikan gagal sejak awal adalah kegagalan program dalam memberi tahu, bukan kesalahan pemakainya. Sekarang ada pemeriksaan di `advice.py` yang menghitung rasio liputan tinta dan jumlah piksel per sel sebelum apa pun dijalankan, lalu memperingatkan sambil menyebutkan angka yang masuk akal (untuk kasus di atas sekitar 13000 titik). Di TUI peringatan itu meminta konfirmasi lebih dulu, jadi tidak ada lagi yang menunggu setengah jam untuk gambar yang pasti gagal.

Pelajarannya: pengecekan yang murah harus diletakkan sebelum pekerjaan yang mahal. Perhitungan liputan tinta itu hanya beberapa operasi aritmetika, tetapi menyelamatkan setengah jam waktu tunggu, dan saya baru menambahkannya setelah ada orang lain yang terjebak.

### Migrasi dari Weighted Voronoi ke Weighted Linde-Buzo-Gray

Versi pertama program ini memakai weighted Voronoi stippling gaya Secord, yaitu jumlah titik tetap yang direlaksasi Lloyd. Setelah diarahkan ke WLBG, berikut yang terjadi.

**PDF soalnya tidak ada di direktori proyek.** Sudah saya cari ke direktori tugas dan folder unduhan, yang ketemu hanya PDF tugas lain. Jadi implementasinya saya susun dari algoritma paper yang terbit (Deussen, Spicker & Zhang 2017): mekanisme split/merge berbasis massa sel, ambang dari luas titik ideal, histeresis yang melebar tiap iterasi, dan opsi ukuran titik adaptif. Kalau ada detail parameter spesifik di PDF tersebut yang berbeda, bagian itu perlu disesuaikan.

**Ketegangan antara WLBG dan parameter wajib "jumlah titik".** Soal mewajibkan parameter jumlah titik, sementara justru inti WLBG adalah menentukan jumlah titik sendiri dari densitas gambar. Dua-duanya tidak bisa dipenuhi secara harfiah sekaligus. Jalan tengah yang saya ambil: `--points` jadi target, lalu diameter titik dihitung mundur dari target itu memakai bentuk tertutup di atas. Hasilnya meleset sekitar 2 sampai 5 persen untuk ukuran titik tetap, yang menurut saya kompromi paling masuk akal. Titik lama Lloyd tetap tersedia lewat `--algorithm lloyd` kalau memang butuh jumlah yang eksak.

**Density floor yang dulu menolong Lloyd malah merusak WLBG.** Di versi Lloyd saya menambahkan lantai densitas `densitas * 0.98 + 0.02` supaya area putih tidak benar-benar kosong. Alasannya masuk akal saat itu: Lloyd harus menempatkan sejumlah titik tetap, dan sel bermassa nol punya centroid yang tidak terdefinisi.

Begitu pindah ke WLBG, lantai itu berubah jadi bug visual. Area putih yang luas mengumpulkan massa `0.02` per piksel, totalnya cukup besar untuk melewati ambang split, sehingga muncul titik-titik liar berserakan di latar yang seharusnya kosong. Perbaikannya membalik logika lama: WLBG justru **butuh** densitas nol, karena mekanisme merge-nya memang dirancang menghapus titik di sel bermassa rendah. Sekarang lantainya jadi parameter, `0.02` untuk Lloyd dan `0.0` untuk WLBG. Latar hasil akhirnya langsung bersih.

**Ukuran titik adaptif merusak kalibrasi jumlah titik.** Saat mode adaptif pertama kali jalan, target 4500 menghasilkan 6418 titik, meleset 43 persen. Penyebabnya jelas setelah ditelusuri: sel yang terang memakai diameter minimum (`0.5 * basis`), jadi `pointArea`-nya hanya seperempat, ambang split-nya ikut mengecil, dan sel terang jadi jauh lebih gampang pecah. Kalibrasi awal saya menganggap semua titik seukuran, jadi asumsinya runtuh.

Solusinya bukan menambal dengan faktor fudge, melainkan menurunkan ulang rumusnya dengan memasukkan ukuran titik yang bergantung intensitas ke dalam penjumlahan (rumus `N` di bagian atas). Setelah itu selisihnya turun dari 43 persen jadi 9.7 persen. Sisa selisihnya berasal dari fakta bahwa rumusnya memakai intensitas per piksel sementara algoritmanya memakai rata-rata per sel, jadi ada efek ketaksamaan Jensen di situ. Saya biarkan apa adanya dan dicatat, daripada dipaksa pas dengan konstanta karangan.

**Arah pemecahan sengaja dibuat deterministik.** Paper memakai arah acak untuk memisahkan dua titik anak. Kalau saya ikut, hasil tiap backend tidak akan bisa dibandingkan bit demi bit lagi, padahal justru itu alat verifikasi utama saya selama ini. Jadi saya pakai sumbu utama sel dari momen kedua berbobot. Selain deterministik, arah ini secara geometris lebih masuk akal karena memecah sel memanjang tegak lurus sisi pendeknya. Hasilnya kelima backend tetap menghasilkan jumlah titik dan posisi yang identik persis.

**Bobot momen dihitung sekali di luar perulangan.** Statistik per sel butuh tujuh `bincount` (luas, massa, jumlah x, y, xx, yy, xy). Bobot per pikselnya (`d*x`, `d*x*x`, dan seterusnya) tidak pernah berubah antar iterasi, jadi semuanya dihitung sekali di awal. Tanpa ini setiap iterasi akan mengulang perkalian sebesar gambar sebanyak enam kali secara percuma. Momen kedua juga hanya dihitung kalau memang ada sel yang perlu dipecah.

**Konvergensinya bergantung pada gambarnya, dan awalnya saya salah menyimpulkan.** Kriteria berhentinya adalah tidak ada split, tidak ada merge, dan pergeseran maksimum di bawah epsilon. Pada gambar uji sintetis (bola bergradasi), masih tersisa sekitar 5 sampai 10 split dan merge per iterasi bahkan di iterasi ke-40, sehingga `converged` tetap `False` meski gambarnya sudah stabil secara visual. Waktu itu saya menyimpulkan algoritmanya memang tidak pernah berhenti sendiri dengan `hysteresis_delta` bawaan yang kecil.

Kesimpulan itu ternyata terlalu cepat. Dijalankan pada foto asli dengan target 12000 titik, program **berhenti sendiri di iterasi 44** dengan `converged=True`. Jadi yang terjadi bukan algoritmanya cacat, melainkan gambar sintetis itu kebetulan kasus yang sulit: gradasinya mulus dan tanpa tepi tegas, sehingga banyak sel bermassa nyaris sama persis dengan ambangnya dan terus berosilasi di sekitar batas. Foto asli punya struktur yang jelas (tepi, area terang, area gelap) sehingga sebagian besar sel duduk jauh dari ambang dan cepat mengendap. Menaikkan `--hysteresis-delta` tetap mempercepat pengendapan untuk kasus yang sulit.

**Pergeseran bernilai `inf` di iterasi pertama.** Di iterasi awal semua titik kena split, sehingga tidak ada titik yang "bertahan" untuk diukur pergeserannya. Nilainya jadi `inf`. Ini sebenarnya benar secara semantik (jelas belum konvergen) dan sengaja tidak saya sembunyikan.

### Jalan buntu dan kejutan dari tahap awal

**CUDA Toolkit tidak terpasang, yang ada hanya drivernya.** `nvcc` tidak ada di `PATH` dan `CUDA_PATH` juga kosong. Dugaan awal saya, akselerasi GPU berarti harus memasang CUDA Toolkit yang ukurannya beberapa GB. Ternyata cukup `pip install cupy-cuda12x` ditambah wheel kecil `nvidia-cuda-runtime-cu12` dan `nvidia-cuda-nvrtc-cu12`. Wheel CuPy sudah membawa komponen yang dibutuhkan (NVRTC untuk mengompilasi `RawKernel` saat runtime, plus CUDA runtime), dan yang benar-benar diperlukan dari sistem hanyalah driver NVIDIA. Karena itu wheel tersebut dicantumkan eksplisit di `requirements.txt`.

**`numba.cuda.is_available()` mengembalikan `False`,** padahal `cuda.detect()` tepat di atasnya justru mendaftarkan RTX 4060 sebagai `[SUPPORTED]`. Daripada mengejar syarat driver Numba yang lebih ketat, backend GPU saya bangun di atas CuPy yang sudah terbukti jalan.

**Gambar uji pertama salah pilih.** Gambar uji pertama saya adalah lingkaran hitam pekat bertepi tajam di atas putih. Hasil stipplingnya lebih mirip noda daripada stippling: karena densitasnya seragam (sekitar 1.0) di seluruh bagian dalam lingkaran, ribuan titik menumpuk tanpa gradasi apa pun. Saya ganti dengan bola bergradasi cahaya, karena variasi abu-abunya justru yang memperlihatkan sebaran titik berbobot densitas. Versi datarnya (`samples/face.png`) tetap disimpan sebagai gambar uji cepat.

**Benchmark yang adil butuh dua trik sengaja.** Pertama, `epsilon = -1.0` dipakai sebagai penanda internal saat `--benchmark` supaya semua backend menjalankan jumlah iterasi yang sama persis. Dengan epsilon normal, run yang kebetulan konvergen lebih cepat akan tampak lebih kencang padahal cuma mengerjakan lebih sedikit. Kedua, tiap backend mendapat satu pemanggilan pemanasan sebelum stopwatch jalan, karena kompilasi JIT Numba, pemuatan DLL AVX2 pertama kali, dan kompilasi NVRTC pertama kali masing-masing memakan ratusan milidetik sampai beberapa detik. Biaya itu nyata, tapi bukan itu yang sedang ditanyakan.

**DLL AVX2 perlu static linking** (`-static -static-libgcc -static-libstdc++`). Tanpa itu, DLL hasil kompilasi bergantung pada `libstdc++-6.dll` dan `libgcc_s_seh-1.dll` milik MSYS2, yang jelas tidak ada di mesin penguji kecuali kebetulan punya MSYS2 dengan paket yang sama.

### Hasil audit ulang setelah program dianggap selesai

Setelah implementasi rampung dan sudah dibenchmark, saya melakukan pemeriksaan ulang khusus dan menemukan empat cacat nyata yang lolos dari pengujian jalur normal.

1. **`import cupy` di awal modul membuat seluruh program jadi wajib GPU.** `lloyd.py` mengimpor kelima backend saat modul dimuat untuk menyusun kamus `BACKENDS`. Akibatnya mesin tanpa GPU NVIDIA (atau tanpa `cupy`) tidak bisa menjalankan backend apa pun, termasuk `--backend serial`, karena mati duluan di tahap impor. Ini justru mode kegagalan yang paling buruk: akselerator opsional menjatuhkan jalur dasar yang seharusnya portabel. Diverifikasi dengan menambal `__import__` untuk meniru mesin tanpa cupy. Perbaikannya, backend di-resolve secara malas lewat `get_backend()` plus objek registry kecil supaya `list(BACKENDS)` dan operator `in` tetap berfungsi untuk argparse dan TUI.

2. **`--points 0` membaca memori di luar batas tanpa ketahuan.** Semua kernel penugasan memulai nilai minimumnya dari `px[0]` dan `py[0]` sebelum melakukan perulangan dari `i = 1`. Dengan nol titik, itu pembacaan di luar batas. Karena Numba `@njit` dan DLL C++ sama-sama tidak memeriksa batas indeks, program tidak crash sama sekali: ia membaca memori sembarang, menghasilkan gambar kosong, lalu melaporkan `converged=True` dengan tenang. Bug yang diam-diam menghasilkan sampah jauh lebih berbahaya daripada yang crash. Sekarang dijaga di `run_lloyd` dan `run_lbg`, plus validasi di CLI.

3. **`--backend all` diiklankan tapi rusak.** Sisa dari rancangan lama: `all` terdaftar di `choices` argparse sehingga muncul di `--help` sebagai opsi sah, padahal tidak pernah ditangani, jadi berujung `ValueError` mentah. Opsi itu dihapus karena `--benchmark` memang sudah mengisi peran tersebut.

4. **Traceback mentah untuk masukan yang salah.** `--points -5` memuntahkan `ValueError: negative dimensions are not allowed` dari dalam RNG numpy, dan salah ketik pada `--benchmark-backends` menampilkan stack trace. Keduanya sekarang menghasilkan pesan `argparse` yang rapi, ditambah pemeriksaan berkas masukan dan pembuatan otomatis direktori keluaran bertingkat.

**Apakah pembanding "non-SIMD" benar-benar non-SIMD?** Klaim "2.3x dari AVX2" hanya bermakna kalau pembandingnya memang tidak ikut tervektorisasi. Karena `scalar_cpp` dikompilasi dengan `-O3 -mavx2`, GCC sebenarnya bebas mengauto-vektorisasi dan diam-diam membatalkan perbandingannya. Daripada berasumsi, assembly-nya saya periksa: badan fungsi `assign_scalar` sama sekali tidak mengandung instruksi packed-double (`vmulpd`, `vaddpd`, `vcmppd`) dan hanya berisi versi skalarnya (`vmulsd` dan sejenisnya). GCC menolak memvektorisasinya karena ada percabangan argmin yang bergantung data. Jadi percepatan SIMD yang terukur memang murni dari intrinsik tulisan tangan. Waktu `serial` dan `scalar_cpp` yang nyaris identik (sekitar 1.00x) mengonfirmasi hal yang sama secara independen.

**Pemeriksaan kebenaran lintas backend.** Karena kelimanya menghitung matematika yang sama persis, hasilnya wajib identik bit demi bit. Ini alat verifikasi utama saya sepanjang pengerjaan, diperiksa di tiga tingkat: array label penugasan yang identik (termasuk gambar tidak persegi dan lebar yang **tidak** habis dibagi 4, yaitu 97x103, 200x200, dan 150x301, untuk memastikan jalur ekor skalar kernel AVX2 ikut teruji), nilai pergeseran maksimum per iterasi yang identik, dan terakhir berkas PNG keluaran yang identik piksel demi piksel. Setelah pindah ke WLBG, pengecekan ini diulang dan kelima backend tetap menghasilkan jumlah titik, posisi, serta jari-jari yang sama persis.

## Gambar contoh

`samples/sphere_face.png` adalah gambar sintetis yang dibuat lewat skrip: bola dengan gradasi cahaya dari kiri atas, dua mata gelap, dan garis senyum terang. Dipilih karena rentang abu-abunya lebar, jadi cocok untuk memperlihatkan sebaran titik berbobot densitas. `samples/face.png` adalah versi datar bertepi tajam yang dipakai sebagai uji cepat.

## Struktur proyek

```
main.py                        Titik masuk CLI (termasuk --tui)
src/stippling/
  lbg.py                       algoritma Weighted Linde-Buzo-Gray (split/merge, histeresis,
                               kalibrasi diameter, ukuran titik adaptif)
  lloyd.py                     relaksasi Lloyd jumlah tetap, registry backend malas,
                               dispatcher statistik sel
  assign_serial.py             kernel penugasan serial (Numba njit)
  assign_cpu.py                kernel penugasan paralel CPU (Numba prange)
  assign_gpu.py                kernel penugasan DAN reduksi GPU (CUDA C via CuPy RawKernel)
  assign_simd.py               pembungkus ctypes untuk DLL AVX2 dan skalar C++
  simd/avx2_assign.cpp         kernel AVX2 dan kernel skalar pembanding (C++)
  simd/build.py                mengompilasi avx2_assign.cpp jadi DLL saat dibutuhkan
  reduce.py                    reduksi statistik per sel dari nol (serial dan paralel,
                               berpotongan tetap supaya deterministik)
  ops.py                       fold array dari nol (jumlah terkompensasi, maksimum,
                               argmax, pencacahan)
  rng.py                       PRNG SplitMix64 dan sampling berbobot dari nol
  resample.py                  konversi grayscale dan penskalaan rata-rata area dari nol
  raster.py                    rasterisasi titik ber-anti-aliasing dari nol
  density.py                   merakit peta densitas dan titik awal
  render.py                    membungkus hasil rasterisasi jadi berkas gambar
  animate.py                   merangkai riwayat titik tiap iterasi jadi GIF
  benchmark.py                 alat pengukur waktu bergantian dan tabel perbandingan
  tui.py                       antarmuka terminal interaktif berbasis rich
samples/                       gambar masukan contoh
output/                        hasil keluaran (dibuat otomatis kalau belum ada)
```
