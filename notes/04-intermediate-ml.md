# Kaggle Intermediate Machine Learning — Cheat Sheet

Course: [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning)

> Course ini fokus pada **mempersiapkan data** sebelum masuk model: missing values, kolom non-numerik, pipeline, dll. Konsepnya lebih padat daripada Intro to ML — catatan ini ditulis lebih rinci (Bahasa Indonesia).

## 1. Pengenalan — Setup Data

Alur pikir umum: **data mentah → bersihkan → siapkan fitur → model**. Course ini fokus pada 2 langkah pertama. Di lesson ini kita siapkan data training/validasi untuk exercise berikutnya.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

# Baca data; kolom 'Id' jadi index baris
X_full = pd.read_csv('../input/train.csv', index_col='Id')
X_test_full = pd.read_csv('../input/test.csv', index_col='Id')

# Hapus baris yang TARGET (SalePrice)-nya kosong
X_full.dropna(axis=0, subset=['SalePrice'], inplace=True)

# Pisahkan target dari fitur
y = X_full.SalePrice
X_full.drop(['SalePrice'], axis=1, inplace=True)

# Demi kesederhanaan: ambil kolom NUMERIK saja (buang kolom teks)
X = X_full.select_dtypes(exclude=['object'])
X_test = X_test_full.select_dtypes(exclude=['object'])

# Bagi jadi training (80%) dan validasi (20%)
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, train_size=0.8, test_size=0.2, random_state=0)
```

- **`index_col='Id'`** — kolom `Id` dijadikan label baris, bukan dianggap data.
- **`dropna(axis=0, subset=['SalePrice'])`** — hapus baris yang targetnya hilang (kalau target kosong, tidak bisa dilatih).
- **`select_dtypes(exclude=['object'])`** — `object` = kolom teks/kategorik; untuk sementara dibuang karena model belum bisa pakai teks (dipelajari di lesson 3).
- **`random_state=0`** — di course ini memakai `0` (berbeda dari Intro to ML yang `=1`). Tujuannya sama: hasil bisa diulang.

Untuk membandingkan pendekatan, course menyediakan helper `score_dataset()`: latih Random Forest → hitung MAE di validasi.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def score_dataset(X_train, X_valid, y_train, y_valid):
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    return mean_absolute_error(y_valid, preds)
```

> MAE kecil = model lebih baik. Semua keputusan di course ini diambil dari "pendekatan mana yang MAE-nya paling kecil".

## 2. Missing Values

Masalah: banyak library ML (termasuk scikit-learn) **error** kalau data ada `NaN`. Tiga pendekatan:

### Pendekatan 1: Drop kolom yang ada missing-nya

Buang seluruh kolom yang mengandung nilai kosong.

```python
# Nama kolom yang mengandung setidaknya 1 nilai kosong
cols_with_missing = [col for col in X_train.columns
                     if X_train[col].isnull().any()]

# Buang kolom itu di training DAN validasi (harus konsisten!)
reduced_X_train = X_train.drop(cols_with_missing, axis=1)
reduced_X_valid = X_valid.drop(cols_with_missing, axis=1)
```

- **Konsep**: paling sederhana, tapi boros — membuang kolom yang sebenarnya berisi banyak data berguna hanya karena sedikit yang kosong.
- **Penting**: kolom yang di-drop harus sama di train & valid, biar bentuk datanya konsisten.

### Pendekatan 2: Imputation (isi nilai kosong)

Ganti nilai kosong dengan angka (default: rata-rata/mean tiap kolom).

```python
from sklearn.impute import SimpleImputer

# Buat imputer (default strategy='mean')
my_imputer = SimpleImputer()

# fit_transform pada TRAIN, transform pada VALID
imputed_X_train = pd.DataFrame(my_imputer.fit_transform(X_train))
imputed_X_valid = pd.DataFrame(my_imputer.transform(X_valid))

# Imputer menghapus nama kolom → kembalikan
imputed_X_train.columns = X_train.columns
imputed_X_valid.columns = X_valid.columns
```

- **Konsep kunci — kenapa `fit_transform` vs `transform`**: imputer **belajar nilai mean dari TRAIN saja** (`fit`), lalu memakainya untuk mengisi TRAIN (`transform`) dan VALID (`transform`). Kalau kita `fit` lagi di data validasi, kita "bocorkan" informasi data validasi ke model → hasil validasi jadi curang (leakage).
- Imputed value tidak selalu tepat, tapi biasanya model lebih akurat daripada drop kolom.

### Pendekatan 3: Imputation + tandai yang diimpute

Impute seperti biasa, PLUS tambah kolom penanda yang menyimpan posisi nilai yang diimpute.

```python
# Salin supaya data asli tidak berubah
X_train_plus = X_train.copy()
X_valid_plus = X_valid.copy()

# Tambah kolom penanda untuk tiap kolom yang tadinya ada missing
for col in cols_with_missing:
    X_train_plus[col + '_was_missing'] = X_train_plus[col].isnull()
    X_valid_plus[col + '_was_missing'] = X_valid_plus[col].isnull()

# Impute seperti biasa
my_imputer = SimpleImputer()
imputed_X_train_plus = pd.DataFrame(my_imputer.fit_transform(X_train_plus))
imputed_X_valid_plus = pd.DataFrame(my_imputer.transform(X_valid_plus))
imputed_X_train_plus.columns = X_train_plus.columns
imputed_X_valid_plus.columns = X_valid_plus.columns
```

- **Idenya**: baris yang tadinya kosong mungkin "istimewa" (mis. rumah tanpa kolam vs kolam yang tidak dicatat). Memberi tahu model mana yang diimpute kadang membantu.
- Di dataset course ini pendekatan 3 tidak menang, tapi tetap alat yang berguna.

### Kenapa imputation menang?

Hasil resmi tutorial (MAE, dataset Melbourne, n_estimators=10):

| Pendekatan | MAE |
|---|---|
| 1. Drop kolom | 183,550 |
| 2. Imputation | 178,166 |
| 3. Imputation + tanda | 178,928 |

Data hanya missing sedikit (<20% tiap kolom) → drop membuang terlalu banyak informasi berguna → imputation lebih baik. **Prinsip: pilih pendekatan dengan MAE terendah.**

## 3. Categorical Variables

### 3.0 Apa itu variabel kategorik?

Variabel kategorik hanya punya **beberapa nilai pilihan** (bukan angka kontinu). Contoh di data Ames:

| Kolom | Arti | Contoh nilai |
|---|---|---|
| `Street` | Tipe jalan | `Pave` (aspal), `Grvl` (kerikil) |
| `MSZoning` | Zona tanah | `RL`, `RM`, `FV`, ... |
| `SaleType` | Cara jual | `WD`, `New`, `COD`, ... |
| `Neighborhood` | Lingkungan | `NAmes`, `CollgCr`, ... |

Dua jenis kategori:

- **Ordinal** — ada urutan/kepentingan yang jelas. Contoh: kualitas `ExterQual` → `Ex` > `Gd` > `TA` > `Fa`.
- **Nominal** — tidak ada urutan. Contoh: `Street` = `Pave` bukan "lebih besar/lebih bagus" dari `Grvl`; hanya beda kategori.

**Masalahnya**: model scikit-learn hanya terima angka. Coba masukkan teks seperti `'Pave'`, muncul error:
`ValueError: could not convert string to float: 'Pave'`.
Maka kita harus **meng-encode**: mengubah teks jadi angka dengan aturan tertentu.

### Pendekatan 1: Drop kolom kategorik (buang)

Cara paling sederhana: buang saja semua kolom teks.

```python
drop_X_train = X_train.select_dtypes(exclude=['object'])
drop_X_valid = X_valid.select_dtypes(exclude=['object'])
```

**Bagaimana cara kerjanya:**
- `select_dtypes(exclude=['object'])` → ambil kolom yang dtype-nya bukan `object`. Kolom `object` = kolom berisi teks. Hasilnya: `X_train` dengan semua kolom kategorik dihapus.

**Kelebihannya**: tidak ada error, paling cepat.
**Kekurangannya**: membuang informasi. Kolom `Neighborhood` bisa jadi fitur penting untuk memprediksi harga rumah, tapi dibuang begitu saja. Di exercise, pendekatan ini MAE-nya paling buruk (17,838).

**Kapan dipakai**: hanya kalau kolom kategoriknya memang tidak berguna, atau sebagai baseline.

### Pendekatan 2: Label Encoding (Ordinal Encoding)

Model bisa membandingkan angka. Label encoding memanfaatkan ini dengan **memberi nomor urut** pada tiap nilai kategori.

**Gambaran sederhana:**

| Street (asli) | Street (encoded) |
|---|---|
| Pave | 0 |
| Pave | 0 |
| Grvl | 1 |
| Pave | 0 |

Setiap nilai unik dapat satu angka. Kekuatannya: satu kolom saja, tidak bikin tabel melebar. Kelemahannya: model menganggap ada hubungan ukuran — `Grvl`(1) dianggap "lebih besar dari" `Pave`(0). Ini masuk akal untuk variabel **ordinal** (`Ex` > `Gd` > `TA`), tapi tidak masuk akal untuk **nominal** (`Pave` vs `Grvl`).

**Code resmi exercise (Ames):**

```python
from sklearn.preprocessing import LabelEncoder

# Langkah 1) Buang kolom yang kategorinya BEDA antara train & valid
label_X_train = X_train.drop(bad_label_cols, axis=1)
label_X_valid = X_valid.drop(bad_label_cols, axis=1)

# Langkah 2) Encode tiap kolom: fit di TRAIN, transform di train & valid
labelEncoder = LabelEncoder()
for col in good_label_cols:
    label_X_train[col] = labelEncoder.fit_transform(X_train[col])
    label_X_valid[col] = labelEncoder.transform(X_valid[col])
```

**Kenapa ada `bad_label_cols`? Ini bagian penting.**

Coba ingat konsep `fit` / `transform` dari lesson 2:
- `fit(X_train)` → encoder **belajar daftar kategori** dari data training.
- `transform(X_valid)` → pakai daftar itu untuk mengubah data validasi.

Masalahnya di kolom `Condition2`. Kalau kita cek:

```python
print(X_train['Condition2'].unique())
# ['Norm' 'PosA' 'Feedr' 'PosN' 'Artery' 'RRAe']

print(X_valid['Condition2'].unique())
# ['Norm' 'RRAn' 'RRNn' 'Artery' 'Feedr' 'PosN']
```

Validasi punya nilai `RRAn` dan `RRNn` yang **tidak ada di training**. Saat `transform(X_valid)` tiba di nilai yang tidak dikenal itu, `LabelEncoder` **error** (tidak tahu `RRAn` harus diberi angka berapa).

Solusi dari exercise: **buang dulu kolom-kolom yang kategorinya tidak konsisten** antara train dan valid. Kolom yang aman (`good_label_cols`) ditinggal, sisanya (`bad_label_cols`, 15 kolom termasuk `Condition2`) dibuang. Cara deteksinya:

```python
good_label_cols = [col for col in X_train.columns
                   if set(X_train[col]) == set(X_valid[col])]
# set() = kumpulan nilai unik; kalau sama, kategorinya konsisten
```

> Catatan: tutorial memakai `OrdinalEncoder()` — bisa encode banyak kolom sekaligus tanpa loop `for`. Alurnya sama persis: `fit_transform(X_train[cols])` lalu `transform(X_valid[cols])`.

**Kekurangan pendekatan ini**: kalau kita langsung pakai ber-ramai-ramai, muncul error di kategori baru. Di exercise, MAE-nya 17,575 — sudah lebih baik dari drop, tapi belum sebaik one-hot.

### Pendekatan 3: One-Hot Encoding

Idenya: **tidak memaksa angka punya urutan**. Setiap nilai kategori dijadikan kolom baru berisi 0/1 (benar/salah). Nama "one-hot" = tepat satu di antara kolom yang "menyala" (bernilai 1) setiap barisnya.

**Gambaran sederhana:**

| Street (asli) | Street_Pave | Street_Grvl |
|---|---|---|
| Pave | 1 | 0 |
| Pave | 1 | 0 |
| Grvl | 0 | 1 |

- Model melihat kolom `Street_Pave`=1 secara langsung, tanpa menebak-nebak urutan.
- Cocok untuk variabel **nominal**.
- Kelemahan: untuk kolom dengan banyak nilai unik, jumlah kolom meledak (tiap nilai = 1 kolom). Panduan tutorial: hindari untuk variabel dengan lebih dari ~15 nilai unik.

**Code resmi exercise (Ames):**

```python
from sklearn.preprocessing import OneHotEncoder

# Langkah 1) Buat encoder: tidak error saat ketemu kategori baru
OH_encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

# Langkah 2) Encode kolom kategorik low-cardinality:
OH_cols_train = pd.DataFrame(OH_encoder.fit_transform(X_train[low_cardinality_cols]))
OH_cols_valid = pd.DataFrame(OH_encoder.transform(X_valid[low_cardinality_cols]))

# Langkah 3) Encoding melepas index → kembalikan supaya bisa digabung
OH_cols_train.index = X_train.index
OH_cols_valid.index = X_valid.index

# Langkah 4) Buang kolom teks asli, ganti dengan hasil one-hot
num_X_train = X_train.drop(object_cols, axis=1)
num_X_valid = X_valid.drop(object_cols, axis=1)

# Langkah 5) Gabungkan kolom numerik + kolom hasil encode
OH_X_train = pd.concat([num_X_train, OH_cols_train], axis=1)
OH_X_valid = pd.concat([num_X_valid, OH_cols_valid], axis=1)
```

**Penjelasan tiap detail:**

- **`handle_unknown='ignore'`** — ini kunci dia menang dari label encoding. Kalau validasi punya kategori yang tidak ada di training (`RRAn`, `RRNn`), OneHotEncoder **tidak error**; baris itu cukup semua kolomnya 0. Selesai tanpa harus membuang kolom. (Fitur ini muncul di kode exercise, tidak dijelaskan di teks tutorial.)
- **`sparse=False`** — biar hasilnya DataFrame biasa (padat). Sudah pakai ini di lesson 2? Tidak — `SimpleImputer` tidak butuh. Enkoder perlu karena defaultnya mengeluarkan sparse matrix yang tidak punya index.
- **Kenapa index dikembalikan?** `fit_transform` menghasilkan array tanpa index baris. Kalau langsung `concat`, index-nya tidak sama → penggabungan salah. Makanya `OH_cols_train.index = X_train.index` dipasang ulang.
- **Kenapa di-drop kolom `object` lalu di-`concat` kembali?** Karena `fit_transform(X_train[object_cols])` menghasilkan array 2D tanpa nama kolom. Lebih aman menggabungkan dengan cara ini daripada berharap nama kolomnya jatuh ke tempat yang benar.
- **`low_cardinality_cols`** — kolom kategorik yang punya sedikit nilai unik (`nunique() < 10`). Kegunaan: menghindari ledakan kolom. Kolom yang nilai uniknya banyak — `Neighborhood`, `Exterior1st`, `Exterior2nd` (`high_cardinality_cols`) — justru di-drop, karena kalau di one-hot kolomnya bisa ratusan.

### Hasil perbandingan

Kita selalu bandingkan pakai `score_dataset()` (MAE lebih kecil = lebih baik).

**Exercise (Ames Housing):**

| Pendekatan | MAE |
|---|---|
| 1. Drop kolom kategorik | 17,838 |
| 2. Label encoding | 17,575 |
| 3. One-hot encoding | 17,525 ← **terbaik** |

**Tutorial (Melbourne Housing):**

| Pendekatan | MAE |
|---|---|
| 1. Drop kolom kategorik | 175,703 |
| 2. Ordinal encoding | 165,936 |
| 3. One-hot encoding | 166,089 |

**Kesimpulan yang bisa diambil:**

1. **Meng-encode selalu lebih baik daripada drop** — di kedua dataset, pendekatan 1 selalu kalah. Buang kolom berarti membuang informasi.
2. **Antara label vs one-hot, hasilnya hampir sama** — di Ames one-hot menang tipis, di Melbourne ordinal menang tipis. Perbedaannya tidak signifikan.
3. Aturan praktis: one-hot biasanya paling aman secara umum, tapi **keputusan akhir selalu pakai MAE**.

> Step 5 (submission): `RandomForestRegressor(n_estimators=200, random_state=0)` di data lengkap, MEAN MAE 15,923.
> `n_estimators=200` muncul di langkah submission saja.

## 4. Pipelines

### 4.0 Kenapa perlu pipeline?

Selama 3 lesson terakhir, preprocess dilakukan manual: impute, encode, gabung kolom, dll — semua dengan banyak baris kode yang harus **diingat untuk dipakai ulang** di data validasi dan test. Risikonya: lupa langkah, salah urutan, kode jelek.

**Pipeline** membungkus semua langkah preprocess + training model jadi SATU objek. Manfaatnya (dari tutorial):

1. **Kode bersih** — tidak perlu melacak train/valid secara manual di tiap langkah.
2. **Lebih sedikit bug** — tidak ada langkah yang kelewat atau salah diterapkan.
3. **Mudah diproduksi** — siap dipakai skala besar.
4. **Validasi model lebih fleksibel** — penting untuk lesson 5 (cross-validation).

### 4.1 Tiga blok bangunan

Pipeline course ini disusun dari 3 lapis:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Lapis 1: preprocess kolom NUMERIK — isi NaN dengan nilai tetap (0)
numerical_transformer = SimpleImputer(strategy='constant')

# Lapis 2: preprocess kolom KATEGORIK — impute dulu, lalu one-hot
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Lapis 3: gabungkan kedua preprocess, tiap tipe kolom dapat perlakuan sendiri
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Model
model = RandomForestRegressor(n_estimators=100, random_state=0)

# Pipeline final: preprocess dulu, lalu model
my_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('model', model)])

# Satu baris: preprocess train + fit model
my_pipeline.fit(X_train, y_train)

# Satu baris: prediksi (validasi otomatis di-preprocess di dalam)
preds = my_pipeline.predict(X_valid)
score = mean_absolute_error(y_valid, preds)
print('MAE:', score)
```

**Bagaimana membacanya, dari dalam ke luar:**

| Blok | Kelas | Tugas |
|---|---|---|
| Transformer per tipe | `SimpleImputer`, `Pipeline` | Satu langkah preprocess |
| Gabung per tipe kolom | `ColumnTransformer` | Jalan-kan transformer yang berbeda ke kolom yang berbeda |
| Keseluruhan | `Pipeline` | preprocess + model jadi satu |

- **`ColumnTransformer`** — cara "kalau kolom X pakai transform A, kolom Y pakai transform B". Argumennya list of `(nama, transformer, kolom)`.
- **`Pipeline` berlapis** — yang di dalam `categorical_transformer` adalah pipeline kecil (impute → one-hot) dengan nama step `'imputer'` dan `'onehot'`. Nama ini opsional tapi membantu saat debugging.
- Aliran data: `X_train` → `preprocessor` (numeric diimpute, kategori diimpute lalu one-hot) → kolom hasil digabung otomatis → masuk ke `model`.

### 4.2 Yang penting dari pipeline

- **Preprocess + fit = 1 baris** (`my_pipeline.fit(X_train, y_train)`). Tanpa pipeline, harus impute manual, one-hot manual, lalu fit — terutama ribet kalau ada 2 tipe kolom sekaligus.
- **Predict juga otomatis di-preprocess** (`my_pipeline.predict(X_valid)`). Tanpa pipeline, wajib mengingat preprocess validasi dulu sebelum prediksi.
- **`fit` sekali untuk semua** — pipeline mengelola `fit`/`transform` dengan benar (fit di train, transform di valid/test), jadi tidak ada leakage yang tak sengaja.

### 4.3 Meningkatkan performa (exercise)

Versi baseline tutorial dapat MAE 17,862 (Ames). Exercise meminta kita meng-upgrade transformer:

```python
numerical_transformer = SimpleImputer(strategy='median')   # constant → median
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant')),       # most_frequent → constant
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
model = RandomForestRegressor(n_estimators=200, random_state=0)  # 100 → 200
```

Hasil: **MAE 17,224** (turun ~640 poin). Strateginya:

- **`strategy='median'`** untuk numerik — lebih tahan outlier daripada `constant` (isi 0).
- **`strategy='constant'`** untuk kategorik — buat nilai kosong menjadi kategori tersendiri, lalu one-hot. (Baseline pakai `most_frequent`.)
- **`n_estimators=200`** — lebih banyak tree biasanya lebih akurat (dengan ongkos waktu training).

> Catatan: `n_estimators=200` muncul di exercise saja. Di lesson 3, submission juga memakai 200 — jadi ini nilai yang umum dipakai di course.

### 4.4 Submission (X_test)

Karena pipeline yang menangani preprocess, prediksi test juga satu baris:

```python
preds_test = my_pipeline.predict(X_test)

output = pd.DataFrame({'Id': X_test.index,
                       'SalePrice': preds_test})
output.to_csv('submission.csv', index=False)
```

**Gambaran umum alur course**: `X_test` hanya perlu dipotong ke kolom yang sama (`my_cols`) saat loading; impute dan one-hot dijalankan otomatis di dalam `predict()`.

## 5. Cross-Validation

### 5.0 Masalah dengan satu validation set

Selama ini kita bagi data: 80% training, 20% validasi. Masalahnya: **skor bergantung pada keberuntungan**. 20% yang terpilih mungkin kebetulan "mudah" atau "sulit" → hasil validasi bisa menyesatkan.

- Semakin besar validation set → semakin kecil noise (lebih andal), tapi training data mengecil → model makin buruk.
- Di titik ekstrem (validasi cuma 1 baris), perbandingan model jadi tebakan.

**Cross-validation (CV)** = pecah data jadi beberapa bagian ("**fold**"), lalu latih model beberapa kali dengan kombinasi training/validasi yang berbeda. Contoh 5 fold:

- Eksperimen 1: fold 1 jadi validasi, sisanya training.
- Eksperimen 2: fold 2 jadi validasi, sisanya training.
- ... diulang sampai tiap fold pernah jadi validasi.

Hasilnya: **setiap baris data pernah jadi validasi** → ukuran kualitas model lebih akurat. Kita pakai rata-rata skor dari semua eksperimen.

### 5.1 Kapan pakai CV vs satu validation set?

| Situasi | Rekomendasi |
|---|---|
| Dataset kecil | Pakai CV — biaya komputasi kecil |
| Dataset besar | Satu validation set cukup — lebih cepat |
| Model butuh ≤ 2 menit | Mungkin sudah wajar beralih ke CV |
| Skor tiap eksperimen CV mirip-mirip | Satu validation set sudah cukup |

Kekurangan CV: lebih lambat (melatih beberapa model).

### 5.2 Kode CV

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

my_pipeline = Pipeline(steps=[('preprocessor', SimpleImputer()),
                              ('model', RandomForestRegressor(n_estimators=50, random_state=0))])

# Dikali -1 karena sklearn menghitung *negative* MAE (konvensi: makin besar = makin baik)
scores = -1 * cross_val_score(my_pipeline, X, y,
                              cv=5,
                              scoring='neg_mean_absolute_error')

print(scores)        # 5 skor, satu per eksperimen
print(scores.mean()) # rata-rata = ukuran kualitas final
```

- **`cv=5`** → 5 fold (5 eksperimen). 5 dan 10 yang paling umum.
- **`scoring='neg_mean_absolute_error'`** → metrik yang dilaporkan. Kenapa "neg"? Karena sklearn berkonvensi **semua metrik makin besar = makin baik**. Negatif MAE konsisten dengan itu (makanya `scores = -1 * ...` untuk membalik jadi MAE normal).
- **Pipeline wajib dipakai di sini** — CV menangani pembagian data secara internal, dan pipeline memastikan preprocess (imputer) di-fit per fold, bukan sekali di seluruh data (mencegah train-test contamination).

### 5.3 Exercise: tuning `n_estimators` dengan CV

Fungsi yang mengembalikan rata-rata MAE 3-fold untuk suatu jumlah tree:

```python
def get_score(n_estimators):
    my_pipeline = Pipeline(steps=[
        ('preprocessor', SimpleImputer()),
        ('model', RandomForestRegressor(n_estimators=n_estimators, random_state=0))
    ])
    scores = -1 * cross_val_score(my_pipeline, X, y,
                                  cv=3,
                                  scoring='neg_mean_absolute_error')
    return scores.mean()
```

Uji 8 nilai tree: 50, 100, ..., 400.

```python
results = {x: get_score(x) for x in range(50, 450, 50)}

# Plot hasil
import matplotlib.pyplot as plt
plt.plot(results.keys(), results.values())
plt.show()

# Ambil n_estimators dengan MAE terkecil
n_estimators_best = min(results.keys(), key=(lambda x: results[x]))
```

**Pola yang terlihat**: makin banyak tree, skor makin baik lalu mendatar — peningkatan makin kecil (diminishing returns). Jangan asal set 400; cek lewat CV seperti ini.

## 6. XGBoost

### 6.0 Gradient boosting vs random forest

- Random forest = **ensemble** yang merata-ratakan prediksi banyak pohon keputusan yang independen.
- **Gradient boosting** = ensemble lain: mulai dari 1 model (biasanya buruk), lalu **iteratif menambahkan model baru yang mengoreksi kesalahan model sebelumnya** (pakai gradient descent pada loss). Setiap model baru mengurangi error ensemble. (Istilah "gradient" dari gradient descent ini.)

XGBoost = **eXtreme Gradient Boosting**, implementasi gradient boosting yang cepat dan mendominasi kompetisi tabular.

### 6.1 Penggunaan dasar

```python
from xgboost import XGBRegressor

my_model = XGBRegressor()
my_model.fit(X_train, y_train)

predictions = my_model.predict(X_valid)
```

Antarmukanya mirip scikit-learn (`fit`/`predict`). Di tutorial, model default dapat MAE 239,435 (Melbourne).

### 6.2 Parameter yang paling penting

**`n_estimators`** — jumlah siklus/model dalam ensemble.
- Terlalu kecil → **underfitting** (salah di train & test).
- Terlalu besar → **overfitting** (hebat di train, jelek di test).
- Nilai umum 100–1000, tergantung `learning_rate`.

**`early_stopping_rounds`** — berhenti otomatis saat skor validasi berhenti membaik, untuk menemukan `n_estimators` ideal. Set `n_estimators` besar dulu, lalu pakai early stopping. `=5` berarti berhenti setelah 5 putaran berturut-turut skor validasi memburuk. Butuh data validasi via `eval_set`.

```python
my_model = XGBRegressor(n_estimators=500)
my_model.fit(X_train, y_train,
             early_stopping_rounds=5,
             eval_set=[(X_valid, y_valid)],
             verbose=False)
```

**`learning_rate`** — tiap prediksi model dikali angka kecil sebelum dijumlah ke ensemble. Lebih kecil → tiap tree membantu lebih sedikit → boleh pakai `n_estimators` lebih besar tanpa overfit. Aturan umum: **learning rate kecil + estimator banyak = lebih akurat, tapi lebih lambat**.

**`n_jobs`** — seberapa banyak core CPU untuk paralelisme. Mempercepat `fit` di data besar, **tidak membuat model lebih baik**.

### 6.3 Exercise: cara tune

Model baseline (default) lalu bandingkan:

```python
# Model 1: baseline default → MAE 17,663
my_model_1 = XGBRegressor(random_state=0)
my_model_1.fit(X_train, y_train)

# Model 2: lebih banyak tree + learning rate kecil → MAE 16,689 ✓ (lebih baik)
my_model_2 = XGBRegressor(n_estimators=1000, learning_rate=0.05)

# Model 3: learning rate besar + sedikit tree → MAE 20,931 ✗ (lebih buruk)
my_model_3 = XGBRegressor(n_estimators=100, learning_rate=0.5)

# Model 4: early stopping + submission → MAE 16,719
my_model_4 = XGBRegressor(n_estimators=1024, learning_rate=0.05)
my_model_4.fit(X_train, y_train,
               early_stopping_rounds=32,
               eval_set=[(X_valid, y_valid)],
               verbose=False)

preds_test = my_model_4.predict(X_test)
output = pd.DataFrame({'Id': X_test.index, 'SalePrice': preds_test})
output.to_csv('submission.csv', index=False)
```

**Kesimpulan yang bisa diambil:**
- Default (`n_estimators=100`, `learning_rate=0.3`) sudah lumayan, tapi tuning ke `learning_rate=0.05` + `n_estimators=1000` menurunkan MAE.
- `learning_rate=0.5` membuat model "buru-buru" → mengejar error terlalu kasar → MAE memburuk. **Learning rate kecil hampir selalu lebih baik**.
- Exercise ini preprocess pakai `pd.get_dummies()` + `.align()` (bukan pipeline) — jadi keduanya valid, tinggal pilih.

### 6.4 Catatan default yang membingungkan

Teks tutorial menyebut default `learning_rate=0.1`, tapi output notebook (XGBoost versi lama) menunjukkan `0.3`. **Jangan hafal nilai default** — kalau ragu, eksplisitkan parameternya (mis. `learning_rate=0.05`).

## 7. Data Leakage

### 7.0 Definisi

**Data leakage** = training data mengandung informasi tentang target yang **tidak akan tersedia saat model dipakai untuk prediksi**. Akibatnya: skor training (dan validasi) bagus sekali, tapi model **gagal di produksi**. Salah satu kesalahan termahal dalam ML.

Dua jenis:

### 7.1 Target leakage

Prediktor berisi data yang **baru tersedia SETELAH target ditentukan** (masalah waktu/urutan, bukan sekadar "fitur bagus").

**Contoh klasik (pneumonia):** target = `got_pneumonia`; fitur = `took_antibiotic_medicine`. Orang minum antibiotik *setelah* kena pneumonia. Data mentah menunjukkan relasi kuat (semua yang tidak minum antibiotik tidak kena pneumonia) → validasi bagus. Tapi saat deploy, pasien yang *akan* kena pneumonia belum minum antibiotik → model salah besar.

**Aturan**: buang semua variabel yang diperbarui/dibuat **setelah** target terwujud.

### 7.2 Train-test contamination

Data validasi/test **ikut mempengaruhi preprocess**. Contoh: menjalankan imputer sebelum `train_test_split()`. Hasil: validasi bagus, deploy jelek. Bahaya besar saat feature engineering makin kompleks.

**Pencegahan**:
- Pisahkan data dulu, baru preprocess — **fit hanya di training**.
- Pakai scikit-learn **pipeline** (ini alasannya pipeline penting!).
- Dengan cross-validation, preprocess **wajib di dalam pipeline** (biar di-fit per fold).

### 7.3 Contoh deteksi target leakage (credit card)

Dataset aplikasi kartu kredit (1319 baris). Target `card` = aplikasi diterima (1) atau tidak (0). Model Random Forest + CV:

```python
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

my_pipeline = make_pipeline(RandomForestClassifier(n_estimators=100))
cv_scores = cross_val_score(my_pipeline, X, y, cv=5, scoring='accuracy')
# Accuracy: 0.98 — terlalu bagus, curiga! ★
```

Kita bandingkan fitur mencurigakan antar grup target:

```python
expenditures_cardholders = X.expenditure[y]
expenditures_noncardholders = X.expenditure[~y]

print('Fraction of those who did not receive a card and had no expenditures: %.2f' % ((expenditures_noncardholders == 0).mean()))
print('Fraction of those who received a card and had no expenditures: %.2f' % ((expenditures_cardholders == 0).mean()))
# 1.00 vs 0.02 → semua yang ditolak tidak punya pengeluaran, yang diterima 98% punya
```

**Bacaan**: `expenditure` = pengeluaran *di kartu yang diajukan* → cuma ada kalau kartu sudah disetujui → **target leakage**. `share` ikut di-drop karena dihitung dari `expenditure`. `active` dan `majorcards` dibuang karena mencurigakan ("lebih baik aman").

```python
potential_leaks = ['expenditure', 'share', 'active', 'majorcards']
X2 = X.drop(potential_leaks, axis=1)

cv_scores = cross_val_score(my_pipeline, X2, y, cv=5, scoring='accuracy')
# Accuracy: 0.83 — realistis. ★
```

**Hikmah**: akurasi 0.98 yang "bagus" itu palsu; model bocor malah bisa jauh lebih buruk dari 0.83 di dunia nyata. Skor yang terlalu bagus (bahkan sempurna) = tanda bahaya untuk diperiksa.

### 7.4 Latihan konsep (exercise)

- **Leather used** (Nike) → *tergantung*: kalau jumlah aktual yang dipakai baru tahu di akhir bulan → leakage; kalau sudah diputuskan di awal bulan → aman. Kalau pakai jumlah *pesanan* leather, aman asal pesanan leather terjadi sebelum prediksi.
- **Crypto** → tidak ada leakage (fitur tersedia saat prediksi), tapi akurasi <$1 menyesatkan: target yang benar adalah *perubahan harga*, bukan harga.
- **Surgeon infection rate** → berisiko **dua-duanya**: target leakage jika pasien yang kita prediksi ikut dihitung ke rate sang ahli bedah; train-test contamination jika rate dihitung memakai operasi dari test set. Solusi: hitung rate hanya dari operasi *sebelum* pasien tersebut.
- **Housing prices** → dari 4 fitur (luas rumah, **rata-rata harga jual tetangga**, lat/long, ada basement), yang bocor adalah **nomor 2**. Harga rumah lain di lingkungan dihitung *setelah* rumah kita terjual → pada prediksi, data itu belum ada. (Lat/long aman: tidak berubah dan tersedia.)

## Gotchas

- Imputer menghapus nama kolom → **wajib** kembalikan dengan `imputed_X_train.columns = X_train.columns`.
- Jangan `fit` imputer di data validasi/test — `fit` HANYA di data training (selain itu = leakage).
- `random_state=0` di course ini (Intro to ML memakai `1`) — selalu cek per course.
- Drop kolom pakai `axis=1`; drop baris (`dropna`) pakai `axis=0`.
- Kolom yang di-drop/diimpute harus **konsisten** antara train dan valid.
- `score_dataset()` dipakai untuk membandingkan pendekatan — MAE terkecil = menang.
- `LabelEncoder` **error** di kategori baru → buang kolom yang kategorinya beda antara train & valid, atau pakai `OneHotEncoder(handle_unknown='ignore')`.
- Pola kurangi-tambahkan DataFrames: `drop()` kolom objek → `concat()` kolom hasil encode → **jangan lupa kembalikan index** (`OH_cols_train.index = X_train.index`).
- Kolom kategori yang di encode harus konsisten bentuknya di train & valid.
- Pipeline mengelola fit/transform secara otomatis — jangan preprocess validasi/test secara manual saat sudah pakai pipeline (nanti dobel).
- `cross_val_score` memberi skor **negatif** MAE — kalikan `-1` supaya jadi MAE normal.
- Preprocess dalam cross-validation **harus di dalam pipeline**, biar di-fit per fold (kalau tidak = train-test contamination).
- Skor akurasi yang terlalu bagus (mis. 98%) = tanda curiga target leakage → periksa fitur mana yang baru diketahui setelah target terwujud.
- XGBoost: teks tutorial bilang default `learning_rate=0.1`, tapi notebook asli menunjukkan `0.3` — jangan hafal default, eksplisitkan saja.

## Referensi Parameter

Parameter yang muncul di course tapi tidak selalu dijelaskan detail:

| Parameter / Method | Arti |
|---|---|
| `SimpleImputer(strategy='mean')` | Isi NaN dengan rata-rata kolom (default) |
| `SimpleImputer(strategy='median')` | Isi dengan nilai tengah — lebih tahan outlier |
| `SimpleImputer(strategy='most_frequent')` | Isi dengan nilai yang paling sering muncul (untuk data kategori) |
| `SimpleImputer(strategy='constant')` | Isi dengan nilai tetap (lewat argumen `fill_value`) |
| `fit(X)` | Belajar statistik dari X (mis. nilai mean) — hanya di TRAIN |
| `transform(X)` | Terapkan hasil fit ke X — dipakai di valid/test |
| `fit_transform(X)` | `fit` + `transform` sekaligus — hanya di TRAIN |
| `random_state=n` | Benih acak supaya hasil bisa diulang; nilai n terserah, asal konsisten |
| `axis=0` | Beroperasi per **baris** (drop row, summary per kolom) |
| `axis=1` | Beroperasi per **kolom** (drop column) |
| `train_size` / `test_size` | Proporsi data untuk training / validasi (0.8 = 80%) |
| `subset=['kolom']` | Batasi `dropna` hanya melihat kolom tertentu |
| `n_estimators=n` | Jumlah tree di Random Forest (dari exercise, bukan teks) |
| `.isnull().any()` | True jika kolom punya ≥1 nilai kosong |
| `.copy()` | Salin DataFrame supaya operasi tidak mengubah data asli |
| `LabelEncoder()` | Ganti tiap nilai kategori dengan integer; perlu loop per kolom |
| `OrdinalEncoder()` | Label encoding sekaligus untuk banyak kolom (tutorial) |
| `OneHotEncoder(handle_unknown='ignore', sparse=False)` | One-hot; `handle_unknown='ignore'` mencegah error kategori baru; `sparse=False` menghasilkan DataFrame padat |
| `select_dtypes(exclude=['object'])` | Ambil kolom non-teks (drop kategorik) |
| `nunique()` | Jumlah nilai unik per kolom (untuk cek cardinality) |
| `set(X_train[col]) == set(X_valid[col])` | Cek kategori kolom konsisten antara train & valid |
| `pd.concat([df1, df2], axis=1)` | Gabungkan kolom dua DataFrame |
| `.unique()` | Daftar nilai unik sebuah kolom |
| `Pipeline(steps=[('nama1', step1), ('nama2', step2)])` | Rangkaian step; tiap step diberi nama opsional |
| `ColumnTransformer(transformers=[('nama', transformer, kolom)])` | Terapkan transformer berbeda ke grup kolom berbeda |
| `SimpleImputer(strategy='constant')` | Isi NaN dengan nilai tetap (default 0) — biasa untuk numerik di pipeline |
| `SimpleImputer(strategy='most_frequent')` | Isi NaN dengan nilai paling sering muncul — biasa untuk kategori |
| `my_pipeline.fit(X_train, y_train)` | Preprocess + latih model dalam satu panggilan |
| `my_pipeline.predict(X)` | Prediksi; X otomatis di-preprocess di dalam pipeline |
| `cross_val_score(pipe, X, y, cv=n, scoring='neg_mean_absolute_error')` | Skor CV; negatif karena konvensi sklearn "besar = baik" |
| `-1 * scores` | Balik jadi MAE positif |
| `scoring='accuracy'` | Metrik untuk klasifikasi (Data Leakage) |
| `XGBRegressor(n_estimators, learning_rate)` | Gradient boosting (XGBoost) |
| `early_stopping_rounds=n` | Hentikan training setelah n putaran skor validasi memburuk |
| `eval_set=[(X_valid, y_valid)]` | Data validasi untuk early stopping |
| `verbose=False` | Matikan log training |
| `pd.get_dummies(X)` | One-hot encoding cepat pakai pandas (XGBoost exercise) |
| `X_train.align(X_valid, join='left', axis=1)` | Samakan kolom antar DataFrame (XGBoost exercise) |
