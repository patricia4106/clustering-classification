"""Aplikasi UAS Machine Learning A13: DBSCAN (Wholesale) dan SVM (Car Evaluation)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

plt.style.use("dark_background")

# Path relatif terhadap lokasi app.py
DATA_DIR = Path(__file__).resolve().parent / "data"
FITUR_GROSIR = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
URUTAN = {
    "buying": ["low", "med", "high", "vhigh"],
    "maint": ["low", "med", "high", "vhigh"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
}
FITUR_MOBIL = list(URUTAN)
KELAS = ["unacc", "acc", "good", "vgood"]


def cari_file(*nama):
    """Kembalikan file pertama yang ada di folder data, atau None."""
    return next((DATA_DIR / n for n in nama if (DATA_DIR / n).is_file()), None)


# ---------------- Modul Clustering ----------------
def modul_clustering():
    st.header("Clustering DBSCAN: Wholesale Customers")
    st.caption("DBSCAN memproses data secara batch dan tidak bisa memprediksi satu data baru secara langsung. "
               "Data baru harus di-cluster ulang bersama data lain.")

    unggah = st.file_uploader("File CSV (kosongkan untuk data bawaan)", type="csv")
    sumber = unggah or cari_file("Wholesale customers data.csv", "Wholesale_customers_data.csv")
    if sumber is None:
        st.error(f"Data bawaan tidak ditemukan di {DATA_DIR}.")
        return
    try:
        df = pd.read_csv(sumber)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        st.error(f"CSV tidak bisa dibaca: {e}")
        return

    kurang = [c for c in FITUR_GROSIR if c not in df.columns]
    if kurang:
        st.error("Kolom wajib tidak ada: " + ", ".join(kurang))
        return
    angka = df[FITUR_GROSIR].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(angka).all(axis=1) & (angka >= 0).all(axis=1)
    if (~valid).any():
        st.warning(f"{(~valid).sum()} baris dibuang (kosong, bukan angka, atau negatif).")
    df = df[valid].copy()
    df[FITUR_GROSIR] = angka[valid]
    if len(df) < 3:
        st.error("Minimal diperlukan 3 baris data yang valid.")
        return

    st.sidebar.subheader("Parameter DBSCAN")
    eps = st.sidebar.slider("eps", 0.1, 3.0, 1.1, 0.05)
    min_samples = st.sidebar.slider("min_samples", 2, 30, 10)

    X = StandardScaler().fit_transform(np.log1p(df[FITUR_GROSIR]))
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    df["Cluster"] = labels
    inti = labels != -1
    n_cluster = len(set(labels[inti]))
    n_noise = int((~inti).sum())

    a, b, c = st.columns(3)
    a.metric("Jumlah cluster", n_cluster)
    b.metric("Noise (-1)", f"{n_noise} ({n_noise / len(df):.1%})")
    if 2 <= n_cluster < inti.sum():
        c.metric("Silhouette (tanpa noise)", f"{silhouette_score(X[inti], labels[inti]):.3f}")
    else:
        c.metric("Silhouette (tanpa noise)", "N/A")
        st.warning("Silhouette Score butuh minimal 2 cluster (noise tidak dihitung). Ubah eps atau min_samples.")

    st.subheader("Visualisasi PCA 2D")
    pca = PCA(n_components=2)
    titik = pca.fit_transform(X)
    var = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in sorted(set(labels)):
        m = labels == k
        gaya = {"c": "white", "marker": "x"} if k == -1 else {}
        ax.scatter(titik[m, 0], titik[m, 1], s=25, label="Noise" if k == -1 else f"Cluster {k}", **gaya)
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Rata-rata tiap cluster (-1 = noise)")
    ringkas = df.groupby("Cluster")[FITUR_GROSIR].mean().round(0)
    ringkas.insert(0, "jumlah", df["Cluster"].value_counts())
    st.dataframe(ringkas)

    # Channel dan Region hanya untuk interpretasi
    nama_kategori = {
        "Channel": {1: "Horeca", 2: "Retail"},
        "Region": {1: "Lisbon", 2: "Oporto", 3: "Lainnya"},
    }
    for kolom, nama in nama_kategori.items():
        if kolom in df.columns:
            st.markdown(f"**Cluster × {kolom}**")
            nilai = df[kolom].map(nama).fillna(df[kolom].astype(str))
            st.dataframe(pd.crosstab(df["Cluster"], nilai))


# ---------------- Modul Classification ----------------
@st.cache_resource
def latih_svm(path, waktu_ubah):
    """Latih sekali; dilatih ulang hanya jika file data berubah."""
    df = pd.read_csv(path, header=None, names=FITUR_MOBIL + ["class"], dtype=str)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FITUR_MOBIL], df["class"], test_size=0.2, random_state=42, stratify=df["class"]
    )
    # Encoder dan scaler di dalam Pipeline: hanya fit pada data latih
    model = Pipeline([
        ("encoder", OrdinalEncoder(categories=[URUTAN[f] for f in FITUR_MOBIL])),
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=100, gamma="scale", class_weight="balanced")),
    ]).fit(X_train, y_train)
    return model, len(X_train), y_test, model.predict(X_test)


def modul_classification():
    st.header("Classification SVM: Car Evaluation")
    path = cari_file("car_evaluation.csv")
    if path is None:
        st.error(f"File car_evaluation.csv tidak ditemukan di {DATA_DIR}.")
        return
    model, n_latih, y_test, y_pred = latih_svm(str(path), path.stat().st_mtime)

    a, b, c = st.columns(3)
    a.metric("Accuracy data uji", f"{accuracy_score(y_test, y_pred):.2%}")
    b.metric("Data latih", n_latih)
    c.metric("Data uji", len(y_test))
    st.caption("SVM RBF, C=100, data latih/uji 80/20, random_state=42")

    st.subheader("Confusion matrix")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred, labels=KELAS), annot=True, fmt="d",
                cmap="Blues", cbar=False, xticklabels=KELAS, yticklabels=KELAS, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Asli")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Prediksi satu mobil")
    label = {
        "buying": "Harga beli", "maint": "Biaya perawatan", "doors": "Jumlah pintu",
        "persons": "Kapasitas penumpang", "lug_boot": "Ukuran bagasi", "safety": "Keamanan",
    }
    with st.form("form_mobil"):
        kolom = st.columns(2)
        isian = {f: kolom[i % 2].selectbox(label[f], URUTAN[f]) for i, f in enumerate(FITUR_MOBIL)}
        kirim = st.form_submit_button("Prediksi")
    if kirim:
        hasil = model.predict(pd.DataFrame([isian]))[0]
        arti = {"unacc": "tidak layak", "acc": "cukup layak", "good": "baik", "vgood": "sangat baik"}
        st.success(f"Hasil prediksi: **{hasil}** ({arti[hasil]})")


def main():
    st.set_page_config(page_title="UAS ML A13", layout="wide")
    # Sembunyikan menu titik tiga (berisi ganti tema) dan tombol Deploy
    st.markdown(
        '<style>[data-testid="stMainMenu"], [data-testid="stAppDeployButton"] {display: none;}</style>',
        unsafe_allow_html=True,
    )
    st.sidebar.title("UAS ML A13")
    modul = st.sidebar.radio("Modul", ["Clustering", "Classification"])
    if modul == "Clustering":
        modul_clustering()
    else:
        modul_classification()


if __name__ == "__main__":
    main()