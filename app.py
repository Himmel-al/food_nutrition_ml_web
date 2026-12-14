from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_engine import predict_food, read_dataset, train_project

st.set_page_config(
    page_title="GiziPangan Indonesia | Machine Learning",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
DEFAULT_DATA = ROOT / "data" / "nutrition.csv"

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
      [data-testid="stMetric"] {background: rgba(120, 120, 120, 0.08); padding: 14px 16px; border-radius: 14px;}
      .hero {padding: 1.5rem 1.7rem; border: 1px solid rgba(120,120,120,.25); border-radius: 18px; margin-bottom: 1rem;}
      .muted {opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Menyiapkan model Machine Learning dari dataset...")
def load_and_train(csv_bytes: bytes):
    raw = read_dataset(csv_bytes)
    return train_project(raw)


st.sidebar.title("🥗 GiziPangan Indonesia")
st.sidebar.caption("Estimasi kalori • Profil gizi • Pemeriksaan data")

if DEFAULT_DATA.exists():
    data_bytes = DEFAULT_DATA.read_bytes()
    st.sidebar.success("Dataset ditemukan di aplikasi.")
    uploaded = st.sidebar.file_uploader("Ganti dataset (opsional)", type=["csv"])
    if uploaded is not None:
        data_bytes = uploaded.getvalue()
else:
    st.sidebar.warning("Dataset belum tersedia di folder aplikasi.")
    uploaded = st.sidebar.file_uploader("Unggah nutrition.csv untuk memulai", type=["csv"])
    if uploaded is None:
        st.title("GiziPangan Indonesia")
        st.markdown(
            "Aplikasi ini menggunakan dataset **Indonesian Food and Drink Nutrition Dataset**. "
            "Unggah berkas `nutrition.csv` yang diunduh dari Kaggle, atau letakkan berkas tersebut "
            "pada folder `data/` saat menjalankan aplikasi secara lokal."
        )
        st.link_button(
            "Buka dataset di Kaggle",
            "https://www.kaggle.com/datasets/anasfikrihanif/indonesian-food-and-drink-nutrition-dataset",
        )
        st.stop()
    data_bytes = uploaded.getvalue()

try:
    result = load_and_train(data_bytes)
except Exception as exc:
    st.error(f"Dataset tidak dapat diproses: {exc}")
    st.info("Pastikan CSV memiliki kolom name, calories, proteins, fat, dan carbohydrate.")
    st.stop()

page = st.sidebar.radio(
    "Navigasi",
    ["Beranda", "Estimasi Kalori", "Profil Gizi (K-Means)", "Eksplorasi Dataset", "Deteksi Anomali", "Evaluasi Model"],
)


def metric_table(df: pd.DataFrame, cols: list[str] | None = None):
    display = df.copy()
    if cols:
        display = display[cols]
    st.dataframe(display, use_container_width=True, hide_index=True)


df = result["data"]
eval_df = result["evaluation"]
rf_row = eval_df.loc[eval_df["Model"] == "Random Forest Regressor"].iloc[0]
atwater_row = eval_df.loc[eval_df["Model"] == "Baseline (Rumus Atwater)"].iloc[0]

if page == "Beranda":
    st.markdown(
        "<div class='hero'><h1>Memahami kandungan gizi pangan Indonesia</h1>"
        "<p class='muted'>Eksplorasi dataset TKPI, estimasi kalori dari makronutrien, "
        "pengelompokan profil gizi, dan peninjauan entri yang berpotensi tidak konsisten.</p></div>",
        unsafe_allow_html=True,
    )
    a, b, c, d = st.columns(4)
    a.metric("Data pangan", f"{len(df):,}")
    b.metric("Variabel utama", "4")
    c.metric("Makro > 100 g", f"{result['invalid_count']}")
    d.metric("Klaster K-Means", "4")

    st.subheader("Ringkasan kinerja estimasi kalori")
    x, y, z = st.columns(3)
    x.metric("Random Forest MAE", f"{rf_row['Test_MAE (kkal)']:.2f} kkal")
    y.metric("Random Forest R²", f"{rf_row['Test_R2']:.4f}")
    z.metric("Atwater MAE", f"{atwater_row['Test_MAE (kkal)']:.2f} kkal")
    st.caption(
        "Random Forest adalah model Machine Learning terbaik pada pengujian. "
        "Rumus Atwater tetap ditampilkan sebagai pembanding karena hasil uji pada dataset ini lebih baik."
    )

    st.subheader("Distribusi kandungan kalori")
    fig = px.histogram(df, x="calories", nbins=35, labels={"calories": "Kalori (kkal/100 g)"})
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Jumlah pangan pada setiap profil gizi")
    prof = result["cluster_profiles"].reset_index()
    prof["Profil"] = prof["cluster"].map(result["cluster_labels"])
    fig2 = px.bar(prof, x="Profil", y="Jumlah_Pangan", text="Jumlah_Pangan")
    fig2.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Profil gizi")
    st.plotly_chart(fig2, use_container_width=True)

    st.info("Catatan: hasil estimasi merupakan keluaran model pada data komposisi per 100 gram, bukan rekomendasi medis atau diet individual.")

elif page == "Estimasi Kalori":
    st.title("Estimasi Kalori Pangan")
    st.write("Masukkan jumlah makronutrien untuk setiap 100 gram bahan pangan.")
    with st.form("calorie_form"):
        col1, col2, col3 = st.columns(3)
        proteins = col1.number_input("Protein (g)", min_value=0.0, max_value=1000.0, value=5.0, step=0.1)
        fat = col2.number_input("Lemak (g)", min_value=0.0, max_value=1000.0, value=2.0, step=0.1)
        carbohydrate = col3.number_input("Karbohidrat (g)", min_value=0.0, max_value=1000.0, value=13.3, step=0.1)
        submitted = st.form_submit_button("Hitung estimasi", type="primary")

    if submitted:
        prediction = predict_food(result, proteins, fat, carbohydrate)
        if prediction["total_macro"] > 100:
            st.warning(
                f"Total makronutrien {prediction['total_macro']:.1f} g melebihi 100 g per 100 g bahan. "
                "Periksa kembali input karena nilai tersebut berpotensi tidak konsisten secara fisik."
            )
        c1, c2 = st.columns(2)
        c1.metric("Estimasi Random Forest", f"{prediction['random_forest']:.2f} kkal")
        c2.metric("Perhitungan Atwater", f"{prediction['atwater']:.2f} kkal")
        st.success(f"Profil K-Means: Klaster {prediction['cluster_id']} — {prediction['cluster_label']}.")
        st.caption("Nilai Random Forest berasal dari model yang dilatih ulang menggunakan seluruh data untuk penggunaan aplikasi. Atwater ditampilkan sebagai pembanding teoritis.")

    with st.expander("Bagaimana estimasi dihitung?"):
        st.write("Model Random Forest mempelajari hubungan protein, lemak, dan karbohidrat terhadap kalori dari dataset. Aplikasi juga menampilkan estimasi Atwater menggunakan faktor 4, 9, dan 4 kkal per gram.")

elif page == "Profil Gizi (K-Means)":
    st.title("Pengelompokan Profil Gizi")
    st.write("K-Means mengelompokkan pangan berdasarkan protein, lemak, dan karbohidrat yang distandardisasi.")
    profiles = result["cluster_profiles"].reset_index()
    profiles["Interpretasi"] = profiles["cluster"].map(result["cluster_labels"])
    metric_table(profiles.rename(columns={
        "cluster": "Klaster", "Jumlah_Pangan": "Jumlah Pangan", "Rata2_Kalori": "Rata-rata Kalori",
        "Rata2_Protein": "Rata-rata Protein", "Rata2_Lemak": "Rata-rata Lemak",
        "Rata2_Karbohidrat": "Rata-rata Karbohidrat",
    }))

    chosen = st.selectbox("Pilih profil untuk melihat contoh pangan", sorted(result["cluster_labels"].keys()), format_func=lambda x: f"Klaster {x} — {result['cluster_labels'][x]}")
    show = df[df["cluster"] == chosen][["name", "calories", *["proteins", "fat", "carbohydrate"]]].sort_values("calories", ascending=False)
    st.dataframe(show, use_container_width=True, hide_index=True)

    profile_long = profiles.melt(
        id_vars=["cluster", "Interpretasi"],
        value_vars=["Rata2_Protein", "Rata2_Lemak", "Rata2_Karbohidrat"],
        var_name="Makronutrien", value_name="Rata-rata (g/100 g)",
    )
    fig = px.bar(profile_long, x="Interpretasi", y="Rata-rata (g/100 g)", color="Makronutrien", barmode="group")
    fig.update_layout(height=400, xaxis_title="Profil gizi")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Label klaster merupakan interpretasi berdasarkan nilai rata-rata makronutrien, bukan kategori resmi dari TKPI.")

elif page == "Eksplorasi Dataset":
    st.title("Eksplorasi Dataset")
    query = st.text_input("Cari nama pangan")
    c1, c2 = st.columns(2)
    low_cal = c1.number_input("Kalori minimum", min_value=0.0, value=0.0, step=10.0)
    high_cal = c2.number_input("Kalori maksimum", min_value=0.0, value=float(df["calories"].max()), step=10.0)
    view = df.copy()
    if query:
        view = view[view["name"].str.contains(query, case=False, na=False)]
    view = view[view["calories"].between(low_cal, high_cal)]
    st.caption(f"Menampilkan {len(view):,} dari {len(df):,} data.")
    cols = ["name", "calories", "proteins", "fat", "carbohydrate", "cluster_label", "is_invalid_macro"]
    st.dataframe(view[cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Unduh data hasil filter (CSV)",
        data=view[cols].to_csv(index=False).encode("utf-8"),
        file_name="data_pangan_terfilter.csv",
        mime="text/csv",
    )

elif page == "Deteksi Anomali":
    st.title("Peninjauan Data yang Berpotensi Tidak Konsisten")
    st.warning("Penandaan bersifat indikatif dan bukan keputusan bahwa nilai pada sumber asli pasti salah.")
    invalid = df[df["is_invalid_macro"] == 1][["name", "calories", *["proteins", "fat", "carbohydrate"], "total_macro"]]
    st.subheader(f"Entri dengan total makronutrien di atas 100 g: {len(invalid)}")
    st.dataframe(invalid, use_container_width=True, hide_index=True)
    st.subheader(f"Top 1% residu absolut terbesar: {len(result['flagged'])} entri")
    st.write("Residu = kalori aktual − kalori prediksi Linear Regression.")
    st.dataframe(result["flagged"], use_container_width=True, hide_index=True)
    st.caption("Pada notebook progres, model Linear Regression dilatih pada data latih 80% lalu digunakan untuk menghitung residu seluruh baris. Karena sebagian baris merupakan data latih, daftar residu ini perlu diperlakukan sebagai penyaringan awal; evaluasi out-of-fold dapat digunakan untuk pemutakhiran.")

elif page == "Evaluasi Model":
    st.title("Evaluasi Model Machine Learning")
    st.subheader("Perbandingan pada data uji 20%")
    metric_table(eval_df)
    st.subheader("Validasi silang 5-fold pada data latih")
    metric_table(result["cv"])
    st.caption("Baris Rumus Atwater tidak masuk dalam tabel cross-validation karena formula tersebut dihitung langsung pada data latih, bukan dilatih ulang di setiap fold.")
    st.subheader("Metrik Rumus Atwater pada data latih")
    st.json(result["atwater_train_metrics"])

    st.subheader("Feature importance Random Forest")
    fi = result["feature_importance"].copy()
    fi["Persentase"] = fi["Feature Importance"] * 100
    fig = px.bar(fi, x="Fitur", y="Persentase", text=fi["Persentase"].round(2))
    fig.update_layout(height=330, yaxis_title="Feature importance (%)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Koefisien Linear Regression dan faktor Atwater")
    metric_table(result["coefficients"])

    st.subheader("Evaluasi K-Means (K=2 sampai K=8)")
    metric_table(result["cluster_evaluation"])

    st.subheader("Eksperimen tanpa 11 entri makronutrien >100 g")
    metric_table(result["clean_comparison"])

st.sidebar.divider()
st.sidebar.caption("Sumber data: Indonesian Food and Drink Nutrition Dataset (Kaggle), berbasis TKPI.")
st.sidebar.caption("Untuk pembelajaran dan eksplorasi data; bukan alat diagnosis atau rekomendasi medis.")
