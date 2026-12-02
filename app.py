
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

st.set_page_config(
    page_title="Uber Analytics",
    page_icon="🚕",
    layout="wide"
)

# -------------------- TASARIM --------------------

st.markdown("""
<style>
.stApp {
    background-color: #10131c;
    color: #ffffff;
}
[data-testid="stMetric"] {
    background-color: #1c2230;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30394b;
}
h1, h2, h3 {
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

# -------------------- VERİ --------------------


import os

@st.cache_data
def load_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "uber-raw-data-sep14.csv")

    df = pd.read_csv(csv_path)
    df["Date/Time"] = pd.to_datetime(df["Date/Time"], errors="coerce")
    df = df.dropna(subset=["Date/Time", "Lat", "Lon"])

    df["Day"] = df["Date/Time"].dt.day
    df["Hour"] = df["Date/Time"].dt.hour
    df["Weekday"] = df["Date/Time"].dt.dayofweek

    return df

data = load_data()



# -------------------- BAŞLIK --------------------

st.title("🚕 UBER ANALYTICS")
st.caption("Uber Trip Data | Time & Location Analysis")

st.divider()

# -------------------- FİLTRELER --------------------

st.sidebar.title("🔎 Filtreler")

day_min = int(data["Day"].min())
day_max = int(data["Day"].max())

selected_days = st.sidebar.slider(
    "Gün aralığı",
    day_min,
    day_max,
    (day_min, day_max)
)

hours = sorted(data["Hour"].unique())
selected_hours = st.sidebar.multiselect(
    "Saat seçimi",
    hours,
    default=hours
)

weekdays = sorted(data["Weekday"].unique())

selected_weekdays = st.sidebar.multiselect(
    "Haftanın günü",
    weekdays,
    default=weekdays
)

df = data[
    data["Day"].between(*selected_days)
    & data["Hour"].isin(selected_hours)
    & data["Weekday"].isin(selected_weekdays)
].copy()

if df.empty:
    st.warning("Seçilen filtrelere uygun veri bulunamadı.")
    st.stop()

# -------------------- KPI KARTLARI --------------------

peak_hour = int(df["Hour"].value_counts().idxmax())
peak_day = df["Weekday"].value_counts().idxmax()
total_locations = df[["Lon", "Lat"]].drop_duplicates().shape[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("🚕 Toplam Yolculuk", f"{len(df):,}")
col2.metric("🕒 En Yoğun Saat", f"{peak_hour}:00")
col3.metric("📅 En Yoğun Gün", str(peak_day))
col4.metric("📍 Farklı Konum", f"{total_locations:,}")

st.divider()

# -------------------- GRAFİK YARDIMCISI --------------------

def histogram_kde(series, title, xlabel):
    values = series.dropna().to_numpy()

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=values,
        name="Dağılım",
        opacity=0.75,
        marker_color="#f5a623",
        nbinsx=30
    ))

    if len(values) > 2 and np.std(values) > 0:
        kde = gaussian_kde(values)
        x_range = np.linspace(values.min(), values.max(), 200)
        bin_width = (values.max() - values.min()) / 30

        fig.add_trace(go.Scatter(
            x=x_range,
            y=kde(x_range) * len(values) * bin_width,
            mode="lines",
            name="KDE",
            line=dict(color="#00d4ff", width=3)
        ))

    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title="Yolculuk Sayısı",
        template="plotly_dark",
        height=400
    )

    return fig


# -------------------- 1. GÜN DAĞILIMI --------------------

st.subheader("📊 Zamansal Analiz")

col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(
        histogram_kde(df["Day"], "Günlere Göre Dağılım", "Gün"),
        use_container_width=True
    )

# -------------------- 2. SAAT DAĞILIMI --------------------

with col2:
    st.plotly_chart(
        histogram_kde(df["Hour"], "Saatlere Göre Dağılım", "Saat"),
        use_container_width=True
    )

# -------------------- 3. HAFTANIN GÜNLERİ --------------------

col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(
        histogram_kde(
            df["Weekday"],
            "Haftanın Günlerine Göre Dağılım",
            "Haftanın Günü"
        ),
        use_container_width=True
    )

# -------------------- 4. KORELASYON --------------------

with col2:
    corr = df.corr(numeric_only=True)

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        title="Değişkenler Arasındaki Korelasyon"
    )

    fig.update_layout(template="plotly_dark", height=400)

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 5. KONUMSAL DAĞILIM --------------------

st.subheader("📍 Konumsal Analiz")

fig = px.scatter(
    df,
    x="Lon",
    y="Lat",
    size="Day",
    color="Day",
    color_continuous_scale="Jet",
    opacity=0.4,
    title="Uber Yolculuklarının Konumsal Dağılımı",
    labels={
        "Lon": "Longitude",
        "Lat": "Latitude",
        "Day": "Gün"
    }
)

fig.update_layout(template="plotly_dark", height=600)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 6. HAFTANIN GÜNLERİ PIE --------------------

st.subheader("📅 Haftanın Günlerine Göre Yolculuklar")

weekday_counts = df["Weekday"].value_counts().sort_index()

fig = px.pie(
    values=weekday_counts.values,
    names=weekday_counts.index.astype(str),
    title="Uber Trips by Weekday",
    hole=0.35
)

fig.update_traces(textposition="inside", textinfo="percent+label")
fig.update_layout(template="plotly_dark")

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 7. SUNBURST --------------------

st.subheader("🌞 Gün ve Saat İlişkisi")

sunburst_data = df.copy()
sunburst_data["Weekday"] = sunburst_data["Weekday"].astype(str)
sunburst_data["Hour"] = sunburst_data["Hour"].astype(str)

fig = px.sunburst(
    sunburst_data,
    path=["Weekday", "Hour"],
    title="Uber Trips by Weekday and Hour"
)

fig.update_layout(template="plotly_dark", height=650)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 8. SANKEY --------------------

st.subheader("🔀 Günlerden Saatlere Yolculuk Akışı")

sankey_data = (
    df.groupby(["Weekday", "Hour"])
    .size()
    .reset_index(name="Count")
)

weekday_values = sorted(df["Weekday"].unique())
hour_values = sorted(df["Hour"].unique())

weekday_labels = [str(x) for x in weekday_values]
hour_labels = [str(x) for x in hour_values]

labels = weekday_labels + hour_labels

weekday_index = {value: i for i, value in enumerate(weekday_values)}
hour_index = {
    value: i + len(weekday_values)
    for i, value in enumerate(hour_values)
}

fig = go.Figure(go.Sankey(
    node=dict(
        label=labels,
        pad=20,
        thickness=20
    ),
    link=dict(
        source=[
            weekday_index[x]
            for x in sankey_data["Weekday"]
        ],
        target=[
            hour_index[x]
            for x in sankey_data["Hour"]
        ],
        value=sankey_data["Count"]
    )
))

fig.update_layout(
    title="Uber Trips: Weekday to Hour",
    template="plotly_dark",
    height=600
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 9. HEATMAP --------------------

st.subheader("🔥 Gün ve Saat Yoğunluk Haritası")

pivot_data = df.pivot_table(
    index="Weekday",
    columns="Hour",
    aggfunc="size",
    fill_value=0
)

fig = px.imshow(
    pivot_data,
    text_auto=True,
    color_continuous_scale="YlOrRd",
    labels={
        "x": "Hour",
        "y": "Weekday",
        "color": "Trips"
    },
    title="Uber Trips by Weekday and Hour"
)

fig.update_layout(template="plotly_dark", height=500)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 10. SAATLERE GÖRE ÇİZGİ --------------------

st.subheader("📈 Saatlik Yolculuk Sayısı")

hourly = df.groupby("Hour").size().reset_index(name="Trips")

fig = px.line(
    hourly,
    x="Hour",
    y="Trips",
    markers=True,
    title="Uber Trips by Hour"
)

fig.update_traces(line=dict(color="#00d4ff", width=3))

fig.update_layout(
    template="plotly_dark",
    xaxis_title="Saat",
    yaxis_title="Yolculuk Sayısı",
    height=450
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# -------------------- 11. HAFTANIN GÜNLERİ BAR --------------------

st.subheader("📊 Haftanın Günlerine Göre Yolculuk Sayısı")

weekday_bar = (
    df["Weekday"]
    .value_counts()
    .sort_index()
    .reset_index()
)

weekday_bar.columns = ["Weekday", "Trips"]

fig = px.bar(
    weekday_bar,
    x="Weekday",
    y="Trips",
    color="Trips",
    color_continuous_scale="Viridis",
    title="Uber Trips by Weekday"
)

fig.update_layout(
    template="plotly_dark",
    xaxis_title="Weekday (0=Monday, 6=Sunday)",
    yaxis_title="Number of Trips",
    height=450
)

st.plotly_chart(fig, use_container_width=True)

# -------------------- VERİ TABLOSU --------------------

st.divider()

with st.expander("📋 Veri Setini Görüntüle"):
    st.write(f"Filtrelenmiş veri sayısı: {len(df):,}")
    st.dataframe(df, use_container_width=True)

st.caption("Uber Analytics Dashboard | Data Visualization Project")
