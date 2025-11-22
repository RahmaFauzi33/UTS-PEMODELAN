from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from scipy.integrate import odeint

BASE_DIR = Path(__file__).resolve().parent
UMP_FILE = BASE_DIR / "UMP Indonesia 2018 - 2025.csv"
SIM_FILE = BASE_DIR / "hasil_simulasi_ump.csv"

app = Flask(__name__)


def _clean_ump_values(series: pd.Series) -> pd.Series:
    """Hilangkan karakter non-digit sebelum dikonversi ke float."""
    numeric = (
        series.astype(str)
        .str.replace(r"[^0-9]", "", regex=True)
        .replace("", pd.NA)
    )
    return pd.to_numeric(numeric, errors="coerce")


@lru_cache(maxsize=1)
def load_context() -> Dict[str, object]:
    """Siapkan seluruh data yang dibutuhkan template."""
    if not UMP_FILE.exists():
        raise FileNotFoundError(f"File data tidak ditemukan: {UMP_FILE}")
    if not SIM_FILE.exists():
        raise FileNotFoundError(f"File simulasi tidak ditemukan: {SIM_FILE}")

    raw_df = pd.read_csv(UMP_FILE, sep=";")
    year_columns = [col for col in raw_df.columns if col.isdigit()]

    long_df = raw_df.melt(
        id_vars=["Provinsi"],
        value_vars=year_columns,
        var_name="Year",
        value_name="UMP",
    )
    long_df["UMP"] = _clean_ump_values(long_df["UMP"])
    long_df = long_df.dropna(subset=["UMP"])
    long_df["Year"] = long_df["Year"].astype(int)

    yearly_avg = long_df.groupby("Year")["UMP"].mean().reset_index()
    yearly_avg["UMP"] = yearly_avg["UMP"].round(2)

    latest_year = int(yearly_avg["Year"].max())
    previous_year = latest_year - 1
    previous_value = yearly_avg.loc[yearly_avg["Year"] == previous_year, "UMP"]
    latest_value = yearly_avg.loc[yearly_avg["Year"] == latest_year, "UMP"].iloc[0]

    yoy_change = None
    if not previous_value.empty and previous_value.iloc[0] != 0:
        yoy_change = ((latest_value - previous_value.iloc[0]) / previous_value.iloc[0]) * 100

    top_provinces = (
        long_df[long_df["Year"] == latest_year]
        .sort_values("UMP", ascending=False)
        .head(5)
        .to_dict("records")
    )

    simulation_df = pd.read_csv(SIM_FILE)
    sim_sample = simulation_df.iloc[::15, :].copy()

    stats = {
        "num_provinces": long_df["Provinsi"].nunique(),
        "years_range": f"{int(long_df['Year'].min())} – {latest_year}",
        "latest_avg": latest_value,
        "yoy_change": yoy_change,
    }

    chart_years = yearly_avg["Year"].tolist()
    chart_values = (yearly_avg["UMP"] / 1_000_000).round(2).tolist()
    sim_points: List[Dict[str, float]] = [
        {
            "x": float(round(row["YearFraction"], 2)),
            "y": float(round(row["SimulatedUMP"] / 1_000_000, 2)),
        }
        for _, row in sim_sample.iterrows()
    ]

    return {
        "yearly_table": yearly_avg.to_dict("records"),
        "chart_years": chart_years,
        "chart_values": chart_values,
        "top_provinces": top_provinces,
        "simulation_points": sim_points,
        "stats": stats,
    }


def run_simulation(k: float, t_end: float, yearly_data: pd.DataFrame, provinsi: str = None) -> List[Dict[str, float]]:
    """Jalankan simulasi dynamic system dengan parameter yang diberikan.
    
    Args:
        k: Konstanta laju perubahan
        t_end: Tahun akhir proyeksi
        yearly_data: DataFrame dengan kolom Year dan UMP
        provinsi: Nama provinsi (None untuk rata-rata nasional)
    """
    if len(yearly_data) < 2:
        raise ValueError("Data tidak cukup untuk simulasi (minimal 2 data point)")
    
    slope, intercept = np.polyfit(yearly_data["Year"], yearly_data["UMP"], 1)
    
    def W_des(t):
        return intercept + slope * t
    
    def model(W, t, k):
        return k * (W_des(t) - W)
    
    t_start = float(yearly_data["Year"].min())
    latest_year = float(yearly_data["Year"].max())
    
    # Buat array tahun untuk simulasi (tiap tahun dari tahun terakhir data sampai t_end)
    years_to_simulate = np.arange(latest_year, t_end + 1, 1.0)
    
    # Untuk ODE solver, kita tetap butuh array kontinu untuk akurasi
    # Tapi kita akan mengambil hasil di tahun-tahun tertentu saja
    t_continuous = np.linspace(t_start, t_end, 300)
    W0 = yearly_data["UMP"].iloc[-1]
    
    W_sim_continuous = odeint(model, W0, t_continuous, args=(k,)).flatten()
    
    # Ambil nilai simulasi untuk tahun-tahun tertentu (per tahun)
    sim_points = []
    for year in years_to_simulate:
        # Cari index terdekat di array kontinu
        idx = np.argmin(np.abs(t_continuous - year))
        sim_value = W_sim_continuous[idx]
        sim_points.append({
            "x": float(year),
            "y": float(round(sim_value / 1_000_000, 2)),
        })
    
    return sim_points


@lru_cache(maxsize=1)
def get_provinces() -> List[str]:
    """Ambil daftar semua provinsi dari data."""
    if not UMP_FILE.exists():
        return []
    raw_df = pd.read_csv(UMP_FILE, sep=";")
    return sorted(raw_df["Provinsi"].dropna().unique().tolist())


@app.route("/")
def index():
    context = load_context()
    provinces = get_provinces()
    context["provinces"] = provinces
    return render_template("index.html", **context)


@app.route("/api/provinces", methods=["GET"])
def api_provinces():
    """API endpoint untuk mendapatkan daftar provinsi."""
    provinces = get_provinces()
    return jsonify({"provinces": provinces})


@app.route("/simulate", methods=["POST"])
def simulate():
    """Endpoint untuk menjalankan simulasi dengan parameter custom."""
    try:
        data = request.get_json()
        k = float(data.get("k", 0.5))
        t_end = float(data.get("t_end", 2030))
        provinsi = data.get("provinsi", None)
        
        # Validasi input
        if k <= 0 or k > 2:
            return jsonify({"error": "Parameter k harus antara 0.1 dan 2.0"}), 400
        if t_end < 2025 or t_end > 2050:
            return jsonify({"error": "Tahun akhir harus antara 2025 dan 2050"}), 400
        
        # Load data
        raw_df = pd.read_csv(UMP_FILE, sep=";")
        year_columns = [col for col in raw_df.columns if col.isdigit()]
        
        long_df = raw_df.melt(
            id_vars=["Provinsi"],
            value_vars=year_columns,
            var_name="Year",
            value_name="UMP",
        )
        long_df["UMP"] = _clean_ump_values(long_df["UMP"])
        long_df = long_df.dropna(subset=["UMP"])
        long_df["Year"] = long_df["Year"].astype(int)
        
        # Filter berdasarkan provinsi atau gunakan rata-rata nasional
        if provinsi and provinsi != "Rata-rata Nasional":
            province_data = long_df[long_df["Provinsi"] == provinsi].copy()
            if province_data.empty:
                return jsonify({"error": f"Provinsi '{provinsi}' tidak ditemukan"}), 400
            yearly_data = province_data.groupby("Year")["UMP"].mean().reset_index()
            label = provinsi
        else:
            yearly_data = long_df.groupby("Year")["UMP"].mean().reset_index()
            label = "Rata-rata Nasional"
        
        # Jalankan simulasi
        sim_points = run_simulation(k, t_end, yearly_data, provinsi)
        
        # Ambil data historis untuk chart
        historical_points = [
            {
                "x": float(row["Year"]),
                "y": float(round(row["UMP"] / 1_000_000, 2)),
            }
            for _, row in yearly_data.iterrows()
        ]
        
        # Hitung statistik hasil simulasi
        t_start = float(yearly_data["Year"].min())
        latest_year = float(yearly_data["Year"].max())
        
        # Nilai awal (tahun terakhir data)
        initial_value = float(yearly_data["UMP"].iloc[-1])
        
        # Nilai akhir simulasi
        final_value = sim_points[-1]["y"] * 1_000_000  # Convert back to IDR
        
        # Pertumbuhan total
        total_growth = ((final_value - initial_value) / initial_value) * 100
        
        # Pertumbuhan per tahun (rata-rata)
        years_projected = t_end - latest_year
        annual_growth = (total_growth / years_projected) if years_projected > 0 else 0
        
        # Hitung slope dan intercept untuk informasi tren
        slope, intercept = np.polyfit(yearly_data["Year"], yearly_data["UMP"], 1)
        
        # Nilai W_des di tahun akhir
        w_des_final = intercept + slope * t_end
        
        return jsonify({
            "simulation_points": sim_points,
            "historical_points": historical_points,
            "label": label,
            "statistics": {
                "initial_year": int(latest_year),
                "final_year": int(t_end),
                "initial_value": round(initial_value, 2),
                "final_value": round(final_value, 2),
                "initial_value_million": round(initial_value / 1_000_000, 2),
                "final_value_million": round(final_value / 1_000_000, 2),
                "total_growth_percent": round(total_growth, 2),
                "annual_growth_percent": round(annual_growth, 2),
                "years_projected": int(years_projected),
                "slope": round(slope, 2),
                "intercept": round(intercept, 2),
                "w_des_final": round(w_des_final, 2),
                "w_des_final_million": round(w_des_final / 1_000_000, 2),
            },
            "parameters": {
                "k": k,
                "t_end": t_end,
                "provinsi": label
            }
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

