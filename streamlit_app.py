"""
Streamlit version of AnthroHPK growth calculator

This app ports the core logic from the Gradio implementation to a Streamlit
interface. Users can input demographic information and anthropometric
measurements for children aged 0‑60 months and receive z-score calculations,
classification according to Indonesian Permenkes and WHO standards, as well
as smooth WHO growth curves for weight‑for‑age (WFA) and height‑for‑age (HFA).

The heavy lifting is performed with the `pygrowup` library. To approximate
WHO growth chart lines, the app numerically inverts the z‑score functions
using a bracketing algorithm and Brent‑D root solver. The resulting curves
are then interpolated with a monotonic cubic Hermite (PCHIP) spline and
sampled at a fine resolution so they render smoothly in Streamlit.

To run this app locally:
    streamlit run streamlit_app.py

The `requirements.txt` accompanying this file should list all needed
dependencies. On Streamlit Community Cloud you can point it to this file
directly as your app entry.
"""

import datetime
import math
from functools import lru_cache
from typing import List, Tuple, Dict, Optional

import numpy as np
import streamlit as st
from pygrowup import Calculator
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator
import matplotlib
import matplotlib.pyplot as plt

# Use Agg backend for reliable rendering within Streamlit
matplotlib.use('Agg')

# ---------------------------------------------------------------------------
# Setup WHO calculator
#
# The Calculator class encapsulates WHO growth standards. We disable CDC
# references and adjustments so that the z-scores match WHO references.
# ---------------------------------------------------------------------------

try:
    calc = Calculator(
        adjust_height_data=False,
        adjust_weight_scores=False,
        include_cdc=False,
    )
except Exception as e:
    # If initialization fails, provide a clear message later
    calc = None
    init_error = str(e)
else:
    init_error = None

# ---------------------------------------------------------------------------
# Utility functions for z-score and percentile conversion
# ---------------------------------------------------------------------------

def z_to_percentile(z: Optional[float]) -> Optional[float]:
    """Convert a z-score to a percentile.

    Returns None if z is None or NaN.
    """
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return None
    # Normal CDF for percentile
    from math import erf, sqrt
    return round((0.5 * (1.0 + erf(z / sqrt(2.0)))) * 100.0, 1)


def fmtz(z: Optional[float], nd: int = 2) -> str:
    """Format a z-score with a fixed number of decimals.

    Returns an em dash if z is None or NaN.
    """
    try:
        if z is None or (isinstance(z, float) and math.isnan(z)):
            return "—"
        return f"{z:.{nd}f}"
    except Exception:
        return "—"


def parse_date(s: str) -> Optional[datetime.date]:
    """Parse a date from YYYY-MM-DD or DD/MM/YYYY formats.

    Returns a date or None if parsing fails.
    """
    if not s or str(s).strip() == "":
        return None
    s = str(s).strip()
    try:
        parts = [int(p) for p in s.split("-")]
        if len(parts) == 3:
            return datetime.date(parts[0], parts[1], parts[2])
    except Exception:
        pass
    try:
        parts = [int(p) for p in s.split("/")]
        if len(parts) == 3:
            return datetime.date(parts[2], parts[1], parts[0])
    except Exception:
        pass
    return None


def age_months_from_dates(dob: datetime.date, dom: datetime.date) -> Tuple[Optional[float], Optional[int]]:
    """Compute age in months and days from two dates.

    Returns (months, days) or (None, None) if dom < dob.
    """
    delta = dom - dob
    days = delta.days
    if days < 0:
        return None, None
    months = days / 30.4375  # WHO standard: average days per month
    return months, days


def safe_float(x: Optional[str]) -> Optional[float]:
    """Safely convert a string to float; returns None if conversion fails."""
    if x is None or x == "" or str(x).strip() == "":
        return None
    try:
        return float(str(x).replace(",", "."))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Growth curve generation
#
# The following routines numerically invert the z-score functions provided by
# pygrowup to recover the anthropometric measurement (weight or height) that
# corresponds to a given z-score at a particular age. The bisection/bracketing
# algorithm is robust to missing or NaN values by expanding the search range.
# After computing values at monthly nodes, a PCHIP spline is used to produce
# smooth curves.
# ---------------------------------------------------------------------------

# Define plausible measurement ranges for bracketing (kg for weight, cm for length)
_BOUNDS: Dict[str, Tuple[float, float]] = {
    "wfa": (1.0, 30.0),    # Weight for age (kg)
    "hfa": (45.0, 120.0),   # Height/length for age (cm)
    "hcfa": (30.0, 55.0),   # Head circumference (cm)
}


def _bracket_and_solve(func, age_mo: float, sex: str, z_target: float, y_guess: Optional[float], y_min: float, y_max: float) -> Optional[float]:
    """Find y such that func(y, age_mo, sex) has z-score equal to z_target.

    This function attempts to bracket the root by expanding around an initial
    guess and then applies the Brent's method root finder. If bracketing fails,
    it falls back to scanning the interval and picking the closest value.
    """
    # g(y) = z(y) - z_target
    def g(y):
        try:
            z = func(y, age_mo, sex)
            if z is None or math.isnan(z):
                return float('nan')
            return z - z_target
        except Exception:
            return float('nan')

    # Initial bracket around guess
    if y_guess is None:
        lo = y_min
        hi = y_max
    else:
        lo = max(y_min, y_guess * 0.8)
        hi = min(y_max, y_guess * 1.2)
        lo = max(y_min, min(lo, y_max))
        hi = max(lo + 1e-6, min(hi, y_max))

    glo, ghi = g(lo), g(hi)

    # Expand bracket multiplicatively until we bracket the root or hit limit
    tries = 0
    while (math.isnan(glo) or math.isnan(ghi) or glo * ghi > 0) and tries < 15:
        lo = max(y_min, lo * 0.85)
        hi = min(y_max, hi * 1.15)
        glo, ghi = g(lo), g(hi)
        tries += 1

    # If still not bracketed, scan the interval and pick the closest
    if math.isnan(glo) or math.isnan(ghi) or glo * ghi > 0:
        grid = np.linspace(y_min, y_max, 120)
        closest = None
        best_diff = float('inf')
        for y in grid:
            gy = g(y)
            if not math.isnan(gy):
                diff = abs(gy)
                if diff < best_diff:
                    best_diff = diff
                    closest = y
        return closest

    # Solve using Brent's method
    try:
        root = brentq(lambda y: g(y), lo, hi, maxiter=100, xtol=1e-6)
        return float(root)
    except Exception:
        # Fall back to midpoint
        return (lo + hi) / 2.0


def _build_curve_over_age(func, sex: str, z_target: float, y_bounds: Tuple[float, float], ages: List[float], y0: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a growth curve for a given z-score across ages.

    The function uses the previous solved value as a starting guess for the
    current age to improve bracketing. The resulting discrete points are then
    interpolated with a PCHIP spline and sampled at 0.1 month intervals.
    """
    ys = []
    prev = y0
    for a in ages:
        y = _bracket_and_solve(func, a, sex, z_target, prev, y_bounds[0], y_bounds[1])
        if y is None:
            # If all else fails, use previous value or midpoint of bounds
            y = prev if prev is not None else (y_bounds[0] + y_bounds[1]) / 2.0
        ys.append(y)
        prev = y
    # Use PCHIP for smoothness and shape preservation
    p = PchipInterpolator(ages, ys)
    ages_hr = np.linspace(min(ages), max(ages), int((max(ages) - min(ages)) * 10) + 1)
    ys_hr = p(ages_hr)
    return ages_hr, ys_hr


@lru_cache(maxsize=128)
def who_curve(sex: str, index: str, z: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return a smooth WHO growth curve for a specified index and z-score.

    `index` must be one of "wfa" (weight-for-age), "hfa" (height-for-age),
    or "hcfa" (head circumference-for-age).
    """
    ages = list(np.arange(0.0, 60.0 + 1e-9, 1.0))  # monthly nodes from 0 to 60
    if index == "wfa":
        return _build_curve_over_age(calc.wfa, sex, z, _BOUNDS["wfa"], ages)
    elif index == "hfa":
        return _build_curve_over_age(calc.lhfa, sex, z, _BOUNDS["hfa"], ages)
    elif index == "hcfa":
        return _build_curve_over_age(calc.hcfa, sex, z, _BOUNDS["hcfa"], ages)
    else:
        raise ValueError(f"Unknown index: {index}")


# ---------------------------------------------------------------------------
# Classification functions according to Permenkes (Indonesia) and WHO
# ---------------------------------------------------------------------------

def permenkes_waz(z: Optional[float]) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Tidak diketahui"
    if z < -3:
        return "Gizi buruk (BB sangat kurang)"
    if z < -2:
        return "Gizi kurang"
    if z <= 1:
        return "BB normal"
    return "Risiko BB lebih"


def who_waz(z: Optional[float]) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Unknown"
    if z < -3:
        return "Severely underweight"
    if z < -2:
        return "Underweight"
    if z > 2:
        return "Possible risk of overweight"
    return "Normal"


def permenkes_haz(z: Optional[float]) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Tidak diketahui"
    if z < -3:
        return "Sangat pendek (stunting berat)"
    if z < -2:
        return "Pendek (stunting)"
    if z <= 3:
        return "Normal"
    return "Tinggi"


def who_haz(z: Optional[float]) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Unknown"
    if z < -3:
        return "Severely stunted"
    if z < -2:
        return "Stunted"
    if z > 3:
        return "Tall"
    return "Normal"


def permenkes_whz(z: Optional[float]) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Tidak diketahui"
    if z < -3:
        return "Gizi buruk (sangat kurus)"
    if z < -2:
        return "Gizi kurang (kurus)"
    if z <= 1:
        return "Gizi baik (normal)"
    if z <= 2:
        return "Risiko gizi lebih"
    if z <= 3:
        return "Gizi lebih"
    return "Obesitas"


def who_whz(z: Optional[float]) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Unknown"
    if z < -3:
        return "Severe wasting"
    if z < -2:
        return "Wasting"
    if z <= 2:
        return "Normal"
    if z <= 3:
        return "Overweight"
    return "Obesity"


def hcz_text(z: Optional[float]) -> Tuple[str, str]:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return ("Tidak diketahui", "Unknown")
    if z < -3:
        return ("Lingkar kepala sangat kecil", "Severe microcephaly")
    if z < -2:
        return ("Lingkar kepala di bawah normal", "Below normal")
    if z > 3:
        return ("Lingkar kepala sangat besar", "Severe macrocephaly")
    if z > 2:
        return ("Lingkar kepala di atas normal", "Above normal")
    return ("Normal", "Normal")


# ---------------------------------------------------------------------------
# Core computation for a single child
#
# This function computes z-scores for all relevant indices based on input
# measurements and age. It returns both the z-scores and classifications.
# ---------------------------------------------------------------------------

def compute_z_scores(
    sex_text: str,
    age_mode: str,
    dob_str: str,
    dom_str: str,
    age_months_input: float,
    weight_kg: float,
    height_cm: float,
    headcirc_cm: Optional[float],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, str]], Dict[str, Optional[float]], float, int]:
    """
    Compute z-scores, classifications, percentiles, and age metrics.

    Returns (z_scores, classifications, percentiles, age_months, age_days).
    """
    # Determine sex code used by pygrowup
    sex = 'M' if sex_text.lower().startswith('l') else 'F'

    # Compute age in months/days
    if age_mode == "Tanggal":
        dob = parse_date(dob_str)
        dom = parse_date(dom_str)
        if not dob or not dom or dom < dob:
            raise ValueError("Invalid date(s): ensure both dates are valid and measurement date is not earlier than birth date.")
        age_mo, age_days = age_months_from_dates(dob, dom)
        if age_mo is None:
            raise ValueError("Failed to compute age.")
    else:
        # Age provided directly in months
        age_mo = safe_float(age_months_input)
        if age_mo is None:
            raise ValueError("Age must be a valid number in months.")
        age_days = int(age_mo * 30.4375)

    # Cap age to WHO range [0, 60]
    age_mo = max(0.0, min(float(age_mo), 60.0))

    # Prepare measurements
    w = safe_float(weight_kg)
    h = safe_float(height_cm)
    hc = safe_float(headcirc_cm)
    if w is None or h is None:
        raise ValueError("Weight and height are required and must be valid numbers.")

    # Compute z-scores using pygrowup
    z_scores: Dict[str, float] = {}
    try:
        z_scores['waz'] = calc.wfa(w, age_mo, sex)
    except Exception:
        z_scores['waz'] = float('nan')
    try:
        z_scores['haz'] = calc.lhfa(h, age_mo, sex)
    except Exception:
        z_scores['haz'] = float('nan')
    try:
        z_scores['whz'] = calc.wfl(w, age_mo, sex, h)
    except Exception:
        z_scores['whz'] = float('nan')
    try:
        bmi = w / ((h / 100.0) ** 2)
        z_scores['baz'] = calc.bmifa(bmi, age_mo, sex)
    except Exception:
        z_scores['baz'] = float('nan')
    try:
        z_scores['hcz'] = calc.hcfa(hc, age_mo, sex) if hc is not None else float('nan')
    except Exception:
        z_scores['hcz'] = float('nan')

    # Classifications for both systems
    classifications: Dict[str, Dict[str, str]] = {
        'permenkes': {
            'waz': permenkes_waz(z_scores['waz']),
            'haz': permenkes_haz(z_scores['haz']),
            'whz': permenkes_whz(z_scores['whz']),
            'baz': permenkes_whz(z_scores['baz']),
            'hcz': hcz_text(z_scores['hcz'])[0],
        },
        'who': {
            'waz': who_waz(z_scores['waz']),
            'haz': who_haz(z_scores['haz']),
            'whz': who_whz(z_scores['whz']),
            'baz': who_whz(z_scores['baz']),
            'hcz': hcz_text(z_scores['hcz'])[1],
        }
    }

    # Percentiles
    percentiles = {k: z_to_percentile(z_scores[k]) for k in z_scores}

    return z_scores, classifications, percentiles, age_mo, age_days


# ---------------------------------------------------------------------------
# Plotting functions
#
# These functions create Matplotlib figures for the WFA and HFA growth charts
# using the smooth WHO curves. Plots are returned as figures which Streamlit
# can render with st.pyplot().
# ---------------------------------------------------------------------------

def plot_wfa(sex: str, z_waz: float, age: float, weight: float) -> plt.Figure:
    """Generate a Weight-for-Age chart for a given child."""
    sd_values = [-3, -2, -1, 0, 1, 2, 3]
    colors = {
        -3: ('#8B0000', '-'),
        -2: ('#DC143C', '-'),
        -1: ('#FF8C00', '--'),
         0: ('#228B22', '-'),
         1: ('#FF8C00', '--'),
         2: ('#DC143C', '-'),
         3: ('#8B0000', '-'),
    }
    # Compute curves
    curves = {}
    for z in sd_values:
        ages, vals = who_curve(sex, 'wfa', float(z))
        curves[z] = (ages, vals)
    fig, ax = plt.subplots(figsize=(9, 5))
    # Shaded regions
    ax.fill_between(curves[0][0], curves[-3][1], curves[-2][1], color='#FFE6E6', alpha=0.35, label='Gizi Buruk')
    ax.fill_between(curves[0][0], curves[-2][1], curves[-1][1], color='#FFEBCC', alpha=0.3, label='Gizi Kurang')
    ax.fill_between(curves[0][0], curves[-1][1], curves[1][1], color='#E8F5E9', alpha=0.4, label='Normal')
    ax.fill_between(curves[0][0], curves[1][1], curves[2][1], color='#FFF3CD', alpha=0.3, label='Risiko Lebih')
    ax.fill_between(curves[0][0], curves[2][1], curves[3][1], color='#F8D7DA', alpha=0.35, label='Gizi Lebih')
    # Plot SD lines
    for z in sd_values:
        ages, vals = curves[z]
        color, style = colors[z]
        lw = 2.0 if abs(z) in (0, 2) else 1.5
        ax.plot(ages, vals, color=color, linestyle=style, linewidth=lw, label=f"{z:+} SD" if z != 0 else 'Median')
    # Plot the child's point
    # Determine point color based on z-score
    if z_waz < -3 or z_waz > 3:
        point_color = '#8B0000'
    elif z_waz < -2 or z_waz > 2:
        point_color = '#DC143C'
    elif z_waz < -1 or z_waz > 1:
        point_color = '#FF8C00'
    else:
        point_color = '#228B22'
    ax.scatter([age], [weight], s=150, c=point_color, edgecolors='black', linewidths=1.5, zorder=5)
    # Vertical line
    ax.plot([age, age], [0, weight], linestyle='--', color='gray', linewidth=1.0, alpha=0.4)
    # Labels and aesthetics
    ax.set_xlabel('Usia (bulan)')
    ax.set_ylabel('Berat Badan (kg)')
    ax.set_title('Grafik Berat Badan menurut Umur (BB/U)')
    ax.set_xlim(0, 60)
    y_min = min([min(curve[1]) for curve in curves.values()])
    y_max = max([max(curve[1]) for curve in curves.values()])
    ax.set_ylim(max(0, y_min - 1), y_max + 1)
    # Legend; show only representative entries
    handles, labels = ax.get_legend_handles_labels()
    # Deduplicate legend labels
    uniq = {}
    for h, l in zip(handles, labels):
        if l not in uniq:
            uniq[l] = h
    ax.legend(uniq.values(), uniq.keys(), fontsize=7, ncol=3, frameon=True, edgecolor='black')
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
    return fig


def plot_hfa(sex: str, z_haz: float, age: float, height: float) -> plt.Figure:
    """Generate a Height-for-Age chart for a given child."""
    sd_values = [-3, -2, -1, 0, 1, 2, 3]
    colors = {
        -3: ('#8B0000', '-'),
        -2: ('#DC143C', '-'),
        -1: ('#FF8C00', '--'),
         0: ('#228B22', '-'),
         1: ('#FF8C00', '--'),
         2: ('#DC143C', '-'),
         3: ('#8B0000', '-'),
    }
    curves = {}
    for z in sd_values:
        ages, vals = who_curve(sex, 'hfa', float(z))
        curves[z] = (ages, vals)
    fig, ax = plt.subplots(figsize=(9, 5))
    # Shaded regions
    ax.fill_between(curves[0][0], curves[-3][1], curves[-2][1], color='#FFE6E6', alpha=0.35, label='Stunting berat')
    ax.fill_between(curves[0][0], curves[-2][1], curves[-1][1], color='#FFEBCC', alpha=0.3, label='Stunting')
    ax.fill_between(curves[0][0], curves[-1][1], curves[2][1], color='#E8F5E9', alpha=0.4, label='Normal')
    ax.fill_between(curves[0][0], curves[2][1], curves[3][1], color='#E3F2FD', alpha=0.3, label='Tinggi')
    # Plot SD lines
    for z in sd_values:
        ages, vals = curves[z]
        color, style = colors[z]
        lw = 2.0 if abs(z) in (0, 2) else 1.5
        ax.plot(ages, vals, color=color, linestyle=style, linewidth=lw, label=f"{z:+} SD" if z != 0 else 'Median')
    # Child point
    if z_haz < -3 or z_haz > 3:
        point_color = '#8B0000'
    elif z_haz < -2 or z_haz > 2:
        point_color = '#DC143C'
    elif z_haz < -1 or z_haz > 1:
        point_color = '#FF8C00'
    else:
        point_color = '#228B22'
    ax.scatter([age], [height], s=150, c=point_color, edgecolors='black', linewidths=1.5, zorder=5)
    ax.plot([age, age], [40, height], linestyle='--', color='gray', linewidth=1.0, alpha=0.4)
    ax.set_xlabel('Usia (bulan)')
    ax.set_ylabel('Panjang/Tinggi Badan (cm)')
    ax.set_title('Grafik Panjang/Tinggi menurut Umur (TB/U)')
    ax.set_xlim(0, 60)
    y_min = min([min(curve[1]) for curve in curves.values()])
    y_max = max([max(curve[1]) for curve in curves.values()])
    ax.set_ylim(max(40, y_min - 2), y_max + 2)
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, l in zip(handles, labels):
        if l not in uniq:
            uniq[l] = h
    ax.legend(uniq.values(), uniq.keys(), fontsize=7, ncol=3, frameon=True, edgecolor='black')
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
    return fig


# ---------------------------------------------------------------------------
# Streamlit user interface
#
# The `main` function defines the interactive layout. It collects user input,
# invokes the computation, and displays results and charts. Caching is used
# judiciously to avoid recomputation of curves across reruns.
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="AnthroHPK Growth Calculator", layout="centered")
    st.title("AnthroHPK – Kalkulator Status Gizi Anak (Streamlit)")
    st.markdown(
        """
        **WHO & Permenkes Growth Standards**

        Aplikasi ini menghitung z‑score dan klasifikasi status gizi anak usia 0‑60 bulan
        berdasarkan standar WHO (2006) dan Permenkes RI No. 2/2020. Masukkan data
        antropometri anak untuk melihat hasil skrining, grafik pertumbuhan, dan
        persentil.
        """
    )
    if init_error:
        st.error(f"Gagal memuat modul WHO: {init_error}")
        return

    # Sidebar for inputs
    st.sidebar.header("Data Anak")
    name_child = st.sidebar.text_input("Nama Anak (opsional)")
    name_parent = st.sidebar.text_input("Nama Orang Tua/Wali (opsional)")
    sex_text = st.sidebar.radio("Jenis Kelamin", options=["Laki-laki", "Perempuan"], index=0)

    # Age selection
    age_mode = st.sidebar.radio("Metode Input Usia", options=["Tanggal", "Usia (bulan)"], index=0)
    if age_mode == "Tanggal":
        today = datetime.date.today()
        dob = st.sidebar.date_input("Tanggal Lahir", value=today - datetime.timedelta(days=365))
        dom = st.sidebar.date_input("Tanggal Pengukuran", value=today)
        dob_str = dob.strftime("%Y-%m-%d")
        dom_str = dom.strftime("%Y-%m-%d")
        age_mo_input = 0.0
    else:
        dob_str = ""
        dom_str = ""
        age_mo_input = st.sidebar.number_input("Usia (bulan)", min_value=0.0, max_value=60.0, value=12.0, step=0.1)

    # Anthropometric inputs
    weight_kg = st.sidebar.number_input("Berat Badan (kg)", min_value=0.0, max_value=40.0, value=10.0, step=0.1)
    height_cm = st.sidebar.number_input("Panjang/Tinggi Badan (cm)", min_value=30.0, max_value=150.0, value=75.0, step=0.1)
    headcirc_cm = st.sidebar.number_input("Lingkar Kepala (cm, opsional)", min_value=20.0, max_value=60.0, value=45.0, step=0.1)

    st.sidebar.markdown("---")
    compute_btn = st.sidebar.button("Hitung Status Gizi")

    # Main output
    if compute_btn:
        try:
            z_scores, classifications, percentiles, age_mo, age_days = compute_z_scores(
                sex_text, age_mode, dob_str, dom_str, age_mo_input, weight_kg, height_cm, headcirc_cm
            )
        except Exception as e:
            st.error(str(e))
            return

        # Display demographics
        if name_child:
            st.subheader(f"👶 Data Anak: {name_child}")
        else:
            st.subheader("👶 Data Anak")
        col1, col2 = st.columns(2)
        col1.markdown(f"**Jenis Kelamin:** {sex_text}")
        col1.markdown(f"**Usia:** {age_mo:.1f} bulan (~{age_days} hari)")
        if name_parent:
            col2.markdown(f"**Orang Tua/Wali:** {name_parent}")
        col2.markdown(f"**Tanggal Pengukuran:** {dom_str if age_mode == 'Tanggal' else '—'}")

        # Display table of results
        st.markdown("### 📈 Hasil Z-Score & Kategori")
        result_data = []
        for key, label in [
            ('waz', 'WAZ (BB/U)'),
            ('haz', 'HAZ (TB/U)'),
            ('whz', 'WHZ (BB/TB)'),
            ('baz', 'BAZ (IMT/U)'),
            ('hcz', 'HCZ (LK/U)'),
        ]:
            z = z_scores.get(key)
            pct = percentiles.get(key)
            result_data.append(
                {
                    'Indeks': label,
                    'Z-score': fmtz(z),
                    'Persentil (%)': f"{pct}%" if pct is not None else "—",
                    'Permenkes': classifications['permenkes'][key],
                    'WHO': classifications['who'][key],
                }
            )
        # Display using streamlit table
        st.table(result_data)

        # Display charts
        st.markdown("### 📊 Grafik Pertumbuhan")
        # Weight-for-age chart
        fig_wfa = plot_wfa('M' if sex_text.lower().startswith('l') else 'F', z_scores['waz'], age_mo, weight_kg)
        st.pyplot(fig_wfa)
        # Height-for-age chart
        fig_hfa = plot_hfa('M' if sex_text.lower().startswith('l') else 'F', z_scores['haz'], age_mo, height_cm)
        st.pyplot(fig_hfa)

        # Narrative summary
        st.markdown("### 📝 Ringkasan")
        summary_lines = []
        # Summarize weight status
        status_waz = classifications['permenkes']['waz']
        status_haz = classifications['permenkes']['haz']
        status_whz = classifications['permenkes']['whz']
        if 'buruk' in status_waz.lower() or 'kurang' in status_waz.lower():
            summary_lines.append("- Berat badan di bawah normal. Perbaiki asupan gizi dan konsultasikan ke posyandu/puskesmas.")
        elif 'risiko' in status_waz.lower():
            summary_lines.append("- Berat badan sedikit di atas normal. Pantau asupan makanan dan aktivitas fisik.")
        else:
            summary_lines.append("- Berat badan sesuai usia.")
        # Summarize height status
        if 'pendek' in status_haz.lower():
            summary_lines.append("- Panjang/tinggi badan di bawah normal. Waspadai stunting dan konsultasi dengan tenaga kesehatan.")
        elif 'tinggi' in status_haz.lower():
            summary_lines.append("- Panjang/tinggi badan di atas normal. Tidak perlu khawatir, terus pantau pertumbuhan.")
        else:
            summary_lines.append("- Panjang/tinggi badan sesuai usia.")
        # Summarize WHZ
        if 'kurus' in status_whz.lower():
            summary_lines.append("- Berat menurut tinggi badan menunjukkan kekurangan berat. Perlu perbaikan gizi segera.")
        elif 'lebih' in status_whz.lower() or 'obesitas' in status_whz.lower():
            summary_lines.append("- Berat menurut tinggi badan menunjukkan kelebihan berat. Perhatikan pola makan dan aktivitas anak.")
        else:
            summary_lines.append("- Berat menurut tinggi badan sesuai proporsinya.")
        # Display summary
        for line in summary_lines:
            st.markdown(line)

        st.info("Hasil ini bersifat skrining edukatif dan bukan diagnosis medis. Untuk penilaian lebih lanjut, konsultasikan dengan tenaga kesehatan.")

    else:
        st.markdown(
            """
            Gunakan panel di samping untuk memasukkan data anak, lalu klik tombol **Hitung Status Gizi**.
            """
        )


if __name__ == '__main__':
    main()