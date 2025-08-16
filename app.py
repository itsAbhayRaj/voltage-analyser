from flask import Flask, request, jsonify, send_file, render_template, send_from_directory
import io
import pandas as pd
import numpy as np
import matplotlib
from scipy.signal import argrelextrema
matplotlib.use('Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
import os
import uuid
import logging
from datetime import datetime, timedelta

# Configure matplotlib for better compatibility
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# Configure logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

app = Flask(__name__)

# Limit uploads to 50 MB by default
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

# Create static folder for charts if it doesn't exist
if not os.path.exists('static'):
    os.makedirs('static')
if not os.path.exists('static/charts'):
    os.makedirs('static/charts')

# ---------- Helper utilities for robust parsing and choices ----------

def choose_voltage_column(df: pd.DataFrame, candidates=('Voltage', 'Values')) -> pd.DataFrame:
    for c in candidates:
        if c in df.columns:
            if c != 'Voltage':
                df = df.rename(columns={c: 'Voltage'})
            return df
    raise ValueError(f"Voltage column not found in {df.columns.tolist()}")


def parse_timestamps(df: pd.DataFrame,
                     ts_candidates=("Timestamp", "Time", "DateTime", "datetime"),
                     try_formats=("%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M")) -> pd.DataFrame:
    ts_col = None
    for c in ts_candidates:
        if c in df.columns:
            ts_col = c
            break
    if ts_col is None:
        raise ValueError(f"No timestamp column found among candidates: {ts_candidates}")

    # If already datetime dtype
    if np.issubdtype(df[ts_col].dtype, np.datetime64):
        df = df.rename(columns={ts_col: 'Timestamp'})
        return df

    df = df.copy()
    parsed_any = False
    # Try specific formats first
    for fmt in try_formats:
        parsed = pd.to_datetime(df[ts_col], format=fmt, errors='coerce')
        if parsed.notna().sum() > 0:
            df[ts_col] = parsed
            parsed_any = True
            break

    # If still problematic, try generic parsing
    if not parsed_any or df[ts_col].isna().any():
        df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce', infer_datetime_format=True)

    na_count = df[ts_col].isna().sum()
    if na_count:
        log.warning("%d timestamps could not be parsed and will be dropped.", na_count)
        df = df.dropna(subset=[ts_col])
    if df.empty:
        raise ValueError("No valid timestamps after parsing.")

    df = df.rename(columns={ts_col: 'Timestamp'})
    return df


def compute_median_sampling_interval_seconds(df: pd.DataFrame) -> float:
    diffs = df['Timestamp'].diff().dt.total_seconds().dropna()
    if diffs.empty:
        return float('nan')
    return float(diffs.median())


def sensible_order_from_interval(df: pd.DataFrame, target_seconds: int = 3600) -> int:
    med = compute_median_sampling_interval_seconds(df)
    if np.isnan(med) or med <= 0:
        return 1
    order = int(round(target_seconds / med))
    return max(1, order)


# ---------- Rewritten robust functions ----------

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = choose_voltage_column(df)
    df = parse_timestamps(df)

    # Ensure Voltage numeric
    df['Voltage'] = pd.to_numeric(df['Voltage'], errors='coerce')
    na_voltage = df['Voltage'].isna().sum()
    if na_voltage:
        log.warning("%d non-numeric Voltage rows removed.", na_voltage)
        df = df.dropna(subset=['Voltage'])

    df = df.sort_values('Timestamp').reset_index(drop=True)
    log.info("Prepared dataframe: %d rows, time %s -> %s", len(df), df['Timestamp'].min(), df['Timestamp'].max())
    return df[['Timestamp', 'Voltage']].copy()


def find_turning_points(df: pd.DataFrame,
                        method: str = 'argrelextrema',
                        order: int | None = None,
                        smooth_window: int | None = None,
                        direction_min_gap_seconds: int = 60):
    df0 = df.reset_index(drop=True).copy()
    if smooth_window and smooth_window > 1:
        df0['Voltage_sm'] = df0['Voltage'].rolling(window=smooth_window, center=True, min_periods=1).median()
        data = df0['Voltage_sm'].values
    else:
        data = df0['Voltage'].values

    if method == 'argrelextrema':
        if order is None:
            order = sensible_order_from_interval(df0, target_seconds=3600)
        peaks_idx = argrelextrema(data, np.greater, order=order)[0]
        lows_idx = argrelextrema(data, np.less, order=order)[0]
    elif method == 'direction':
        peaks_idx = []
        lows_idx = []
        for i in range(1, len(data)-1):
            prev_diff = data[i] - data[i-1]
            next_diff = data[i+1] - data[i]
            if prev_diff > 0 and next_diff < 0:
                peaks_idx.append(i)
            if prev_diff < 0 and next_diff > 0:
                lows_idx.append(i)
        peaks_idx = np.array(peaks_idx, dtype=int)
        lows_idx = np.array(lows_idx, dtype=int)
    else:
        raise ValueError("method must be 'argrelextrema' or 'direction'")

    def build_df(idx_array):
        if len(idx_array) == 0:
            return pd.DataFrame(columns=['Timestamp','Voltage'])
        rows = df0.iloc[idx_array][['Timestamp','Voltage']].reset_index(drop=True)
        if not rows.empty and direction_min_gap_seconds > 0:
            keep = []
            last_ts = None
            for _, r in rows.iterrows():
                ts = r['Timestamp']
                if last_ts is None or (ts - last_ts).total_seconds() >= direction_min_gap_seconds:
                    keep.append(r)
                    last_ts = ts
            if keep:
                return pd.DataFrame(keep).reset_index(drop=True)
            else:
                return pd.DataFrame(columns=['Timestamp','Voltage'])
        return rows

    peaks_df = build_df(peaks_idx)
    lows_df = build_df(lows_idx)
    return peaks_df, lows_df


def moving_average_5D(df: pd.DataFrame) -> pd.DataFrame:
    ts = df.set_index('Timestamp').sort_index()
    try:
        ma = ts['Voltage'].rolling('5D').mean()
        result = ma.reset_index().rename(columns={'Voltage': 'MA_5D'})
        if 'MA_5D' not in result.columns:
            result.columns = ['Timestamp', 'MA_5D']
        return result
    except Exception:
        hourly = ts['Voltage'].resample('H').mean().interpolate(limit_direction='both')
        ma_hourly = hourly.rolling(window=5*24, min_periods=1).mean()
        return ma_hourly.reset_index().rename(columns={'Voltage': 'MA_5D'})


def find_downward_accel_points(df: pd.DataFrame,
                               peaks_df: pd.DataFrame,
                               lows_df: pd.DataFrame,
                               slope_change_threshold_factor: float = 1.0,
                               min_slope_magnitude: float | None = None) -> pd.DataFrame:
    out = []
    df0 = df.reset_index(drop=True).copy()
    # create seconds column safely
    df0['t_seconds'] = (df0['Timestamp'].astype('int64') // 10**9)

    for i in range(len(peaks_df)):
        peak_time = peaks_df.iloc[i]['Timestamp']
        lows_after = lows_df[lows_df['Timestamp'] > peak_time]
        if lows_after.empty:
            continue
        low_time = lows_after.iloc[0]['Timestamp']

        cycle_mask = (df0['Timestamp'] >= peak_time) & (df0['Timestamp'] <= low_time)
        cycle = df0[cycle_mask].copy()
        if len(cycle) < 3:
            continue

        cycle['dt'] = cycle['t_seconds'].diff()
        cycle['dV'] = cycle['Voltage'].diff()
        cycle = cycle[cycle['dt'] > 0].copy()
        if cycle.empty:
            continue
        cycle['slope'] = cycle['dV'] / cycle['dt']
        cycle['slope_change'] = cycle['slope'].diff() / cycle['dt']

        if min_slope_magnitude is not None:
            cycle = cycle[cycle['slope'].abs() >= min_slope_magnitude]
            if cycle.empty:
                continue

        std_sc = cycle['slope_change'].std()
        if pd.isna(std_sc) or std_sc == 0:
            std_sc = abs(cycle['slope_change']).replace(0, np.nan).median()
            if pd.isna(std_sc):
                std_sc = 1e-9

        threshold = -abs(slope_change_threshold_factor) * std_sc
        accel_rows = cycle[cycle['slope_change'] < threshold]
        if not accel_rows.empty:
            first = accel_rows.iloc[0]
            out.append({
                'Timestamp': first['Timestamp'],
                'Voltage': first['Voltage'],
                'peak_time': peak_time,
                'low_time': low_time,
                'slope': first['slope'],
                'slope_change': first['slope_change']
            })

    if not out:
        return pd.DataFrame(columns=['Timestamp','Voltage','peak_time','low_time','slope','slope_change'])
    return pd.DataFrame(out).sort_values('Timestamp').reset_index(drop=True)


# ---------- Chart utilities updated to avoid collisions & cleanup ----------

def _unique_chart_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}.png"


def _cleanup_old_charts(folder: str = 'static/charts', older_than_hours: int = 24):
    cutoff = datetime.utcnow() - timedelta(hours=older_than_hours)
    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        try:
            mtime = datetime.utcfromtimestamp(os.path.getmtime(path))
            if mtime < cutoff:
                os.remove(path)
                log.info("Removed old chart: %s", path)
        except Exception as e:
            log.exception("Error cleaning file %s: %s", path, e)


def generate_charts(df: pd.DataFrame, peaks_df: pd.DataFrame, lows_df: pd.DataFrame, accel_df: pd.DataFrame, timestamp: str):
    try:
        log.info("Starting chart generation for timestamp: %s", timestamp)

        # Ensure some cleanup (best-effort)
        try:
            _cleanup_old_charts(older_than_hours=48)
        except Exception:
            pass

        # Chart 1: Voltage with 5-Day Moving Average
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(df['Timestamp'], df['Voltage'], label='Original Values', alpha=0.6)

        ma5 = moving_average_5D(df)
        if not ma5.empty:
            ax1.plot(ma5['Timestamp'], ma5['MA_5D'], label='5-Day Moving Average', linewidth=2, linestyle='--')

        ax1.set_xlabel('Timestamp')
        ax1.set_ylabel('Voltage (V)')
        ax1.set_title('Voltage with 5-Day Moving Average')
        ax1.legend()
        ax1.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()

        voltage_ma_path = os.path.join('static', 'charts', _unique_chart_name('voltage_ma'))
        fig1.savefig(voltage_ma_path, dpi=300, bbox_inches='tight')
        plt.close(fig1)
        log.info('Saved voltage chart to: %s', voltage_ma_path)

        # Chart 2: Peaks and Lows
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(df['Timestamp'], df['Voltage'], label='Voltage', alpha=0.6)
        if not peaks_df.empty:
            ax2.scatter(peaks_df['Timestamp'], peaks_df['Voltage'], marker='^', s=50, label='Peaks', zorder=5)
        if not lows_df.empty:
            ax2.scatter(lows_df['Timestamp'], lows_df['Voltage'], marker='v', s=50, label='Lows', zorder=5)
        ax2.set_xlabel('Timestamp')
        ax2.set_ylabel('Voltage (V)')
        ax2.set_title('Local Peaks and Lows')
        ax2.legend()
        ax2.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()

        peaks_lows_path = os.path.join('static', 'charts', _unique_chart_name('peaks_lows'))
        fig2.savefig(peaks_lows_path, dpi=300, bbox_inches='tight')
        plt.close(fig2)
        log.info('Saved peaks/lows chart to: %s', peaks_lows_path)

        # Chart 3: Downward Acceleration Points
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        ax3.plot(df['Timestamp'], df['Voltage'], label='Voltage', alpha=0.6)
        if not accel_df.empty:
            ax3.scatter(accel_df['Timestamp'], accel_df['Voltage'], s=80, marker='D', label='Downward Acceleration', zorder=5)
        ax3.set_xlabel('Timestamp')
        ax3.set_ylabel('Voltage (V)')
        ax3.set_title('Downward Acceleration Points')
        ax3.legend()
        ax3.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()

        acceleration_path = os.path.join('static', 'charts', _unique_chart_name('acceleration'))
        fig3.savefig(acceleration_path, dpi=300, bbox_inches='tight')
        plt.close(fig3)
        log.info('Saved acceleration chart to: %s', acceleration_path)

        return {
            'voltage_ma': voltage_ma_path.replace('static', '/static', 1),
            'peaks_lows': peaks_lows_path.replace('static', '/static', 1),
            'acceleration': acceleration_path.replace('static', '/static', 1)
        }
    except Exception as e:
        log.exception('Error generating charts: %s', e)
        return {}


# ---------- Flask routes (mostly unchanged) ----------

@app.route('/analyze', methods=['POST'])
def analyze():
    f = request.files.get('file')
    if not f:
        return jsonify({'error': "Upload a file with form field name 'file'."}), 400

    try:
        df = pd.read_csv(f)
        log.info('Successfully read CSV file with %d rows', len(df))
    except Exception:
        try:
            f.seek(0)
            df = pd.read_excel(f)
            log.info('Successfully read Excel file with %d rows', len(df))
        except Exception as e:
            log.exception('Failed to read file: %s', e)
            return jsonify({'error': f'Failed to read file: {e}'}), 400

    try:
        df = prepare_dataframe(df)
    except Exception as e:
        log.exception('Error preparing dataframe: %s', e)
        return jsonify({'error': str(e)}), 400

    try:
        # Compute outputs using improved logic
        order_for_peaks = sensible_order_from_interval(df, target_seconds=3600)
        peaks_df, lows_df = find_turning_points(df, method='argrelextrema', order=order_for_peaks, smooth_window=3)
        accel_df = find_downward_accel_points(df, peaks_df, lows_df)
        below20 = df[df['Voltage'] < 20][['Timestamp', 'Voltage']].reset_index(drop=True)
        ma5d = moving_average_5D(df)

        log.info('Analysis completed: %d peaks, %d lows, %d acceleration points', len(peaks_df), len(lows_df), len(accel_df))

        # Generate charts
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        chart_paths = generate_charts(df, peaks_df, lows_df, accel_df, timestamp)

        # Summary stats
        try:
            summary = {
                'count': int(df['Voltage'].count()),
                'min': float(df['Voltage'].min()),
                'max': float(df['Voltage'].max()),
                'mean': float(df['Voltage'].mean()),
                'start': df['Timestamp'].min().isoformat() if not df['Timestamp'].empty else None,
                'end': df['Timestamp'].max().isoformat() if not df['Timestamp'].empty else None
            }
        except Exception as e:
            log.exception('Error creating summary: %s', e)
            summary = {'count': 0, 'min': 0.0, 'max': 0.0, 'mean': 0.0, 'start': None, 'end': None}

        def clean_dataframe_for_json(df_in):
            if df_in.empty:
                return []
            cleaned_df = df_in.where(pd.notna(df_in), None)
            return cleaned_df.to_dict(orient='records')

        return jsonify({
            'summary': summary,
            'raw_data': clean_dataframe_for_json(df),
            'peaks': clean_dataframe_for_json(peaks_df),
            'lows': clean_dataframe_for_json(lows_df),
            'downward_acceleration_points': clean_dataframe_for_json(accel_df),
            'voltage_below_20': clean_dataframe_for_json(below20),
            'ma_5d_head': clean_dataframe_for_json(ma5d.head(10)),
            'charts': chart_paths
        })

    except Exception as e:
        log.exception('Error during analysis: %s', e)
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/report', methods=['POST'])
def report():
    f = request.files.get('file')
    if not f:
        return jsonify({'error': "Upload a file with form field name 'file'."}), 400

    try:
        df = pd.read_csv(f)
    except Exception:
        try:
            f.seek(0)
            df = pd.read_excel(f)
        except Exception as e:
            log.exception('Failed to read file in report: %s', e)
            return jsonify({'error': f'Failed to read file: {e}'}), 400

    try:
        df = prepare_dataframe(df)
    except Exception as e:
        log.exception('Error preparing dataframe for report: %s', e)
        return jsonify({'error': str(e)}), 400

    peaks_df, lows_df = find_turning_points(df, method='argrelextrema', order=sensible_order_from_interval(df, 3600), smooth_window=3)
    accel_df = find_downward_accel_points(df, peaks_df, lows_df)
    below20 = df[df['Voltage'] < 20][['Timestamp', 'Voltage']].reset_index(drop=True)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter', datetime_format='yyyy-mm-dd hh:mm:ss') as writer:
        df_clean = df.fillna('')
        peaks_df_clean = peaks_df.fillna('') if not peaks_df.empty else peaks_df
        lows_df_clean = lows_df.fillna('') if not lows_df.empty else lows_df
        accel_df_clean = accel_df.fillna('') if not accel_df.empty else accel_df
        below20_clean = below20.fillna('') if not below20.empty else below20

        df_clean.to_excel(writer, sheet_name='Raw', index=False)
        peaks_df_clean.to_excel(writer, sheet_name='Local Peaks', index=False)
        lows_df_clean.to_excel(writer, sheet_name='Local Lows', index=False)
        accel_df_clean.to_excel(writer, sheet_name='Downward Accel', index=False)
        below20_clean.to_excel(writer, sheet_name='Voltage<20', index=False)

    output.seek(0)
    return send_file(output, as_attachment=True,
                     download_name='Voltage_Analysis_Report.xlsx',
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


@app.route('/test', methods=['GET'])
def test():
    return jsonify({'status': 'ok', 'message': 'Flask app is running', 'timestamp': datetime.utcnow().isoformat(), 'static_folder': app.static_folder, 'charts_folder': 'static/charts'})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/static/charts/<path:filename>')
def serve_chart(filename):
    return send_from_directory('static/charts', filename)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
