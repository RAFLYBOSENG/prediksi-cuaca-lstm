from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objs as go
import plotly.utils
import json
import joblib
from tensorflow.keras.models import load_model
import os

# Inisialisasi Flask
app = Flask(__name__)

# Pastikan folder static ada
os.makedirs("static", exist_ok=True)

# Muat model dan scaler
model = load_model('models/lstm_model.h5')
scaler = joblib.load('models/scaler.pkl')

# === 🔹 Muat dan gabungkan dataset Train + Test ===
train_data = pd.read_csv('dataset/DailyDelhiClimateTrain.csv')
test_data = pd.read_csv('dataset/DailyDelhiClimateTest.csv')

# Gabungkan dua dataset jadi satu
data = pd.concat([train_data, test_data])

# Ubah kolom 'date' ke datetime dan set jadi index
data['date'] = pd.to_datetime(data['date'])
data.set_index('date', inplace=True)

# Ambil kolom suhu rata-rata
df = data[['meantemp']].copy()

def create_historical_chart():
    """Membuat grafik historis 60 hari terakhir dengan Plotly"""
    # Ambil 60 data terakhir
    last_60_days = df.tail(60)
    
    # Buat trace untuk data historis
    trace = go.Scatter(
        x=last_60_days.index,
        y=last_60_days['meantemp'],
        mode='lines+markers',
        name='Suhu Aktual',
        line=dict(color='#0077b6', width=3),
        marker=dict(size=6, color='#0077b6'),
        hovertemplate='<b>Tanggal:</b> %{x}<br><b>Suhu:</b> %{y:.2f}°C<extra></extra>'
    )
    
    # Layout grafik
    layout = go.Layout(
        title=dict(
            text='📈 Grafik Suhu Historis 60 Hari Terakhir',
            font=dict(size=18, color='#023e8a'),
            x=0.5
        ),
        xaxis=dict(
            title=dict(text='Tanggal', font=dict(size=14, color='#333')),
            tickfont=dict(size=12),
            gridcolor='lightgray',
            showgrid=True
        ),
        yaxis=dict(
            title=dict(text='Suhu (°C)', font=dict(size=14, color='#333')),
            tickfont=dict(size=12),
            gridcolor='lightgray',
            showgrid=True
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='x unified',
        margin=dict(l=50, r=50, t=80, b=50),
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='gray',
            borderwidth=1
        )
    )
    
    fig = go.Figure(data=[trace], layout=layout)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_prediction_chart(suhu_input, hasil_prediksi):
    """Membuat grafik prediksi dengan Plotly"""
    # Ambil 30 data terakhir untuk konteks
    last_30_days = df.tail(30)
    
    # Buat trace untuk data historis
    historical_trace = go.Scatter(
        x=last_30_days.index,
        y=last_30_days['meantemp'],
        mode='lines+markers',
        name='Suhu Aktual',
        line=dict(color='#0077b6', width=3),
        marker=dict(size=6, color='#0077b6'),
        hovertemplate='<b>Tanggal:</b> %{x}<br><b>Suhu:</b> %{y:.2f}°C<extra></extra>'
    )
    
    # Buat trace untuk input suhu hari ini
    input_trace = go.Scatter(
        x=[last_30_days.index[-1]],
        y=[suhu_input],
        mode='markers',
        name='Input Hari Ini',
        marker=dict(size=12, color='#ff6b35', symbol='circle'),
        hovertemplate='<b>Tanggal:</b> %{x}<br><b>Suhu Input:</b> %{y:.2f}°C<extra></extra>'
    )
    
    # Buat trace untuk prediksi besok
    prediction_trace = go.Scatter(
        x=[last_30_days.index[-1] + pd.Timedelta(days=1)],
        y=[hasil_prediksi],
        mode='markers',
        name='Prediksi Besok',
        marker=dict(size=12, color='#d62828', symbol='diamond'),
        hovertemplate='<b>Tanggal:</b> %{x}<br><b>Prediksi:</b> %{y:.2f}°C<extra></extra>'
    )
    
    # Buat garis penghubung dari input ke prediksi
    connection_trace = go.Scatter(
        x=[last_30_days.index[-1], last_30_days.index[-1] + pd.Timedelta(days=1)],
        y=[suhu_input, hasil_prediksi],
        mode='lines',
        name='Tren Prediksi',
        line=dict(color='#d62828', width=2, dash='dash'),
        showlegend=False,
        hovertemplate='<b>Tren Prediksi</b><extra></extra>'
    )
    
    # Layout grafik
    layout = go.Layout(
        title=dict(
            text='🔮 Grafik Prediksi Suhu dengan LSTM',
            font=dict(size=18, color='#023e8a'),
            x=0.5
        ),
        xaxis=dict(
            title=dict(text='Tanggal', font=dict(size=14, color='#333')),
            tickfont=dict(size=12),
            gridcolor='lightgray',
            showgrid=True
        ),
        yaxis=dict(
            title=dict(text='Suhu (°C)', font=dict(size=14, color='#333')),
            tickfont=dict(size=12),
            gridcolor='lightgray',
            showgrid=True
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='x unified',
        margin=dict(l=50, r=50, t=80, b=50),
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='gray',
            borderwidth=1
        )
    )
    
    fig = go.Figure(data=[historical_trace, input_trace, prediction_trace, connection_trace], layout=layout)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

@app.route('/')
def home():
    # Buat grafik historis 60 hari terakhir
    historical_chart = create_historical_chart()
    return render_template('index.html', historical_chart=historical_chart)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil input suhu dari pengguna
        suhu_input = float(request.form['suhu'])

        # Skala seluruh data historis
        scaled_data = scaler.transform(df.values)

        # Ambil 60 data terakhir untuk urutan LSTM
        timesteps = 60
        last_sequence = scaled_data[-timesteps:].flatten()

        # Ganti nilai terakhir dengan input suhu pengguna
        last_sequence[-1] = scaler.transform([[suhu_input]])[0][0]

        # Ubah ke bentuk [1, timesteps, 1]
        X_input = np.reshape(last_sequence, (1, timesteps, 1))

        # Prediksi suhu hari berikutnya
        pred_scaled = model.predict(X_input)
        hasil = scaler.inverse_transform(pred_scaled)[0][0]

        # === 🔹 VISUALISASI DENGAN PLOTLY ===
        # Buat grafik prediksi interaktif
        prediction_chart = create_prediction_chart(suhu_input, hasil)
        
        # Buat grafik historis 60 hari terakhir
        historical_chart = create_historical_chart()

        # === 🔹 FALLBACK MATPLOTLIB (untuk kompatibilitas) ===
        plt.figure(figsize=(12, 6))

        # Garis biru = seluruh data suhu aktual dari dataset
        plt.plot(df.index, df['meantemp'], label='Suhu Aktual (°C)', color='royalblue', linewidth=2)

        # Garis merah = prediksi 1 hari ke depan (setelah data terakhir)
        plt.plot([df.index[-1], df.index[-1] + pd.Timedelta(days=1)],
                 [df['meantemp'].iloc[-1], hasil],
                 'r--o', label='Prediksi Hari Berikutnya', color='red', linewidth=2, markersize=7)

        plt.title('Grafik Suhu Aktual vs Prediksi Hari Berikutnya (LSTM)',
                  fontsize=13, fontweight='bold', color='#023e8a')
        plt.xlabel('Tanggal')
        plt.ylabel('Suhu (°C)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Simpan plot ke folder static
        plot_path = 'static/plot.png'
        plt.savefig(plot_path)
        plt.close()

        # Kirim hasil ke template dengan Plotly charts
        return render_template(
            'result.html',
            prediksi=f"{hasil:.2f}",
            input_user=f"{suhu_input:.2f}",
            plot_url='/static/plot.png',
            prediction_chart=prediction_chart,
            historical_chart=historical_chart
        )

    except Exception as e:
        return render_template('index.html', error=str(e))


if __name__ == "__main__":
    app.run(debug=True)
