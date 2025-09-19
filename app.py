import os
import numpy as np
from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
from flask_cors import CORS
import datetime # Import modul datetime

app = Flask(__name__)
CORS(app)

# Konfigurasi Database SQLite
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///history.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

app.config['UPLOAD_FOLDER'] = 'static/uploaded'

# Definisi Model Database
class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    kelas = db.Column(db.String(50), nullable=False)
    solusi = db.Column(db.Text, nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    tingkat_penyakit = db.Column(db.String(50), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.now)

# Load model
model = load_model('model/model.h5')

# Daftar kelas dan solusi
class_names = ['ea', 'healthy', 'leaf curl', 'leaf spot', 'whitefly', 'yellowish', 'another_class']

solusi_dict = {
    'healthy': (
        "Daun cabai dalam kondisi sehat dan tidak menunjukkan gejala penyakit. "
        "Pertahankan kebersihan lahan, rotasi tanaman, dan penyiraman yang konsisten untuk mencegah timbulnya penyakit. "
        "Lanjutkan pemantauan rutin serta pemberian nutrisi seimbang guna memastikan pertumbuhan optimal tanaman."
    ),
    'leaf curl': (
        "Gejala ini umumnya disebabkan oleh infeksi virus seperti Tomato Leaf Curl Virus (ToLCV) yang disebarkan oleh vektor kutu kebul. "
        "Lakukan pengendalian vektor dengan insektisida sistemik berbahan aktif imidakloprid atau gunakan perangkap kuning. "
        "Singkirkan tanaman yang terinfeksi berat untuk mencegah penyebaran lebih lanjut, dan gunakan varietas tahan virus jika tersedia."
    ),
    'leaf spot': (
        "Penyakit bercak daun biasanya disebabkan oleh infeksi jamur seperti Cercospora capsici atau bakteri seperti Xanthomonas. "
        "Perbaiki sirkulasi udara dengan menjarangkan tanaman, hindari penyiraman dari atas daun, dan gunakan fungisida seperti klorotalonil atau mankozeb secara teratur. "
        "Penting juga untuk membersihkan gulma di sekitar tanaman dan membuang daun yang terinfeksi."
    ),
    'whitefly': (
        "Kehadiran whitefly (kutu kebul) bisa menjadi vektor berbagai virus tanaman dan menyebabkan kerusakan fisik pada daun. "
        "Gunakan metode pengendalian terpadu seperti pemasangan perangkap kuning lengket, penyemprotan insektisida berbahan aktif abamektin atau neem oil, "
        "dan tanam tanaman penghalang seperti jagung di sekitar lahan untuk mengurangi invasi. "
        "Pantau populasi whitefly secara berkala agar tidak berkembang menjadi infestasi berat."
    ),
    'yellowish': (
        "Daun menguning dapat disebabkan oleh defisiensi nitrogen atau ketidakseimbangan nutrisi lainnya seperti magnesium dan zat besi. "
        "Perbaiki kesuburan tanah dengan pemberian pupuk berimbang yang mengandung NPK dan unsur mikro. "
        "Lakukan pengukuran pH tanah dan sesuaikan jika terlalu asam atau basa. "
        "Gunakan kompos atau pupuk organik sebagai penambah bahan organik dan tingkatkan aktivitas mikroba tanah untuk membantu penyerapan nutrisi."
    ),
    'another_class': (
        "Tanaman menunjukkan gejala tidak spesifik yang memerlukan observasi lebih lanjut. "
        "Disarankan untuk mengisolasi tanaman dari yang sehat, melakukan pemeriksaan terhadap gejala lainnya seperti perubahan batang atau buah, "
        "dan konsultasi dengan ahli pertanian atau penyuluh lapangan. "
        "Dokumentasikan perkembangan gejala dan pertimbangkan penggunaan teknologi citra multispektral jika tersedia untuk analisis lanjutan."
    )
}

# Fungsi untuk menentukan tingkat keparahan
def get_severity_level(confidence, disease_class):
    if disease_class == 'healthy':
        if confidence >= 90:
            return "Sangat Sehat"
        elif confidence >= 70:
            return "Sehat"
        else:
            return "Berpotensi Sehat (Perlu Pemantauan)"
    else:
        if confidence >= 85:
            return "Berat"
        elif confidence >= 60:
            return "Sedang"
        else:
            return "Ringan"

def predict_image(path):
    img = image.load_img(path, target_size=(150, 150))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)[0]
    class_idx = np.argmax(pred)
    confidence = pred[class_idx] * 100

    if class_idx >= len(class_names):
        return "Kelas tidak diketahui", "Solusi tidak tersedia", 0, "Tidak Diketahui"

    kelas = class_names[class_idx]
    solusi = solusi_dict.get(kelas, "Solusi belum tersedia")
    tingkat_penyakit = get_severity_level(confidence, kelas)

    return kelas, solusi, confidence, tingkat_penyakit

@app.route('/api/identifikasi', methods=['POST'])
def api_identifikasi():
    if 'gambar' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['gambar']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file:
        # Gunakan timestamp untuk nama file yang unik
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        original_filename = secure_filename(file.filename)
        filename, file_extension = os.path.splitext(original_filename)
        new_filename = f"{filename}_{timestamp}{file_extension}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], new_filename)
        file.save(filepath)

        kelas, solusi, confidence, tingkat_penyakit = predict_image(filepath)
        
        # Simpan data ke database
        try:
            new_history = History(
                filename=new_filename,
                kelas=kelas,
                solusi=solusi,
                confidence=float(round(confidence, 2)),
                tingkat_penyakit=tingkat_penyakit
            )
            db.session.add(new_history)
            db.session.commit()
        except Exception as e:
            # Jika gagal simpan, hapus file dan kembalikan error
            os.remove(filepath)
            return jsonify({'error': 'Failed to save to database', 'details': str(e)}), 500

        # Kirimkan respons berhasil
        return jsonify({
            'kelas': kelas, 
            'solusi': solusi, 
            'confidence': float(round(confidence, 2)), 
            'tingkat_penyakit': tingkat_penyakit,
            'filename': new_filename
        })
    return jsonify({'error': 'Something went wrong'}), 500

# Endpoint baru untuk mengambil data riwayat
@app.route('/api/history', methods=['GET'])
def get_history():
    history_records = History.query.order_by(History.timestamp.desc()).all()
    history_list = []
    for record in history_records:
        history_list.append({
            'id': record.id,
            'filename': record.filename,
            'kelas': record.kelas,
            'solusi': record.solusi,
            'confidence': record.confidence,
            'tingkat_penyakit': record.tingkat_penyakit,
            'timestamp': record.timestamp.isoformat()
        })
    return jsonify(history_list)

if __name__ == '__main__':
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    
    # Buat tabel database jika belum ada
    with app.app_context():
        db.create_all()

    port = int(os.environ.get("PORT", 8080))
    app.run(debug=True, host="0.0.0.0", port=port)