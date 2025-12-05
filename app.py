# app.py
import os
import sqlite3
import base64
import io
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from flask import send_file
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader


MODEL_PATH = r"C:\Users\Gunajothi\runs\detect\train4\weights\best.pt"
CLASS_NAMES = ['raw_banana', 'raw_mango', 'ripe_banana', 'ripe_mango']

NUTRITION_INFO = {
    'raw_banana': {'Calories': 89, 'Carbs': 22.8, 'Protein': 1.1, 'Fat': 0.3, 'Fiber': 2.6, 'Sugar': 12},
    'ripe_banana': {'Calories': 89, 'Carbs': 23, 'Protein': 1.1, 'Fat': 0.3, 'Fiber': 2.6, 'Sugar': 17},
    'raw_mango': {'Calories': 60, 'Carbs': 15, 'Protein': 0.8, 'Fat': 0.4, 'Fiber': 1.6, 'Sugar': 14},
    'ripe_mango': {'Calories': 70, 'Carbs': 17, 'Protein': 0.8, 'Fat': 0.6, 'Fiber': 2, 'Sugar': 15},
}

DB_PATH = "predictions.db"
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = "super-secret-key"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

model = YOLO(MODEL_PATH)

################ DATABASE ################
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            image_name TEXT,
            fruit_name TEXT,
            count INTEGER
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_prediction_to_db(image, counts):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for fruit, count in counts.items():
        cur.execute("INSERT INTO predictions(timestamp, image_name, fruit_name, count) VALUES(?,?,?,?)",
                    (ts, image, fruit, count))
    conn.commit()
    conn.close()

def get_recent_predictions(limit=10):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT timestamp, image_name, fruit_name, count FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows

def get_gallery_items(limit=100):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT image_name, timestamp FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    seen = set()
    out = []
    for img, ts in rows:
        if img in seen: continue
        seen.add(img)
        out.append({
            "image_url": url_for("static", filename=f"uploads/annotated_{img}"),
            "image_name": img,
            "timestamp": ts
        })
    return out

################ UTILS ################
def pil_to_bgr(img):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def draw_boxes_and_count(bgr, results):
    img = bgr.copy()
    counts = {}
    for r in results:
        if r.boxes:
            for b in r.boxes:
                cls = int(b.cls[0])
                fruit = CLASS_NAMES[cls]
                counts[fruit] = counts.get(fruit, 0) + 1
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, fruit, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,(0,255,0),2)
    return img, counts

def build_nutrition_rows(counts):
    rows = []
    chart = {"labels":[], "calories":[], "carbs":[], "sugar":[]}
    for fruit, c in counts.items():
        info = NUTRITION_INFO[fruit]
        pretty = fruit.replace("_"," ").title()
        rows.append({
            "fruit": pretty, "count": c,
            "calories": info["Calories"], "carbs": info["Carbs"],
            "protein": info["Protein"], "fat": info["Fat"],
            "fiber": info["Fiber"], "sugar": info["Sugar"]
        })
        chart["labels"].append(pretty)
        chart["calories"].append(info["Calories"])
        chart["carbs"].append(info["Carbs"])
        chart["sugar"].append(info["Sugar"])
    return rows, chart

################ AUTH ################
def login_required(f):
    @wraps(f)
    def wrap(*a, **kw):
        if "user" not in session: return redirect("/login")
        return f(*a, **kw)
    return wrap

@app.route("/signup", methods=["GET","POST"])
def signup():
    if request.method=="POST":
        u = request.form["username"]
        p = generate_password_hash(request.form["password"])
        try:
            conn=sqlite3.connect(DB_PATH)
            conn.execute("INSERT INTO users(username,password) VALUES(?,?)",(u,p))
            conn.commit()
            return redirect("/login")
        except:
            flash("Username already exists")
    return render_template("signup.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method=="POST":
        u = request.form["username"]
        p = request.form["password"]
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute("SELECT password FROM users WHERE username=?",(u,)).fetchone()
        conn.close()
        if row and check_password_hash(row[0], p):
            session["user"] = u
            return redirect("/")
        flash("Invalid credentials")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user",None)
    return redirect("/login")

################ MAIN ROUTES ################
@app.route("/")
def index():
    return render_template("index.html", recent=get_recent_predictions())

@app.route("/gallery")
@login_required
def gallery():
    return render_template("gallery.html", items=get_gallery_items())

@app.route("/webcam")
@login_required
def webcam():
    return render_template("webcam.html")

################ UPLOAD IMAGE ################
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files: return redirect("/")
    file = request.files["image"]
    if file.filename=="": return redirect("/")

    filename = file.filename
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    pil = Image.open(save_path).convert("RGB")
    return process_prediction(pil, filename)

################ WEBCAM JSON ################
@app.route("/predict_webcam", methods=["POST"])
def predict_webcam():
    try:
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 415

        data = request.get_json()
        if "image" not in data:
            return jsonify({"error": "No image received"}), 400

        # Decode Base64
        image_data = data["image"].split(",")[1]
        img_bytes = base64.b64decode(image_data)

        pil_img = Image.open(io.BytesIO(img_bytes))
        pil_img = pil_img.convert("RGB")

        # Save input image
        filename = f"webcam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        pil_img.save(save_path, "JPEG", quality=85)

        # 🔥 USE THE SAME RESULT PAGE AS UPLOAD 🔥
        return process_prediction(pil_img, filename)

    except Exception as e:
        print("🔥 Webcam Prediction Error:", e)
        return jsonify({"error": "Server error during prediction"}), 500


################ PROCESS PREDICTION ################
def run_yolo_and_save(pil, filename):
    bgr = pil_to_bgr(pil)
    results = model.predict(source=bgr, conf=0.4, verbose=False)
    annotated, counts = draw_boxes_and_count(bgr, results)

    annotated_name = f"annotated_{filename}"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, annotated_name), annotated)

    save_prediction_to_db(filename, counts)
    return url_for("static",filename=f"uploads/{annotated_name}"), counts

def process_prediction(pil, filename):
    annotated_url, counts = run_yolo_and_save(pil, filename)
    rows, chart = build_nutrition_rows(counts)

    return render_template(
        "result.html",
        image_url=annotated_url,
        rows=rows,
        chart_data=chart,
        original_name=filename
    )

################ REDIRECT TARGET FOR WEBCAM ################
@app.route("/result_from_json")
def result_from_json():
    url = request.args.get("img")
    return render_template("webcam_result.html", image_url=url)
@app.route("/delete_image", methods=["POST"])
@login_required
def delete_image():
    image_name = request.form.get("image_name")

    if not image_name:
        flash("Error: No image selected!", "danger")
        return redirect(url_for("gallery"))

    # Delete from DB (fix: delete ALL rows with this image)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM predictions WHERE image_name=?", (image_name,))
    conn.commit()
    conn.close()

    # Delete original image
    original = os.path.join(app.config["UPLOAD_FOLDER"], image_name)
    if os.path.exists(original):
        os.remove(original)

    # Delete annotated image
    annotated = os.path.join(app.config["UPLOAD_FOLDER"], f"annotated_{image_name}")
    if os.path.exists(annotated):
        os.remove(annotated)

    flash("Image deleted successfully!", "success")
    return redirect(url_for("gallery"))

@app.route("/download_gallery_pdf")
@login_required
def download_gallery_pdf():
    items = get_gallery_items(limit=200)

    pdf_path = os.path.join(UPLOAD_FOLDER, "gallery.pdf")
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter

    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(30, y, "Fruit Scanner - Gallery Report")
    y -= 30

    for item in items:
        img_path = os.path.join(UPLOAD_FOLDER, f"annotated_{item['image_name']}")
        
        # Add image
        try:
            img = ImageReader(img_path)
            c.drawImage(img, 30, y - 180, width=400, height=180, preserveAspectRatio=True)
        except:
            c.drawString(30, y - 20, "Image missing...")

        # Add timestamp
        c.setFont("Helvetica", 12)
        c.drawString(30, y - 200, f"Image: {item['image_name']} | Time: {item['timestamp']}")
        
        y -= 250
        if y < 100:  # Next page if space is low
            c.showPage()
            y = height - 50

    c.save()
    return send_file(pdf_path, as_attachment=True)

################ RUN SERVER ################
if __name__ == "__main__":
    init_db()
    print("🚀 Running at http://127.0.0.1:5000")
    app.run(debug=True)
