from flask import Flask, render_template, Response, jsonify, request
import os
import io
import time

app = Flask(
    __name__,
    template_folder='../frontend/templates',
    static_folder='../frontend/static'
)

from utils.camera import CameraManager
camera_manager = CameraManager()

@app.route('/')
def index():
    return render_template('index.html')

def gen_frames():
    while True:
        if not camera_manager.is_running:
            time.sleep(0.1)
            continue
        try:
            frame = camera_manager.get_frame()
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                time.sleep(0.03)
        except Exception as e:
            time.sleep(0.1)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict')
def predict():
    return jsonify(camera_manager.get_prediction())

@app.route('/start', methods=['POST'])
def start_camera():
    camera_manager.start()
    return jsonify({"status": "started"})

@app.route('/stop', methods=['POST'])
def stop_camera():
    camera_manager.stop()
    return jsonify({"status": "stopped"})

@app.route('/speak', methods=['POST'])
def speak():
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({"error": "No text provided"}), 400
    
    try:
        from gtts import gTTS
        tts = gTTS(text=text, lang='en')
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        return Response(mp3_fp, mimetype="audio/mpeg")
    except Exception as e:
         return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Using threaded=True to prevent video stream blocking
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
