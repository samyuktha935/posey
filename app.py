from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS
import cv2, mediapipe as mp, numpy as np
import time, threading, pickle, os, json
from datetime import datetime, timedelta
from functools import wraps

try:
    from pymongo import MongoClient
    from pymongo.errors import DuplicateKeyError
    MONGO_OK = True
except: MONGO_OK = False

try:
    import bcrypt; BCRYPT_OK = True
except: BCRYPT_OK = False

try:
    import jwt; JWT_OK = True
except: JWT_OK = False

try:
    import requests as req; REQ_OK = True
except: REQ_OK = False

app = Flask(__name__)
CORS(app, supports_credentials=True)

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
MONGO_URI        = "mongodb+srv://yashugurram:Posey2025@posey.l5063r2.mongodb.net/?appName=posey"
JWT_SECRET       = os.environ.get("JWT_SECRET", "posey_super_secret_2025")
GOOGLE_CLIENT_ID = os.environ.get("67719378317-qqd7ca8qbp4bidhkcv4igmagi5pvc2sb.apps.googleusercontent.com", "")

db = users_col = sessions_col = None
if MONGO_OK:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.server_info()
        db           = client["posey"]
        users_col    = db["users"]
        sessions_col = db["sessions"]
        users_col.create_index("email", unique=True)
        print("✓ MongoDB connected")
    except Exception as e:
        print(f"✗ MongoDB: {e}  (running without DB)")

model = le = None
try:
    with open(os.path.join(BASE_DIR, "pose_model.pkl"),    "rb") as f: model = pickle.load(f)
    with open(os.path.join(BASE_DIR, "label_encoder.pkl"), "rb") as f: le    = pickle.load(f)
    print("✓ ML model loaded")
except:
    print("✗ Model not found — run: python train_model.py")

POSE_TYPE = {
    "squat":"rep","pushup":"rep","bicep_curl":"rep","shoulder_press":"rep",
    "plank":"hold","pranamasana":"hold","hasta_uttanasana":"hold",
    "padahastasana":"hold","ashwa_sanchalanasana":"hold","dandasana":"hold",
    "ashtanga_namaskara":"hold","bhujangasana":"hold","adho_mukha_svanasana":"hold",
}
SLUG_MAP = {
    "squat":"squat","pushup":"pushup","plank":"plank",
    "bicep-curl":"bicep_curl","shoulder-press":"shoulder_press",
    "pranamasana":"pranamasana","hasta-uttanasana":"hasta_uttanasana",
    "padahastasana":"padahastasana","ashwa-sanchalanasana":"ashwa_sanchalanasana",
    "dandasana":"dandasana","ashtanga-namaskara":"ashtanga_namaskara",
    "bhujangasana":"bhujangasana","adho-mukha-svanasana":"adho_mukha_svanasana",
}
ML_NAME = {
    "squat":"squat","pushup":"pushup","plank":"plank",
    "bicep_curl":"bicep curl","shoulder_press":"shoulder press",
    "pranamasana":"pranamasana","hasta_uttanasana":"hasta uttanasana",
    "padahastasana":"padahastasana","ashwa_sanchalanasana":"ashwa sanchalanasana",
    "dandasana":"dandasana","ashtanga_namaskara":"ashtanga namaskara",
    "bhujangasana":"bhujangasana","adho_mukha_svanasana":"adho mukha svanasana",
}

state = {
    "pose":"squat","counter":0,"stage":None,
    "hold_start":None,"hold_time":0,
    "accuracy":0,"feedback":"","ml_result":"","angles":{},
    "active":False,
}

cam_status = {"ok": False, "index": -1, "backend": "", "error": "not started"}
latest_frame = [None]
frame_lock   = threading.Lock()

def _open_camera(index, backend_name, backend_flag=None):
    try:
        cam = cv2.VideoCapture(index) if backend_flag is None else cv2.VideoCapture(index, backend_flag)
        time.sleep(1.0)
        if not cam or not cam.isOpened():
            if cam: cam.release()
            return None
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
        for _ in range(30):
            ok, frame = cam.read()
            if ok and frame is not None and getattr(frame, 'size', 0) > 0:
                print(f"  ↳ {backend_name}@{index}: camera confirmed")
                return cam
            time.sleep(0.05)
        cam.release()
        return None
    except Exception:
        return None

def camera_worker():
    global cam_status
    cam = None
    attempts = []
    backends = []
    if hasattr(cv2, 'CAP_DSHOW'):  backends.append(('CAP_DSHOW', cv2.CAP_DSHOW))
    if hasattr(cv2, 'CAP_MSMF'):   backends.append(('CAP_MSMF', cv2.CAP_MSMF))
    backends.append(('DEFAULT', None))
    for idx in [0, 1, 2]:
        for backend_name, backend_flag in backends:
            attempts.append(f'{backend_name}@{idx}')
            c = _open_camera(idx, backend_name, backend_flag)
            if c is not None:
                cam = c
                cam_status = {"ok": True, "index": idx, "backend": backend_name, "error": ""}
                print(f"✓ Camera confirmed on index {idx} using {backend_name}")
                break
        if cam is not None: break
    if cam is None:
        cam_status = {"ok": False, "index": -1, "backend": "", "error": "No camera frames received. Close Zoom/Meet/OBS/Camera app and try again. Attempts: " + ", ".join(attempts)}
        print("✗ Camera failed:", cam_status["error"])
        return
    for _ in range(30): cam.read()
    print("✓ Camera warm-up done — streaming frames")
    misses = 0
    while True:
        ret, frame = cam.read()
        if ret and frame is not None and getattr(frame, 'size', 0) > 0:
            misses = 0
            with frame_lock: latest_frame[0] = frame
        else:
            misses += 1
            if misses > 30:
                cam_status = {"ok": False, "index": cam_status.get('index', -1), "backend": cam_status.get('backend', ''), "error": "Camera stream dropped. Reconnect webcam and restart app."}
            time.sleep(0.03)

threading.Thread(target=camera_worker, daemon=True).start()
print("⏳ Waiting 3s for camera warm-up...")
time.sleep(3)
print(f"Camera status: {cam_status}")

def make_token(uid, email):
    if not JWT_OK: return "no-jwt"
    return jwt.encode({"sub": str(uid), "email": email, "exp": datetime.utcnow() + timedelta(hours=72)}, JWT_SECRET, algorithm="HS256")

def decode_token(token):
    if not JWT_OK or not token: return None
    try: return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except: return None

def auth_required(f):
    @wraps(f)
    def wrap(*a, **kw):
        token = request.headers.get("Authorization","").replace("Bearer ","")
        data  = decode_token(token)
        if not data: return jsonify({"error":"Unauthorized"}), 401
        request.uid   = data["sub"]
        request.email = data["email"]
        return f(*a, **kw)
    return wrap

def angle(a, b, c):
    a,b,c = map(np.array,[a,b,c])
    r = np.arctan2(c[1]-b[1],c[0]-b[0]) - np.arctan2(a[1]-b[1],a[0]-b[0])
    v = abs(r*180/np.pi)
    return 360-v if v>180 else v

def predict(angles_dict, pose):
    if model is None: return 50, "unknown"
    pname = ML_NAME.get(pose, pose)
    feat  = np.array([[angles_dict["knee"], angles_dict["hip"], angles_dict["spine"], angles_dict["ankle"], angles_dict["elbow"], angles_dict["neck"], angles_dict["shoulder"]]])
    proba   = model.predict_proba(feat)[0]
    classes = le.classes_
    ci = wi = None
    for i,c in enumerate(classes):
        if c == f"{pname}|correct": ci = i
        if c == f"{pname}|wrong":   wi = i
    if ci is not None and wi is not None:
        pc, pw = proba[ci], proba[wi]
        t = pc + pw
        acc = round((pc/t)*100) if t > 0 else 0
        return acc, ("correct" if pc > pw else "wrong")
    return 0, "unknown"

def feedback(pose, a, ml):
    k,h,e,s,an,n = a["knee"],a["hip"],a["elbow"],a["spine"],a["ankle"],a["neck"]
    ok = ml == "correct"
    p  = "" if ok else "⚠ "
    msgs = {
        "squat":               (p+"Bend knees more" if k>120 else p+"Lower hips" if h<90 else p+"Straighten back" if s<25 else "✓ Good squat!"),
        "pushup":              (p+"Go lower" if e>150 else p+"Keep body straight" if s<160 else "✓ Good pushup!"),
        "plank":               (p+"Straighten body" if s<170 else "✓ Perfect plank!"),
        "bicep_curl":          (p+"Curl higher" if e>120 else "✓ Good curl!"),
        "shoulder_press":      (p+"Push up more" if e<90 else "✓ Good press!"),
        "pranamasana":         (p+"Align spine" if s<170 else p+"Head upright" if n<160 else p+"Press palms" if e<70 else "✓ Good Pranamasana!"),
        "hasta_uttanasana":    (p+"Extend arms" if e<150 else p+"Arch back" if s<150 else "✓ Good Hasta Uttanasana!"),
        "padahastasana":       (p+"Bend deeper" if h>100 else p+"Straighten knees" if k<155 else p+"Fold torso lower" if s>90 else "✓ Good Padahastasana!"),
        "ashwa_sanchalanasana":(p+"Bend front knee 90°" if k>110 else p+"Lower hips" if h>130 else p+"Straighten back" if s<150 else "✓ Good Ashwa Sanchalanasana!"),
        "dandasana":           (p+"Lengthen spine" if s<170 else p+"Extend legs" if k<165 else "✓ Good Dandasana!"),
        "ashtanga_namaskara":  (p+"Lower chest" if e>100 else p+"Raise hips" if h<140 else "✓ Good Ashtanga Namaskara!"),
        "bhujangasana":        (p+"Lift chest" if s<140 else p+"Straighten arms" if e<150 else "✓ Good Bhujangasana!"),
        "adho_mukha_svanasana":(p+"Raise hips" if h>130 else p+"Straighten knees" if k<155 else p+"Press heels down" if an>95 else "✓ Good Adho Mukha Svanasana!"),
    }
    return msgs.get(pose, "")

def gen_frames():
    print("▶ gen_frames() called")
    det = None
    USE_NEW_API = False
    try:
        mp_p = mp.solutions.pose
        mp_d = mp.solutions.drawing_utils
        det  = mp_p.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        print("✓ MediaPipe legacy solutions API")
    except AttributeError:
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
            import urllib.request, os
            model_path = os.path.join(BASE_DIR, "pose_landmarker.task")
            if not os.path.exists(model_path):
                print("⬇ Downloading pose_landmarker.task model...")
                urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task", model_path)
                print("✓ Model downloaded")
            base_opts = mp_tasks.BaseOptions(model_asset_path=model_path)
            opts = mp_vision.PoseLandmarkerOptions(base_options=base_opts, running_mode=mp_vision.RunningMode.IMAGE, min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
            det = mp_vision.PoseLandmarker.create_from_options(opts)
            USE_NEW_API = True
            print("✓ MediaPipe new Tasks API")
        except Exception as e:
            print(f"✗ MediaPipe Tasks API failed: {e}"); det = None
    except Exception as e:
        print(f"✗ MediaPipe init failed: {e}"); det = None

    mp_d = None; mp_p = None
    try: mp_p = mp.solutions.pose; mp_d = mp.solutions.drawing_utils
    except Exception: pass

    frame_count = 0
    while True:
        try:
            with frame_lock:
                frame = latest_frame[0]
                if frame is not None: frame = frame.copy()
            if frame is None:
                time.sleep(0.1)
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(img, "Camera loading...", (170, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 245, 160), 2)
                if cam_status.get("error"):
                    cv2.putText(img, cam_status["error"][:70], (25, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            else:
                frame_count += 1
                if frame_count == 1: print("✓ gen_frames: first real frame delivered")
                img = frame.copy()
                res = None; landmarks = None
                if det is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if USE_NEW_API:
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        res = det.detect(mp_img)
                        if res.pose_landmarks: landmarks = res.pose_landmarks[0]
                    else:
                        res = det.process(rgb)
                        if res.pose_landmarks: landmarks = res.pose_landmarks.landmark
                if state["active"] and landmarks is not None:
                    try:
                        lm = landmarks
                        sh=[lm[11].x,lm[11].y]; rs=[lm[12].x,lm[12].y]
                        hp=[lm[23].x,lm[23].y]; kn=[lm[25].x,lm[25].y]
                        an=[lm[27].x,lm[27].y]; el=[lm[13].x,lm[13].y]
                        wr=[lm[15].x,lm[15].y]; nk=[lm[0].x,lm[0].y]
                        angles_dict = {"knee":angle(hp,kn,an),"hip":angle(sh,hp,kn),"elbow":angle(sh,el,wr),"spine":angle(sh,hp,an),"ankle":angle(kn,an,wr),"neck":angle(sh,nk,hp),"shoulder":angle(nk,sh,rs)}
                        pose = state["pose"]
                        acc, ml = predict(angles_dict, pose)
                        fb = feedback(pose, angles_dict, ml)
                        state["accuracy"]=acc; state["feedback"]=fb; state["ml_result"]=ml
                        state["angles"]={k:round(v) for k,v in angles_dict.items()}
                        pt=POSE_TYPE.get(pose,"hold"); ka,ea=angles_dict["knee"],angles_dict["elbow"]
                        if pt=="rep":
                            if pose=="squat":
                                if ka>160: state["stage"]="up"
                                if ka<100 and state["stage"]=="up": state["stage"]="down"; state["counter"]+=1
                            elif pose=="pushup":
                                if ea>160: state["stage"]="up"
                                if ea<90 and state["stage"]=="up": state["stage"]="down"; state["counter"]+=1
                            elif pose=="bicep_curl":
                                if ea>160: state["stage"]="down"
                                if ea<50 and state["stage"]=="down": state["stage"]="up"; state["counter"]+=1
                            elif pose=="shoulder_press":
                                if ea<90: state["stage"]="down"
                                if ea>160 and state["stage"]=="down": state["stage"]="up"; state["counter"]+=1
                        else:
                            if acc>65:
                                if state["hold_start"] is None: state["hold_start"]=time.time()
                                state["hold_time"]=int(time.time()-state["hold_start"])
                            else:
                                state["hold_start"]=None; state["hold_time"]=0
                        if not USE_NEW_API and mp_d and mp_p and res and getattr(res,"pose_landmarks",None):
                            mp_d.draw_landmarks(img,res.pose_landmarks,mp_p.POSE_CONNECTIONS,mp_d.DrawingSpec(color=(0,245,160),thickness=2,circle_radius=3),mp_d.DrawingSpec(color=(0,200,120),thickness=2))
                        elif USE_NEW_API and res and res.pose_landmarks:
                            h2,w2=img.shape[:2]
                            for lmk in res.pose_landmarks[0]:
                                cx,cy=int(lmk.x*w2),int(lmk.y*h2)
                                cv2.circle(img,(cx,cy),3,(0,245,160),-1)
                        col=(0,245,160) if acc>=70 else (0,165,255) if acc>=50 else (0,80,255)
                        cv2.putText(img,f"Accuracy: {acc}%",(15,35),cv2.FONT_HERSHEY_SIMPLEX,0.8,col,2)
                        lbl=f"Reps: {state['counter']}" if pt=="rep" else f"Hold: {state['hold_time']}s"
                        cv2.putText(img,lbl,(15,70),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,200,255),2)
                        cv2.putText(img,fb[:50],(15,105),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,0),2)
                        scol=(0,245,160) if ml=="correct" else (0,80,255)
                        cv2.putText(img,ml.upper(),(15,140),cv2.FONT_HERSHEY_SIMPLEX,0.7,scol,2)
                    except Exception as frame_analysis_error:
                        print(f"✗ pose analysis error: {frame_analysis_error}")
                elif state["active"] and landmarks is None:
                    cv2.putText(img,"No body detected",(15,35),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,165,255),2)
            ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok: raise RuntimeError("cv2.imencode failed")
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.033)
        except GeneratorExit:
            print("◼ gen_frames: client disconnected"); break
        except Exception as stream_error:
            print(f"✗ gen_frames error: {stream_error}")
            fallback = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(fallback,"Video stream error",(180,210),cv2.FONT_HERSHEY_SIMPLEX,1,(0,80,255),2)
            ok, buf = cv2.imencode('.jpg', fallback)
            if ok: yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.15)

@app.route('/camera_test')
def camera_test():
    with frame_lock:
        frame = latest_frame[0]
        if frame is not None: frame = frame.copy()
    if frame is None:
        return jsonify({"status":"no_frame","message":"latest_frame is None — camera_worker has not produced a frame yet"})
    mean_b=float(cv2.mean(frame)[0]); mean_g=float(cv2.mean(frame)[1]); mean_r=float(cv2.mean(frame)[2])
    overall=(mean_b+mean_g+mean_r)/3
    _,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,70])
    import base64
    b64=base64.b64encode(buf).decode()
    return jsonify({"status":"ok","mean_brightness":round(overall,2),"channels":{"blue":round(mean_b,2),"green":round(mean_g,2),"red":round(mean_r,2)},"frame_shape":list(frame.shape),"camera_backend":cam_status.get("backend",""),"is_likely_black":overall<10,"snapshot_base64_jpg":b64})

@app.route('/debug')
def debug():
    with frame_lock: has_frame=latest_frame[0] is not None
    return jsonify({"camera_ok":cam_status["ok"],"camera_index":cam_status["index"],"camera_backend":cam_status.get("backend",""),"camera_error":cam_status["error"],"has_frame":has_frame,"state_active":state["active"]})

# ── AUTH ROUTES ───────────────────────────────────────────────────────────────
@app.route('/auth/register', methods=['POST'])
def register():
    d = request.get_json()
    name,email,pw = d.get("name","").strip(), d.get("email","").strip().lower(), d.get("password","")
    if not name or not email or not pw: return jsonify({"error":"Name, email and password required"}),400
    if len(pw)<6: return jsonify({"error":"Password min 6 characters"}),400
    hashed = bcrypt.hashpw(pw.encode(),bcrypt.gensalt()) if BCRYPT_OK else pw.encode()
    avatar = f"https://ui-avatars.com/api/?name={name.replace(' ','+')}&background=00f5a0&color=07090d&size=128"
    doc = {"name":name,"email":email,"password":hashed,"height":d.get("height"),"weight":d.get("weight"),"goal":d.get("goal","general fitness"),"avatar":avatar,"streak":0,"last_workout":None,"created_at":datetime.utcnow(),"provider":"email"}
    if db is None:
        return jsonify({"token":make_token("demo",email),"user":{"name":name,"email":email,"avatar":avatar}}),201
    try:
        r = users_col.insert_one(doc)
        return jsonify({"token":make_token(r.inserted_id,email),"user":{"name":name,"email":email,"avatar":avatar}}),201
    except DuplicateKeyError:
        return jsonify({"error":"Email already registered"}),409

@app.route('/auth/login', methods=['POST'])
def login():
    d = request.get_json()
    email,pw = d.get("email","").strip().lower(), d.get("password","")
    if db is None:
        return jsonify({"token":make_token("demo",email),"user":{"name":"Demo User","email":email,"avatar":"","streak":0}})
    user = users_col.find_one({"email":email})
    if not user: return jsonify({"error":"Email not found"}),401
    if BCRYPT_OK:
        if not bcrypt.checkpw(pw.encode(), user["password"]): return jsonify({"error":"Wrong password"}),401
    elif pw.encode()!=user["password"]: return jsonify({"error":"Wrong password"}),401
    return jsonify({"token":make_token(user["_id"],email),"user":{"name":user["name"],"email":email,"avatar":user.get("avatar",""),"streak":user.get("streak",0),"height":user.get("height"),"weight":user.get("weight")}})

# ── FORGOT PASSWORD ────────────────────────────────────────────────────────────
@app.route('/auth/forgot', methods=['POST'])
def forgot_password():
    d     = request.get_json()
    email = d.get("email","").strip().lower()
    if not email: return jsonify({"error":"Email required"}),400
    if db is None: return jsonify({"message":"ok"}),200
    user = users_col.find_one({"email":email})
    if not user: return jsonify({"error":"No account found with this email"}),404
    new_pw = "posey123"
    hashed = bcrypt.hashpw(new_pw.encode(),bcrypt.gensalt()) if BCRYPT_OK else new_pw.encode()
    users_col.update_one({"_id":user["_id"]},{"$set":{"password":hashed}})
    return jsonify({"message":"Password has been reset to: posey123"})

@app.route('/auth/google', methods=['POST'])
def google_auth():
    credential = request.get_json().get("credential","")
    if not credential: return jsonify({"error":"No credential"}),400
    if not REQ_OK:     return jsonify({"error":"requests not installed"}),500
    try:
        info = req.get(f"https://oauth2.googleapis.com/tokeninfo?id_token={credential}",timeout=5).json()
        if "error" in info: return jsonify({"error":"Invalid Google token"}),401
    except: return jsonify({"error":"Cannot verify Google token"}),500
    g_email=info.get("email",""); g_name=info.get("name",g_email.split("@")[0]); g_avatar=info.get("picture","")
    if not g_email: return jsonify({"error":"No email from Google"}),400
    if db is not None:
        user = users_col.find_one({"email":g_email})
        if not user:
            r = users_col.insert_one({"name":g_name,"email":g_email,"password":b"","avatar":g_avatar,"streak":0,"last_workout":None,"created_at":datetime.utcnow(),"provider":"google"})
            uid = r.inserted_id
        else:
            uid = user["_id"]
            users_col.update_one({"_id":uid},{"$set":{"avatar":g_avatar,"name":g_name}})
    else: uid = g_email
    return jsonify({"token":make_token(uid,g_email),"user":{"name":g_name,"email":g_email,"avatar":g_avatar,"streak":0}})

@app.route('/auth/me')
@auth_required
def me():
    if db is None: return jsonify({"name":"Demo","email":request.email})
    from bson import ObjectId
    try:    user = users_col.find_one({"_id":ObjectId(request.uid)})
    except: user = users_col.find_one({"email":request.email})
    if not user: return jsonify({"error":"Not found"}),404
    user["_id"]=str(user["_id"]); user.pop("password",None)
    return jsonify(user)

@app.route('/start', methods=['POST'])
def start():
    d=request.get_json(); slug=d.get("pose","squat"); key=SLUG_MAP.get(slug,slug)
    state.update({"pose":key,"counter":0,"stage":None,"hold_start":None,"hold_time":0,"accuracy":0,"feedback":"","ml_result":"","angles":{},"active":True})
    print(f"▶ Session started: {key}")
    return jsonify({"status":"started","pose":key})

@app.route('/stop', methods=['POST'])
def stop():
    state["active"]=False; print("◼ Session stopped")
    return jsonify({"status":"stopped"})

@app.route('/video_feed')
def video_feed():
    print("📹 /video_feed requested")
    resp = Response(stream_with_context(gen_frames()), mimetype='multipart/x-mixed-replace; boundary=frame')
    resp.headers['Cache-Control']='no-cache, no-store, must-revalidate'
    resp.headers['Pragma']='no-cache'; resp.headers['Expires']='0'
    resp.headers['Access-Control-Allow-Origin']='*'
    return resp

@app.route('/stats')
def stats():
    pt=POSE_TYPE.get(state["pose"],"hold")
    return jsonify({"accuracy":state["accuracy"],"reps":state["counter"] if pt=="rep" else 0,"hold":state["hold_time"] if pt=="hold" else 0,"feedback":state["feedback"],"pose_type":pt,"angles":state["angles"],"ml_result":state["ml_result"]})

_session_start = None

@app.route('/session/start', methods=['POST'])
def session_start():
    global _session_start; _session_start=time.time()
    return jsonify({"status":"ok"})

@app.route('/session/end', methods=['POST'])
def session_end():
    global _session_start
    if _session_start is None: return jsonify({"status":"ok"})
    dur=int(time.time()-_session_start); _session_start=None
    pt=POSE_TYPE.get(state["pose"],"hold")
    doc={"pose":state["pose"],"accuracy":state["accuracy"],"reps":state["counter"] if pt=="rep" else 0,"hold":state["hold_time"] if pt=="hold" else 0,"duration":dur,"timestamp":datetime.utcnow(),"day":datetime.utcnow().strftime("%a")}
    token=request.headers.get("Authorization","").replace("Bearer ",""); ud=decode_token(token)
    if db is not None and ud:
        doc["user_email"]=ud["email"]; sessions_col.insert_one(doc)
        today=datetime.utcnow().date()
        from bson import ObjectId
        try:    user=users_col.find_one({"_id":ObjectId(ud["sub"])})
        except: user=users_col.find_one({"email":ud["email"]})
        if user:
            last=user.get("last_workout"); ld=last.date() if last else None; s=user.get("streak",0)
            if ld!=today: s=s+1 if ld==today-timedelta(days=1) else 1
            users_col.update_one({"_id":user["_id"]},{"$set":{"streak":s,"last_workout":datetime.utcnow()}})
    return jsonify({"status":"ok"})

@app.route('/dashboard_stats')
def dashboard_stats():
    token=request.headers.get("Authorization","").replace("Bearer ",""); ud=decode_token(token)
    days=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]; daily=[0]*7; avg_acc=0; total_s=0; streak=0; recent=[]
    if db is not None and ud:
        email=ud["email"]; week_ago=datetime.utcnow()-timedelta(days=7)
        slist=list(sessions_col.find({"user_email":email,"timestamp":{"$gte":week_ago}}))
        day_acc={d:[] for d in days}
        for s in slist:
            d=s.get("day","Mon")
            if d in day_acc: day_acc[d].append(s.get("accuracy",0))
            total_s+=s.get("duration",0)
        daily=[round(sum(v)/len(v)) if v else 0 for v in [day_acc[d] for d in days]]
        all_acc=[s.get("accuracy",0) for s in slist]; avg_acc=round(sum(all_acc)/len(all_acc)) if all_acc else 0
        from bson import ObjectId
        try:    user=users_col.find_one({"_id":ObjectId(ud["sub"])})
        except: user=users_col.find_one({"email":email})
        if user: streak=user.get("streak",0)
        recent=[{"pose":s.get("pose",""),"accuracy":s.get("accuracy",0),"reps":s.get("reps",0),"hold":s.get("hold",0)} for s in sorted(slist,key=lambda x:x["timestamp"],reverse=True)[:5]]
    h,m=total_s//3600,(total_s%3600)//60
    return jsonify({"avg_accuracy":avg_acc,"correct_pct":avg_acc,"wrong_pct":100-avg_acc,"daily_progress":daily,"workout_time":f"{h}h {m}m","streak":streak,"recent":recent})

@app.route('/')
def index(): return send_from_directory(BASE_DIR,'index.html')

@app.route('/<path:filename>')
def serve(filename): return send_from_directory(BASE_DIR,filename)

if __name__=='__main__':
    print("\n🚀 POSEY running at http://localhost:5000\n")
    app.run(host='0.0.0.0',port=5000,debug=False,threaded=True)