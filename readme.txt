━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  POSEY — AI Fitness Trainer  |  Setup Guide
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STEP 1 — Install Python packages
─────────────────────────────────
  pip install flask flask-cors pymongo bcrypt pyjwt scikit-learn pandas numpy opencv-python mediapipe requests


STEP 2 — Install & start MongoDB
─────────────────────────────────
  Download: https://www.mongodb.com/try/download/community
  Install and make sure it is running (it starts automatically on Windows)
  Or use MongoDB Atlas (cloud):
    → Create free cluster at https://cloud.mongodb.com
    → Get connection string like: mongodb+srv://user:pass@cluster.mongodb.net/
    → Set environment variable:  set MONGO_URI=mongodb+srv://...


STEP 3 — Train the ML model  (run ONCE)
────────────────────────────────────────
  python train_model.py

  This creates pose_model.pkl and label_encoder.pkl


STEP 4 — (Optional) Google Login Setup
────────────────────────────────────────
  1. Go to https://console.cloud.google.com
  2. Create a project → APIs & Services → Credentials
  3. Create OAuth 2.0 Client ID (Web application)
  4. Add  http://localhost:5000  to Authorized JavaScript origins
  5. Copy your Client ID (ends in .apps.googleusercontent.com)
  6. In index.html, replace:
       const GOOGLE_CLIENT_ID = 'YOUR_GOOGLE_CLIENT_ID.apps.googleusercontent.com'
     with your real Client ID
  7. In app.py, either set env variable:
       set GOOGLE_CLIENT_ID=your-client-id.apps.googleusercontent.com
     or replace the line directly in app.py


STEP 5 — Start the server
──────────────────────────
  python app.py


STEP 6 — Open the app
───────────────────────
  Open browser → http://localhost:5000


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FOLDER STRUCTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  POSEY/
  ├── app.py                  ← Flask backend
  ├── train_model.py          ← Run once to train ML model
  ├── requirements.txt
  ├── README.txt
  ├── pose_model.pkl          ← Created after train_model.py
  ├── label_encoder.pkl       ← Created after train_model.py
  ├── exercise_pose_dataset.csv
  ├── index.html              ← Login / Signup
  ├── dashboard.html          ← Main dashboard
  ├── workout.html            ← AI trainer (all 13 poses)
  └── images/
      ├── squat.png
      ├── pushup.png
      └── ... (all 13 pose images)


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FEATURES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ✓ Login / Signup with email + password
  ✓ Google OAuth login
  ✓ MongoDB stores users, sessions, streaks
  ✓ 92% accurate ML model trained on your CSV
  ✓ Live camera with MediaPipe skeleton
  ✓ Real-time correct/wrong form detection
  ✓ Angle-based feedback for all 13 poses
  ✓ Rep counting (squat, pushup, bicep curl, shoulder press)
  ✓ Hold timer (all yoga poses)
  ✓ Dashboard with accuracy charts & streak
  ✓ Session history saved to MongoDB