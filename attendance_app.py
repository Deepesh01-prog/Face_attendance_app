import os
import sqlite3
import cv2
import numpy as np
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk

DATASET_DIR = "dataset"
TRAINER_FILE = "trainer.yml"
DB_FILE = "attendance.db"
SAMPLES_PER_PERSON = 30
CAMERA_ID = 0  
CONFIDENCE_THRESHOLD = 60  

os.makedirs(DATASET_DIR, exist_ok=True)


def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            emp_id TEXT UNIQUE NOT NULL,
            reg_date TEXT NOT NULL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    conn.commit()
    conn.close()

def add_user(name, emp_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    reg_date = datetime.now().strftime("%Y-%m-%d")
    try:
        c.execute("INSERT INTO users (name, emp_id, reg_date) VALUES (?, ?, ?)", (name, emp_id, reg_date))
        user_id = c.lastrowid
        conn.commit()
    except sqlite3.IntegrityError:
        user_id = None
    conn.close()
    return user_id

def get_all_users():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, name, emp_id, reg_date FROM users ORDER BY id")
    rows = c.fetchall()
    conn.close()
    return rows

def mark_attendance_db(user_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date = datetime.now().strftime("%Y-%m-%d")
    time = datetime.now().strftime("%H:%M:%S")
   
    c.execute("INSERT INTO attendance (user_id, date, time) VALUES (?, ?, ?)", (user_id, date, time))
    conn.commit()
    conn.close()

def get_attendance_history():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        SELECT a.id, u.name, u.emp_id, a.date, a.time
        FROM attendance a JOIN users u ON a.user_id = u.id
        ORDER BY a.date DESC, a.time DESC
    ''')
    rows = c.fetchall()
    conn.close()
    return rows

# ---------- Face utils ----------
# Haar cascade from OpenCV (should be present in cv2.data)
haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(haar_path)

def capture_face_samples(user_id):
    """
    Capture SAMPLES_PER_PERSON face images for a given user_id.
    Saves images as: dataset/User.<user_id>.<i>.jpg
    """
    cam = cv2.VideoCapture(CAMERA_ID)
    if not cam.isOpened():
        cam.release()
        raise RuntimeError("Cannot open webcam. Check camera index or drivers.")

    count = 0
    messagebox.showinfo("Capture", f"Webcam will open. Please position client's face centrally and press 'q' to quit early.\nWe need {SAMPLES_PER_PERSON} good captures.")
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (200, 200))
            file_path = os.path.join(DATASET_DIR, f"User.{user_id}.{count}.jpg")
            cv2.imwrite(file_path, face_resized)
            # draw and show
            cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
            cv2.putText(frame, f"Captured {count}/{SAMPLES_PER_PERSON}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow("Capturing faces - Press q to stop", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if count >= SAMPLES_PER_PERSON:
            break

    cam.release()
    cv2.destroyAllWindows()
    return count

def train_recognizer():
    """
    Train LBPH recognizer on images in dataset folder. Saves trainer.yml
    """
    image_paths = [os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) if f.startswith("User.")]
    if not image_paths:
        raise RuntimeError("No dataset images found. Register users first.")

    face_samples = []
    ids = []
    for image_path in image_paths:
        # filename format: User.<user_id>.<count>.jpg
        filename = os.path.split(image_path)[-1]
        parts = filename.split('.')
        # safeguard
        if len(parts) < 3:
            continue
        user_id = int(parts[1])
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        face_samples.append(img)
        ids.append(user_id)

    # create LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(face_samples, np.array(ids))
    recognizer.write(TRAINER_FILE)
    return len(set(ids))

def load_trainer():
    if not os.path.exists(TRAINER_FILE):
        return None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)
    return recognizer

# ---------- GUI ----------
class AttendanceApp:
    def __init__(self, root):
        self.root = root
        root.title("Face Attendance System")
        root.geometry("700x420")
        self.recognizer = None

        # Top frame - buttons
        top = ttk.Frame(root, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Register New User", command=self.register_user).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Train Model", command=self.train_model).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Start Attendance", command=self.start_attendance).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="View Registered Users", command=self.view_registered).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="View Attendance History", command=self.view_attendance).pack(side=tk.LEFT, padx=8)

        # Info area
        self.info = tk.Text(root, height=15, wrap=tk.WORD)
        self.info.pack(fill=tk.BOTH, padx=10, pady=10)
        self.info.insert(tk.END, "Welcome. Steps:\n1) Register users -> 2) Train Model -> 3) Start Attendance\n")
        self.info.configure(state=tk.DISABLED)

        init_db()
        self.load_trainer_if_exists()

    def append_info(self, text):
        self.info.configure(state=tk.NORMAL)
        self.info.insert(tk.END, f"{text}\n")
        self.info.see(tk.END)
        self.info.configure(state=tk.DISABLED)

    def register_user(self):
        # dialog for name and emp id
        name = simpledialog.askstring("Name", "Enter full name:")
        if not name:
            messagebox.showwarning("Input", "Name is required.")
            return
        emp_id = simpledialog.askstring("Employee ID", "Enter Employee ID (unique):")
        if not emp_id:
            messagebox.showwarning("Input", "Employee ID is required.")
            return

        user_id = add_user(name.strip(), emp_id.strip())
        if not user_id:
            messagebox.showerror("Error", "Employee ID already exists. Registration failed.")
            return

        self.append_info(f"Registered {name} with EmpID {emp_id} as user_id {user_id}. Starting face capture...")
        try:
            captured = capture_face_samples(user_id)
            self.append_info(f"Captured {captured} face images for user_id {user_id}. Now click Train Model.")
        except Exception as e:
            messagebox.showerror("Capture Error", str(e))
            self.append_info(f"Error capturing faces: {e}")

    def train_model(self):
        try:
            num_people = train_recognizer()
            self.append_info(f"Training complete. Recognizer trained for {num_people} users. Saved to {TRAINER_FILE}.")
            messagebox.showinfo("Train", f"Training complete for {num_people} users.")
            self.load_trainer_if_exists()
        except Exception as e:
            messagebox.showerror("Training Error", str(e))
            self.append_info(f"Training error: {e}")

    def load_trainer_if_exists(self):
        recognizer = load_trainer()
        if recognizer:
            self.recognizer = recognizer
            self.append_info("Loaded existing trainer file.")
        else:
            self.append_info("No trainer file found. Please Train Model after registering users.")

    def start_attendance(self):
        if self.recognizer is None:
            messagebox.showwarning("No model", "No trained recognizer found. Train the model first.")
            return

        # map user ids to names
        users = {u[0]: (u[1], u[2]) for u in get_all_users()}  # id -> (name, emp_id)
        cam = cv2.VideoCapture(CAMERA_ID)
        if not cam.isOpened():
            messagebox.showerror("Camera Error", "Cannot open webcam.")
            return

        self.append_info("Starting attendance. Press 'q' to stop.")
        last_marked = {}  # avoid rapid repeated inserts for same face in quick succession

        while True:
            ret, frame = cam.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_img, (200, 200))
                label, confidence = self.recognizer.predict(face_resized)
                # confidence: lower = better match for LBPH
                if confidence < CONFIDENCE_THRESHOLD:
                    name, emp = users.get(label, ("Unknown", "N/A"))
                    cv2.putText(frame, f"{name} ({emp})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    # mark attendance but avoid duplicates in short time window
                    now = datetime.now()
                    key = (label, now.strftime("%Y-%m-%d"))
                    # only mark once per day per user; change logic here if you want multiple entries per day/time
                    if key not in last_marked:
                        # check DB whether already present today
                        # we'll prevent duplicates: only one entry per user per day
                        conn = sqlite3.connect(DB_FILE)
                        c = conn.cursor()
                        c.execute("SELECT id FROM attendance WHERE user_id=? AND date=?", (label, now.strftime("%Y-%m-%d")))
                        if c.fetchone() is None:
                            mark_attendance_db(label)
                            self.append_info(f"Marked attendance: {name} ({emp}) at {now.strftime('%Y-%m-%d %H:%M:%S')}")
                        conn.close()
                        last_marked[key] = now
                else:
                    cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

            cv2.imshow("Attendance - Press q to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        cam.release()
        cv2.destroyAllWindows()
        self.append_info("Attendance session ended.")

    def view_registered(self):
        users = get_all_users()
        if not users:
            messagebox.showinfo("Users", "No registered users.")
            return
        win = tk.Toplevel(self.root)
        win.title("Registered Users")
        cols = ("DB ID", "Name", "EmpID", "Reg Date")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=120)
        for u in users:
            tree.insert("", tk.END, values=u)
        tree.pack(fill=tk.BOTH, expand=True)

    def view_attendance(self):
        rows = get_attendance_history()
        if not rows:
            messagebox.showinfo("Attendance", "No attendance records.")
            return
        win = tk.Toplevel(self.root)
        win.title("Attendance History")
        cols = ("RecID", "Name", "EmpID", "Date", "Time")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=120)
        for r in rows:
            tree.insert("", tk.END, values=r)
        tree.pack(fill=tk.BOTH, expand=True)

# ---------- run ----------
if __name__ == "__main__":
    init_db()
    root = tk.Tk()
    app = AttendanceApp(root)
    root.mainloop()
