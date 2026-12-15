"""
Authentication module for Predictive Analytic System for Employee Attrition.

Integration:
    from auth import require_login
    logged_in_user = require_login(parent=root)

Requires:
    pip install ttkbootstrap opencv-contrib-python numpy

Notes:
- Passwords are stored as PBKDF2-HMAC-SHA256 hashes (never plain text).
- Face templates are stored locally as OpenCV LBPH YAML files.
- LBPH face matching is a practical prototype, NOT high-security biometric
  authentication. Add liveness detection before relying on face-only access.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import time
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
import ttkbootstrap as ttk
from ttkbootstrap.constants import *


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "auth_users.db"
FACE_DIR = BASE_DIR / "face_data"
FACE_DIR.mkdir(exist_ok=True)

PBKDF2_ITERATIONS = 310_000
FACE_SIZE = (200, 200)
FACE_MATCH_THRESHOLD = 80.0
SAMPLES_REQUIRED = 25


def _connect():
    """Open the existing database and add role support without deleting data."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            face_file TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()
    }
    if "role" not in columns:
        conn.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'employee'"
        )
    conn.commit()
    return conn


def get_user_role(username: str) -> str | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT role FROM users WHERE username=?", (username,)
        ).fetchone()
    return row[0] if row else None


def _is_admin(username: str) -> bool:
    return get_user_role(username) == "admin"


def _hash_password(password: str, salt_hex: str | None = None):
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return digest.hex(), salt.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    actual, _ = _hash_password(password, salt_hex)
    return secrets.compare_digest(actual, expected_hash)


def _face_model_path(username: str) -> Path:
    safe = hashlib.sha256(username.casefold().encode("utf-8")).hexdigest()[:24]
    return FACE_DIR / f"{safe}.yml"


def _make_detector():
    #cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade_path = Path("D:/Python/AI Engineering level 1/AIProject/haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError("OpenCV face detector ကို ဖွင့်မရပါ။")
    return detector


def _capture_face_samples(window_title: str, required: int = SAMPLES_REQUIRED):
    """Capture face samples from the default webcam. Press Q/ESC to cancel."""
    detector = _make_detector()
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    
    #cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Webcam ကို ဖွင့်မရပါ။ Camera ချိတ်ဆက်မှုကို စစ်ဆေးပါ။")

    samples = []
    last_capture = 0.0
    try:
        while len(samples) < required:
            ok, frame = cap.read()
          
            if not ok:
                raise RuntimeError("Webcam မှ ပုံရိပ်ရယူမရပါ။")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(100, 100)
            )

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (45, 190, 90), 2)

            cv2.putText(
                frame, f"Face samples: {len(samples)}/{required}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 190, 90), 2
            )
            cv2.putText(
                frame, "Look at camera; move head slightly. Q = cancel",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )

            now = time.time()
            if len(faces) == 1 and now - last_capture >= 0.18:
                x, y, w, h = faces[0]
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, FACE_SIZE)
                face = cv2.equalizeHist(face)
                samples.append(face)
                last_capture = now

            cv2.imshow(window_title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return None
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return samples


def _train_and_save_face(username: str, samples):
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV Face module မတွေ့ပါ။ 'opencv-contrib-python' ကို install လုပ်ပါ။"
        )
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8
    )
    labels = np.zeros(len(samples), dtype=np.int32)
    recognizer.train(samples, labels)
    path = _face_model_path(username)
    recognizer.save(str(path))
    return path


def _recognize_user_face(username: str) -> bool:
    model_path = _face_model_path(username)
    if not model_path.exists():
        raise RuntimeError("ဒီ User အတွက် Face ID မှတ်ပုံတင်ထားခြင်း မရှိသေးပါ။")

    detector = _make_detector()
    #cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Webcam ကို ဖွင့်မရပါ။")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(model_path))
    deadline = time.time() + 20
    matched_frames = 0
    print(f"Starting face recognition for {username}...")

    try:
        while time.time() < deadline:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(100, 100)
            )

            status = "Position your face in the camera"
            if len(faces) == 1:
                x, y, w, h = faces[0]
                face = cv2.resize(gray[y:y+h, x:x+w], FACE_SIZE)
                face = cv2.equalizeHist(face)
                label, confidence = recognizer.predict(face)
                if label == 0 and confidence <= FACE_MATCH_THRESHOLD:
                    matched_frames += 1
                    status = f"Face matched ({matched_frames}/5)"
                else:
                    matched_frames = 0
                    status = "Face not recognized"
                cv2.rectangle(frame, (x, y), (x+w, y+h), (45, 190, 90), 2)
                print(f"Face recognized: {status}")
            cv2.putText(frame, status, (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 190, 90), 2)
            cv2.putText(frame, "Q / ESC = cancel", (15, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Face ID - Employee Attrition System", frame)

            if matched_frames >= 5:
                return True
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return False
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return False


class LoginDialog:
    def __init__(self, parent):
        self.parent = parent
        self.result = None
        self.win = tk.Toplevel(parent)
        self.win.title("Secure Login | Employee Attrition Analytics")
        self.win.geometry("560x900")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self._cancel)

        self._center()
        self._build()
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()
        self.win.grab_set()
        self.username_entry.focus_set()

    def _center(self):
        self.win.update_idletasks()
        x = (self.win.winfo_screenwidth() - 560) // 2
        y = (self.win.winfo_screenheight() - 900) // 2
        self.win.geometry(f"560x900+{x}+{y}")

    def _build(self):
        outer = ttk.Frame(self.win, padding=28)
        outer.pack(fill=BOTH, expand=YES)

        brand = ttk.Frame(outer)
        brand.pack(fill=X, pady=(8, 22))
        ttk.Label(
            brand, text="EMPLOYEE ANALYTICS",
            font=("Segoe UI", 10, "bold"), bootstyle=PRIMARY
        ).pack()
        ttk.Label(
            brand, text="Secure Sign In",
            font=("Segoe UI", 23, "bold")
        ).pack(pady=(8, 3))
        ttk.Label(
            brand, text="Predictive Analytic System for Employee Attrition",
            font=("Segoe UI", 9), bootstyle=SECONDARY
        ).pack()

        form = ttk.Labelframe(outer, text="Account Login", padding=18)
        form.pack(fill=X, pady=(0, 14))

        ttk.Label(form, text="Username", font=("Segoe UI", 10, "bold")).pack(anchor=W)
        self.username_var = tk.StringVar()
        self.username_entry = ttk.Entry(
            form, textvariable=self.username_var, font=("Segoe UI", 11)
        )
        self.username_entry.pack(fill=X, ipady=7, pady=(5, 14))

        ttk.Label(form, text="Password", font=("Segoe UI", 10, "bold")).pack(anchor=W)
        self.password_var = tk.StringVar()
        self.password_entry = ttk.Entry(
            form, textvariable=self.password_var, show="●",
            font=("Segoe UI", 11)
        )
        self.password_entry.pack(fill=X, ipady=7, pady=(5, 14))
        self.password_entry.bind("<Return>", lambda _e: self._password_login())

        ttk.Button(
            form, text="SIGN IN WITH PASSWORD",
            bootstyle=PRIMARY, command=self._password_login
        ).pack(fill=X, ipady=5)

        ttk.Separator(outer).pack(fill=X, pady=12)
        ttk.Label(
            outer, text="OR USE FACE RECOGNITION",
            font=("Segoe UI", 9, "bold"), bootstyle=SECONDARY
        ).pack(pady=(0, 8))
        ttk.Button(
            outer, text="  Scan Face with Webcam",
            bootstyle=INFO, command=self._face_login
        ).pack(fill=X, ipady=7)

        ttk.Label(
            outer, text="Face recognition is an additional sign-in method.\n"
                        "Password login remains available as a fallback.",
            font=("Segoe UI", 8), bootstyle=SECONDARY, justify=CENTER
        ).pack(pady=(14, 0))

    def _password_login(self):
        username = self.username_var.get().strip()
        password = self.password_var.get()
        if not username or not password:
            messagebox.showwarning("Missing details", "Username နှင့် Password ထည့်ပါ။", parent=self.win)
            return

        with _connect() as conn:
            row = conn.execute(
                "SELECT password_hash, password_salt FROM users WHERE username=?",
                (username,)
            ).fetchone()

        if row and _verify_password(password, row[1], row[0]):
            self.result = username
            self.win.destroy()
        else:
            messagebox.showerror("Login Failed", "Username သို့မဟုတ် Password မှားနေပါသည်။", parent=self.win)

    def _face_login(self):
        username = self.username_var.get().strip()
        if not username:
            messagebox.showwarning(
                "Username လိုအပ်ပါသည်",
                "Face ID မစစ်ဆေးမီ Username ကို အရင်ထည့်ပါ။",
                parent=self.win
            )
            return

        with _connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM users WHERE username=?", (username,)
            ).fetchone()
        if not exists:
            messagebox.showerror("User မတွေ့ပါ", "ဒီ Username ကို Register လုပ်ထားခြင်း မရှိပါ။", parent=self.win)
            return

        self.win.withdraw()
        try:
            matched = _recognize_user_face(username)
        except Exception as exc:
            messagebox.showerror("Face ID Error", str(exc), parent=self.win)
            matched = False
        finally:
            if self.win.winfo_exists():
                self.win.deiconify()
                self.win.lift()

        if matched:
            self.result = username
            self.win.destroy()
        else:
            messagebox.showwarning(
                "Face မအောင်မြင်ပါ",
                "Face ကို အတည်မပြုနိုင်ပါ။ Username/Password ဖြင့် Login ဝင်နိုင်ပါသည်။",
                parent=self.win
            )

    def _cancel(self):
        self.result = None
        self.win.destroy()


class AdminConsole:
    """Admin-only user management window."""
    def __init__(self, parent, admin_username: str):
        self.admin_username = admin_username
        self.win = tk.Toplevel(parent)
        self.win.title("Administrator Console")
        self.win.geometry("720x560")
        self.win.minsize(620, 440)
        # Do not make this window transient to the hidden root window.
        # The main application keeps its root withdrawn until login completes.
        self.win.protocol("WM_DELETE_WINDOW", self.win.destroy)

        outer = ttk.Frame(self.win, padding=20)
        outer.pack(fill=BOTH, expand=YES)

        ttk.Label(
            outer, text="Administrator Console",
            font=("Segoe UI", 20, "bold")
        ).pack(anchor=W)
        ttk.Label(
            outer, text=f"Signed in as: {admin_username}  |  Role: ADMIN",
            bootstyle=SUCCESS
        ).pack(anchor=W, pady=(4, 14))

        actions = ttk.Frame(outer)
        actions.pack(fill=X, pady=(0, 12))
        ttk.Button(
            actions, text="+ Create Employee Account & Register Face",
            bootstyle=SUCCESS, command=self._open_register
        ).pack(side=LEFT)
        ttk.Button(
            actions, text="Refresh",
            bootstyle="info-outline", command=self._refresh_users
        ).pack(side=RIGHT)

        list_box = ttk.Labelframe(outer, text="Registered Users", padding=10)
        list_box.pack(fill=BOTH, expand=YES)
        self.tree = ttk.Treeview(
            list_box, columns=("username", "role", "created"),
            show="headings", height=12
        )
        self.tree.heading("username", text="Username")
        self.tree.heading("role", text="Role")
        self.tree.heading("created", text="Created At")
        self.tree.column("username", width=220)
        self.tree.column("role", width=110, anchor=CENTER)
        self.tree.column("created", width=200, anchor=CENTER)
        self.tree.pack(fill=BOTH, expand=YES)

        ttk.Label(
            outer,
            text="မှတ်ချက် - Employee account များသည် Login နှင့် Dashboard ကိုသာ အသုံးပြုနိုင်သည်။",
            bootstyle=SECONDARY
        ).pack(anchor=W, pady=(10, 0))

        self._refresh_users()
        self.win.update_idletasks()
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()
        self.win.grab_set()

    def _open_register(self):
        # Re-check permission at the point of action, not only by hiding UI.
        if not _is_admin(self.admin_username):
            messagebox.showerror(
                "Access denied", "Admin permission မရှိတော့ပါ။", parent=self.win
            )
            self.win.destroy()
            return
        register_dialog = RegisterDialog(
            self.win, admin_username=self.admin_username
        )
        self.win.wait_window(register_dialog.win)
        self._refresh_users()

    def _refresh_users(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        with _connect() as conn:
            rows = conn.execute(
                "SELECT username, role, created_at FROM users ORDER BY username"
            ).fetchall()
        for row in rows:
            self.tree.insert("", END, values=row)


class RegisterDialog:
    def __init__(self, parent, admin_username: str):
        self.parent = parent
        self.admin_username = admin_username
        self.win = tk.Toplevel(parent)
        self.win.title("Create Account & Register Face")
        self.win.geometry("560x900")
        self.win.resizable(False, False)
        self.win.transient(parent)
        self.win.grab_set()

        box = ttk.Frame(self.win, padding=24)
        box.pack(fill=BOTH, expand=YES)
        ttk.Label(box, text="Create New Account",
                  font=("Segoe UI", 19, "bold")).pack(anchor=W, pady=(0, 5))
        ttk.Label(box, text="Register a username, password and webcam face.",
                  bootstyle=SECONDARY).pack(anchor=W, pady=(0, 18))

        self.username = tk.StringVar()
        self.password = tk.StringVar()
        self.confirm = tk.StringVar()

        for label, var, show in (
            ("Username", self.username, ""),
            ("Password (at least 8 characters)", self.password, "●"),
            ("Confirm Password", self.confirm, "●"),
        ):
            ttk.Label(box, text=label, font=("Segoe UI", 9, "bold")).pack(anchor=W)
            ttk.Entry(box, textvariable=var, show=show).pack(fill=X, ipady=6, pady=(4, 12))

        ttk.Button(
            box, text="REGISTER ACCOUNT & CAPTURE FACE",
            bootstyle=SUCCESS, command=self._create
        ).pack(fill=X, ipady=7, pady=(8, 0))
        ttk.Button(
            box, text="Cancel", bootstyle="secondary-outline",
            command=self.win.destroy
        ).pack(fill=X, pady=(8, 0))

    def _create(self):
        # Permission enforcement: direct calls cannot bypass the Admin UI.
        if not _is_admin(self.admin_username):
            messagebox.showerror(
                "Access denied", "Employee account များတွင် Register လုပ်ခွင့်မရှိပါ။",
                parent=self.win
            )
            self.win.destroy()
            return

        username = self.username.get().strip()
        password = self.password.get()
        confirm = self.confirm.get()

        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
            messagebox.showwarning(
                "Invalid Username",
                "Username သည် အင်္ဂလိပ်အက္ခရာ၊ ဂဏန်း၊ dot၊ dash၊ underscore သာပါဝင်ပြီး 3-32 လုံး ဖြစ်ရပါမည်။",
                parent=self.win
            )
            return
        if len(password) < 8:
            messagebox.showwarning("Weak Password", "Password အနည်းဆုံး 8 လုံး ထားပါ။", parent=self.win)
            return
        if password != confirm:
            messagebox.showwarning("Password မတူပါ", "Password နှစ်ခု တူညီရပါမည်။", parent=self.win)
            return

        with _connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM users WHERE username=?", (username,)
            ).fetchone()
        if exists:
            messagebox.showerror("Account Exists", "ဒီ Username ရှိပြီးသားဖြစ်သည်။", parent=self.win)
            return

        try:
            samples = _capture_face_samples(
                "Register Face - Employee Attrition System"
            )
            if not samples:
                messagebox.showinfo("Cancelled", "Face registration ကို ပယ်ဖျက်လိုက်ပါပြီ။", parent=self.win)
                return

            model_path = _train_and_save_face(username, samples)
            password_hash, salt = _hash_password(password)
            with _connect() as conn:
                conn.execute(
                    "INSERT INTO users (username, password_hash, password_salt, face_file, role) "
                    "VALUES (?, ?, ?, ?, 'employee')",
                    (username, password_hash, salt, model_path.name)
                )
                conn.commit()

            messagebox.showinfo(
                "Registration Complete",
                f"{username} အတွက် Account နှင့် Face ID မှတ်ပုံတင်ပြီးပါပြီ။\n"
                "ယခု Login ပြန်ဝင်နိုင်ပါပြီ။",
                parent=self.win
            )
            self.win.destroy()
        except Exception as exc:
            messagebox.showerror("Registration Error", str(exc), parent=self.win)


def require_login(parent):
    """
    Display login, then open user management only for an authenticated admin.
    Return the authenticated username, or None when login is cancelled.
    """
    dialog = LoginDialog(parent)
    parent.wait_window(dialog.win)

    username = dialog.result
    if not username:
        return None

    role = get_user_role(username)
    if role == "admin":
        admin_console = AdminConsole(parent, username)
        parent.update_idletasks()
        admin_console.win.deiconify()
        admin_console.win.lift()
        admin_console.win.focus_force()
        parent.wait_window(admin_console.win)
    else:
        # Explicit feedback helps identify an account that was not promoted.
        messagebox.showinfo(
            "Login Successful",
            f"Login အောင်မြင်ပါသည်။\\nUsername: {username}\\nRole: Employee",
            parent=parent
        )

    return username
