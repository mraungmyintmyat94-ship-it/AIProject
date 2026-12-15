"""ArcFace + active liveness authentication for Employee Attrition System.

Drop-in replacement for the project's auth.py. Keeps require_login(parent),
get_user_role(username), and show_admin_console(parent, username) APIs.

Security note: blink/head-turn challenge is active liveness, not certified PAD.
It is not sufficient against sophisticated replay/deepfake attacks.
"""
from __future__ import annotations

import hashlib
import json
import random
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

try:
    import mediapipe as mp
except Exception:
    mp = None

try:
    from insightface.app import FaceAnalysis
except Exception:
    FaceAnalysis = None

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "auth_users.db"
FACE_DIR = BASE_DIR / "face_data"
FACE_DIR.mkdir(exist_ok=True)

PBKDF2_ITERATIONS = 310_000
SAMPLES_REQUIRED = 18
FACE_SIMILARITY_THRESHOLD = 0.45  # Must be calibrated with real genuine/impostor tests.
CAMERA_INDEX = 1  # Change to 0 if this computer's webcam is camera index 0.
CAMERA_BACKEND = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
MODEL_NAME = "buffalo_l"

_ARCFACE_APP = None
_FACE_MESH = None


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY COLLATE NOCASE,
        password_hash TEXT NOT NULL,
        password_salt TEXT NOT NULL,
        face_file TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        role TEXT NOT NULL DEFAULT 'employee'
    )""")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "role" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'employee'")
    conn.commit()
    return conn


def get_user_role(username: str) -> str | None:
    with _connect() as conn:
        row = conn.execute("SELECT role FROM users WHERE username=?", (username,)).fetchone()
    return row[0] if row else None


def _is_admin(username: str) -> bool:
    return get_user_role(username) == "admin"


def _hash_password(password: str, salt_hex: str | None = None):
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return digest.hex(), salt.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    actual, _ = _hash_password(password, salt_hex)
    return secrets.compare_digest(actual, expected_hash)


def _safe_user_file(username: str) -> Path:
    key = hashlib.sha256(username.casefold().encode("utf-8")).hexdigest()[:24]
    return FACE_DIR / f"{key}_arcface.npz"


def _get_arcface():
    global _ARCFACE_APP
    if FaceAnalysis is None:
        raise RuntimeError("InsightFace မရှိပါ။ requirements_arcface.txt ကို install လုပ်ပါ။")
    if _ARCFACE_APP is None:
        app = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _ARCFACE_APP = app
    return _ARCFACE_APP


def _get_face_mesh():
    global _FACE_MESH
    if mp is None:
        raise RuntimeError("MediaPipe မရှိပါ။ requirements_arcface.txt ကို install လုပ်ပါ။")
    if _FACE_MESH is None:
        _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.55, min_tracking_confidence=0.55
        )
    return _FACE_MESH


def _open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Webcam မဖွင့်နိုင်ပါ။ auth.py ထဲက CAMERA_INDEX={CAMERA_INDEX} ကို 0 သို့မဟုတ် 1 ပြောင်းစမ်းပါ။"
        )
    return cap


def _get_single_face(frame):
    faces = _get_arcface().get(frame)
    if len(faces) != 1:
        return None
    face = faces[0]
    emb = np.asarray(face.normed_embedding, dtype=np.float32)
    norm = np.linalg.norm(emb)
    if norm < 1e-8:
        return None
    return emb / norm


def _landmark_metrics(frame):
    """Return eye aspect ratios and nose displacement from FaceMesh landmarks."""
    mesh = _get_face_mesh()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = mesh.process(rgb)
    if not result.multi_face_landmarks or len(result.multi_face_landmarks) != 1:
        return None
    lm = result.multi_face_landmarks[0].landmark
    # MediaPipe FaceMesh eye contours; normalized x/y coordinates.
    def p(i): return np.array([lm[i].x, lm[i].y], dtype=np.float32)
    def ear(ids):
        a, b, c, d, e, f = [p(i) for i in ids]
        den = 2.0 * np.linalg.norm(a - d)
        return float((np.linalg.norm(b-f) + np.linalg.norm(c-e)) / den) if den > 1e-6 else 0.0
    left_ear = ear((362, 385, 387, 263, 373, 380))
    right_ear = ear((33, 160, 158, 133, 153, 144))
    # Nose relative to eye-corner midpoint, normalized by inter-ocular distance.
    eye_mid = (p(33) + p(263)) / 2.0
    eye_dist = float(np.linalg.norm(p(33) - p(263)))
    yaw_proxy = float((p(1)[0] - eye_mid[0]) / eye_dist) if eye_dist > 1e-6 else 0.0
    return (left_ear + right_ear) / 2.0, yaw_proxy


def _draw_status(frame, status, detail=""):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 78), (25, 25, 25), -1)
    cv2.putText(frame, status[:70], (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (80, 230, 120), 2, cv2.LINE_AA)
    if detail:
        cv2.putText(frame, detail[:90], (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (245, 245, 245), 1, cv2.LINE_AA)


def _capture_registration_embeddings(username: str, required: int = SAMPLES_REQUIRED):
    """Collect diverse ArcFace embeddings after a simple active blink check."""
    cap = _open_camera()
    embeddings = []
    last_sample = 0.0
    blink_seen = False
    eye_closed = False
    deadline = time.time() + 120
    try:
        while len(embeddings) < required and time.time() < deadline:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Webcam frame မရရှိပါ။")
            metrics = _landmark_metrics(frame)
            if metrics:
                ear, _ = metrics
                if ear < 0.19:
                    eye_closed = True
                elif eye_closed and ear > 0.23:
                    blink_seen, eye_closed = True, False
            status = f"Face samples: {len(embeddings)}/{required}"
            detail = "မျက်တောင်တစ်ကြိမ်ခတ်ပြီး ကင်မရာကိုကြည့်ပါ။ Q = Cancel"
            if not blink_seen:
                status = "Liveness: Please blink once"
            elif metrics is None:
                status = "Keep exactly one face in view"
            else:
                emb = _get_single_face(frame)
                if emb is not None and time.time() - last_sample >= 0.45:
                    embeddings.append(emb)
                    last_sample = time.time()
            _draw_status(frame, status, detail)
            cv2.imshow("Register Face - ArcFace", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                return None
        if len(embeddings) < required:
            raise RuntimeError("Face samples မပြည့်ပါ။ အလင်းရောင်ကောင်းသောနေရာတွင် ပြန်လုပ်ပါ။")
        return np.asarray(embeddings, dtype=np.float32)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _save_face_template(username: str, embeddings: np.ndarray) -> Path:
    # Mean of normalized vectors, normalized again; retain sample vectors for robust comparison.
    mean = embeddings.mean(axis=0)
    mean /= max(float(np.linalg.norm(mean)), 1e-8)
    path = _safe_user_file(username)
    np.savez_compressed(path, mean=mean.astype(np.float32), samples=embeddings.astype(np.float32),
                        model=np.array(MODEL_NAME))
    return path


def _load_template(username: str):
    path = _safe_user_file(username)
    if not path.exists():
        raise RuntimeError("ဒီ User အတွက် ArcFace Template မရှိသေးပါ။ Admin Console မှ Face ကို ပြန် Register လုပ်ပါ။")
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["mean"], dtype=np.float32), np.asarray(data["samples"], dtype=np.float32)


def _cosine_score(a, b):
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8))


def _liveness_challenge(frame, challenge, blink_state):
    metrics = _landmark_metrics(frame)
    if metrics is None:
        return False, blink_state, "Keep one face visible"
    ear, yaw = metrics
    # Blink challenge: detect closed then reopened eyes.
    if challenge == "blink":
        closed, seen = blink_state
        if ear < 0.18:
            closed = True
        if closed and ear > 0.23:
            seen = True
        return seen, (closed, seen), "Please blink once"
    # Ask user to move nose toward the corresponding side of the displayed frame.
    # Require sustained displacement across several frames to reduce single-frame noise.
    side = -1 if challenge == "screen-left" else 1
    return side * yaw > 0.16, blink_state, f"Turn your head toward screen {'left' if side < 0 else 'right'}"


def _recognize_user_face(username: str) -> bool:
    template, samples = _load_template(username)
    cap = _open_camera()
    # Randomize order; the requested action is not predictable before the scan.
    challenges = ["blink", random.choice(["screen-left", "screen-right"])]
    random.shuffle(challenges)
    challenge_index = 0
    blink_state = (False, False)
    action_hits = 0
    face_scores = []
    start = time.time()
    deadline = start + 35
    try:
        while time.time() < deadline:
            ok, frame = cap.read()
            if not ok:
                break
            emb = _get_single_face(frame)
            if emb is None:
                _draw_status(frame, "Show exactly one face", "No face or multiple faces detected")
                cv2.imshow("Secure Face Login - ArcFace + Liveness", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27): return False
                continue
            score = _cosine_score(emb, template)
            face_scores.append(score)
            challenge = challenges[challenge_index]
            passed, blink_state, prompt = _liveness_challenge(frame, challenge, blink_state)
            if passed:
                action_hits += 1
            elif challenge != "blink":
                action_hits = 0
            if action_hits >= (3 if challenge != "blink" else 1):
                challenge_index += 1
                action_hits = 0
                blink_state = (False, False)
            status = f"ArcFace similarity: {score:.3f}"
            detail = f"Liveness {challenge_index}/{len(challenges)} — {prompt}"
            if challenge_index >= len(challenges):
                recent = face_scores[-12:]
                avg_score = float(np.mean(recent)) if recent else 0.0
                if len(recent) >= 5 and avg_score >= FACE_SIMILARITY_THRESHOLD and min(recent) >= FACE_SIMILARITY_THRESHOLD - 0.06:
                    _draw_status(frame, "Identity + Liveness verified", f"Similarity {avg_score:.3f}. Press Q or wait.")
                    cv2.imshow("Secure Face Login - ArcFace + Liveness", frame)
                    cv2.waitKey(700)
                    return True
                if len(recent) >= 5 and avg_score < FACE_SIMILARITY_THRESHOLD:
                    _draw_status(frame, "Face does not match this account", f"Similarity {avg_score:.3f}")
                else:
                    _draw_status(frame, "Checking identity...", f"Similarity {avg_score:.3f}")
            else:
                _draw_status(frame, status, detail)
            cv2.imshow("Secure Face Login - ArcFace + Liveness", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27): return False
        return False
    finally:
        cap.release()
        cv2.destroyAllWindows()


class LoginDialog:
    def __init__(self, parent):
        self.parent, self.result = parent, None
        self.win = tk.Toplevel(parent)
        self.win.title("Secure Login | Employee Attrition Analytics")
        self.win.geometry("560x700")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self._cancel)
        self._center(); self._build()
        self.win.deiconify(); self.win.lift(); self.win.focus_force(); self.win.grab_set()
        self.username_entry.focus_set()

    def _center(self):
        self.win.update_idletasks()
        x = (self.win.winfo_screenwidth() - 560) // 2
        y = (self.win.winfo_screenheight() - 700) // 2
        self.win.geometry(f"560x700+{x}+{y}")

    def _build(self):
        outer = ttk.Frame(self.win, padding=28); outer.pack(fill=BOTH, expand=YES)
        ttk.Label(outer, text="EMPLOYEE ANALYTICS", font=("Segoe UI", 10, "bold"), bootstyle=PRIMARY).pack(pady=(8, 4))
        ttk.Label(outer, text="Secure Sign In", font=("Segoe UI", 23, "bold")).pack(pady=(4, 3))
        ttk.Label(outer, text="Predictive Analytic System for Employee Attrition", bootstyle=SECONDARY).pack(pady=(0, 22))
        form = ttk.Labelframe(outer, text="Account Login", padding=18); form.pack(fill=X)
        ttk.Label(form, text="Username", font=("Segoe UI", 10, "bold")).pack(anchor=W)
        self.username_var = tk.StringVar(); self.username_entry = ttk.Entry(form, textvariable=self.username_var, font=("Segoe UI", 11))
        self.username_entry.pack(fill=X, ipady=7, pady=(5, 14))
        ttk.Label(form, text="Password", font=("Segoe UI", 10, "bold")).pack(anchor=W)
        self.password_var = tk.StringVar(); self.password_entry = ttk.Entry(form, textvariable=self.password_var, show="●", font=("Segoe UI", 11))
        self.password_entry.pack(fill=X, ipady=7, pady=(5, 14)); self.password_entry.bind("<Return>", lambda _e: self._password_login())
        ttk.Button(form, text="SIGN IN WITH PASSWORD", bootstyle=PRIMARY, command=self._password_login).pack(fill=X, ipady=5)
        ttk.Separator(outer).pack(fill=X, pady=16)
        ttk.Label(outer, text="OR USE ARCFACE + LIVENESS", font=("Segoe UI", 9, "bold"), bootstyle=SECONDARY).pack(pady=(0, 8))
        ttk.Button(outer, text="Scan Face with Webcam", bootstyle=INFO, command=self._face_login).pack(fill=X, ipady=7)
        ttk.Label(outer, text="Face login requires a live blink and head-turn challenge.\nPassword login remains available as a fallback.", font=("Segoe UI", 8), bootstyle=SECONDARY, justify=CENTER).pack(pady=(18, 0))

    def _password_login(self):
        username, password = self.username_var.get().strip(), self.password_var.get()
        if not username or not password:
            messagebox.showwarning("Missing details", "Username နှင့် Password ထည့်ပါ။", parent=self.win); return
        with _connect() as conn:
            row = conn.execute("SELECT password_hash, password_salt FROM users WHERE username=?", (username,)).fetchone()
        if row and _verify_password(password, row[1], row[0]):
            self.result = username; self.win.destroy()
        else:
            messagebox.showerror("Login Failed", "Username သို့မဟုတ် Password မှားနေပါသည်။", parent=self.win)

    def _face_login(self):
        username = self.username_var.get().strip()
        if not username:
            messagebox.showwarning("Username လိုအပ်ပါသည်", "Face ID မစစ်ဆေးမီ Username ထည့်ပါ။", parent=self.win); return
        with _connect() as conn:
            exists = conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone()
        if not exists:
            messagebox.showerror("User မတွေ့ပါ", "ဒီ Username ကို Register လုပ်ထားခြင်း မရှိပါ။", parent=self.win); return
        self.win.withdraw()
        try:
            matched = _recognize_user_face(username)
        except Exception as exc:
            messagebox.showerror("Face ID Error", str(exc), parent=self.win); matched = False
        finally:
            if self.win.winfo_exists(): self.win.deiconify(); self.win.lift()
        if matched:
            self.result = username; self.win.destroy()
        else:
            messagebox.showwarning("Face မအောင်မြင်ပါ", "Face သို့မဟုတ် Liveness စစ်ဆေးမှု မအောင်မြင်ပါ။ Password ဖြင့် Login ဝင်နိုင်ပါသည်။", parent=self.win)

    def _cancel(self):
        self.result = None; self.win.destroy()


class AdminConsole:
    def __init__(self, parent, admin_username: str):
        if not _is_admin(admin_username):
            messagebox.showerror("Access Denied", "Admin ခွင့်ပြုချက် မရှိပါ။", parent=parent); return
        self.admin_username = admin_username
        self.win = tk.Toplevel(parent); self.win.title("Admin Console | User Management")
        self.win.geometry("780x520"); self.win.transient(parent); self.win.grab_set()
        box = ttk.Frame(self.win, padding=18); box.pack(fill=BOTH, expand=YES)
        ttk.Label(box, text=f"Admin Console — {admin_username}", font=("Segoe UI", 17, "bold")).pack(anchor=W, pady=(0, 8))
        ttk.Label(box, text="Account ဖန်တီးခြင်းနှင့် Face ပြန်လည်မှတ်ပုံတင်ခြင်းကို Admin သာ လုပ်နိုင်ပါသည်။", bootstyle=SECONDARY).pack(anchor=W, pady=(0, 10))
        cols = ("username", "role", "created_at")
        self.tree = ttk.Treeview(box, columns=cols, show="headings", height=13)
        for col, title, width in (("username", "Username", 190), ("role", "Role", 100), ("created_at", "Created At", 250)):
            self.tree.heading(col, text=title); self.tree.column(col, width=width)
        self.tree.pack(fill=BOTH, expand=YES, pady=(0, 12))
        actions = ttk.Frame(box); actions.pack(fill=X)
        ttk.Button(actions, text="+ Create Employee Account", bootstyle=SUCCESS, command=self._create_employee).pack(side=LEFT)
        ttk.Button(actions, text="Re-register Selected Face", bootstyle=WARNING, command=self._reregister_face).pack(side=LEFT, padx=8)
        ttk.Button(actions, text="Refresh", bootstyle=INFO, command=self._refresh).pack(side=LEFT)
        ttk.Button(actions, text="Close", bootstyle="secondary-outline", command=self.win.destroy).pack(side=RIGHT)
        self._refresh()

    def _refresh(self):
        for item in self.tree.get_children(): self.tree.delete(item)
        with _connect() as conn:
            rows = conn.execute("SELECT username, role, created_at FROM users ORDER BY role, username").fetchall()
        for row in rows: self.tree.insert("", END, values=row)

    def _selected_username(self):
        selected = self.tree.selection()
        if not selected: return None
        return self.tree.item(selected[0], "values")[0]

    def _create_employee(self):
        if not _is_admin(self.admin_username):
            messagebox.showerror("Access Denied", "Admin ခွင့်ပြုချက် မရှိပါ။", parent=self.win); self.win.destroy(); return
        dialog = RegisterDialog(self.win, self.admin_username)
        if dialog.win is not None: self.win.wait_window(dialog.win)
        if self.win.winfo_exists(): self._refresh()

    def _reregister_face(self):
        if not _is_admin(self.admin_username):
            messagebox.showerror("Access Denied", "Admin ခွင့်ပြုချက် မရှိပါ။", parent=self.win); return
        username = self._selected_username()
        if not username:
            messagebox.showinfo("Select Employee", "Face ပြန် Register လုပ်မည့် Employee ကို ရွေးပါ။", parent=self.win); return
        if not messagebox.askyesno("Confirm", f"{username} ၏ Face Template ကို အသစ်ပြန်မှတ်ပုံတင်မလား?", parent=self.win): return
        self.win.withdraw()
        try:
            embs = _capture_registration_embeddings(username)
            if embs is None: return
            path = _save_face_template(username, embs)
            with _connect() as conn:
                conn.execute("UPDATE users SET face_file=? WHERE username=?", (path.name, username)); conn.commit()
            messagebox.showinfo("Success", f"{username} ၏ ArcFace Template အသစ်ကို သိမ်းပြီးပါပြီ။", parent=self.win)
        except Exception as exc:
            messagebox.showerror("Registration Error", str(exc), parent=self.win)
        finally:
            if self.win.winfo_exists(): self.win.deiconify(); self.win.lift()


def show_admin_console(parent, username: str):
    if not _is_admin(username):
        messagebox.showerror("Access Denied", "ဤလုပ်ဆောင်ချက်ကို Admin သာ အသုံးပြုနိုင်ပါသည်။", parent=parent); return
    AdminConsole(parent, username)


class RegisterDialog:
    def __init__(self, parent, admin_username: str):
        self.parent, self.admin_username = parent, admin_username
        self.win = None
        if not _is_admin(admin_username):
            messagebox.showerror("Access Denied", "Admin ခွင့်ပြုချက် မရှိပါ။", parent=parent); return
        self.win = tk.Toplevel(parent); self.win.title("Create Employee Account & Register ArcFace")
        self.win.geometry("560x560"); self.win.resizable(False, False); self.win.transient(parent); self.win.grab_set()
        box = ttk.Frame(self.win, padding=24); box.pack(fill=BOTH, expand=YES)
        ttk.Label(box, text="Create New Employee Account", font=("Segoe UI", 19, "bold")).pack(anchor=W, pady=(0, 5))
        ttk.Label(box, text="Admin သာ Employee Account ဖန်တီးနိုင်ပါသည်။", bootstyle=SECONDARY).pack(anchor=W, pady=(0, 18))
        self.username, self.password, self.confirm = tk.StringVar(), tk.StringVar(), tk.StringVar()
        for label, var, show in (("Username", self.username, ""), ("Password (at least 8 characters)", self.password, "●"), ("Confirm Password", self.confirm, "●")):
            ttk.Label(box, text=label, font=("Segoe UI", 9, "bold")).pack(anchor=W)
            ttk.Entry(box, textvariable=var, show=show).pack(fill=X, ipady=6, pady=(4, 12))
        ttk.Button(box, text="CREATE ACCOUNT & REGISTER ARCFACE", bootstyle=SUCCESS, command=self._create).pack(fill=X, ipady=7, pady=(8, 0))
        ttk.Button(box, text="Cancel", bootstyle="secondary-outline", command=self.win.destroy).pack(fill=X, pady=(8, 0))

    def _create(self):
        if not _is_admin(self.admin_username):
            messagebox.showerror("Access Denied", "Admin ခွင့်ပြုချက် မရှိပါ။", parent=self.win); self.win.destroy(); return
        username, password, confirm = self.username.get().strip(), self.password.get(), self.confirm.get()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
            messagebox.showwarning("Invalid Username", "Username သည် အင်္ဂလိပ်အက္ခရာ၊ ဂဏန်း၊ dot၊ dash၊ underscore 3-32 လုံး ဖြစ်ရပါမည်။", parent=self.win); return
        if len(password) < 8:
            messagebox.showwarning("Weak Password", "Password အနည်းဆုံး 8 လုံး ထားပါ။", parent=self.win); return
        if password != confirm:
            messagebox.showwarning("Password မတူပါ", "Password နှစ်ခု တူညီရပါမည်။", parent=self.win); return
        with _connect() as conn:
            if conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                messagebox.showerror("Account Exists", "ဒီ Username ရှိပြီးသားဖြစ်သည်။", parent=self.win); return
        self.win.withdraw()
        try:
            embeddings = _capture_registration_embeddings(username)
            if embeddings is None:
                self.win.deiconify(); return
            path = _save_face_template(username, embeddings)
            password_hash, salt = _hash_password(password)
            with _connect() as conn:
                conn.execute("INSERT INTO users (username,password_hash,password_salt,face_file,role) VALUES (?,?,?,?, 'employee')",
                             (username, password_hash, salt, path.name)); conn.commit()
            messagebox.showinfo("Registration Complete", f"{username} အတွက် Account နှင့် ArcFace Template မှတ်ပုံတင်ပြီးပါပြီ။", parent=self.win)
            self.win.destroy()
        except Exception as exc:
            messagebox.showerror("Registration Error", str(exc), parent=self.win)
            if self.win.winfo_exists(): self.win.deiconify()


def require_login(parent):
    dialog = LoginDialog(parent)
    parent.wait_window(dialog.win)
    return dialog.result
