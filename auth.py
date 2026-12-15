"""
ArcFace + RGB Liveness authentication for Employee Attrition System.

Keeps the existing SQLite users table and public API:
    require_login(parent)
    get_user_role(username)
    show_admin_console(parent, username)

Existing LBPH face files are NOT deleted. They are not compatible with ArcFace;
employees whose face_file points to an old .yml file must be enrolled again by
an administrator. Password hashes and user roles remain unchanged.

This is a local prototype. RGB liveness reduces simple photo attacks but is not
a guarantee against every spoof (e.g. sophisticated replay/deepfake attacks).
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
from insightface.app import FaceAnalysis


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "auth_users.db"
FACE_DIR = BASE_DIR / "face_data"
FACE_DIR.mkdir(exist_ok=True)

PBKDF2_ITERATIONS = 310_000
SAMPLES_REQUIRED = 15
FACE_MATCH_THRESHOLD = 0.45  # cosine similarity; validate with real users/camera
LIVENESS_THRESHOLD = 0.80
CAMERA_INDEXES = (1, 0, 2)  # Prefer the camera confirmed to show the real face
CAMERA_BACKEND = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY

_FACE_APP: FaceAnalysis | None = None


def _connect() -> sqlite3.Connection:
    """Open the existing DB and add only the missing role column."""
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
    columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
    if "role" not in columns:
        conn.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'employee'"
        )
    conn.commit()
    return conn


def get_user_role(username: str) -> str | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT role FROM users WHERE username=? COLLATE NOCASE",
            (username,),
        ).fetchone()
    return str(row[0]).lower() if row else None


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


def _safe_face_path(username: str) -> Path:
    key = hashlib.sha256(username.casefold().encode("utf-8")).hexdigest()[:24]
    return FACE_DIR / f"{key}.npz"


def _get_face_app() -> FaceAnalysis:
    """Load the already-installed buffalo_l + liveness models once."""
    global _FACE_APP
    if _FACE_APP is None:
        _FACE_APP = FaceAnalysis(
            name="buffalo_l",
            addons=["liveness"],
            liveness_mode="normal",
            liveness_threshold=LIVENESS_THRESHOLD,
            providers=["CPUExecutionProvider"],
        )
        _FACE_APP.prepare(ctx_id=-1, det_size=(640, 640))
    return _FACE_APP


def _open_camera():
    errors = []
    for index in CAMERA_INDEXES:
        cap = cv2.VideoCapture(index, CAMERA_BACKEND)
        if cap.isOpened():
            # Request a moderate resolution for CPU inference.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, index
        cap.release()
        errors.append(str(index))
    raise RuntimeError(
        "Webcam ဖွင့်မရပါ။ Camera index 0, 1, 2 ကို စမ်းပြီးပါပြီ။ "
        "အခြား Camera သုံးနေသော application များကို ပိတ်ပြီး ပြန်စမ်းပါ။"
    )


def _face_status(face) -> tuple[bool, str]:
    live = getattr(face, "liveness", None)
    if live is None:
        return False, "Liveness result မရရှိပါ။"
    if live.status == "input_rejected":
        return False, "မျက်နှာပတ်ဝန်းကျင် ပုံရိပ်မပြည့်စုံပါ။ Camera မှ အနည်းငယ်ခွာပါ။"
    if live.status != "ok":
        return False, "Liveness စစ်ဆေးမှု မအောင်မြင်ပါ။"
    if live.is_live is not True:
        return False, f"Real face မဟုတ်နိုင်ပါ (score={live.live_score:.2f})"
    return True, f"LIVE ({live.live_score:.2f})"


def _capture_face_embeddings(window_title: str, required: int = SAMPLES_REQUIRED):
    """Capture only one detected face per frame after a positive liveness result."""
    app = _get_face_app()
    cap, camera_index = _open_camera()
    embeddings: list[np.ndarray] = []
    last_capture = 0.0
    deadline = time.time() + 180

    try:
        while len(embeddings) < required and time.time() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Webcam မှ ပုံရိပ်ရယူမရပါ။")

            faces = app.get(frame)
            status = "မျက်နှာကို Camera အလယ်တွင်ထားပါ"
            color = (0, 220, 220)

            if len(faces) == 1:
                face = faces[0]
                x1, y1, x2, y2 = face.bbox.astype(int)
                live_ok, live_text = _face_status(face)
                status = live_text
                color = (40, 190, 90) if live_ok else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                now = time.time()
                if live_ok and now - last_capture >= 0.35:
                    emb = getattr(face, "embedding", None)
                    if emb is not None:
                        vector = np.asarray(emb, dtype=np.float32)
                        norm = float(np.linalg.norm(vector))
                        if norm > 0:
                            embeddings.append(vector / norm)
                            last_capture = now
            elif len(faces) > 1:
                status = "လူတစ်ဦးတည်းသာ Camera ရှေ့တွင် ရှိပါစေ"
                color = (0, 0, 255)

            cv2.putText(
                frame, f"Face samples: {len(embeddings)}/{required}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 90), 2
            )
            cv2.putText(
                frame, status[:75], (15, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
            )
            cv2.putText(
                frame, f"Camera {camera_index} | Q / ESC = cancel",
                (15, frame.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
            cv2.imshow(window_title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return None

        if len(embeddings) < required:
            raise RuntimeError("သတ်မှတ်ထားသောအချိန်အတွင်း Face samples မပြည့်စုံပါ။")
        return embeddings
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _save_face_template(username: str, embeddings: list[np.ndarray]) -> Path:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 3:
        raise ValueError("Face embedding data မမှန်ကန်ပါ။")
    mean_vector = matrix.mean(axis=0)
    norm = float(np.linalg.norm(mean_vector))
    if norm <= 0:
        raise ValueError("Face embedding ကို တွက်ချက်မရပါ။")
    template = mean_vector / norm

    path = _safe_face_path(username)
    temp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp_path, embedding=template)
    temp_path.replace(path)
    return path


def _load_face_template(username: str) -> np.ndarray:
    path = _safe_face_path(username)
    if not path.exists():
        raise RuntimeError(
            "ဒီ User အတွက် ArcFace Template မရှိသေးပါ။ "
            "Admin မှ Face ကို ပြန်လည် Register လုပ်ပေးပါ။"
        )
    with np.load(path, allow_pickle=False) as data:
        vector = np.asarray(data["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if vector.ndim != 1 or norm <= 0:
        raise RuntimeError("သိမ်းထားသော Face Template ပျက်စီးနေပါသည်။")
    return vector / norm


def _recognize_user_face(username: str) -> bool:
    """Require positive liveness and a matching ArcFace embedding over several frames."""
    target = _load_face_template(username)
    app = _get_face_app()
    cap, camera_index = _open_camera()
    deadline = time.time() + 30
    matched_frames = 0
    last_processed = 0.0

    try:
        while time.time() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            faces = app.get(frame)
            status = "မျက်နှာကို Camera အလယ်တွင်ထားပါ"
            color = (0, 220, 220)

            if len(faces) == 1:
                face = faces[0]
                x1, y1, x2, y2 = face.bbox.astype(int)
                live_ok, live_text = _face_status(face)
                similarity = -1.0
                emb = getattr(face, "embedding", None)

                if live_ok and emb is not None:
                    candidate = np.asarray(emb, dtype=np.float32)
                    norm = float(np.linalg.norm(candidate))
                    if norm > 0:
                        candidate /= norm
                        similarity = float(np.dot(target, candidate))
                        if similarity >= FACE_MATCH_THRESHOLD:
                            now = time.time()
                            if now - last_processed >= 0.20:
                                matched_frames += 1
                                last_processed = now
                        else:
                            matched_frames = 0
                    else:
                        matched_frames = 0
                else:
                    matched_frames = 0

                if live_ok:
                    status = f"{live_text} | Similarity {similarity:.3f} | {matched_frames}/5"
                    color = (40, 190, 90) if similarity >= FACE_MATCH_THRESHOLD else (0, 165, 255)
                else:
                    status = live_text
                    color = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            elif len(faces) > 1:
                matched_frames = 0
                status = "လူတစ်ဦးတည်းသာ Camera ရှေ့တွင် ရှိပါစေ"

            cv2.putText(frame, status[:90], (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
            cv2.putText(frame, "Q / ESC = cancel", (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Camera {camera_index}", (15, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow("ArcFace + Liveness - Employee Attrition System", frame)

            if matched_frames >= 5:
                return True
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return False
        return False
    finally:
        cap.release()
        cv2.destroyAllWindows()


class LoginDialog:
    def __init__(self, parent):
        self.parent = parent
        self.result = None
        self.win = tk.Toplevel(parent)
        self.win.title("Secure Login | Employee Attrition Analytics")
        self.win.geometry("550x900")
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
        w, h = 550, 900
        x = (self.win.winfo_screenwidth() - w) // 2
        y = (self.win.winfo_screenheight() - h) // 2
        self.win.geometry(f"{w}x{h}+{x}+{y}")

    def _build(self):
        outer = ttk.Frame(self.win, padding=28)
        outer.pack(fill=BOTH, expand=YES)
        ttk.Label(outer, text="EMPLOYEE ANALYTICS",
                  font=("Segoe UI", 10, "bold"), bootstyle=PRIMARY).pack()
        ttk.Label(outer, text="Secure Sign In",
                  font=("Segoe UI", 23, "bold")).pack(pady=(8, 3))
        ttk.Label(outer, text="Predictive Analytic System for Employee Attrition",
                  font=("Segoe UI", 9), bootstyle=SECONDARY).pack(pady=(0, 22))

        form = ttk.Labelframe(outer, text="Account Login", padding=18)
        form.pack(fill=X)
        ttk.Label(form, text="Username").pack(anchor=W)
        self.username_var = tk.StringVar()
        self.username_entry = ttk.Entry(form, textvariable=self.username_var)
        self.username_entry.pack(fill=X, ipady=7, pady=(5, 14))
        ttk.Label(form, text="Password").pack(anchor=W)
        self.password_var = tk.StringVar()
        self.password_entry = ttk.Entry(form, textvariable=self.password_var, show="●")
        self.password_entry.pack(fill=X, ipady=7, pady=(5, 14))
        self.password_entry.bind("<Return>", lambda _e: self._password_login())
        ttk.Button(form, text="SIGN IN WITH PASSWORD",
                   bootstyle=PRIMARY, command=self._password_login).pack(fill=X, ipady=5)

        ttk.Separator(outer).pack(fill=X, pady=18)
        ttk.Label(outer, text="OR USE FACE RECOGNITION",
                  font=("Segoe UI", 9, "bold"), bootstyle=SECONDARY).pack(pady=(0, 8))
        ttk.Button(outer, text="Scan Face with ArcFace + Liveness",
                   bootstyle=INFO, command=self._face_login).pack(fill=X, ipady=7)
        ttk.Label(
            outer,
            text="Face login requires a registered ArcFace template and a positive liveness result.\n"
                 "Password login remains available as a fallback.",
            font=("Segoe UI", 8), bootstyle=SECONDARY, justify=CENTER,
        ).pack(pady=(16, 0))

    def _password_login(self):
        username = self.username_var.get().strip()
        password = self.password_var.get()
        if not username or not password:
            messagebox.showwarning("Missing details", "Username နှင့် Password ထည့်ပါ။", parent=self.win)
            return
        with _connect() as conn:
            row = conn.execute(
                "SELECT password_hash, password_salt FROM users WHERE username=? COLLATE NOCASE",
                (username,),
            ).fetchone()
        if row and _verify_password(password, row[1], row[0]):
            self.result = username
            self.win.destroy()
        else:
            messagebox.showerror("Login Failed", "Username သို့မဟုတ် Password မှားနေပါသည်။", parent=self.win)

    def _face_login(self):
        username = self.username_var.get().strip()
        if not username:
            messagebox.showwarning("Username လိုအပ်ပါသည်",
                                   "Face ID မစစ်ဆေးမီ Username ကို အရင်ထည့်ပါ။",
                                   parent=self.win)
            return
        with _connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM users WHERE username=? COLLATE NOCASE", (username,)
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
                "Liveness သို့မဟုတ် Face Matching မအောင်မြင်ပါ။ Password ဖြင့် Login ဝင်နိုင်ပါသည်။",
                parent=self.win,
            )

    def _cancel(self):
        self.result = None
        self.win.destroy()


class AdminConsole:
    """User management. Registration is re-authorized against the DB each time."""
    def __init__(self, parent, admin_username: str):
        self.admin_username = admin_username
        self.win = tk.Toplevel(parent)
        self.win.title("Administrator Console")
        self.win.geometry("720x560")
        self.win.minsize(620, 440)
        self.win.protocol("WM_DELETE_WINDOW", self.win.destroy)

        outer = ttk.Frame(self.win, padding=20)
        outer.pack(fill=BOTH, expand=YES)
        ttk.Label(outer, text="Administrator Console",
                  font=("Segoe UI", 20, "bold")).pack(anchor=W)
        ttk.Label(outer, text=f"Signed in as: {admin_username} | Role: ADMIN",
                  bootstyle=SUCCESS).pack(anchor=W, pady=(4, 14))

        actions = ttk.Frame(outer)
        actions.pack(fill=X, pady=(0, 12))
        ttk.Button(actions, text="+ Create Employee Account & Register Face",
                   bootstyle=SUCCESS, command=self._open_register).pack(side=LEFT)
        ttk.Button(actions, text="Refresh", bootstyle="info-outline",
                   command=self._refresh_users).pack(side=RIGHT)

        list_box = ttk.Labelframe(outer, text="Registered Users", padding=10)
        list_box.pack(fill=BOTH, expand=YES)
        self.tree = ttk.Treeview(list_box, columns=("username", "role", "created"),
                                 show="headings", height=12)
        for col, label, width in (
            ("username", "Username", 220),
            ("role", "Role", 110),
            ("created", "Created At", 200),
        ):
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width, anchor=CENTER if col != "username" else W)
        self.tree.pack(fill=BOTH, expand=YES)
        ttk.Label(outer,
                  text="Employee account များသည် Register လုပ်ခွင့်မရှိပါ။",
                  bootstyle=SECONDARY).pack(anchor=W, pady=(10, 0))

        self._refresh_users()
        self.win.update_idletasks()
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()
        self.win.grab_set()

    def _open_register(self):
        if not _is_admin(self.admin_username):
            messagebox.showerror("Access denied", "Admin permission မရှိတော့ပါ။", parent=self.win)
            self.win.destroy()
            return
        dialog = RegisterDialog(self.win, admin_username=self.admin_username)
        self.win.wait_window(dialog.win)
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
        self.win.title("Create Account & Register ArcFace")
        self.win.geometry("520x520")
        self.win.resizable(False, False)
        self.win.transient(parent)
        self.win.grab_set()

        box = ttk.Frame(self.win, padding=24)
        box.pack(fill=BOTH, expand=YES)
        ttk.Label(box, text="Create New Employee Account",
                  font=("Segoe UI", 19, "bold")).pack(anchor=W, pady=(0, 5))
        ttk.Label(box, text="Admin မှသာ Account နှင့် Face ကို Register လုပ်နိုင်သည်။",
                  bootstyle=SECONDARY).pack(anchor=W, pady=(4, 18))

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

        ttk.Button(box, text="REGISTER ACCOUNT & CAPTURE FACE",
                   bootstyle=SUCCESS, command=self._create).pack(fill=X, ipady=7, pady=(8, 0))
        ttk.Button(box, text="Cancel", bootstyle="secondary-outline",
                   command=self.win.destroy).pack(fill=X, pady=(8, 0))

    def _create(self):
        if not _is_admin(self.admin_username):
            messagebox.showerror("Access denied",
                                 "Employee account များတွင် Register လုပ်ခွင့်မရှိပါ။",
                                 parent=self.win)
            self.win.destroy()
            return

        username = self.username.get().strip()
        password = self.password.get()
        confirm = self.confirm.get()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
            messagebox.showwarning(
                "Invalid Username",
                "Username သည် အင်္ဂလိပ်အက္ခရာ၊ ဂဏန်း၊ dot၊ dash၊ underscore သာပါဝင်ပြီး 3-32 လုံး ဖြစ်ရပါမည်။",
                parent=self.win,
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
                "SELECT 1 FROM users WHERE username=? COLLATE NOCASE", (username,)
            ).fetchone()
        if exists:
            messagebox.showerror("Account Exists", "ဒီ Username ရှိပြီးသားဖြစ်သည်။", parent=self.win)
            return

        try:
            samples = _capture_face_embeddings(
                "Register ArcFace + Liveness - Employee Attrition System"
            )
            if not samples:
                messagebox.showinfo("Cancelled", "Face registration ကို ပယ်ဖျက်လိုက်ပါပြီ။", parent=self.win)
                return

            model_path = _save_face_template(username, samples)
            password_hash, salt = _hash_password(password)
            try:
                with _connect() as conn:
                    conn.execute(
                        "INSERT INTO users "
                        "(username, password_hash, password_salt, face_file, role) "
                        "VALUES (?, ?, ?, ?, 'employee')",
                        (username, password_hash, salt, model_path.name),
                    )
                    conn.commit()
            except Exception:
                model_path.unlink(missing_ok=True)
                raise

            messagebox.showinfo(
                "Registration Complete",
                f"{username} အတွက် Account နှင့် ArcFace Template Register လုပ်ပြီးပါပြီ။",
                parent=self.win,
            )
            self.win.destroy()
        except Exception as exc:
            messagebox.showerror("Registration Error", str(exc), parent=self.win)


def show_admin_console(parent, username: str):
    """Compatibility helper for callers that open the admin console directly."""
    if not _is_admin(username):
        messagebox.showerror("Access denied", "Admin permission မရှိပါ။", parent=parent)
        return
    console = AdminConsole(parent, username)
    parent.wait_window(console.win)


def require_login(parent):
    """Return authenticated username, or None when the login is cancelled."""
    dialog = LoginDialog(parent)
    parent.wait_window(dialog.win)
    username = dialog.result
    if not username:
        return None

    role = get_user_role(username)
    if role == "admin":
        show_admin_console(parent, username)
    else:
        messagebox.showinfo(
            "Login Successful",
            f"Login အောင်မြင်ပါသည်။\nUsername: {username}\nRole: Employee",
            parent=parent,
        )
    return username
