from __future__ import annotations
import hmac

import hashlib
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk
import ttkbootstrap as ttk
from ttkbootstrap.constants import BOTH, EW, LEFT, RIGHT, W, X, YES

BASE_DIR = Path(__file__).resolve().parent
AUTH_DIR = BASE_DIR / ".auth_data"
USERS_FILE = AUTH_DIR / "users.json"
FACES_DIR = AUTH_DIR / "faces"


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    if salt_hex is None:
        salt_bytes = os.urandom(16)
        salt_hex = salt_bytes.hex()
    else:
        salt_bytes = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 200_000)
    return salt_hex, digest.hex()

def _verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    _, actual_hash_hex = _hash_password(password, salt_hex)
    return hmac.compare_digest(actual_hash_hex, expected_hash_hex)
# def _verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
#     _, actual_hash_hex = _hash_password(password, salt_hex)
#     return hashlib.compare_digest(actual_hash_hex, expected_hash_hex)


def _load_users() -> dict[str, dict[str, Any]]:
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    if not USERS_FILE.exists():
        return {}
    try:
        data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_users(users: dict[str, dict[str, Any]]) -> None:
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=2, ensure_ascii=False), encoding="utf-8")


def _detect_face_backend() -> str:
    try:
        import face_recognition  # noqa: F401
        return "face_recognition"
    except ImportError:
        pass
    try:
        from deepface import DeepFace  # noqa: F401
        return "deepface"
    except ImportError:
        return "none"
def _extract_face_embedding(bgr_frame: np.ndarray, backend: str) -> np.ndarray | None:
    if bgr_frame is None or bgr_frame.size == 0:
        return None

    if backend == "face_recognition":
        import face_recognition

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        if not boxes:
            return None
        boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]), reverse=True)
        encs = face_recognition.face_encodings(rgb, known_face_locations=[boxes[0]])
        if not encs:
            return None
        return np.asarray(encs[0], dtype=np.float32)

    if backend == "deepface":
        from deepface import DeepFace

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        def _to_norm_embedding(img_rgb: np.ndarray, detector: str, enforce: bool) -> np.ndarray | None:
            reps = DeepFace.represent(
                img_path=img_rgb,
                model_name="Facenet512",
                detector_backend=detector,
                enforce_detection=enforce,
            )
            if not reps:
                return None
            emb = np.asarray(reps[0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            return emb / norm if norm > 0 else emb

        # 1) Strict detection (ssd / opencv)
        for det in ("ssd", "opencv"):
            try:
                emb = _to_norm_embedding(rgb, det, True)
                if emb is not None:
                    return emb
            except Exception:
                continue

        # 2) Relaxed OpenCV Haar Cascade crop -> Facenet512
        try:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(str(cascade_path))
            if not face_cascade.empty():
                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.05,
                    minNeighbors=1,
                    minSize=(40, 40),
                )
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                    pad_x, pad_y = int(0.20 * w), int(0.20 * h)
                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(rgb.shape[1], x + w + pad_x)
                    y2 = min(rgb.shape[0], y + h + pad_y)
                    cropped_rgb = rgb[y1:y2, x1:x2]
                    if cropped_rgb.size > 0:
                        emb = _to_norm_embedding(cropped_rgb, "skip", False)
                        if emb is not None:
                            return emb
        except Exception:
            pass

        # 3) Final fallback: မျက်နှာကို အလယ်ဗဟိုထားပြီး ဖမ်းထားသော frame မှ center crop ဖြင့် embedding ထုတ်ခြင်း
        try:
            h_img, w_img, _ = rgb.shape
            crop_h = int(h_img * 0.65)
            crop_w = int(w_img * 0.55)
            y1 = max(0, (h_img - crop_h) // 2 - int(h_img * 0.05))
            x1 = max(0, (w_img - crop_w) // 2)
            center_rgb = rgb[y1 : min(h_img, y1 + crop_h), x1 : min(w_img, x1 + crop_w)]
            if center_rgb.size > 0:
                return _to_norm_embedding(center_rgb, "skip", False)
        except Exception:
            pass

        return None

    return None

# def _extract_face_embedding(bgr_frame: np.ndarray, backend: str) -> np.ndarray | None:
#     if bgr_frame is None or bgr_frame.size == 0:
#         return None

#     if backend == "face_recognition":
#         import face_recognition

#         rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
#         boxes = face_recognition.face_locations(rgb, model="hog")
#         if not boxes:
#             return None
#         boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]), reverse=True)
#         encs = face_recognition.face_encodings(rgb, known_face_locations=[boxes[0]])
#         if not encs:
#             return None
#         return np.asarray(encs[0], dtype=np.float32)

#     if backend == "deepface":
#         from deepface import DeepFace

#         rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
#         for det in ("ssd", "opencv"):
#             try:
#                 reps = DeepFace.represent(
#                     img_path=rgb,
#                     model_name="Facenet512",
#                     detector_backend=det,
#                     enforce_detection=True,
#                 )
#                 if reps:
#                     emb = np.asarray(reps[0]["embedding"], dtype=np.float32)
#                     norm = float(np.linalg.norm(emb))
#                     return emb / norm if norm > 0 else emb
#             except Exception:
#                 continue
#         return None

#     return None

# def _extract_face_embedding(bgr_frame: np.ndarray, backend: str) -> np.ndarray | None:
#     if bgr_frame is None or bgr_frame.size == 0:
#         return None

#     if backend == "face_recognition":
#         import face_recognition

#         rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
#         boxes = face_recognition.face_locations(rgb, model="hog")
#         if not boxes:
#             return None
#         boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]), reverse=True)
#         encs = face_recognition.face_encodings(rgb, known_face_locations=[boxes[0]])
#         if not encs:
#             return None
#         return np.asarray(encs[0], dtype=np.float32)

#     if backend == "deepface":
#         from deepface import DeepFace

#         rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
#         try:
#             reps = DeepFace.represent(
#                 img_path=rgb,
#                 model_name="Facenet512",
#                 detector_backend="opencv",
#                 enforce_detection=True,
#             )
#         except Exception:
#             return None
#         if not reps:
#             return None
#         emb = np.asarray(reps[0]["embedding"], dtype=np.float32)
#         norm = float(np.linalg.norm(emb))
#         return emb / norm if norm > 0 else emb

#     return None


def _compare_embeddings(known: np.ndarray, probe: np.ndarray, backend: str) -> tuple[bool, float]:
    if backend == "face_recognition":
        dist = float(np.linalg.norm(known - probe))
        return dist <= 0.52, dist

    if backend == "deepface":
        k_norm = known / (float(np.linalg.norm(known)) + 1e-10)
        p_norm = probe / (float(np.linalg.norm(probe)) + 1e-10)
        cosine_dist = float(1.0 - np.dot(k_norm, p_norm))
        return cosine_dist <= 0.30, cosine_dist

    return False, 999.0


class LoginDialog:
    """Username + Password နှင့် FaceID (Camera / Photo) နှစ်မျိုးလုံးဖြင့် ဝင်ရောက်နိုင်သော Login Form"""

    def __init__(self, parent: tk.Misc | None = None, title: str = "System Login") -> None:
        self.authenticated_user: str | None = None
        self.backend = _detect_face_backend()
        self.users = _load_users()

        self.root = ttk.Toplevel(parent) if parent is not None else ttk.Window(themename="cosmo")
        self.root.title(title)
        self.root.geometry("580x570")
        self.root.minsize(540, 530)
        self.root.resizable(True, True)
        if parent is not None:
            self.root.transient(parent)
            self.root.grab_set()

        self._build_ui()

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=18)
        container.pack(fill=BOTH, expand=YES)

        ttk.Label(
            container,
            text="ဝန်ထမ်းထွက်နှုန်း စနစ် ဝင်ရောက်ခွင့် (Login)",
            font=("Pyidaungsu", 12, "bold"),
            bootstyle="primary",
            wraplength=520,
        ).pack(anchor=W, pady=(0, 4))

        backend_txt = (
            f"FaceID Engine: {self.backend}" if self.backend != "none" else "FaceID Engine: Not installed"
        )
        ttk.Label(
            container,
            text=f"Private HR Data Access  |  {backend_txt}",
            font=("Segoe UI", 9),
            bootstyle="secondary",
        ).pack(anchor=W, pady=(0, 14))

        form = ttk.Labelframe(container, text="Account Credentials", padding=14)
        form.pack(fill=X, pady=(0, 12))
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Username:").grid(row=0, column=0, sticky=W, pady=6, padx=(0, 10))
        self.var_user = tk.StringVar(value="admin" if "admin" in self.users else "")
        ttk.Entry(form, textvariable=self.var_user).grid(row=0, column=1, sticky=EW, pady=6)

        ttk.Label(form, text="Password:").grid(row=1, column=0, sticky=W, pady=6, padx=(0, 10))
        self.var_pass = tk.StringVar()
        ent_pass = ttk.Entry(form, textvariable=self.var_pass, show="*")
        ent_pass.grid(row=1, column=1, sticky=EW, pady=6)
        ent_pass.bind("<Return>", lambda _e: self.login_with_password())

        btn_pass_row = ttk.Frame(form)
        btn_pass_row.grid(row=2, column=0, columnspan=2, sticky=EW, pady=(12, 0))

        ttk.Button(
            btn_pass_row,
            text="Password ဖြင့် ဝင်မည်",
            command=self.login_with_password,
            bootstyle="primary",
        ).pack(side=LEFT, fill=X, expand=YES, padx=(0, 8))

        ttk.Button(
            btn_pass_row,
            text="FaceID ဖြင့် ဝင်မည်",
            command=self.login_with_faceid,
            bootstyle="success",
        ).pack(side=LEFT, fill=X, expand=YES)

        enroll_box = ttk.Labelframe(container, text="ပထမဆုံး အသုံးပြုသူ / FaceID မှတ်ပုံတင်ရန်", padding=14)
        enroll_box.pack(fill=X, pady=(0, 10))

        ttk.Label(
            enroll_box,
            text="Username နှင့် Password (၄ လုံးအထက်) ထည့်ပြီး Camera ဖြင့် Enroll လုပ်နိုင်ပါသည်။",
            wraplength=510,
            font=("Pyidaungsu", 9),
        ).pack(anchor=W, pady=(0, 10))

        enroll_btn_row = ttk.Frame(enroll_box)
        enroll_btn_row.pack(fill=X)

        ttk.Button(
            enroll_btn_row,
            text="+ Account ဖန်တီး / Camera Enroll",
            command=self.enroll_user_and_face,
            bootstyle="info-outline",
        ).pack(side=LEFT, fill=X, expand=YES, padx=(0, 8))

        ttk.Button(
            enroll_btn_row,
            text="ဓာတ်ပုံဖိုင် Upload ပြီး Enroll",
            command=self.enroll_user_from_photo,
            bootstyle="secondary-outline",
        ).pack(side=LEFT, fill=X, expand=YES)

        self.lbl_status = ttk.Label(
            container,
            text="",
            font=("Pyidaungsu", 9),
            bootstyle="danger",
            wraplength=520,
        )
        self.lbl_status.pack(anchor=W, pady=(6, 4))

        ttk.Button(
            container,
            text="Cancel / ထွက်မည်",
            command=self._cancel,
            bootstyle="secondary-outline",
        ).pack(side=RIGHT, pady=(6, 0))

    def _cancel(self) -> None:
        self.authenticated_user = None
        self.root.destroy()

    def login_with_password(self) -> None:
        username = self.var_user.get().strip()
        password = self.var_pass.get()

        if not username or not password:
            self.lbl_status.configure(text="Username နှင့် Password ထည့်သွင်းပါ။", bootstyle="danger")
            return

        user_rec = self.users.get(username)
        if not user_rec or not _verify_password(password, user_rec["salt"], user_rec["pw_hash"]):
            self.lbl_status.configure(text="Username သို့မဟုတ် Password မှားယွင်းနေပါသည်။", bootstyle="danger")
            return

        self.authenticated_user = username
        self.root.destroy()
    def _open_camera_stream(self) -> cv2.VideoCapture | None:
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
        for cam_idx in (0, 1):
            for backend in backends:
                cap = cv2.VideoCapture(cam_idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                for _ in range(10):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0 and float(frame.mean()) > 1.0:
                        return cap
                cap.release()
        return None

    # def _open_camera_stream(self) -> cv2.VideoCapture | None:
    #     for cam_idx in (0, 1):
    #         cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    #         if not cap.isOpened():
    #             cap.release()
    #             cap = cv2.VideoCapture(cam_idx)
    #         if cap.isOpened():
    #             for _ in range(5):
    #                 ok, frame = cap.read()
    #                 if ok and frame is not None and frame.size > 0:
    #                     return cap
    #             cap.release()
    #     return None

    def _capture_face_embedding(self, window_title: str, prompt_text: str) -> np.ndarray | None:
        if self.backend == "none":
            messagebox.showerror(
                "Package မရှိပါ",
                "FaceID အတွက် 'opencv-python' နှင့် 'face_recognition' သို့မဟုတ် 'deepface' ကို install လုပ်ပါ။",
                parent=self.root,
            )
            return None

        cap = self._open_camera_stream()
        if cap is None:
            messagebox.showerror(
                "Camera ပုံဖတ်မရပါ",
                "Camera ဖွင့်မရပါ သို့မဟုတ် ပုံထွက်မလာပါ။\n"
                "- Windows Settings > Privacy & security > Camera တွင် Desktop apps ခွင့်ပြုထားမထား စစ်ပါ\n"
                "- အခြား app က camera ကို သုံးထားလား စစ်ပါ",
                parent=self.root,
            )
            return None

        preview_win = ttk.Toplevel(self.root)
        preview_win.title(window_title)
        preview_win.geometry("660x560")
        preview_win.transient(self.root)
        preview_win.grab_set()

        ttk.Label(
            preview_win,
            text=prompt_text,
            font=("Pyidaungsu", 11, "bold"),
            bootstyle="primary",
        ).pack(pady=(10, 4))

        lbl_cam_status = ttk.Label(
            preview_win,
            text="Camera မှ ပုံဖတ်နေပါသည်...",
            font=("Pyidaungsu", 9),
            bootstyle="warning",
        )
        lbl_cam_status.pack(pady=(0, 4))

        lbl_video = ttk.Label(preview_win)
        lbl_video.pack(padx=12, pady=6)

        captured_emb: np.ndarray | None = None
        latest_frame: np.ndarray | None = None
        running = True
        current_photo: ImageTk.PhotoImage | None = None

        def close_preview() -> None:
            nonlocal running
            running = False
            try:
                preview_win.destroy()
            except Exception:
                pass

        def do_capture() -> None:
            nonlocal captured_emb
            if latest_frame is None:
                messagebox.showwarning(
                    "ပုံမရသေးပါ",
                    "Camera မှ ပုံပေါ်လာသည်အထိ ခဏစောင့်ပါ။",
                    parent=preview_win,
                )
                return
            lbl_cam_status.configure(text="မျက်နှာကို စစ်ဆေးနေပါသည်...", bootstyle="info")
            preview_win.update_idletasks()

            emb = _extract_face_embedding(latest_frame, self.backend)
            if emb is None:
                lbl_cam_status.configure(text="မျက်နှာ မတွေ့ပါ၊ ထပ်ကြိုးစားပါ။", bootstyle="danger")
                messagebox.showwarning(
                    "မျက်နှာ မတွေ့ပါ",
                    "Camera ထဲတွင် မျက်နှာကို ရှင်းလင်းစွာ ပြပြီး Capture Face ထပ်နှိပ်ပါ။",
                    parent=preview_win,
                )
                return
            captured_emb = emb
            close_preview()

        btn_bar = ttk.Frame(preview_win)
        btn_bar.pack(pady=(4, 12))
        ttk.Button(btn_bar, text="Capture Face", command=do_capture, bootstyle="success").pack(
            side=LEFT, padx=6
        )
        ttk.Button(btn_bar, text="Cancel", command=close_preview, bootstyle="secondary-outline").pack(
            side=LEFT, padx=6
        )
        preview_win.protocol("WM_DELETE_WINDOW", close_preview)

        def update_frame() -> None:
            nonlocal latest_frame, current_photo
            if not running or not preview_win.winfo_exists():
                return
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                latest_frame = frame.copy()
                lbl_cam_status.configure(
                    text="မျက်နှာကို ရှင်းလင်းစွာ ပြပြီး 'Capture Face' နှိပ်ပါ",
                    bootstyle="success",
                )
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb).resize((620, 420))
                current_photo = ImageTk.PhotoImage(image=pil_img)
                lbl_video.configure(image=current_photo)
                lbl_video.image = current_photo
            else:
                lbl_cam_status.configure(
                    text="Frame မရရှိသေးပါ (Camera busy သို့မဟုတ် warm-up ဖြစ်နေနိုင်သည်)",
                    bootstyle="danger",
                )
            if running and preview_win.winfo_exists():
                preview_win.after(25, update_frame)

        try:
            update_frame()
            self.root.wait_window(preview_win)
        finally:
            running = False
            cap.release()

        return captured_emb

    def login_with_faceid(self) -> None:
        username = self.var_user.get().strip()
        if not username:
            self.lbl_status.configure(text="FaceID ဝင်ရန် Username အရင်ထည့်ပါ။", bootstyle="danger")
            return

        user_rec = self.users.get(username)
        face_file_rel = user_rec.get("face_file") if user_rec else None
        if not user_rec or not face_file_rel:
            self.lbl_status.configure(
                text=f"'{username}' အတွက် FaceID မရှိသေးပါ။ Enroll အရင်လုပ်ပါ။",
                bootstyle="danger",
            )
            return

        face_path = BASE_DIR / face_file_rel
        if not face_path.exists():
            self.lbl_status.configure(text="FaceID data ဖိုင် မတွေ့ပါ။", bootstyle="danger")
            return

        known_emb = np.load(face_path).astype(np.float32)
        probe_emb = self._capture_face_embedding(
            f"FaceID Login - {username}",
            "Look at camera",
        )
        if probe_emb is None:
            return

        matched, score = _compare_embeddings(known_emb, probe_emb, self.backend)
        if matched:
            self.authenticated_user = username
            self.root.destroy()
        else:
            self.lbl_status.configure(
                text=f"FaceID မကိုက်ညီပါ (distance: {score:.3f})။ Password ဖြင့်လည်း ဝင်နိုင်ပါသည်။",
                bootstyle="danger",
            )

    def _save_enrolled_user(self, username: str, password: str, emb: np.ndarray) -> None:
        FACES_DIR.mkdir(parents=True, exist_ok=True)
        face_path = FACES_DIR / f"{username}_{self.backend}.npy"
        np.save(face_path, emb)

        salt_hex, pw_hash_hex = _hash_password(password)
        self.users[username] = {
            "salt": salt_hex,
            "pw_hash": pw_hash_hex,
            "face_file": str(face_path.relative_to(BASE_DIR)),
            "face_backend": self.backend,
        }
        _save_users(self.users)
        self.var_pass.set("")
        self.lbl_status.configure(
            text=f"'{username}' အတွက် Account နှင့် FaceID သိမ်းဆည်းပြီးပါပြီ။",
            bootstyle="success",
        )
        messagebox.showinfo("ပြီးပါပြီ", f"'{username}' အတွက် Password နှင့် FaceID ကို သိမ်းဆည်းပြီးပါပြီ။", parent=self.root)

    def enroll_user_and_face(self) -> None:
        username = self.var_user.get().strip()
        password = self.var_pass.get()

        if not username or len(password) < 4:
            self.lbl_status.configure(
                text="Enroll လုပ်ရန် Username နှင့် Password (အနည်းဆုံး ၄ လုံး) ထည့်ပါ။",
                bootstyle="danger",
            )
            return

        emb = self._capture_face_embedding(
            f"FaceID Enroll - {username}",
            "Enroll face",
        )
        if emb is None:
            return

        self._save_enrolled_user(username, password, emb)

    def enroll_user_from_photo(self) -> None:
        username = self.var_user.get().strip()
        password = self.var_pass.get()

        if not username or len(password) < 4:
            self.lbl_status.configure(
                text="Enroll လုပ်ရန် Username နှင့် Password (အနည်းဆုံး ၄ လုံး) ထည့်ပါ။",
                bootstyle="danger",
            )
            return

        if self.backend == "none":
            messagebox.showerror(
                "Package မရှိပါ",
                "FaceID အတွက် 'opencv-python' နှင့် 'face_recognition' သို့မဟုတ် 'deepface' ကို install လုပ်ပါ။",
                parent=self.root,
            )
            return

        img_path = filedialog.askopenfilename(
            initialdir=str(BASE_DIR),
            title="မျက်နှာဓာတ်ပုံ ရွေးချယ်ရန်",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp"), ("All files", "*.*")],
            parent=self.root,
        )
        if not img_path:
            return

        img = cv2.imread(img_path)
        emb = _extract_face_embedding(img, self.backend)
        if emb is None:
            messagebox.showwarning("မျက်နှာ မတွေ့ပါ", "ရွေးချယ်ထားသော ဓာတ်ပုံထဲတွင် မျက်နှာကို ရှင်းလင်းစွာ မတွေ့ပါ။", parent=self.root)
            return

        self._save_enrolled_user(username, password, emb)


def require_login(parent: tk.Misc | None = None) -> str | None:
    dlg = LoginDialog(parent=parent)
    if parent is not None:
        parent.wait_window(dlg.root)
    else:
        dlg.root.mainloop()
    return dlg.authenticated_user


if __name__ == "__main__":
    logged_user = require_login()
    print(f"Authenticated user: {logged_user}")