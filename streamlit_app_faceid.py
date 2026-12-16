from __future__ import annotations

import hashlib
import hmac
import io
import re
import secrets
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import cv2

from train2m import (
    DEFAULT_ALLOWANCE_MMK,
    EXPECTED_COLUMNS,
    ID_COLUMNS,
    SALARY_SCALE as DEFAULT_SALARY_SCALE,
    compute_salary_mmk,
    enrich_compensation_features,
    normalize_rank,
    prepare_features_for_inference,
    train_attrition_model,
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "auth_users.db"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
FACE_DIR = BASE_DIR / "face_data"
FACE_DIR.mkdir(exist_ok=True)

PBKDF2_ITERATIONS = 310_000
DEFAULT_DEPARTMENTS = [
    "M&E", "Admin", "Accounts", "Planning", "Audit",
    "IT_M&E", "Training", "HQ",
]
MARITAL_CHOICES = ["Single", "Married", "Divorced"]
EDU_CHOICES = ["Diploma", "Bachelor", "Master", "Ph.D"]
EXT_JOB_CHOICES = ["Low", "Medium", "High"]
MODEL_TYPES = {
    "Random Forest (RF)": "rf",
    "XGBoost (XGB)": "xgb",
    "Ensemble (RF + XGB)": "ensemble",
}

st.set_page_config(
    page_title="Employee Attrition Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------- AUTHENTICATION -------------------------

def db_connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            face_file TEXT NOT NULL DEFAULT '',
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


def hash_password(password: str, salt_hex: str | None = None):
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return digest.hex(), salt.hex()


def verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    actual, _ = hash_password(password, salt_hex)
    return hmac.compare_digest(actual, expected_hash)


def authenticate(username: str, password: str):
    with db_connect() as conn:
        row = conn.execute(
            """SELECT password_hash, password_salt, role
               FROM users WHERE username=? COLLATE NOCASE""",
            (username.strip(),),
        ).fetchone()
    if row and verify_password(password, row[1], row[0]):
        return {"username": username.strip(), "role": str(row[2]).lower()}
    return None


def get_users():
    with db_connect() as conn:
        return pd.read_sql_query(
            "SELECT username, role, created_at FROM users ORDER BY username",
            conn,
        )


def create_employee_account(username: str, password: str):
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
        raise ValueError("Username သည် English အက္ခရာ၊ ဂဏန်း၊ dot၊ dash၊ underscore သာပါဝင်ပြီး 3–32 လုံး ဖြစ်ရပါမည်။")
    if len(password) < 8:
        raise ValueError("Password အနည်းဆုံး 8 လုံး ထားပါ။")

    password_hash, salt = hash_password(password)
    with db_connect() as conn:
        exists = conn.execute(
            "SELECT 1 FROM users WHERE username=? COLLATE NOCASE",
            (username,),
        ).fetchone()
        if exists:
            raise ValueError("ဒီ Username ရှိပြီးသားဖြစ်သည်။")
        # face_file is blank until browser-based face enrollment is implemented.
        conn.execute(
            """INSERT INTO users
               (username, password_hash, password_salt, face_file, role)
               VALUES (?, ?, ?, '', 'employee')""",
            (username, password_hash, salt),
        )
        conn.commit()


def require_admin():
    user = st.session_state.get("user")
    if not user or user.get("role") != "admin":
        st.error("ဒီလုပ်ဆောင်ချက်ကို Admin သာ အသုံးပြုနိုင်ပါသည်။")
        st.stop()


# ------------------------- ARCFACE + RGB LIVENESS -------------------------

FACE_SAMPLES_REQUIRED = 15
FACE_MATCH_THRESHOLD = 0.45
LIVENESS_THRESHOLD = 0.80
_FACE_APP = None


def _safe_face_path(username: str) -> Path:
    """Must match auth.py so existing ArcFace templates remain compatible."""
    key = hashlib.sha256(username.casefold().encode("utf-8")).hexdigest()[:24]
    return FACE_DIR / f"{key}.npz"


@st.cache_resource(show_spinner="ArcFace + Liveness model ကို ဖတ်နေပါသည်...")
def get_face_app():
    # Keep the same InsightFace API/add-on configuration used by auth.py.
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        addons=["liveness"],
        liveness_mode="normal",
        liveness_threshold=LIVENESS_THRESHOLD,
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def inspect_face_image(uploaded_image):
    """Decode one browser-camera image and return normalized embedding + liveness."""
    image_bytes = np.frombuffer(uploaded_image.getvalue(), dtype=np.uint8)
    frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Camera ပုံကို ဖတ်မရပါ။ ထပ်မံရိုက်ယူပါ။")

    faces = get_face_app().get(frame)
    if len(faces) == 0:
        raise ValueError("မျက်နှာ မတွေ့ပါ။ Camera အလင်းရောင်နှင့် မျက်နှာအနေအထားကို ပြင်ပါ။")
    if len(faces) > 1:
        raise ValueError("လူတစ်ဦးတည်းသာ Camera ရှေ့တွင် ရှိပါစေ။")

    face = faces[0]
    live = getattr(face, "liveness", None)
    if live is None:
        raise ValueError("Liveness result မရရှိပါ။ InsightFace Liveness Add-on ကို စစ်ဆေးပါ။")
    if live.status == "input_rejected":
        raise ValueError("မျက်နှာပုံရိပ် မပြည့်စုံပါ။ Camera မှ အနည်းငယ်ခွာပြီး ထပ်ရိုက်ပါ။")
    if live.status != "ok" or live.is_live is not True:
        score = getattr(live, "live_score", None)
        score_text = f" (score={score:.2f})" if isinstance(score, (int, float)) else ""
        raise ValueError("Liveness စစ်ဆေးမှု မအောင်မြင်ပါ။" + score_text)

    embedding = getattr(face, "embedding", None)
    if embedding is None:
        raise ValueError("ArcFace embedding မရရှိပါ။")
    vector = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("Face embedding မမှန်ကန်ပါ။")
    return vector / norm, float(live.live_score)


def load_face_template(username: str) -> np.ndarray:
    path = _safe_face_path(username)
    if not path.exists():
        raise FileNotFoundError(
            "ဒီ User အတွက် ArcFace Template မရှိသေးပါ။ Admin မှ Face ကို Register ပြန်လုပ်ပေးပါ။"
        )
    with np.load(path, allow_pickle=False) as data:
        vector = np.asarray(data["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if vector.ndim != 1 or norm <= 0:
        raise ValueError("သိမ်းထားသော Face Template ပျက်စီးနေပါသည်။")
    return vector / norm


def save_face_template(username: str, embeddings: list[np.ndarray]) -> Path:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 3:
        raise ValueError("Face sample အနည်းဆုံး ၃ ပုံ လိုအပ်ပါသည်။")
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


def current_admin_is_valid() -> bool:
    user = st.session_state.get("user") or {}
    if not user.get("username"):
        return False
    with db_connect() as conn:
        row = conn.execute(
            "SELECT role FROM users WHERE username=? COLLATE NOCASE",
            (user["username"],),
        ).fetchone()
    return bool(row and str(row[0]).lower() == "admin")


def _reset_face_login_progress(username: str):
    if st.session_state.get("face_login_username") != username:
        st.session_state.face_login_username = username
        st.session_state.face_login_matches = 0
        st.session_state.face_login_nonce = 0


def _finish_login(username: str):
    with db_connect() as conn:
        row = conn.execute(
            "SELECT role FROM users WHERE username=? COLLATE NOCASE",
            (username,),
        ).fetchone()
    if not row:
        st.error("User account မတွေ့ပါ။")
        return
    st.session_state.user = {"username": username, "role": str(row[0]).lower()}
    st.session_state.face_login_matches = 0
    st.session_state.face_login_username = ""
    st.rerun()


def _render_face_enrollment():
    """Admin-only, multi-capture enrollment; one liveness-checked browser frame at a time."""
    pending = st.session_state.get("face_enrollment_pending")
    if not pending:
        return

    if not current_admin_is_valid():
        st.error("Admin permission မရှိတော့ပါ။ Face Registration ကို ရပ်လိုက်ပါပြီ။")
        st.session_state.pop("face_enrollment_pending", None)
        st.session_state.pop("face_enrollment_embeddings", None)
        return

    username = pending["username"]
    embeddings = st.session_state.setdefault("face_enrollment_embeddings", [])
    st.subheader(f"Face Registration: {username}")
    st.write(f"Live face samples: **{len(embeddings)}/{FACE_SAMPLES_REQUIRED}**")
    st.progress(len(embeddings) / FACE_SAMPLES_REQUIRED)
    st.caption(
        "မျက်နှာကို အလင်းရောင်ကောင်းကောင်းရှိသောနေရာတွင်ထားပြီး "
        "မျက်နှာအနေအထား အနည်းငယ်ပြောင်းကာ တစ်ပုံချင်းရိုက်ပါ။"
    )

    nonce = st.session_state.get("face_enrollment_nonce", 0)
    photo = st.camera_input("Capture a live face sample", key=f"enroll_camera_{nonce}")
    col1, col2 = st.columns(2)
    with col1:
        process = st.button(
            "စစ်ဆေးပြီး Sample သိမ်းမည်",
            type="primary",
            disabled=photo is None,
            key=f"process_enroll_{nonce}",
            use_container_width=True,
        )
    with col2:
        cancel = st.button("Cancel Registration", key="cancel_face_enroll", use_container_width=True)

    if cancel:
        st.session_state.pop("face_enrollment_pending", None)
        st.session_state.pop("face_enrollment_embeddings", None)
        st.session_state.pop("face_enrollment_nonce", None)
        st.rerun()

    if process and photo is not None:
        try:
            embedding, live_score = inspect_face_image(photo)
            embeddings.append(embedding)
            st.session_state.face_enrollment_embeddings = embeddings
            st.success(f"Live face အတည်ပြုပြီးပါပြီ။ Liveness score: {live_score:.2f}")
        except Exception as exc:
            st.error(str(exc))
        st.session_state.face_enrollment_nonce = nonce + 1
        st.rerun()

    if len(embeddings) >= FACE_SAMPLES_REQUIRED:
        try:
            if not current_admin_is_valid():
                raise PermissionError("Admin permission မရှိတော့ပါ။")
            face_path = save_face_template(username, embeddings)
            with db_connect() as conn:
                if pending["mode"] == "create":
                    password_hash, salt = hash_password(pending["password"])
                    conn.execute(
                        """INSERT INTO users
                           (username, password_hash, password_salt, face_file, role)
                           VALUES (?, ?, ?, ?, 'employee')""",
                        (username, password_hash, salt, face_path.name),
                    )
                else:
                    conn.execute(
                        "UPDATE users SET face_file=? WHERE username=? COLLATE NOCASE",
                        (face_path.name, username),
                    )
                conn.commit()
            st.success(f"{username} အတွက် ArcFace + Liveness Registration ပြီးပါပြီ။")
        except Exception as exc:
            # Do not leave an unlinked template if the DB write fails.
            if "face_path" in locals():
                face_path.unlink(missing_ok=True)
            st.error(f"Registration မအောင်မြင်ပါ: {exc}")
        finally:
            st.session_state.pop("face_enrollment_pending", None)
            st.session_state.pop("face_enrollment_embeddings", None)
            st.session_state.pop("face_enrollment_nonce", None)
        st.rerun()


# ------------------------- MODEL HELPERS -------------------------

@st.cache_resource(show_spinner="AI Model ကို ဖတ်နေပါသည်...")
def load_model(model_path: str):
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Model artifact format မမှန်ကန်ပါ။")
    return artifact


def list_models():
    return sorted(MODEL_DIR.glob("*.joblib")) + sorted(BASE_DIR.glob("*.joblib"))


def decision_tier_label(pct: float):
    if pct >= 65:
        return "High Risk"
    if pct >= 40:
        return "Medium Risk"
    return "Low Risk"


def get_feature_importance_map(pipeline, feature_columns):
    result = {}
    try:
        prep = pipeline.named_steps.get("prep")
        clf = pipeline.named_steps.get("clf")
        if prep is None or clf is None:
            return result
        names = prep.get_feature_names_out()
        if hasattr(clf, "feature_importances_"):
            values = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "named_estimators_"):
            arrays = [
                np.asarray(est.feature_importances_, dtype=float)
                for est in clf.named_estimators_.values()
                if hasattr(est, "feature_importances_")
            ]
            if not arrays:
                return result
            values = np.mean(arrays, axis=0)
        else:
            return result

        cols = sorted(feature_columns, key=len, reverse=True)
        for full_name, value in zip(names, values):
            raw = full_name.split("__", 1)[-1]
            base = next(
                (col for col in cols if raw == col or raw.startswith(f"{col}_")),
                raw,
            )
            result[base] = result.get(base, 0.0) + float(value)
    except Exception:
        return {}
    return result


def explain_reasons(row, leave_pct, importance_map):
    checks = [
        ("Job_Satisfaction_1to10", lambda v: v <= 4, "လုပ်ငန်းကျေနပ်မှု နည်းခြင်း"),
        ("WorkLife_Balance_1to10", lambda v: v <= 4, "လုပ်ငန်း/ဘဝ မျှတမှု နည်းခြင်း"),
        ("Manager_Support_1to10", lambda v: v <= 4, "ကြီးကြပ်သူ ပံ့ပိုးမှု နည်းခြင်း"),
        ("Promotion_Opportunity_1to10", lambda v: v <= 4, "ရာထူးတိုး အခွင့်အလမ်း နည်းခြင်း"),
        ("Overtime_Hours_Monthly", lambda v: v >= 35, "လစဉ် OT နာရီ များခြင်း"),
        ("Years_Since_Promotion", lambda v: v >= 4, "ရာထူးတိုးမရတာ ကြာခြင်း"),
    ]
    if leave_pct < 25:
        return "ထွက်နိုင်ခြေ နည်းပါးသည်။"
    candidates = []
    for col, condition, label in checks:
        if col in row.index:
            value = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(value) and condition(float(value)):
                candidates.append((importance_map.get(col, 0.1), label))
    candidates.sort(reverse=True)
    if candidates:
        return "၊ ".join(label for _, label in candidates[:3])
    top = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)[:2]
    if top:
        return "Model သက်ရောက်မှုရှိသော အချက်များ: " + "၊ ".join(k for k, _ in top)
    return "စာရင်းအင်း ခန့်မှန်းချက်အရ စောင့်ကြည့်ရန်။"


def make_default_schema(departments, ranks):
    columns = [
        "Age", "Department", "Rank", "Tenure_Years",
        "Years_Since_Promotion", "Other_Income_MMK",
        "Overtime_Hours_Monthly", "Job_Satisfaction_1to10",
        "WorkLife_Balance_1to10", "Manager_Support_1to10",
        "Marital_Status", "Education_Status", "Skill_1to5",
        "Promotion_Opportunity_1to10", "External_Job_Availability",
    ]
    schema = {
        "Age": {"type": "numeric", "is_int": True, "min": 18, "max": 65, "default": 32},
        "Department": {"type": "categorical", "choices": departments, "default": departments[0]},
        "Rank": {"type": "categorical", "choices": ranks, "default": ranks[0]},
        "Tenure_Years": {"type": "numeric", "min": 0.0, "max": 45.0, "default": 5.0},
        "Years_Since_Promotion": {"type": "numeric", "min": 0.0, "max": 30.0, "default": 2.0},
        "Other_Income_MMK": {"type": "numeric", "is_int": True, "min": 0, "max": 50000000, "default": 0},
        "Overtime_Hours_Monthly": {"type": "numeric", "is_int": True, "min": 0, "max": 200, "default": 10},
        "Job_Satisfaction_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 7},
        "WorkLife_Balance_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 7},
        "Manager_Support_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 7},
        "Marital_Status": {"type": "categorical", "choices": MARITAL_CHOICES, "default": "Married"},
        "Education_Status": {"type": "categorical", "choices": EDU_CHOICES, "default": "Bachelor"},
        "Skill_1to5": {"type": "numeric", "is_int": True, "min": 1, "max": 5, "default": 3},
        "Promotion_Opportunity_1to10": {"type": "numeric", "is_int": True, "min": 1, "max": 10, "default": 6},
        "External_Job_Availability": {"type": "categorical", "choices": EXT_JOB_CHOICES, "default": "Medium"},
    }
    return columns, schema


def artifact_schema(artifact):
    cols = list(artifact.get("feature_columns", []))
    schema = dict(artifact.get("feature_schema", {}))
    departments = artifact.get("departments") or DEFAULT_DEPARTMENTS
    ranks = artifact.get("ranks") or list(DEFAULT_SALARY_SCALE.keys())
    if not cols:
        cols, schema = make_default_schema(departments, ranks)
    for col in cols:
        meta = dict(schema.get(col, {}))
        if meta.get("type") == "categorical":
            choices = list(meta.get("choices") or [])
            if not choices and col == "Department":
                choices = departments
            if not choices and col == "Rank":
                choices = ranks
            if not choices and col == "Marital_Status":
                choices = MARITAL_CHOICES
            if not choices and col == "Education_Status":
                choices = EDU_CHOICES
            if not choices and col == "External_Job_Availability":
                choices = EXT_JOB_CHOICES
            meta["choices"] = choices
            meta.setdefault("default", choices[0] if choices else "")
        else:
            meta.setdefault("type", "numeric")
            meta.setdefault("default", 0)
        schema[col] = meta
    return cols, schema


def build_employee_form(artifact, prefix="employee"):
    columns, schema = artifact_schema(artifact)
    record = {"Emp_ID": st.text_input("Employee ID", value="EMP151", key=f"{prefix}_id")}
    for i, col in enumerate(columns):
        meta = schema[col]
        key = f"{prefix}_{i}_{col}"
        if meta.get("type") == "categorical":
            choices = meta.get("choices", [])
            default = meta.get("default", choices[0] if choices else "")
            if choices:
                idx = choices.index(default) if default in choices else 0
                record[col] = st.selectbox(col, choices, index=idx, key=key)
            else:
                record[col] = st.text_input(col, value=str(default), key=key)
        else:
            default = meta.get("default", 0)
            min_value = meta.get("min")
            max_value = meta.get("max")
            if meta.get("is_int"):
                record[col] = st.number_input(
                    col, min_value=int(min_value) if min_value is not None else None,
                    max_value=int(max_value) if max_value is not None else None,
                    value=int(default), step=1, key=key,
                )
            else:
                record[col] = st.number_input(
                    col, min_value=float(min_value) if min_value is not None else None,
                    max_value=float(max_value) if max_value is not None else None,
                    value=float(default), step=0.5, key=key,
                )
    return record


def predict_records(raw_df: pd.DataFrame, artifact: dict, model_name: str):
    salary_scale = artifact.get("salary_scale", DEFAULT_SALARY_SCALE)
    scored = enrich_compensation_features(
        raw_df.copy(),
        salary_scale=salary_scale,
        allowance_mmk=DEFAULT_ALLOWANCE_MMK,
    )
    X = prepare_features_for_inference(
        scored,
        feature_columns=artifact["feature_columns"],
        feature_schema=artifact.get("feature_schema", {}),
    )
    probabilities = artifact["pipeline"].predict_proba(X)[:, 1] * 100
    importance = get_feature_importance_map(
        artifact["pipeline"], artifact["feature_columns"]
    )
    id_col = artifact.get("id_column", "Emp_ID")
    ids = scored[id_col].astype(str) if id_col in scored else (
        scored["Emp_ID"].astype(str) if "Emp_ID" in scored else
        pd.Series([f"ROW_{i+1}" for i in range(len(scored))])
    )
    result = pd.DataFrame({
        "Emp_ID": ids,
        "Department": scored["Department"] if "Department" in scored else "-",
        "Rank": scored["Rank"] if "Rank" in scored else "-",
        "Salary_MMK": scored["Monthly_Salary_MMK"] if "Monthly_Salary_MMK" in scored else 0,
        "Leave_Probability": np.round(probabilities, 1),
    })
    result["Risk_Level"] = result["Leave_Probability"].apply(decision_tier_label)
    result["Decision_Action"] = result["Leave_Probability"].apply(
        lambda p: (
            "ကြိုတင်ဆွေးနွေး/ထိန်းသိမ်းရန်" if p >= 65 else
            "စောင့်ကြည့်/အခွင့်အလမ်းညှိနှိုင်းရန်" if p >= 40 else
            "ပုံမှန်ဆက်လက်စောင့်ကြည့်ရန်"
        )
    )
    result["Risk_Reasons"] = [
        explain_reasons(row, float(probabilities[i]), importance)
        for i, (_, row) in enumerate(scored.iterrows())
    ]
    return result


# ------------------------- LOGIN SCREEN -------------------------

def login_screen():
    st.markdown("<h1 style='text-align:center'>EMPLOYEE ANALYTICS</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center'>Secure Sign In</h3>", unsafe_allow_html=True)
    st.caption("Predictive Analytic System for Employee Attrition")

    _, center, _ = st.columns([1, 1.5, 1])
    with center:
        login_method = st.radio(
            "Login Method",
            ["Password Login", "Face ID Login"],
            horizontal=True,
        )

        username = st.text_input("Username", key="login_username").strip()

        if login_method == "Password Login":
            with st.form("login_form"):
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("SIGN IN", use_container_width=True)
            if submitted:
                user = authenticate(username, password)
                if user:
                    st.session_state.user = user
                    st.rerun()
                st.error("Username သို့မဟုတ် Password မှားနေပါသည်။")

        else:
            st.info("Face ID Login အတွက် Username ကို အရင်ထည့်ပြီး Camera ဖြင့် မျက်နှာစစ်ဆေးပါ။")
            if username:
                _reset_face_login_progress(username)
                count = int(st.session_state.get("face_login_matches", 0))
                st.write(f"အောင်မြင်သော Face Match: **{count}/5**")
                st.progress(count / 5)

                nonce = int(st.session_state.get("face_login_nonce", 0))
                photo = st.camera_input("Scan your face", key=f"login_camera_{nonce}")
                verify = st.button(
                    "Verify Face",
                    type="primary",
                    disabled=photo is None,
                    key=f"verify_face_{nonce}",
                    use_container_width=True,
                )
                if verify and photo is not None:
                    try:
                        with db_connect() as conn:
                            exists = conn.execute(
                                "SELECT 1 FROM users WHERE username=? COLLATE NOCASE",
                                (username,),
                            ).fetchone()
                        if not exists:
                            raise ValueError("ဒီ Username ကို Register လုပ်ထားခြင်း မရှိပါ။")
                        target = load_face_template(username)
                        candidate, live_score = inspect_face_image(photo)
                        similarity = float(np.dot(target, candidate))
                        if similarity >= FACE_MATCH_THRESHOLD:
                            st.session_state.face_login_matches = count + 1
                            st.success(
                                f"Face Match OK | Similarity: {similarity:.3f} "
                                f"| Liveness: {live_score:.2f}"
                            )
                        else:
                            st.session_state.face_login_matches = 0
                            st.error(
                                f"Face မကိုက်ညီပါ။ Similarity: {similarity:.3f}. "
                                "အစမှ ပြန်စစ်ဆေးပါ။"
                            )
                    except Exception as exc:
                        st.session_state.face_login_matches = 0
                        st.error(str(exc))

                    if st.session_state.get("face_login_matches", 0) >= 5:
                        _finish_login(username)
                    else:
                        st.session_state.face_login_nonce = nonce + 1
                        st.rerun()
            else:
                st.warning("Face ID မစစ်ဆေးမီ Username ထည့်ပါ။")

    st.caption(
        "Face ID မအောင်မြင်ပါက Password Login ကို အသုံးပြုနိုင်ပါသည်။ "
        "Camera access ကို Browser မှ ခွင့်ပြုပါ။"
    )


# ------------------------- PAGES -------------------------

def admin_page():
    require_admin()
    if not current_admin_is_valid():
        st.error("Admin permission မရှိပါ။")
        st.stop()

    st.header("🛡️ Administrator Console")
    st.subheader("Create Employee Account & Register Face")
    with st.form("create_user_form", clear_on_submit=True):
        username = st.text_input("New Username")
        password = st.text_input("Temporary Password", type="password")
        confirm = st.text_input("Confirm Password", type="password")
        create = st.form_submit_button("Continue to Face Registration")

    if create:
        username = username.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
            st.error("Username သည် English အက္ခရာ၊ ဂဏန်း၊ dot၊ dash၊ underscore သာပါဝင်ပြီး 3–32 လုံး ဖြစ်ရပါမည်။")
        elif len(password) < 8:
            st.error("Password အနည်းဆုံး 8 လုံး ထားပါ။")
        elif password != confirm:
            st.error("Password နှစ်ခု မတူညီပါ။")
        else:
            with db_connect() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM users WHERE username=? COLLATE NOCASE",
                    (username,),
                ).fetchone()
            if exists:
                st.error("ဒီ Username ရှိပြီးသားဖြစ်သည်။")
            else:
                st.session_state.face_enrollment_pending = {
                    "mode": "create",
                    "username": username,
                    "password": password,
                }
                st.session_state.face_enrollment_embeddings = []
                st.session_state.face_enrollment_nonce = 0
                st.rerun()

    st.divider()
    st.subheader("Re-register Face for Existing Employee")
    with db_connect() as conn:
        existing = pd.read_sql_query(
            "SELECT username FROM users WHERE lower(role)='employee' ORDER BY username",
            conn,
        )
    if not existing.empty:
        selected_user = st.selectbox(
            "Select Employee",
            existing["username"].tolist(),
            key="reenroll_employee",
        )
        if st.button("Start Face Re-registration", key="start_reenroll"):
            st.session_state.face_enrollment_pending = {
                "mode": "reenroll",
                "username": selected_user,
            }
            st.session_state.face_enrollment_embeddings = []
            st.session_state.face_enrollment_nonce = 0
            st.rerun()
    else:
        st.info("Employee account မရှိသေးပါ။")

    if st.session_state.get("face_enrollment_pending"):
        st.divider()
        _render_face_enrollment()

    st.divider()
    st.subheader("Registered Users")
    with db_connect() as conn:
        users = pd.read_sql_query(
            "SELECT username, role, face_file, created_at FROM users ORDER BY username",
            conn,
        )
    st.dataframe(users, use_container_width=True, hide_index=True)
    st.caption("Employee များသည် Account အသစ်ဖန်တီးခြင်းနှင့် Face Registration လုပ်ခြင်းကို ကိုယ်တိုင် မလုပ်နိုင်ပါ။")


def prediction_page():
    st.header("🔮 Employee Attrition Prediction")
    models = list_models()
    uploaded_model = st.file_uploader("Upload trained model (.joblib)", type=["joblib"])
    if uploaded_model:
        save_path = MODEL_DIR / uploaded_model.name
        save_path.write_bytes(uploaded_model.getvalue())
        st.success(f"Model uploaded: {uploaded_model.name}")
        st.cache_resource.clear()
        models = list_models()

    if not models:
        st.warning("Model မတွေ့ပါ။ Admin မှ Train Model ကို အရင်လုပ်ပါ သို့မဟုတ် .joblib Model Upload လုပ်ပါ။")
        return

    names = [str(p) for p in models]
    selected = st.selectbox("Select Model", names)
    try:
        artifact = load_model(selected)
        if not artifact.get("feature_columns"):
            st.error("ဒီ Model ထဲတွင် feature_columns မပါဝင်ပါ။")
            return
    except Exception as exc:
        st.error(f"Model ဖတ်မရပါ: {exc}")
        return

    st.caption(f"Model: {Path(selected).name} | Features: {len(artifact['feature_columns'])}")
    mode = st.radio("Input Method", ["Manual Entry", "Upload Employee CSV"], horizontal=True)

    raw_df = None
    if mode == "Manual Entry":
        with st.form("employee_prediction_form"):
            record = build_employee_form(artifact)
            submitted = st.form_submit_button("Predict Attrition", type="primary")
        if submitted:
            raw_df = pd.DataFrame([record])
    else:
        uploaded = st.file_uploader("Employee CSV", type=["csv"], key="employee_csv")
        if uploaded:
            try:
                candidate = pd.read_csv(uploaded)
                candidate.columns = [str(c).strip() for c in candidate.columns]
                missing = [c for c in artifact["feature_columns"] if c not in candidate.columns]
                if missing:
                    st.error(f"CSV တွင် လိုအပ်သော columns မပါဝင်ပါ: {missing}")
                else:
                    raw_df = candidate
                    st.dataframe(candidate.head(), use_container_width=True)
                    if not st.button("Predict Uploaded Employees", type="primary"):
                        raw_df = None
            except Exception as exc:
                st.error(f"CSV ဖတ်မရပါ: {exc}")

    if raw_df is not None:
        try:
            result = predict_records(raw_df, artifact, Path(selected).name)
            st.session_state.prediction_results = result
            st.success(f"Prediction ပြီးပါပြီ။ ဝန်ထမ်း {len(result)} ဦး")
        except Exception as exc:
            st.error(f"Prediction မအောင်မြင်ပါ: {exc}")

    results = st.session_state.get("prediction_results")
    if results is not None and not results.empty:
        st.subheader("Prediction Results")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Prediction Results (CSV)",
            results.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediction_results.csv",
            mime="text/csv",
        )


def dashboard_page():
    st.header("📊 Attrition Analytics Dashboard")
    df = st.session_state.get("prediction_results")
    if df is None or df.empty:
        st.info("Dashboard ကြည့်ရန် အရင်ဆုံး Prediction ထုတ်ပေးပါ။")
        return

    probs = pd.to_numeric(df["Leave_Probability"], errors="coerce").fillna(0)
    high = int((probs >= 65).sum())
    medium = int(((probs >= 40) & (probs < 65)).sum())
    low = int((probs < 40).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Employees", len(df))
    c2.metric("High Risk", high)
    c3.metric("Medium Risk", medium)
    c4.metric("Low Risk", low)
    c5.metric("Average Leave %", f"{probs.mean():.1f}%")

    risk_df = pd.DataFrame({
        "Risk Level": ["High Risk", "Medium Risk", "Low Risk"],
        "Employees": [high, medium, low],
    })
    a, b = st.columns(2)
    with a:
        st.subheader("Risk Tier Distribution")
        st.plotly_chart(
            px.bar(risk_df, x="Risk Level", y="Employees", text="Employees"),
            use_container_width=True,
        )
    with b:
        st.subheader("Employee Leave Probability")
        top = df.sort_values("Leave_Probability", ascending=False).head(15)
        st.plotly_chart(
            px.bar(top, x="Emp_ID", y="Leave_Probability", color="Risk_Level"),
            use_container_width=True,
        )
    if "Department" in df:
        st.subheader("Department Comparison")
        dept = df.assign(Leave_Probability=probs).groupby(
            "Department", as_index=False
        )["Leave_Probability"].mean().sort_values("Leave_Probability", ascending=False)
        st.plotly_chart(
            px.bar(dept, x="Department", y="Leave_Probability"),
            use_container_width=True,
        )


def training_page():
    require_admin()
    st.header("🧠 Train AI Model")
    st.warning("Training လုပ်ရန် train2m.py နှင့် ၎င်း၏ dependencies များကို မူလ Project ထဲတွင် ထားရှိပါ။")
    uploaded = st.file_uploader("Training CSV Upload", type=["csv"], key="training_csv")
    dept_options = ["All"] + DEFAULT_DEPARTMENTS
    department = st.selectbox("Filter Department", dept_options)
    model_label = st.selectbox("Algorithm", list(MODEL_TYPES.keys()))
    output_name = st.text_input("Output Model Filename", "attrition_model.joblib")
    if uploaded and st.button("Validate CSV"):
        try:
            df = pd.read_csv(uploaded)
            df.columns = [str(c).strip() for c in df.columns]
            if df.empty:
                st.error("CSV ထဲတွင် data မရှိပါ။")
            elif "Attrition" not in df.columns:
                st.error("Attrition target column မပါဝင်ပါ။")
            elif not set(df["Attrition"].astype(str).str.strip()).issubset({"Yes", "No"}):
                st.error("Attrition column တွင် Yes / No သာ ပါဝင်ရပါမည်။")
            else:
                st.session_state.training_df = df
                st.success(f"CSV Format မှန်ကန်ပါသည်။ Rows: {len(df)}")
                st.dataframe(df.head(), use_container_width=True)
        except Exception as exc:
            st.error(f"CSV ဖတ်မရပါ: {exc}")

    if st.button("Start Model Training", type="primary", disabled=("training_df" not in st.session_state)):
        try:
            df = st.session_state.training_df.copy()
            name = output_name.strip() or "attrition_model.joblib"
            if not name.lower().endswith(".joblib"):
                name += ".joblib"
            output_path = MODEL_DIR / Path(name).name
            with st.spinner("Model Training လုပ်နေပါသည်..."):
                summary = train_attrition_model(
                    df=df,
                    output_model_path=output_path,
                    department=department,
                    model_type=MODEL_TYPES[model_label],
                    salary_scale=dict(DEFAULT_SALARY_SCALE),
                )
            st.success(f"Model သိမ်းဆည်းပြီးပါပြီ: {summary['model_path']}")
            auc = summary.get("auc")
            st.metric("Test ROC-AUC", f"{auc:.3f}" if auc is not None else "N/A")
            st.text(summary.get("report", ""))
            st.cache_resource.clear()
        except Exception as exc:
            st.error(f"Training မအောင်မြင်ပါ: {exc}")


# ------------------------- APP ROUTER -------------------------

def main():
    db_connect()
    if "user" not in st.session_state:
        st.session_state.user = None
    if "prediction_results" not in st.session_state:
        st.session_state.prediction_results = None

    if not st.session_state.user:
        login_screen()
        return

    user = st.session_state.user
    st.sidebar.title("Employee Analytics")
    st.sidebar.success(f"{user['username']} ({user['role'].upper()})")
    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.user = None
        st.session_state.prediction_results = None
        st.rerun()

    pages = ["Prediction", "Dashboard"]
    if user["role"] == "admin":
        pages += ["Admin Console", "Train Model"]
    page = st.sidebar.radio("Navigation", pages)

    st.title("Employee Attrition Prediction System")
    if page == "Prediction":
        prediction_page()
    elif page == "Dashboard":
        dashboard_page()
    elif page == "Admin Console":
        admin_page()
    elif page == "Train Model":
        training_page()


if __name__ == "__main__":
    main()
