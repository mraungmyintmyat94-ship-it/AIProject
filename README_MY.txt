# Employee Attrition System — ArcFace + Liveness Upgrade

## Files
- `auth.py`: replace the existing project's `auth.py` with this file.
- `requirements_arcface.txt`: dependency reference.
- `desktop_app.py`: keep your existing file. It already imports `require_login`
  and calls it before showing `AttritionDesktopApp`; no change is required
  for the authentication integration.

## Before replacing
1. Close the application.
2. Make a backup copy of `auth.py`, `auth_users.db`, and the `face_data` folder.
3. Keep the existing `auth_users.db`. This code does not delete users or alter
   password hashes. It only adds `role` if the column is missing.

## Install / verify
Activate the existing `.venv` with Python 3.13.2, then run:
`python -c "from auth import require_login, get_user_role, show_admin_console; print('AUTH IMPORT OK')"`

The ArcFace and liveness model files must already be installed in
`%USERPROFILE%\.insightface` as confirmed in the previous setup.

## Important migration note
Old `.yml` LBPH templates are not ArcFace embeddings. Existing accounts can
still use password login. An administrator must register each employee's face
again using the Admin Console before that employee can use face login.
Old `.yml` files are not deleted.

## Admin account
The existing database must already contain at least one account with
`role='admin'`. This package intentionally does not create or promote an
administrator automatically. Do not expose an admin-creation button to employees.

## Camera
The camera helper scans indices 0, 1, and 2. Close Teams/Zoom/Camera or other
apps that may be holding the webcam.

## Security / testing
RGB liveness is an anti-spoofing aid, not a guarantee against every attack.
The cosine threshold `FACE_MATCH_THRESHOLD = 0.45` is an initial setting;
test genuine users and printed/displayed photos on the actual webcam and adjust
conservatively. Do not use face-only login as the sole protection for critical
systems without a formal security assessment.
