"""
One-time setup: promote an existing account to Admin.
Run: python promote_admin.py
This does not create a new account and does not reset the database.
"""
import getpass
import sqlite3
from auth_V1Error import DB_PATH, _connect, _verify_password

def main():
    with _connect() as conn:
        existing_admin = conn.execute(
            "SELECT username FROM users WHERE role='admin' LIMIT 1"
        ).fetchone()
        if existing_admin:
            print(f"Admin account already exists: {existing_admin[0]}")
            return

        username = input("Existing username: ").strip()
        password = getpass.getpass("Existing account password: ")
        row = conn.execute(
            "SELECT password_hash, password_salt FROM users WHERE username=?",
            (username,)
        ).fetchone()

        if not row or not _verify_password(password, row[1], row[0]):
            print("Login details are incorrect. No changes made.")
            return

        conn.execute(
            "UPDATE users SET role='admin' WHERE username=?", (username,)
        )
        conn.commit()
        print(f"Success: {username} is now the Admin.")

if __name__ == "__main__":
    main()
