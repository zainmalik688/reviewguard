"""Step 3: the ReviewGuard website, with accounts and login.

Run:   python app.py      then open http://127.0.0.1:5000

Security in short:
- Passwords are stored only as salted hashes (never the password itself).
- After login, the browser gets a signed session cookie that JavaScript cannot read.
- Every form carries a secret token (CSRF token), so other websites cannot submit forms for you.
- 5 wrong passwords from one address lock login for 15 minutes.
- Every page except login and sign-up needs a logged-in user.
"""

import os
import re
import secrets
import sqlite3
import time
from functools import wraps
from pathlib import Path

from flask import Flask, abort, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import detector

FOLDER = Path(__file__).parent
SECRET_KEY_FILE = FOLDER / "secret_key.txt"
MAX_REVIEW_LENGTH = 5000
MAX_FAILED_LOGINS = 5
LOCK_SECONDS = 15 * 60


def load_secret_key():
    """The key that signs session cookies. Made once at random and kept in a file Git ignores."""
    if os.environ.get("REVIEWGUARD_SECRET_KEY"):
        return os.environ["REVIEWGUARD_SECRET_KEY"]
    if not SECRET_KEY_FILE.exists():
        SECRET_KEY_FILE.write_text(secrets.token_hex(32))
    return SECRET_KEY_FILE.read_text().strip()


app = Flask(__name__)
app.config.update(
    SECRET_KEY=load_secret_key(),
    DATABASE=FOLDER / "users.db",
    SESSION_COOKIE_HTTPONLY=True,      # JavaScript cannot read the cookie
    SESSION_COOKIE_SAMESITE="Lax",     # the cookie is not sent with forms from other sites
    PERMANENT_SESSION_LIFETIME=60 * 60,  # log out after 1 hour
    MAX_CONTENT_LENGTH=64 * 1024,      # refuse very large requests
)

failed_logins = {}  # address -> times of recent wrong passwords

# A real hash of a random password. Checked when a username does not exist, so a wrong
# username takes as long as a wrong password and does not reveal which usernames exist.
DUMMY_HASH = generate_password_hash(secrets.token_hex(16))


# ---------- database ----------

def run_sql(query, values=()):
    """Run one SQL command and return the first row (or None)."""
    db = sqlite3.connect(app.config["DATABASE"])
    try:
        row = db.execute(query, values).fetchone()  # "?" placeholders block SQL injection
        db.commit()
        return row
    finally:
        db.close()


def create_users_table():
    run_sql("CREATE TABLE IF NOT EXISTS users ("
            "id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)")


# ---------- security helpers ----------

def csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(16)
    return session["csrf_token"]


app.jinja_env.globals["csrf_token"] = csrf_token  # templates can call {{ csrf_token() }}


@app.before_request
def check_csrf_token():
    if request.method == "POST":
        expected = session.get("csrf_token")
        sent = request.form.get("csrf_token", "")
        if not expected or not secrets.compare_digest(sent, expected):
            abort(400)


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"  # the site cannot be shown inside another site
    response.headers["Content-Security-Policy"] = "default-src 'self'"  # no outside scripts or styles
    response.headers["Referrer-Policy"] = "same-origin"
    return response


def login_required(page):
    @wraps(page)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return page(*args, **kwargs)
    return wrapper


def too_many_failed_logins(address):
    now = time.time()
    recent = [t for t in failed_logins.get(address, []) if now - t < LOCK_SECONDS]
    failed_logins[address] = recent
    return len(recent) >= MAX_FAILED_LOGINS


# ---------- pages ----------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not re.fullmatch(r"[A-Za-z0-9_]{3,30}", username):
            flash("Username: 3 to 30 letters, numbers or _.", "error")
        elif not 8 <= len(password) <= 128:
            flash("Password: 8 to 128 characters.", "error")
        elif password != request.form.get("confirm", ""):
            flash("The two passwords are different.", "error")
        else:
            try:
                run_sql("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                        (username, generate_password_hash(password)))
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is taken.", "error")
    return render_template("auth.html", mode="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        address = request.remote_addr
        if too_many_failed_logins(address):
            flash("Too many wrong passwords. Try again in 15 minutes.", "error")
            return render_template("auth.html", mode="login"), 429

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = run_sql("SELECT password_hash FROM users WHERE username = ?", (username,))
        stored_hash = user[0] if user else DUMMY_HASH
        if check_password_hash(stored_hash, password) and user:
            session.clear()  # a fresh session after login
            session["user"] = username
            session.permanent = True
            return redirect(url_for("home"))

        failed_logins.setdefault(address, []).append(time.time())
        flash("Wrong username or password.", "error")  # same message either way
    return render_template("auth.html", mode="login")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You are logged out.", "success")
    return redirect(url_for("login"))


def number_or_none(field):
    """Read a whole number (0 or more) from the form; empty means "not given"."""
    value = request.form.get(field, "").strip()
    return int(value) if value.isdigit() else None


@app.route("/", methods=["GET", "POST"])
@login_required
def home():
    result, review = None, ""
    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            flash("Please paste a review.", "error")
        elif len(review) > MAX_REVIEW_LENGTH:
            flash(f"The review is too long (at most {MAX_REVIEW_LENGTH} characters).", "error")
        else:
            other = request.form.get("other_review", "").strip()[:MAX_REVIEW_LENGTH]
            result = detector.analyse(
                review,
                account_age_days=number_or_none("account_age_days"),
                reviews_last_24h=number_or_none("reviews_last_24h"),
                extreme_ratings=request.form.get("extreme_ratings") == "yes",
                other_review=other,
            )
    return render_template("home.html", result=result, review=review)


create_users_table()

if __name__ == "__main__":
    # debug stays off: the debug page would let visitors run code.
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=5000, debug=False)
