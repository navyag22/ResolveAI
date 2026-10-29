"""SQLite storage, authentication and authorization for ResolveAI."""
import argparse
from contextlib import contextmanager, closing
from datetime import datetime, timezone, timedelta
import getpass
import hashlib
import hmac
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3

DATABASE_NAME = os.environ.get('RESOLVEAI_DB_PATH', str(Path(__file__).with_name('resolveai.db')))
ITERATIONS = 600_000
STATUSES = ('New', 'In Progress', 'Resolved', 'Closed')

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

@contextmanager
def connection():
    c = sqlite3.connect(DATABASE_NAME, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA foreign_keys=ON')
    try:
        with c:
            yield c
    finally:
        c.close()

def create_database():
    """Additive, transactional migration; existing rows and timestamps stay intact."""
    with connection() as c:
        c.execute('BEGIN IMMEDIATE')
        exists = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='complaints'").fetchone()
        if exists:
            columns = {r['name'] for r in c.execute('PRAGMA table_info(complaints)')}
            required = {'id', 'complaint_text', 'predicted_category', 'department', 'confidence', 'status', 'created_at'}
            if not required <= columns:
                raise RuntimeError('Unsupported complaint schema; database was not changed.')
            if 'owner_id' not in columns:
                backup = str(DATABASE_NAME) + '.before-auth-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.bak'
                with closing(sqlite3.connect(DATABASE_NAME)) as source, closing(sqlite3.connect(backup)) as dest:
                    source.backup(dest)
        c.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('customer','admin')),
            created_at TEXT NOT NULL)''')
        c.execute('''CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT, complaint_text TEXT NOT NULL,
            predicted_category TEXT, department TEXT, confidence REAL, status TEXT,
            created_at TEXT, owner_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            issue TEXT, sub_issue TEXT)''')
        columns = {r['name'] for r in c.execute('PRAGMA table_info(complaints)')}
        for name, kind in [('owner_id', 'INTEGER REFERENCES users(id) ON DELETE SET NULL'), ('issue', 'TEXT'), ('sub_issue', 'TEXT')]:
            if name not in columns:
                c.execute(f'ALTER TABLE complaints ADD COLUMN {name} {kind}')
        c.execute('CREATE INDEX IF NOT EXISTS complaints_owner ON complaints(owner_id)')
        c.execute('''CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at TEXT NOT NULL)''')
        c.execute('''CREATE TABLE IF NOT EXISTS login_attempts (
            email TEXT PRIMARY KEY, failures INTEGER NOT NULL, locked_until TEXT)''')
        c.execute('PRAGMA user_version=1')

def normalize_email(email):
    email = email.strip().lower()
    if len(email) > 254 or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email):
        raise ValueError('Enter a valid email address.')
    return email

def hash_password(password):
    if not 12 <= len(password) <= 128:
        raise ValueError('Use a password between 12 and 128 characters.')
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, ITERATIONS)
    return f'pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}'

def verify_password(password, encoded):
    try:
        algorithm, rounds, salt, expected = encoded.split('$')
        if algorithm != 'pbkdf2_sha256' or len(password) > 128:
            return False
        actual = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), int(rounds)).hex()
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False

_DUMMY = hash_password(secrets.token_urlsafe(24))

def signup(email, password):
    email, encoded = normalize_email(email), hash_password(password)
    try:
        with connection() as c:
            return c.execute("INSERT INTO users(email,password_hash,role,created_at) VALUES (?,?,'customer',?)", (email, encoded, now())).lastrowid
    except sqlite3.IntegrityError:
        raise ValueError('Unable to create account with that email.') from None

def provision_admin(email, password):
    """Local operator only: never exposed through the web app; no promotion by email."""
    with connection() as c:
        c.execute("INSERT INTO users(email,password_hash,role,created_at) VALUES (?,?,'admin',?)", (normalize_email(email), hash_password(password), now()))

def login(email, password):
    email = normalize_email(email)
    with connection() as c:
        c.execute('BEGIN IMMEDIATE')
        attempt = c.execute('SELECT * FROM login_attempts WHERE email=?', (email,)).fetchone()
        if attempt and attempt['locked_until'] and attempt['locked_until'] > now():
            return None
        user = c.execute('SELECT * FROM users WHERE email=?', (email,)).fetchone()
        valid = verify_password(password, user['password_hash'] if user else _DUMMY)
        if not valid:
            failures = (attempt['failures'] if attempt and not attempt['locked_until'] else 0) + 1
            lock = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(timespec='seconds') if failures >= 5 else None
            c.execute('INSERT OR REPLACE INTO login_attempts VALUES (?,?,?)', (email, failures, lock))
            return None
        c.execute('DELETE FROM login_attempts WHERE email=?', (email,))
        c.execute('DELETE FROM sessions WHERE expires_at<=?', (now(),))
        token = secrets.token_urlsafe(32)
        expiry = (datetime.now(timezone.utc) + timedelta(hours=8)).isoformat(timespec='seconds')
        c.execute('INSERT INTO sessions VALUES (?,?,?)', (_token_hash(token), user['id'], expiry))
        return token

def _token_hash(token):
    return hashlib.sha256((token or '').encode()).hexdigest()

def _actor(c, token, admin=False):
    user = c.execute('''SELECT u.id,u.email,u.role,u.created_at FROM users u JOIN sessions s ON s.user_id=u.id
                        WHERE s.token_hash=? AND s.expires_at>?''', (_token_hash(token), now())).fetchone()
    if not user or (admin and user['role'] != 'admin'):
        raise PermissionError('Sign in with an authorized account.')
    return dict(user)

def current_user(token):
    with connection() as c:
        try:
            return _actor(c, token)
        except PermissionError:
            return None

def logout(token):
    with connection() as c:
        c.execute('DELETE FROM sessions WHERE token_hash=?', (_token_hash(token),))

def save_complaint(token, issue, sub_issue, category, department, confidence):
    issue, sub_issue = issue.strip(), sub_issue.strip()
    if not issue or len(issue) > 10000 or len(sub_issue) > 10000:
        raise ValueError('Enter an issue; each field must be at most 10,000 characters.')
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0 <= confidence <= 100:
        raise ValueError('Invalid confidence score.')
    with connection() as c:
        c.execute('BEGIN IMMEDIATE')
        user = _actor(c, token)
        return c.execute('''INSERT INTO complaints
            (complaint_text,predicted_category,department,confidence,status,created_at,owner_id,issue,sub_issue)
            VALUES (?,?,?,?,'New',?,?,?,?)''',
            (f'Issue: {issue} | Sub-issue: {sub_issue}', str(category), department, confidence, now(), user['id'], issue, sub_issue)).lastrowid

def get_complaints(token, all_customers=False):
    with connection() as c:
        user = _actor(c, token, admin=all_customers)
        sql = '''SELECT c.*,u.email AS owner_email FROM complaints c LEFT JOIN users u ON c.owner_id=u.id'''
        args = ()
        if not all_customers:
            sql += ' WHERE c.owner_id=?'
            args = (user['id'],)
        return [dict(r) for r in c.execute(sql + ' ORDER BY c.id DESC', args)]

def list_customers(token):
    with connection() as c:
        _actor(c, token, admin=True)
        return [dict(r) for r in c.execute("SELECT id,email,created_at FROM users WHERE role='customer' ORDER BY id DESC")]

def delete_customer(token, customer_id):
    with connection() as c:
        c.execute('BEGIN IMMEDIATE')
        _actor(c, token, admin=True)
        # ON DELETE SET NULL retains complaints; sessions are revoked by CASCADE.
        if c.execute("DELETE FROM users WHERE id=? AND role='customer'", (int(customer_id),)).rowcount != 1:
            raise ValueError('Customer not found.')

def update_status(token, complaint_id, status):
    if status not in STATUSES:
        raise ValueError('Invalid status.')
    with connection() as c:
        c.execute('BEGIN IMMEDIATE')
        _actor(c, token, admin=True)
        if c.execute('UPDATE complaints SET status=? WHERE id=?', (status, int(complaint_id))).rowcount != 1:
            raise ValueError('Complaint not found.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ResolveAI local administration')
    parser.add_argument('command', choices=['init', 'create-admin'])
    parser.add_argument('--email')
    args = parser.parse_args()
    create_database()
    if args.command == 'create-admin':
        email = args.email or input('Admin email: ')
        password = getpass.getpass('Admin password (12–128 characters): ')
        if password != getpass.getpass('Confirm password: '):
            raise SystemExit('Passwords do not match.')
        provision_admin(email, password)
        print('Admin created.')
    else:
        print('Database ready.')
