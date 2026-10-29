import sqlite3
from datetime import datetime

DATABASE_NAME = "resolveai.db"


def create_database():

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS complaints
        (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            complaint_text TEXT NOT NULL,

            predicted_category TEXT,

            department TEXT,

            confidence REAL,

            status TEXT,

            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_complaint(
    complaint_text,
    predicted_category,
    department,
    confidence
):

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO complaints
        (
            complaint_text,
            predicted_category,
            department,
            confidence,
            status,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            complaint_text,
            predicted_category,
            department,
            confidence,
            "New",
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )
    )

    conn.commit()
    conn.close()


def get_complaints():

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            complaint_text,
            predicted_category,
            department,
            confidence,
            status,
            created_at
        FROM complaints
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows