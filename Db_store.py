import os
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
import mysql.connector
from mysql.connector import errorcode

def get_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", "231003@Parigyan"),
        database=os.getenv("MYSQL_DB", "coachsaab_db"),
        autocommit=False,
    )


def ensure_tables():
    ddl_sessions = (
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id CHAR(36) PRIMARY KEY,
            title VARCHAR(255),
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
    )

    ddl_messages = (
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INT AUTO_INCREMENT PRIMARY KEY,
            session_id CHAR(36) NOT NULL,
            role ENUM('user','assistant','system') NOT NULL,
            content TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_session_created_at (session_id, created_at),
            CONSTRAINT fk_messages_session FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
    )

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(ddl_sessions)
        cur.execute(ddl_messages)
        conn.commit()
    finally:
        cur.close()
        conn.close()



DB_DIR = "DATABASE" 

def ensure_db_dir(dir_path: str = DB_DIR) -> str:
    return dir_path


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_session(title: Optional[str] = None, dir_path: str = DB_DIR) -> Dict[str, Any]:
    session_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO sessions (id, title, created_at, updated_at)
            VALUES (%s, %s, %s, %s)
            """,
            (session_id, title, now, now),
        )
        conn.commit()
    finally:
        cur.close()
        conn.close()

    return {
        "id": session_id,
        "title": title,
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "messages": [],
    }


def list_sessions(limit: int = 50, dir_path: str = DB_DIR) -> List[Dict[str, Any]]:
    conn = get_connection()
    rows: List[Dict[str, Any]] = []
    try:
        cur = conn.cursor(dictionary=True)

        safe_limit = int(limit) if limit and limit > 0 else 50
        cur.execute(
            "SELECT id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT %s",
            (safe_limit,),
        )
        for r in cur.fetchall():
            rows.append(
                {
                    "id": r["id"],
                    "title": r["title"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                }
            )
    finally:
        cur.close()
        conn.close()
    return rows


def get_messages(session_id: str, dir_path: str = DB_DIR) -> List[Dict[str, Any]]:
    conn = get_connection()
    msgs: List[Dict[str, Any]] = []
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT role, content, created_at FROM messages WHERE session_id = %s ORDER BY created_at ASC",
            (session_id,),
        )
        for r in cur.fetchall():
            msgs.append(
                {
                    "role": r["role"],
                    "content": r["content"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
            )
    finally:
        cur.close()
        conn.close()
    return msgs


def append_message(session_id: str, role: str, content: str, dir_path: str = DB_DIR) -> None:
    now = datetime.now(timezone.utc)
    conn = get_connection()
    try:
        cur = conn.cursor()
        
        cur.execute("SELECT 1 FROM sessions WHERE id = %s", (session_id,))
        exists = cur.fetchone() is not None
        if not exists:
            cur.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (%s, %s, %s, %s)",
                (session_id, None, now, now),
            )

       
        cur.execute(
            """
            INSERT INTO messages (session_id, role, content, created_at)
            VALUES (%s, %s, %s, %s)
            """,
            (session_id, role, content, now),
        )

        cur.execute("UPDATE sessions SET updated_at = %s WHERE id = %s", (now, session_id))
        conn.commit()
    finally:
        cur.close()
        conn.close()


def delete_session(session_id: str, dir_path: str = DB_DIR) -> bool:
    """Delete a single session and its messages. Returns True if deleted or missing, False if error."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        
        cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
        conn.commit()
        return True
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        return False
    finally:
        cur.close()
        conn.close()


def delete_all_sessions(dir_path: str = DB_DIR) -> int:
    """Delete all sessions (and messages via cascade). Returns count of deleted sessions."""
    conn = get_connection()
    deleted = 0
    try:
        cur = conn.cursor()
        
        cur.execute("SELECT COUNT(*) FROM sessions")
        (count_before,) = cur.fetchone()

        
        cur.execute("DELETE FROM sessions")
        conn.commit()
        deleted = int(count_before) if count_before else 0
    finally:
        cur.close()
        conn.close()
    return deleted
