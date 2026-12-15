import sqlite3
from pathlib import Path
from .config import ROOT
DB=ROOT/"data"/"conversations.sqlite3"
class ConversationMemory:
    def __init__(self,path=DB):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id,id)")
    def connect(self):return sqlite3.connect(self.path)
    def add(self,sid,role,content):
        with self.connect() as db:db.execute("INSERT INTO messages(session_id,role,content) VALUES(?,?,?)",(sid,role,content))
    def recent(self,sid,limit=8):
        with self.connect() as db:rows=db.execute("SELECT role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",(sid,limit)).fetchall()
        return [{"role":r,"content":c} for r,c in reversed(rows)]
    def clear(self,sid):
        with self.connect() as db:db.execute("DELETE FROM messages WHERE session_id=?",(sid,))
