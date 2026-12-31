# database.py
import sqlite3
import os

# 数据库文件路径（确保父目录存在）
DB_DIR = os.path.join(os.path.dirname(__file__), 'db')  # Learning_Assistant/db
DB_PATH = os.path.join(DB_DIR, 'conversations.db')  # 具体的数据库文件


def init_db():
    # 创建目录（如果不存在）
    os.makedirs(DB_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT,
            route TEXT,
            satisfied BOOLEAN,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_weakness (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            cluster_id INTEGER,
            topic TEXT,
            questions TEXT,
            advice TEXT,
            generated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # 按用户查历史/薄弱点的索引（会话隔离）
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_conv_user_time '
                   'ON conversations(user_id, timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_weak_user '
                   'ON user_weakness(user_id, generated_at)')
    # 概念掌握度账本（薄弱点一期）：无记录=未探索，不判薄弱
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS concept_mastery (
            user_id TEXT NOT NULL,
            concept_id TEXT NOT NULL,
            mastery REAL NOT NULL,
            evidence_count INTEGER NOT NULL DEFAULT 0,
            ask_count INTEGER NOT NULL DEFAULT 0,
            last_seen DATETIME,
            last_event TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, concept_id)
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_mastery_user '
                   'ON concept_mastery(user_id, mastery)')
    # 测验会话（薄弱点二期）：逐道呈现，answered_at 为空=未答
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS quiz_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            concept_id TEXT NOT NULL,
            question TEXT NOT NULL,
            options TEXT,
            answer TEXT NOT NULL,
            explanation TEXT,
            mode TEXT DEFAULT 'weak',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            answered_at DATETIME,
            user_answer TEXT,
            correct INTEGER
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_quiz_user_pending '
                   'ON quiz_sessions(user_id, answered_at, id)')
    conn.commit()
    conn.close()
    print("数据库初始化成功，文件位置：", DB_PATH)


if __name__ == "__main__":
    init_db()