# fix_database.py
import sqlite3
from datetime import datetime

def fix_database():
    """Remove milliseconds from all timestamp fields"""
    conn = sqlite3.connect('api_keys.db')
    cursor = conn.cursor()
    
    # Get all keys
    cursor.execute('SELECT id, expires_at, created_at FROM api_keys')
    rows = cursor.fetchall()
    
    for row in rows:
        id, expires_at, created_at = row
        
        # Fix expires_at
        if expires_at and '.' in expires_at:
            new_expires = expires_at.split('.')[0]
            cursor.execute('UPDATE api_keys SET expires_at = ? WHERE id = ?', (new_expires, id))
            print(f"Fixed expires_at: {expires_at} -> {new_expires}")
        
        # Fix created_at
        if created_at and '.' in created_at:
            new_created = created_at.split('.')[0]
            cursor.execute('UPDATE api_keys SET created_at = ? WHERE id = ?', (new_created, id))
            print(f"Fixed created_at: {created_at} -> {new_created}")
    
    conn.commit()
    conn.close()
    print("✅ Database fixed!")

if __name__ == "__main__":
    fix_database()