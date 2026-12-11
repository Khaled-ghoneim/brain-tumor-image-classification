"""Initialize the application's SQLite database without deleting existing users."""
import os
import sqlite3

database_path = os.environ.get(
    "DATABASE_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "database.db")
)
os.makedirs(os.path.dirname(database_path) or ".", exist_ok=True)

with sqlite3.connect(database_path) as connection:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS users ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "username TEXT NOT NULL, password TEXT NOT NULL)"
    )
