import sqlite3

# Conecta a la base de datos
conn = sqlite3.connect('database.db')
c = conn.cursor()

# Agrega la columna foto_path si no existe
c.execute('PRAGMA table_info(violaciones)')
columns = [col[1] for col in c.fetchall()]
if 'foto_path' not in columns:
    c.execute('ALTER TABLE violaciones ADD COLUMN foto_path TEXT')

# Guarda los cambios
conn.commit()
conn.close()

print("Columna 'foto_path' agregada exitosamente.")