import sys
sys.path.insert(0, r"C:\Users\jonag\CascadeProjects\buildmc-ai")
from buildmc_ai.trainer.training_db import TrainingDatabase

db = TrainingDatabase(r"C:\Users\jonag\CascadeProjects\buildmc-ai\data\training.db")
print("before:", db.get_stats())
with db._connect() as conn:
    conn.execute("DELETE FROM training_history")
    conn.execute(
        "UPDATE training_examples SET status='pending', times_trained=0, "
        "last_trained_at=NULL, last_trained_model=NULL WHERE status='completed'"
    )
    conn.commit()
print("after:", db.get_stats())
