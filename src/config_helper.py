from pathlib import Path
from dotenv import dotenv_values

def get_db_config(readonly: bool = False):
    """
    Centralized configuration helper.
    Locates the root .env file and builds the laptop-safe database configuration payload.
    """
    # Dynamically find the .env file relative to this helper file's folder directory
    SCRIPT_DIR = Path(__file__).resolve().parent
    env_path = SCRIPT_DIR / ".." / ".env"
    
    config = dotenv_values(env_path)

    user = config.get("DB_CONSUMER_USER", config["DB_USER"]) if readonly else config["DB_USER"]
    password = config.get("DB_CONSUMER_PASSWORD", config["DB_PASSWORD"]) if readonly else config["DB_PASSWORD"]
    
   
    return {
        "dbname": config["DB_NAME"],
        "user": user,
        "password": password,
        "host": "localhost",
        "port": 5432,
    }
