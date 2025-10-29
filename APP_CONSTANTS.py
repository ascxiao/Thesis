system_prompt_file = open("system_prompt.txt", "r", encoding= "utf-8")

class AppConstants:
    DB_USER = "root"
    DB_PASSWORD = ""
    DB_PORT = "3306"
    DB_NAME = "ollamaquestionservice"

    OLLAMA_URL = "http://localhost:11434/api/generate"
    OLLAMA_MODEL = "llama3.1:8b"
    OLLAMA_SYSTEM_PROMPT = system_prompt_file.read()