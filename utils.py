import os
import datetime

LOG_FILE = "change_log.md"

def init_log():
    # Only write header if file doesn't exist to prevent wiping
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w") as f:
            f.write("# PyTorch SOTA Pipeline: Change Log & Tracking\n\n")

def log_change(message, category="INFO"):
    """
    Logs every major code generation, architectural decision, and bug fix.
    """
    init_log()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"- **[{timestamp}] [{category.upper()}]** {message}\n"
    print(log_entry, end="")
    with open(LOG_FILE, "a") as f:
        f.write(log_entry)

if __name__ == "__main__":
    os.makedirs("SOTA_Deforestation_PyTorch/results", exist_ok=True)
    os.makedirs("SOTA_Deforestation_PyTorch/checkpoints", exist_ok=True)
    os.makedirs("SOTA_Deforestation_PyTorch/logs", exist_ok=True)
    init_log()
    log_change("Initialized SOTA PyTorch project structure.", "SETUP")
