"""Aktif Python ortamının paketlerini UTF-8 olarak kaydeder."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--exclude-editable"], text=True)
destination = root / "environment-lock.txt"
destination.write_text(packages, encoding="utf-8")
print("Ortam kaydedildi:", destination)
