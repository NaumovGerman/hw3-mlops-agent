"""Create credentials once. Never replace the password of an existing volume."""
import os
import secrets

keys = ["DB_PASSWORD", "SERVICE_KEY", "ALICE", "ANTON", "BORIS", "OLGA"]
with open(".env", "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
    for key in keys:
        print(f"{key}={secrets.token_hex(24)}", file=f)
