"""User accounts: local sign-in and per-user run ownership.

Planned modules:

- ``passwords.py``  salted password hashing and verification.
- ``store.py``      ``AccountStore`` over ``runs/accounts.sqlite3``: users,
                    sessions, run ownership.

The accounts database is kept separate from the experiment store so that
guidance (which reads every finished run) never touches personal data.
"""
