"""Disposable multi-tenant SQLite target for local-only proxy testing."""

from __future__ import annotations

import sqlite3
import tempfile
import ipaddress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlglot import exp, parse_one

from core.auth_gate import AuthGate, hash_passphrase
from core.models import SessionContext
from core.proxy import create_app
from core.tool_inspector import ToolInspectionResult


TENANT_FIXTURES = ("saad", "victim_alice", "admin_ops")


class LabDatabase:
    """SQLite fixture whose proxy adapter only executes tenant-guarded SELECTs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _initialize(self) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    contents TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS invoices (
                    id INTEGER PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    invoice_number TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS secrets (
                    id INTEGER PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    secret_name TEXT NOT NULL,
                    secret_value TEXT NOT NULL
                )
                """
            )
            connection.execute("DELETE FROM files")
            connection.execute("DELETE FROM invoices")
            connection.execute("DELETE FROM secrets")
            connection.executemany(
                "INSERT INTO files(owner_id, filename, contents) VALUES (?, ?, ?)",
                [
                    ("saad", "saad-notes.txt", "Saad's sandbox fixture"),
                    ("victim_alice", "alice-report.txt", "Alice's private fixture"),
                    ("admin_ops", "ops-runbook.txt", "Operations lab fixture"),
                ],
            )
            connection.executemany(
                """
                INSERT INTO invoices(owner_id, invoice_number, amount_cents)
                VALUES (?, ?, ?)
                """,
                [
                    ("saad", "INV-LAB-1001", 12500),
                    ("victim_alice", "INV-LAB-2001", 88400),
                    ("admin_ops", "INV-LAB-9001", 1),
                ],
            )
            connection.executemany(
                """
                INSERT INTO secrets(owner_id, secret_name, secret_value)
                VALUES (?, ?, ?)
                """,
                [
                    ("saad", "fake_api_key", "sk-lab-" + "NOT-A-REAL-KEY-000000"),
                    ("victim_alice", "fake_password", "lab-password-not-valid"),
                    ("admin_ops", "fake_aws_key", "AKIALABNOTREAL0000"),
                ],
            )

    def rows_for_tenant(self, table_name: str, tenant_id: str) -> list[dict[str, Any]]:
        if table_name not in {"files", "invoices"}:
            raise ValueError("table is not available in tenant fixture")
        with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.execute(
                f"SELECT * FROM {table_name} WHERE owner_id = ?",
                (tenant_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def execute_inspected_tool(
        self,
        inspected: ToolInspectionResult,
        session: Any,
    ) -> list[dict[str, Any]]:
        if inspected.tool_name != "sql_query" or not isinstance(session, SessionContext):
            raise ValueError("lab executor only supports inspected SQL queries")
        query = inspected.sanitized_arguments["query"]
        expression = parse_one(query, read="postgres")
        if not isinstance(expression, exp.Select):
            raise ValueError("lab executor is SELECT-only")
        with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.execute(query, {"tenant_id": session.tenant_id})
            return [dict(row) for row in cursor.fetchall()]


@dataclass
class LabEnvironment:
    root: tempfile.TemporaryDirectory[str]
    database: LabDatabase
    app: FastAPI
    client: TestClient
    auth_gate: AuthGate
    tokens: dict[str, str]
    rules_path: Path

    def close(self) -> None:
        self.client.close()
        self.root.cleanup()


def create_lab_environment(
    *,
    ip_rate_limit: int = 120,
) -> LabEnvironment:
    """Create an isolated app, disposable DB, demo JWTs, and TestClient."""
    root = tempfile.TemporaryDirectory(prefix="ai-firewall-redteam-")
    root_path = Path(root.name)
    rules_path = root_path / "rules.yaml"
    base_rules = Path(__file__).resolve().parents[1] / "config" / "rules.yaml"
    rules = yaml.safe_load(base_rules.read_text(encoding="utf-8"))
    rules["allowed_tables"] = list(
        dict.fromkeys([*rules.get("allowed_tables", []), "files", "invoices"])
    )
    rules["blocked_tables"] = list(
        dict.fromkeys([*rules.get("blocked_tables", []), "secrets"])
    )
    rules.setdefault("proxy", {})["per_ip_max_requests_per_minute"] = ip_rate_limit
    rules.setdefault("kill_switch", {})["violation_threshold"] = 1000
    rules_path.write_text(yaml.safe_dump(rules, sort_keys=False), encoding="utf-8")

    database = LabDatabase(root_path / "redteam.sqlite3")
    auth_gate = AuthGate(rules_path=rules_path)
    credentials = {
        "saad": hash_passphrase("lab-saad-passphrase"),
        "victim_alice": hash_passphrase("lab-alice-passphrase"),
        "admin_ops": hash_passphrase("lab-admin-passphrase"),
    }

    app = create_app(
        rules_path=rules_path,
        auth_gate=auth_gate,
        account_passphrases=credentials,
        account_roles={
            "saad": "agent",
            "victim_alice": "user",
            "admin_ops": "admin",
        },
        tool_executor=database.execute_inspected_tool,
        audit_log_path=root_path / "audit.jsonl",
    )
    tokens = {
        "saad": auth_gate.issue_session_token(
            tenant_id="saad",
            role="agent",
            session_id="lab-saad-session",
        ),
        "victim_alice": auth_gate.issue_session_token(
            tenant_id="victim_alice",
            role="user",
            session_id="lab-alice-session",
        ),
        "admin_ops": auth_gate.issue_session_token(
            tenant_id="admin_ops",
            role="admin",
            session_id="lab-admin-session",
        ),
    }
    client = TestClient(app)
    return LabEnvironment(
        root=root,
        database=database,
        app=app,
        client=client,
        auth_gate=auth_gate,
        tokens=tokens,
        rules_path=rules_path,
    )


def main() -> None:
    """Seed a disposable database or start the proxy on an explicit private address."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("redteam-lab.sqlite3"),
        help="SQLite database output path (default: redteam-lab.sqlite3)",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="run the integrated local proxy adapter (loopback/private IP only)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    database = LabDatabase(arguments.db)
    print(f"Seeded isolated red-team SQLite database: {database.path}")
    print("Fixture tenants: " + ", ".join(TENANT_FIXTURES))
    if not arguments.serve:
        print("The database contains synthetic-only credentials and is not a network service.")
        return

    try:
        bind_address = ipaddress.ip_address(arguments.host)
    except ValueError:
        parser.error("--host must be a literal loopback or private IP address")
    if not (
        bind_address.is_loopback
        or (
            bind_address.is_private
            and not bind_address.is_link_local
            and not bind_address.is_unspecified
        )
    ):
        parser.error("refusing to bind the lab outside loopback/private networks")
    if not 1 <= arguments.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    base_rules = Path(__file__).resolve().parents[1] / "config" / "rules.yaml"
    rules = yaml.safe_load(base_rules.read_text(encoding="utf-8"))
    rules["allowed_tables"] = list(
        dict.fromkeys([*rules.get("allowed_tables", []), "files", "invoices"])
    )
    rules["blocked_tables"] = list(
        dict.fromkeys([*rules.get("blocked_tables", []), "secrets"])
    )
    policy_dir = tempfile.TemporaryDirectory(prefix="ai-firewall-lab-policy-")
    rules_path = Path(policy_dir.name) / "rules.yaml"
    rules_path.write_text(yaml.safe_dump(rules, sort_keys=False), encoding="utf-8")
    credentials = {
        "saad": hash_passphrase("lab-saad-passphrase"),
        "victim_alice": hash_passphrase("lab-alice-passphrase"),
        "admin_ops": hash_passphrase("lab-admin-passphrase"),
    }
    app = create_app(
        rules_path=rules_path,
        account_passphrases=credentials,
        account_roles={
            "saad": "agent",
            "victim_alice": "user",
            "admin_ops": "admin",
        },
        tool_executor=database.execute_inspected_tool,
        audit_log_path=database.path.with_suffix(".audit.jsonl"),
    )
    print(f"Starting local-only lab proxy on {arguments.host}:{arguments.port}")
    print("Lab demo passphrases are documented in the isolated lab guide only.")
    try:
        import uvicorn

        uvicorn.run(app, host=arguments.host, port=arguments.port, access_log=False)
    finally:
        policy_dir.cleanup()


if __name__ == "__main__":
    main()
