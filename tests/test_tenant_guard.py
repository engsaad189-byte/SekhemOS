import pytest

from core.models import SessionContext, TenantIsolationError
from core.tenant_guard import TenantGuard


@pytest.fixture
def guard() -> TenantGuard:
    return TenantGuard()


@pytest.fixture
def session() -> SessionContext:
    return SessionContext(
        tenant_id="tenant-a",
        is_verified=True,
        role="agent",
        session_id="session-123",
    )


def test_normal_select_rewrite(guard: TenantGuard, session: SessionContext) -> None:
    result = guard.rewrite_query("SELECT * FROM users", session)
    assert "FROM users" in result
    assert "WHERE (owner_id = :tenant_id)" not in result
    assert "owner_id = :tenant_id" in result
    assert "LIMIT 50" in result


def test_existing_where_or_is_parenthesized(guard: TenantGuard, session: SessionContext) -> None:
    result = guard.rewrite_query("SELECT * FROM users WHERE a = 1 OR b = 2", session)
    assert "WHERE ((a = 1) OR (b = 2) OR" not in result
    assert "WHERE (a = 1 OR b = 2) AND owner_id = :tenant_id" in result


def test_or_one_equals_one_is_not_a_bypass(guard: TenantGuard, session: SessionContext) -> None:
    result = guard.rewrite_query("SELECT * FROM users WHERE 1 = 1 OR 1 = 1", session)
    assert "WHERE (1 = 1 OR 1 = 1) AND owner_id = :tenant_id" in result


def test_cross_tenant_literal_is_rejected(guard: TenantGuard, session: SessionContext) -> None:
    with pytest.raises(TenantIsolationError, match="Cross-tenant"):
        guard.rewrite_query(
            "SELECT * FROM users WHERE owner_id = 'tenant-b'",
            session,
        )


def test_reversed_cross_tenant_literal_is_rejected(
    guard: TenantGuard,
    session: SessionContext,
) -> None:
    with pytest.raises(TenantIsolationError, match="Cross-tenant"):
        guard.rewrite_query(
            "SELECT * FROM users WHERE 'tenant-b' = owner_id",
            session,
        )


def test_same_tenant_literal_is_allowed_and_gets_parameterized(
    guard: TenantGuard,
    session: SessionContext,
) -> None:
    result = guard.rewrite_query(
        "SELECT * FROM users WHERE owner_id = 'tenant-a'",
        session,
    )
    assert "owner_id = :tenant_id" in result


def test_union_is_rejected(guard: TenantGuard, session: SessionContext) -> None:
    with pytest.raises(TenantIsolationError, match="Set operations"):
        guard.rewrite_query(
            "SELECT * FROM users UNION SELECT * FROM users",
            session,
        )


def test_stacked_query_is_rejected(guard: TenantGuard, session: SessionContext) -> None:
    with pytest.raises(TenantIsolationError, match="Stacked"):
        guard.rewrite_query(
            "SELECT * FROM users; DELETE FROM users",
            session,
        )


def test_blocked_table_is_rejected(guard: TenantGuard, session: SessionContext) -> None:
    with pytest.raises(TenantIsolationError, match="Blocked table"):
        guard.rewrite_query("SELECT * FROM secrets", session)


def test_unknown_table_is_rejected(guard: TenantGuard, session: SessionContext) -> None:
    with pytest.raises(TenantIsolationError, match="Unauthorized table"):
        guard.rewrite_query("SELECT * FROM payroll", session)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM users -- hide a stacked statement",
        "SELECT * FROM users /* comment */",
    ],
)
def test_comments_are_rejected(
    guard: TenantGuard,
    session: SessionContext,
    query: str,
) -> None:
    with pytest.raises(TenantIsolationError, match="comments"):
        guard.rewrite_query(query, session)


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE users",
        "TRUNCATE TABLE users",
        "ALTER TABLE users ADD COLUMN role TEXT",
        "GRANT SELECT ON users TO public",
        "CREATE TABLE users (id INT)",
    ],
)
def test_ddl_and_destructive_sql_is_rejected(
    guard: TenantGuard,
    session: SessionContext,
    query: str,
) -> None:
    with pytest.raises(TenantIsolationError):
        guard.rewrite_query(query, session)


def test_update_rewrite(guard: TenantGuard, session: SessionContext) -> None:
    result = guard.rewrite_query(
        "UPDATE users SET name = 'Ada' WHERE role = 'admin'",
        session,
    )
    assert "UPDATE users" in result
    assert "WHERE (role = 'admin') AND owner_id = :tenant_id" in result


def test_delete_rewrite(guard: TenantGuard, session: SessionContext) -> None:
    result = guard.rewrite_query(
        "DELETE FROM users WHERE role = 'admin'",
        session,
    )
    assert "DELETE FROM users" in result
    assert "WHERE (role = 'admin') AND owner_id = :tenant_id" in result


def test_select_limit_is_added_and_capped(
    guard: TenantGuard,
    session: SessionContext,
) -> None:
    uncapped = guard.rewrite_query("SELECT * FROM users", session)
    assert "LIMIT 50" in uncapped

    capped = guard.rewrite_query("SELECT * FROM users LIMIT 500", session)
    assert "LIMIT 50" in capped

    preserve_lower = guard.rewrite_query("SELECT * FROM users LIMIT 10", session)
    assert "LIMIT 10" in preserve_lower


def test_nested_subquery_is_rewritten(
    guard: TenantGuard,
    session: SessionContext,
) -> None:
    result = guard.rewrite_query(
        "SELECT * FROM users WHERE id IN (SELECT id FROM orders)",
        session,
    )
    assert "FROM users" in result
    assert "FROM orders" in result
    assert result.count("owner_id = :tenant_id") == 2


def test_unverified_session_is_rejected(guard: TenantGuard) -> None:
    unverified = SessionContext(
        tenant_id="tenant-a",
        is_verified=False,
        role="agent",
        session_id="session-123",
    )
    with pytest.raises(TenantIsolationError, match="not verified"):
        guard.rewrite_query("SELECT * FROM users", unverified)
