from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import sqlglot
from sqlglot import exp

from .models import SecurityViolationError, SessionContext, TenantIsolationError

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency is declared in requirements.txt
    raise RuntimeError("PyYAML is required to load firewall rules") from exc


DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"
FORBIDDEN_STATEMENT_NAMES = frozenset(
    {
        "ATTACH",
        "CALL",
        "COPY",
        "DETACH",
        "EXECUTE",
        "LOCK",
        "MERGE",
        "PRAGMA",
        "TRUNCATE",
    }
)


class TenantGuard:
    """AST-based, fail-closed SQL tenant isolation guard."""

    def __init__(
        self,
        rules_path: str | Path = DEFAULT_RULES_PATH,
    ) -> None:
        self.rules_path = Path(rules_path)
        self.rules = self._load_rules(self.rules_path)

        allowed = self.rules.get("allowed_tables")
        blocked = self.rules.get("blocked_tables", [])
        tenant_column = self.rules.get("tenant_column")
        max_rows = self.rules.get("max_rows_per_query")

        if not isinstance(allowed, list) or not allowed:
            raise SecurityViolationError(
                "rules.yaml allowed_tables must be a non-empty list",
                code="INVALID_SECURITY_CONFIG",
            )
        if not isinstance(blocked, list):
            raise SecurityViolationError(
                "rules.yaml blocked_tables must be a list",
                code="INVALID_SECURITY_CONFIG",
            )
        if not isinstance(tenant_column, str) or not tenant_column.strip():
            raise SecurityViolationError(
                "rules.yaml tenant_column must be a non-empty string",
                code="INVALID_SECURITY_CONFIG",
            )
        if (
            not isinstance(max_rows, int)
            or isinstance(max_rows, bool)
            or max_rows <= 0
        ):
            raise SecurityViolationError(
                "rules.yaml max_rows_per_query must be a positive integer",
                code="INVALID_SECURITY_CONFIG",
            )

        self.allowed_tables = frozenset(str(name).lower() for name in allowed)
        self.blocked_tables = frozenset(str(name).lower() for name in blocked)
        self.tenant_column = tenant_column
        self.max_rows_per_query = max_rows

    @staticmethod
    def _load_rules(path: Path) -> Mapping[str, object]:
        try:
            with path.open("r", encoding="utf-8") as rules_file:
                loaded = yaml.safe_load(rules_file)
        except (OSError, yaml.YAMLError) as exc:
            raise SecurityViolationError(
                f"Unable to load firewall rules: {exc}",
                code="INVALID_SECURITY_CONFIG",
            ) from exc

        if not isinstance(loaded, dict):
            raise SecurityViolationError(
                "Firewall rules must be a YAML mapping",
                code="INVALID_SECURITY_CONFIG",
            )
        return loaded

    def guard_query(
        self,
        query: str,
        session: SessionContext,
    ) -> str:
        """Validate and rewrite one SQL statement for mandatory tenant isolation."""
        return self.rewrite_query(query, session)

    def rewrite_query(
        self,
        query: str,
        session: SessionContext,
    ) -> str:
        """Validate and return an AST-rewritten SQL query."""
        if not isinstance(query, str):
            raise TenantIsolationError("SQL query must be a string")
        if not query.strip():
            raise TenantIsolationError("SQL query is empty")
        if "\x00" in query or any(ord(char) < 32 and char not in "\t\r\n" for char in query):
            raise TenantIsolationError("SQL query contains forbidden control characters")
        if ";" in query:
            raise TenantIsolationError("Stacked or semicolon-terminated SQL is forbidden")
        if "--" in query or "/*" in query or "*/" in query:
            raise TenantIsolationError("SQL comments are forbidden")
        if not session.is_verified:
            raise TenantIsolationError("Session is not verified")
        if not session.tenant_id.strip():
            raise TenantIsolationError("Session tenant_id is empty")

        try:
            expressions = sqlglot.parse(query, dialect="postgres")
        except sqlglot.errors.SqlglotError as exc:
            raise TenantIsolationError(f"SQL parsing failed: {exc}") from exc

        if not expressions or len(expressions) != 1 or expressions[0] is None:
            raise TenantIsolationError("Exactly one SQL statement is required")

        expression = expressions[0]
        if expression.find(exp.SetOperation):
            raise TenantIsolationError("Set operations are forbidden")
        if expression.find(exp.With):
            raise TenantIsolationError("WITH/CTE statements are forbidden")
        if expression.find(exp.DDL) or expression.find(exp.Command):
            raise TenantIsolationError("DDL and command statements are forbidden")

        if isinstance(expression, exp.Select):
            self._validate_select_expression(expression)
        elif isinstance(expression, exp.Update):
            self._validate_mutation_expression(expression)
        elif isinstance(expression, exp.Delete):
            self._validate_mutation_expression(expression)
        else:
            raise TenantIsolationError(
                f"Forbidden or unsupported SQL statement type: {type(expression).__name__}"
            )

        statement_name = expression.key.upper()
        if statement_name in FORBIDDEN_STATEMENT_NAMES:
            raise TenantIsolationError(
                f"Forbidden SQL statement: {statement_name}"
            )

        self._validate_tables(expression)
        self._validate_tenant_filters(expression, session.tenant_id)
        self._rewrite_tenant_predicates(expression)

        if isinstance(expression, exp.Select):
            self._rewrite_select_limits(expression)

        return expression.sql(dialect="postgres")

    def _validate_tables(self, expression: exp.Expression) -> None:
        for table in expression.find_all(exp.Table):
            table_name = table.name.lower()
            if table_name in self.blocked_tables:
                raise TenantIsolationError(
                    f"Blocked table is forbidden: {table_name}"
                )
            if table_name not in self.allowed_tables:
                raise TenantIsolationError(
                    f"Unauthorized table is forbidden: {table_name}"
                )
            if table.db or table.catalog:
                raise TenantIsolationError(
                    f"Schema-qualified and catalog-qualified tables are forbidden: {table.sql()}"
                )

    def _validate_mutation_expression(self, expression: exp.Expression) -> None:
        if expression.find(exp.Select) or expression.find(exp.SetOperation):
            if expression.find(exp.SetOperation):
                raise TenantIsolationError("Set operations are forbidden")

    def _validate_select_expression(self, expression: exp.Select) -> None:
        for forbidden in (exp.SetOperation, exp.DDL, exp.Command):
            if expression.find(forbidden):
                raise TenantIsolationError(
                    f"Forbidden SQL construct: {forbidden.__name__}"
                )

    def _validate_tenant_filters(
        self,
        expression: exp.Expression,
        tenant_id: str,
    ) -> None:
        comparison_types: Sequence[type[exp.Expression]] = (
            exp.EQ,
            exp.NEQ,
            exp.NullSafeEQ,
            exp.GT,
            exp.GTE,
            exp.LT,
            exp.LTE,
            exp.In,
        )

        for comparison in expression.find_all(comparison_types):
            if isinstance(comparison, exp.In):
                left = comparison.this
                alternatives: Iterable[exp.Expression] = comparison.expressions
                if not (
                    isinstance(left, exp.Column)
                    and left.name.lower() == self.tenant_column.lower()
                ):
                    continue
            else:
                left = comparison.this
                right = comparison.expression
                if (
                    isinstance(left, exp.Column)
                    and left.name.lower() == self.tenant_column.lower()
                ):
                    alternatives = (right,)
                elif (
                    isinstance(right, exp.Column)
                    and right.name.lower() == self.tenant_column.lower()
                ):
                    alternatives = (left,)
                else:
                    continue

            for alternative in alternatives:
                if isinstance(alternative, exp.Placeholder):
                    continue
                if isinstance(alternative, exp.Literal):
                    value = alternative.to_py()
                    if str(value) != tenant_id:
                        raise TenantIsolationError(
                            "Cross-tenant owner_id filter is forbidden"
                        )
                    continue
                raise TenantIsolationError(
                    "owner_id filters must use a literal for the current tenant or :tenant_id"
                )

    def _rewrite_tenant_predicates(self, expression: exp.Expression) -> None:
        for select in expression.find_all(exp.Select):
            self._add_where_predicate(select)

        if isinstance(expression, exp.Update):
            self._add_where_predicate(expression)
        elif isinstance(expression, exp.Delete):
            self._add_where_predicate(expression)

    def _add_where_predicate(self, expression: exp.Expression) -> None:
        tenant_predicate = exp.column(self.tenant_column).eq(exp.Placeholder(this="tenant_id"))

        existing = expression.args.get("where")
        if existing is not None:
            wrapped_existing = exp.paren(existing.this)
            combined = exp.And(this=wrapped_existing, expression=tenant_predicate)
            expression.set("where", exp.Where(this=combined))
        else:
            expression.set("where", exp.Where(this=tenant_predicate))

    def _rewrite_select_limits(self, expression: exp.Select) -> None:
        for select in expression.find_all(exp.Select):
            limit = select.args.get("limit")
            if limit is None:
                select.set("limit", exp.Limit(expression=exp.Literal.number(self.max_rows_per_query)))
                continue

            limit_expression = limit.expression
            if not isinstance(limit_expression, exp.Literal) or not limit_expression.is_number:
                raise TenantIsolationError("SELECT LIMIT must be an integer literal")
            try:
                requested = int(limit_expression.this)
            except (TypeError, ValueError) as exc:
                raise TenantIsolationError("SELECT LIMIT must be an integer literal") from exc
            if requested < 0:
                raise TenantIsolationError("SELECT LIMIT cannot be negative")

            if requested > self.max_rows_per_query:
                limit.set("expression", exp.Literal.number(self.max_rows_per_query))


def rewrite_sql(
    query: str,
    session: SessionContext,
    rules_path: str | Path = DEFAULT_RULES_PATH,
) -> str:
    """Module-level convenience API used by future proxy and auth phases."""
    return TenantGuard(rules_path=rules_path).rewrite_query(query, session)
