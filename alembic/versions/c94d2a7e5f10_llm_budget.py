"""Add durable model-budget reservations without rewriting existing research."""

import sqlalchemy as sa

from alembic import op

revision = "c94d2a7e5f10"
down_revision = "b71c84e9d602"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if "llm_budget_reservations" not in sa.inspect(op.get_bind()).get_table_names():
        op.create_table(
            "llm_budget_reservations",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("reservation_id", sa.String(32), nullable=False),
            sa.Column("model", sa.String(120), nullable=False),
            sa.Column("purpose", sa.String(64), nullable=False),
            sa.Column("status", sa.String(16), nullable=False),
            sa.Column("request_day", sa.String(10), nullable=False),
            sa.Column("settlement_day", sa.String(10), nullable=True),
            sa.Column("reserved_micro_usd", sa.Integer(), nullable=False),
            sa.Column("actual_micro_usd", sa.Integer(), nullable=True),
            sa.Column("provider_request_id", sa.String(160), nullable=True),
            sa.Column("prompt_tokens", sa.Integer(), nullable=True),
            sa.Column("completion_tokens", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("settled_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.CheckConstraint("reserved_micro_usd >= 0",
                               name="ck_llm_budget_reserved_nonnegative"),
            sa.CheckConstraint("actual_micro_usd IS NULL OR actual_micro_usd >= 0",
                               name="ck_llm_budget_actual_nonnegative"),
            sa.CheckConstraint("prompt_tokens IS NULL OR prompt_tokens >= 0",
                               name="ck_llm_budget_prompt_tokens_nonnegative"),
            sa.CheckConstraint("completion_tokens IS NULL OR completion_tokens >= 0",
                               name="ck_llm_budget_completion_tokens_nonnegative"),
            sa.CheckConstraint("status IN ('reserved', 'settled', 'uncertain', 'overrun')",
                               name="ck_llm_budget_status"),
            sa.CheckConstraint(
                "status NOT IN ('settled', 'overrun') OR "
                "(actual_micro_usd IS NOT NULL AND settlement_day IS NOT NULL "
                "AND settled_at IS NOT NULL)", name="ck_llm_budget_settlement_complete",
            ),
        )
        for name in ("reservation_id", "status", "request_day", "settlement_day"):
            op.create_index(f"ix_llm_budget_reservations_{name}", "llm_budget_reservations",
                            [name], unique=name == "reservation_id")


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT COUNT(*) FROM llm_budget_reservations")):
        raise RuntimeError("存在模型预算审计记录，不能无损降级；请保留数据库备份。")
    op.drop_table("llm_budget_reservations")
