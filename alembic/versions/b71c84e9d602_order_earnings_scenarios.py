"""Preserve sourced order earnings scenarios without rewriting historical decisions."""

import sqlalchemy as sa

from alembic import op

revision = "b71c84e9d602"
down_revision = "a8d31f62c904"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if "event_earnings_revisions" not in sa.inspect(op.get_bind()).get_table_names():
        op.create_table(
            "event_earnings_revisions",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("event_id", sa.Integer(), sa.ForeignKey("events.id"), nullable=False),
            sa.Column("security_id", sa.Integer(), sa.ForeignKey("securities.id"), nullable=False),
            sa.Column("evidence_version", sa.Integer(), nullable=False),
            sa.Column("input_fingerprint", sa.String(64), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        )
        for name in ("event_id", "security_id"):
            op.create_index(f"ix_event_earnings_revisions_{name}",
                            "event_earnings_revisions", [name])


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT COUNT(*) FROM event_earnings_revisions")):
        raise RuntimeError("存在订单测算审计记录，不能无损降级；请保留数据库备份。")
    op.drop_table("event_earnings_revisions")
