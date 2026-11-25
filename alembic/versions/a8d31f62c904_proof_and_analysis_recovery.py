"""Record evidence reviews and bounded historical analysis recovery batches."""

import sqlalchemy as sa

from alembic import op

revision = "a8d31f62c904"
down_revision = "6f2c0b8d94e1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "event_proof_revisions" not in tables:
        op.create_table(
            "event_proof_revisions",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("event_id", sa.Integer(), sa.ForeignKey("events.id"), nullable=False),
            sa.Column("evidence_version", sa.Integer(), nullable=False),
            sa.Column("fact_fingerprint", sa.String(64), nullable=False),
            sa.Column("input_fingerprint", sa.String(64), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_event_proof_revisions_event_id", "event_proof_revisions", ["event_id"])
    if "analysis_recovery_batches" not in tables:
        op.create_table(
            "analysis_recovery_batches",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("idempotency_key", sa.String(64), nullable=False, unique=True),
            sa.Column("request_hash", sa.String(64), nullable=False),
            sa.Column("active_slot", sa.Integer(), unique=True),
            sa.Column("status", sa.String(24), nullable=False),
            sa.Column("max_events", sa.Integer(), nullable=False),
            sa.Column("attempt_limit", sa.Integer(), nullable=False),
            sa.Column("counts", sa.JSON(), nullable=False),
            sa.Column("error", sa.Text()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("started_at", sa.DateTime(timezone=True)),
            sa.Column("completed_at", sa.DateTime(timezone=True)),
        )
        op.create_index(
            "ix_analysis_recovery_batches_status", "analysis_recovery_batches", ["status"],
        )
    if "analysis_recovery_items" not in tables:
        op.create_table(
            "analysis_recovery_items",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("batch_id", sa.Integer(), sa.ForeignKey("analysis_recovery_batches.id"),
                      nullable=False),
            sa.Column("event_id", sa.Integer(), sa.ForeignKey("events.id"), nullable=False),
            sa.Column("expected_evidence_version", sa.Integer(), nullable=False),
            sa.Column("status", sa.String(24), nullable=False),
            sa.Column("attempts", sa.Integer(), nullable=False),
            sa.Column("original_state", sa.JSON(), nullable=False),
            sa.Column("attempt_history", sa.JSON(), nullable=False),
            sa.Column("last_error", sa.Text()),
            sa.Column("retryable", sa.Boolean(), nullable=False),
            sa.Column("skip_reason", sa.Text()),
            sa.Column("started_at", sa.DateTime(timezone=True)),
            sa.Column("completed_at", sa.DateTime(timezone=True)),
            sa.UniqueConstraint("batch_id", "event_id", name="uq_recovery_batch_event"),
        )
        for name in ("batch_id", "event_id", "status"):
            op.create_index(f"ix_analysis_recovery_items_{name}", "analysis_recovery_items", [name])


def downgrade() -> None:
    for table in ("analysis_recovery_items", "analysis_recovery_batches", "event_proof_revisions"):
        if op.get_bind().scalar(sa.text(f"SELECT COUNT(*) FROM {table}")):
            raise RuntimeError("存在核验或恢复审计记录，不能无损降级；请保留数据库备份。")
    for table in ("analysis_recovery_items", "analysis_recovery_batches", "event_proof_revisions"):
        op.drop_table(table)
