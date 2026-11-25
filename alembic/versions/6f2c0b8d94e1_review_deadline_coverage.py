"""Represent unavailable exchange deadlines without interrupting snapshot capture."""

import sqlalchemy as sa

from alembic import op

revision = "6f2c0b8d94e1"
down_revision = "e83f20a7b691"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table in ("research_action_tasks", "x_research_claims"):
        columns = {column["name"]: column
                   for column in sa.inspect(op.get_bind()).get_columns(table)}
        with op.batch_alter_table(table) as batch:
            if not columns["review_due_at"]["nullable"]:
                batch.alter_column("review_due_at", existing_type=sa.DateTime(), nullable=True)
            if "review_deadline_status" not in columns:
                batch.add_column(sa.Column("review_deadline_status", sa.String(32),
                                           nullable=False, server_default="ready"))
                batch.add_column(sa.Column("review_deadline_note", sa.Text(),
                                           nullable=False, server_default=""))
            if table == "research_action_tasks" and "review_anchor_at" not in columns:
                batch.add_column(sa.Column("review_anchor_at", sa.DateTime(timezone=True)))
            if table == "x_research_claims" and "review_due_manual" not in columns:
                # Existing deadlines may have been manually edited; preserve all of them.
                batch.add_column(sa.Column("review_due_manual", sa.Boolean(),
                                           nullable=False, server_default="1"))
        if table == "x_research_claims" and "review_due_manual" not in columns:
            with op.batch_alter_table(table) as batch:
                batch.alter_column("review_due_manual", server_default="0")


def downgrade() -> None:
    for table in ("research_action_tasks", "x_research_claims"):
        count = op.get_bind().scalar(sa.text(
            f"SELECT COUNT(*) FROM {table} WHERE review_due_at IS NULL"
        ))
        if count:
            raise RuntimeError("存在未知复核期限，不能降级为必填期限；请先明确这些期限。")
    for table in ("research_action_tasks", "x_research_claims"):
        with op.batch_alter_table(table) as batch:
            batch.alter_column("review_due_at", existing_type=sa.DateTime(), nullable=False)
            batch.drop_column("review_deadline_status")
            batch.drop_column("review_deadline_note")
            batch.drop_column("review_anchor_at" if table == "research_action_tasks"
                              else "review_due_manual")
