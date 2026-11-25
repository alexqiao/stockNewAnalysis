"""Add company profiles and immutable long-term research evidence."""

import sqlalchemy as sa

from alembic import op

revision = "d63b7e2c910a"
down_revision = "c94d2a7e5f10"
branch_labels = None
depends_on = None


def upgrade() -> None:
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "company_research_profiles" not in tables:
        op.create_table(
            "company_research_profiles",
            sa.Column("security_id", sa.Integer(), sa.ForeignKey("securities.id"),
                      primary_key=True),
            sa.Column("revision", sa.Integer(), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
    if "company_profile_revisions" not in tables:
        op.create_table(
            "company_profile_revisions",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("security_id", sa.Integer(), sa.ForeignKey("securities.id"), nullable=False),
            sa.Column("revision", sa.Integer(), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("security_id", "revision", name="uq_company_profile_revision"),
        )
        op.create_index("ix_company_profile_revisions_security_id", "company_profile_revisions",
                        ["security_id"])
    if "company_research_snapshots" not in tables:
        op.create_table(
            "company_research_snapshots",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("security_id", sa.Integer(), sa.ForeignKey("securities.id"), nullable=False),
            sa.Column("profile_revision", sa.Integer(), nullable=False),
            sa.Column("rule_version", sa.String(64), nullable=False),
            sa.Column("input_hash", sa.String(64), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=False),
            sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_company_research_snapshots_security_id", "company_research_snapshots",
                        ["security_id"])
        op.create_index("ix_company_research_snapshots_input_hash", "company_research_snapshots",
                        ["input_hash"])


def downgrade() -> None:
    for name in ("company_profile_revisions", "company_research_snapshots"):
        if op.get_bind().scalar(sa.text(f"SELECT COUNT(*) FROM {name}")):
            raise RuntimeError("存在公司研究审计记录，不能无损降级；请保留数据库备份。")
    for name in ("company_research_snapshots", "company_profile_revisions",
                 "company_research_profiles"):
        op.drop_table(name)
