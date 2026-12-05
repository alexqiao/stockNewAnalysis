"""Revision counters for manual settings and the ordered watchlist."""

import sqlalchemy as sa

from alembic import op

revision = "a64c3e1f902b"
down_revision = "ec4710b5a692"
branch_labels = None
depends_on = None

PROFILE_TABLES = ("pe_analysis_profiles", "portfolio_risk_profiles", "security_risk_profiles")


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table in PROFILE_TABLES:
        if "revision" not in {column["name"] for column in inspector.get_columns(table)}:
            op.add_column(
                table, sa.Column("revision", sa.Integer(), nullable=False, server_default="0"),
            )
    if not inspector.has_table("watchlist_revision"):
        op.create_table(
            "watchlist_revision", sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("revision", sa.Integer(), nullable=False, server_default="0"),
        )


def downgrade() -> None:
    op.drop_table("watchlist_revision")
    for table in PROFILE_TABLES:
        op.drop_column(table, "revision")
