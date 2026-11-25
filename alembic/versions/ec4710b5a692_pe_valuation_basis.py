"""Keep source and manual valuation units alongside the PE inputs."""

import sqlalchemy as sa

from alembic import op

revision = "ec4710b5a692"
down_revision = "d63b7e2c910a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind())
               .get_columns("pe_analysis_profiles")}
    for name in ("source_basis", "override_basis"):
        if name not in columns:
            op.add_column("pe_analysis_profiles", sa.Column(name, sa.JSON(), nullable=True))


def downgrade() -> None:
    for name in ("override_basis", "source_basis"):
        op.drop_column("pe_analysis_profiles", name)
