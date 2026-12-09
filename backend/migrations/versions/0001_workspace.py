"""Create the workspace metadata table."""

import sqlalchemy as sa
from alembic import op

revision = "0001_workspace"
down_revision = None


def upgrade():
    op.create_table(
        "records",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("kind", sa.String(24), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("created", sa.String(32), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
    )
    op.create_index("ix_records_kind_status_created", "records", ["kind", "status", "created"])


def downgrade():
    op.drop_table("records")
