"""Index workspace history independently of job state."""

from alembic import op

revision = "0002_performance_index"
down_revision = "0001_workspace"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index("ix_records_kind_created", "records", ["kind", "created"])


def downgrade():
    op.drop_index("ix_records_kind_created", table_name="records")
