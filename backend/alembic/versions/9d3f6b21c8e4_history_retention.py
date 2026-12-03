"""M6 history and retention: last_viewed_at, (user_id, created_at) index, expirable file paths

Revision ID: 9d3f6b21c8e4
Revises: 7c1e2a9d4b10
Create Date: 2026-12-03 18:00:00

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "9d3f6b21c8e4"
down_revision: Union[str, Sequence[str], None] = "7c1e2a9d4b10"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("images") as b:
        b.add_column(sa.Column("last_viewed_at", sa.DateTime(timezone=True), nullable=True))
        b.alter_column("original_path", existing_type=sa.String(length=500), nullable=True)
        b.create_index("ix_images_user_created", ["user_id", "created_at"], unique=False)
    with op.batch_alter_table("results") as b:
        b.alter_column("enhanced_path", existing_type=sa.String(length=500), nullable=True)


def downgrade() -> None:
    with op.batch_alter_table("results") as b:
        b.alter_column("enhanced_path", existing_type=sa.String(length=500), nullable=False)
    with op.batch_alter_table("images") as b:
        b.drop_index("ix_images_user_created")
        b.alter_column("original_path", existing_type=sa.String(length=500), nullable=False)
        b.drop_column("last_viewed_at")
