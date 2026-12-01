"""images.client_ip for the per-IP Guest upload limit (SEC-5)

Revision ID: 7c1e2a9d4b10
Revises: 500032b0289f
Create Date: 2026-12-01 18:00:00

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "7c1e2a9d4b10"
down_revision: Union[str, Sequence[str], None] = "500032b0289f"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("images", sa.Column("client_ip", sa.String(length=45), nullable=True))
    op.create_index(op.f("ix_images_client_ip"), "images", ["client_ip"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_images_client_ip"), table_name="images")
    op.drop_column("images", "client_ip")
