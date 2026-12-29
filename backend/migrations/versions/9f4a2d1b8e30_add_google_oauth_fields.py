"""add google oauth fields to users

Revision ID: 9f4a2d1b8e30
Revises: 5b70ff0433f3
Create Date: 2026-12-29 21:38:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9f4a2d1b8e30'
down_revision: Union[str, Sequence[str], None] = '5b70ff0433f3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add Google OAuth columns while preserving all existing local users."""
    op.add_column(
        'users',
        sa.Column(
            'auth_provider',
            sa.String(length=30),
            nullable=False,
            server_default='local',
        ),
    )
    op.add_column(
        'users',
        sa.Column('google_sub', sa.String(length=255), nullable=True),
    )
    op.create_index(
        op.f('ix_users_google_sub'),
        'users',
        ['google_sub'],
        unique=True,
    )
    op.alter_column(
        'users',
        'password_hash',
        existing_type=sa.String(length=255),
        nullable=True,
    )


def downgrade() -> None:
    """Revert Google OAuth columns."""
    op.alter_column(
        'users',
        'password_hash',
        existing_type=sa.String(length=255),
        nullable=False,
    )
    op.drop_index(op.f('ix_users_google_sub'), table_name='users')
    op.drop_column('users', 'google_sub')
    op.drop_column('users', 'auth_provider')
