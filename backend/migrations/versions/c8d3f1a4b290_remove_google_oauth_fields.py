"""Safely remove Google OAuth columns from users without deleting user data.

Keeps prior revision 9f4a2d1b8e30 in history so databases that already applied
it can upgrade cleanly. Only sets password_hash back to NOT NULL when no rows
have a NULL password_hash.

Revision ID: c8d3f1a4b290
Revises: 9f4a2d1b8e30
Create Date: 2026-12-29 23:14:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c8d3f1a4b290'
down_revision: Union[str, Sequence[str], None] = '9f4a2d1b8e30'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Drop Google OAuth index and columns if present, preserving all users."""
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {col['name'] for col in inspector.get_columns('users')}
    indexes = {idx['name'] for idx in inspector.get_indexes('users')}

    if 'ix_users_google_sub' in indexes:
        op.drop_index(op.f('ix_users_google_sub'), table_name='users')
    if 'google_sub' in columns:
        op.drop_column('users', 'google_sub')
    if 'auth_provider' in columns:
        op.drop_column('users', 'auth_provider')

    if 'password_hash' in columns:
        null_count = bind.execute(
            sa.text("SELECT COUNT(*) FROM users WHERE password_hash IS NULL")
        ).scalar()
        if not null_count:
            op.alter_column(
                'users',
                'password_hash',
                existing_type=sa.String(length=255),
                nullable=False,
            )


def downgrade() -> None:
    """Restore Google OAuth columns if ever needed."""
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    columns = {col['name'] for col in inspector.get_columns('users')}
    indexes = {idx['name'] for idx in inspector.get_indexes('users')}

    if 'password_hash' in columns:
        op.alter_column(
            'users',
            'password_hash',
            existing_type=sa.String(length=255),
            nullable=True,
        )
    if 'auth_provider' not in columns:
        op.add_column(
            'users',
            sa.Column(
                'auth_provider',
                sa.String(length=30),
                nullable=False,
                server_default='local',
            ),
        )
    if 'google_sub' not in columns:
        op.add_column(
            'users',
            sa.Column('google_sub', sa.String(length=255), nullable=True),
        )
    if 'ix_users_google_sub' not in indexes:
        op.create_index(
            op.f('ix_users_google_sub'),
            'users',
            ['google_sub'],
            unique=True,
        )
