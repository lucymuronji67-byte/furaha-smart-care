"""Administrative CLI - accounts, backups, erasure, export.

    python -m otsupport.admin user create --username jane --role admin
    python -m otsupport.admin user list
    python -m otsupport.admin backup --keep 14
    python -m otsupport.admin erase --child OT-LAB12CD34
    python -m otsupport.admin export --out clinic_export.json

These are the operations that must work when the web interface cannot be reached,
which is exactly when they are needed most.
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import auth, db, live  # noqa: E402

BACKUP_DIR = Path("data/backups")


def cmd_user_create(args) -> int:
    password = args.password or getpass.getpass("Password (8+ characters): ")
    if not args.password:
        if password != getpass.getpass("Repeat password: "):
            print("Passwords do not match.")
            return 1
    try:
        auth.create_user(args.username, password, args.role,
                         args.display_name or args.username, actor="cli")
    except Exception as exc:
        print(f"Could not create account: {exc}")
        return 1
    print(f"Created '{args.username}' with role '{args.role}'.")
    if len(auth.list_users()) == 1:
        print("This is the first account, so sign-in is now mandatory for the web UI.")
    return 0


def cmd_user_list(args) -> int:
    users = auth.list_users()
    if not users:
        print("No accounts. The web interface is currently open to anyone.")
        return 0
    print(f"{'username':20s} {'role':11s} {'active':7s} last sign-in")
    for user in users:
        print(f"{user['username']:20s} {user['role']:11s} "
              f"{'yes' if user['active'] else 'no':7s} "
              f"{user['last_login_at'] or 'never'}")
    return 0


def cmd_user_password(args) -> int:
    password = args.password or getpass.getpass("New password (8+ characters): ")
    try:
        auth.set_password(args.username, password, actor="cli")
    except ValueError as exc:
        print(f"Could not set password: {exc}")
        return 1
    print(f"Password updated for '{args.username}'.")
    return 0


def cmd_user_disable(args) -> int:
    auth.deactivate_user(args.username, actor="cli")
    print(f"Disabled '{args.username}'.")
    return 0


def cmd_backup(args) -> int:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = Path(args.out) if args.out else BACKUP_DIR / f"live-{stamp}.sqlite3"
    live.backup(destination, actor="cli")
    size_kb = destination.stat().st_size / 1024
    print(f"Backup written: {destination} ({size_kb:.0f} KB)")

    if args.keep and destination.parent.exists():
        backups = sorted(destination.parent.glob("live-*.sqlite3"), reverse=True)
        for stale in backups[args.keep:]:
            stale.unlink()
            print(f"  removed old backup {stale.name}")
    return 0


def cmd_erase(args) -> int:
    child = live.get_child(args.child)
    if child is None:
        print(f"No live record for {args.child}.")
        return 1
    if not args.yes:
        print(f"This permanently erases {args.child} and every attached record.")
        if input("Type the child id to confirm: ").strip() != args.child:
            print("Cancelled.")
            return 1
    removed = live.erase_child(args.child, actor="cli", monitoring_path=db.DB_PATH)
    print("Erased:", ", ".join(f"{k}={v}" for k, v in removed.items()))
    return 0


def cmd_export(args) -> int:
    payload = live.export_clinic_data()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Exported {sum(len(v) for v in payload.values())} rows to {out}")
    for table, rows in payload.items():
        print(f"  {table:22s} {len(rows)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="otsupport.admin", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    user = sub.add_parser("user", help="manage accounts")
    user_sub = user.add_subparsers(dest="user_command", required=True)

    p = user_sub.add_parser("create")
    p.add_argument("--username", required=True)
    p.add_argument("--password", help="prompted for if omitted")
    p.add_argument("--role", default="therapist", choices=sorted(auth.ROLES))
    p.add_argument("--display-name", dest="display_name", default="")
    p.set_defaults(func=cmd_user_create)

    p = user_sub.add_parser("list")
    p.set_defaults(func=cmd_user_list)

    p = user_sub.add_parser("password")
    p.add_argument("--username", required=True)
    p.add_argument("--password")
    p.set_defaults(func=cmd_user_password)

    p = user_sub.add_parser("disable")
    p.add_argument("--username", required=True)
    p.set_defaults(func=cmd_user_disable)

    p = sub.add_parser("backup", help="consistent copy of the live database")
    p.add_argument("--out", help="destination path")
    p.add_argument("--keep", type=int, default=0,
                   help="keep only the newest N backups")
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("erase", help="permanently erase a child and all their data")
    p.add_argument("--child", required=True)
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.set_defaults(func=cmd_erase)

    p = sub.add_parser("export", help="export everything the clinic owns")
    p.add_argument("--out", default="clinic_export.json")
    p.set_defaults(func=cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
