"""Start the application on this user's desktop, including from an SSH shell."""
import os
from pathlib import Path
import sys


def main():
    project = Path(__file__).resolve().parent
    env = os.environ.copy()
    if not env.get('DISPLAY') and not env.get('WAYLAND_DISPLAY'):
        for process in Path('/proc').iterdir():
            if not process.name.isdigit():
                continue
            try:
                if process.stat().st_uid != os.getuid():
                    continue
                if (process / 'comm').read_text().strip() != 'gnome-shell':
                    continue
                desktop_env = dict(
                    part.split(b'=', 1)
                    for part in (process / 'environ').read_bytes().split(b'\0')
                    if b'=' in part
                )
                for key in ('DISPLAY', 'XAUTHORITY', 'DBUS_SESSION_BUS_ADDRESS',
                            'XDG_RUNTIME_DIR', 'XDG_SESSION_TYPE', 'WAYLAND_DISPLAY'):
                    value = desktop_env.get(key.encode())
                    if value:
                        env[key] = value.decode()
                break
            except (OSError, ValueError, UnicodeError):
                continue
    if not env.get('DISPLAY') and not env.get('WAYLAND_DISPLAY') and not any(a in ('methods', 'inspect', 'run') for a in sys.argv[1:]):
        raise SystemExit('请先登录当前用户的图形桌面，再运行 start.sh。')
    os.execve(sys.executable, [sys.executable, '-u', '-m', 'vies', *sys.argv[1:]], env)


if __name__ == '__main__':
    main()
