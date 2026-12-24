"""Window-local Tk key events shared by the simulator and the real controller."""
import tkinter as tk


class KeyBindings:
    """Pair releases by physical keycode, even across a keyboard layout change."""

    def __init__(self, root, keys, *, shortcuts=None):
        self.root = root
        self.keys = keys
        self.shortcuts = {'escape': root.quit, **(shortcuts or {})}
        self.focused = False
        self.down = {}
        self.pending = {}
        root.bind('<FocusIn>', self.focus)
        root.bind('<FocusOut>', self.focus)
        root.bind('<KeyPress>', self.press)
        root.bind('<KeyRelease>', self.release)
        root.protocol('WM_DELETE_WINDOW', root.quit)

    def focus(self, event):
        self.focused = event.type == tk.EventType.FocusIn
        if not self.focused:
            self.keys.clear()
            self.down.clear()
            for action in self.pending.values():
                self.root.after_cancel(action)
            self.pending.clear()

    def press(self, event):
        code = event.keycode
        if code in self.pending:
            self.root.after_cancel(self.pending.pop(code))
        elif self.focused and code not in self.down:
            key = self.down[code] = event.keysym.lower()
            if key in self.shortcuts:
                self.shortcuts[key]()
            else:
                self.keys.press(key)
        return 'break'

    def release(self, event):
        code = event.keycode

        def finish():
            self.pending.pop(code)
            self.keys.release(self.down.pop(code))

        if code in self.down and code not in self.pending:
            # X11 auto-repeat sends a release immediately followed by a press.
            self.pending[code] = self.root.after(6, finish)
        return 'break'
