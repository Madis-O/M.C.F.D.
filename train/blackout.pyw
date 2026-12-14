#blackout.pyw  Black screen while training runs
# Full-screen pure black window so the OLED pixels are off, while Windows still counts the screen as on (no standby).
# Closes itself the moment the training process is gone, or on any key / click. Only run.py starts it, with MAC_BLACK=1.
import ctypes
import sys
import tkinter as tk

PARENT = int(sys.argv[1])


def parent_alive():
    h = ctypes.windll.kernel32.OpenProcess(0x100000, False, PARENT)   # SYNCHRONIZE
    if not h:
        return False
    still = ctypes.windll.kernel32.WaitForSingleObject(h, 0) == 0x102   # WAIT_TIMEOUT = still running
    ctypes.windll.kernel32.CloseHandle(h)
    return still


def check():
    if not parent_alive():
        r.destroy()
        return
    r.after(2000, check)


r = tk.Tk()
r.attributes("-fullscreen", True)
r.attributes("-topmost", True)
r.configure(bg="black", cursor="none")
r.bind("<Key>", lambda e: r.destroy())
r.bind("<Button>", lambda e: r.destroy())
r.after(2000, check)
r.mainloop()
