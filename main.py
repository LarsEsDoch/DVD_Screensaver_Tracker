import cv2
import numpy as np
import mss
import tkinter as tk
from screeninfo import get_monitors

# --- Setup für zwei Monitore ---
monitors = get_monitors()
total_width = sum(m.width for m in monitors)
max_height = max(m.height for m in monitors)
min_x = min(m.x for m in monitors)
min_y = min(m.y for m in monitors)

monitor = {"top": min_y, "left": min_x, "width": total_width, "height": max_height}

template = cv2.imread("0fd908d0-2c95-4981-9051-ca847155a099.png", cv2.IMREAD_UNCHANGED)
template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
w, h = template_gray.shape[::-1]

root = tk.Tk()
root.attributes("-topmost", True)
root.overrideredirect(True)
root.wm_attributes("-transparentcolor", "black")
root.geometry(f"{total_width}x{max_height}+{min_x}+{min_y}")

canvas = tk.Canvas(root, width=total_width, height=max_height, bg="black", highlightthickness=0)
canvas.pack()

last_x, last_y = None, None
last_pos = None

def update():
    global last_x, last_y, last_pos

    with mss.mss() as sct:
        img = np.array(sct.grab(monitor))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if last_pos:
            lx, ly = last_pos
            search_size = 300
            x1 = max(lx - search_size, 0)
            y1 = max(ly - search_size, 0)
            x2 = min(lx + search_size, total_width)
            y2 = min(ly + search_size, max_height)
            roi = gray[y1:y2, x1:x2]
            res = cv2.matchTemplate(roi, template_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > 0.6:
                x, y = max_loc[0] + x1, max_loc[1] + y1
            else:
                res = cv2.matchTemplate(gray, template_gray, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                x, y = max_loc
        else:
            res = cv2.matchTemplate(gray, template_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            x, y = max_loc

        cx, cy = x + w // 2, y + h // 2
        last_pos = (cx, cy)

        if last_x is not None:
            canvas.create_line(last_x, last_y, cx, cy, fill="red")

        last_x, last_y = cx, cy

    root.after(15, update)

update()
root.mainloop()
