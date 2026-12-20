"""Локальное окно выбора и просмотра видео."""

import logging
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from tkinter import filedialog

import cv2
import numpy as np
from PIL import Image, ImageTk
from src.capture.cameras import camera_indices
from src.capture.video_capture import VideoRequest


logger = logging.getLogger(__name__)

BACKGROUND = "#101317"
TOOLBAR = "#1b2027"
TEXT = "#f0f3f6"
MUTED = "#b0b9c4"


class VideoWindow:
    def __init__(self, source: str | int, data_dir: Path):
        # У каждого выбора свой кадр. Запоздавший кадр старого видео остаётся в старом запросе.
        self.request = VideoRequest(source, "Загрузка моделей…")
        self.stop = Event()
        self.data_dir = data_dir
        self.error = ""
        self.fullscreen = False
        self.drawn_frame = None
        self.drawn_size = None
        self.photo = None

        self.root = tk.Tk()
        self.root.title("Industrial Vision")
        self.root.configure(bg=BACKGROUND)
        self.root.geometry("1024x640")
        self.root.minsize(600, 360)
        self.root.protocol("WM_DELETE_WINDOW", self.root.quit)

        self.toolbar = tk.Frame(self.root, bg=TOOLBAR, padx=14, pady=10)
        self.toolbar.pack(fill="x")

        self.open_button = tk.Button(
            self.toolbar,
            text="Открыть видео",
            command=self.open_file,
            bg="#b4ebd8",
            fg="#122720",
            activebackground="#d0f5e9",
            activeforeground="#122720",
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=7,
        )
        self.open_button.pack(side="left")
        cameras = camera_indices()
        self.camera_button = tk.Button(
            self.toolbar, text="Открыть камеру", bg="#303946", fg=TEXT,
            activebackground="#414d5d", activeforeground=TEXT,
            relief="flat", borderwidth=0, padx=14, pady=7,
        )
        self.camera_button.pack(side="left", padx=(8, 0))
        if not cameras:
            self.camera_button.configure(text="Нет камеры", state="disabled", disabledforeground=MUTED)
        elif len(cameras) == 1:
            self.camera_button.configure(command=lambda: self.open_camera(cameras[0]))
        else:
            menu = tk.Menu(self.camera_button, tearoff=False)
            for index in cameras:
                menu.add_command(label=f"Камера {index}", command=lambda i=index: self.open_camera(i))
            button = self.camera_button
            button.configure(command=lambda: menu.tk_popup(
                button.winfo_rootx(), button.winfo_rooty() + button.winfo_height()))
        self.fullscreen_button = tk.Button(
            self.toolbar,
            text="На весь экран",
            command=self.toggle_fullscreen,
            bg="#303946",
            fg=TEXT,
            activebackground="#414d5d",
            activeforeground=TEXT,
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=7,
        )
        self.fullscreen_button.pack(side="right")
        self.source_label = tk.Label(self.toolbar, bg=TOOLBAR, fg=MUTED, anchor="w")
        self.source_label.pack(side="left", fill="x", expand=True, padx=14)

        self.canvas = tk.Canvas(self.root, bg=BACKGROUND, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0)
        self.message_item = self.canvas.create_text(
            0, 0, fill=MUTED, font=("TkDefaultFont", 15)
        )

        self.exit_fullscreen_button = tk.Button(
            self.root,
            text="Выйти из полноэкранного",
            command=self.leave_fullscreen,
            bg=TOOLBAR,
            fg=TEXT,
            activebackground="#414d5d",
            activeforeground=TEXT,
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=7,
        )
        self.root.bind("<Control-o>", self.open_file)
        self.root.bind("<F11>", self.toggle_fullscreen)
        self.root.bind("<Escape>", self.leave_fullscreen)
        self.root.bind("<q>", lambda _event: self.root.quit())
        self.canvas.bind("<Double-Button-1>", self.toggle_fullscreen)

    def run(self, process: Callable[[], None]) -> None:
        worker = Thread(target=self.process_video, args=(process,))
        worker.start()
        try:
            self.refresh()
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()
            self.root.destroy()
            worker.join()

    def process_video(self, process: Callable[[], None]) -> None:
        try:
            process()
        except Exception:
            logger.exception("Не удалось продолжить обработку видео")
            self.error = "Ошибка обработки. Подробности в журнале"

    def open_file(self, _event=None) -> None:
        if self.error:
            return

        source = filedialog.askopenfilename(
            parent=self.root,
            title="Открыть видео",
            initialdir=self.data_dir,
            filetypes=[
                ("Видеофайлы", ("*.mp4", "*.m4v", "*.avi", "*.mkv", "*.mov", "*.webm", "*.mpg", "*.ts")),
                ("Все файлы", "*"),
            ],
        )
        if source:
            self.data_dir = Path(source).parent
            self.request = VideoRequest(source, "Открываем видео…")

    def open_camera(self, index: int) -> None:
        if not self.error:
            self.request = VideoRequest(index, "Открываем камеру…")

    def toggle_fullscreen(self, _event=None) -> None:
        if self.fullscreen:
            self.leave_fullscreen()
            return

        self.fullscreen = True
        self.toolbar.pack_forget()
        self.root.attributes("-fullscreen", True)
        self.exit_fullscreen_button.place(relx=1, x=-14, y=12, anchor="ne")
        self.exit_fullscreen_button.lift()

    def leave_fullscreen(self, _event=None) -> None:
        if self.fullscreen:
            self.fullscreen = False
            self.root.attributes("-fullscreen", False)
            self.exit_fullscreen_button.place_forget()
            self.toolbar.pack(fill="x", before=self.canvas)

    def refresh(self) -> None:
        source = self.request.source
        frame = self.request.frame
        message = self.error or self.request.message
        if isinstance(source, int):
            name = f"Камера {source}"
        elif "://" in source:
            name = "Сетевой поток"
        else:
            name = Path(source).name

        if self.error:
            self.open_button.configure(state="disabled")
            self.camera_button.configure(state="disabled")
        label = f"{message} · {name}" if message and frame is not None else name
        if self.source_label.cget("text") != label:
            self.source_label.configure(text=label)

        size = self.canvas.winfo_width(), self.canvas.winfo_height()
        if frame is not self.drawn_frame or size != self.drawn_size:
            self.draw_frame(frame, *size)
            self.drawn_frame, self.drawn_size = frame, size

        self.canvas.itemconfigure(self.message_item, text=message if frame is None else "")
        self.root.after(16, self.refresh)

    def draw_frame(self, frame: np.ndarray | None, width: int, height: int) -> None:
        self.canvas.coords(self.image_item, width // 2, height // 2)
        self.canvas.coords(self.message_item, width // 2, height // 2)
        if frame is None:
            self.canvas.itemconfigure(self.image_item, image="")
            self.photo = None
            return

        frame_height, frame_width = frame.shape[:2]
        scale = min(width / frame_width, height / frame_height)
        size = max(1, round(frame_width * scale)), max(1, round(frame_height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, size, interpolation=interpolation)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        self.canvas.itemconfigure(self.image_item, image=self.photo)
