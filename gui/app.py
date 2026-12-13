"""Member 9 - Tkinter GUI to run the pipeline and browse the results."""
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src import pipeline
from src.histogram import plot_histograms


def _show(ax, img, title):
    if img.ndim == 3:
        ax.imshow(img[:, :, ::-1])               # BGR -> RGB
    else:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Segmentation Using Gradient-Based Edge Detection")
        self.geometry("1150x720")
        self.image_path = tk.StringVar(value=str(pipeline.DEFAULT_IMAGE))
        self.status = tk.StringVar(value="Choose an image and press Run.")
        self.res = None
        self.worker_msg = ""          # written by the worker thread, shown by the main thread
        self.worker_error = None
        self.running = False

        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        ttk.Button(top, text="Browse...", command=self.browse).pack(side="left")
        ttk.Entry(top, textvariable=self.image_path).pack(side="left", fill="x", expand=True, padx=6)
        self.run_btn = ttk.Button(top, text="Run", command=self.run)
        self.run_btn.pack(side="left")
        ttk.Label(self, textvariable=self.status, padding=(8, 0)).pack(fill="x")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=6, pady=6)
        self.pre = self._make_tab("Preprocessing", "Noise level:", pipeline.LEVELS)
        self.hist = self._make_tab("Histogram Equalization", "Image:", [])
        self.edge = self._make_tab("Edge Detection (comparison)", "Input image:", [])

    def _make_tab(self, title, label, values):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        bar = ttk.Frame(frame, padding=4)
        bar.pack(fill="x")
        ttk.Label(bar, text=label).pack(side="left")
        combo = ttk.Combobox(bar, values=values, state="readonly", width=20)
        combo.pack(side="left", padx=6)
        if values:
            combo.current(0)
        fig = Figure(figsize=(10, 5))
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        return {"combo": combo, "fig": fig, "canvas": canvas}

    def browse(self):
        p = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All", "*.*")])
        if p:
            self.image_path.set(p)

    # The pipeline runs in a background thread so the window does not freeze.
    def run(self):
        self.run_btn.config(state="disabled")
        self.status.set("Running pipeline...")
        self.worker_error = None
        self.running = True
        threading.Thread(target=self._work, daemon=True).start()
        self.after(100, self._check)

    def _work(self):
        try:
            def log(msg):
                self.worker_msg = msg
            self.res = pipeline.run_pipeline(self.image_path.get(), log=log)
        except Exception as e:
            self.res = None
            self.worker_error = str(e)
        finally:
            self.running = False          # set last, so the main thread sees the final result

    def _check(self):
        if self.running:
            self.status.set(self.worker_msg or "Running pipeline...")
            self.after(100, self._check)          # still running, look again soon
            return
        self.run_btn.config(state="normal")
        if self.worker_error:
            self.status.set("Error")
            messagebox.showerror("Error", self.worker_error)
            return
        self.hist["combo"]["values"] = self.res["sources"]
        self.hist["combo"].current(0)
        self.edge["combo"]["values"] = list(self.res["inputs"].keys())
        self.edge["combo"].current(0)
        self.status.set(f"Done. Results saved in: {pipeline.RESULTS_DIR}")
        self.refresh()

    def refresh(self):
        if not self.res:
            return
        r = self.res

        # Preprocessing tab
        lvl = self.pre["combo"].get()
        fig = self.pre["fig"]
        fig.clear()
        items = [(r["original"], "Original"), (r["gray"], "Grayscale"),
                 (r["noisy"][lvl], f"Noisy ({lvl})"),
                 (r["mean"][lvl], f"Mean filter ({lvl})"),
                 (r["median"][lvl], f"Median filter ({lvl})")]
        for ax, (img, t) in zip(fig.subplots(2, 3).ravel(), items):
            _show(ax, img, t)
        for ax in fig.axes[len(items):]:
            ax.axis("off")
        fig.tight_layout()
        self.pre["canvas"].draw_idle()

        # Histogram tab
        src = self.hist["combo"].get()
        before, after = r["hist"][src]
        plot_histograms(before, after, fig=self.hist["fig"], title=src)
        self.hist["canvas"].draw_idle()

        # Edge tab: the input image and the 3 detectors on that SAME image
        src = self.edge["combo"].get()
        fig = self.edge["fig"]
        fig.clear()
        axes = fig.subplots(1, 4)
        _show(axes[0], r["inputs"][src], src)
        stats = {d: (p, m) for n, d, p, m in r["stats"] if n == src}
        for ax, det in zip(axes[1:], pipeline.DETECTORS):
            p, m = stats[det]
            _show(ax, r["edges"][src][det][1], f"{det}\n{p}% edge px, {m}% match")
        fig.tight_layout()
        self.edge["canvas"].draw_idle()


def launch():
    App().mainloop()
