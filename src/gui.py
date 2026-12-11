# src/gui.py
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
import os
import sys
import traceback

# --------------------------
# 1. SETUP & IMPORTS
# --------------------------
# Add the repository root so this file works both as
# `python src/gui.py` and `python -m src.gui`, regardless of the current folder.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Define Colors
colors = {
    "bg": "#f0f2f5",
    "dark": "#2c3e50",
    "light": "#ffffff",
    "primary": "#3498db",
    "success": "#27ae60",
    "danger": "#e74c3c",
    "warning": "#f39c12",
}

# --------------------------
# 2. GUI INITIALIZATION
# --------------------------
root = tk.Tk()
root.title("Brain Tumor Classifier + Image Enhancements")
root.configure(bg=colors["bg"])
root.minsize(1000, 700)

try:
    root.state("zoomed")
except:
    root.attributes("-zoomed", True)

# --------------------------
# 3. IMPORT LOGIC
# --------------------------
try:
    from src.helpers import preprocess_image, apply_hist_equalization, kmeans_segmentation
    from src.modeling.inference import predict_single, MODELS_LOADED, LOAD_ERROR

    if not MODELS_LOADED:
        messagebox.showwarning("Model Error", f"Models could not be loaded completely.\n\nDetails: {LOAD_ERROR}")
except ImportError as e:
    messagebox.showerror("Import Error", f"Crucial files missing: {e}")
    sys.exit(1)

# --------------------------
# 4. GLOBAL STATE
# --------------------------
selected_image_path = None
current_original_image = None
current_display_image = None  # What is shown on the right (preprocessed or enhanced)

# --------------------------
# 5. UI LAYOUT
# --------------------------
# Header
header = tk.Frame(root, bg=colors["dark"], height=60)
header.pack(fill="x")
tk.Label(header, text="Brain Tumor Classification & Enhancement System", font=("Segoe UI", 20, "bold"),
         bg=colors["dark"], fg="white").pack(pady=10)

# Main Content
main_frame = tk.Frame(root, bg=colors["bg"])
main_frame.pack(fill="both", expand=True, padx=20, pady=20)

# Notebook for tabs
notebook = ttk.Notebook(main_frame)
notebook.pack(fill="both", expand=True)

# Tab 1: Classification
tab_classify = tk.Frame(notebook, bg=colors["bg"])
notebook.add(tab_classify, text="Classification")

# Tab 2: Image Enhancements
tab_enhance = tk.Frame(notebook, bg=colors["bg"])
notebook.add(tab_enhance, text="Enhancements")

# === Classification Tab ===
image_area = tk.Frame(tab_classify, bg=colors["bg"])
image_area.pack(fill="both", expand=True)

left_box = tk.LabelFrame(image_area, text="Original MRI", bg="white", font=("Arial", 11, "bold"))
left_box.pack(side="left", fill="both", expand=True, padx=10)
lbl_original = tk.Label(left_box, bg="#eeeeee", text="No Image Loaded")
lbl_original.pack(fill="both", expand=True, padx=10, pady=10)

right_box = tk.LabelFrame(image_area, text="Display Output", bg="white", font=("Arial", 11, "bold"))
right_box.pack(side="right", fill="both", expand=True, padx=10)
lbl_display = tk.Label(right_box, bg="#eeeeee", text="Waiting...")
lbl_display.pack(fill="both", expand=True, padx=10, pady=10)

# === Enhancements Tab ===
enhance_area = tk.Frame(tab_enhance, bg=colors["bg"])
enhance_area.pack(fill="both", expand=True, padx=20, pady=20)

tk.Label(enhance_area, text="Advanced Image Enhancement Tools", font=("Arial", 14, "bold"), bg=colors["bg"]).pack(pady=10)

btn_hist = tk.Button(enhance_area, text="Apply Histogram Equalization", bg=colors["primary"], fg="white",
                     font=("Arial", 11, "bold"), height=2, width=30)
btn_hist.pack(pady=10)

cluster_frame = tk.Frame(enhance_area, bg=colors["bg"])
cluster_frame.pack(pady=10)
tk.Label(cluster_frame, text="K-Means Clusters:", bg=colors["bg"], font=("Arial", 10)).pack(side="left", padx=5)
cluster_var = tk.IntVar(value=3)
cluster_spin = tk.Spinbox(cluster_frame, from_=2, to=8, textvariable=cluster_var, width=5)
cluster_spin.pack(side="left", padx=5)
btn_kmeans = tk.Button(cluster_frame, text="Apply K-Means Segmentation", bg=colors["warning"], fg="white",
                       font=("Arial", 11, "bold"))
btn_kmeans.pack(side="left", padx=10)

# === Bottom Controls (shared) ===
control_bar = tk.Frame(root, bg="white", relief="raised", bd=1)
control_bar.pack(fill="x", side="bottom", ipady=10)

tk.Label(control_bar, text="Algorithm:", bg="white", font=("Arial", 10)).pack(side="left", padx=(20, 5))
pipeline_var = tk.StringVar(value="cnn")
pipeline_menu = ttk.Combobox(control_bar, textvariable=pipeline_var,
                             values=["cnn", "cnn_knn", "cnn_kmeans"]
, state="readonly", width=12)
pipeline_menu.pack(side="left", padx=5)

btn_load = tk.Button(control_bar, text="Load Image", bg=colors["primary"], fg="white",
                     font=("Arial", 11, "bold"), relief="flat", padx=15)
btn_load.pack(side="left", padx=20)

btn_predict = tk.Button(control_bar, text="Analyze Tumor", bg=colors["success"], fg="white",
                        font=("Arial", 11, "bold"), relief="flat", padx=15, state="disabled")
btn_predict.pack(side="left", padx=5)

btn_reset = tk.Button(control_bar, text="Reset All", bg=colors["danger"], fg="white",
                      font=("Arial", 11, "bold"), relief="flat", padx=15)
btn_reset.pack(side="right", padx=20)

# Result Labels
lbl_result = tk.Label(root, text="", font=("Segoe UI", 24, "bold"), bg=colors["bg"])
lbl_result.place(relx=0.5, rely=0.85, anchor="center")
lbl_conf = tk.Label(root, text="", font=("Segoe UI", 12), bg=colors["bg"], fg="#555")
lbl_conf.place(relx=0.5, rely=0.9, anchor="center")

# --------------------------
# 6. ENHANCEMENT FUNCTIONS
# --------------------------
def apply_hist_equalization_handler():
    if not selected_image_path:
        messagebox.showinfo("No Image", "Please load an image first!")
        return
    original_np, enhanced_np = apply_hist_equalization(selected_image_path)
    show_enhanced_image(original_np, enhanced_np, "Histogram Equalization Applied")

def apply_kmeans_segmentation_handler():
    if not selected_image_path:
        messagebox.showinfo("No Image", "Please load an image first!")
        return
    n_clusters = cluster_var.get()
    original_np, enhanced_np = kmeans_segmentation(selected_image_path, n_clusters)
    show_enhanced_image(original_np, enhanced_np, f"K-Means Segmentation (k={n_clusters})")

def show_enhanced_image(original_np, enhanced_np, title):
    global current_display_image
    right_box.config(text=title)

    w, h = get_dims(lbl_display)
    # Using consistent max_size logic for display
    max_size = min(w - 20, h - 20, 500)

    pil_enhanced = Image.fromarray(enhanced_np)
    # Using LANCZOS for better visual quality
    pil_enhanced = pil_enhanced.resize((max_size, max_size), Image.Resampling.LANCZOS)
    if enhanced_np.ndim == 2:  # Grayscale
        pil_enhanced = pil_enhanced.convert("L")

    current_display_image = ImageTk.PhotoImage(pil_enhanced)
    lbl_display.config(image=current_display_image, text="")

# --------------------------
# 7. CORE FUNCTIONS
# --------------------------
def get_dims(widget):
    root.update_idletasks()
    w = widget.winfo_width()
    h = widget.winfo_height()
    return max(200, w-20), max(200, h-20)

def load_image_handler():
    global selected_image_path, current_original_image
    path = filedialog.askopenfilename(filetypes=[("MRI Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
    if not path: return

    selected_image_path = path
    w, h = get_dims(lbl_original)
    img = Image.open(path).convert("RGB")
    img.thumbnail((w, h), Image.Resampling.LANCZOS)
    current_original_image = ImageTk.PhotoImage(img)

    lbl_original.config(image=current_original_image, text="")
    lbl_display.config(image="", text="Ready for enhancement or analysis...")
    right_box.config(text="Display Output")
    lbl_result.config(text="")
    lbl_conf.config(text="")
    btn_predict.config(state="normal")

def predict_handler():
    if not selected_image_path: return
    try:
        processed_data = preprocess_image(selected_image_path)
        disp_arr = np.squeeze(processed_data) * 255
        disp_arr = disp_arr.astype(np.uint8)
        pil_proc = Image.fromarray(disp_arr, mode='L')

        # FIXED: Use consistent image sizing logic for better display
        w, h = get_dims(lbl_display)
        max_size = min(w - 20, h - 20, 500)
        # FIXED: Use LANCZOS for better visual quality on grayscale resize
        pil_proc = pil_proc.resize((max_size, max_size), Image.Resampling.LANCZOS)

        global current_display_image
        current_display_image = ImageTk.PhotoImage(pil_proc)
        lbl_display.config(image=current_display_image, text="")
        right_box.config(text="Preprocessed Input (128×128)")

        pred, conf = predict_single(processed_data, pipeline_var.get())
        if pred == 1:
            lbl_result.config(text="TUMOR DETECTED", fg=colors["danger"])
        else:
            lbl_result.config(text="HEALTHY", fg=colors["success"])
        lbl_conf.config(text=f"Confidence: {conf:.2%} | Model: {pipeline_var.get().upper()}")

    except Exception as e:
        traceback.print_exc()
        messagebox.showerror("Error", f"Prediction failed:\n{e}")

def reset_handler():
    global selected_image_path, current_original_image, current_display_image
    selected_image_path = None
    lbl_original.config(image="", text="No Image Loaded")
    lbl_display.config(image="", text="Waiting...")
    right_box.config(text="Display Output")
    lbl_result.config(text="")
    lbl_conf.config(text="")
    btn_predict.config(state="disabled")

# Bindings
btn_load.config(command=load_image_handler)
btn_predict.config(command=predict_handler)
btn_reset.config(command=reset_handler)
btn_hist.config(command=apply_hist_equalization_handler)
btn_kmeans.config(command=apply_kmeans_segmentation_handler)

# Start
root.mainloop()
