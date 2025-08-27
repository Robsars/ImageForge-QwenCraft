import os
print(">>> Running main.py from:", os.path.abspath(__file__))

import requests
from io import BytesIO
import traceback
from pathlib import Path

from PIL import Image
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QKeySequence, QGuiApplication, QImage
from PyQt5.QtWidgets import (
    QApplication, QWidget, QFileDialog, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QPlainTextEdit, QSpinBox, QDoubleSpinBox, QCheckBox, QLineEdit, QTextEdit, QMessageBox, QShortcut, QLabel
)

import qwen_pipeline as qp

APP_TITLE = "Qwen-Image-Edit — PyQt (Themed)"
OUTPUT_DIR = Path("outputs"); OUTPUT_DIR.mkdir(exist_ok=True)
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.gif)"

# ---- THEME (QSS) ----
def apply_theme(app):
    BG = "#4f284d"        # window background
    CTRL = "#7C7599"      # inputs / text areas
    CTRL_HOVER = "#8B84A8"
    CTRL_BORDER = "#6E678B"
    FG = "#F3EFF6"        # primary text
    FG_DIM = "#E5E0F0"
    ACCENT = "#B5AECF"
    QSS = f"""
    QWidget {{
        background-color: {BG};
        color: {FG};
        font-size: 14px;
    }}
    QLabel {{
        color: {FG};
    }}
    QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {CTRL};
        color: {FG};
        selection-background-color: {ACCENT};
        border: 1px solid {CTRL_BORDER};
        border-radius: 8px;
        padding: 6px 8px;
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1px solid {ACCENT};
        background-color: {CTRL_HOVER};
    }}
    QPushButton {{
        background-color: {CTRL};
        color: {FG};
        border: 1px solid {CTRL_BORDER};
        border-radius: 10px;
        padding: 6px 12px;
    }}
    QPushButton:hover {{
        background-color: {CTRL_HOVER};
        border-color: {ACCENT};
    }}
    QPushButton:disabled {{
        background-color: #5E597A;
        color: #C8C3D9;
        border-color: {CTRL_BORDER};
    }}
    QCheckBox {{
        color: {FG};
        spacing: 8px;
    }}
    #InPreview {{
        background-color: rgba(255,255,255,0.04);
        border: 2px dashed {ACCENT};
        border-radius: 12px;
        color: {FG_DIM};
        font-weight: 600;
    }}
    #OutPreview {{
        background-color: rgba(255,255,255,0.06);
        border: 1px solid {CTRL_BORDER};
        border-radius: 12px;
        color: {FG_DIM};
    }}
    """
    app.setStyleSheet(QSS)

# --- PIL <-> QImage converters (no PIL.ImageQt dependency) ---
def pil_to_qimage(pil_img: Image.Image) -> QImage:
    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")
    data = pil_img.tobytes("raw", "RGBA")
    return QImage(data, pil_img.width, pil_img.height, QImage.Format_RGBA8888)

def qimage_to_pil(qimg: QImage) -> Image.Image:
    qimg = qimg.convertToFormat(QImage.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.bits(); ptr.setsize(qimg.byteCount())
    return Image.frombuffer("RGBA", (w, h), bytes(ptr), "raw", "RGBA", 0, 1).convert("RGB")

class EditWorker(QThread):
    finished = pyqtSignal(object, str); failed = pyqtSignal(str)
    def __init__(self, image: Image.Image, params: dict):
        super().__init__(); self.image=image; self.params=params
    def run(self):
        logs=[]
        def log(m): logs.append(str(m)); print(m, flush=True)
        try:
            result = qp.edit_image(
                pil_image=self.image, prompt=self.params["prompt"], negative_prompt=self.params["negative_prompt"],
                num_inference_steps=self.params["steps"], true_cfg_scale=self.params["cfg"], seed=self.params["seed"],
                use_cpu_offload=self.params["use_offload"], use_lightning_lora=self.params["use_lora"],
                max_side_px=self.params["max_side"], pin_cpu_modules=self.params["pin_cpu"], force_cpu_only=self.params["force_cpu"], log=log
            )
            self.finished.emit(result, "\\n".join(logs))
        except Exception:
            self.failed.emit(traceback.format_exc())

class MainWindow(QWidget):
    def __init__(self):
        super().__init__(); self.setWindowTitle(APP_TITLE); self.setAcceptDrops(True)
        self.image_path=None; self.image_pil=None; self.result_pil=None
        self.in_preview = QLabel("Drop image here or click Open"); self.in_preview.setAlignment(Qt.AlignCenter); self.in_preview.setFixedHeight(260); self.in_preview.setObjectName("InPreview")
        self.out_preview = QLabel("Output will appear here"); self.out_preview.setAlignment(Qt.AlignCenter); self.out_preview.setFixedHeight(260); self.out_preview.setObjectName("OutPreview")

        self.btn_open=QPushButton("Open Image…"); self.btn_paste=QPushButton("Paste from Clipboard"); self.btn_url=QPushButton("Open from URL")
        self.url_edit=QLineEdit(""); self.url_edit.setPlaceholderText("https://example.com/image.jpg or .png")
        self.btn_edit=QPushButton("Edit"); self.btn_save=QPushButton("Save Output"); self.btn_open_folder=QPushButton("Open Output Folder")
        self.instruction=QPlainTextEdit("Add soft studio lighting and subtle skin smoothing."); self.negative=QLineEdit("")

        self.steps=QSpinBox(); self.steps.setRange(4,60); self.steps.setValue(8)
        self.cfg=QDoubleSpinBox(); self.cfg.setRange(1.0,8.0); self.cfg.setSingleStep(0.1); self.cfg.setValue(4.0)
        self.seed=QSpinBox(); self.seed.setRange(0,2**31-1); self.seed.setValue(0)
        self.max_side=QSpinBox(); self.max_side.setRange(384,1536); self.max_side.setSingleStep(32); self.max_side.setValue(768)

        self.use_offload=QCheckBox("Enable CPU offload (lower VRAM)"); self.use_offload.setChecked(True)
        self.use_lora=QCheckBox("Use Lightning LoRA (8-step)"); self.use_lora.setChecked(True)
        self.pin_cpu=QCheckBox("Pin VAE + Text Encoder to CPU"); self.pin_cpu.setChecked(True)
        self.force_cpu=QCheckBox("Force CPU-only (slowest, most stable)"); self.force_cpu.setChecked(False)

        self.logs=QTextEdit(); self.logs.setReadOnly(True); self.logs.setMinimumHeight(160)
        QShortcut(QKeySequence("Ctrl+V"), self, activated=self.paste_from_clipboard)

        top=QHBoxLayout(); top.addWidget(self.in_preview,1); top.addWidget(self.out_preview,1)
        open_row=QHBoxLayout(); open_row.addWidget(self.btn_open); open_row.addWidget(self.btn_paste); open_row.addWidget(self.url_edit,1); open_row.addWidget(self.btn_url)
        controls=QHBoxLayout(); controls.addWidget(self.use_offload); controls.addWidget(self.use_lora); controls.addWidget(self.pin_cpu); controls.addWidget(self.force_cpu)
        sliders=QHBoxLayout()
        for w in (QLabel("Steps"), self.steps, QLabel("True CFG"), self.cfg, QLabel("Seed"), self.seed, QLabel("Max Side (px)"), self.max_side): sliders.addWidget(w)
        btns=QHBoxLayout(); btns.addWidget(self.btn_edit); btns.addWidget(self.btn_save); btns.addWidget(self.btn_open_folder)

        v=QVBoxLayout(); v.addLayout(top); v.addLayout(open_row); v.addWidget(QLabel("Edit Instruction:")); v.addWidget(self.instruction); v.addWidget(QLabel("Negative Prompt (optional):")); v.addWidget(self.negative); v.addLayout(sliders); v.addLayout(controls); v.addLayout(btns); v.addWidget(QLabel("Logs:")); v.addWidget(self.logs); self.setLayout(v)

        self.btn_open.clicked.connect(self.open_image)
        self.btn_paste.clicked.connect(self.paste_from_clipboard)
        self.btn_url.clicked.connect(self.open_from_url)
        self.btn_edit.clicked.connect(self.start_edit)
        self.btn_save.clicked.connect(self.save_output)
        self.btn_open_folder.clicked.connect(self.open_output_folder)

    def open_image(self):
        fp,_=QFileDialog.getOpenFileName(self,"Choose image","", IMAGE_FILTER)
        if not fp: return
        self.load_image_path(fp)

    def paste_from_clipboard(self):
        cb=QGuiApplication.clipboard(); qimg=cb.image()
        if not qimg.isNull(): self.set_input_image(qimage_to_pil(qimg), src="[clipboard]"); return
        pm=cb.pixmap()
        if not pm.isNull(): self.set_input_image(qimage_to_pil(pm.toImage()), src="[clipboard]"); return
        text=cb.text().strip()
        if text and os.path.exists(text): self.load_image_path(text); return
        QMessageBox.information(self,"Clipboard empty","No image data found in clipboard.")

    def open_from_url(self):
        url=self.url_edit.text().strip()
        if not url: QMessageBox.information(self,"No URL","Enter an image URL first."); return
        try:
            resp=requests.get(url, timeout=15); resp.raise_for_status()
            pil=Image.open(BytesIO(resp.content)).convert("RGB")
            self.set_input_image(pil, src=url)
        except Exception as e:
            QMessageBox.critical(self,"Download failed",f"Could not load image from URL:\n{e}")

    def dragEnterEvent(self,event):
        md=event.mimeData()
        if md.hasUrls() or md.hasImage(): event.acceptProposedAction()
        else: event.ignore()

    def dropEvent(self,event):
        md=event.mimeData()
        if md.hasImage():
            qimg=md.imageData()
            if isinstance(qimg, QImage):
                self.set_input_image(qimage_to_pil(qimg), src="[drop]"); return
        if md.hasUrls():
            for url in md.urls():
                local=url.toLocalFile()
                if local and os.path.exists(local): self.load_image_path(local); return

    def load_image_path(self, path:str):
        try: img=Image.open(path).convert("RGB")
        except Exception as e: QMessageBox.critical(self,"Open failed",f"Could not open image:\n{e}"); return
        self.set_input_image(img, src=path)

    def set_input_image(self, pil_img: Image.Image, src:str):
        self.image_pil=pil_img; self.image_path=src; self.set_preview(self.in_preview, self.image_pil)

    def set_preview(self, label, pil_img: Image.Image):
        qimg=pil_to_qimage(pil_img); pix=QPixmap.fromImage(qimg)
        pix=pix.scaled(label.width(), label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pix)

    def start_edit(self):
        if self.image_pil is None: QMessageBox.warning(self,"No image","Load an input image first (Open, Drag/Drop, Paste, or URL)."); return
        params=dict(prompt=self.instruction.toPlainText().strip(), negative_prompt=self.negative.text().strip(), steps=int(self.steps.value()), cfg=float(self.cfg.value()), seed=int(self.seed.value()), max_side=int(self.max_side.value()), use_offload=self.use_offload.isChecked(), use_lora=self.use_lora.isChecked(), pin_cpu=self.pin_cpu.isChecked(), force_cpu=self.force_cpu.isChecked())
        for w in [self.btn_open,self.btn_paste,self.btn_url,self.btn_edit,self.btn_save,self.use_offload,self.use_lora,self.pin_cpu,self.force_cpu]: w.setEnabled(False)
        self.logs.clear(); self.worker=EditWorker(self.image_pil, params); self.worker.finished.connect(self.on_finished); self.worker.failed.connect(self.on_failed); self.worker.start()

    def on_finished(self, result_img, log_text:str):
        for w in [self.btn_open,self.btn_paste,self.btn_url,self.btn_edit,self.btn_save,self.use_offload,self.use_lora,self.pin_cpu,self.force_cpu]: w.setEnabled(True)
        self.logs.setPlainText(log_text)
        if result_img: self.result_pil=result_img; self.set_preview(self.out_preview, self.result_pil)

    def on_failed(self, error_text:str):
        for w in [self.btn_open,self.btn_paste,self.btn_url,self.btn_edit,self.btn_save,self.use_offload,self.use_lora,self.pin_cpu,self.force_cpu]: w.setEnabled(True)
        self.logs.setPlainText(error_text); QMessageBox.critical(self,"Error","An error occurred. See logs.")

    def save_output(self):
        if getattr(self,"result_pil",None) is None: QMessageBox.information(self,"Nothing to save","Run an edit first."); return
        OUTPUT_DIR.mkdir(exist_ok=True); out_path=OUTPUT_DIR/"edited.png"; i=1
        while out_path.exists(): out_path=OUTPUT_DIR/f"edited_{i}.png"; i+=1
        self.result_pil.save(out_path); QMessageBox.information(self,"Saved",f"Saved to: {out_path}")

    def open_output_folder(self):
        OUTPUT_DIR.mkdir(exist_ok=True); os.startfile(OUTPUT_DIR.resolve())

def main():
    import sys
    app=QApplication(sys.argv); apply_theme(app)
    w=MainWindow(); w.resize(1180,880); w.show(); sys.exit(app.exec_())

if __name__=="__main__": main()
