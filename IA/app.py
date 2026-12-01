import os
import sys
import json
import threading
import urllib.request
import subprocess
import tempfile
import tkinter as tk
from tkinter import scrolledtext, messagebox

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

MODEL_URL = "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
MODEL_FILENAME = "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"

def get_base_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

class IALocalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("IA Local Offline • Qwen 2.5 Coder 0.5B")
        self.root.geometry("880x660")
        self.root.configure(bg="#1e1e1e")

        self.base_dir = get_base_dir()
        self.model_dir = os.path.join(self.base_dir, "modelos")
        self.model_path = os.path.join(self.model_dir, MODEL_FILENAME)
        self.llm = None
        self.history = [
            {"role": "system", "content": "Eres un asistente experto en programacion. Responde de forma directa, clara y entrega codigo limpio."}
        ]

        # Header
        header = tk.Frame(root, bg="#141414", height=50)
        header.pack(fill=tk.X)
        tk.Label(header, text="IA Local Offline • Qwen 2.5 Coder 0.5B (~390 MB)", bg="#141414", fg="#ffffff", font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT, padx=16, pady=12)
        self.status_lbl = tk.Label(header, text="● Iniciando...", bg="#2a2a2a", fg="#fbbf24", font=("Segoe UI", 9, "bold"), padx=10, pady=4)
        self.status_lbl.pack(side=tk.RIGHT, padx=16, pady=10)

        # Chat area
        self.chat_box = scrolledtext.ScrolledText(
            root, wrap=tk.WORD, bg="#1e1e1e", fg="#ececec",
            font=("Consolas", 10), insertbackground="#ffffff",
            relief=tk.FLAT, padx=16, pady=16, state=tk.DISABLED
        )
        self.chat_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 5))
        self.chat_box.tag_config("user", foreground="#60a5fa", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("ai", foreground="#34d399", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("sys", foreground="#9ca3af", font=("Segoe UI", 9, "italic"))

        # Barra de ejecución rápida de código
        tools_frame = tk.Frame(root, bg="#1e1e1e")
        tools_frame.pack(fill=tk.X, padx=14, pady=(0, 5))
        tk.Button(tools_frame, text="▶ Ejecutar último bloque Python", command=self.run_last_python, bg="#10a37f", fg="#ffffff", relief=tk.FLAT, padx=10, pady=4, font=("Segoe UI", 9, "bold"), cursor="hand2").pack(side=tk.LEFT)
        tk.Button(tools_frame, text="Limpiar chat", command=self.clear_chat, bg="#2f2f2f", fg="#cccccc", relief=tk.FLAT, padx=10, pady=4, font=("Segoe UI", 9), cursor="hand2").pack(side=tk.RIGHT)

        # Input area
        input_frame = tk.Frame(root, bg="#1e1e1e")
        input_frame.pack(fill=tk.X, padx=14, pady=(5, 14))

        self.entry = tk.Entry(input_frame, bg="#2d2d2d", fg="#ffffff", insertbackground="#ffffff", font=("Segoe UI", 11), relief=tk.FLAT)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=10, padx=(0, 10))
        self.entry.bind("<Return>", lambda e: self.on_send())

        self.send_btn = tk.Button(input_frame, text="Enviar", command=self.on_send, bg="#ffffff", fg="#000000", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=20, pady=8, cursor="hand2")
        self.send_btn.pack(side=tk.RIGHT)

        self.last_response = ""
        threading.Thread(target=self.setup_model, daemon=True).start()

    def append_text(self, text, tag=None):
        self.chat_box.config(state=tk.NORMAL)
        if tag:
            self.chat_box.insert(tk.END, text, tag)
        else:
            self.chat_box.insert(tk.END, text)
        self.chat_box.see(tk.END)
        self.chat_box.config(state=tk.DISABLED)

    def set_status(self, text, color="#fbbf24"):
        self.root.after(0, lambda: self.status_lbl.config(text=text, fg=color))

    def setup_model(self):
        if Llama is None:
            self.set_status("● Error: falta llama-cpp-python", "#f87171")
            self.append_text("No se encontro llama_cpp. Ejecuta el .exe compilado o instala requirements.txt.\n", "sys")
            return

        os.makedirs(self.model_dir, exist_ok=True)
        if not os.path.exists(self.model_path) or os.path.getsize(self.model_path) < 10_000_000:
            self.set_status("● Descargando modelo (~390 MB)...", "#60a5fa")
            self.append_text("Primera ejecucion: descargando modelo ligero Qwen2.5-Coder-0.5B (~390 MB) a la carpeta ./modelos/ ...\n", "sys")
            try:
                def reporthook(blocknum, blocksize, totalsize):
                    if totalsize > 0:
                        pct = min(100, int(blocknum * blocksize * 100 / totalsize))
                        self.set_status(f"● Descargando modelo: {pct}%", "#60a5fa")
                urllib.request.urlretrieve(MODEL_URL, self.model_path, reporthook)
                self.append_text("Descarga completada. Ya puedes desconectar internet para siempre.\n\n", "sys")
            except Exception as e:
                self.set_status("● Error de descarga", "#f87171")
                self.append_text(f"Error descargando el modelo: {e}\n", "sys")
                return

        self.set_status("● Cargando en RAM...", "#fbbf24")
        try:
            self.llm = Llama(
                model_path=self.model_path,
                n_ctx=4096,
                n_threads=max(2, (os.cpu_count() or 4) // 2),
                verbose=False
            )
            self.set_status("● IA Lista (100% Offline)", "#34d399")
            self.append_text("IA Local cargada y lista. Escribe tu consulta abajo.\n\n", "sys")
        except Exception as e:
            self.set_status("● Error cargando modelo", "#f87171")
            self.append_text(f"Error al iniciar el modelo: {e}\n", "sys")

    def on_send(self):
        prompt = self.entry.get().strip()
        if not prompt:
            return
        if self.llm is None:
            messagebox.showinfo("Espera", "El modelo aun se esta descargando o cargando.")
            return

        self.entry.delete(0, tk.END)
        self.send_btn.config(state=tk.DISABLED)
        self.append_text("Tú:\n", "user")
        self.append_text(prompt + "\n\n")

        self.history.append({"role": "user", "content": prompt})
        threading.Thread(target=self.generate_reply, daemon=True).start()

    def generate_reply(self):
        self.append_text("IA:\n", "ai")
        full_reply = ""
        try:
            stream = self.llm.create_chat_completion(
                messages=self.history,
                max_tokens=1024,
                temperature=0.3,
                stream=True
            )
            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                token = delta.get("content", "")
                if token:
                    full_reply += token
                    self.root.after(0, lambda t=token: self.append_text(t))
            self.root.after(0, lambda: self.append_text("\n\n"))
            self.history.append({"role": "assistant", "content": full_reply})
            self.last_response = full_reply
        except Exception as e:
            self.root.after(0, lambda: self.append_text(f"\n[Error]: {e}\n\n", "sys"))
        finally:
            self.root.after(0, lambda: self.send_btn.config(state=tk.NORMAL))

    def clear_chat(self):
        self.chat_box.config(state=tk.NORMAL)
        self.chat_box.delete("1.0", tk.END)
        self.chat_box.config(state=tk.DISABLED)
        self.history = [self.history[0]]

    def run_last_python(self):
        if "```" not in self.last_response:
            messagebox.showinfo("Sin código", "No hay bloques de codigo en la ultima respuesta.")
            return
        parts = self.last_response.split("```")
        code = ""
        for i in range(1, len(parts), 2):
            block = parts[i]
            if block.startswith("python"):
                code = block[len("python"):].strip()
            elif block.startswith("py"):
                code = block[len("py"):].strip()
            else:
                code = block.strip()
        if not code:
            return
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            tmp_path = f.name
        try:
            res = subprocess.run([sys.executable if not getattr(sys, 'frozen', False) else "python", tmp_path], capture_output=True, text=True, timeout=10)
            out = res.stdout or res.stderr or "(Ejecutado sin salida)"
            self.append_text(f"[Salida Python]:\n{out}\n\n", "sys")
        except Exception as e:
            self.append_text(f"[Error ejecutando]: {e}\n\n", "sys")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

if __name__ == "__main__":
    root = tk.Tk()
    app = IALocalApp(root)
    root.mainloop()
